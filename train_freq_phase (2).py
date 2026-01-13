import os
import time
import math
import re
import random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

# ==========================================
# 0. 配置参数 (集群版)
# ==========================================
class Config:
    # --- 物理参数 ---
    Lx, Ly = 4.0, 4.0
    dt_sim = 0.01
    source_x = 0.1
    ball_center_x = 1.0
    ball_center_y = 2.0

    # --- 路径设置 ---
    root_dir = "/share/home/2216214400/FDTD_DeepLearning/fdtd_simulations_cluster"
    out_dir = "/share/home/2216214400/FDTD_DeepLearning/run_transformer/3_channels_input/Freq_Phase_Loss"

    # --- 训练设置 ---
    resize = 96
    seq_in = 12
    seq_out = 4
    seq_total = 16  # 12 + 4
    stride = 4

    batch_size = 16  # 单卡 Batch
    epochs = 60
    lr = 3e-4
    num_workers = 4 

    # --- 模型参数 ---
    base_dim = 64
    n_heads = 4     # 注意：base_dim*4 (256) 必须能被 n_heads 整除。4 是安全的。
    depth = 6
    patience = 10 
    
    # --- 归一化 ---
    scale_factor = 1.0
    
    # --- Loss 权重 ---
    w_mse = 25.0
    w_mag = 0.1
    w_phase = 0.8

# ==========================================
# 1. 混合损失函数 (MSE + Freq + Phase)
# ==========================================
class HybridLoss(nn.Module):
    def __init__(self, w_mse=1.0, w_mag=0.1, w_phase=0.5):
        super().__init__()
        self.w_mse = w_mse
        self.w_mag = w_mag
        self.w_phase = w_phase
        self.epsilon = 1e-8

    def forward(self, y_pred, y_true):
        # y_pred, y_true: [B, T, 1, H, W]
        
        # 1. 空间域 MSE
        loss_mse = F.mse_loss(y_pred, y_true)
        
        # 转换到频域 (Batch*T 维度合并处理以加速)
        B, T, C, H, W = y_pred.shape
        # 必须转 float32 防止半精度溢出
        pred_f32 = y_pred.float()
        true_f32 = y_true.float()
        
        pred_fft = torch.fft.rfft2(pred_f32.reshape(-1, C, H, W), norm='ortho')
        true_fft = torch.fft.rfft2(true_f32.reshape(-1, C, H, W), norm='ortho')
        
        # 2. 频域幅度损失 (Log Magnitude)
        mag_pred = torch.log(pred_fft.abs() + self.epsilon)
        mag_true = torch.log(true_fft.abs() + self.epsilon)
        loss_mag = F.l1_loss(mag_pred, mag_true)
        
        # 3. 频域相位损失 (Magnitude Weighted Cosine Distance)
        weight = true_fft.abs()
        weight = weight / (weight.mean() + self.epsilon) # 归一化权重
        
        angle_pred = pred_fft.angle()
        angle_true = true_fft.angle()
        
        # 1 - cos(delta)
        phase_dist = 1 - torch.cos(angle_pred - angle_true)
        loss_phase = (phase_dist * weight).mean()
        
        total_loss = (self.w_mse * loss_mse) + \
                     (self.w_mag * loss_mag) + \
                     (self.w_phase * loss_phase)
                     
        return total_loss, loss_mse, loss_mag, loss_phase

# ==========================================
# 2. DDP 工具
# ==========================================
def setup_ddp():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world_size, local_rank = 0, 1, 0
        print("Warning: Running in single process mode (not DDP).")

    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    return rank, local_rank, world_size

def cleanup_ddp():
    dist.destroy_process_group()

# ==========================================
# 3. Dataset (含坐标修正 & 冷启动)
# ==========================================
class FDTDPhysicsDataset(Dataset):
    def __init__(self, root_dir, seq_in=12, seq_out=4, stride=4, resize=96,
                 split='train', split_ratios=(0.8, 0.1, 0.1), seed=None, norm_cache=None):
        self.root = Path(root_dir)
        self.seq_in = seq_in
        self.seq_out = seq_out
        self.seq_total = seq_in + seq_out
        self.stride = stride
        self.resize = resize
        self.dt = Config.dt_sim
        self.scale_factor = Config.scale_factor

        all_cases = sorted([p for p in self.root.glob('sim_*') if p.is_dir()])
        if not all_cases: raise FileNotFoundError(f"No cases found in {root_dir}")
        
        # DDP 安全随机打乱
        if seed is None: raise ValueError("Seed required for DDP!")
        rng = random.Random(seed)
        rng.shuffle(all_cases)

        train_end = int(len(all_cases) * split_ratios[0])
        val_end = int(len(all_cases) * (split_ratios[0] + split_ratios[1]))

        if split == 'train': self.case_dirs = all_cases[:train_end]
        elif split == 'val': self.case_dirs = all_cases[train_end:val_end]
        else: self.case_dirs = all_cases[val_end:]

        self.items = []
        self.case_params = {}
        pat_r = re.compile(r"r([\d\.]+)")
        pat_n = re.compile(r"n([\d\.]+)")
        pat_f = re.compile(r"f([\d\.]+)")

        for cdir in self.case_dirs:
            name = cdir.name
            try:
                r_val = float(pat_r.search(name).group(1))
                n_val = float(pat_n.search(name).group(1))
                f_val = float(pat_f.search(name).group(1))
            except: r_val, n_val, f_val = 0.4, 2.0, 2.0
            
            self.case_params[str(cdir)] = (r_val, n_val, f_val)

            ez_path = cdir / 'Ez_data.npy'
            if ez_path.exists():
                try:
                    shape = np.load(ez_path, mmap_mode='r').shape
                    T_raw = shape[0]
                    # 冷启动索引: start from -seq_in
                    start_s = -self.seq_in
                    end_s = T_raw - self.seq_total
                    for s in range(start_s, end_s + 1, self.stride):
                        self.items.append((str(cdir), s))
                except: continue

        self.norm_cache = Path(norm_cache) if norm_cache else None
        # 使用固定缩放，不计算 mean/std
        self.mean, self.std = 0.0, 1.0 

    # --- 坐标系修正版生成函数 ---
    def _generate_n_map(self, H, W, r_phys, n_val):
        """生成 n_map (H=x, W=y)"""
        x = torch.linspace(0, Config.Lx, H)
        y = torch.linspace(0, Config.Ly, W)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij') # 正确的 ij 索引
        
        dist = torch.sqrt((grid_x - Config.ball_center_x)**2 + (grid_y - Config.ball_center_y)**2)
        n_map = torch.zeros_like(dist)
        mask = dist <= r_phys
        norm_val = (n_val - 1.0) / 2.5
        n_map[mask] = norm_val
        return n_map.unsqueeze(0) # [1, H, W]

    def _generate_source_seq(self, start_t, total_len, f_val, H, W):
        """生成波源 (x=固定行, y=分布列)"""
        t_idx = torch.arange(start_t, start_t + total_len, dtype=torch.float32)
        t_vals = t_idx * self.dt
        
        t0 = 1.0 / f_val
        src_vals = torch.zeros_like(t_vals)
        mask = t_vals >= 0
        t_act = t_vals[mask]
        val = torch.exp(-0.5 * ((t_act - 2 * t0) / t0) ** 2) * torch.sin(2 * math.pi * f_val * t_act)
        src_vals[mask] = val
        
        src_frames = torch.zeros(total_len, 1, H, W)
        idx_x = int(Config.source_x / Config.Lx * H) # 行索引
        
        if 0 <= idx_x < H:
            y_coords = torch.linspace(0, Config.Ly, W)
            y_profile = torch.exp(-((y_coords - Config.Ly/2)**2)/(2*0.1**2))
            # 赋值给固定行 idx_x
            src_frames[:, 0, idx_x, :] = src_vals.unsqueeze(1) * y_profile.unsqueeze(0)
            
        return src_frames

    def __getitem__(self, idx):
        cdir_str, start_s = self.items[idx]
        r_val, n_val, f_val = self.case_params[cdir_str]
        
        ez_mem = np.load(Path(cdir_str) / 'Ez_data.npy', mmap_mode='r')
        
        # 1. 读取完整 16 帧 Truth
        ez_frames = []
        for t in range(start_s, start_s + self.seq_total):
            if t < 0:
                ez_frames.append(torch.zeros(1, self.resize, self.resize))
            elif t < ez_mem.shape[0]:
                raw = torch.from_numpy(ez_mem[t].astype(np.float32)).unsqueeze(0)
                raw = F.interpolate(raw.unsqueeze(0), size=self.resize, mode='bilinear', align_corners=False).squeeze(0)
                # 使用固定缩放因子
                ez_frames.append(raw / self.scale_factor)
            else:
                ez_frames.append(torch.zeros(1, self.resize, self.resize))
        
        ez_full_gt = torch.stack(ez_frames, dim=0) # [16, 1, H, W]
        
        # 2. 生成辅助通道
        n_map = self._generate_n_map(self.resize, self.resize, r_val, n_val)
        n_seq = n_map.unsqueeze(0).expand(self.seq_total, -1, -1, -1)
        src_seq = self._generate_source_seq(start_s, self.seq_total, f_val, self.resize, self.resize)
        
        # 3. 构造 Input X (One-Shot Masked Input)
        # 前 12 帧真实，后 4 帧 Mask 为 0
        ez_input = ez_full_gt.clone()
        ez_input[self.seq_in:, :, :, :] = 0.0 
        
        x = torch.cat([ez_input, n_seq, src_seq], dim=1) # [16, 3, H, W]
        y = ez_full_gt # [16, 1, H, W]
        
        return x, y

    # 【修复】添加缺失的 __len__ 方法
    def __len__(self):
        return len(self.items)

# ==========================================
# 4. 模型定义 (含周期性边界处理)
# ==========================================
class ConvEncoder(nn.Module):
    def __init__(self, in_ch=3, base=32):
        super().__init__()
        # padding=0, 我们手动 pad
        self.conv1 = nn.Conv2d(in_ch, base, 3, padding=0)
        self.conv2 = nn.Conv2d(base, base, 3, padding=0, stride=2)
        self.conv3 = nn.Conv2d(base, base*2, 3, padding=0)
        self.conv4 = nn.Conv2d(base*2, base*4, 3, padding=0, stride=2)
        self.act = nn.ReLU(inplace=True)
        self.out_ch = base*4

    def _pad_periodic_y(self, x):
        # Y轴循环, X轴补0
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        x = F.pad(x, (0, 0, 1, 1), mode='constant', value=0)
        return x

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B*T, C, H, W)
        x = self._pad_periodic_y(x); x = self.act(self.conv1(x))
        x = self._pad_periodic_y(x); x = self.act(self.conv2(x))
        x = self._pad_periodic_y(x); x = self.act(self.conv3(x))
        x = self._pad_periodic_y(x); z = self.act(self.conv4(x))
        _, C2, H2, W2 = z.shape
        return z.reshape(B, T, C2, H2, W2)

class TemporalTransformer(nn.Module):
    def __init__(self, channels, nheads=4, depth=4):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=channels, nhead=nheads, dim_feedforward=channels*2,
            dropout=0.1, batch_first=True, norm_first=True, activation='gelu'
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.proj = nn.Linear(channels, channels)

    def forward(self, z):
        B, T, C, H, W = z.shape
        q = z.permute(0, 3, 4, 1, 2).contiguous().view(B*H*W, T, C)
        q = self.enc(q)
        q = self.proj(q)
        return q.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).contiguous()

class ConvDecoder(nn.Module):
    def __init__(self, out_ch=1, base=32):
        super().__init__()
        Cb = base*4
        self.conv1 = nn.Conv2d(Cb, base*2, 3, padding=0)
        self.up1 = nn.ConvTranspose2d(base*2, base*2, 4, 2, 1)
        self.conv2 = nn.Conv2d(base*2, base, 3, padding=0)
        self.up2 = nn.ConvTranspose2d(base, base, 4, 2, 1)
        self.conv3 = nn.Conv2d(base, out_ch, 3, padding=0)
        self.act = nn.ReLU(inplace=True)

    def _pad_periodic_y(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        x = F.pad(x, (0, 0, 1, 1), mode='constant', value=0)
        return x

    def forward(self, z):
        B, T, C, H, W = z.shape
        z = z.reshape(B*T, C, H, W)
        z = self._pad_periodic_y(z); z = self.act(self.conv1(z))
        z = self.act(self.up1(z))
        z = self._pad_periodic_y(z); z = self.act(self.conv2(z))
        z = self.act(self.up2(z))
        z = self._pad_periodic_y(z); out = self.conv3(z)
        return out.reshape(B, T, 1, out.shape[-2], out.shape[-1])

class PhysicsSTTransformer(nn.Module):
    def __init__(self, base=32, nheads=4, depth=4):
        super().__init__()
        self.enc = ConvEncoder(in_ch=3, base=base)
        self.tt = TemporalTransformer(self.enc.out_ch, nheads, depth)
        self.dec = ConvDecoder(out_ch=1, base=base)

    def forward(self, x_seq):
        z = self.enc(x_seq)
        z = self.tt(z)
        out = self.dec(z)
        return out # [B, 16, 1, H, W]

# ==========================================
# 5. 训练逻辑 (DDP + AMP + OneShot)
# ==========================================
def train_one_epoch(model, loader, optimizer, criterion, device, scaler, epoch, rank):
    model.train()
    loader.sampler.set_epoch(epoch)
    
    total_loss = torch.zeros(1, device=device)
    total_mse = torch.zeros(1, device=device)
    total_mag = torch.zeros(1, device=device) # 新增
    total_pha = torch.zeros(1, device=device)
    count = torch.zeros(1, device=device)

    n_batches = len(loader)
    log_interval = max(1, n_batches // 10)

    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda', enabled=True):
            # One-Shot Prediction
            pred_seq = model(x) 
            
            # 只计算后 4 帧 (Future) 的 Loss
            pred_future = pred_seq[:, Config.seq_in:]
            true_future = y[:, Config.seq_in:]
            
            loss, l_mse, l_mag, l_pha = criterion(pred_future, true_future)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_mse += l_mse.item() * bs
        total_mag += l_mag.item() * bs
        total_pha += l_pha.item() * bs
        count += bs

        if rank == 0 and (i + 1) % log_interval == 0:
            print(f"[Ep {epoch}][{i+1}/{n_batches}] Loss:{loss.item():.4f} "
                  f"(MSE:{l_mse.item():.4f} Mag:{l_mag.item():.4f} Pha:{l_pha.item():.4f})", flush=True)

    dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_mse, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_mag, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_pha, op=dist.ReduceOp.SUM)
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    
    avg_loss = (total_loss / count).item()
    avg_mse = (total_mse / count).item()
    return avg_loss, avg_mse

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = torch.zeros(1, device=device)
    count = torch.zeros(1, device=device)
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        
        with torch.amp.autocast('cuda', enabled=True):
            pred_seq = model(x)
            pred_future = pred_seq[:, Config.seq_in:]
            true_future = y[:, Config.seq_in:]
            
            loss, _, _, _ = criterion(pred_future, true_future)
        
        bs = x.size(0)
        total_loss += loss.item() * bs
        count += bs
    
    dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    return (total_loss / count).item()

# ==========================================
# 6. 主程序
# ==========================================
def main():
    rank, local_rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    
    if rank == 0:
        print(f"Starting DDP Training (Freq+Phase) on {world_size} GPUs.")
        Path(Config.out_dir).mkdir(parents=True, exist_ok=True)

    # 1. 种子同步
    if rank == 0:
        seed = random.randint(0, 100000)
        seed_tensor = torch.tensor(seed, dtype=torch.long, device=device)
        print(f"Master Seed: {seed}")
        with open(f"{Config.out_dir}/run_seed.txt", "w") as f:
            f.write(str(seed))
    else:
        seed_tensor = torch.tensor(0, dtype=torch.long, device=device)
    dist.broadcast(seed_tensor, src=0)
    current_run_seed = seed_tensor.item()

    # 2. Dataset
    norm_path = os.path.join(Config.out_dir, 'norm_stats.npz')
    train_set = FDTDPhysicsDataset(Config.root_dir, Config.seq_in, Config.seq_out, Config.stride, Config.resize,
                                   split='train', seed=current_run_seed, norm_cache=norm_path)
    val_set = FDTDPhysicsDataset(Config.root_dir, Config.seq_in, Config.seq_out, Config.stride, Config.resize,
                                 split='val', seed=current_run_seed, norm_cache=norm_path)
    
    # 3. DataLoader
    train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_set, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_set, batch_size=Config.batch_size, sampler=train_sampler, 
                              num_workers=Config.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=Config.batch_size, sampler=val_sampler, 
                            num_workers=Config.num_workers, pin_memory=True)

    # 4. Model & Loss
    model = PhysicsSTTransformer(base=Config.base_dim, nheads=Config.n_heads, depth=Config.depth).to(device)
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.epochs)
    
    criterion = HybridLoss(w_mse=Config.w_mse, w_mag=Config.w_mag, w_phase=Config.w_phase).to(device)
    scaler = torch.amp.GradScaler('cuda')

    best_loss = float('inf')
    patience_counter = 0

    # 5. Loop
    for epoch in range(1, Config.epochs + 1):
        start_t = time.time()
        train_loss, train_mse = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, epoch, rank)
        val_loss = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        if rank == 0:
            print(f"Ep {epoch}/{Config.epochs} | Train Loss:{train_loss:.6f} (MSE:{train_mse:.6f}) | Val:{val_loss:.6f} | Time:{time.time()-start_t:.1f}s", flush=True)
            
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                
                config_to_save = {k: v for k, v in Config.__dict__.items() if not k.startswith('__')}
                torch.save({'model': model.module.state_dict(), 'config': config_to_save}, 
                           f"{Config.out_dir}/best_model.pth")
                print("  --> Saved Best Model", flush=True)
            else:
                patience_counter += 1
                print(f"  --> Patience: {patience_counter}/{Config.patience}", flush=True)
        
        stop_signal = torch.tensor(1 if patience_counter >= Config.patience else 0, device=device)
        dist.broadcast(stop_signal, src=0)
        if stop_signal.item() == 1:
            if rank == 0: print("Early Stopping Triggered.", flush=True)
            break

    cleanup_ddp()

if __name__ == "__main__":
    main()