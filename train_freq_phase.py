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

    # --- 路径设置 (请确保路径正确) ---
    root_dir = "/share/home/2216214400/FDTD_DeepLearning/fdtd_simulations_cluster"
    # 输出目录自动加上 "_HybridRamp" 后缀以区分
    out_dir = "/share/home/2216214400/FDTD_DeepLearning/run_transformer/3_channels_input/Freq_Phase_Loss"

    # --- 训练设置 ---
    resize = 96
    seq_in = 12
    seq_out = 4
    stride = 4  # 采样步长

    batch_size = 16
    epochs = 60
    lr = 3e-4
    num_workers = 4 

    # --- 课程学习 (Curriculum Learning) ---
    warmup_epochs = 20    # 阶段1: 纯 MSE (0-20 epoch)
    ramp_epochs = 5       # 阶段2: 线性爬坡 (21-25 epoch)

    # --- Loss 权重 (目标值) ---
    w_mse = 25.0
    w_mag = 0.1           # 最终目标权重
    w_phase = 0.8         # 最终目标权重

    # --- 模型参数 ---
    base_dim = 64
    n_heads = 4
    depth = 6
    patience = 10 

# ==========================================
# 1. 混合损失函数 (支持动态权重)
# ==========================================
class HybridLoss(nn.Module):
    def __init__(self, w_mse=1.0, w_mag=0.1, w_phase=0.5):
        super().__init__()
        # 这些属性将在 train_one_epoch 中被动态修改
        self.w_mse = w_mse
        self.w_mag = w_mag
        self.w_phase = w_phase
        self.epsilon = 1e-8

    def forward(self, y_pred, y_true):
        # y_pred, y_true: [B, 1, 1, H, W]
        
        # 1. 空间域 MSE (Raw)
        loss_mse_raw = F.mse_loss(y_pred, y_true)
        
        # 转换到频域
        B, T, C, H, W = y_pred.shape
        pred_f32 = y_pred.float()
        true_f32 = y_true.float()
        
        pred_fft = torch.fft.rfft2(pred_f32.reshape(-1, C, H, W), norm='ortho')
        true_fft = torch.fft.rfft2(true_f32.reshape(-1, C, H, W), norm='ortho')
        
        # 2. 频域幅度损失 (Raw)
        mag_pred = torch.log(pred_fft.abs() + self.epsilon)
        mag_true = torch.log(true_fft.abs() + self.epsilon)
        loss_mag_raw = F.l1_loss(mag_pred, mag_true)
        
        # 3. 频域相位损失 (Raw)
        weight = true_fft.abs()
        weight = weight / (weight.mean() + self.epsilon)
        
        angle_pred = pred_fft.angle()
        angle_true = true_fft.angle()
        
        phase_dist = 1 - torch.cos(angle_pred - angle_true)
        loss_phase_raw = (phase_dist * weight).mean()
        
        # 计算加权总和
        total_loss = (self.w_mse * loss_mse_raw) + \
                     (self.w_mag * loss_mag_raw) + \
                     (self.w_phase * loss_phase_raw)
                     
        # 返回: 总损失(带梯度), 以及三个原始损失(用于日志观察)
        return total_loss, loss_mse_raw, loss_mag_raw, loss_phase_raw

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
# 3. Dataset (含归一化计算)
# ==========================================
class FDTDPhysicsDataset(Dataset):
    def __init__(self, root_dir, seq_in=12, seq_out=4, stride=4, resize=96,
                 split='train', split_ratios=(0.8, 0.1, 0.1), seed=None, norm_cache=None):
        self.root = Path(root_dir)
        self.seq_in = seq_in
        self.seq_out = seq_out
        self.stride = stride
        self.resize = resize
        self.dt = Config.dt_sim

        all_cases = sorted([p for p in self.root.glob('sim_*') if p.is_dir()])
        if not all_cases: raise FileNotFoundError(f"No cases found in {root_dir}")
        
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
                    # start_s 保证后面有足够的帧数进行自回归
                    start_s = -self.seq_in
                    end_s = T_raw - self.seq_in - self.seq_out
                    for s in range(start_s, end_s + 1, self.stride):
                        self.items.append((str(cdir), s))
                except: continue

        self.norm_cache = Path(norm_cache) if norm_cache else None
        self.mean, self.std = 0.0, 1.0  # 默认值，会被覆盖

    def set_stats(self, mean, std):
        self.mean = mean
        self.std = std

    def compute_stats_local(self):
        """计算统计量 (Rank 0 only)"""
        print("Computing mean/std from local TRAIN set sample...")
        s_sum, s_sq, count = 0.0, 0.0, 0
        sample_dirs = self.case_dirs[:50] 
        
        for cdir in sample_dirs:
            ez_path = Path(cdir) / 'Ez_data.npy'
            if not ez_path.exists(): continue
            ez = np.load(ez_path).astype(np.float64)
            s_sum += ez.sum()
            s_sq += (ez ** 2).sum()
            count += ez.size
            
        if count == 0: return 0.0, 1.0
        mean = s_sum / count
        var = max(s_sq / count - mean ** 2, 1e-8)
        print(f"Computed Stats: Mean={mean:.4f}, Std={np.sqrt(var):.4f}")
        return float(mean), float(np.sqrt(var))

    def _generate_n_map(self, H, W, r_phys, n_val):
        x = torch.linspace(0, Config.Lx, H)
        y = torch.linspace(0, Config.Ly, W)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij') 
        
        dist = torch.sqrt((grid_x - Config.ball_center_x)**2 + (grid_y - Config.ball_center_y)**2)
        n_map = torch.zeros_like(dist)
        mask = dist <= r_phys
        norm_val = (n_val - 1.0) / 2.5
        n_map[mask] = norm_val
        return n_map.unsqueeze(0) 

    def _generate_source_seq(self, start_t, total_len, f_val, H, W):
        t_idx = torch.arange(start_t, start_t + total_len, dtype=torch.float32)
        t_vals = t_idx * self.dt
        
        t0 = 1.0 / f_val
        src_vals = torch.zeros_like(t_vals)
        mask = t_vals >= 0
        t_act = t_vals[mask]
        val = torch.exp(-0.5 * ((t_act - 2 * t0) / t0) ** 2) * torch.sin(2 * math.pi * f_val * t_act)
        src_vals[mask] = val
        
        src_frames = torch.zeros(total_len, 1, H, W)
        idx_x = int(Config.source_x / Config.Lx * H)
        
        if 0 <= idx_x < H:
            y_coords = torch.linspace(0, Config.Ly, W)
            y_profile = torch.exp(-((y_coords - Config.Ly/2)**2)/(2*0.1**2))
            src_frames[:, 0, idx_x, :] = src_vals.unsqueeze(1) * y_profile.unsqueeze(0)
            
        return src_frames

    def __getitem__(self, idx):
        cdir_str, start_s = self.items[idx]
        r_val, n_val, f_val = self.case_params[cdir_str]
        total_len = self.seq_in + self.seq_out
        
        ez_mem = np.load(Path(cdir_str) / 'Ez_data.npy', mmap_mode='r')
        
        ez_seq = []
        for t in range(start_s, start_s + total_len):
            if t < 0:
                ez_seq.append(torch.zeros(1, self.resize, self.resize))
            elif t < ez_mem.shape[0]:
                raw = torch.from_numpy(ez_mem[t].astype(np.float32)).unsqueeze(0)
                raw = F.interpolate(raw.unsqueeze(0), size=self.resize, mode='bilinear', align_corners=False).squeeze(0)
                # 归一化
                ez_seq.append((raw - self.mean) / self.std)
            else:
                ez_seq.append(torch.zeros(1, self.resize, self.resize))
        
        ez_tensor = torch.stack(ez_seq, dim=0) # [16, 1, H, W]
        n_map = self._generate_n_map(self.resize, self.resize, r_val, n_val)
        src_tensor = self._generate_source_seq(start_s, total_len, f_val, self.resize, self.resize)
        
        return ez_tensor, n_map, src_tensor

    def __len__(self):
        return len(self.items)

# ==========================================
# 4. 模型定义
# ==========================================
class ConvEncoder(nn.Module):
    def __init__(self, in_ch=3, base=32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, base, 3, padding=0)
        self.conv2 = nn.Conv2d(base, base, 3, padding=0, stride=2)
        self.conv3 = nn.Conv2d(base, base*2, 3, padding=0)
        self.conv4 = nn.Conv2d(base*2, base*4, 3, padding=0, stride=2)
        self.act = nn.ReLU(inplace=True)
        self.out_ch = base*4

    def _pad_periodic_y(self, x):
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

    def predict_next(self, x_seq):
        z = self.enc(x_seq)
        z = self.tt(z)
        out = self.dec(z)
        return out[:, -1:] # 只返回最后一帧

# ==========================================
# 5. 训练逻辑 (含同步爬坡与原始日志)
# ==========================================
def train_one_epoch(model, loader, optimizer, criterion, device, scaler, epoch, rank):
    model.train()
    loader.sampler.set_epoch(epoch)
    
    # --- 动态调整 Loss 权重 (同步爬坡) ---
    alpha = 0.0
    mode_str = ""
    
    if epoch <= Config.warmup_epochs:
        # [阶段 1] 预热: 纯 MSE
        current_w_mag = 0.0
        current_w_phase = 0.0
        mode_str = "Warmup (MSE Only)"
        
    elif epoch <= Config.warmup_epochs + Config.ramp_epochs:
        # [阶段 2] 爬坡: Freq 和 Phase 同步线性增长
        progress = (epoch - Config.warmup_epochs) / Config.ramp_epochs
        alpha = min(1.0, max(0.0, progress)) # 0.0 -> 1.0
        
        current_w_mag = Config.w_mag * alpha
        current_w_phase = Config.w_phase * alpha
        mode_str = f"Ramp-up (alpha={alpha:.2f})"
        
    else:
        # [阶段 3] 全开
        current_w_mag = Config.w_mag
        current_w_phase = Config.w_phase
        alpha = 1.0
        mode_str = "Full Hybrid"

    # 设置 Loss 函数内部权重
    criterion.w_mse = Config.w_mse
    criterion.w_mag = current_w_mag
    criterion.w_phase = current_w_phase

    if rank == 0:
        print(f"--> [Epoch {epoch}] Strategy: {mode_str}")
        print(f"    Weights Used: MSE={Config.w_mse:.1f} | Mag={current_w_mag:.4f} | Phase={current_w_phase:.4f}")

    total_loss = torch.zeros(1, device=device)
    
    # 累加器: 原始损失值 (Raw Values)
    total_raw_mse = torch.zeros(1, device=device)
    total_raw_mag = torch.zeros(1, device=device)
    total_raw_pha = torch.zeros(1, device=device)
    
    count = torch.zeros(1, device=device)

    n_batches = len(loader)
    log_interval = max(1, n_batches // 10)

    for i, (ez_full, n_map, src_full) in enumerate(loader):
        ez_full, n_map, src_full = ez_full.to(device), n_map.to(device), src_full.to(device)
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda', enabled=True):
            loss_batch_weighted = 0.0
            
            # Batch 内原始损失累加
            raw_mse_sum, raw_mag_sum, raw_pha_sum = 0.0, 0.0, 0.0
            
            # 1. 构造初始输入
            n_seq_init = n_map.unsqueeze(1).expand(-1, Config.seq_in, -1, -1, -1)
            curr_input = torch.cat([ez_full[:, :Config.seq_in], n_seq_init, src_full[:, :Config.seq_in]], dim=2)

            # 2. 自回归预测
            for t in range(Config.seq_out):
                pred_ez_next = model.module.predict_next(curr_input)
                target_idx = Config.seq_in + t
                target_ez = ez_full[:, target_idx: target_idx + 1]
                
                # 计算 Loss (返回加权总和 + 原始分量)
                loss_step, l_mse_raw, l_mag_raw, l_pha_raw = criterion(pred_ez_next, target_ez)
                
                loss_batch_weighted += loss_step
                
                # 记录原始值
                raw_mse_sum += l_mse_raw
                raw_mag_sum += l_mag_raw
                raw_pha_sum += l_pha_raw
                
                # 更新输入
                next_src = src_full[:, target_idx: target_idx + 1]
                next_n = n_map.unsqueeze(1)
                next_frame = torch.cat([pred_ez_next, next_n, next_src], dim=2)
                curr_input = torch.cat([curr_input[:, 1:], next_frame], dim=1)
            
            # 平均化
            loss_final = loss_batch_weighted / Config.seq_out
            avg_raw_mse = raw_mse_sum / Config.seq_out
            avg_raw_mag = raw_mag_sum / Config.seq_out
            avg_raw_pha = raw_pha_sum / Config.seq_out

        scaler.scale(loss_final).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        bs = ez_full.size(0)
        total_loss += loss_final.item() * bs
        
        # 记录 Epoch 总和
        total_raw_mse += avg_raw_mse.item() * bs
        total_raw_mag += avg_raw_mag.item() * bs
        total_raw_pha += avg_raw_pha.item() * bs
        
        count += bs

        # 日志: 打印 Raw Values 供分析
        if rank == 0 and (i + 1) % log_interval == 0:
            print(f"[Ep {epoch}][{i+1}/{n_batches}] "
                  f"Loss:{loss_final.item():.4f} | "
                  f"RawMSE:{avg_raw_mse.item():.6f} | "
                  f"RawMag:{avg_raw_mag.item():.4f} | "
                  f"RawPha:{avg_raw_pha.item():.4f}", flush=True)

    dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_raw_mse, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_raw_mag, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_raw_pha, op=dist.ReduceOp.SUM)
    dist.all_reduce(count, op=dist.ReduceOp.SUM)
    
    # 返回 Total Loss 用于 Scheduler, Raw MSE 用于日志
    return (total_loss/count).item(), (total_raw_mse/count).item()

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = torch.zeros(1, device=device)
    count = torch.zeros(1, device=device)
    
    for ez_full, n_map, src_full in loader:
        ez_full, n_map, src_full = ez_full.to(device), n_map.to(device), src_full.to(device)
        
        with torch.amp.autocast('cuda', enabled=True):
            n_seq_init = n_map.unsqueeze(1).expand(-1, Config.seq_in, -1, -1, -1)
            curr_input = torch.cat([ez_full[:, :Config.seq_in], n_seq_init, src_full[:, :Config.seq_in]], dim=2)
            
            loss_batch = 0.0
            for t in range(Config.seq_out):
                pred_ez_next = model.module.predict_next(curr_input)
                target_idx = Config.seq_in + t
                loss_step, _, _, _ = criterion(pred_ez_next, ez_full[:, target_idx: target_idx + 1])
                
                loss_batch += loss_step
                
                next_src = src_full[:, target_idx: target_idx + 1]
                next_n = n_map.unsqueeze(1)
                next_frame = torch.cat([pred_ez_next, next_n, next_src], dim=2)
                curr_input = torch.cat([curr_input[:, 1:], next_frame], dim=1)
        
        bs = ez_full.size(0)
        total_loss += (loss_batch / Config.seq_out).item() * bs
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
        print(f"Starting AutoRegressive Hybrid Training on {world_size} GPUs.")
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

    # 2. Dataset & Norm Stats (关键步骤)
    norm_path = os.path.join(Config.out_dir, 'norm_stats.npz')
    train_set = FDTDPhysicsDataset(Config.root_dir, Config.seq_in, Config.seq_out, Config.stride, Config.resize,
                                   split='train', seed=current_run_seed, norm_cache=norm_path)
    val_set = FDTDPhysicsDataset(Config.root_dir, Config.seq_in, Config.seq_out, Config.stride, Config.resize,
                                 split='val', seed=current_run_seed, norm_cache=norm_path)
    
    # 统计量计算与同步
    if rank == 0:
        if os.path.exists(norm_path):
             try:
                 d = np.load(norm_path)
                 m, s = float(d['mean']), float(d['std'])
                 if np.isnan(m) or np.isnan(s) or np.isinf(m) or np.isinf(s):
                     print("Warning: Corrupted norm_stats. Recomputing...")
                     m, s = train_set.compute_stats_local()
                     np.savez(norm_path, mean=m, std=s)
             except:
                 m, s = train_set.compute_stats_local()
                 np.savez(norm_path, mean=m, std=s)
        else:
             m, s = train_set.compute_stats_local()
             np.savez(norm_path, mean=m, std=s)
        stats = torch.tensor([m, s], dtype=torch.float32, device=device)
    else:
        stats = torch.zeros(2, dtype=torch.float32, device=device)
    
    dist.broadcast(stats, src=0)
    mean_val, std_val = stats.tolist()
    train_set.set_stats(mean_val, std_val)
    val_set.set_stats(mean_val, std_val)

    if rank == 0:
        print(f"Stats broadcasted: Mean={mean_val:.4f}, Std={std_val:.4f}")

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

    # 5. Training Loop
    for epoch in range(1, Config.epochs + 1):
        # 【重要】当预热结束时，重置 best_loss，防止因 Loss 函数变化导致无法保存模型
        if epoch == Config.warmup_epochs + 1:
            if rank == 0:
                print(f"\n====== Warmup Finished (Ep {epoch-1}) ======")
                print(f"====== Resetting Best Loss for Hybrid Phase ======\n")
            best_loss = float('inf')
            patience_counter = 0

        start_t = time.time()
        train_loss, train_mse_raw = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, epoch, rank)
        val_loss = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        if rank == 0:
            print(f"Ep {epoch}/{Config.epochs} | Train Loss:{train_loss:.6f} | Val Loss:{val_loss:.6f} | Time:{time.time()-start_t:.1f}s", flush=True)
            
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