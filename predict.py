import os
import time
import math
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from tqdm import tqdm


# ==========================================
# 1. 本地配置参数
# ==========================================
class LocalConfig:
    # --- 路径设置 (请修改此处) ---
    DATA_DIR = r"E:\桌面\FDTD_test\fdtd_simulations_cluster"  # 测试数据文件夹
    MODEL_PATH = r"E:\桌面\FDTD_test\Freq_Phase_Loss\best_model.pth"  # 训练好的模型路径
    NORM_PATH = r"E:\桌面\FDTD_test\Freq_Phase_Loss\norm_stats.npz"  # 归一化参数路径
    OUTPUT_DIR = r"E:\桌面\FDTD_test\Freq_Phase_Loss\results"  # 结果输出路径

    # --- 物理参数 (必须与训练代码一致) ---
    Lx, Ly = 4.0, 4.0
    dt_sim = 0.01
    source_x = 0.1
    ball_center_x = 1.0
    ball_center_y = 2.0

    # --- 模型与推理设置 ---
    resize = 96  # 图片大小
    seq_in = 12  # 输入帧数
    base_dim = 64  # 模型参数 (需与训练一致)
    n_heads = 4
    depth = 6

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. 模型定义 (保持不变)
# ==========================================
class ConvEncoder(nn.Module):
    def __init__(self, in_ch=3, base=32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, base, 3, padding=0)
        self.conv2 = nn.Conv2d(base, base, 3, padding=0, stride=2)
        self.conv3 = nn.Conv2d(base, base * 2, 3, padding=0)
        self.conv4 = nn.Conv2d(base * 2, base * 4, 3, padding=0, stride=2)
        self.act = nn.ReLU(inplace=True)
        self.out_ch = base * 4

    def _pad_periodic_y(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        x = F.pad(x, (0, 0, 1, 1), mode='constant', value=0)
        return x

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        x = self._pad_periodic_y(x);
        x = self.act(self.conv1(x))
        x = self._pad_periodic_y(x);
        x = self.act(self.conv2(x))
        x = self._pad_periodic_y(x);
        x = self.act(self.conv3(x))
        x = self._pad_periodic_y(x);
        z = self.act(self.conv4(x))
        _, C2, H2, W2 = z.shape
        return z.reshape(B, T, C2, H2, W2)


class TemporalTransformer(nn.Module):
    def __init__(self, channels, nheads=4, depth=4):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=channels, nhead=nheads, dim_feedforward=channels * 2,
            dropout=0.1, batch_first=True, norm_first=True, activation='gelu'
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.proj = nn.Linear(channels, channels)

    def forward(self, z):
        B, T, C, H, W = z.shape
        q = z.permute(0, 3, 4, 1, 2).contiguous().view(B * H * W, T, C)
        q = self.enc(q)
        q = self.proj(q)
        return q.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).contiguous()


class ConvDecoder(nn.Module):
    def __init__(self, out_ch=1, base=32):
        super().__init__()
        Cb = base * 4
        self.conv1 = nn.Conv2d(Cb, base * 2, 3, padding=0)
        self.up1 = nn.ConvTranspose2d(base * 2, base * 2, 4, 2, 1)
        self.conv2 = nn.Conv2d(base * 2, base, 3, padding=0)
        self.up2 = nn.ConvTranspose2d(base, base, 4, 2, 1)
        self.conv3 = nn.Conv2d(base, out_ch, 3, padding=0)
        self.act = nn.ReLU(inplace=True)

    def _pad_periodic_y(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode='circular')
        x = F.pad(x, (0, 0, 1, 1), mode='constant', value=0)
        return x

    def forward(self, z):
        B, T, C, H, W = z.shape
        z = z.reshape(B * T, C, H, W)
        z = self._pad_periodic_y(z);
        z = self.act(self.conv1(z))
        z = self.act(self.up1(z))
        z = self._pad_periodic_y(z);
        z = self.act(self.conv2(z))
        z = self.act(self.up2(z))
        z = self._pad_periodic_y(z);
        out = self.conv3(z)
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
        return out[:, -1:]

    # ==========================================


# 3. 物理辅助生成函数
# ==========================================
def generate_n_map(H, W, r_phys, n_val):
    """生成介质分布图"""
    x = torch.linspace(0, LocalConfig.Lx, H)
    y = torch.linspace(0, LocalConfig.Ly, W)
    grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')

    dist = torch.sqrt((grid_x - LocalConfig.ball_center_x) ** 2 + (grid_y - LocalConfig.ball_center_y) ** 2)
    n_map = torch.zeros_like(dist)
    mask = dist <= r_phys
    norm_val = (n_val - 1.0) / 2.5
    n_map[mask] = norm_val
    return n_map.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]


def generate_source_seq(start_t, total_len, f_val, H, W):
    """生成高斯源序列。注意：如果时间 t < 0，代码会自动生成0值。"""
    # 这里的 start_t 可能是负数（例如 -12），t_vals 也会是负数
    t_idx = torch.arange(start_t, start_t + total_len, dtype=torch.float32)
    t_vals = t_idx * LocalConfig.dt_sim

    t0 = 1.0 / f_val
    src_vals = torch.zeros_like(t_vals)

    # 物理约束：只有 t >= 0 才有源信号
    mask = t_vals >= 0
    t_act = t_vals[mask]

    if len(t_act) > 0:
        val = torch.exp(-0.5 * ((t_act - 2 * t0) / t0) ** 2) * torch.sin(2 * math.pi * f_val * t_act)
        src_vals[mask] = val

    src_frames = torch.zeros(total_len, 1, H, W)
    idx_x = int(LocalConfig.source_x / LocalConfig.Lx * H)

    if 0 <= idx_x < H:
        y_coords = torch.linspace(0, LocalConfig.Ly, W)
        y_profile = torch.exp(-((y_coords - LocalConfig.Ly / 2) ** 2) / (2 * 0.1 ** 2))
        src_frames[:, 0, idx_x, :] = src_vals.unsqueeze(1) * y_profile.unsqueeze(0)

    return src_frames.unsqueeze(0)  # [1, T, 1, H, W]


def parse_params(dirname):
    pat_r = re.compile(r"r([\d\.]+)")
    pat_n = re.compile(r"n([\d\.]+)")
    pat_f = re.compile(r"f([\d\.]+)")
    try:
        r_val = float(pat_r.search(dirname).group(1))
        n_val = float(pat_n.search(dirname).group(1))
        f_val = float(pat_f.search(dirname).group(1))
    except:
        r_val, n_val, f_val = 0.4, 2.0, 2.0
    return r_val, n_val, f_val


# ==========================================
# 4. 可视化函数
# ==========================================
def visualize_fields(ez_true, ez_pred, times, out_dir,
                     circle_center, circle_r,
                     vmin_field=-0.5, vmax_field=0.5):
    os.makedirs(out_dir, exist_ok=True)
    n_frames = ez_pred.shape[0]
    H, W = ez_pred.shape[1:]
    extent = [0, W, 0, H]

    for i in range(n_frames):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        t_now = times[i]

        # --- 真值 ---
        im1 = axes[0].imshow(ez_true[i].T, extent=extent, origin="lower",
                             cmap="RdBu_r", vmin=vmin_field, vmax=vmax_field)
        axes[0].add_patch(Circle(circle_center, circle_r, color="gray",
                                 fill=False, linestyle="--", linewidth=2))
        axes[0].set_title(f"True E-field (t={t_now:.2f}s)")
        plt.colorbar(im1, ax=axes[0]).set_label("E")

        # --- 预测 ---
        im2 = axes[1].imshow(ez_pred[i].T, extent=extent, origin="lower",
                             cmap="RdBu_r", vmin=vmin_field, vmax=vmax_field)
        axes[1].add_patch(Circle(circle_center, circle_r, color="gray",
                                 fill=False, linestyle="--", linewidth=2))
        axes[1].set_title(f"Predicted (t={t_now:.2f}s)")
        plt.colorbar(im2, ax=axes[1]).set_label("E")

        # --- 误差 ---
        err = np.abs(ez_pred[i] - ez_true[i])
        vmax_err = max(1e-6, np.max(err))
        im3 = axes[2].imshow(err.T, extent=extent, origin="lower",
                             cmap="jet", vmin=0, vmax=vmax_err)
        axes[2].add_patch(Circle(circle_center, circle_r, color="white",
                                 fill=False, linestyle="--", linewidth=2))
        axes[2].set_title(f"|Error|")
        cbar3 = plt.colorbar(im3, ax=axes[2])
        cbar3.ax.text(1.05, 0.5, f"max={vmax_err:.2e}",
                      rotation=90, transform=cbar3.ax.transAxes,
                      ha="left", va="center", fontsize=10)

        plt.suptitle(f"Frame {i}/{n_frames}", fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"frame_{i:03d}.png"), dpi=100)
        plt.close()


# ==========================================
# 5. 主预测流程 (冷启动 + 纯自回归)
# ==========================================
def main():
    os.makedirs(LocalConfig.OUTPUT_DIR, exist_ok=True)
    print(f"[Predict] Device: {LocalConfig.device}")

    # 1. 模型加载
    try:
        checkpoint = torch.load(LocalConfig.MODEL_PATH, map_location=LocalConfig.device, weights_only=False)
        state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model = PhysicsSTTransformer(base=LocalConfig.base_dim,
                                 nheads=LocalConfig.n_heads,
                                 depth=LocalConfig.depth).to(LocalConfig.device)

    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.eval()

    # 2. 归一化参数加载
    if os.path.exists(LocalConfig.NORM_PATH):
        d = np.load(LocalConfig.NORM_PATH)
        mean, std = float(d["mean"]), float(d["std"])
        print(f"[Predict] Stats loaded: Mean={mean:.4f}, Std={std:.4f}")
    else:
        print("[Error] Norm stats not found! Using default.")
        mean, std = 0.0, 1.0

    # 3. 扫描数据
    if not os.path.exists(LocalConfig.DATA_DIR):
        print(f"[Error] No data dir: {LocalConfig.DATA_DIR}")
        return
    sim_dirs = sorted([p for p in os.listdir(LocalConfig.DATA_DIR)
                       if os.path.isdir(os.path.join(LocalConfig.DATA_DIR, p)) and p.startswith("sim_")])
    print(f"[Predict] Found {len(sim_dirs)} cases.")

    # 像素换算
    Nx, Ny = 201, 201
    px_per_um = Nx / LocalConfig.Lx
    circle_center_fixed = (LocalConfig.ball_center_x * px_per_um, LocalConfig.ball_center_y * px_per_um)

    # 4. 预测循环
    for sim in tqdm(sim_dirs, desc="Predicting"):
        cdir = os.path.join(LocalConfig.DATA_DIR, sim)
        ez_path = os.path.join(cdir, "Ez_data.npy")
        if not os.path.exists(ez_path): continue

        r_val, n_val, f_val = parse_params(sim)
        circle_r_fixed = r_val * px_per_um

        # ----------------------------------------------------
        # 加载 Ground Truth (仅用于对比和长度参考)
        # ----------------------------------------------------
        ez_true_raw = np.load(ez_path)  # [T, H, W]
        T_total, H_orig, W_orig = ez_true_raw.shape

        # ----------------------------------------------------
        # 构造冷启动输入 (Cold Start Input)
        # ----------------------------------------------------
        # 物理上的 "0" 对应的归一化数值
        zero_val = (0.0 - mean) / std

        # 初始化 buffer: [1, 12, 1, 96, 96]，填满 "物理0"
        # 对应时间范围: t = -12, -11, ..., -1
        current_input_seq = torch.full((1, LocalConfig.seq_in, 1, LocalConfig.resize, LocalConfig.resize),
                                       zero_val, device=LocalConfig.device, dtype=torch.float32)

        # 预先计算 n_map (静态)
        n_map_tensor = generate_n_map(LocalConfig.resize, LocalConfig.resize, r_val, n_val).to(LocalConfig.device)

        preds_buffer = []  # 存储所有时刻预测结果 [T_total]

        # ----------------------------------------------------
        # 完全自回归循环 (t = 0 到 T_total-1)
        # ----------------------------------------------------
        for t in range(T_total):
            # 1. 生成源项 Source
            # 我们需要输入窗口对应的时间段: [t - 12, t - 1]
            # generate_source_seq 会自动把 t<0 的部分置 0
            start_t_window = t - LocalConfig.seq_in
            src_seq = generate_source_seq(start_t_window, LocalConfig.seq_in, f_val,
                                          LocalConfig.resize, LocalConfig.resize).to(LocalConfig.device)

            # 2. 介质 N
            n_seq = n_map_tensor.unsqueeze(1).expand(-1, LocalConfig.seq_in, -1, -1, -1)

            # 3. 拼接: Ez(Past) + N + Source
            # current_input_seq 始终保持最新的 12 帧
            model_input = torch.cat([current_input_seq, n_seq, src_seq], dim=2)  # [1, 12, 3, 96, 96]

            # 4. 预测下一帧 (Frame t)
            with torch.no_grad():
                pred_next_frame = model.predict_next(model_input)  # [1, 1, 1, 96, 96]

            # 5. 保存结果 (放入CPU列表)
            preds_buffer.append(pred_next_frame.cpu())

            # 6. 更新 Buffer (扔掉最旧一帧，加入新预测的一帧)
            current_input_seq = torch.cat([current_input_seq[:, 1:], pred_next_frame], dim=1)

        # ----------------------------------------------------
        # 后处理与保存
        # ----------------------------------------------------
        # 拼接所有预测帧 [1, T, 1, 96, 96]
        preds_tensor = torch.cat(preds_buffer, dim=1)

        # 上采样回原始分辨率 201x201
        preds_up = F.interpolate(preds_tensor.reshape(-1, 1, LocalConfig.resize, LocalConfig.resize),
                                 size=(H_orig, W_orig), mode='bilinear', align_corners=False)

        # 转为 Numpy 并反归一化
        preds_final = preds_up.squeeze(1).numpy()  # [T, H, W]
        preds_final = preds_final * std + mean

        # 计算误差
        error = preds_final - ez_true_raw

        # ----------------------------------------------------
        # 绘图与导出
        # ----------------------------------------------------
        dt = LocalConfig.dt_sim
        times = np.arange(T_total) * dt

        # 采样画图
        idx_05s = np.arange(0, T_total, int(0.5 / dt))
        idx_01s = np.arange(0, min(T_total, int(1.0 / dt)), int(0.1 / dt))
        idx_all = np.unique(np.concatenate([idx_05s, idx_01s]))

        out_dir_sim = os.path.join(LocalConfig.OUTPUT_DIR, sim)
        visualize_fields(ez_true_raw[idx_all], preds_final[idx_all], times[idx_all],
                         out_dir_sim, circle_center=circle_center_fixed, circle_r=circle_r_fixed)

        np.save(os.path.join(out_dir_sim, "Ez_pred.npy"), preds_final.astype(np.float32))
        np.save(os.path.join(out_dir_sim, "error.npy"), error.astype(np.float32))

        mse = np.mean(error ** 2)
        with open(os.path.join(out_dir_sim, "error_stats.txt"), "w") as f:
            f.write(f"MSE: {mse:.6e}\n")

    print("[Predict] Done.")


if __name__ == "__main__":
    main()