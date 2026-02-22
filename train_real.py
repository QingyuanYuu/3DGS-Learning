"""
train_real.py — 用真实图片训练 3D Gaussian Splatting（教学级简化版）

与 toy_3dgs_multiview.py 相比，新增了：
  1. 完整 SE(3) 相机变换（含旋转矩阵，不再是纯平移）
  2. 从 transforms.json 加载真实图像和相机位姿
  3. 正确处理 NeRF/OpenGL 坐标系约定（相机 -Z 朝前 → 翻转为 +Z 朝前）
  4. 归一化 Jacobian（适配 pixel → 归一化屏幕坐标的缩放）

复用 toy_3dgs_multiview.py 中的：
  cov3d_from_log_s, cov_propagate, render_2d_from_cov

用法:
  uv run train_real.py --scene ./data/lego --downscale 4 --steps 3000
"""

import argparse
import os
import random

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data_loader import load_nerf_dataset
from toy_3dgs_multiview import cov3d_from_log_s, cov_propagate, render_2d_from_cov


# ===========================
# 相机变换：世界坐标 → 相机坐标（CV 坐标系，+Z 朝前）
# ===========================

def world_to_cam_full(mu_w, c2w):
    """
    将 N 个世界坐标点变换到相机坐标系（+Z 朝前，即 OpenCV/渲染器约定）。

    NeRF/OpenGL 约定：相机在相机空间中朝 -Z 方向看。
    我们渲染器约定：相机朝 +Z 方向看。
    因此需要翻转 Y 和 Z 轴。

    参数:
        mu_w : [N, 3]  世界坐标
        c2w  : [4, 4]  相机到世界变换矩阵（NeRF/OpenGL 约定）

    返回:
        mu_c : [N, 3]  相机坐标（+Z 朝前）
    """
    R_c2w = c2w[:3, :3]              # [3,3] 世界坐标中的相机朝向
    t_w = c2w[:3, 3]                 # [3]   相机在世界中的位置

    R_w2c = R_c2w.T                  # 世界→相机旋转

    # X_cam_opengl = R_w2c @ (X_world - cam_pos)
    mu_c_opengl = (mu_w - t_w.unsqueeze(0)) @ R_w2c.T   # [N, 3]

    # OpenGL (+Z=朝后) → CV (+Z=朝前)：翻转 Y 和 Z
    flip = torch.tensor([1.0, -1.0, -1.0], device=mu_w.device, dtype=mu_w.dtype)
    return mu_c_opengl * flip  # [N, 3]


def cov_world_to_cam(Sigma_3d, c2w):
    """
    将 3D 协方差矩阵从世界坐标旋转到相机坐标（+Z 朝前）。

    参数:
        Sigma_3d : [N, 3, 3]  世界坐标中的协方差矩阵
        c2w      : [4, 4]     相机到世界变换矩阵

    返回:
        Sigma_c  : [N, 3, 3]  相机坐标中的协方差矩阵
    """
    R_w2c = c2w[:3, :3].T   # [3,3]

    # 翻转 Y、Z 对应的旋转矩阵（对角 [1,-1,-1]）
    S = torch.diag(
        torch.tensor([1.0, -1.0, -1.0], device=Sigma_3d.device, dtype=Sigma_3d.dtype)
    )
    # 总旋转 = 先 w2c，再 OpenGL→CV 翻转
    R_total = (S @ R_w2c).unsqueeze(0)   # [1, 3, 3]

    # Sigma_c = R @ Sigma_3d @ R^T，广播到 [N,3,3]
    return R_total @ Sigma_3d @ R_total.transpose(-1, -2)


# ===========================
# 投影：相机坐标 → 归一化屏幕坐标 [-1, 1]
# ===========================

def project_normalized(mu_c, fx, fy, cx, cy, H, W, z_min=1e-3):
    """
    将相机空间点透视投影到归一化屏幕坐标 [-1, 1]。

    步骤：
      1. 透视投影 → 像素坐标：u_px = fx * x/z + cx
      2. 归一化到 [-1, 1]：   u_norm = u_px / W * 2 - 1
    """
    x, y, z = mu_c[:, 0], mu_c[:, 1], mu_c[:, 2].clamp(min=z_min)
    u_px = fx * x / z + cx
    v_px = fy * y / z + cy
    u_norm = u_px / W * 2.0 - 1.0
    v_norm = v_px / H * 2.0 - 1.0
    return torch.stack([u_norm, v_norm], dim=-1)  # [N, 2]


def jacobian_normalized(mu_c, fx, fy, H, W, z_min=1e-3):
    """
    计算归一化投影的 Jacobian：∂(u_norm, v_norm)/∂(x, y, z)

    相比原始 jacobian() 函数，额外乘以 (2/W) 和 (2/H) 的归一化系数，
    使得 Sigma_2d 与 make_pixel_grid 的 [-1,1] 坐标系一致。

    返回: J [N, 2, 3]
    """
    x, y, z = mu_c[:, 0], mu_c[:, 1], mu_c[:, 2].clamp(min=z_min)
    N = mu_c.shape[0]
    J = torch.zeros((N, 2, 3), device=mu_c.device, dtype=mu_c.dtype)

    J[:, 0, 0] = (2.0 / W) * fx / z
    J[:, 0, 2] = (2.0 / W) * (-fx * x / z ** 2)
    J[:, 1, 1] = (2.0 / H) * fy / z
    J[:, 1, 2] = (2.0 / H) * (-fy * y / z ** 2)

    return J


# ===========================
# 单视角渲染（完整流水线）
# ===========================

def render_view_real(H, W, mu_w, log_s_3d, rgb, alpha, c2w, fx, fy, cx, cy):
    """
    用完整 SE(3) 位姿渲染单视角图像。

    数据流:
      mu_w → world_to_cam_full → mu_c
      log_s_3d → cov3d_from_log_s → Sigma_3d → cov_world_to_cam → Sigma_c
      mu_c → project_normalized → mu_2d   (归一化屏幕坐标)
      mu_c → jacobian_normalized → J
      (Sigma_c, J) → cov_propagate → Sigma_2d
      (mu_2d, Sigma_2d, rgb, alpha) → render_2d_from_cov → img [H,W,3]
    """
    mu_c     = world_to_cam_full(mu_w, c2w)
    Sigma_3d = cov3d_from_log_s(log_s_3d)
    Sigma_c  = cov_world_to_cam(Sigma_3d, c2w)
    mu_2d    = project_normalized(mu_c, fx, fy, cx, cy, H, W)
    J        = jacobian_normalized(mu_c, fx, fy, H, W)
    Sigma_2d = cov_propagate(Sigma_c, J)
    return render_2d_from_cov(H, W, mu_2d, Sigma_2d, rgb, alpha)


# torch.compile 编译渲染函数，利用 PyTorch 2.0 图优化加速
_render_compiled = torch.compile(render_view_real)


# ===========================
# 保存对比图
# ===========================

def save_comparison(pred, target, step, out_dir="outputs_real"):
    os.makedirs(out_dir, exist_ok=True)
    pred_np = pred.detach().cpu().clamp(0, 1).numpy()
    tgt_np = target.detach().cpu().clamp(0, 1).numpy()
    diff_np = (pred_np - tgt_np) * 0.5 + 0.5  # 差值可视化（灰色=0差）

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(tgt_np);   axes[0].axis("off"); axes[0].set_title("Target")
    axes[1].imshow(pred_np);  axes[1].axis("off"); axes[1].set_title(f"Pred (step {step})")
    axes[2].imshow(diff_np);  axes[2].axis("off"); axes[2].set_title("Diff")
    plt.tight_layout()

    path = os.path.join(out_dir, f"step_{step:05d}.png")
    plt.savefig(path, bbox_inches="tight", dpi=100)
    plt.close()
    print(f"  [已保存] {path}")


# ===========================
# 训练主函数
# ===========================

def train_real(
    scene_dir,
    split="train",
    downscale=4,
    N=1000,
    steps=5000,
    lr=1e-2,
    save_every=200,
):
    """
    参数:
        scene_dir  : 场景目录（含 transforms.json）
        split      : 数据集分割，默认 "train"
        downscale  : 图像下采样倍数，4 = 四分之一分辨率
        N          : 高斯球数量
        steps      : 训练步数（每步随机采样一个视角）
        lr         : 学习率
        save_every : 每隔多少步保存一次对比图
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[训练] 设备={device}，高斯数量={N}，训练步数={steps}，学习率={lr}")

    # 1. 加载数据集
    images, c2ws, intr = load_nerf_dataset(scene_dir, split=split, downscale=downscale)
    H, W = intr["H"], intr["W"]
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    M = len(images)
    print(f"[训练] 共 {M} 个视角，图像分辨率 {H}x{W}")

    # 2. 初始化可学习的高斯参数
    # 初始化在原点附近的小球内（lego 物体在世界坐标原点，半径约 0.5）
    # 比之前 [-2,2]^3 均匀随机减少了约 64x 的初始距离，收敛更快
    torch.manual_seed(42)
    mu_w     = nn.Parameter(torch.randn(N, 3, device=device) * 0.5)        # 原点附近，半径 ~0.5
    log_s_3d = nn.Parameter(torch.full((N, 3), -4.0, device=device))       # 初始更小的高斯（避免早期过度覆盖）
    rgb      = nn.Parameter(torch.randn(N, 3, device=device) * 0.1)
    alpha    = nn.Parameter(torch.zeros(N, device=device))

    opt = torch.optim.Adam([mu_w, log_s_3d, rgb, alpha], lr=lr)
    # 指数学习率衰减：5000 步后 lr 约降至初始值的 22%
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9997)

    # 3. 训练循环
    for step in range(1, steps + 1):
        # 每步随机采样一个训练视角
        idx = random.randint(0, M - 1)
        target = images[idx].to(device)  # [H, W, 3]
        c2w    = c2ws[idx].to(device)    # [4, 4]

        pred = _render_compiled(H, W, mu_w, log_s_3d, rgb, alpha, c2w, fx, fy, cx, cy)
        loss = (pred - target).abs().mean()  # L1 loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()

        # 稳定性约束：防止尺度发散
        with torch.no_grad():
            log_s_3d.clamp_(-5.0, 0.0)

        if step % 50 == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(f"  step {step:5d}/{steps} | loss={loss.item():.5f} | lr={current_lr:.2e}")

        if step % save_every == 0:
            save_comparison(pred, target, step)

    print("[训练] 完成！结果保存在 outputs_real/ 目录下。")


# ===========================
# 命令行入口
# ===========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="用真实图片训练 3DGS（教学级简化版）",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--scene", required=True,
        help="场景目录路径（包含 transforms.json 及图像文件）\n"
             "例如: --scene ./data/lego",
    )
    parser.add_argument("--split",      default="train",  help="数据集分割 (train/val/test)")
    parser.add_argument("--downscale",  type=int,   default=4,    help="图像下采样倍数（默认 4）")
    parser.add_argument("--N",          type=int,   default=1000, help="高斯球数量（默认 1000）")
    parser.add_argument("--steps",      type=int,   default=5000, help="训练步数（默认 5000）")
    parser.add_argument("--lr",         type=float, default=1e-2, help="学习率（默认 0.01）")
    parser.add_argument("--save_every", type=int,   default=200,  help="每隔多少步保存对比图（默认 200）")
    args = parser.parse_args()

    train_real(
        scene_dir  = args.scene,
        split      = args.split,
        downscale  = args.downscale,
        N          = args.N,
        steps      = args.steps,
        lr         = args.lr,
        save_every = args.save_every,
    )
