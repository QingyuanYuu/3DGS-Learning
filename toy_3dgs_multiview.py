import math
import os
import torch
import matplotlib.pyplot as plt


# =========================
# Utils: pixel grid
# =========================
def make_pixel_grid(H, W, device):
    ys = torch.linspace(-1.0, 1.0, H, device=device)
    xs = torch.linspace(-1.0, 1.0, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1)  # [H,W,2]


# =========================
# 2D renderer from mu_2d + Sigma_2d
# (soft compositing, stable, no sorting)
# =========================
def render_2d_from_cov(H, W, mu_2d, Sigma_2d, rgb, alpha, eps=1e-8):
    """
    mu_2d:    [N,2]  in (roughly) [-1,1]
    Sigma_2d: [N,2,2] SPD
    rgb:      [N,3]  (raw, will sigmoid)
    alpha:    [N]    (raw, will sigmoid)
    return:   img [H,W,3]
    """
    device = mu_2d.device
    N = mu_2d.shape[0]
    grid = make_pixel_grid(H, W, device)  # [H,W,2]

    # Inverse covariance
    Sigma_inv = torch.linalg.inv(Sigma_2d)  # [N,2,2]

    # diff [H,W,N,2]
    diff = grid.unsqueeze(2) - mu_2d.view(1, 1, N, 2)

    # Mahalanobis distance [H,W,N]
    maha = torch.einsum("hwni,nij,hwnj->hwn", diff, Sigma_inv, diff)
    w = torch.exp(-0.5 * maha)  # [H,W,N]

    # per-gaussian alpha contribution
    a = torch.sigmoid(alpha).view(1, 1, N) * w
    a_sum = a.sum(dim=2, keepdim=True)  # [H,W,1]

    # soft transmittance
    T = torch.exp(-a_sum)  # [H,W,1]

    # normalized weights for color mixing
    w_norm = a / (a_sum + eps)  # [H,W,N]

    colors = torch.sigmoid(rgb).view(1, 1, N, 3)  # [1,1,N,3]
    rgb_mix = (w_norm.unsqueeze(-1) * colors).sum(dim=2)  # [H,W,3]

    img = (1.0 - T) * rgb_mix  # black background
    return img.clamp(0.0, 1.0)


# =========================
# 3D Gaussian: simple diagonal covariance
# (keep it minimal; later we can add 3D rotation)
# =========================
def cov3d_from_log_s(log_s_3d):
    """
    log_s_3d: [N,3] -> Sigma_3d: [N,3,3] diagonal SPD
    """
    s = torch.exp(log_s_3d).clamp(min=1e-4)
    Sigma = torch.zeros((log_s_3d.shape[0], 3, 3), device=log_s_3d.device, dtype=log_s_3d.dtype)
    Sigma[:, 0, 0] = s[:, 0] ** 2
    Sigma[:, 1, 1] = s[:, 1] ** 2
    Sigma[:, 2, 2] = s[:, 2] ** 2
    return Sigma


# =========================
# Camera transform (world -> camera)
# Minimal: R = I, only translation
# camera located at C in world coords:
# X_cam = X_world - C
# =========================
def world_to_cam(mu_w, cam_C):
    return mu_w - cam_C.view(1, 3)


# =========================
# Pinhole projection (normalized)
# u = fx * x/z, v = fy * y/z
# =========================
def project(mu_c, fx=1.2, fy=1.2, z_min=1e-3):
    x, y, z = mu_c[:, 0], mu_c[:, 1], mu_c[:, 2].clamp(min=z_min)
    u = fx * x / z
    v = fy * y / z
    return torch.stack([u, v], dim=-1)


def jacobian(mu_c, fx=1.2, fy=1.2, z_min=1e-3):
    x, y, z = mu_c[:, 0], mu_c[:, 1], mu_c[:, 2].clamp(min=z_min)
    N = mu_c.shape[0]
    J = torch.zeros((N, 2, 3), device=mu_c.device, dtype=mu_c.dtype)

    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * x / (z ** 2)

    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * y / (z ** 2)
    return J


def cov_propagate(Sigma_3d, J):
    # Sigma_2d = J Σ J^T
    return J @ Sigma_3d @ J.transpose(-1, -2)


# =========================
# Render one view from 3D gaussians
# =========================
def render_view(H, W, mu_w, log_s_3d, rgb, alpha, cam_C, fx=1.2, fy=1.2):
    mu_c = world_to_cam(mu_w, cam_C)                 # [N,3]
    Sigma_3d = cov3d_from_log_s(log_s_3d)            # [N,3,3]
    mu_2d = project(mu_c, fx=fx, fy=fy)              # [N,2]
    J = jacobian(mu_c, fx=fx, fy=fy)                 # [N,2,3]
    Sigma_2d = cov_propagate(Sigma_3d, J)            # [N,2,2]
    img = render_2d_from_cov(H, W, mu_2d, Sigma_2d, rgb, alpha)
    return img


# =========================
# Synthetic "materials" generator
# =========================
@torch.no_grad()
def make_synthetic_materials(device, H=128, W=128, N=60):
    """
    Returns:
      cameras: list of cam centers [3]
      targets: list of target images [H,W,3]
      gt_params: dict of GT gaussian params
    """
    torch.manual_seed(7)

    # Two cameras with baseline along x
    cam0 = torch.tensor([0.0, 0.0, 0.0], device=device)
    cam1 = torch.tensor([0.35, 0.0, 0.0], device=device)  # baseline
    cameras = [cam0, cam1]

    # Ground-truth 3D gaussians in front of cameras
    mu_w = (torch.rand(N, 3, device=device) * 2 - 1) * 0.8
    mu_w[:, 2] += 2.5  # make z positive (in front)

    log_s_3d = torch.randn(N, 3, device=device) * 0.15 - 2.1  # small
    rgb = torch.randn(N, 3, device=device) * 0.8
    alpha = torch.randn(N, device=device) * 0.4 + 2.2

    targets = []
    for C in cameras:
        img = render_view(H, W, mu_w, log_s_3d, rgb, alpha, cam_C=C)
        targets.append(img)

    gt_params = dict(mu_w=mu_w, log_s_3d=log_s_3d, rgb=rgb, alpha=alpha)
    return cameras, targets, gt_params


def save_materials_png(targets, out_dir="materials_out"):
    os.makedirs(out_dir, exist_ok=True)
    for i, img in enumerate(targets):
        path = os.path.join(out_dir, f"view{i}_target.png")
        plt.imsave(path, img.detach().cpu().numpy())
    print(f"[Saved] targets -> {out_dir}/view*_target.png")


# =========================
# Train: optimize mu_w, log_s_3d, rgb, alpha from scratch
# =========================
def train_multiview(device, H=128, W=128, N=60, steps=800, lr=3e-2, save_targets=True):
    cameras, targets, gt = make_synthetic_materials(device, H=H, W=W, N=N)

    if save_targets:
        save_materials_png(targets)

    # --- init learnable params (random) ---
    torch.manual_seed(123)
    mu_w = torch.nn.Parameter((torch.rand(N, 3, device=device) * 2 - 1) * 0.5)
    mu_w.data[:, 2] += 2.0  # in front, but not perfect

    log_s_3d = torch.nn.Parameter(torch.randn(N, 3, device=device) * 0.2 - 2.0)
    rgb = torch.nn.Parameter(torch.randn(N, 3, device=device) * 0.2)
    alpha = torch.nn.Parameter(torch.zeros(N, device=device))

    opt = torch.optim.Adam([mu_w, log_s_3d, rgb, alpha], lr=lr)

    for it in range(steps):
        opt.zero_grad(set_to_none=True)

        loss = 0.0
        preds = []
        for C, tgt in zip(cameras, targets):
            pred = render_view(H, W, mu_w, log_s_3d, rgb, alpha, cam_C=C)
            preds.append(pred)
            loss = loss + (pred - tgt).abs().mean()  # L1 per view

        loss.backward()
        opt.step()

        # Simple stabilizers (engineering sanity)
        with torch.no_grad():
            # keep z positive-ish
            mu_w[:, 2].clamp_(0.3, 5.0)
            # keep scales reasonable
            log_s_3d.clamp_(-4.0, 0.0)

        if (it + 1) % 50 == 0:
            print(f"iter {it+1:4d} | loss = {loss.item():.5f}")

    # visualize results
    with torch.no_grad():
        fig = plt.figure(figsize=(10, 4))
        for i in range(len(cameras)):
            plt.subplot(2, len(cameras), i + 1)
            plt.imshow(targets[i].detach().cpu().numpy())
            plt.axis("off")
            plt.title(f"Target view{i}")

            plt.subplot(2, len(cameras), len(cameras) + i + 1)
            plt.imshow(preds[i].detach().cpu().numpy())
            plt.axis("off")
            plt.title(f"Pred view{i}")
        plt.tight_layout()
        plt.show()

    return dict(cameras=cameras, targets=targets, gt=gt, learned=dict(mu_w=mu_w, log_s_3d=log_s_3d, rgb=rgb, alpha=alpha))


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_multiview(device, H=128, W=128, N=60, steps=800, lr=3e-2, save_targets=True)