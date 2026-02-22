import math
import torch
import matplotlib.pyplot as plt


# ===========================
# 2D 部分（和之前类似）
# ===========================

def make_pixel_grid(H, W, device):
    ys = torch.linspace(-1.0, 1.0, H, device=device)
    xs = torch.linspace(-1.0, 1.0, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1)


def render_2d_from_cov(
    H, W,
    mu_2d,           # [N,2]
    Sigma_2d,        # [N,2,2]
    rgb,             # [N,3]
    alpha,           # [N]
    eps=1e-8
):
    device = mu_2d.device
    N = mu_2d.shape[0]
    grid = make_pixel_grid(H, W, device)

    Sigma_inv = torch.linalg.inv(Sigma_2d)

    diff = grid.unsqueeze(2) - mu_2d.view(1, 1, N, 2)

    maha = torch.einsum("hwni,nij,hwnj->hwn", diff, Sigma_inv, diff)
    w = torch.exp(-0.5 * maha)

    a = torch.sigmoid(alpha).view(1, 1, N) * w
    a_sum = a.sum(dim=2, keepdim=True)

    T = torch.exp(-a_sum)
    weight_norm = a / (a_sum + eps)

    colors = torch.sigmoid(rgb).view(1, 1, N, 3)
    rgb_mix = (weight_norm.unsqueeze(-1) * colors).sum(dim=2)

    img = (1 - T) * rgb_mix
    return img.clamp(0, 1)


# ===========================
# 3D Gaussian 核心
# ===========================

def cov3d_from_scale(log_s):
    """
    各向异性 3D 协方差（先做简单对角版本）
    """
    s = torch.exp(log_s).clamp(min=1e-4)
    D = torch.zeros(log_s.shape[0], 3, 3, device=log_s.device)
    D[:, 0, 0] = s[:, 0] ** 2
    D[:, 1, 1] = s[:, 1] ** 2
    D[:, 2, 2] = s[:, 2] ** 2
    return D


def project_pinhole(mu_3d, fx=1.0, fy=1.0):
    """
    透视投影
    mu_3d: [N,3]
    返回 mu_2d: [N,2]
    """
    x = mu_3d[:, 0]
    y = mu_3d[:, 1]
    z = mu_3d[:, 2].clamp(min=1e-4)

    u = fx * x / z
    v = fy * y / z

    return torch.stack([u, v], dim=-1)


def compute_jacobian(mu_3d, fx=1.0, fy=1.0):
    """
    Jacobian of perspective projection
    返回 [N,2,3]
    """
    x = mu_3d[:, 0]
    y = mu_3d[:, 1]
    z = mu_3d[:, 2].clamp(min=1e-4)

    N = mu_3d.shape[0]
    J = torch.zeros(N, 2, 3, device=mu_3d.device)

    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * x / (z ** 2)

    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * y / (z ** 2)

    return J


def propagate_covariance(Sigma_3d, J):
    """
    Sigma_2d = J Σ J^T
    """
    return J @ Sigma_3d @ J.transpose(-1, -2)


# ===========================
# Demo
# ===========================

def demo_3d():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    H, W = 256, 256
    N = 50

    # 随机 3D Gaussian
    mu_3d = torch.rand(N, 3, device=device) * 2 - 1
    mu_3d[:, 2] += 2.5  # 保证在相机前方

    log_s = torch.randn(N, 3, device=device) * 0.2 - 2.0
    rgb = torch.randn(N, 3, device=device)
    alpha = torch.randn(N, device=device) + 2.0

    # 构造 3D 协方差
    Sigma_3d = cov3d_from_scale(log_s)

    # 投影均值
    mu_2d = project_pinhole(mu_3d, fx=1.2, fy=1.2)

    # 计算 Jacobian
    J = compute_jacobian(mu_3d, fx=1.2, fy=1.2)

    # 协方差传播
    Sigma_2d = propagate_covariance(Sigma_3d, J)

    # 渲染
    img = render_2d_from_cov(H, W, mu_2d, Sigma_2d, rgb, alpha)

    plt.figure()
    plt.imshow(img.detach().cpu().numpy())
    plt.axis("off")
    plt.title("3D Gaussian Projection")
    plt.show()


if __name__ == "__main__":
    demo_3d()