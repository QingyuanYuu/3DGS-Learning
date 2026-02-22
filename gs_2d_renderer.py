import math
import torch
import matplotlib.pyplot as plt


def make_pixel_grid(H: int, W: int, device):
    """Return pixel centers in normalized coords [-1,1], shape [H,W,2]."""
    ys = torch.linspace(-1.0, 1.0, H, device=device)
    xs = torch.linspace(-1.0, 1.0, W, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1)  # [H,W,2]


def cov_from_scale_rot(log_s: torch.Tensor, theta: torch.Tensor):
    """
    2D covariance from axis-aligned scales and rotation.
    log_s: [N,2]  -> scales = exp(log_s) (positive)
    theta: [N]    -> rotation angle (rad)
    Return Sigma: [N,2,2], SPD
    """
    s = torch.exp(log_s).clamp(min=1e-4)  # [N,2]
    c = torch.cos(theta)
    s_ = torch.sin(theta)
    R = torch.stack(
        [
            torch.stack([c, -s_], dim=-1),
            torch.stack([s_,  c], dim=-1),
        ],
        dim=-2
    )  # [N,2,2]
    D = torch.zeros((log_s.shape[0], 2, 2), device=log_s.device, dtype=log_s.dtype)
    D[:, 0, 0] = s[:, 0] ** 2
    D[:, 1, 1] = s[:, 1] ** 2
    Sigma = R @ D @ R.transpose(-1, -2)
    return Sigma


def render_2d_gaussians(
    H: int,
    W: int,
    mu: torch.Tensor,         # [N,2] in [-1,1]
    log_s: torch.Tensor,      # [N,2]
    theta: torch.Tensor,      # [N]
    rgb: torch.Tensor,        # [N,3] in [0,1] (we'll sigmoid)
    alpha: torch.Tensor,      # [N] (we'll sigmoid)
    bg_rgb=(0.0, 0.0, 0.0),
    eps: float = 1e-8,
):
    """
    Vectorized 2D Gaussian splatting renderer (soft compositing).
    Returns image [H,W,3].
    """
    device = mu.device
    grid = make_pixel_grid(H, W, device)  # [H,W,2]
    N = mu.shape[0]

    Sigma = cov_from_scale_rot(log_s, theta)                 # [N,2,2]
    Sigma_inv = torch.linalg.inv(Sigma)                      # [N,2,2]

    # diff: [H,W,N,2]
    diff = grid.unsqueeze(2) - mu.view(1, 1, N, 2)

    # Mahalanobis distance: diff^T Sigma_inv diff
    # einsum: (..i) (nij) (..j) -> ..
    maha = torch.einsum("hwni,nij,hwnj->hwn", diff, Sigma_inv, diff)  # [H,W,N]
    w = torch.exp(-0.5 * maha)  # [H,W,N]

    a = torch.sigmoid(alpha).view(1, 1, N) * w  # [H,W,N]
    a_sum = a.sum(dim=2, keepdim=True)          # [H,W,1]

    # Soft transmittance (stable, no sorting)
    T = torch.exp(-a_sum)                       # [H,W,1]
    weight_norm = a / (a_sum + eps)             # [H,W,N]

    colors = torch.sigmoid(rgb).view(1, 1, N, 3)        # [1,1,N,3]
    rgb_mix = (weight_norm.unsqueeze(-1) * colors).sum(dim=2)  # [H,W,3]

    bg = torch.tensor(bg_rgb, device=device, dtype=rgb_mix.dtype).view(1, 1, 3)
    img = T * bg + (1.0 - T) * rgb_mix
    return img.clamp(0.0, 1.0)


def demo_static():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    H, W = 256, 256
    N = 40

    mu = (torch.rand(N, 2, device=device) * 2 - 1) * 0.8
    log_s = torch.randn(N, 2, device=device) * 0.2 - 2.0  # small blobs
    theta = torch.rand(N, device=device) * 2 * math.pi
    rgb = torch.randn(N, 3, device=device)
    alpha = torch.randn(N, device=device) * 0.5 + 2.0

    img = render_2d_gaussians(H, W, mu, log_s, theta, rgb, alpha)
    img_np = img.detach().cpu().numpy()

    plt.figure()
    plt.imshow(img_np)
    plt.axis("off")
    plt.title("2D Gaussian Renderer (soft compositing)")
    plt.show()


def demo_fit_target(steps=500, lr=5e-2):
    """
    Tiny "training" demo: learn Gaussians to match a synthetic target image.
    This helps you understand gradients & how params move.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1)

    H, W = 128, 128
    N = 30

    # --- make target by sampling "ground truth" gaussians ---
    with torch.no_grad():
        mu_gt = (torch.rand(N, 2, device=device) * 2 - 1) * 0.8
        log_s_gt = torch.randn(N, 2, device=device) * 0.15 - 2.1
        theta_gt = torch.rand(N, device=device) * 2 * math.pi
        rgb_gt = torch.randn(N, 3, device=device)
        alpha_gt = torch.randn(N, device=device) * 0.5 + 2.0
        target = render_2d_gaussians(H, W, mu_gt, log_s_gt, theta_gt, rgb_gt, alpha_gt).detach()

    # --- init learnable params ---
    mu = torch.nn.Parameter((torch.rand(N, 2, device=device) * 2 - 1) * 0.5)
    log_s = torch.nn.Parameter(torch.randn(N, 2, device=device) * 0.2 - 2.0)
    theta = torch.nn.Parameter(torch.rand(N, device=device) * 2 * math.pi)
    rgb = torch.nn.Parameter(torch.randn(N, 3, device=device) * 0.1)
    alpha = torch.nn.Parameter(torch.zeros(N, device=device))

    opt = torch.optim.Adam([mu, log_s, theta, rgb, alpha], lr=lr)

    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = render_2d_gaussians(H, W, mu, log_s, theta, rgb, alpha)
        loss = (pred - target).abs().mean()  # L1
        loss.backward()
        opt.step()

        # keep μ inside view to avoid drifting out
        with torch.no_grad():
            mu.clamp_(-1.0, 1.0)

        if (it + 1) % 50 == 0:
            print(f"iter {it+1:4d} | loss = {loss.item():.5f}")

    # visualize
    pred_np = pred.detach().cpu().numpy()
    tgt_np = target.detach().cpu().numpy()

    plt.figure(figsize=(9, 3))
    plt.subplot(1, 3, 1); plt.imshow(tgt_np); plt.axis("off"); plt.title("Target")
    plt.subplot(1, 3, 2); plt.imshow(pred_np); plt.axis("off"); plt.title("Pred")
    plt.subplot(1, 3, 3); plt.imshow((pred_np - tgt_np) * 0.5 + 0.5); plt.axis("off"); plt.title("Diff (vis)")
    plt.show()


if __name__ == "__main__":
    demo_static()
    # demo_fit_target(steps=400, lr=5e-2)