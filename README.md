# 3DGS-Learning

A step-by-step educational implementation of **3D Gaussian Splatting (3DGS)** from scratch using PyTorch. This project builds up from 2D Gaussian rendering to a full 3D training pipeline on real images, focusing on clarity and mathematical understanding over production performance.

---

## What This Project Covers

| File | What You Learn |
|---|---|
| `gs_2d_renderer.py` | 2D Gaussian rendering, soft compositing, covariance from scale+rotation |
| `gs_3d_stepA.py` | 3D→2D projection, pinhole camera, Jacobian-based covariance propagation |
| `toy_3dgs_multiview.py` | Multi-view training on synthetic data, differentiable rendering pipeline |
| `data_loader.py` | Loading real datasets in `transforms.json` format (NeRF Synthetic / instant-ngp) |
| `train_real.py` | Full SE(3) camera transforms, training on real images with GPU acceleration |

---

## Core Concepts Implemented

### Rendering Pipeline
```
3D Gaussians (μ, Σ, rgb, α)
        ↓
  world_to_cam_full()     # Full SE(3): rotation + translation (OpenGL → CV convention)
        ↓
  cov_world_to_cam()      # Rotate 3D covariance into camera space
        ↓
  project_normalized()    # Pinhole projection → normalized screen coords [-1, 1]
        ↓
  jacobian_normalized()   # ∂(u,v)/∂(x,y,z) with screen normalization factor
        ↓
  cov_propagate()         # Σ_2d = J · Σ_c · Jᵀ
        ↓
  render_2d_from_cov()    # Soft compositing via Mahalanobis distance weighting
        ↓
     Image [H, W, 3]
```

### Soft Compositing (no depth sorting)
For each pixel, all N Gaussians contribute via:
```
w_n = exp(-0.5 · (p - μ_n)ᵀ Σ⁻¹ (p - μ_n))   # Gaussian weight
a_n = sigmoid(α_n) · w_n                         # Opacity contribution
T   = exp(-Σ a_n)                                 # Transmittance
img = (1 - T) · Σ (a_n / Σa_n) · color_n        # Final color
```

### Camera Convention
The dataset uses **NeRF/OpenGL convention** (camera looks along −Z). The renderer uses **OpenCV/CV convention** (+Z forward). The `world_to_cam_full` function handles the conversion by flipping Y and Z axes after applying the world-to-camera rotation.

---

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
git clone https://github.com/QingyuanYuu/3DGS-Learning.git
cd 3DGS-Learning
uv sync
```

**Dependencies:** `torch`, `matplotlib`, `pillow`, `pyqt5`

---

## Dataset

This project supports datasets in **`transforms.json` format**, compatible with:
- [NeRF Synthetic (Blender)](https://github.com/bmild/nerf) — `camera_angle_x` + per-frame c2w matrix
- [instant-ngp](https://github.com/NVlabs/instant-ngp) — `fl_x / fl_y / cx / cy` + per-frame c2w matrix

### Download NeRF Synthetic (Lego scene)

Download manually from Google Drive (browser download bypasses quota limits):

**https://drive.google.com/file/d/18JxhpWD-4ZmuFKLzKlAw-w5PpzZxXOcG/view**

Then extract the lego scene:
```bash
unzip nerf_synthetic.zip
mkdir -p data
mv nerf_synthetic/lego data/lego
```

Expected structure:
```
data/lego/
├── transforms_train.json
├── transforms_val.json
├── transforms_test.json
└── train/
    ├── r_0.png
    ├── r_1.png
    └── ...        (100 images total)
```

---

## Running the Code

### Step A — Visualize 3D Gaussian projection (no training)
```bash
uv run gs_3d_stepA.py
```

### Step B — 2D Gaussian rendering and fitting on synthetic data
```bash
uv run gs_2d_renderer.py
```

### Step C — Multi-view 3D training on synthetic data
```bash
uv run toy_3dgs_multiview.py
```

### Step D — Training on real images
```bash
uv run train_real.py --scene ./data/lego --downscale 4
```

**Training arguments:**

| Argument | Default | Description |
|---|---|---|
| `--scene` | *(required)* | Path to scene directory containing `transforms.json` |
| `--split` | `train` | Dataset split to train on |
| `--downscale` | `4` | Downsample factor (4 = 200×200 from 800×800) |
| `--N` | `1000` | Number of Gaussians |
| `--steps` | `5000` | Training steps (one random view per step) |
| `--lr` | `0.01` | Learning rate |
| `--save_every` | `200` | Save comparison image every N steps |

Comparison images are saved to `outputs_real/step_XXXXX.png` (Target | Pred | Diff).

---

## Known Limitations (intentional simplifications)

This is a learning implementation, not a production 3DGS system. The following features from the [original paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) are intentionally omitted:

- **No adaptive densification / pruning** — Gaussian count is fixed
- **No depth sorting** — uses soft compositing instead of tile-based alpha blending
- **Diagonal 3D covariance only** — no quaternion-based rotation for 3D Gaussians
- **Random initialization** — original 3DGS initializes from COLMAP sparse point cloud
- **No CUDA rasterizer** — uses pure PyTorch (slower but transparent)

---

## References

- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023 — [paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [code](https://github.com/graphdeco-inria/gaussian-splatting)
- Mildenhall et al., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*, ECCV 2020 — [project](https://www.matthewtancik.com/nerf)
