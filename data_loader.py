"""
data_loader.py — 加载 transforms.json 格式的 NeRF 数据集

兼容:
  - NeRF Synthetic (Blender) 格式: camera_angle_x + c2w 矩阵
  - instant-ngp 格式: fl_x / fl_y / cx / cy + c2w 矩阵

使用示例:
  images, c2ws, intrinsics = load_nerf_dataset("./data/lego", split="train", downscale=4)
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_nerf_dataset(scene_dir, split="train", downscale=4):
    """
    加载 transforms.json 格式数据集。

    参数:
        scene_dir : 场景目录，包含 transforms.json 或 transforms_{split}.json
        split     : 数据集分割，"train" / "test" / "val"
        downscale : 图像缩放倍数（4 → 原始分辨率的 1/4）

    返回:
        images      : Tensor [M, H, W, 3]  float32 in [0, 1]，黑色背景
        c2ws        : Tensor [M, 4, 4]     相机到世界变换矩阵（OpenGL 坐标系）
        intrinsics  : dict {fx, fy, cx, cy, H, W}（已按 downscale 缩放）
    """
    scene_dir = Path(scene_dir)

    # 依次尝试 transforms_{split}.json 和 transforms.json
    json_path = scene_dir / f"transforms_{split}.json"
    if not json_path.exists():
        json_path = scene_dir / "transforms.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"找不到 transforms JSON 文件，已搜索：\n"
            f"  {scene_dir / f'transforms_{split}.json'}\n"
            f"  {scene_dir / 'transforms.json'}"
        )

    with open(json_path, "r") as f:
        meta = json.load(f)

    frames = meta["frames"]
    if len(frames) == 0:
        raise ValueError(f"{json_path} 中没有 frames")

    # ---- 读取第一张图，确定原始分辨率 ----
    first_img_path = _resolve_img_path(scene_dir, frames[0]["file_path"])
    sample = Image.open(first_img_path)
    W_orig, H_orig = sample.size
    H_new = H_orig // downscale
    W_new = W_orig // downscale

    # ---- 计算相机内参 ----
    if "fl_x" in meta:
        # instant-ngp 格式，直接读取
        fx = meta["fl_x"] / downscale
        fy = meta["fl_y"] / downscale
        cx = meta.get("cx", W_orig / 2.0) / downscale
        cy = meta.get("cy", H_orig / 2.0) / downscale
    elif "camera_angle_x" in meta:
        # NeRF Synthetic 格式，从水平视角计算 fx
        fov_x = float(meta["camera_angle_x"])
        fx = W_new / (2.0 * math.tan(fov_x / 2.0))
        fy = fx
        cx = W_new / 2.0
        cy = H_new / 2.0
    else:
        raise ValueError("transforms.json 中找不到相机内参（fl_x 或 camera_angle_x）")

    # ---- 加载所有图像和位姿 ----
    images_list = []
    c2ws_list = []

    for i, frame in enumerate(frames):
        img_path = _resolve_img_path(scene_dir, frame["file_path"])
        img = Image.open(img_path).convert("RGBA")

        if downscale != 1:
            img = img.resize((W_new, H_new), Image.LANCZOS)

        # RGBA → 黑色背景合成（与渲染器的黑色背景保持一致）
        img_arr = np.array(img, dtype=np.float32) / 255.0  # [H, W, 4]
        rgb = img_arr[..., :3]
        a = img_arr[..., 3:4]
        img_rgb = rgb * a  # 黑色背景合成

        images_list.append(torch.from_numpy(img_rgb))

        c2w = torch.tensor(frame["transform_matrix"], dtype=torch.float32)
        c2ws_list.append(c2w)

    images = torch.stack(images_list)  # [M, H, W, 3]
    c2ws = torch.stack(c2ws_list)      # [M, 4, 4]

    intrinsics = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "H": H_new, "W": W_new}

    print(f"[DataLoader] 加载完成：{len(images)} 张图像，分辨率 {H_new}x{W_new}")
    print(f"[DataLoader] 内参：fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

    return images, c2ws, intrinsics


def _resolve_img_path(scene_dir, file_path):
    """解析图像路径，自动补充 .png 扩展名。"""
    p = Path(scene_dir) / file_path
    if p.exists():
        return p
    # 没有扩展名时尝试加 .png
    p_png = p.with_suffix(".png")
    if p_png.exists():
        return p_png
    raise FileNotFoundError(f"找不到图像文件：{p} 或 {p_png}")
