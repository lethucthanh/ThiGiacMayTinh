"""Tien xu ly khung hinh va trich xuat doan video toc do cao cho mo hinh AI."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

# Chuan hoa ImageNet cho cac backbone Torchvision (ResNet, MobileNet, R3D)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def normalize_rgb_clip(clip_rgb_uint8: np.ndarray) -> torch.Tensor:
    """Chuyen nhanh mang (T, H, W, 3) uint8 RGB thanh tensor (T, 3, H, W) float32 da chuan hoa."""
    arr = np.transpose(clip_rgb_uint8, (0, 3, 1, 2)).astype(np.float32) * (1.0 / 255.0)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr)


def frames_to_clip_tensor(frames_bgr: Sequence[np.ndarray], clip_len: int = 16, frame_size: int = 112) -> torch.Tensor:
    """Chuyen danh sach frame BGR thanh tensor (T, C, H, W) voi dung do dai clip_len."""
    if not frames_bgr:
        return torch.zeros((clip_len, 3, frame_size, frame_size), dtype=torch.float32)

    n = len(frames_bgr)
    if n >= clip_len:
        indices = np.linspace(0, n - 1, clip_len, dtype=int)
    else:
        indices = list(range(n)) + [n - 1] * (clip_len - n)

    rgb_frames = []
    for i in indices:
        f = frames_bgr[i]
        if f is None or f.size == 0:
            rgb_frames.append(np.zeros((frame_size, frame_size, 3), dtype=np.uint8))
            continue
        rgb = cv2.cvtColor(f, cv2.COLOR_GRAY2RGB) if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (frame_size, frame_size), interpolation=cv2.INTER_AREA)
        rgb_frames.append(resized)

    clip_uint8 = np.stack(rgb_frames, axis=0)  # (T, H, W, 3)
    return normalize_rgb_clip(clip_uint8)


def extract_raw_clip_rgb(
    video_path: str | Path,
    frame_start: int,
    frame_end: int,
    clip_len: int = 8,
    frame_size: int = 112,
    cap: cv2.VideoCapture | None = None,
) -> np.ndarray:
    """Trich xuat mang (T, H, W, 3) uint8 RGB voi chi 1 lan seek, ho tro tai su dung VideoCapture."""
    own_cap = cap is None
    if own_cap:
        cap = cv2.VideoCapture(str(video_path))
    if cap is None or not cap.isOpened():
        if own_cap and cap is not None:
            cap.release()
        return np.zeros((clip_len, frame_size, frame_size, 3), dtype=np.uint8)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, min(int(frame_start), max(0, total_frames - 1)))
    end = max(start, min(int(frame_end), max(0, total_frames - 1)))

    if end == start:
        target_indices = [start] * clip_len
    else:
        target_indices = np.linspace(start, end, clip_len, dtype=int).tolist()

    target_set = set(target_indices)
    decoded: dict[int, np.ndarray] = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for f_idx in range(start, end + 1):
        if not cap.grab():
            break
        if f_idx in target_set:
            ret, frame = cap.retrieve()
            if ret and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB) if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                decoded[f_idx] = cv2.resize(rgb, (frame_size, frame_size), interpolation=cv2.INTER_AREA)

    if own_cap:
        cap.release()

    out = np.zeros((clip_len, frame_size, frame_size, 3), dtype=np.uint8)
    last_valid: np.ndarray | None = None
    for pos, idx in enumerate(target_indices):
        f = decoded.get(idx)
        if f is not None:
            out[pos] = f
            last_valid = f
        elif last_valid is not None:
            out[pos] = last_valid
    return out


def sample_clip_from_video(
    video_path: str | Path,
    frame_start: int,
    frame_end: int,
    clip_len: int = 16,
    frame_size: int = 112,
    cap: cv2.VideoCapture | None = None,
) -> torch.Tensor:
    """Trich xuat va chuan hoa clip thanh tensor (T, 3, H, W) float32."""
    raw = extract_raw_clip_rgb(
        video_path=video_path,
        frame_start=frame_start,
        frame_end=frame_end,
        clip_len=clip_len,
        frame_size=frame_size,
        cap=cap,
    )
    return normalize_rgb_clip(raw)
