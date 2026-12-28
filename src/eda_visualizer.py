"""Phan tich va truc quan hoa Dataset Drive&Act (phan bo lop, mat can bang, anh mau 5 cam bien)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from src.config_utils import load_config, setup_logger
from src.data_loader import resolve_annotation_csv

matplotlib.use("Agg")
logger = setup_logger("eda_visualizer")


def run_eda(config_path: str | Path | None = None) -> dict[str, Any]:
    """Tao bieu do phan bo lop, bang thong ke mat can bang va luoi anh mau 5 luong cam bien."""
    cfg = load_config(config_path)
    dataset_root = Path(cfg["paths"]["dataset_root"])
    eda_dir = Path(cfg["paths"]["results_dir"]) / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    # 1. Thong ke phan bo lop midlevel split_0 (train / val / test)
    splits_df: dict[str, pd.DataFrame] = {}
    for part in ("train", "val", "test"):
        csv_p = resolve_annotation_csv(dataset_root, "kinect_color", split_part=part, level="midlevel", split_id=0)
        splits_df[part] = pd.read_csv(csv_p)

    train_counts = splits_df["train"]["activity"].value_counts()
    val_counts = splits_df["val"]["activity"].value_counts()
    test_counts = splits_df["test"]["activity"].value_counts()

    stats_df = pd.DataFrame(
        {
            "train": train_counts,
            "val": val_counts,
            "test": test_counts,
        }
    ).fillna(0).astype(int)
    stats_df["total"] = stats_df["train"] + stats_df["val"] + stats_df["test"]
    stats_df = stats_df.sort_values("train", ascending=False)

    csv_stats_path = eda_dir / "class_distribution_split0.csv"
    stats_df.to_csv(csv_stats_path, encoding="utf-8-sig")

    max_cls = str(train_counts.index[0])
    min_cls = str(train_counts.index[-1])
    imbalance_ratio = round(float(train_counts.iloc[0]) / max(1, int(train_counts.iloc[-1])), 2)

    # 2. Ve bieu do phan bo 34 lop hanh vi (Train)
    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#0B1220")
    ax.set_facecolor("#111C2E")
    ordered = train_counts.sort_values(ascending=True)
    ax.barh(ordered.index, ordered.values, color="#06B6D4")
    ax.set_title(
        f"Phân bố 34 lớp hành vi Drive&Act (midlevel split_0 Train — Tỷ lệ mất cân bằng {imbalance_ratio}:1)",
        color="#FFFFFF",
        fontsize=12,
        pad=12,
    )
    ax.set_xlabel("Số đoạn video 3 giây (chunks_90)", color="#CBD5E1")
    ax.tick_params(colors="#E2E8F0", labelsize=8)
    fig.tight_layout()
    dist_img = eda_dir / "class_distribution_train.png"
    fig.savefig(dist_img, dpi=150)
    plt.close(fig)

    # 3. Trich xuat luoi anh mau so sanh 5 luong cam bien tu cung 1 tai xe (vp1)
    streams = [
        ("kinect_color", "RGB (Kinect Color)"),
        ("kinect_depth_mp4", "Depth (Kinect Depth)"),
        ("a_column_driver", "IR (A-Column Driver)"),
        ("inner_mirror", "IR (Inner Mirror)"),
        ("steering_wheel", "IR (Steering Wheel)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), facecolor="#0B1220")
    for ax, (folder, title) in zip(axes, streams):
        vp_dir = dataset_root / folder / "vp1"
        vids = sorted(vp_dir.glob("*.mp4")) if vp_dir.is_dir() else []
        ax.set_facecolor("#070C16")
        ax.set_title(title, color="#22D3EE", fontsize=10)
        ax.axis("off")
        if vids:
            cap = cv2.VideoCapture(str(vids[0]))
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(500, max(0, total_f // 4)))
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ax.imshow(rgb)
    fig.suptitle("So sánh trực quan 5 luồng cảm biến & góc camera trên Drive&Act (Tài xế vp1)", color="#FFFFFF", fontsize=12)
    fig.tight_layout()
    grid_img = eda_dir / "multimodal_samples_grid.png"
    fig.savefig(grid_img, dpi=150)
    plt.close(fig)

    summary = {
        "num_classes": int(len(train_counts)),
        "train_samples": int(len(splits_df["train"])),
        "val_samples": int(len(splits_df["val"])),
        "test_samples": int(len(splits_df["test"])),
        "most_frequent_class": {"name": max_cls, "count": int(train_counts.iloc[0])},
        "least_frequent_class": {"name": min_cls, "count": int(train_counts.iloc[-1])},
        "imbalance_ratio": imbalance_ratio,
        "outputs": {
            "class_distribution_csv": str(csv_stats_path),
            "class_distribution_png": str(dist_img),
            "multimodal_grid_png": str(grid_img),
        },
    }
    summary_path = eda_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Hoan tat EDA! Luu ket qua tai: %s", eda_dir)
    return summary


if __name__ == "__main__":
    res = run_eda()
    print(json.dumps(res, ensure_ascii=False, indent=2))
