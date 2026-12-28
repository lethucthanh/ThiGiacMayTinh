"""
Module khao sat toan dien Dataset Drive&Act bang OpenCV va Pandas.

Chuc nang:
- Kiem tra cau truc thu muc dataset thuc te.
- Xac dinh cac phuong thuc RGB, IR, Depth, Skeleton, Annotations.
- Kiem tra tung file video bang OpenCV (mo file, doc frame dau, lay FPS, do phan giai, so frame).
- Doc va kiem tra toan bo file CSV annotation bang Pandas (so lop, phan bo mau, null/loi, khop video).
- Xuat bao cao JSON va TXT vao thu muc results/ de phuc vu ca nghien cuu lan giao dien PyQt5.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

from src.config_utils import load_config, setup_logger

logger = setup_logger("dataset_inspector")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

STREAM_METADATA = {
    "kinect_color": {"modality": "RGB", "view": "Top-Right (Kinect v2 Color)"},
    "kinect_depth_mp4": {"modality": "Depth", "view": "Top-Right (Kinect v2 Depth)"},
    "a_column_driver": {"modality": "IR (NIR)", "view": "A-Column Driver"},
    "inner_mirror": {"modality": "IR (NIR)", "view": "Inner Mirror"},
    "steering_wheel": {"modality": "IR (NIR)", "view": "Steering Wheel"},
}


def format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PB"


def inspect_single_video(video_path: Path) -> dict[str, Any]:
    """Mo video bang OpenCV va kiem tra doc duoc frame dau tien."""
    info: dict[str, Any] = {
        "file": video_path.name,
        "size_bytes": video_path.stat().st_size,
        "readable": False,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "frame_count": 0,
        "duration_sec": 0.0,
    }
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return info

    ret, frame = cap.read()
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    info["readable"] = bool(ret and frame is not None)
    info["width"] = width
    info["height"] = height
    info["fps"] = round(fps, 2)
    info["frame_count"] = frame_count
    info["duration_sec"] = round(frame_count / fps, 2) if fps > 0 else 0.0
    return info


def inspect_video_folder(stream_dir: Path) -> dict[str, Any]:
    """Khao sat toan bo video trong mot thu muc cam bien."""
    video_paths = sorted(
        p for p in stream_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    subjects: Counter[str] = Counter()
    resolutions: Counter[str] = Counter()
    fps_counter: Counter[float] = Counter()
    corrupted_videos: list[str] = []
    total_size = 0
    total_frames = 0
    total_duration = 0.0

    for vp in video_paths:
        rel = vp.relative_to(stream_dir)
        subject = rel.parts[0] if len(rel.parts) > 1 else "root"
        subjects[subject] += 1
        meta = inspect_single_video(vp)
        total_size += meta["size_bytes"]
        if not meta["readable"]:
            corrupted_videos.append(str(rel).replace("\\", "/"))
        else:
            resolutions[f"{meta['width']}x{meta['height']}"] += 1
            fps_counter[meta["fps"]] += 1
            total_frames += meta["frame_count"]
            total_duration += meta["duration_sec"]

    stream_info = STREAM_METADATA.get(
        stream_dir.name, {"modality": "Unknown", "view": stream_dir.name}
    )

    return {
        "folder": stream_dir.name,
        "modality": stream_info["modality"],
        "view": stream_info["view"],
        "video_count": len(video_paths),
        "subject_count": len(subjects),
        "subjects": sorted(subjects.keys()),
        "total_size_bytes": total_size,
        "total_size_human": format_bytes(total_size),
        "resolutions": dict(resolutions),
        "fps_values": {str(k): v for k, v in fps_counter.items()},
        "total_frames": total_frames,
        "total_duration_min": round(total_duration / 60.0, 2),
        "corrupted_count": len(corrupted_videos),
        "corrupted_videos": corrupted_videos,
    }


def resolve_video_dir(dataset_root: Path, ann_stream: str) -> Path | None:
    if (dataset_root / ann_stream).is_dir():
        return dataset_root / ann_stream
    if (dataset_root / f"{ann_stream}_mp4").is_dir():
        return dataset_root / f"{ann_stream}_mp4"
    return None


def inspect_annotations_dir(dataset_root: Path, ann_root: Path) -> dict[str, Any]:
    """Khao sat file CSV annotation bang Pandas va doi chieu voi video."""
    streams_summary: dict[str, Any] = {}
    total_csv = 0
    total_size = 0

    for sub in sorted(p for p in ann_root.iterdir() if p.is_dir()):
        csv_files = sorted(sub.glob("*.csv"))
        total_csv += len(csv_files)
        total_size += sum(f.stat().st_size for f in csv_files)

        video_dir = resolve_video_dir(dataset_root, sub.name)
        existing_stems: set[str] = set()
        if video_dir is not None:
            for vp in video_dir.rglob("*"):
                if vp.is_file() and vp.suffix.lower() in VIDEO_EXTS:
                    stem = str(vp.relative_to(video_dir).with_suffix("")).replace("\\", "/")
                    existing_stems.add(stem)

        # Phan tich chi tiet midlevel split_0 (benchmark chinh)
        split0_info: dict[str, Any] = {}
        for part in ("train", "val", "test"):
            cf = sub / f"midlevel.chunks_90.split_0.{part}.csv"
            if cf.is_file():
                df = pd.read_csv(cf)
                null_rows = int(df.isna().any(axis=1).sum())
                bad_ranges = int((df["frame_end"] <= df["frame_start"]).sum()) if {"frame_start", "frame_end"}.issubset(df.columns) else 0

                missing_vids = 0
                if video_dir is not None and "file_id" in df.columns:
                    for fid in df["file_id"].dropna().unique():
                        fid_clean = str(fid).replace("\\", "/")
                        if fid_clean.lower().endswith(".mp4"):
                            fid_clean = fid_clean[:-4]
                        if fid_clean not in existing_stems:
                            missing_vids += 1

                split0_info[part] = {
                    "rows": int(len(df)),
                    "num_classes": int(df["activity"].nunique()) if "activity" in df.columns else 0,
                    "participants": sorted(df["participant_id"].astype(str).unique().tolist()) if "participant_id" in df.columns else [],
                    "null_rows": null_rows,
                    "bad_frame_ranges": bad_ranges,
                    "missing_videos": missing_vids,
                }

        # Phan bo lop tu midlevel.chunks_90.split_0.train.csv (neu co)
        class_distribution: dict[str, int] = {}
        train_csv = sub / "midlevel.chunks_90.split_0.train.csv"
        if train_csv.is_file():
            df_tr = pd.read_csv(train_csv)
            if "activity" in df_tr.columns:
                class_distribution = {
                    str(k): int(v) for k, v in df_tr["activity"].value_counts().items()
                }

        streams_summary[sub.name] = {
            "csv_count": len(csv_files),
            "matching_video_dir": video_dir.name if video_dir else None,
            "midlevel_split_0": split0_info,
            "train_split_0_class_count": len(class_distribution),
            "train_split_0_top_5": list(class_distribution.items())[:5],
            "train_split_0_bottom_5": list(class_distribution.items())[-5:],
        }

    return {
        "total_csv_files": total_csv,
        "total_size_bytes": total_size,
        "total_size_human": format_bytes(total_size),
        "streams": streams_summary,
    }


def run_dataset_inspection(config_path: str | Path | None = None) -> dict[str, Any]:
    """Chay khao sat toan dien dataset va luu bao cao JSON + TXT."""
    cfg = load_config(config_path)
    dataset_root = Path(cfg["paths"]["dataset_root"])
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Khong tim thay thu muc dataset tai: {dataset_root}")

    logger.info("Bat dau khao sat dataset tai: %s", dataset_root)

    video_streams = []
    annotations_report = None
    total_size = 0
    total_videos = 0
    total_corrupted = 0

    for item in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        if item.name == "activities_3s":
            annotations_report = inspect_annotations_dir(dataset_root, item)
            total_size += annotations_report["total_size_bytes"]
        else:
            logger.info("Dang kiem tra thu muc video: %s ...", item.name)
            st = inspect_video_folder(item)
            video_streams.append(st)
            total_size += st["total_size_bytes"]
            total_videos += st["video_count"]
            total_corrupted += st["corrupted_count"]

    # Kiem tra xem co du lieu skeleton hay khong
    skeleton_files = [
        str(p.relative_to(dataset_root))
        for p in dataset_root.rglob("*")
        if any(k in p.name.lower() for k in ("skeleton", "pose", "openpose", "joints"))
    ]

    # So lop hanh vi chuan (lay tu kinect_color midlevel split_0)
    num_classes = 0
    if annotations_report and "kinect_color" in annotations_report["streams"]:
        num_classes = annotations_report["streams"]["kinect_color"]["train_split_0_class_count"]

    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_root": str(dataset_root),
        "total_size_bytes": total_size,
        "total_size_human": format_bytes(total_size),
        "total_videos": total_videos,
        "total_corrupted_videos": total_corrupted,
        "num_classes_midlevel_split0": num_classes,
        "modalities": {
            "RGB": [s["folder"] for s in video_streams if s["modality"] == "RGB"],
            "IR": [s["folder"] for s in video_streams if "IR" in s["modality"]],
            "Depth": [s["folder"] for s in video_streams if s["modality"] == "Depth"],
            "Skeleton": skeleton_files,
            "Annotations": ["activities_3s"] if annotations_report else [],
        },
        "video_streams": video_streams,
        "annotations": annotations_report,
    }

    json_path = results_dir / "dataset_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    txt_lines = [
        "=" * 82,
        "BAO CAO KHAO SAT DATASET DRIVE&ACT (OPENCV + PANDAS)",
        f"Thoi gian      : {report['timestamp']}",
        f"Duong dan      : {report['dataset_root']}",
        f"Tong dung luong: {report['total_size_human']}",
        f"Tong so video  : {report['total_videos']} (Loi doc OpenCV: {report['total_corrupted_videos']})",
        f"So lop hanh vi : {report['num_classes_midlevel_split0']} lop (midlevel split_0)",
        "=" * 82,
        "",
        "1. CHI TIET CAC LUONG VIDEO (KIEM TRA BANG OPENCV)",
        f"{'Thu muc':<18} | {'Loai':<9} | {'Video':>5} | {'Do phan giai':<14} | {'FPS':<8} | {'Thoi luong':>10} | {'Loi':>3}",
        "-" * 82,
    ]
    for s in video_streams:
        res_str = ", ".join(s["resolutions"].keys()) or "N/A"
        fps_str = ", ".join(s["fps_values"].keys()) or "N/A"
        txt_lines.append(
            f"{s['folder']:<18} | {s['modality']:<9} | {s['video_count']:>5} | "
            f"{res_str:<14} | {fps_str:<8} | {s['total_duration_min']:>7.1f} ph | {s['corrupted_count']:>3}"
        )

    txt_lines.extend(["", "2. CHI TIET ANNOTATION MIDLEVEL SPLIT_0 (PANDAS)"])
    if annotations_report:
        for sname, sinfo in annotations_report["streams"].items():
            if not sinfo["matching_video_dir"]:
                continue
            sp = sinfo["midlevel_split_0"]
            tr = sp.get("train", {})
            va = sp.get("val", {})
            te = sp.get("test", {})
            txt_lines.append(
                f"  - {sname:<16} -> {sinfo['matching_video_dir']:<16} | "
                f"Train: {tr.get('rows', 0)} ({tr.get('num_classes', 0)} lop) | "
                f"Val: {va.get('rows', 0)} | Test: {te.get('rows', 0)} | "
                f"Thieu video: {tr.get('missing_videos', 0) + va.get('missing_videos', 0) + te.get('missing_videos', 0)}"
            )

    txt_path = results_dir / "dataset_report.txt"
    txt_text = "\n".join(txt_lines)
    txt_path.write_text(txt_text, encoding="utf-8")

    logger.info("Da luu bao cao khao sat tai: %s va %s", json_path, txt_path)
    return report


if __name__ == "__main__":
    rep = run_dataset_inspection()
    txt_file = Path(load_config()["paths"]["results_dir"]) / "dataset_report.txt"
    print(txt_file.read_text(encoding="utf-8"))
