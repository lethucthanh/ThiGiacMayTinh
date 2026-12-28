"""Xu ly video, nhan dien hanh vi theo Sliding Window, ve overlay va xuat video/CSV."""

from __future__ import annotations

import csv
from collections import deque
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.predictor import BehaviorPredictor


def draw_prediction_overlay(
    frame_bgr: np.ndarray,
    label: str,
    confidence: float,
    fps: float | None = None,
    extra_text: str | None = None,
) -> np.ndarray:
    """Ve hop thong tin hanh vi va thanh do tin cay truc tiep len khung hinh video."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    panel_h = 84 if extra_text else 68
    overlay = out.copy()
    cv2.rectangle(overlay, (12, 12), (min(w - 12, 520), 12 + panel_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.75, out, 0.25, 0, out)
    cv2.rectangle(out, (12, 12), (min(w - 12, 520), 12 + panel_h), (212, 182, 6), 2)  # Cyan BGR

    cv2.putText(
        out,
        f"Behavior: {label}",
        (24, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    conf_line = f"Confidence: {confidence:.1f}%"
    if fps is not None:
        conf_line += f"  |  FPS: {fps:.1f}"
    cv2.putText(
        out,
        conf_line,
        (24, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (238, 211, 34),
        1,
        cv2.LINE_AA,
    )
    if extra_text:
        cv2.putText(
            out,
            extra_text,
            (24, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (203, 213, 225),
            1,
            cv2.LINE_AA,
        )
    return out


def format_seconds(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


class VideoBehaviorProcessor:
    """Nhan dien hanh vi tren toan bo video bang Sliding Window va xuat video/CSV."""

    def __init__(self, predictor: BehaviorPredictor, stride: int = 8) -> None:
        self.predictor = predictor
        self.stride = max(1, int(stride))
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def process_video(
        self,
        video_path: str | Path,
        output_video_path: str | Path | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Chay nhan dien tren video dau vao, tra ve danh sach doan hanh vi va thong ke."""
        if not self.predictor.is_loaded:
            raise RuntimeError("Chua tai mo hinh AI. Vui long tai checkpoint truoc khi nhan dien video.")

        self._stop_requested = False
        self.predictor.reset_smoothing()

        vpath = Path(video_path)
        if not vpath.is_file():
            raise FileNotFoundError(f"Khong tim thay file video: {vpath}")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Khong the mo file video: {vpath}")

        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if output_video_path is not None:
            out_p = Path(output_video_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_p), fourcc, fps, (width, height))

        clip_len = self.predictor.clip_len
        window: deque[np.ndarray] = deque(maxlen=clip_len)

        current_label = "Dang tich luy khung hinh..."
        current_conf = 0.0
        frame_idx = 0

        segments: list[dict[str, Any]] = []
        active_seg: dict[str, Any] | None = None
        counts: dict[str, int] = {}

        while not self._stop_requested:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_idx += 1
            window.append(frame)
            timestamp_sec = frame_idx / fps

            if len(window) == clip_len and (frame_idx == clip_len or frame_idx % self.stride == 0):
                pred = self.predictor.predict_clip(list(window), use_smoothing=True)
                current_label = pred["label"]
                current_conf = pred["confidence"]
                counts[current_label] = counts.get(current_label, 0) + 1

                if active_seg is None:
                    active_seg = {
                        "activity": current_label,
                        "start_sec": max(0.0, (frame_idx - clip_len) / fps),
                        "end_sec": timestamp_sec,
                        "confidences": [current_conf],
                    }
                elif active_seg["activity"] == current_label:
                    active_seg["end_sec"] = timestamp_sec
                    active_seg["confidences"].append(current_conf)
                else:
                    segments.append(self._finalize_segment(active_seg))
                    active_seg = {
                        "activity": current_label,
                        "start_sec": timestamp_sec,
                        "end_sec": timestamp_sec,
                        "confidences": [current_conf],
                    }

            annotated = draw_prediction_overlay(
                frame,
                label=current_label,
                confidence=current_conf,
                extra_text=f"Time: {format_seconds(timestamp_sec)}",
            )

            if writer is not None:
                writer.write(annotated)

            if progress_callback and (frame_idx % max(1, self.stride // 2) == 0 or frame_idx == total_frames):
                pct = int(frame_idx / max(1, total_frames) * 100) if total_frames > 0 else 0
                progress_callback(
                    {
                        "frame": annotated,
                        "label": current_label,
                        "confidence": current_conf,
                        "progress": min(100, pct),
                        "timestamp_sec": timestamp_sec,
                    }
                )

        if active_seg is not None:
            segments.append(self._finalize_segment(active_seg))

        cap.release()
        if writer is not None:
            writer.release()

        return {
            "video_path": str(vpath),
            "output_video_path": str(output_video_path) if output_video_path else None,
            "fps": round(fps, 2),
            "total_frames": frame_idx,
            "duration_sec": round(frame_idx / fps, 2),
            "segments": segments,
            "behavior_counts": counts,
            "stopped": self._stop_requested,
        }

    @staticmethod
    def _finalize_segment(seg: dict[str, Any]) -> dict[str, Any]:
        avg_conf = float(np.mean(seg["confidences"])) if seg["confidences"] else 0.0
        return {
            "activity": seg["activity"],
            "start_sec": round(float(seg["start_sec"]), 2),
            "end_sec": round(float(seg["end_sec"]), 2),
            "start_str": format_seconds(seg["start_sec"]),
            "end_str": format_seconds(seg["end_sec"]),
            "confidence": round(avg_conf, 2),
        }


def export_segments_to_csv(segments: list[dict[str, Any]], csv_path: str | Path) -> Path:
    """Xuat danh sach cac doan hanh vi nhan dien duoc ra file CSV."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["activity", "start_str", "end_str", "start_sec", "end_sec", "confidence"]
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for seg in segments:
            writer.writerow({k: seg.get(k, "") for k in fieldnames})
    return out
