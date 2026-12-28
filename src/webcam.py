"""Quan ly Webcam bang OpenCV (liet ke camera, mo/dong an toan, chup anh, ghi video)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.config_utils import setup_logger

logger = setup_logger("webcam")


def list_available_cameras(max_index: int = 5) -> list[int]:
    """Quet va tra ve danh sach chi so camera kha dung tren Windows."""
    available: list[int] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(idx)
            cap.release()
    return available


class WebcamController:
    """Bo dieu khien webcam co xu ly ngoai le day du va ho tro ghi hinh."""

    def __init__(self) -> None:
        self.cap: cv2.VideoCapture | None = None
        self.camera_index: int = 0
        self.writer: cv2.VideoWriter | None = None
        self.recording_path: Path | None = None

    @property
    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    @property
    def is_recording(self) -> bool:
        return self.writer is not None

    def open(self, camera_index: int = 0) -> tuple[bool, str]:
        self.close()
        cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            msg = f"Khong the mo camera {camera_index}. Camera khong ton tai hoac dang duoc ung dung khac su dung."
            logger.warning(msg)
            return False, msg

        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            msg = f"Da ket noi camera {camera_index} nhung khong doc duoc khung hinh."
            logger.warning(msg)
            return False, msg

        self.cap = cap
        self.camera_index = int(camera_index)
        logger.info("Da mo webcam chi so %d", self.camera_index)
        return True, f"Da mo camera {self.camera_index}"

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        if not self.is_opened or self.cap is None:
            return False, None
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None
        return True, frame

    def start_recording(self, exports_dir: str | Path, frame_shape: tuple[int, int], fps: float = 20.0) -> Path:
        self.stop_recording()
        out_dir = Path(exports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"webcam_record_{stamp}.mp4"
        h, w = frame_shape
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        self.recording_path = out_path
        logger.info("Bat dau ghi video webcam tai: %s", out_path)
        return out_path

    def write_recorded_frame(self, frame_bgr: np.ndarray) -> None:
        if self.writer is not None and frame_bgr is not None:
            self.writer.write(frame_bgr)

    def stop_recording(self) -> Path | None:
        saved = self.recording_path
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            logger.info("Da dung ghi video webcam: %s", saved)
        self.recording_path = None
        return saved

    @staticmethod
    def save_screenshot(frame_bgr: np.ndarray, exports_dir: str | Path) -> Path:
        out_dir = Path(exports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"webcam_snapshot_{stamp}.png"
        cv2.imwrite(str(out_path), frame_bgr)
        return out_path

    def close(self) -> None:
        self.stop_recording()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("Da tat webcam %d", self.camera_index)
