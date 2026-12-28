"""Trang 3: Nhan dien hanh vi truc tiep tu Webcam (Sliding Window + lam muot du doan)."""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.styles import bgr_to_qpixmap
from src.history_manager import HistoryManager
from src.predictor import BehaviorPredictor
from src.video_processor import draw_prediction_overlay, format_seconds
from src.webcam import WebcamController, list_available_cameras


class ClipPredictWorker(QThread):
    """Chay suy luan 1 cua so truot tren luong rieng de khong giat hinh webcam."""

    result_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, predictor: BehaviorPredictor, frames: list[np.ndarray]) -> None:
        super().__init__()
        self.predictor = predictor
        self.frames = frames

    def run(self) -> None:
        try:
            res = self.predictor.predict_clip(self.frames, use_smoothing=True)
            self.result_ready.emit(res)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class WebcamPage(QWidget):
    """Trang Nhan dien hanh vi Real-time tu Webcam."""

    history_updated = pyqtSignal()

    def __init__(
        self,
        config: dict[str, Any],
        predictor: BehaviorPredictor,
        history_manager: HistoryManager,
    ) -> None:
        super().__init__()
        self.config = config
        self.predictor = predictor
        self.history_manager = history_manager

        self.webcam = WebcamController()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)

        self.is_detecting = False
        self.detect_start_ts = 0.0
        self.frame_counter = 0
        self.last_fps_ts = time.perf_counter()
        self.fps_frames = 0
        self.current_fps = 0.0

        self.clip_buffer: deque[np.ndarray] = deque(maxlen=16)
        self.latest_frame: np.ndarray | None = None
        self.current_label = "Chưa nhận diện"
        self.current_conf = 0.0
        self.predict_worker: ClipPredictWorker | None = None
        self.session_history: list[dict[str, Any]] = []

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        lbl_title = QLabel("Nhận diện Hành vi trực tiếp từ Webcam")
        lbl_title.setProperty("class", "PageTitle")
        root.addWidget(lbl_title)

        # Thanh dieu khien camera
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Camera:"))
        self.cb_camera = QComboBox()
        for i in range(4):
            self.cb_camera.addItem(f"Camera {i}", i)
        bar.addWidget(self.cb_camera)

        btn_scan = QPushButton("Quét camera")
        btn_scan.clicked.connect(self._scan_cameras)
        self.btn_open = QPushButton("Bật webcam")
        self.btn_open.setProperty("class", "PrimaryBtn")
        self.btn_open.clicked.connect(self._open_webcam)
        self.btn_close = QPushButton("Tắt webcam")
        self.btn_close.setProperty("class", "DangerBtn")
        self.btn_close.clicked.connect(self._close_webcam)

        self.btn_start_ai = QPushButton("Bắt đầu nhận diện")
        self.btn_start_ai.clicked.connect(self._start_detection)
        self.btn_pause_ai = QPushButton("Tạm dừng nhận diện")
        self.btn_pause_ai.clicked.connect(self._pause_detection)

        self.btn_snap = QPushButton("Chụp ảnh")
        self.btn_snap.clicked.connect(self._take_snapshot)
        self.btn_rec = QPushButton("Ghi video")
        self.btn_rec.clicked.connect(self._start_recording)
        self.btn_stop_rec = QPushButton("Dừng ghi")
        self.btn_stop_rec.clicked.connect(self._stop_recording)

        for b in (
            btn_scan,
            self.btn_open,
            self.btn_close,
            self.btn_start_ai,
            self.btn_pause_ai,
            self.btn_snap,
            self.btn_rec,
            self.btn_stop_rec,
        ):
            bar.addWidget(b)
        bar.addStretch(1)
        root.addLayout(bar)

        # Chia doi: Trai (Webcam) | Phai (Thong so + Lich su du doan)
        splitter = QSplitter(Qt.Horizontal)

        self.lbl_canvas = QLabel("Khung hình Webcam\n(Nhấn 'Bật webcam' để kết nối camera)")
        self.lbl_canvas.setProperty("class", "VideoCanvas")
        self.lbl_canvas.setAlignment(Qt.AlignCenter)
        self.lbl_canvas.setMinimumSize(560, 400)
        splitter.addWidget(self.lbl_canvas)

        right_w = QWidget()
        right_l = QVBoxLayout(right_w)
        right_l.setContentsMargins(6, 0, 0, 0)

        info_box = QGroupBox("Trạng thái nhận diện Real-time")
        info_l = QVBoxLayout(info_box)
        self.lbl_behavior = QLabel("Hành vi: Chưa nhận diện")
        self.lbl_behavior.setStyleSheet("color: #22D3EE; font-size: 16px; font-weight: 700;")
        self.lbl_conf = QLabel("Độ tin cậy: 0.0%")
        self.lbl_fps = QLabel("FPS: 0.0")
        self.lbl_elapsed = QLabel("Thời gian nhận diện: 00:00.00")
        self.lbl_rec_status = QLabel("Ghi hình: Không ghi")
        self.lbl_rec_status.setProperty("class", "PageSubtitle")

        for w in (self.lbl_behavior, self.lbl_conf, self.lbl_fps, self.lbl_elapsed, self.lbl_rec_status):
            info_l.addWidget(w)
        right_l.addWidget(info_box)

        hist_box = QGroupBox("Lịch sử dự đoán (Sliding Window)")
        hist_l = QVBoxLayout(hist_box)
        self.table_hist = QTableWidget(0, 3)
        self.table_hist.setHorizontalHeaderLabels(["Thời điểm", "Hành vi", "Độ tin cậy"])
        self.table_hist.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_hist.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_hist.setAlternatingRowColors(True)
        hist_l.addWidget(self.table_hist)
        right_l.addWidget(hist_box, stretch=1)

        splitter.addWidget(right_w)
        splitter.setSizes([640, 420])
        root.addWidget(splitter, stretch=1)

    def _scan_cameras(self) -> None:
        cams = list_available_cameras(max_index=5)
        self.cb_camera.clear()
        if not cams:
            self.cb_camera.addItem("Không tìm thấy camera", 0)
            QMessageBox.warning(self, "Không tìm thấy camera", "Không phát hiện webcam khả dụng trên máy tính.")
        else:
            for c in cams:
                self.cb_camera.addItem(f"Camera {c}", c)
            QMessageBox.information(self, "Quét camera hoàn tất", f"Tìm thấy {len(cams)} camera khả dụng: {cams}")

    def _open_webcam(self) -> None:
        cam_idx = int(self.cb_camera.currentData() or 0)
        ok, msg = self.webcam.open(cam_idx)
        if not ok:
            QMessageBox.critical(self, "Lỗi mở Webcam", msg)
            return
        self.clip_buffer = deque(maxlen=self.predictor.clip_len)
        self.last_fps_ts = time.perf_counter()
        self.fps_frames = 0
        self.timer.start(30)

    def _close_webcam(self) -> None:
        self._pause_detection()
        self.timer.stop()
        saved_vid = self.webcam.stop_recording()
        self.webcam.close()
        self.lbl_canvas.setPixmap(bgr_to_qpixmap(np.zeros((10, 10, 3), dtype=np.uint8), 1, 1))
        self.lbl_canvas.setText("Webcam đã tắt")
        self.lbl_rec_status.setText("Ghi hình: Không ghi")
        if saved_vid:
            QMessageBox.information(self, "Đã lưu video ghi hình", f"Video đã lưu tại:\n{saved_vid}")

    def _start_detection(self) -> None:
        if not self.webcam.is_opened:
            QMessageBox.warning(self, "Webcam chưa bật", "Vui lòng bật webcam trước khi bắt đầu nhận diện.")
            return
        if not self.predictor.is_loaded:
            QMessageBox.warning(
                self,
                "Chưa có mô hình AI",
                "Chưa tải mô hình AI đã huấn luyện. Hệ thống không tự gán nhãn khi chưa có mô hình.\n"
                "Vui lòng vào 'Quản lý mô hình' hoặc 'Huấn luyện' trước.",
            )
            return
        self.predictor.reset_smoothing()
        self.clip_buffer = deque(maxlen=self.predictor.clip_len)
        self.is_detecting = True
        self.detect_start_ts = time.perf_counter()
        self.frame_counter = 0
        self.session_history.clear()
        self.table_hist.setRowCount(0)
        self.current_label = "Đang gom khung hình..."
        self.current_conf = 0.0

    def _pause_detection(self) -> None:
        if self.is_detecting and self.session_history:
            counts: dict[str, int] = {}
            for s in self.session_history:
                counts[s["activity"]] = counts.get(s["activity"], 0) + 1
            top_b = max(counts.items(), key=lambda kv: kv[1])[0]
            avg_c = sum(s["confidence"] for s in self.session_history) / len(self.session_history)
            self.history_manager.add_record(
                mode="Webcam",
                source=f"Camera {self.webcam.camera_index}",
                top_behavior=top_b,
                avg_confidence=avg_c,
                segments=self.session_history,
                output_video=str(self.webcam.recording_path or ""),
            )
            self.history_updated.emit()
        self.is_detecting = False

    def _on_tick(self) -> None:
        ret, frame = self.webcam.read_frame()
        if not ret or frame is None:
            self._close_webcam()
            QMessageBox.warning(self, "Mất tín hiệu Camera", "Không còn đọc được khung hình từ webcam.")
            return

        self.fps_frames += 1
        now = time.perf_counter()
        if now - self.last_fps_ts >= 0.5:
            self.current_fps = self.fps_frames / (now - self.last_fps_ts)
            self.fps_frames = 0
            self.last_fps_ts = now
            self.lbl_fps.setText(f"FPS: {self.current_fps:.1f}")

        display_frame = frame
        if self.is_detecting:
            self.frame_counter += 1
            self.clip_buffer.append(frame.copy())
            elapsed = now - self.detect_start_ts
            self.lbl_elapsed.setText(f"Thời gian nhận diện: {format_seconds(elapsed)}")

            stride = int(self.config.get("inference", {}).get("sliding_window_stride", 8))
            if (
                len(self.clip_buffer) == self.predictor.clip_len
                and self.frame_counter % max(1, stride) == 0
                and (self.predict_worker is None or not self.predict_worker.isRunning())
            ):
                self.predict_worker = ClipPredictWorker(self.predictor, list(self.clip_buffer))
                self.predict_worker.result_ready.connect(self._on_prediction)
                self.predict_worker.error_occurred.connect(self._on_predict_error)
                self.predict_worker.start()

            display_frame = draw_prediction_overlay(
                frame,
                label=self.current_label,
                confidence=self.current_conf,
                fps=self.current_fps,
                extra_text=f"Elapsed: {format_seconds(elapsed)}",
            )

        self.latest_frame = display_frame
        if self.webcam.is_recording:
            self.webcam.write_recorded_frame(display_frame)

        pix = bgr_to_qpixmap(display_frame, self.lbl_canvas.width() - 4, self.lbl_canvas.height() - 4)
        self.lbl_canvas.setPixmap(pix)

    def _on_prediction(self, res: dict[str, Any]) -> None:
        self.current_label = res["label"]
        self.current_conf = float(res["confidence"])
        self.lbl_behavior.setText(f"Hành vi: {self.current_label}")
        self.lbl_conf.setText(f"Độ tin cậy: {self.current_conf:.1f}%")

        t_str = datetime.now().strftime("%H:%M:%S")
        elapsed = round(time.perf_counter() - self.detect_start_ts, 2)
        self.session_history.append(
            {
                "activity": self.current_label,
                "start_str": t_str,
                "end_str": t_str,
                "start_sec": elapsed,
                "end_sec": elapsed,
                "confidence": self.current_conf,
            }
        )
        self.table_hist.insertRow(0)
        self.table_hist.setItem(0, 0, QTableWidgetItem(t_str))
        self.table_hist.setItem(0, 1, QTableWidgetItem(self.current_label))
        self.table_hist.setItem(0, 2, QTableWidgetItem(f"{self.current_conf:.1f}%"))
        if self.table_hist.rowCount() > 100:
            self.table_hist.removeRow(100)

    def _on_predict_error(self, msg: str) -> None:
        self.is_detecting = False
        QMessageBox.critical(self, "Lỗi suy luận Webcam", msg)

    def _take_snapshot(self) -> None:
        if self.latest_frame is None:
            QMessageBox.information(self, "Chưa có khung hình", "Vui lòng bật webcam trước khi chụp ảnh.")
            return
        out = self.webcam.save_screenshot(self.latest_frame, self.config["paths"]["exports_dir"])
        QMessageBox.information(self, "Đã chụp ảnh màn hình", f"Ảnh đã được lưu tại:\n{out}")

    def _start_recording(self) -> None:
        if not self.webcam.is_opened or self.latest_frame is None:
            QMessageBox.warning(self, "Webcam chưa bật", "Vui lòng bật webcam trước khi ghi video.")
            return
        h, w = self.latest_frame.shape[:2]
        out = self.webcam.start_recording(self.config["paths"]["exports_dir"], (h, w), fps=max(10.0, self.current_fps or 20.0))
        self.lbl_rec_status.setText(f"Đang ghi hình: {out.name}")
        self.lbl_rec_status.setStyleSheet("color: #EF4444; font-weight: 700;")

    def _stop_recording(self) -> None:
        saved = self.webcam.stop_recording()
        self.lbl_rec_status.setText("Ghi hình: Không ghi")
        self.lbl_rec_status.setStyleSheet("color: #94A3B8;")
        if saved:
            QMessageBox.information(self, "Đã lưu video", f"Video ghi từ webcam đã lưu tại:\n{saved}")

    def closeEvent(self, event: Any) -> None:
        self._close_webcam()
        super().closeEvent(event)
