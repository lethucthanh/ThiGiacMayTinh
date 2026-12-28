"""Trang 2: Nhan dien hanh vi tu video co san (phat video, chay AI tren QThread, xuat video & CSV)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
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
from src.video_processor import VideoBehaviorProcessor, export_segments_to_csv

matplotlib.use("Qt5Agg")


class VideoInferenceWorker(QThread):
    """Worker chay nhan dien video tren luong rieng de khong treo giao dien PyQt5."""

    frame_ready = pyqtSignal(object, str, float, int)
    finished_result = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        predictor: BehaviorPredictor,
        video_path: str,
        output_video_path: str | None = None,
        stride: int = 8,
    ) -> None:
        super().__init__()
        self.processor = VideoBehaviorProcessor(predictor=predictor, stride=stride)
        self.video_path = video_path
        self.output_video_path = output_video_path

    def request_stop(self) -> None:
        self.processor.request_stop()

    def run(self) -> None:
        try:
            def on_progress(data: dict[str, Any]) -> None:
                self.frame_ready.emit(
                    data["frame"], data["label"], float(data["confidence"]), int(data["progress"])
                )

            res = self.processor.process_video(
                video_path=self.video_path,
                output_video_path=self.output_video_path,
                progress_callback=on_progress,
            )
            self.finished_result.emit(res)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class VideoPage(QWidget):
    """Trang Nhan dien hanh vi tu video."""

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

        self.video_path: str | None = None
        self.cap: cv2.VideoCapture | None = None
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._next_playback_frame)

        self.worker: VideoInferenceWorker | None = None
        self.last_result: dict[str, Any] | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        lbl_title = QLabel("Nhận diện Hành vi từ Video")
        lbl_title.setProperty("class", "PageTitle")
        root.addWidget(lbl_title)

        # Thanh nut dieu khien
        bar = QHBoxLayout()
        self.btn_choose = QPushButton("Chọn video")
        self.btn_choose.clicked.connect(self._choose_video)

        self.btn_play = QPushButton("Phát")
        self.btn_play.clicked.connect(self._play_video)
        self.btn_pause = QPushButton("Tạm dừng")
        self.btn_pause.clicked.connect(self._pause_video)
        self.btn_stop = QPushButton("Dừng")
        self.btn_stop.clicked.connect(self._stop_all)

        self.btn_detect = QPushButton("Bắt đầu nhận diện")
        self.btn_detect.setProperty("class", "PrimaryBtn")
        self.btn_detect.clicked.connect(lambda: self._start_detection(export_video=False))

        self.btn_export_video = QPushButton("Xuất video kết quả")
        self.btn_export_video.clicked.connect(lambda: self._start_detection(export_video=True))

        self.btn_export_csv = QPushButton("Xuất CSV")
        self.btn_export_csv.clicked.connect(self._export_csv)

        for b in (
            self.btn_choose,
            self.btn_play,
            self.btn_pause,
            self.btn_stop,
            self.btn_detect,
            self.btn_export_video,
            self.btn_export_csv,
        ):
            bar.addWidget(b)
        bar.addStretch(1)
        root.addLayout(bar)

        self.lbl_file = QLabel("Chưa chọn video nào (Hỗ trợ MP4, AVI, MOV)")
        self.lbl_file.setProperty("class", "PageSubtitle")
        root.addWidget(self.lbl_file)

        # Khu vuc chia doi: Trai (Video) | Phai (Ket qua + Bang + Bieu do)
        splitter = QSplitter(Qt.Horizontal)

        # Ben trai: khung hien thi video + thanh tien trinh
        left_w = QWidget()
        left_l = QVBoxLayout(left_w)
        left_l.setContentsMargins(0, 0, 6, 0)
        self.lbl_video = QLabel("Khung hiển thị video\n(Nhấn 'Chọn video' để bắt đầu)")
        self.lbl_video.setProperty("class", "VideoCanvas")
        self.lbl_video.setAlignment(Qt.AlignCenter)
        self.lbl_video.setMinimumSize(520, 360)
        left_l.addWidget(self.lbl_video, stretch=1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        left_l.addWidget(self.progress_bar)
        splitter.addWidget(left_w)

        # Ben phai: Ket qua hien tai + Bang doan hanh vi + Bieu do
        right_w = QWidget()
        right_l = QVBoxLayout(right_w)
        right_l.setContentsMargins(6, 0, 0, 0)

        res_box = QGroupBox("Kết quả nhận diện hiện tại")
        res_l = QVBoxLayout(res_box)
        self.lbl_cur_behavior = QLabel("Hành vi: —")
        self.lbl_cur_behavior.setStyleSheet("color: #22D3EE; font-size: 16px; font-weight: 700;")
        self.lbl_cur_conf = QLabel("Độ tin cậy: 0.0%")
        self.lbl_cur_conf.setStyleSheet("color: #E2E8F0; font-size: 13px;")
        res_l.addWidget(self.lbl_cur_behavior)
        res_l.addWidget(self.lbl_cur_conf)
        right_l.addWidget(res_box)

        seg_box = QGroupBox("Danh sách hành vi theo thời gian")
        seg_l = QVBoxLayout(seg_box)
        self.table_segments = QTableWidget(0, 4)
        self.table_segments.setHorizontalHeaderLabels(["Hành vi", "Bắt đầu", "Kết thúc", "Độ tin cậy"])
        self.table_segments.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_segments.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_segments.setAlternatingRowColors(True)
        seg_l.addWidget(self.table_segments)
        right_l.addWidget(seg_box, stretch=1)

        chart_box = QGroupBox("Biểu đồ thống kê hành vi")
        chart_l = QVBoxLayout(chart_box)
        self.fig = Figure(figsize=(4.2, 2.3), facecolor="#111C2E")
        self.canvas = FigureCanvas(self.fig)
        chart_l.addWidget(self.canvas)
        right_l.addWidget(chart_box, stretch=1)

        splitter.addWidget(right_w)
        splitter.setSizes([620, 460])
        root.addWidget(splitter, stretch=1)

    def _choose_video(self) -> None:
        self._stop_all()
        start_dir = self.config["paths"].get("dataset_root", "")
        fpath, _ = QFileDialog.getOpenFileName(
            self, "Chọn video đầu vào", start_dir, "Video Files (*.mp4 *.avi *.mov);;All Files (*)"
        )
        if not fpath:
            return
        self.video_path = fpath
        self.lbl_file.setText(f"Video đang chọn: {fpath}")
        self._open_for_playback(fpath)

    def _open_for_playback(self, fpath: str) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(fpath)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "Lỗi mở video", f"Không thể đọc file video:\n{fpath}")
            self.cap = None
            return
        ret, frame = self.cap.read()
        if ret and frame is not None:
            self._show_frame(frame)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _show_frame(self, frame_bgr: Any) -> None:
        pix = bgr_to_qpixmap(frame_bgr, self.lbl_video.width() - 4, self.lbl_video.height() - 4)
        self.lbl_video.setPixmap(pix)

    def _play_video(self) -> None:
        if not self.video_path:
            QMessageBox.information(self, "Chưa chọn video", "Vui lòng chọn một file video trước.")
            return
        if self.worker is not None and self.worker.isRunning():
            return
        if self.cap is None or not self.cap.isOpened():
            self._open_for_playback(self.video_path)
        if self.cap is not None:
            fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 20.0
            self.play_timer.start(max(15, int(1000 / fps)))

    def _pause_video(self) -> None:
        self.play_timer.stop()

    def _next_playback_frame(self) -> None:
        if self.cap is None:
            self.play_timer.stop()
            return
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.play_timer.stop()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return
        self._show_frame(frame)

    def _stop_all(self) -> None:
        self.play_timer.stop()
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()
            self.worker.wait(2000)
        if self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self._show_frame(frame)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.progress_bar.setValue(0)

    def _start_detection(self, export_video: bool = False) -> None:
        if not self.video_path:
            QMessageBox.warning(self, "Chưa chọn video", "Vui lòng chọn video trước khi nhận diện.")
            return
        if not self.predictor.is_loaded:
            QMessageBox.warning(
                self,
                "Chưa có mô hình AI",
                "Chưa tải mô hình AI đã huấn luyện.\nVui lòng vào trang 'Quản lý mô hình' để tải checkpoint hoặc vào trang 'Huấn luyện' để huấn luyện mô hình trước.",
            )
            return

        self.play_timer.stop()
        if self.worker is not None and self.worker.isRunning():
            return

        out_video_path: str | None = None
        if export_video:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            exports_dir = Path(self.config["paths"]["exports_dir"])
            out_video_path = str(exports_dir / f"detected_{Path(self.video_path).stem}_{stamp}.mp4")

        self.progress_bar.setValue(0)
        self.btn_detect.setEnabled(False)
        self.btn_export_video.setEnabled(False)

        stride = int(self.config.get("inference", {}).get("sliding_window_stride", 8))
        self.worker = VideoInferenceWorker(
            predictor=self.predictor,
            video_path=self.video_path,
            output_video_path=out_video_path,
            stride=stride,
        )
        self.worker.frame_ready.connect(self._on_worker_frame)
        self.worker.finished_result.connect(self._on_worker_finished)
        self.worker.error_occurred.connect(self._on_worker_error)
        self.worker.start()

    def _on_worker_frame(self, frame_bgr: Any, label: str, conf: float, pct: int) -> None:
        self._show_frame(frame_bgr)
        self.lbl_cur_behavior.setText(f"Hành vi: {label}")
        self.lbl_cur_conf.setText(f"Độ tin cậy: {conf:.1f}%")
        self.progress_bar.setValue(pct)

    def _on_worker_finished(self, res: dict[str, Any]) -> None:
        self.btn_detect.setEnabled(True)
        self.btn_export_video.setEnabled(True)
        self.progress_bar.setValue(100)
        self.last_result = res

        segments = res.get("segments", [])
        self.table_segments.setRowCount(len(segments))
        for i, seg in enumerate(segments):
            self.table_segments.setItem(i, 0, QTableWidgetItem(str(seg["activity"])))
            self.table_segments.setItem(i, 1, QTableWidgetItem(str(seg["start_str"])))
            self.table_segments.setItem(i, 2, QTableWidgetItem(str(seg["end_str"])))
            self.table_segments.setItem(i, 3, QTableWidgetItem(f"{seg['confidence']:.1f}%"))

        counts = res.get("behavior_counts", {})
        self._update_chart(counts)

        # Tu dong luu lich su nhan dien
        if segments:
            top_behavior = max(counts.items(), key=lambda kv: kv[1])[0] if counts else segments[0]["activity"]
            avg_conf = sum(s["confidence"] for s in segments) / len(segments)
            self.history_manager.add_record(
                mode="Video",
                source=res.get("video_path", ""),
                top_behavior=top_behavior,
                avg_confidence=avg_conf,
                segments=segments,
                output_video=res.get("output_video_path"),
            )
            self.history_updated.emit()

        if res.get("output_video_path"):
            QMessageBox.information(
                self, "Hoàn tất xuất video", f"Đã lưu video kết quả tại:\n{res['output_video_path']}"
            )

    def _on_worker_error(self, msg: str) -> None:
        self.btn_detect.setEnabled(True)
        self.btn_export_video.setEnabled(True)
        QMessageBox.critical(self, "Lỗi nhận diện video", msg)

    def _update_chart(self, counts: dict[str, int]) -> None:
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor("#0A1322")
        if counts:
            items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
            labels = [k for k, _ in items][::-1]
            values = [v for _, v in items][::-1]
            ax.barh(labels, values, color="#06B6D4")
            ax.tick_params(colors="#E2E8F0", labelsize=8)
            ax.set_xlabel("Số cửa sổ dự đoán", color="#94A3B8", fontsize=8)
        else:
            ax.text(0.5, 0.5, "Chưa có dữ liệu thống kê", color="#64748B", ha="center", va="center")
            ax.axis("off")
        self.fig.tight_layout()
        self.canvas.draw()

    def _export_csv(self) -> None:
        if not self.last_result or not self.last_result.get("segments"):
            QMessageBox.information(self, "Chưa có kết quả", "Hãy chạy nhận diện video trước khi xuất CSV.")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = str(Path(self.config["paths"]["exports_dir"]) / f"video_result_{stamp}.csv")
        fpath, _ = QFileDialog.getSaveFileName(self, "Lưu báo cáo CSV", default_name, "CSV Files (*.csv)")
        if not fpath:
            return
        out = export_segments_to_csv(self.last_result["segments"], fpath)
        QMessageBox.information(self, "Xuất CSV thành công", f"Đã lưu file CSV tại:\n{out}")

    def closeEvent(self, event: Any) -> None:
        self._stop_all()
        if self.cap is not None:
            self.cap.release()
        super().closeEvent(event)
