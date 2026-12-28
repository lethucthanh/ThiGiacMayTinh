"""Trang 4: Nhan dien Hanh vi Tai xe Da phuong thuc (Webcam + Video + MediaPipe Pose + Eye/Gaze + Visual AI)."""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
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
from src.config_utils import save_app_state
from src.eye_gaze_analyzer import EyeGazeAnalyzer
from src.history_manager import HistoryManager
from src.model_registry import list_trained_models
from src.multimodal_fusion import MultimodalDecisionEngine
from src.pose_analyzer import PoseAnalyzer
from src.predictor import BehaviorPredictor
from src.video_processor import draw_prediction_overlay, export_segments_to_csv, format_seconds
from src.webcam import WebcamController, list_available_cameras


class VisualClipWorker(QThread):
    """Chay suy luan mo hinh hinh anh (CNN-LSTM / 3D CNN) tren luong rieng de giu FPS muot."""

    predicted = pyqtSignal(dict)

    def __init__(self, predictor: BehaviorPredictor, frames: list[np.ndarray]) -> None:
        super().__init__()
        self.predictor = predictor
        self.frames = frames

    def run(self) -> None:
        try:
            res = self.predictor.predict_clip(self.frames, use_smoothing=True)
            self.predicted.emit(res)
        except Exception:
            pass


class DetectionPage(QWidget):
    """Trang 4 - Nhan dien hanh vi tu Webcam hoac Video voi Pose + Eye/Gaze + Visual AI."""

    history_updated = pyqtSignal()
    model_changed = pyqtSignal()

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

        self.pose_analyzer = PoseAnalyzer()
        self.eye_analyzer = EyeGazeAnalyzer(ear_threshold=0.21, drowsy_seconds=1.5)
        self.webcam = WebcamController()
        self.video_cap: cv2.VideoCapture | None = None
        self.video_path: str | None = None
        self.source_mode: str = "webcam"  # "webcam" | "video"

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._process_next_frame)

        self.is_running = False
        self.is_paused = False
        self.frame_idx = 0
        self.start_ts = 0.0
        self.last_fps_ts = time.perf_counter()
        self.fps_cnt = 0
        self.current_fps = 0.0

        self.clip_buffer: deque[np.ndarray] = deque(maxlen=16)
        self.visual_worker: VisualClipWorker | None = None
        self.visual_label: str | None = None
        self.visual_conf: float = 0.0
        self.session_logs: list[dict[str, Any]] = []

        self._build_ui()
        self.refresh_model_selector()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # Header + Chon mo hinh da luu
        top = QHBoxLayout()
        tbox = QVBoxLayout()
        lbl_title = QLabel("Trang 4: Nhận diện Hành vi Đa phương thức (AI + Khớp xương + Ánh mắt)")
        lbl_title.setProperty("class", "PageTitle")
        lbl_sub = QLabel(
            "Kết hợp đồng thời: Mô hình AI hình ảnh + MediaPipe Pose (khớp xương) + MediaPipe Face Mesh (mắt/hướng nhìn/buồn ngủ)."
        )
        lbl_sub.setProperty("class", "PageSubtitle")
        tbox.addWidget(lbl_title)
        tbox.addWidget(lbl_sub)
        top.addLayout(tbox, stretch=1)

        top.addWidget(QLabel("Mô hình đã lưu:"))
        self.cb_models = QComboBox()
        self.cb_models.setMinimumWidth(240)
        top.addWidget(self.cb_models)

        btn_load_m = QPushButton("Tải mô hình")
        btn_load_m.clicked.connect(self._load_selected_model)
        top.addWidget(btn_load_m)

        btn_browse_m = QPushButton("Chọn file .pth/.pt")
        btn_browse_m.clicked.connect(self._browse_model_file)
        top.addWidget(btn_browse_m)
        root.addLayout(top)

        # Thanh dieu khien nguon & chuc nang AI
        ctrl = QHBoxLayout()
        self.cb_camera = QComboBox()
        for i in range(4):
            self.cb_camera.addItem(f"Webcam {i}", i)
        ctrl.addWidget(self.cb_camera)

        btn_scan = QPushButton("Quét cam")
        btn_scan.clicked.connect(self._scan_cameras)
        btn_cam = QPushButton("Nhận diện Webcam")
        btn_cam.setProperty("class", "PrimaryBtn")
        btn_cam.clicked.connect(self._start_webcam_mode)

        btn_vid = QPushButton("Tải Video lên")
        btn_vid.setProperty("class", "PrimaryBtn")
        btn_vid.clicked.connect(self._start_video_mode)

        self.btn_pause = QPushButton("Tạm dừng")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._toggle_pause)

        self.btn_stop = QPushButton("Dừng & Lưu kết quả")
        self.btn_stop.setProperty("class", "DangerBtn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_detection)

        btn_csv = QPushButton("Xuất CSV")
        btn_csv.clicked.connect(self._export_csv)

        for b in (btn_scan, btn_cam, btn_vid, self.btn_pause, self.btn_stop, btn_csv):
            ctrl.addWidget(b)
        ctrl.addStretch(1)
        root.addLayout(ctrl)

        # Checkbox bat/tat 3 phuong thuc AI
        mod_bar = QHBoxLayout()
        self.chk_visual = QCheckBox("1. AI Hình ảnh (CNN-LSTM / 3D CNN)")
        self.chk_visual.setChecked(True)
        self.chk_pose = QCheckBox("2. Khớp xương (MediaPipe Pose)")
        self.chk_pose.setChecked(True)
        self.chk_eye = QCheckBox("3. Mắt & Hướng nhìn (Face Mesh + EAR)")
        self.chk_eye.setChecked(True)

        self.lbl_model_status = QLabel("Mô hình AI: —")
        self.lbl_model_status.setStyleSheet("color: #22D3EE; font-weight: 600;")

        for w in (self.chk_visual, self.chk_pose, self.chk_eye):
            mod_bar.addWidget(w)
        mod_bar.addStretch(1)
        mod_bar.addWidget(self.lbl_model_status)
        root.addLayout(mod_bar)

        # Khung chinh chia 2 ben
        splitter = QSplitter(Qt.Horizontal)

        # Trai: Video live + Banner canh bao
        left_w = QWidget()
        left_l = QVBoxLayout(left_w)
        left_l.setContentsMargins(0, 0, 6, 0)

        self.lbl_alert = QLabel("TRẠNG THÁI: SẴN SÀNG — Chọn Webcam hoặc Tải Video lên để bắt đầu")
        self.lbl_alert.setAlignment(Qt.AlignCenter)
        self.lbl_alert.setStyleSheet(
            "background-color: #0E293D; color: #22D3EE; border: 1px solid #06B6D4; "
            "border-radius: 8px; padding: 10px; font-size: 14px; font-weight: 700;"
        )
        left_l.addWidget(self.lbl_alert)

        self.lbl_video = QLabel("Khung hình trực tiếp\n(Hiển thị Video + Bộ khung xương Pose + Điểm nhận diện mắt & hướng nhìn)")
        self.lbl_video.setProperty("class", "VideoCanvas")
        self.lbl_video.setAlignment(Qt.AlignCenter)
        self.lbl_video.setMinimumSize(680, 440)
        left_l.addWidget(self.lbl_video, stretch=1)
        splitter.addWidget(left_w)

        # Phai: 3 den trang thai + Ket qua + Thanh do tin cay + Pose/Eye + Lich su
        right_w = QWidget()
        right_l = QVBoxLayout(right_w)
        right_l.setContentsMargins(6, 0, 0, 0)

        # 3 den trang thai phan biet ro: An toan / Khong an toan / Nguy hiem (Buon ngu)
        ind_row = QHBoxLayout()
        ind_row.setSpacing(6)
        self.ind_normal = QLabel("● AN TOÀN")
        self.ind_distracted = QLabel("● KHÔNG AN TOÀN")
        self.ind_drowsy = QLabel("● BUỒN NGỦ")
        for ind in (self.ind_normal, self.ind_distracted, self.ind_drowsy):
            ind.setAlignment(Qt.AlignCenter)
            ind.setStyleSheet(
                "background-color: #101B30; color: #64748B; border: 1px solid #1E3252; "
                "border-radius: 7px; padding: 6px 4px; font-size: 11px; font-weight: 700;"
            )
            ind_row.addWidget(ind)
        right_l.addLayout(ind_row)

        fused_box = QGroupBox("Kết quả tổng hợp (Multimodal AI)")
        fl = QVBoxLayout(fused_box)
        self.lbl_behavior = QLabel("Hành vi: —")
        self.lbl_behavior.setStyleSheet("color: #38BDF8; font-size: 16px; font-weight: 800;")
        self.lbl_behavior.setWordWrap(True)
        self.lbl_conf = QLabel("Độ tin cậy AI hình ảnh: 0.0%  |  FPS: 0.0")
        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setFormat("Độ tin cậy: %p%")
        self.lbl_reason = QLabel("Phân tích: —")
        self.lbl_reason.setWordWrap(True)
        self.lbl_reason.setProperty("class", "PageSubtitle")
        fl.addWidget(self.lbl_behavior)
        fl.addWidget(self.lbl_conf)
        fl.addWidget(self.conf_bar)
        fl.addWidget(self.lbl_reason)
        right_l.addWidget(fused_box)

        pose_eye_box = QGroupBox("Chi tiết Khớp xương (Pose) & Ánh mắt (Eye/Gaze)")
        pel = QVBoxLayout(pose_eye_box)
        self.lbl_pose_info = QLabel("Tư thế cơ thể: Chưa có dữ liệu")
        self.lbl_pose_info.setWordWrap(True)
        self.lbl_eye_info = QLabel("Mắt & Hướng nhìn: EAR=0.00 | Hướng nhìn: — | Nhắm mắt: 0.0s | Chớp mắt: 0/phút")
        self.lbl_eye_info.setWordWrap(True)
        pel.addWidget(self.lbl_pose_info)
        pel.addWidget(self.lbl_eye_info)
        right_l.addWidget(pose_eye_box)

        hist_box = QGroupBox("Lịch sử nhận diện theo thời gian")
        hl = QVBoxLayout(hist_box)
        self.table_log = QTableWidget(0, 4)
        self.table_log.setHorizontalHeaderLabels(["Thời gian", "Hành vi", "Độ tin cậy", "Cảnh báo"])
        self.table_log.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_log.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_log.setAlternatingRowColors(True)
        hl.addWidget(self.table_log)
        right_l.addWidget(hist_box, stretch=1)

        splitter.addWidget(right_w)
        splitter.setSizes([820, 380])
        root.addWidget(splitter, stretch=1)

    def refresh_model_selector(self) -> None:
        self.cb_models.clear()
        versioned = list_trained_models(self.config["paths"]["models_dir"])
        for m in versioned:
            self.cb_models.addItem(
                f"{m['version']} — {m['model_name']} ({m['modality']}, Val {m['val_accuracy']*100:.1f}%)",
                m["model_path"],
            )
        ckpt_dir = Path(self.config["paths"]["checkpoints_dir"])
        for p in sorted(ckpt_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
            self.cb_models.addItem(f"[checkpoint] {p.name}", str(p))

        if self.predictor.is_loaded:
            mname = self.predictor.meta.get("model_name", "N/A")
            self.lbl_model_status.setText(f"Mô hình AI: {mname} ({str(self.predictor.device).upper()})")
            self.lbl_model_status.setStyleSheet("color: #22C55E; font-weight: 700;")
        else:
            self.lbl_model_status.setText("Mô hình AI: Chưa tải (chỉ chạy Pose + Eye/Gaze)")
            self.lbl_model_status.setStyleSheet("color: #F59E0B; font-weight: 700;")

    def _load_selected_model(self) -> None:
        path = self.cb_models.currentData()
        if not path:
            QMessageBox.information(self, "Chưa có mô hình", "Chưa có mô hình nào được lưu. Hãy huấn luyện ở Trang 5 hoặc chọn file .pth/.pt.")
            return
        self._load_model_path(path)

    def _browse_model_file(self) -> None:
        fpath, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn mô hình đã huấn luyện",
            self.config["paths"]["models_dir"],
            "PyTorch Model (*.pth *.pt);;All Files (*)",
        )
        if fpath:
            self._load_model_path(fpath)

    def _load_model_path(self, fpath: str) -> None:
        try:
            meta = self.predictor.load_checkpoint(fpath)
            save_app_state(self.config["paths"]["results_dir"], {"last_checkpoint": self.predictor.checkpoint_path})
            self.refresh_model_selector()
            self.model_changed.emit()
            QMessageBox.information(self, "Đã tải mô hình", f"Đã nạp thành công {meta['model_name']} lên {self.predictor.device}.")
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi tải mô hình", str(exc))

    def _scan_cameras(self) -> None:
        cams = list_available_cameras(max_index=5)
        self.cb_camera.clear()
        if not cams:
            self.cb_camera.addItem("Không tìm thấy camera", 0)
            QMessageBox.warning(self, "Không có camera", "Không phát hiện webcam khả dụng.")
        else:
            for c in cams:
                self.cb_camera.addItem(f"Webcam {c}", c)

    def _reset_session(self) -> None:
        self.eye_analyzer.reset_state()
        self.predictor.reset_smoothing()
        self.clip_buffer = deque(maxlen=self.predictor.clip_len)
        self.frame_idx = 0
        self.start_ts = time.perf_counter()
        self.last_fps_ts = time.perf_counter()
        self.fps_cnt = 0
        self.visual_label = None
        self.visual_conf = 0.0
        self.session_logs.clear()
        self.table_log.setRowCount(0)
        self.is_paused = False
        self.btn_pause.setText("Tạm dừng")
        self.btn_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)

    def _start_webcam_mode(self) -> None:
        self._stop_detection(save_history=False)
        cam_idx = int(self.cb_camera.currentData() or 0)
        ok, msg = self.webcam.open(cam_idx)
        if not ok:
            QMessageBox.critical(self, "Lỗi mở Webcam", msg)
            return
        self.source_mode = "webcam"
        self.video_path = f"Camera {cam_idx}"
        self._reset_session()
        self.is_running = True
        self.timer.start(30)

    def _start_video_mode(self) -> None:
        self._stop_detection(save_history=False)
        fpath, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn video để nhận diện hành vi",
            self.config["paths"]["dataset_root"],
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        if not fpath:
            return
        cap = cv2.VideoCapture(fpath)
        if not cap.isOpened():
            QMessageBox.critical(self, "Lỗi mở video", f"Không thể đọc tệp video:\n{fpath}")
            return
        self.video_cap = cap
        self.video_path = fpath
        self.source_mode = "video"
        self._reset_session()
        self.is_running = True
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 20.0
        self.timer.start(max(15, int(1000 / min(fps, 30.0))))

    def _toggle_pause(self) -> None:
        if not self.is_running:
            return
        self.is_paused = not self.is_paused
        self.btn_pause.setText("Tiếp tục" if self.is_paused else "Tạm dừng")

    def _stop_detection(self, save_history: bool = True) -> None:
        self.timer.stop()
        was_running = self.is_running
        self.is_running = False
        self.is_paused = False
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)

        if self.webcam.is_opened:
            self.webcam.close()
        if self.video_cap is not None:
            self.video_cap.release()
            self.video_cap = None

        if save_history and was_running and self.session_logs:
            counts: dict[str, int] = {}
            for s in self.session_logs:
                counts[s["activity"]] = counts.get(s["activity"], 0) + 1
            top_b = max(counts.items(), key=lambda kv: kv[1])[0]
            avg_c = sum(s["confidence"] for s in self.session_logs) / len(self.session_logs)
            self.history_manager.add_record(
                mode="Webcam (Multimodal)" if self.source_mode == "webcam" else "Video (Multimodal)",
                source=str(self.video_path or ""),
                top_behavior=top_b,
                avg_confidence=avg_c,
                segments=self.session_logs,
            )
            self.history_updated.emit()

    def _process_next_frame(self) -> None:
        if not self.is_running or self.is_paused:
            return

        if self.source_mode == "webcam":
            ret, frame = self.webcam.read_frame()
        else:
            ret, frame = self.video_cap.read() if self.video_cap is not None else (False, None)

        if not ret or frame is None:
            self._stop_detection(save_history=True)
            QMessageBox.information(self, "Hoàn tất", "Đã kết thúc luồng video / camera và lưu kết quả nhận diện.")
            return

        self.frame_idx += 1
        now = time.perf_counter()
        self.fps_cnt += 1
        if now - self.last_fps_ts >= 0.5:
            self.current_fps = self.fps_cnt / (now - self.last_fps_ts)
            self.fps_cnt = 0
            self.last_fps_ts = now

        # 1. Visual AI (Sliding Window)
        if self.chk_visual.isChecked() and self.predictor.is_loaded:
            self.clip_buffer.append(frame.copy())
            stride = int(self.config.get("inference", {}).get("sliding_window_stride", 8))
            if (
                len(self.clip_buffer) == self.predictor.clip_len
                and self.frame_idx % max(1, stride) == 0
                and (self.visual_worker is None or not self.visual_worker.isRunning())
            ):
                self.visual_worker = VisualClipWorker(self.predictor, list(self.clip_buffer))
                self.visual_worker.predicted.connect(self._on_visual_predicted)
                self.visual_worker.start()

        # 2. Pose Estimation (MediaPipe Pose)
        annotated = frame.copy()
        if self.chk_pose.isChecked():
            pose_info = self.pose_analyzer.analyze(annotated, draw=True)
            annotated = pose_info["annotated_frame"]
        else:
            pose_info = {"detected": False, "posture": "Đã tắt", "head_down": False, "leaning": False, "head_turn": "Thẳng", "hand_near_face": False}

        # 3. Eye/Gaze Recognition (MediaPipe Face Mesh + EAR theo thoi gian lien tuc)
        if self.chk_eye.isChecked():
            eye_info = self.eye_analyzer.analyze(annotated, timestamp=now, draw=True)
            annotated = eye_info["annotated_frame"]
        else:
            eye_info = {"detected": False, "ear_avg": 0.0, "gaze_direction": "Đã tắt", "closed_duration_sec": 0.0, "blinks_per_min": 0.0, "perclos": 0.0, "drowsy_alert": False, "distracted_gaze": False}

        # 4. Multimodal Decision Fusion (ap dung nguong tin cay an toan)
        min_safe_conf = float(self.config.get("inference", {}).get("confidence_threshold", 0.50)) * 100.0
        fused = MultimodalDecisionEngine.fuse(
            visual_label=self.visual_label if (self.chk_visual.isChecked() and self.predictor.is_loaded) else None,
            visual_conf=self.visual_conf,
            pose_info=pose_info,
            eye_info=eye_info,
            min_safe_confidence=min_safe_conf,
        )

        # Cap nhat giao dien & overlay
        self._update_alert_banner(fused["alert_level"], fused["alert_text"])
        self.lbl_behavior.setText(f"Hành vi: {fused['fused_behavior']}")
        self.lbl_conf.setText(f"Độ tin cậy AI hình ảnh: {fused['visual_confidence']:.1f}%  |  FPS: {self.current_fps:.1f}")
        conf_val = int(min(100, max(0, round(fused["visual_confidence"]))))
        self.conf_bar.setValue(conf_val)
        if conf_val < int(min_safe_conf):
            self.conf_bar.setStyleSheet(
                "QProgressBar::chunk { background-color: #EF4444; border-radius: 6px; }"
            )
        elif conf_val < 75:
            self.conf_bar.setStyleSheet(
                "QProgressBar::chunk { background-color: #F59E0B; border-radius: 6px; }"
            )
        else:
            self.conf_bar.setStyleSheet(
                "QProgressBar::chunk { background-color: #10B981; border-radius: 6px; }"
            )
        self.lbl_reason.setText(f"Phân tích: {fused['reasons']}")
        self.lbl_pose_info.setText(f"Tư thế (Pose): {pose_info['posture']}")
        self.lbl_eye_info.setText(
            f"Mắt (EAR={eye_info['ear_avg']:.2f}) | Hướng nhìn: {eye_info['gaze_direction']} | "
            f"Nhắm mắt: {eye_info['closed_duration_sec']:.1f}s | Chớp mắt: {eye_info['blinks_per_min']:.0f}/phút | PERCLOS: {eye_info['perclos']:.0f}%"
        )

        display = draw_prediction_overlay(
            annotated,
            label=fused["fused_behavior"],
            confidence=fused["visual_confidence"],
            fps=self.current_fps,
            extra_text=f"Pose: {pose_info['posture']} | Gaze: {eye_info['gaze_direction']}",
        )
        self.lbl_video.setPixmap(bgr_to_qpixmap(display, self.lbl_video.width() - 4, self.lbl_video.height() - 4))

        # Ghi log moi ~15 frame (~0.5-1s)
        if self.frame_idx % 15 == 0:
            t_str = datetime.now().strftime("%H:%M:%S")
            elapsed = round(now - self.start_ts, 2)
            self.session_logs.append(
                {
                    "activity": fused["fused_behavior"],
                    "start_str": t_str,
                    "end_str": t_str,
                    "start_sec": elapsed,
                    "end_sec": elapsed,
                    "confidence": fused["visual_confidence"],
                }
            )
            self.table_log.insertRow(0)
            self.table_log.setItem(0, 0, QTableWidgetItem(t_str))
            self.table_log.setItem(0, 1, QTableWidgetItem(fused["fused_behavior"]))
            self.table_log.setItem(0, 2, QTableWidgetItem(f"{fused['visual_confidence']:.1f}%"))
            self.table_log.setItem(0, 3, QTableWidgetItem(fused["alert_level"]))
            if self.table_log.rowCount() > 100:
                self.table_log.removeRow(100)

    def _on_visual_predicted(self, res: dict[str, Any]) -> None:
        self.visual_label = res["label"]
        self.visual_conf = float(res["confidence"])

    def _update_alert_banner(self, level: str, text: str) -> None:
        self.lbl_alert.setText(text)
        off_style = (
            "background-color: #101B30; color: #475569; border: 1px solid #1E3252; "
            "border-radius: 7px; padding: 6px 4px; font-size: 11px; font-weight: 700;"
        )
        self.ind_normal.setStyleSheet(off_style)
        self.ind_distracted.setStyleSheet(off_style)
        self.ind_drowsy.setStyleSheet(off_style)

        if level == "DANGER":
            self.lbl_alert.setStyleSheet(
                "background-color: #7F1D1D; color: #FFFFFF; border: 2px solid #EF4444; "
                "border-radius: 8px; padding: 10px; font-size: 14px; font-weight: 700;"
            )
            self.ind_drowsy.setStyleSheet(
                "background-color: #991B1B; color: #FFFFFF; border: 2px solid #EF4444; "
                "border-radius: 7px; padding: 6px 4px; font-size: 11px; font-weight: 800;"
            )
        elif level == "WARNING":
            self.lbl_alert.setStyleSheet(
                "background-color: #78350F; color: #FEF3C7; border: 2px solid #F59E0B; "
                "border-radius: 8px; padding: 10px; font-size: 14px; font-weight: 700;"
            )
            self.ind_distracted.setStyleSheet(
                "background-color: #92400E; color: #FEF3C7; border: 2px solid #F59E0B; "
                "border-radius: 7px; padding: 6px 4px; font-size: 11px; font-weight: 800;"
            )
        else:
            self.lbl_alert.setStyleSheet(
                "background-color: #064E3B; color: #D1FAE5; border: 1px solid #10B981; "
                "border-radius: 8px; padding: 10px; font-size: 14px; font-weight: 700;"
            )
            self.ind_normal.setStyleSheet(
                "background-color: #065F46; color: #D1FAE5; border: 2px solid #10B981; "
                "border-radius: 7px; padding: 6px 4px; font-size: 11px; font-weight: 800;"
            )

    def _export_csv(self) -> None:
        if not self.session_logs:
            QMessageBox.information(self, "Chưa có dữ liệu", "Hãy chạy nhận diện trước khi xuất CSV.")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_p = str(Path(self.config["paths"]["exports_dir"]) / f"multimodal_detection_{stamp}.csv")
        fpath, _ = QFileDialog.getSaveFileName(self, "Lưu kết quả CSV", default_p, "CSV Files (*.csv)")
        if fpath:
            out = export_segments_to_csv(self.session_logs, fpath)
            QMessageBox.information(self, "Xuất CSV thành công", f"Đã lưu file CSV tại:\n{out}")

    def closeEvent(self, event: Any) -> None:
        self._stop_detection(save_history=False)
        self.pose_analyzer.close()
        self.eye_analyzer.close()
        super().closeEvent(event)
