"""Trang 4: Quan ly mo hinh AI (chon checkpoint, kiem tra tuong thich, tai mo hinh, chon CPU/CUDA)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.config_utils import save_app_state
from src.predictor import BehaviorPredictor


class ModelPage(QWidget):
    """Trang quan ly checkpoint va thiet bi suy luan dung chung cho Video va Webcam."""

    model_changed = pyqtSignal()

    def __init__(self, config: dict[str, Any], predictor: BehaviorPredictor) -> None:
        super().__init__()
        self.config = config
        self.predictor = predictor
        self._build_ui()
        self.refresh_status()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        lbl_title = QLabel("Quản lý Mô hình AI")
        lbl_title.setProperty("class", "PageTitle")
        lbl_sub = QLabel("Chọn checkpoint đã huấn luyện, kiểm tra tính tương thích và thiết lập thiết bị CPU / CUDA.")
        lbl_sub.setProperty("class", "PageSubtitle")
        root.addWidget(lbl_title)
        root.addWidget(lbl_sub)

        # Trang thai hien tai
        status_group = QGroupBox("Trạng thái mô hình đang sử dụng")
        form = QFormLayout(status_group)
        self.lbl_status = QLabel("Chưa tải mô hình")
        self.lbl_status.setStyleSheet("color: #F59E0B; font-weight: 700;")
        self.lbl_model_name = QLabel("—")
        self.lbl_modality = QLabel("—")
        self.lbl_classes = QLabel("—")
        self.lbl_input_cfg = QLabel("—")
        self.lbl_ckpt_path = QLabel("—")
        self.lbl_ckpt_path.setWordWrap(True)

        form.addRow("Trạng thái:", self.lbl_status)
        form.addRow("Kiến trúc mô hình:", self.lbl_model_name)
        form.addRow("Loại dữ liệu:", self.lbl_modality)
        form.addRow("Số lớp hành vi:", self.lbl_classes)
        form.addRow("Cấu hình đầu vào:", self.lbl_input_cfg)
        form.addRow("Đường dẫn checkpoint:", self.lbl_ckpt_path)
        root.addWidget(status_group)

        # Chon checkpoint va thiet bi
        ctrl_group = QGroupBox("Nạp checkpoint & Thiết bị xử lý")
        ctrl_layout = QVBoxLayout(ctrl_group)

        row_file = QHBoxLayout()
        self.txt_path = QLineEdit()
        self.txt_path.setPlaceholderText("Chọn file checkpoint (.pt hoặc .pth) trong thư mục checkpoints/...")
        btn_browse = QPushButton("Chọn checkpoint")
        btn_browse.clicked.connect(self._browse_checkpoint)
        row_file.addWidget(self.txt_path, stretch=1)
        row_file.addWidget(btn_browse)
        ctrl_layout.addLayout(row_file)

        row_dev = QHBoxLayout()
        row_dev.addWidget(QLabel("Thiết bị xử lý:"))
        self.cb_device = QComboBox()
        if torch.cuda.is_available():
            self.cb_device.addItem(f"CUDA ({torch.cuda.get_device_name(0)})", "cuda")
        self.cb_device.addItem("CPU", "cpu")
        self.cb_device.currentIndexChanged.connect(self._on_device_changed)
        row_dev.addWidget(self.cb_device)
        row_dev.addStretch(1)

        btn_check = QPushButton("Kiểm tra tương thích")
        btn_check.clicked.connect(self._check_compatibility)
        btn_load = QPushButton("Tải mô hình")
        btn_load.setProperty("class", "PrimaryBtn")
        btn_load.clicked.connect(lambda: self._load_model(silent=False))
        btn_unload = QPushButton("Gỡ mô hình")
        btn_unload.setProperty("class", "DangerBtn")
        btn_unload.clicked.connect(self._unload_model)

        row_dev.addWidget(btn_check)
        row_dev.addWidget(btn_load)
        row_dev.addWidget(btn_unload)
        ctrl_layout.addLayout(row_dev)
        root.addWidget(ctrl_group)

        # Log thong tin kiem tra
        log_group = QGroupBox("Thông tin cấu hình & Kiểm tra tương thích")
        log_layout = QVBoxLayout(log_group)
        self.txt_info = QTextEdit()
        self.txt_info.setReadOnly(True)
        log_layout.addWidget(self.txt_info)
        root.addWidget(log_group, stretch=1)

    def _browse_checkpoint(self) -> None:
        start_dir = self.config["paths"]["checkpoints_dir"]
        fpath, _ = QFileDialog.getOpenFileName(
            self, "Chọn file Checkpoint AI", start_dir, "PyTorch Checkpoint (*.pt *.pth);;All Files (*)"
        )
        if fpath:
            self.txt_path.setText(fpath)
            self._check_compatibility()

    def _on_device_changed(self) -> None:
        dev_key = self.cb_device.currentData()
        dev = self.predictor.set_device(dev_key)
        self.txt_info.append(f"[INFO] Đã chuyển thiết bị xử lý sang: {dev}")
        self.model_changed.emit()

    def _check_compatibility(self) -> None:
        fpath = self.txt_path.text().strip()
        if not fpath:
            QMessageBox.warning(self, "Thiếu tệp", "Vui lòng chọn file checkpoint trước.")
            return
        info = self.predictor.check_checkpoint(fpath)
        if info.get("compatible"):
            self.txt_info.append(
                f"[OK] Checkpoint tương thích!\n"
                f"  - Kiến trúc : {info['model_name']}\n"
                f"  - Dữ liệu   : {info['modality']}\n"
                f"  - Số lớp    : {info['num_classes']}\n"
                f"  - Clip len  : {info['clip_len']} frames | Kích thước: {info['frame_size']}x{info['frame_size']}\n"
                f"  - Epoch     : {info['epoch']} | Val Acc: {info['val_accuracy']*100:.2f}%\n"
                f"  - Thời gian : {info['saved_at']}"
            )
        else:
            self.txt_info.append(f"[LỖI] Checkpoint KHÔNG tương thích: {info.get('error')}")

    def _load_model(self, silent: bool = False) -> None:
        fpath = self.txt_path.text().strip()
        if not fpath:
            if not silent:
                QMessageBox.warning(self, "Thiếu tệp", "Vui lòng chọn file checkpoint trước khi tải.")
            return
        try:
            dev_key = self.cb_device.currentData()
            self.predictor.set_device(dev_key)
            meta = self.predictor.load_checkpoint(fpath)
            save_app_state(
                self.config["paths"]["results_dir"],
                {"last_checkpoint": self.predictor.checkpoint_path, "device": dev_key},
            )
            self.refresh_status()
            self.txt_info.append(
                f"[THÀNH CÔNG] Đã tải và lưu mặc định mô hình '{meta['model_name']}' lên {self.predictor.device}."
            )
            self.model_changed.emit()
            if not silent:
                QMessageBox.information(
                    self,
                    "Tải mô hình thành công",
                    f"Đã nạp mô hình {meta['model_name']} sẵn sàng nhận diện và lưu tự động cho lần mở sau.",
                )
        except Exception as exc:
            self.txt_info.append(f"[LỖI] Không thể tải mô hình: {exc}")
            if not silent:
                QMessageBox.critical(self, "Lỗi tải mô hình", str(exc))

    def _unload_model(self) -> None:
        self.predictor.unload()
        save_app_state(self.config["paths"]["results_dir"], {"last_checkpoint": ""})
        self.refresh_status()
        self.txt_info.append("[INFO] Đã gỡ mô hình khỏi bộ nhớ và xóa trạng thái tự nạp.")
        self.model_changed.emit()

    def set_checkpoint_and_load(self, path: str, silent: bool = True) -> None:
        self.txt_path.setText(path)
        self._load_model(silent=silent)

    def refresh_status(self) -> None:
        if self.predictor.is_loaded:
            m = self.predictor.meta
            self.lbl_status.setText("Đã huấn luyện & Đã nạp (Sẵn sàng)")
            self.lbl_status.setStyleSheet("color: #22C55E; font-weight: 700;")
            self.lbl_model_name.setText(str(m.get("model_name", "—")))
            self.lbl_modality.setText(str(m.get("modality", "—")))
            self.lbl_classes.setText(f"{m.get('num_classes', 0)} lớp hành vi")
            self.lbl_input_cfg.setText(
                f"{m.get('clip_len', 16)} frames × {m.get('frame_size', 112)}×{m.get('frame_size', 112)} | "
                f"Val Acc: {m.get('val_accuracy', 0.0)*100:.2f}%"
            )
            self.lbl_ckpt_path.setText(str(self.predictor.checkpoint_path or "—"))
        else:
            self.lbl_status.setText("Chưa tải mô hình (Chưa sẵn sàng nhận diện)")
            self.lbl_status.setStyleSheet("color: #F59E0B; font-weight: 700;")
            self.lbl_model_name.setText("—")
            self.lbl_modality.setText("—")
            self.lbl_classes.setText("—")
            self.lbl_input_cfg.setText("—")
            self.lbl_ckpt_path.setText("—")
