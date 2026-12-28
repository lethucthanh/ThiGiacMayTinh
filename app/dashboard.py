"""Trang 1: Tong quan he thong (Dashboard)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.styles import apply_card_shadow
from src.history_manager import HistoryManager
from src.predictor import BehaviorPredictor


class StatCard(QFrame):
    """The hien thi mot chi so tong quan co bo goc, vien nhan mau va do bong hien dai."""

    def __init__(self, title: str, value: str = "—", subtitle: str = "", accent_color: str = "#06B6D4") -> None:
        super().__init__()
        self.setObjectName("StatCard")
        self.setStyleSheet(
            f"QFrame#StatCard {{ background-color: #101B30; border: 1px solid #1E3252; "
            f"border-left: 4px solid {accent_color}; border-radius: 11px; }}"
        )
        apply_card_shadow(self, blur=14, y_offset=3)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(3)

        self.lbl_title = QLabel(title)
        self.lbl_title.setProperty("class", "CardTitle")
        self.lbl_value = QLabel(value)
        self.lbl_value.setStyleSheet(f"color: {accent_color}; font-size: 19px; font-weight: 800;")
        self.lbl_sub = QLabel(subtitle)
        self.lbl_sub.setProperty("class", "PageSubtitle")
        self.lbl_sub.setWordWrap(True)

        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_value)
        layout.addWidget(self.lbl_sub)

    def set_data(self, value: str, subtitle: str | None = None) -> None:
        self.lbl_value.setText(value)
        if subtitle is not None:
            self.lbl_sub.setText(subtitle)


class DashboardPage(QWidget):
    """Trang Tong quan hien thi thong tin de tai, dataset, mo hinh AI, GPU va lich su gan day."""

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
        self._build_ui()
        self.refresh_data()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        # Header
        header_row = QHBoxLayout()
        title_box = QVBoxLayout()
        lbl_name = QLabel(self.config["project"]["name"])
        lbl_name.setProperty("class", "PageTitle")
        lbl_topic = QLabel(
            f"Đề tài: {self.config['project']['title_vi']}\n"
            f"({self.config['project']['title_en']})"
        )
        lbl_topic.setProperty("class", "PageSubtitle")
        title_box.addWidget(lbl_name)
        title_box.addWidget(lbl_topic)

        btn_refresh = QPushButton("Làm mới thống kê")
        btn_refresh.setProperty("class", "PrimaryBtn")
        btn_refresh.clicked.connect(self.refresh_data)

        header_row.addLayout(title_box, stretch=1)
        header_row.addWidget(btn_refresh, alignment=Qt.AlignTop)
        root.addLayout(header_row)

        # 4 stat cards
        grid = QGridLayout()
        grid.setSpacing(12)
        self.card_videos = StatCard("TỔNG SỐ VIDEO DATASET", "—", "Drive&Act (RGB, IR, Depth)")
        self.card_classes = StatCard("SỐ LỚP HÀNH VI", "—", "Phân cấp midlevel split_0")
        self.card_model = StatCard("TRẠNG THÁI MÔ HÌNH AI", "Chưa tải", "Cần tải checkpoint hoặc huấn luyện")
        self.card_device = StatCard("THIẾT BỊ XỬ LÝ", "—", "CPU / NVIDIA CUDA")

        grid.addWidget(self.card_videos, 0, 0)
        grid.addWidget(self.card_classes, 0, 1)
        grid.addWidget(self.card_model, 0, 2)
        grid.addWidget(self.card_device, 0, 3)
        root.addLayout(grid)

        # Dataset summary box
        ds_group = QGroupBox("Thông tin Dataset Drive&Act thực tế trên máy tính")
        ds_layout = QVBoxLayout(ds_group)
        self.lbl_dataset_detail = QLabel("Đang đọc báo cáo khảo sát dataset...")
        self.lbl_dataset_detail.setWordWrap(True)
        self.lbl_dataset_detail.setStyleSheet("color: #CBD5E1; line-height: 1.5;")
        ds_layout.addWidget(self.lbl_dataset_detail)
        root.addWidget(ds_group)

        # Recent activity table
        act_group = QGroupBox("Hoạt động nhận diện gần đây")
        act_layout = QVBoxLayout(act_group)
        self.table_recent = QTableWidget(0, 5)
        self.table_recent.setHorizontalHeaderLabels(
            ["Thời gian", "Chế độ", "Nguồn đầu vào", "Hành vi chính", "Độ tin cậy (%)"]
        )
        self.table_recent.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_recent.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_recent.setAlternatingRowColors(True)
        act_layout.addWidget(self.table_recent)
        root.addWidget(act_group, stretch=1)

    def refresh_data(self) -> None:
        # 1. Doc dataset_report.json neu co
        report_path = Path(self.config["paths"]["results_dir"]) / "dataset_report.json"
        if report_path.is_file():
            try:
                rep = json.loads(report_path.read_text(encoding="utf-8"))
                self.card_videos.set_data(
                    f"{rep.get('total_videos', 0)} video",
                    f"Dung lượng: {rep.get('total_size_human', 'N/A')} | Lỗi: {rep.get('total_corrupted_videos', 0)}",
                )
                self.card_classes.set_data(
                    f"{rep.get('num_classes_midlevel_split0', 0)} lớp",
                    "Benchmark Drive&Act midlevel (split_0)",
                )
                mods = rep.get("modalities", {})
                rgb_list = ", ".join(mods.get("RGB", [])) or "Không có"
                ir_list = ", ".join(mods.get("IR", [])) or "Không có"
                depth_list = ", ".join(mods.get("Depth", [])) or "Không có"
                skel_txt = "Có" if mods.get("Skeleton") else "Không có sẵn trong bộ tải về"
                self.lbl_dataset_detail.setText(
                    f"• Đường dẫn gốc: {rep.get('dataset_root', '')}\n"
                    f"• Video RGB: {rgb_list}  |  Video Depth: {depth_list}\n"
                    f"• Video IR (3 góc nhìn): {ir_list}\n"
                    f"• Skeleton: {skel_txt}  |  Annotations: activities_3s (đã đối chiếu 0 video thiếu)"
                )
            except Exception as exc:
                self.lbl_dataset_detail.setText(f"Không thể đọc báo cáo dataset: {exc}")
        else:
            self.card_videos.set_data("Chưa khảo sát", "Chạy src/dataset_inspector.py")
            self.card_classes.set_data("—", "Chưa có báo cáo")

        # 2. Trang thai mo hinh AI
        if self.predictor.is_loaded:
            mname = self.predictor.meta.get("model_name", "N/A")
            ncls = self.predictor.meta.get("num_classes", 0)
            val_acc = self.predictor.meta.get("val_accuracy", 0.0) * 100.0
            self.card_model.set_data("Đã sẵn sàng", f"{mname} | {ncls} lớp | Val Acc: {val_acc:.1f}%")
        else:
            self.card_model.set_data("Chưa tải", "Vào 'Quản lý mô hình' hoặc 'Huấn luyện'")

        # 3. Thiet bi xu ly
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            active_dev = str(self.predictor.device).upper()
            self.card_device.set_data(active_dev, f"GPU sẵn sàng: {gpu_name}")
        else:
            self.card_device.set_data("CPU", "Không phát hiện GPU CUDA")

        # 4. Lich su gan day
        records = self.history_manager.load_all()[:8]
        self.table_recent.setRowCount(len(records))
        for r_idx, rec in enumerate(records):
            self.table_recent.setItem(r_idx, 0, QTableWidgetItem(str(rec.get("timestamp", ""))))
            self.table_recent.setItem(r_idx, 1, QTableWidgetItem(str(rec.get("mode", ""))))
            self.table_recent.setItem(r_idx, 2, QTableWidgetItem(Path(str(rec.get("source", ""))).name))
            self.table_recent.setItem(r_idx, 3, QTableWidgetItem(str(rec.get("top_behavior", ""))))
            self.table_recent.setItem(r_idx, 4, QTableWidgetItem(f"{rec.get('avg_confidence', 0.0):.1f}%"))
