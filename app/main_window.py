"""Cua so chinh PyQt5 voi giao dien Dark Mode AI hien dai, TopHeaderBar trang thai & Sidebar dong bo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.dataset_page import DatasetManagerPage
from app.detection_page import DetectionPage
from app.evaluation_page import EvaluationPage
from app.history_page import HistoryPage
from app.model_page import ModelPage
from app.research_overview_page import ResearchOverviewPage
from app.styles import DARK_AI_STYLESHEET
from app.training_page import TrainingPage
from src.config_utils import load_app_state, save_app_state, setup_logger
from src.history_manager import HistoryManager
from src.model_registry import list_trained_models
from src.predictor import BehaviorPredictor

logger = setup_logger("main_window")


class MainWindow(QMainWindow):
    """Cua so chinh Driver Behavior Recognition System (Dark Mode AI Research Suite)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.setWindowTitle(f"{config['project']['name']} — Multimodal AI Research Platform")
        self.resize(1400, 860)
        self.setMinimumSize(1120, 700)
        self.setStyleSheet(DARK_AI_STYLESHEET)

        inf_cfg = config.get("inference", {})
        self.predictor = BehaviorPredictor(
            device_preference=inf_cfg.get("device", "auto"),
            smoothing_window=int(inf_cfg.get("smoothing_window", 3)),
        )
        self.history_manager = HistoryManager(config["paths"]["results_dir"])

        self._page_titles: list[str] = []
        self._build_ui()
        self._auto_load_saved_model()
        self._refresh_header_pills()

    def _auto_load_saved_model(self) -> None:
        results_dir = self.config["paths"]["results_dir"]
        state = load_app_state(results_dir)
        ckpt_path = state.get("last_checkpoint", "")

        if not ckpt_path and "last_checkpoint" not in state:
            versioned = list_trained_models(self.config["paths"]["models_dir"])
            if versioned:
                ckpt_path = versioned[0]["model_path"]
            else:
                ckpt_dir = Path(self.config["paths"]["checkpoints_dir"])
                candidates = sorted(
                    list(ckpt_dir.glob("*.pt")) + list(ckpt_dir.glob("*.pth")),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if candidates:
                    ckpt_path = str(candidates[0])

        if ckpt_path and Path(ckpt_path).is_file():
            try:
                self.model_page.set_checkpoint_and_load(ckpt_path, silent=True)
                self.detection_page.refresh_model_selector()
                self.training_page.refresh_saved_checkpoint_info()
                logger.info("Tu dong nap lai mo hinh da luu: %s", ckpt_path)
            except Exception as exc:
                logger.warning("Khong the tu dong nap checkpoint %s: %s", ckpt_path, exc)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ===== 1. SIDEBAR BEN TRAI =====
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(258)
        side_l = QVBoxLayout(sidebar)
        side_l.setContentsMargins(12, 14, 12, 14)
        side_l.setSpacing(6)

        brand = QFrame()
        brand.setObjectName("SidebarBrand")
        bl = QVBoxLayout(brand)
        bl.setContentsMargins(10, 8, 10, 8)
        bl.setSpacing(2)
        lbl_app = QLabel("◈ DRIVER AI RESEARCH")
        lbl_app.setObjectName("SidebarTitle")
        lbl_sub = QLabel("Multimodal Behavior Recognition\nVisual • Pose • Eye/Gaze")
        lbl_sub.setObjectName("SidebarSub")
        bl.addWidget(lbl_app)
        bl.addWidget(lbl_sub)
        side_l.addWidget(brand)
        side_l.addSpacing(8)

        # Cac trang chuc nang (bo Trang 3 cu, giu day du cac chuc nang dang chay tot)
        self.research_page = ResearchOverviewPage(self.config)
        self.dataset_page = DatasetManagerPage(self.config)
        self.detection_page = DetectionPage(self.config, self.predictor, self.history_manager)
        self.training_page = TrainingPage(self.config)
        self.evaluation_page = EvaluationPage(self.config, self.predictor)
        self.model_page = ModelPage(self.config, self.predictor)
        self.history_page = HistoryPage(self.config, self.history_manager)

        self.stack = QStackedWidget()
        pages = [
            ("📚  1. Tổng quan Nghiên cứu", "Tổng quan Nghiên cứu Khoa học (Related Work)", self.research_page),
            ("🗂  2. Quản lý Dataset", "Chọn, Kiểm tra & Quản lý Dataset", self.dataset_page),
            ("🎯  4. Nhận diện Hành vi", "Nhận diện Hành vi Đa phương thức (Visual + Pose + Eye/Gaze)", self.detection_page),
            ("⚙  5. Huấn luyện (80/20)", "Huấn luyện & Đánh giá Mô hình AI (80/20)", self.training_page),
            ("📊  Thống kê & Đánh giá", "Thống kê & Đánh giá Thực nghiệm", self.evaluation_page),
            ("🧠  Quản lý Mô hình AI", "Quản lý Checkpoint & Thiết bị CUDA/CPU", self.model_page),
            ("🧾  Lịch sử & Xuất CSV", "Quản lý Kết quả & Lịch sử Nhận diện", self.history_page),
        ]

        self.nav_buttons: list[QPushButton] = []
        self._page_titles = []
        for idx, (nav_label, header_title, page_widget) in enumerate(pages):
            if idx == 4:
                sep = QLabel("TIỆN ÍCH & ĐÁNH GIÁ")
                sep.setStyleSheet("color: #64748B; font-size: 10px; font-weight: 700; padding: 10px 8px 2px 8px;")
                side_l.addWidget(sep)
            self.stack.addWidget(page_widget)
            self._page_titles.append(header_title)
            btn = QPushButton(nav_label)
            btn.setProperty("class", "NavButton")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _checked, i=idx: self._switch_page(i))
            side_l.addWidget(btn)
            self.nav_buttons.append(btn)

        side_l.addStretch(1)
        lbl_ver = QLabel("v2.1 Dark AI Suite • PyQt5 + PyTorch + MediaPipe")
        lbl_ver.setStyleSheet("color: #64748B; font-size: 10px; padding: 6px 8px;")
        side_l.addWidget(lbl_ver)

        # ===== 2. KHU VUC PHAI: TOP HEADER BAR + NOI DUNG CHINH =====
        right_container = QWidget()
        right_l = QVBoxLayout(right_container)
        right_l.setContentsMargins(0, 0, 0, 0)
        right_l.setSpacing(0)

        top_bar = QFrame()
        top_bar.setObjectName("TopHeaderBar")
        top_bar.setFixedHeight(54)
        tb_l = QHBoxLayout(top_bar)
        tb_l.setContentsMargins(20, 8, 20, 8)
        tb_l.setSpacing(10)

        self.lbl_header_title = QLabel("Driver Behavior Recognition")
        self.lbl_header_title.setObjectName("HeaderPageTitle")
        tb_l.addWidget(self.lbl_header_title, stretch=1)

        self.pill_device = QLabel("● Thiết bị: —")
        self.pill_device.setProperty("class", "StatusPill")
        self.pill_model = QLabel("● Mô hình: Chưa tải")
        self.pill_model.setProperty("class", "StatusPill")
        self.pill_dataset = QLabel("● Dataset: —")
        self.pill_dataset.setProperty("class", "StatusPill")

        for pill in (self.pill_device, self.pill_model, self.pill_dataset):
            tb_l.addWidget(pill)

        right_l.addWidget(top_bar)
        right_l.addWidget(self.stack, stretch=1)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(right_container, stretch=1)

        # Dong bo signal giua cac trang
        self.dataset_page.dataset_changed.connect(self._on_dataset_changed)
        self.model_page.model_changed.connect(self._on_model_state_changed)
        self.detection_page.model_changed.connect(self._on_model_state_changed)
        self.detection_page.history_updated.connect(self.history_page.refresh_history)
        self.training_page.checkpoint_created.connect(self._on_checkpoint_created)
        self.training_page.evaluation_updated.connect(self.evaluation_page.refresh_results)

        self._switch_page(0)

    def _refresh_header_pills(self) -> None:
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
            self.pill_device.setText(f"● {str(self.predictor.device).upper()}: {dev_name}")
            self.pill_device.setStyleSheet(
                "QLabel.StatusPill { background-color: #0E293D; border: 1px solid #0284C7; color: #38BDF8; border-radius: 12px; padding: 4px 11px; font-size: 11px; font-weight: 600; }"
            )
        else:
            self.pill_device.setText("● CPU Mode")

        if self.predictor.is_loaded:
            mname = self.predictor.meta.get("model_name", "AI")
            self.pill_model.setText(f"● AI: {mname} (Sẵn sàng)")
            self.pill_model.setStyleSheet(
                "QLabel.StatusPill { background-color: #064E3B; border: 1px solid #10B981; color: #6EE7B7; border-radius: 12px; padding: 4px 11px; font-size: 11px; font-weight: 600; }"
            )
        else:
            self.pill_model.setText("● AI: Chưa nạp mô hình")
            self.pill_model.setStyleSheet(
                "QLabel.StatusPill { background-color: #451A03; border: 1px solid #F59E0B; color: #FDE68A; border-radius: 12px; padding: 4px 11px; font-size: 11px; font-weight: 600; }"
            )

        ds_p = Path(self.config["paths"]["dataset_root"])
        exists = ds_p.is_dir()
        self.pill_dataset.setText(f"● Dataset: {ds_p.name}" + ("" if exists else " (Chưa thấy)"))
        self.pill_dataset.setStyleSheet(
            "QLabel.StatusPill { background-color: #111F38; border: 1px solid #22C55E; color: #BBF7D0; border-radius: 12px; padding: 4px 11px; font-size: 11px; font-weight: 600; }"
            if exists
            else "QLabel.StatusPill { background-color: #450A0A; border: 1px solid #EF4444; color: #FCA5A5; border-radius: 12px; padding: 4px 11px; font-size: 11px; font-weight: 600; }"
        )

    def _switch_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        if 0 <= index < len(self._page_titles):
            self.lbl_header_title.setText(self._page_titles[index])
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if index == 2:
            self.detection_page.refresh_model_selector()
        elif index == 3:
            self.training_page.refresh_saved_checkpoint_info()
            self.training_page.refresh_results_charts()
        elif index == 4:
            self.evaluation_page.refresh_results()
        elif index == 5:
            self.model_page.refresh_status()
        elif index == 6:
            self.history_page.refresh_history()
        self._refresh_header_pills()

    def _on_model_state_changed(self) -> None:
        self.detection_page.refresh_model_selector()
        self.training_page.refresh_saved_checkpoint_info()
        self.model_page.refresh_status()
        self._refresh_header_pills()

    def _on_checkpoint_created(self, ckpt_path: str) -> None:
        self.model_page.set_checkpoint_and_load(ckpt_path, silent=True)
        save_app_state(self.config["paths"]["results_dir"], {"last_checkpoint": ckpt_path})
        self._on_model_state_changed()

    def _on_dataset_changed(self, new_dataset_path: str) -> None:
        self.config["paths"]["dataset_root"] = new_dataset_path
        self.training_page.set_dataset_path(new_dataset_path)
        self._refresh_header_pills()
        logger.info("Da dong bo Dataset moi sang toan bo ung dung: %s", new_dataset_path)

    def closeEvent(self, event: Any) -> None:
        self.dataset_page.closeEvent(event)
        self.detection_page.closeEvent(event)
        super().closeEvent(event)
