"""Trang 5: Huan luyen Mo hinh AI (chia 80/20, bieu do Loss/Acc/Confusion Matrix, quan ly phien ban model_vX)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.dashboard import StatCard
from src.config_utils import load_app_state
from src.model import SUPPORTED_MODELS
from src.model_registry import list_trained_models
from src.trainer import ModelTrainer

matplotlib.use("Qt5Agg")


class TrainingWorker(QThread):
    """Worker chay huan luyen PyTorch tren luong rieng khong lam treo giao dien."""

    progress_updated = pyqtSignal(dict)
    log_message = pyqtSignal(str)
    finished_training = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, trainer: ModelTrainer, params: dict[str, Any]) -> None:
        super().__init__()
        self.trainer = trainer
        self.params = params

    def run(self) -> None:
        try:
            res = self.trainer.train(
                modality=self.params["modality"],
                model_name=self.params["model_name"],
                epochs=self.params["epochs"],
                batch_size=self.params["batch_size"],
                learning_rate=self.params["learning_rate"],
                clip_len=self.params["clip_len"],
                frame_size=self.params["frame_size"],
                split_id=self.params["split_id"],
                max_train_samples=self.params["max_train_samples"],
                max_val_samples=self.params["max_val_samples"],
                max_test_samples=self.params["max_test_samples"],
                use_cache=self.params["use_cache"],
                freeze_backbone=self.params["freeze_backbone"],
                use_class_weights=self.params["use_class_weights"],
                resume_checkpoint=self.params.get("resume_checkpoint"),
                progress_callback=lambda d: self.progress_updated.emit(d),
                log_callback=lambda s: self.log_message.emit(s),
            )
            self.finished_training.emit(res)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class TrainingPage(QWidget):
    """Trang 5 - Cau hinh, huan luyen 80/20, bieu do Loss/Acc/CM va quan ly phien ban model_vX."""

    checkpoint_created = pyqtSignal(str)
    evaluation_updated = pyqtSignal()

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.trainer: ModelTrainer | None = None
        self.worker: TrainingWorker | None = None
        self.is_paused = False
        self.versioned_models: list[dict[str, Any]] = []
        self._build_ui()
        self.refresh_saved_checkpoint_info()
        self.refresh_results_charts()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 12, 18, 12)
        root.setSpacing(10)

        # Header + Badge 80/20
        head = QHBoxLayout()
        tbox = QVBoxLayout()
        lbl_title = QLabel("Trang 5: Huấn luyện & Đánh giá Mô hình AI")
        lbl_title.setProperty("class", "PageTitle")
        lbl_sub = QLabel(
            "Chiến lược chia dữ liệu: 80% Training-pool (10 Train + 2 Validation tài xế) / 20% Testing (3 tài xế độc lập, không rò rỉ dữ liệu)."
        )
        lbl_sub.setProperty("class", "PageSubtitle")
        tbox.addWidget(lbl_title)
        tbox.addWidget(lbl_sub)
        head.addLayout(tbox, stretch=1)

        badge_split = QLabel("CHUẨN CHIA: 80% TRAIN / 20% TEST")
        badge_split.setStyleSheet(
            "background-color: #0E293D; color: #38BDF8; border: 1px solid #0284C7; "
            "border-radius: 10px; padding: 6px 12px; font-weight: 700; font-size: 11px;"
        )
        head.addWidget(badge_split)
        root.addLayout(head)

        # Cau hinh huan luyen
        cfg_group = QGroupBox("Cấu hình Dataset & Huấn luyện")
        form = QFormLayout(cfg_group)
        form.setSpacing(8)

        row_ds = QHBoxLayout()
        self.txt_dataset = QLineEdit(self.config["paths"]["dataset_root"])
        btn_ds = QPushButton("Chọn thư mục")
        btn_ds.clicked.connect(self._browse_dataset)
        row_ds.addWidget(self.txt_dataset, stretch=1)
        row_ds.addWidget(btn_ds)
        form.addRow("Dataset:", row_ds)

        row_mod = QHBoxLayout()
        self.cb_modality = QComboBox()
        for key, text in [
            ("kinect_color", "RGB - Kinect Color (Top-Right)"),
            ("a_column_driver", "IR - A-Column Driver"),
            ("inner_mirror", "IR - Inner Mirror"),
            ("steering_wheel", "IR - Steering Wheel"),
            ("kinect_depth_mp4", "Depth - Kinect Depth MP4"),
        ]:
            self.cb_modality.addItem(text, key)

        self.cb_model = QComboBox()
        for mkey, mdesc in SUPPORTED_MODELS.items():
            self.cb_model.addItem(f"{mkey} — {mdesc}", mkey)
        row_mod.addWidget(self.cb_modality, stretch=1)
        row_mod.addWidget(QLabel("Kiến trúc:"))
        row_mod.addWidget(self.cb_model, stretch=1)
        form.addRow("Dữ liệu & Mô hình:", row_mod)

        row_hp = QHBoxLayout()
        self.sp_epochs = QSpinBox()
        self.sp_epochs.setRange(1, 200)
        self.sp_epochs.setValue(int(self.config["training"].get("epochs", 10)))

        self.sp_batch = QSpinBox()
        self.sp_batch.setRange(1, 64)
        self.sp_batch.setValue(int(self.config["training"].get("batch_size", 8)))

        self.sp_lr = QDoubleSpinBox()
        self.sp_lr.setDecimals(6)
        self.sp_lr.setRange(0.000001, 0.1)
        self.sp_lr.setSingleStep(0.0001)
        self.sp_lr.setValue(float(self.config["training"].get("learning_rate", 0.0003)))

        self.sp_max_samples = QSpinBox()
        self.sp_max_samples.setRange(0, 10000)
        self.sp_max_samples.setValue(0)

        self.cb_clip_len = QComboBox()
        for cl in (8, 12, 16):
            self.cb_clip_len.addItem(f"{cl}f", cl)

        self.cb_frame_size = QComboBox()
        for sz in (96, 112, 160):
            self.cb_frame_size.addItem(f"{sz}px", sz)
        self.cb_frame_size.setCurrentIndex(1)

        for lbl, w in (
            ("Epochs:", self.sp_epochs),
            ("Batch:", self.sp_batch),
            ("LR:", self.sp_lr),
            ("Giới hạn (0=Full):", self.sp_max_samples),
            ("Clip:", self.cb_clip_len),
            ("Size:", self.cb_frame_size),
        ):
            row_hp.addWidget(QLabel(lbl))
            row_hp.addWidget(w)
        form.addRow("Siêu tham số:", row_hp)

        row_opt = QHBoxLayout()
        self.chk_cache = QCheckBox("Cache đa luồng (Nhanh 10–20x)")
        self.chk_cache.setChecked(True)
        self.chk_freeze = QCheckBox("Đóng băng Backbone (Nhanh 2–3x)")
        self.chk_weights = QCheckBox("Cân bằng lớp")
        self.chk_weights.setChecked(True)
        self.chk_resume = QCheckBox("Huấn luyện tiếp (Resume)")
        for w in (self.chk_cache, self.chk_freeze, self.chk_weights, self.chk_resume):
            row_opt.addWidget(w)
        row_opt.addStretch(1)
        form.addRow("Tối ưu & Lưu:", row_opt)

        # Hang chon nhanh che do toc do (Speed Presets)
        row_preset = QHBoxLayout()
        btn_fast = QPushButton("⚡ Chế độ Siêu nhanh (MobileNetV3 + Freeze)")
        btn_fast.clicked.connect(lambda: self._apply_speed_preset("fast"))
        btn_bal = QPushButton("⚖ Cân bằng (ResNet18 + Freeze + Batch 16)")
        btn_bal.clicked.connect(lambda: self._apply_speed_preset("balanced"))
        btn_acc = QPushButton("🎯 Chính xác cao (ResNet18 Full Fine-tune)")
        btn_acc.clicked.connect(lambda: self._apply_speed_preset("accurate"))
        for b in (btn_fast, btn_bal, btn_acc):
            row_preset.addWidget(b)
        row_preset.addStretch(1)
        form.addRow("Chọn nhanh tốc độ:", row_preset)
        root.addWidget(cfg_group)

        # Nut dieu khien + Thanh tien trinh
        ctrl_row = QHBoxLayout()
        self.btn_start = QPushButton("Bắt đầu huấn luyện")
        self.btn_start.setProperty("class", "PrimaryBtn")
        self.btn_start.clicked.connect(self._start_training)

        self.btn_pause = QPushButton("Tạm dừng")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self._toggle_pause)

        self.btn_stop = QPushButton("Dừng huấn luyện")
        self.btn_stop.setProperty("class", "DangerBtn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_training)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.lbl_saved_ckpt = QLabel("Chưa có phiên bản mô hình lưu.")
        self.lbl_saved_ckpt.setStyleSheet("color: #22C55E; font-size: 12px; font-weight: 600;")

        ctrl_row.addWidget(self.btn_start)
        ctrl_row.addWidget(self.btn_pause)
        ctrl_row.addWidget(self.btn_stop)
        ctrl_row.addWidget(self.progress_bar, stretch=1)
        root.addLayout(ctrl_row)

        self.lbl_metrics = QLabel("Epoch: 0/0 | Train Loss: — | Train Acc: — | Val Loss: — | Val Acc: —")
        self.lbl_metrics.setStyleSheet("color: #38BDF8; font-weight: 700;")
        root.addWidget(self.lbl_metrics)
        root.addWidget(self.lbl_saved_ckpt)

        # Tabs: Bieu do + Chi so | Phien ban mo hinh model_vX | Nhat ky
        tabs = QTabWidget()

        # Tab 1: Chi so thuc nghiem + Bieu do Loss / Accuracy / Confusion Matrix
        tab_viz = QWidget()
        tv_l = QVBoxLayout(tab_viz)
        m_grid = QGridLayout()
        m_grid.setSpacing(8)
        self.card_acc = StatCard("TEST ACCURACY", "—", "Chưa có dữ liệu kiểm thử", "#06B6D4")
        self.card_prec = StatCard("PRECISION (MACRO)", "—", "Tập Test 20%", "#3B82F6")
        self.card_rec = StatCard("RECALL (MACRO)", "—", "Tập Test 20%", "#10B981")
        self.card_f1 = StatCard("MACRO F1-SCORE", "—", "Thời gian: —", "#F59E0B")
        m_grid.addWidget(self.card_acc, 0, 0)
        m_grid.addWidget(self.card_prec, 0, 1)
        m_grid.addWidget(self.card_rec, 0, 2)
        m_grid.addWidget(self.card_f1, 0, 3)
        tv_l.addLayout(m_grid)

        self.fig = Figure(figsize=(10.5, 3.0), facecolor="#101B30")
        self.canvas = FigureCanvas(self.fig)
        tv_l.addWidget(self.canvas, stretch=1)
        tabs.addTab(tab_viz, "Biểu đồ Loss • Accuracy • Confusion Matrix")

        # Tab 2: Quan ly cac phien ban mo hinh da luu (model_v1, model_v2, ...)
        tab_ver = QWidget()
        tver_l = QVBoxLayout(tab_ver)
        vbar = QHBoxLayout()
        btn_load_ver = QPushButton("Tải phiên bản đang chọn để nhận diện")
        btn_load_ver.setProperty("class", "PrimaryBtn")
        btn_load_ver.clicked.connect(self._load_selected_version)
        btn_ref_ver = QPushButton("Làm mới danh sách")
        btn_ref_ver.clicked.connect(self.refresh_saved_checkpoint_info)
        vbar.addWidget(btn_load_ver)
        vbar.addWidget(btn_ref_ver)
        vbar.addStretch(1)
        tver_l.addLayout(vbar)

        self.table_versions = QTableWidget(0, 5)
        self.table_versions.setHorizontalHeaderLabels(
            ["Phiên bản", "Kiến trúc", "Loại dữ liệu", "Val Accuracy", "Thời gian lưu"]
        )
        self.table_versions.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_versions.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_versions.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_versions.setAlternatingRowColors(True)
        tver_l.addWidget(self.table_versions, stretch=1)
        tabs.addTab(tab_ver, "Phiên bản Mô hình đã lưu (model_vX)")

        # Tab 3: Nhat ky huan luyen
        tab_log = QWidget()
        tl_l = QVBoxLayout(tab_log)
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        tl_l.addWidget(self.txt_log)
        tabs.addTab(tab_log, "Nhật ký huấn luyện")

        root.addWidget(tabs, stretch=1)

    def set_dataset_path(self, path: str) -> None:
        self.txt_dataset.setText(path)
        self.config["paths"]["dataset_root"] = path

    def _apply_speed_preset(self, mode: str) -> None:
        """Ap dung nhanh cau hinh toi uu toc do cho GTX 1650 Ti."""
        if mode == "fast":
            idx = self.cb_model.findData("mobilenetv3_lstm")
            if idx >= 0:
                self.cb_model.setCurrentIndex(idx)
            self.sp_epochs.setValue(8)
            self.sp_batch.setValue(24)
            self.sp_lr.setValue(0.001)
            self.cb_clip_len.setCurrentIndex(0)  # 8f
            self.cb_frame_size.setCurrentIndex(0)  # 96px
            self.chk_cache.setChecked(True)
            self.chk_freeze.setChecked(True)
            self.chk_weights.setChecked(True)
        elif mode == "balanced":
            idx = self.cb_model.findData("resnet18_lstm")
            if idx >= 0:
                self.cb_model.setCurrentIndex(idx)
            self.sp_epochs.setValue(10)
            self.sp_batch.setValue(16)
            self.sp_lr.setValue(0.0005)
            self.cb_clip_len.setCurrentIndex(0)  # 8f
            self.cb_frame_size.setCurrentIndex(1)  # 112px
            self.chk_cache.setChecked(True)
            self.chk_freeze.setChecked(True)
            self.chk_weights.setChecked(True)
        else:
            idx = self.cb_model.findData("resnet18_lstm")
            if idx >= 0:
                self.cb_model.setCurrentIndex(idx)
            self.sp_epochs.setValue(15)
            self.sp_batch.setValue(16)
            self.sp_lr.setValue(0.0003)
            self.cb_clip_len.setCurrentIndex(0)  # 8f
            self.cb_frame_size.setCurrentIndex(1)  # 112px
            self.chk_cache.setChecked(True)
            self.chk_freeze.setChecked(False)
            self.chk_weights.setChecked(True)

    def refresh_saved_checkpoint_info(self) -> None:
        state = load_app_state(self.config["paths"]["results_dir"])
        last_ckpt = state.get("last_checkpoint", "")
        if last_ckpt and Path(last_ckpt).is_file():
            self.lbl_saved_ckpt.setText(
                f"Trạng thái lưu: Đã lưu sẵn '{Path(last_ckpt).name}' (tự động nạp lại khi mở phần mềm, không cần huấn luyện lại)"
            )
            self.lbl_saved_ckpt.setStyleSheet("color: #22C55E; font-size: 12px; font-weight: 600;")
            self.chk_resume.setEnabled(True)
        else:
            self.lbl_saved_ckpt.setText("Trạng thái lưu: Chưa có checkpoint mặc định nào.")
            self.lbl_saved_ckpt.setStyleSheet("color: #94A3B8; font-size: 12px;")
            self.chk_resume.setChecked(False)
            self.chk_resume.setEnabled(False)

        # Cap nhat bang cac phien ban model_vX + checkpoints
        self.versioned_models = list_trained_models(self.config["paths"]["models_dir"])
        ckpt_dir = Path(self.config["paths"]["checkpoints_dir"])
        for p in sorted(ckpt_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
            self.versioned_models.append(
                {
                    "version": f"ckpt:{p.name}",
                    "model_name": p.stem.split("_")[0],
                    "modality": "kinect_color",
                    "val_accuracy": 0.0,
                    "saved_at": "checkpoints/",
                    "model_path": str(p),
                }
            )

        self.table_versions.setRowCount(len(self.versioned_models))
        for i, m in enumerate(self.versioned_models):
            self.table_versions.setItem(i, 0, QTableWidgetItem(str(m["version"])))
            self.table_versions.setItem(i, 1, QTableWidgetItem(str(m["model_name"])))
            self.table_versions.setItem(i, 2, QTableWidgetItem(str(m["modality"])))
            acc_str = f"{m['val_accuracy']*100:.2f}%" if m["val_accuracy"] > 0 else "Xem Trang 4"
            self.table_versions.setItem(i, 3, QTableWidgetItem(acc_str))
            self.table_versions.setItem(i, 4, QTableWidgetItem(str(m["saved_at"])))

    def refresh_results_charts(self) -> None:
        rdir = Path(self.config["paths"]["results_dir"])
        eval_file = rdir / "latest_evaluation.json"
        hist_file = rdir / "training_history.json"
        ev = json.loads(eval_file.read_text(encoding="utf-8")) if eval_file.is_file() else None
        hd = json.loads(hist_file.read_text(encoding="utf-8")) if hist_file.is_file() else None

        if ev:
            dur = hd.get("total_train_sec") if hd else None
            dur_str = f"Thời gian: {dur:.1f}s" if dur else f"{ev.get('num_samples', 0)} mẫu Test"
            self.card_acc.set_data(f"{ev['accuracy']*100:.2f}%", f"{ev.get('num_samples', 0)} mẫu Test")
            self.card_prec.set_data(f"{ev['precision_macro']*100:.2f}%", "Macro Precision")
            self.card_rec.set_data(f"{ev['recall_macro']*100:.2f}%", "Macro Recall")
            self.card_f1.set_data(f"{ev['macro_f1']*100:.2f}%", dur_str)
        else:
            self.card_acc.set_data("—", "Chưa có dữ liệu kiểm thử")
            self.card_prec.set_data("—", "—")
            self.card_rec.set_data("—", "—")
            self.card_f1.set_data("—", "—")

        self.fig.clear()
        ax1 = self.fig.add_subplot(131)
        ax2 = self.fig.add_subplot(132)
        ax3 = self.fig.add_subplot(133)
        for ax in (ax1, ax2, ax3):
            ax.set_facecolor("#0A1222")
            ax.tick_params(colors="#CBD5E1", labelsize=8)

        if hd and hd.get("history", {}).get("train_loss"):
            h = hd["history"]
            ep = list(range(1, len(h["train_loss"]) + 1))
            ax1.plot(ep, h["train_loss"], label="Train Loss", color="#38BDF8", marker="o")
            ax1.plot(ep, h["val_loss"], label="Val Loss", color="#F59E0B", marker="s")
            ax1.set_title("Biểu đồ Loss", color="#FFFFFF", fontsize=9)
            ax1.legend(facecolor="#101B30", edgecolor="#1E3252", labelcolor="#F1F5F9", fontsize=7)

            ax2.plot(ep, [v * 100 for v in h["train_acc"]], label="Train Acc (%)", color="#38BDF8", marker="o")
            ax2.plot(ep, [v * 100 for v in h["val_acc"]], label="Val Acc (%)", color="#10B981", marker="s")
            ax2.set_title("Biểu đồ Accuracy (%)", color="#FFFFFF", fontsize=9)
            ax2.legend(facecolor="#101B30", edgecolor="#1E3252", labelcolor="#F1F5F9", fontsize=7)
        else:
            ax1.text(0.5, 0.5, "Chưa có dữ liệu Loss", color="#64748B", ha="center", va="center")
            ax2.text(0.5, 0.5, "Chưa có dữ liệu Accuracy", color="#64748B", ha="center", va="center")

        if ev and ev.get("confusion_matrix"):
            cm = np.array(ev["confusion_matrix"])
            ax3.imshow(cm, cmap="Blues", aspect="auto")
            ax3.set_title(f"Confusion Matrix ({cm.shape[0]} lớp)", color="#FFFFFF", fontsize=9)
            ax3.set_xlabel("Predicted", color="#94A3B8", fontsize=8)
            ax3.set_ylabel("Actual", color="#94A3B8", fontsize=8)
        else:
            ax3.text(0.5, 0.5, "Chưa có Confusion Matrix", color="#64748B", ha="center", va="center")

        self.fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.18, wspace=0.28)
        self.canvas.draw()

    def _load_selected_version(self) -> None:
        row = self.table_versions.currentRow()
        if row < 0 or row >= len(self.versioned_models):
            QMessageBox.information(self, "Chưa chọn phiên bản", "Vui lòng chọn một phiên bản mô hình trong bảng.")
            return
        m = self.versioned_models[row]
        self.checkpoint_created.emit(m["model_path"])
        QMessageBox.information(self, "Đã nạp mô hình", f"Đã nạp phiên bản '{m['version']}' sẵn sàng nhận diện tại Trang 4!")

    def _browse_dataset(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục Dataset", self.txt_dataset.text())
        if folder:
            self.txt_dataset.setText(folder)

    def _start_training(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return

        max_tr = self.sp_max_samples.value()
        max_train = max_tr if max_tr > 0 else None
        max_val = max(32, max_tr // 3) if max_tr > 0 else None
        max_test = max(32, max_tr // 3) if max_tr > 0 else None

        self.trainer = ModelTrainer(
            dataset_root=self.txt_dataset.text().strip(),
            checkpoints_dir=self.config["paths"]["checkpoints_dir"],
            results_dir=self.config["paths"]["results_dir"],
            models_dir=self.config["paths"]["models_dir"],
            device_str="auto",
        )

        resume_ckpt = None
        if self.chk_resume.isChecked():
            state = load_app_state(self.config["paths"]["results_dir"])
            cand = state.get("last_checkpoint", "")
            if cand and Path(cand).is_file():
                resume_ckpt = cand

        params = {
            "modality": self.cb_modality.currentData(),
            "model_name": self.cb_model.currentData(),
            "epochs": self.sp_epochs.value(),
            "batch_size": self.sp_batch.value(),
            "learning_rate": self.sp_lr.value(),
            "clip_len": int(self.cb_clip_len.currentData()),
            "frame_size": int(self.cb_frame_size.currentData()),
            "split_id": int(self.config["dataset"].get("split_id", 0)),
            "max_train_samples": max_train,
            "max_val_samples": max_val,
            "max_test_samples": max_test,
            "use_cache": self.chk_cache.isChecked(),
            "freeze_backbone": self.chk_freeze.isChecked(),
            "use_class_weights": self.chk_weights.isChecked(),
            "resume_checkpoint": resume_ckpt,
        }

        self.txt_log.clear()
        self.progress_bar.setValue(0)
        self.is_paused = False
        self.btn_start.setEnabled(False)
        self.btn_pause.setEnabled(True)
        self.btn_pause.setText("Tạm dừng")
        self.btn_stop.setEnabled(True)

        self.worker = TrainingWorker(self.trainer, params)
        self.worker.progress_updated.connect(self._on_progress)
        self.worker.log_message.connect(self.txt_log.append)
        self.worker.finished_training.connect(self._on_finished)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.start()

    def _toggle_pause(self) -> None:
        if self.trainer is None:
            return
        self.is_paused = not self.is_paused
        self.trainer.set_paused(self.is_paused)
        self.btn_pause.setText("Tiếp tục" if self.is_paused else "Tạm dừng")
        self.txt_log.append("[INFO] Đã tạm dừng huấn luyện." if self.is_paused else "[INFO] Tiếp tục huấn luyện...")

    def _stop_training(self) -> None:
        if self.trainer is not None:
            self.trainer.request_stop()
            self.txt_log.append("[INFO] Đang yêu cầu dừng huấn luyện an toàn...")

    def _on_progress(self, d: dict[str, Any]) -> None:
        self.progress_bar.setValue(int(d.get("progress", 0)))
        self.lbl_metrics.setText(
            f"Epoch: {d['epoch']}/{d['epochs']} (Batch {d['batch']}/{d['total_batches']}) | "
            f"Train Loss: {d['train_loss']:.4f} | Train Acc: {d['train_acc']*100:.2f}% | "
            f"Val Loss: {d['val_loss']:.4f} | Val Acc: {d['val_acc']*100:.2f}%"
        )

    def _on_finished(self, res: dict[str, Any]) -> None:
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setValue(100 if not res.get("stopped") else self.progress_bar.value())

        ckpt = res.get("checkpoint_path")
        vinfo = res.get("version_info")
        ev = res.get("evaluation")
        self.evaluation_updated.emit()
        self.refresh_results_charts()
        if ckpt:
            self.checkpoint_created.emit(ckpt)
            self.refresh_saved_checkpoint_info()
            ver_str = f"Phiên bản mới: {vinfo['version']} ({vinfo['dir']})\n" if vinfo else ""
            eval_str = (
                f"\nKết quả Testing (20% tài xế độc lập):\n"
                f"• Accuracy: {ev['accuracy']*100:.2f}% | Precision: {ev['precision_macro']*100:.2f}%\n"
                f"• Recall: {ev['recall_macro']*100:.2f}% | Macro-F1: {ev['macro_f1']*100:.2f}%\n"
                f"• Tổng thời gian huấn luyện: {res.get('total_train_sec', 0):.1f} giây"
                if ev
                else ""
            )
            QMessageBox.information(
                self,
                "Huấn luyện hoàn tất & Đã tự động lưu phiên bản mới",
                f"{ver_str}File trọng số: {ckpt}{eval_str}\n\n"
                "Hệ thống đã tự động nạp mô hình này và sẽ tự nạp lại ở lần mở sau!",
            )

    def _on_error(self, msg: str) -> None:
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.txt_log.append(f"[LỖI] {msg}")
        QMessageBox.critical(self, "Lỗi huấn luyện", msg)
