"""Trang 6: Thong ke va Danh gia mo hinh (chi hien thi chi so thuc te tu tap kiem thu)."""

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
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.dashboard import StatCard
from src.data_loader import create_dataloaders
from src.evaluation import evaluate_model
from src.predictor import BehaviorPredictor

matplotlib.use("Qt5Agg")


class EvalWorker(QThread):
    finished_eval = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, config: dict[str, Any], predictor: BehaviorPredictor, max_samples: int | None) -> None:
        super().__init__()
        self.config = config
        self.predictor = predictor
        self.max_samples = max_samples

    def run(self) -> None:
        try:
            modality = self.predictor.meta.get("modality", "kinect_color")
            _, _, test_loader, _ = create_dataloaders(
                dataset_root=self.config["paths"]["dataset_root"],
                modality=modality,
                split_id=int(self.config["dataset"].get("split_id", 0)),
                clip_len=self.predictor.clip_len,
                frame_size=self.predictor.frame_size,
                batch_size=int(self.config["training"].get("batch_size", 8)),
                num_workers=0,
                max_train_samples=16,
                max_val_samples=16,
                max_test_samples=self.max_samples,
            )
            res = evaluate_model(
                model=self.predictor.model,
                data_loader=test_loader,
                class_names=self.predictor.class_names,
                device=self.predictor.device,
                results_dir=self.config["paths"]["results_dir"],
                meta=self.predictor.meta,
            )
            self.finished_eval.emit(res)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class EvaluationPage(QWidget):
    """Trang hien thi ket qua danh gia thuc te: Accuracy, Precision, Recall, Macro-F1, Confusion Matrix, Loss/Acc."""

    def __init__(self, config: dict[str, Any], predictor: BehaviorPredictor) -> None:
        super().__init__()
        self.config = config
        self.predictor = predictor
        self.worker: EvalWorker | None = None
        self._build_ui()
        self.refresh_results()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        top = QHBoxLayout()
        title_box = QVBoxLayout()
        lbl_title = QLabel("Thống kê và Đánh giá Mô hình")
        lbl_title.setProperty("class", "PageTitle")
        lbl_sub = QLabel("Chỉ hiển thị các chỉ số đánh giá thực tế từ tập kiểm thử (Test Set) và lịch sử huấn luyện.")
        lbl_sub.setProperty("class", "PageSubtitle")
        title_box.addWidget(lbl_title)
        title_box.addWidget(lbl_sub)
        top.addLayout(title_box, stretch=1)

        top.addWidget(QLabel("Số mẫu Test (0=Full):"))
        self.sp_test_samples = QSpinBox()
        self.sp_test_samples.setRange(0, 5000)
        self.sp_test_samples.setValue(0)
        top.addWidget(self.sp_test_samples)

        self.btn_run_eval = QPushButton("Chạy đánh giá trên tập Test")
        self.btn_run_eval.setProperty("class", "PrimaryBtn")
        self.btn_run_eval.clicked.connect(self._run_evaluation)
        top.addWidget(self.btn_run_eval)

        btn_reload = QPushButton("Tải lại kết quả")
        btn_reload.clicked.connect(self.refresh_results)
        top.addWidget(btn_reload)
        root.addLayout(top)

        # 4 the chi so
        grid = QGridLayout()
        grid.setSpacing(10)
        self.card_acc = StatCard("ACCURACY", "—", "Chưa có dữ liệu kiểm thử")
        self.card_prec = StatCard("PRECISION (MACRO)", "—", "Chưa có dữ liệu kiểm thử")
        self.card_rec = StatCard("RECALL (MACRO)", "—", "Chưa có dữ liệu kiểm thử")
        self.card_f1 = StatCard("MACRO-F1", "—", "Chưa có dữ liệu kiểm thử")
        grid.addWidget(self.card_acc, 0, 0)
        grid.addWidget(self.card_prec, 0, 1)
        grid.addWidget(self.card_rec, 0, 2)
        grid.addWidget(self.card_f1, 0, 3)
        root.addLayout(grid)

        # 3 bieu do: Loss, Accuracy, Confusion Matrix
        charts_row = QHBoxLayout()
        self.fig = Figure(figsize=(10.5, 3.3), facecolor="#111C2E")
        self.canvas = FigureCanvas(self.fig)
        charts_row.addWidget(self.canvas)
        root.addLayout(charts_row, stretch=1)

        # Bang ket qua tung lop
        tbl_box = QGroupBox("Bảng kết quả chi tiết từng lớp hành vi")
        tbl_l = QVBoxLayout(tbl_box)
        self.table_classes = QTableWidget(0, 5)
        self.table_classes.setHorizontalHeaderLabels(["Lớp hành vi", "Precision", "Recall", "F1-Score", "Số mẫu (Support)"])
        self.table_classes.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_classes.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_classes.setAlternatingRowColors(True)
        tbl_l.addWidget(self.table_classes)
        root.addWidget(tbl_box, stretch=1)

    def _run_evaluation(self) -> None:
        if not self.predictor.is_loaded:
            QMessageBox.warning(
                self, "Chưa tải mô hình", "Vui lòng tải checkpoint đã huấn luyện trong trang 'Quản lý mô hình' trước."
            )
            return
        if self.worker is not None and self.worker.isRunning():
            return

        self.btn_run_eval.setEnabled(False)
        self.btn_run_eval.setText("Đang đánh giá...")
        max_s = self.sp_test_samples.value()
        self.worker = EvalWorker(self.config, self.predictor, max_s if max_s > 0 else None)
        self.worker.finished_eval.connect(self._on_eval_done)
        self.worker.error_occurred.connect(self._on_eval_err)
        self.worker.start()

    def _on_eval_done(self, _res: dict[str, Any]) -> None:
        self.btn_run_eval.setEnabled(True)
        self.btn_run_eval.setText("Chạy đánh giá trên tập Test")
        self.refresh_results()
        QMessageBox.information(self, "Đánh giá hoàn tất", "Đã cập nhật kết quả đánh giá thực tế từ tập kiểm thử.")

    def _on_eval_err(self, msg: str) -> None:
        self.btn_run_eval.setEnabled(True)
        self.btn_run_eval.setText("Chạy đánh giá trên tập Test")
        QMessageBox.critical(self, "Lỗi đánh giá", msg)

    def refresh_results(self) -> None:
        rdir = Path(self.config["paths"]["results_dir"])
        eval_file = rdir / "latest_evaluation.json"
        hist_file = rdir / "training_history.json"

        eval_data = json.loads(eval_file.read_text(encoding="utf-8")) if eval_file.is_file() else None
        hist_data = json.loads(hist_file.read_text(encoding="utf-8")) if hist_file.is_file() else None

        if eval_data:
            n = eval_data.get("num_samples", 0)
            ts = eval_data.get("timestamp", "")
            self.card_acc.set_data(f"{eval_data['accuracy']*100:.2f}%", f"{n} mẫu | {ts}")
            self.card_prec.set_data(f"{eval_data['precision_macro']*100:.2f}%", "Trung bình Macro")
            self.card_rec.set_data(f"{eval_data['recall_macro']*100:.2f}%", "Trung bình Macro")
            self.card_f1.set_data(f"{eval_data['macro_f1']*100:.2f}%", "Chỉ số cân bằng lớp")

            per_class = eval_data.get("per_class", [])
            self.table_classes.setRowCount(len(per_class))
            for i, row in enumerate(per_class):
                self.table_classes.setItem(i, 0, QTableWidgetItem(str(row["class_name"])))
                self.table_classes.setItem(i, 1, QTableWidgetItem(f"{row['precision']*100:.2f}%"))
                self.table_classes.setItem(i, 2, QTableWidgetItem(f"{row['recall']*100:.2f}%"))
                self.table_classes.setItem(i, 3, QTableWidgetItem(f"{row['f1_score']*100:.2f}%"))
                self.table_classes.setItem(i, 4, QTableWidgetItem(str(row["support"])))
        else:
            self.card_acc.set_data("—", "Chưa có kết quả thực tế")
            self.card_prec.set_data("—", "Hãy huấn luyện hoặc đánh giá")
            self.card_rec.set_data("—", "—")
            self.card_f1.set_data("—", "—")
            self.table_classes.setRowCount(0)

        self._draw_charts(hist_data, eval_data)

    def _draw_charts(self, hist_data: dict[str, Any] | None, eval_data: dict[str, Any] | None) -> None:
        self.fig.clear()
        ax1 = self.fig.add_subplot(131)
        ax2 = self.fig.add_subplot(132)
        ax3 = self.fig.add_subplot(133)

        for ax in (ax1, ax2, ax3):
            ax.set_facecolor("#0A1322")
            ax.tick_params(colors="#CBD5E1", labelsize=8)

        # 1. Loss chart
        if hist_data and hist_data.get("history", {}).get("train_loss"):
            h = hist_data["history"]
            ep = list(range(1, len(h["train_loss"]) + 1))
            ax1.plot(ep, h["train_loss"], label="Train Loss", color="#22D3EE", marker="o")
            ax1.plot(ep, h["val_loss"], label="Val Loss", color="#F59E0B", marker="s")
            ax1.set_title("Biểu đồ Loss", color="#FFFFFF", fontsize=10)
            ax1.legend(facecolor="#111C2E", edgecolor="#1E3A5F", labelcolor="#F1F5F9", fontsize=8)
        else:
            ax1.text(0.5, 0.5, "Chưa có dữ liệu Loss", color="#64748B", ha="center", va="center")
            ax1.set_title("Biểu đồ Loss", color="#FFFFFF", fontsize=10)

        # 2. Accuracy chart
        if hist_data and hist_data.get("history", {}).get("train_acc"):
            h = hist_data["history"]
            ep = list(range(1, len(h["train_acc"]) + 1))
            ax2.plot(ep, [v * 100 for v in h["train_acc"]], label="Train Acc (%)", color="#22D3EE", marker="o")
            ax2.plot(ep, [v * 100 for v in h["val_acc"]], label="Val Acc (%)", color="#22C55E", marker="s")
            ax2.set_title("Biểu đồ Accuracy (%)", color="#FFFFFF", fontsize=10)
            ax2.legend(facecolor="#111C2E", edgecolor="#1E3A5F", labelcolor="#F1F5F9", fontsize=8)
        else:
            ax2.text(0.5, 0.5, "Chưa có dữ liệu Accuracy", color="#64748B", ha="center", va="center")
            ax2.set_title("Biểu đồ Accuracy (%)", color="#FFFFFF", fontsize=10)

        # 3. Confusion Matrix
        if eval_data and eval_data.get("confusion_matrix"):
            cm = np.array(eval_data["confusion_matrix"])
            ax3.imshow(cm, cmap="Blues", aspect="auto")
            ax3.set_title(f"Confusion Matrix ({cm.shape[0]} lớp)", color="#FFFFFF", fontsize=10)
            ax3.set_xlabel("Predicted", color="#94A3B8", fontsize=8)
            ax3.set_ylabel("Actual", color="#94A3B8", fontsize=8)
        else:
            ax3.text(0.5, 0.5, "Chưa có Confusion Matrix", color="#64748B", ha="center", va="center")
            ax3.set_title("Confusion Matrix", color="#FFFFFF", fontsize=10)

        self.fig.tight_layout()
        self.canvas.draw()
