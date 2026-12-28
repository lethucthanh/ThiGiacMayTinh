"""Trang 7: Quan ly ket qua & Lich su nhan dien (xem lich su, xuat CSV, xuat bao cao)."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

from PyQt5.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.history_manager import HistoryManager
from src.video_processor import export_segments_to_csv


class HistoryPage(QWidget):
    """Trang xem lich su nhan dien va xuat bao cao CSV / TXT."""

    def __init__(self, config: dict[str, Any], history_manager: HistoryManager) -> None:
        super().__init__()
        self.config = config
        self.history_manager = history_manager
        self.records: list[dict[str, Any]] = []
        self._build_ui()
        self.refresh_history()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        lbl_title = QLabel("Quản lý Kết quả & Lịch sử Nhận diện")
        lbl_title.setProperty("class", "PageTitle")
        lbl_sub = QLabel("Xem lại lịch sử các phiên nhận diện Video/Webcam, xuất CSV và xuất báo cáo nghiên cứu.")
        lbl_sub.setProperty("class", "PageSubtitle")
        root.addWidget(lbl_title)
        root.addWidget(lbl_sub)

        bar = QHBoxLayout()
        btn_refresh = QPushButton("Làm mới")
        btn_refresh.clicked.connect(self.refresh_history)
        btn_csv = QPushButton("Xuất CSV dòng đang chọn")
        btn_csv.setProperty("class", "PrimaryBtn")
        btn_csv.clicked.connect(self._export_selected_csv)
        btn_report = QPushButton("Xuất báo cáo tổng hợp")
        btn_report.clicked.connect(self._export_text_report)
        btn_open_dir = QPushButton("Mở thư mục exports/")
        btn_open_dir.clicked.connect(self._open_exports_dir)

        for b in (btn_refresh, btn_csv, btn_report, btn_open_dir):
            bar.addWidget(b)
        bar.addStretch(1)
        root.addLayout(bar)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Ngày thực hiện", "Chế độ", "Nguồn đầu vào", "Hành vi chính", "Độ tin cậy TB", "Video kết quả"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        root.addWidget(self.table, stretch=1)

    def refresh_history(self) -> None:
        self.records = self.history_manager.load_all()
        self.table.setRowCount(len(self.records))
        for i, rec in enumerate(self.records):
            self.table.setItem(i, 0, QTableWidgetItem(str(rec.get("timestamp", ""))))
            self.table.setItem(i, 1, QTableWidgetItem(str(rec.get("mode", ""))))
            self.table.setItem(i, 2, QTableWidgetItem(str(rec.get("source", ""))))
            self.table.setItem(i, 3, QTableWidgetItem(str(rec.get("top_behavior", ""))))
            self.table.setItem(i, 4, QTableWidgetItem(f"{rec.get('avg_confidence', 0.0):.1f}%"))
            out_vid = rec.get("output_video", "")
            self.table.setItem(i, 5, QTableWidgetItem(Path(out_vid).name if out_vid else "—"))

    def _export_selected_csv(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.records):
            QMessageBox.information(self, "Chưa chọn dòng", "Vui lòng chọn một phiên nhận diện trong bảng.")
            return
        rec = self.records[row]
        segments = rec.get("segments", [])
        if not segments:
            QMessageBox.information(self, "Không có chi tiết", "Phiên này không có danh sách đoạn hành vi để xuất.")
            return
        default_path = str(Path(self.config["paths"]["exports_dir"]) / f"history_{rec.get('id', 'export')}.csv")
        fpath, _ = QFileDialog.getSaveFileName(self, "Xuất báo cáo CSV", default_path, "CSV Files (*.csv)")
        if not fpath:
            return
        out = export_segments_to_csv(segments, fpath)
        QMessageBox.information(self, "Thành công", f"Đã xuất file CSV tại:\n{out}")

    def _export_text_report(self) -> None:
        if not self.records:
            QMessageBox.information(self, "Lịch sử trống", "Chưa có phiên nhận diện nào để xuất báo cáo.")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = str(Path(self.config["paths"]["exports_dir"]) / f"recognition_report_{stamp}.txt")
        fpath, _ = QFileDialog.getSaveFileName(self, "Xuất báo cáo tổng hợp", default_path, "Text Files (*.txt)")
        if not fpath:
            return
        lines = [
            "BAO CAO TONG HOP LICH SU NHAN DIEN HANH VI TAI XE",
            f"Thoi gian xuat: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
        ]
        for idx, rec in enumerate(self.records, start=1):
            lines.append(
                f"{idx}. [{rec.get('timestamp')}] ({rec.get('mode')}) Nguon: {rec.get('source')} | "
                f"Hanh vi chinh: {rec.get('top_behavior')} ({rec.get('avg_confidence')}%) | "
                f"So doan: {rec.get('num_segments')}"
            )
        Path(fpath).write_text("\n".join(lines), encoding="utf-8")
        QMessageBox.information(self, "Xuất báo cáo thành công", f"Đã lưu báo cáo tại:\n{fpath}")

    def _open_exports_dir(self) -> None:
        exports_dir = Path(self.config["paths"]["exports_dir"])
        exports_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(str(exports_dir))
