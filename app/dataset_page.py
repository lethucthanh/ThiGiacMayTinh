"""Trang 2: Chon va Quan ly Dataset (giao dien truc quan, kiem tra hop le, xac nhan, bieu do phan bo, luu cau hinh)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import pandas as pd
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.dashboard import StatCard
from app.styles import apply_card_shadow, bgr_to_qpixmap
from src.config_utils import save_active_dataset_to_config, save_app_state

matplotlib.use("Qt5Agg")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

STANDARD_BEHAVIOR_LABELS = [
    "Lái xe bình thường (normal_driving)",
    "Sử dụng điện thoại (using_phone)",
    "Nhìn sang trái hoặc phải (looking_left_right)",
    "Nhìn xuống (looking_down)",
    "Buồn ngủ (drowsy)",
    "Nhắm mắt kéo dài (eyes_closed_prolonged)",
    "Quay đầu (head_turning)",
    "Mất tập trung (distracted)",
    "Khác (other_behavior)",
]


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PB"


def inspect_dataset_folder(ds_path: Path) -> dict[str, Any]:
    """Kiem tra toan dien thu muc Dataset that: ton tai, so file/video/anh, dung luong, cau truc hop le."""
    info: dict[str, Any] = {
        "path": str(ds_path),
        "name": ds_path.name,
        "exists": ds_path.is_dir(),
        "valid": False,
        "structure": "Không hợp lệ",
        "total_files": 0,
        "video_count": 0,
        "image_count": 0,
        "total_bytes": 0,
        "size_human": "0 B",
        "class_counts": {},
        "message": "",
    }
    if not ds_path.is_dir():
        info["message"] = f"Thư mục không tồn tại trên máy tính: {ds_path}"
        return info

    total_files = 0
    videos = 0
    images = 0
    total_bytes = 0
    for f in ds_path.rglob("*"):
        if f.is_file():
            total_files += 1
            ext = f.suffix.lower()
            if ext in VIDEO_EXTS:
                videos += 1
            elif ext in IMAGE_EXTS:
                images += 1
            try:
                total_bytes += f.stat().st_size
            except OSError:
                pass

    info["total_files"] = total_files
    info["video_count"] = videos
    info["image_count"] = images
    info["total_bytes"] = total_bytes
    info["size_human"] = _format_size(total_bytes)

    if videos == 0 and images == 0:
        info["message"] = "Thư mục tồn tại nhưng không có tệp video (.mp4/.avi/.mov) hoặc hình ảnh (.jpg/.png) hợp lệ nào."
        return info

    # 1. Kiem tra cau truc Drive&Act (co activities_3s)
    ann_csv = ds_path / "activities_3s" / "kinect_color" / "midlevel.chunks_90.split_0.train.csv"
    if ann_csv.is_file():
        df = pd.read_csv(ann_csv)
        vc = df["activity"].value_counts()
        info["class_counts"] = {str(k): int(v) for k, v in vc.items()}
        info["structure"] = "Drive&Act Chuẩn (Multimodal + activities_3s CSV)"
        info["valid"] = True
        info["message"] = "Dataset Drive&Act hợp lệ, tương thích trực tiếp với mô hình huấn luyện 80/20."
        return info

    # 2. Kiem tra cau truc thu muc theo nhan (<dataset>/<label_name>/*.mp4|*.jpg)
    folder_counts: dict[str, int] = {}
    for sub in sorted(p for p in ds_path.iterdir() if p.is_dir()):
        cnt = sum(1 for f in sub.rglob("*") if f.is_file() and f.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS))
        if cnt > 0:
            folder_counts[sub.name] = cnt

    if folder_counts:
        info["class_counts"] = folder_counts
        info["structure"] = f"Thư mục theo nhãn ({len(folder_counts)} lớp)"
        info["valid"] = True
        info["message"] = f"Dataset hợp lệ với {len(folder_counts)} thư mục nhãn hành vi."
        return info

    info["structure"] = "Thư mục media phẳng (chưa phân thư mục nhãn)"
    info["valid"] = True
    info["class_counts"] = {"Chưa phân nhãn (root)": videos + images}
    info["message"] = "Có dữ liệu media hợp lệ nhưng chưa phân thành thư mục con theo nhãn hành vi."
    return info


class DatasetManagerPage(QWidget):
    """Trang 2 - Chon, xac nhan, quan ly, ve bieu do phan bo va xem truoc Dataset."""

    dataset_changed = pyqtSignal(str)

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.registry_file = Path(config["paths"]["results_dir"]) / "datasets_registry.json"
        self.custom_root = Path(config["project_root"]) / "custom_dataset"
        self.custom_root.mkdir(parents=True, exist_ok=True)

        self.active_dataset_path = str(Path(config["paths"]["dataset_root"]).resolve())
        self.selected_dataset_info: dict[str, Any] | None = None
        self.datasets: list[dict[str, str]] = []

        self.preview_cap: cv2.VideoCapture | None = None
        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self._next_preview_frame)

        self._load_registry()
        self._build_ui()
        self._refresh_dataset_list()

    def _load_registry(self) -> None:
        if self.registry_file.is_file():
            try:
                self.datasets = json.loads(self.registry_file.read_text(encoding="utf-8"))
            except Exception:
                self.datasets = []
        if not self.datasets:
            self.datasets = [
                {"name": "Drive&Act (Dataset chính)", "path": self.config["paths"]["dataset_root"]},
                {"name": "Custom Uploads (Tải lên cục bộ)", "path": str(self.custom_root)},
            ]
            self._save_registry()

    def _save_registry(self) -> None:
        self.registry_file.write_text(json.dumps(self.datasets, ensure_ascii=False, indent=2), encoding="utf-8")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 12, 18, 12)
        root.setSpacing(10)

        lbl_title = QLabel("Trang 2: Chọn và Quản lý Dataset")
        lbl_title.setProperty("class", "PageTitle")
        root.addWidget(lbl_title)

        # === KHU VUC CHON & XAC NHAN DATASET NOI BAT O TREN CUNG ===
        selector_card = QFrame()
        selector_card.setObjectName("DatasetSelectorCard")
        selector_card.setStyleSheet(
            "QFrame#DatasetSelectorCard { background-color: #0E1B30; border: 2px solid #06B6D4; border-radius: 10px; }"
        )
        sc_l = QVBoxLayout(selector_card)
        sc_l.setContentsMargins(14, 12, 14, 12)
        sc_l.setSpacing(8)

        # Hang 1: Duong dan + 3 nut chinh ro rang, de tim
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("<b>Đường dẫn Dataset:</b>"))
        self.txt_ds_path = QLineEdit(self.active_dataset_path)
        self.txt_ds_path.setReadOnly(True)
        row1.addWidget(self.txt_ds_path, stretch=1)

        btn_choose_dir = QPushButton("Chọn thư mục Dataset")
        btn_choose_dir.setProperty("class", "PrimaryBtn")
        btn_choose_dir.setMinimumHeight(34)
        btn_choose_dir.clicked.connect(self._choose_dataset_folder)
        row1.addWidget(btn_choose_dir)

        btn_upload_ds = QPushButton("Tải Dataset lên")
        btn_upload_ds.setMinimumHeight(34)
        btn_upload_ds.clicked.connect(self._upload_dataset_dialog)
        row1.addWidget(btn_upload_ds)

        self.btn_confirm = QPushButton("Xác nhận sử dụng Dataset này")
        self.btn_confirm.setMinimumHeight(34)
        self.btn_confirm.setStyleSheet(
            "QPushButton { background-color: #15803D; color: #FFFFFF; border: 1px solid #22C55E; border-radius: 7px; padding: 6px 14px; font-weight: 700; }"
            "QPushButton:hover { background-color: #16A34A; }"
            "QPushButton:disabled { background-color: #1E293B; color: #64748B; border-color: #334155; }"
        )
        self.btn_confirm.clicked.connect(self._confirm_active_dataset)
        row1.addWidget(self.btn_confirm)
        sc_l.addLayout(row1)

        # Hang 2: Thong tin chi tiet Dataset (Ten, File, Video, Anh, Dung luong, Trang thai)
        info_grid = QGridLayout()
        info_grid.setSpacing(8)
        self.lbl_active_badge = QLabel("TRẠNG THÁI: —")
        self.lbl_ds_name = QLabel("Tên Dataset: —")
        self.lbl_ds_counts = QLabel("Tổng file: 0 | Video: 0 | Hình ảnh: 0 | Dung lượng: 0 B")
        self.lbl_ds_valid = QLabel("Kiểm tra hợp lệ: —")
        self.lbl_ds_valid.setWordWrap(True)

        info_grid.addWidget(self.lbl_active_badge, 0, 0)
        info_grid.addWidget(self.lbl_ds_name, 0, 1)
        info_grid.addWidget(self.lbl_ds_counts, 0, 2)
        info_grid.addWidget(self.lbl_ds_valid, 1, 0, 1, 3)
        sc_l.addLayout(info_grid)
        apply_card_shadow(selector_card, blur=16, y_offset=4)
        root.addWidget(selector_card)

        # 4 the thong ke truc quan: Video, Hinh anh, Tong so mau, So lop hanh vi
        stats_grid = QGridLayout()
        stats_grid.setSpacing(10)
        self.card_videos = StatCard("SỐ LƯỢNG VIDEO", "0", "Định dạng MP4 / AVI / MOV", "#06B6D4")
        self.card_images = StatCard("SỐ LƯỢNG HÌNH ẢNH", "0", "Định dạng JPG / PNG / BMP", "#3B82F6")
        self.card_samples = StatCard("TỔNG SỐ MẪU NHÃN", "0", "Dung lượng: 0 B", "#10B981")
        self.card_classes = StatCard("SỐ LỚP HÀNH VI", "0 lớp", "Phân bố theo nhãn thực tế", "#F59E0B")
        stats_grid.addWidget(self.card_videos, 0, 0)
        stats_grid.addWidget(self.card_images, 0, 1)
        stats_grid.addWidget(self.card_samples, 0, 2)
        stats_grid.addWidget(self.card_classes, 0, 3)
        root.addLayout(stats_grid)

        # Hang cong cu phu: upload theo nhan + xoa khoi danh sach + kiem tra file loi
        sub_bar = QHBoxLayout()
        sub_bar.addWidget(QLabel("Nhãn khi tải file lên:"))
        self.cb_upload_label = QComboBox()
        for lbl in STANDARD_BEHAVIOR_LABELS:
            self.cb_upload_label.addItem(lbl)
        sub_bar.addWidget(self.cb_upload_label)

        btn_check_corrupt = QPushButton("Kiểm tra tệp lỗi (OpenCV)")
        btn_check_corrupt.clicked.connect(self._validate_media_files)
        sub_bar.addWidget(btn_check_corrupt)

        btn_del_ds = QPushButton("Gỡ Dataset khỏi danh sách")
        btn_del_ds.setProperty("class", "DangerBtn")
        btn_del_ds.clicked.connect(self._remove_dataset)
        sub_bar.addWidget(btn_del_ds)
        sub_bar.addStretch(1)
        root.addLayout(sub_bar)

        # === KHU VUC CHINH CHIA 2 BEN ===
        splitter = QSplitter(Qt.Horizontal)

        # Ben trai: Danh sach dataset da luu + Bang lop hanh vi
        left_w = QWidget()
        left_l = QVBoxLayout(left_w)
        left_l.setContentsMargins(0, 0, 6, 0)

        ds_box = QGroupBox("Danh sách Dataset (Phân biệt đang sử dụng / chưa chọn)")
        ds_l = QVBoxLayout(ds_box)
        self.list_datasets = QListWidget()
        self.list_datasets.setMaximumHeight(95)
        self.list_datasets.currentRowChanged.connect(self._on_list_selected)
        ds_l.addWidget(self.list_datasets)
        left_l.addWidget(ds_box)

        cls_box = QGroupBox("Danh sách lớp hành vi, số lượng mẫu & cảnh báo mất cân bằng")
        cls_l = QVBoxLayout(cls_box)
        self.lbl_imbalance = QLabel("—")
        self.lbl_imbalance.setWordWrap(True)
        self.lbl_imbalance.setStyleSheet("color: #22D3EE; font-weight: 600;")
        cls_l.addWidget(self.lbl_imbalance)

        self.table_classes = QTableWidget(0, 3)
        self.table_classes.setHorizontalHeaderLabels(["Nhãn hành vi (Label)", "Số lượng mẫu", "Tỷ lệ (%)"])
        self.table_classes.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_classes.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_classes.setAlternatingRowColors(True)
        cls_l.addWidget(self.table_classes)
        left_l.addWidget(cls_box, stretch=1)
        splitter.addWidget(left_w)

        # Ben phai: Bieu do phan bo du lieu + Xem truoc video/anh
        right_w = QWidget()
        right_l = QVBoxLayout(right_w)
        right_l.setContentsMargins(6, 0, 0, 0)

        chart_box = QGroupBox("Biểu đồ phân bố dữ liệu theo lớp")
        chart_l = QVBoxLayout(chart_box)
        self.fig = Figure(figsize=(4.6, 2.5), facecolor="#111C2E")
        self.canvas = FigureCanvas(self.fig)
        chart_l.addWidget(self.canvas)
        right_l.addWidget(chart_box, stretch=1)

        prev_box = QGroupBox("Xem trước Video / Hình ảnh trong Dataset")
        prev_l = QVBoxLayout(prev_box)
        pbar = QHBoxLayout()
        btn_pick = QPushButton("Chọn video / ảnh xem trước")
        btn_pick.clicked.connect(self._pick_preview_file)
        btn_stop = QPushButton("Dừng xem trước")
        btn_stop.clicked.connect(self._stop_preview)
        pbar.addWidget(btn_pick)
        pbar.addWidget(btn_stop)
        pbar.addStretch(1)
        prev_l.addLayout(pbar)

        self.lbl_preview = QLabel("Khung xem trước hình ảnh / video")
        self.lbl_preview.setProperty("class", "VideoCanvas")
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setMinimumHeight(210)
        prev_l.addWidget(self.lbl_preview, stretch=1)

        self.lbl_preview_info = QLabel("Chưa chọn tệp xem trước.")
        self.lbl_preview_info.setProperty("class", "PageSubtitle")
        prev_l.addWidget(self.lbl_preview_info)
        right_l.addWidget(prev_box, stretch=1)

        splitter.addWidget(right_w)
        splitter.setSizes([600, 520])
        root.addWidget(splitter, stretch=1)

    def _is_same_path(self, p1: str, p2: str) -> bool:
        try:
            return Path(p1).resolve() == Path(p2).resolve()
        except Exception:
            return p1.lower() == p2.lower()

    def _refresh_dataset_list(self, select_path: str | None = None) -> None:
        self.list_datasets.blockSignals(True)
        self.list_datasets.clear()
        target_row = 0
        for idx, ds in enumerate(self.datasets):
            is_active = self._is_same_path(ds["path"], self.active_dataset_path)
            tag = "[ĐANG SỬ DỤNG]" if is_active else "[Chưa chọn]"
            exists_tag = "OK" if Path(ds["path"]).is_dir() else "Không tìm thấy"
            self.list_datasets.addItem(f"{tag}  {ds['name']}  ({exists_tag})  —  {ds['path']}")
            if select_path and self._is_same_path(ds["path"], select_path):
                target_row = idx
            elif not select_path and is_active:
                target_row = idx
        self.list_datasets.blockSignals(False)
        if self.datasets:
            self.list_datasets.setCurrentRow(target_row)
            self._inspect_and_display(self.datasets[target_row]["path"])

    def _choose_dataset_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục Dataset có sẵn trên máy tính", self.txt_ds_path.text())
        if not folder:
            return
        if not any(self._is_same_path(d["path"], folder) for d in self.datasets):
            self.datasets.append({"name": Path(folder).name, "path": folder})
            self._save_registry()
        self._refresh_dataset_list(select_path=folder)

    def _upload_dataset_dialog(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Chọn video hoặc hình ảnh tải lên Dataset",
            "",
            "Media Files (*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png *.bmp);;All Files (*)",
        )
        if not files:
            return
        raw_lbl = self.cb_upload_label.currentText()
        safe_folder = raw_lbl.split("(")[-1].rstrip(")").strip() if "(" in raw_lbl else raw_lbl.replace(" ", "_")
        target_dir = self.custom_root / safe_folder
        target_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in files:
            src = Path(f)
            shutil.copy2(src, target_dir / src.name)
            copied += 1
        QMessageBox.information(self, "Tải Dataset lên thành công", f"Đã tải {copied} tệp vào nhãn '{safe_folder}' trong:\n{self.custom_root}")
        self._refresh_dataset_list(select_path=str(self.custom_root))

    def _on_list_selected(self, row: int) -> None:
        if 0 <= row < len(self.datasets):
            self._inspect_and_display(self.datasets[row]["path"])

    def _inspect_and_display(self, folder_path: str) -> None:
        info = inspect_dataset_folder(Path(folder_path))
        self.selected_dataset_info = info
        self.txt_ds_path.setText(info["path"])
        self.lbl_ds_name.setText(f"<b>Tên Dataset:</b> {info['name']}")
        self.lbl_ds_counts.setText(
            f"<b>Tổng file:</b> {info['total_files']:,}  |  <b>Video:</b> {info['video_count']:,}  |  "
            f"<b>Hình ảnh:</b> {info['image_count']:,}  |  <b>Dung lượng:</b> {info['size_human']}"
        )
        total_labeled = sum(info["class_counts"].values())
        self.card_videos.set_data(f"{info['video_count']:,}", f"Tổng file: {info['total_files']:,}")
        self.card_images.set_data(f"{info['image_count']:,}", "Ảnh hợp lệ trong thư mục")
        self.card_samples.set_data(f"{total_labeled:,}", f"Dung lượng: {info['size_human']}")
        self.card_classes.set_data(f"{len(info['class_counts'])} lớp", info["structure"])

        is_active = self._is_same_path(info["path"], self.active_dataset_path)
        if not info["valid"]:
            self.lbl_active_badge.setText("TRẠNG THÁI: KHÔNG HỢP LỆ / CHƯA CÓ DỮ LIỆU")
            self.lbl_active_badge.setStyleSheet("color: #EF4444; font-weight: 700;")
            self.lbl_ds_valid.setText(f"Kiểm tra: {info['message']}")
            self.lbl_ds_valid.setStyleSheet("color: #FCA5A5;")
            self.btn_confirm.setEnabled(False)
        elif is_active:
            self.lbl_active_badge.setText("TRẠNG THÁI: ĐANG SỬ DỤNG (ACTIVE)")
            self.lbl_active_badge.setStyleSheet("color: #22C55E; font-weight: 700;")
            self.lbl_ds_valid.setText(f"Cấu trúc: {info['structure']} — {info['message']}")
            self.lbl_ds_valid.setStyleSheet("color: #86EFAC;")
            self.btn_confirm.setEnabled(False)
        else:
            self.lbl_active_badge.setText("TRẠNG THÁI: HỢP LỆ (CHƯA XÁC NHẬN)")
            self.lbl_active_badge.setStyleSheet("color: #F59E0B; font-weight: 700;")
            self.lbl_ds_valid.setText(f"Cấu trúc: {info['structure']} — {info['message']}")
            self.lbl_ds_valid.setStyleSheet("color: #FDE68A;")
            self.btn_confirm.setEnabled(True)

        self._update_class_table_and_chart(info["class_counts"])

    def _confirm_active_dataset(self) -> None:
        if not self.selected_dataset_info or not self.selected_dataset_info["valid"]:
            QMessageBox.warning(self, "Dataset không hợp lệ", "Không thể xác nhận Dataset không hợp lệ hoặc trống.")
            return

        new_path = self.selected_dataset_info["path"]
        self.active_dataset_path = new_path
        self.config["paths"]["dataset_root"] = new_path

        # Luu vao config.yaml va app_state.json de lan mo ung dung sau tu dong nho
        save_active_dataset_to_config(new_path)
        save_app_state(self.config["paths"]["results_dir"], {"active_dataset": new_path})

        self._refresh_dataset_list(select_path=new_path)
        self.dataset_changed.emit(new_path)
        QMessageBox.information(
            self,
            "Đã xác nhận Dataset",
            f"Hệ thống đã chuyển sang sử dụng Dataset:\n{new_path}\n\n"
            "Đường dẫn đã được lưu vào config.yaml và tự động đồng bộ sang Trang 5 (Huấn luyện) không cần khởi động lại!",
        )

    def _update_class_table_and_chart(self, counts: dict[str, int]) -> None:
        total = sum(counts.values())
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor("#0A1322")

        if not counts or total == 0:
            self.lbl_imbalance.setText("Không có dữ liệu lớp để thống kê (không tự tạo dữ liệu giả).")
            self.table_classes.setRowCount(0)
            ax.text(0.5, 0.5, "Chưa có dữ liệu phân bố", color="#64748B", ha="center", va="center")
            ax.axis("off")
            self.canvas.draw()
            return

        sorted_items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        max_c, max_n = sorted_items[0]
        min_c, min_n = sorted_items[-1]
        ratio = round(max_n / max(1, min_n), 2)
        warn = "CẢNH BÁO MẤT CÂN BẰNG CAO!" if ratio >= 5.0 else "Phân bố cân bằng tốt"
        self.lbl_imbalance.setText(
            f"Tổng: {total:,} mẫu | {len(counts)} lớp | Nhiều nhất: {max_c} ({max_n}) | "
            f"Ít nhất: {min_c} ({min_n}) | Tỷ lệ: {ratio}:1 ({warn})"
        )

        self.table_classes.setRowCount(len(sorted_items))
        for i, (lbl, cnt) in enumerate(sorted_items):
            self.table_classes.setItem(i, 0, QTableWidgetItem(lbl))
            self.table_classes.setItem(i, 1, QTableWidgetItem(f"{cnt:,}"))
            self.table_classes.setItem(i, 2, QTableWidgetItem(f"{cnt / total * 100.0:.2f}%"))

        # Ve top 10 lop nhieu mau nhat cho bieu do gon dep
        top_items = sorted_items[:10][::-1]
        ax.barh([k for k, _ in top_items], [v for _, v in top_items], color="#06B6D4")
        ax.tick_params(colors="#E2E8F0", labelsize=8)
        ax.set_xlabel("Số lượng mẫu", color="#CBD5E1", fontsize=8)
        ax.set_title(f"Phân bố mẫu (Top {len(top_items)}/{len(sorted_items)} lớp)", color="#FFFFFF", fontsize=9)
        self.fig.tight_layout()
        self.canvas.draw()

    def _remove_dataset(self) -> None:
        row = self.list_datasets.currentRow()
        if row < 0 or row >= len(self.datasets):
            return
        name = self.datasets[row]["name"]
        ans = QMessageBox.question(
            self,
            "Gỡ khỏi danh sách",
            f"Gỡ '{name}' khỏi danh sách quản lý? (Dữ liệu thật trên ổ đĩa sẽ KHÔNG bị xóa.)",
            QMessageBox.Yes | QMessageBox.No,
        )
        if ans == QMessageBox.Yes:
            self.datasets.pop(row)
            self._save_registry()
            self._refresh_dataset_list()

    def _validate_media_files(self) -> None:
        ds_path = Path(self.txt_ds_path.text().strip())
        if not ds_path.is_dir():
            QMessageBox.warning(self, "Không tìm thấy thư mục", f"Thư mục không tồn tại:\n{ds_path}")
            return
        media_files = [f for f in ds_path.rglob("*") if f.is_file() and f.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS)]
        if not media_files:
            QMessageBox.information(self, "Không có dữ liệu", "Không tìm thấy tệp video hoặc hình ảnh hợp lệ nào.")
            return

        bad = 0
        checked = 0
        for f in media_files[:200]:
            checked += 1
            if f.suffix.lower() in IMAGE_EXTS:
                if cv2.imread(str(f)) is None:
                    bad += 1
            else:
                cap = cv2.VideoCapture(str(f))
                ok, frame = cap.read() if cap.isOpened() else (False, None)
                cap.release()
                if not ok or frame is None:
                    bad += 1
        QMessageBox.information(
            self,
            "Kết quả kiểm tra dữ liệu",
            f"Đã kiểm tra {checked} / {len(media_files)} tệp media.\n• Hợp lệ: {checked - bad}\n• Lỗi / hỏng: {bad}",
        )

    def _pick_preview_file(self) -> None:
        self._stop_preview()
        start_dir = self.txt_ds_path.text().strip()
        if not Path(start_dir).is_dir():
            start_dir = str(self.custom_root)
        fpath, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn video hoặc hình ảnh để xem trước",
            start_dir,
            "Media Files (*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png *.bmp);;All Files (*)",
        )
        if not fpath:
            return
        p = Path(fpath)
        if p.suffix.lower() in IMAGE_EXTS:
            img = cv2.imread(str(p))
            if img is None:
                QMessageBox.critical(self, "Ảnh lỗi", "Không thể đọc tệp hình ảnh này.")
                return
            self.lbl_preview.setPixmap(bgr_to_qpixmap(img, self.lbl_preview.width() - 4, self.lbl_preview.height() - 4))
            self.lbl_preview_info.setText(f"Ảnh: {p.name} | Kích thước: {img.shape[1]}x{img.shape[0]}")
        else:
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                QMessageBox.critical(self, "Video lỗi", "Không thể mở tệp video này.")
                return
            self.preview_cap = cap
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 20.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.lbl_preview_info.setText(f"Video: {p.name} | {w}x{h} @ {fps:.1f} FPS")
            self.preview_timer.start(max(20, int(1000 / fps)))

    def _next_preview_frame(self) -> None:
        if self.preview_cap is None:
            self.preview_timer.stop()
            return
        ret, frame = self.preview_cap.read()
        if not ret or frame is None:
            self.preview_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return
        self.lbl_preview.setPixmap(bgr_to_qpixmap(frame, self.lbl_preview.width() - 4, self.lbl_preview.height() - 4))

    def _stop_preview(self) -> None:
        self.preview_timer.stop()
        if self.preview_cap is not None:
            self.preview_cap.release()
            self.preview_cap = None

    def closeEvent(self, event: Any) -> None:
        self._stop_preview()
        super().closeEvent(event)
