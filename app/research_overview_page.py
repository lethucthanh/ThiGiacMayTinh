"""Trang 1: Tong quan Nghien cuu (mo dung trang bai bao chinh thuc, mo PDF, doc & dich Anh <-> Viet)."""

from __future__ import annotations

import os
import webbrowser
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.dashboard import StatCard
from app.styles import DARK_AI_STYLESHEET, apply_card_shadow
from src.paper_reader import (
    fetch_paper_real_content,
    find_local_pdf,
    translate_en_to_vi_preserving_terms,
)
from src.research_data import (
    PAPERS_DATABASE,
    PROPOSED_APPROACH_TEXT,
    RELATED_WORK_SUMMARY,
    RESEARCH_GAP_TEXT,
    RESEARCH_GROUPS,
)

matplotlib.use("Qt5Agg")


class PaperFetchTranslateWorker(QThread):
    """Tai noi dung that tu trang bai bao chinh thuc va dich sang tieng Viet tren luong rieng."""

    finished_data = pyqtSignal(dict)

    def __init__(self, paper: dict[str, Any]) -> None:
        super().__init__()
        self.paper = paper

    def run(self) -> None:
        fetched = fetch_paper_real_content(self.paper.get("url", ""))
        if not fetched["ok"]:
            self.finished_data.emit(
                {
                    "ok": False,
                    "error": fetched["error"],
                    "english_text": "",
                    "vietnamese_text": "",
                }
            )
            return

        en_text = fetched["english_text"]
        extra_terms = [self.paper.get("title", "")] + [
            a.strip() for a in str(self.paper.get("authors", "")).split(",")
        ]
        trans = translate_en_to_vi_preserving_terms(en_text, extra_preserve=extra_terms)
        self.finished_data.emit(
            {
                "ok": True,
                "english_text": en_text,
                "vietnamese_text": trans["vietnamese_text"] if trans["ok"] else "",
                "translate_error": "" if trans["ok"] else trans["error"],
            }
        )


class PaperReaderDialog(QDialog):
    """Hop thoai doc noi dung bai bao that, chuyen doi Anh <-> Viet, mo trang chinh thuc va mo PDF."""

    def __init__(self, paper: dict[str, Any], papers_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.paper = paper
        self.papers_dir = papers_dir
        self.english_text = ""
        self.vietnamese_text = ""
        self.current_lang = "vi"

        self.setWindowTitle(f"Đọc & Dịch Bài báo — {paper['title']}")
        self.resize(860, 620)
        self.setStyleSheet(DARK_AI_STYLESHEET)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        lbl_t = QLabel(paper["title"])
        lbl_t.setWordWrap(True)
        lbl_t.setStyleSheet("color: #22D3EE; font-size: 16px; font-weight: 700;")
        lbl_meta = QLabel(
            f"Tác giả: {paper['authors']}  |  Năm: {paper['year']}  |  {paper['venue']}\n"
            f"Trang chính thức: {paper['url']}"
        )
        lbl_meta.setWordWrap(True)
        lbl_meta.setProperty("class", "PageSubtitle")
        layout.addWidget(lbl_t)
        layout.addWidget(lbl_meta)

        bar = QHBoxLayout()
        self.btn_vi = QPushButton("Bản dịch Tiếng Việt")
        self.btn_vi.setProperty("class", "PrimaryBtn")
        self.btn_vi.clicked.connect(lambda: self._switch_lang("vi"))

        self.btn_en = QPushButton("Bản Tiếng Anh gốc")
        self.btn_en.clicked.connect(lambda: self._switch_lang("en"))

        btn_web = QPushButton("Mở trang chính thức trên trình duyệt")
        btn_web.clicked.connect(lambda: webbrowser.open(paper["url"]))

        btn_pdf = QPushButton("Mở file PDF")
        btn_pdf.clicked.connect(self._open_pdf)

        for b in (self.btn_vi, self.btn_en, btn_web, btn_pdf):
            bar.addWidget(b)
        bar.addStretch(1)
        layout.addLayout(bar)

        self.lbl_status = QLabel("Đang truy cập trang chính thức của bài báo để tải nội dung thật...")
        self.lbl_status.setStyleSheet("color: #F59E0B; font-weight: 600;")
        layout.addWidget(self.lbl_status)

        self.txt_content = QTextEdit()
        self.txt_content.setReadOnly(True)
        layout.addWidget(self.txt_content, stretch=1)

        self.worker = PaperFetchTranslateWorker(paper)
        self.worker.finished_data.connect(self._on_loaded)
        self.worker.start()

    def _on_loaded(self, data: dict[str, Any]) -> None:
        if not data.get("ok"):
            self.lbl_status.setText("Không thể truy cập trực tiếp nội dung văn bản từ trang bài báo.")
            self.lbl_status.setStyleSheet("color: #EF4444; font-weight: 600;")
            self.txt_content.setPlainText(
                f"[THÔNG BÁO]\n{data.get('error', '')}\n\n"
                "Hệ thống tuyệt đối KHÔNG tự tạo nội dung dịch khi không truy cập được bài báo thật.\n"
                "Bạn hãy nhấn nút 'Mở trang chính thức trên trình duyệt' hoặc 'Mở file PDF' ở thanh công cụ phía trên."
            )
            self.btn_vi.setEnabled(False)
            self.btn_en.setEnabled(False)
            return

        self.english_text = data["english_text"]
        self.vietnamese_text = data["vietnamese_text"]
        if self.vietnamese_text:
            self.lbl_status.setText(
                "Đã tải nội dung thật từ trang bài báo và dịch sang Tiếng Việt (giữ nguyên tên bài báo, tác giả & thuật ngữ chuyên ngành)."
            )
            self.lbl_status.setStyleSheet("color: #22C55E; font-weight: 600;")
            self._switch_lang("vi")
        else:
            self.lbl_status.setText(
                f"Đã tải bản Tiếng Anh gốc từ trang bài báo. Không thể dịch tự động: {data.get('translate_error', '')}"
            )
            self.lbl_status.setStyleSheet("color: #F59E0B; font-weight: 600;")
            self.btn_vi.setEnabled(False)
            self._switch_lang("en")

    def _switch_lang(self, lang: str) -> None:
        self.current_lang = lang
        if lang == "vi" and self.vietnamese_text:
            self.txt_content.setPlainText(
                f"TÊN BÀI BÁO: {self.paper['title']}\n"
                f"TÁC GIẢ: {self.paper['authors']} ({self.paper['year']})\n"
                f"{'=' * 70}\n\n"
                f"{self.vietnamese_text}"
            )
        elif self.english_text:
            self.txt_content.setPlainText(
                f"TITLE: {self.paper['title']}\n"
                f"AUTHORS: {self.paper['authors']} ({self.paper['year']})\n"
                f"{'=' * 70}\n\n"
                f"{self.english_text}"
            )

    def _open_pdf(self) -> None:
        local_pdf = find_local_pdf(self.papers_dir, self.paper["title"])
        if local_pdf is not None:
            os.startfile(str(local_pdf))
            return
        pdf_url = self.paper.get("pdf_url", "")
        if pdf_url:
            webbrowser.open(pdf_url)
        else:
            QMessageBox.information(
                self,
                "Chưa có PDF trực tiếp",
                "Bài báo này chưa có link PDF trực tiếp và chưa tìm thấy file PDF trong thư mục papers/.\n"
                "Bạn có thể mở trang chính thức trên trình duyệt để tải PDF về thư mục papers/.",
            )


class ResearchOverviewPage(QWidget):
    """Trang 1 - Tong quan Nghien cuu: nhan bai bao mo dung trang chinh thuc, mo PDF, doc & dich Anh-Viet."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.papers_dir = Path(config["project_root"]) / "papers"
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        self.papers = list(PAPERS_DATABASE)
        self.filtered_papers = list(self.papers)
        self._build_ui()
        self._apply_filters()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        head = QHBoxLayout()
        tbox = QVBoxLayout()
        lbl_title = QLabel("Trang 1: Tổng quan Nghiên cứu (Overview & Related Work)")
        lbl_title.setProperty("class", "PageTitle")
        lbl_sub = QLabel(
            "Nhấn đúp vào tên bài báo để mở đúng trang nhà xuất bản chính thức (IEEE/CVF/arXiv/MDPI), "
            "hoặc chọn bài báo rồi bấm 'Đọc & Dịch (Anh ↔ Việt)' / 'Mở PDF'."
        )
        lbl_sub.setProperty("class", "PageSubtitle")
        tbox.addWidget(lbl_title)
        tbox.addWidget(lbl_sub)
        head.addLayout(tbox, stretch=1)

        btn_open_url = QPushButton("Mở trang chính thức")
        btn_open_url.setProperty("class", "PrimaryBtn")
        btn_open_url.clicked.connect(self._open_selected_paper)
        head.addWidget(btn_open_url)

        btn_read_trans = QPushButton("Đọc & Dịch (Anh ↔ Việt)")
        btn_read_trans.setProperty("class", "PrimaryBtn")
        btn_read_trans.clicked.connect(self._open_reader_dialog)
        head.addWidget(btn_read_trans)

        btn_pdf = QPushButton("Mở PDF")
        btn_pdf.clicked.connect(self._open_selected_pdf)
        head.addWidget(btn_pdf)

        btn_papers_dir = QPushButton("Thư mục papers/")
        btn_papers_dir.clicked.connect(self._open_papers_folder)
        head.addWidget(btn_papers_dir)
        root.addLayout(head)

        # 4 the thong ke dung yeu cau: Tong bai bao, So phuong phap, So Dataset, So nhom chu de
        grid = QGridLayout()
        grid.setSpacing(10)
        unique_methods = len({p["method"] for p in self.papers})
        unique_datasets = len({p["dataset"].split("(")[0].strip() for p in self.papers})
        unique_groups = len({p["group"] for p in self.papers})

        self.card_total = StatCard("TỔNG SỐ BÀI BÁO", f"{len(self.papers)} công trình", "CVPRW • ICCV • IROS • MDPI", "#06B6D4")
        self.card_methods = StatCard("SỐ PHƯƠNG PHÁP NGHIÊN CỨU", f"{unique_methods} phương pháp", "ViT • CNN • Pose • EAR/Gaze", "#3B82F6")
        self.card_datasets = StatCard("SỐ DATASET NGHIÊN CỨU", f"{unique_datasets} bộ dữ liệu", "Drive&Act • AI City • AUC • NTHU", "#10B981")
        self.card_groups = StatCard("SỐ NHÓM CHỦ ĐỀ", f"{unique_groups} nhóm chính", "Phân loại rõ Accuracy & mOS", "#F59E0B")
        grid.addWidget(self.card_total, 0, 0)
        grid.addWidget(self.card_methods, 0, 1)
        grid.addWidget(self.card_datasets, 0, 2)
        grid.addWidget(self.card_groups, 0, 3)
        root.addLayout(grid)

        # Bo loc
        filt = QHBoxLayout()
        filt.addWidget(QLabel("Chủ đề / Nhóm:"))
        self.cb_group = QComboBox()
        for g in RESEARCH_GROUPS:
            self.cb_group.addItem(g)
        self.cb_group.currentIndexChanged.connect(self._apply_filters)
        filt.addWidget(self.cb_group)

        filt.addWidget(QLabel("Năm:"))
        self.cb_year = QComboBox()
        self.cb_year.addItem("Tất cả năm")
        for y in sorted({int(p["year"]) for p in self.papers}, reverse=True):
            self.cb_year.addItem(str(y))
        self.cb_year.currentIndexChanged.connect(self._apply_filters)
        filt.addWidget(self.cb_year)

        filt.addWidget(QLabel("Lọc phương pháp / từ khóa:"))
        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Ví dụ: Transformer, MediaPipe, EAR, Drive&Act, Pose...")
        self.txt_search.textChanged.connect(self._apply_filters)
        filt.addWidget(self.txt_search, stretch=1)
        root.addLayout(filt)

        tabs = QTabWidget()

        # Tab 0: The bai bao khoa hoc (Card View hien dai)
        self.cards_scroll = QScrollArea()
        self.cards_scroll.setWidgetResizable(True)
        self.cards_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.cards_container = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.cards_layout.setContentsMargins(10, 10, 10, 10)
        self.cards_layout.setSpacing(10)
        self.cards_scroll.setWidget(self.cards_container)
        tabs.addTab(self.cards_scroll, "Thẻ bài báo khoa học")

        # Tab 1: Bang tong hop day du
        tab_table = QWidget()
        t1_l = QVBoxLayout(tab_table)
        self.table = QTableWidget(0, 17)
        self.table.setHorizontalHeaderLabels(
            [
                "STT",
                "Tên bài báo (Nhấn đúp để mở trang gốc)",
                "Tác giả",
                "Năm",
                "Nhóm nghiên cứu",
                "Mục tiêu",
                "Phương pháp AI",
                "Dataset",
                "Video / Người tham gia",
                "Hành vi nhận diện",
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "Chỉ số khác (mOS...)",
                "Ưu điểm / Hạn chế",
                "Đường dẫn chính thức",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        t1_l.addWidget(self.table, stretch=1)

        self.lbl_selected_detail = QLabel(
            "Chọn một bài báo để xem chi tiết, nhấn đúp vào tên bài báo để mở thẳng trang chính thức, "
            "hoặc bấm 'Đọc & Dịch (Anh ↔ Việt)'."
        )
        self.lbl_selected_detail.setWordWrap(True)
        self.lbl_selected_detail.setOpenExternalLinks(True)
        self.lbl_selected_detail.setStyleSheet("color: #CBD5E1; background: #111C2E; padding: 8px; border-radius: 6px;")
        t1_l.addWidget(self.lbl_selected_detail)
        tabs.addTab(tab_table, "Bảng tổng hợp bài báo (17 trường)")

        # Tab 2: Bieu do so sanh
        tab_charts = QWidget()
        t2_l = QVBoxLayout(tab_charts)
        self.fig = Figure(figsize=(10.5, 4.2), facecolor="#111C2E")
        self.canvas = FigureCanvas(self.fig)
        t2_l.addWidget(self.canvas)
        tabs.addTab(tab_charts, "Biểu đồ so sánh (Accuracy riêng & mOS riêng)")

        # Tab 3: Related Work, Research Gap & Proposed Approach
        tab_analysis = QWidget()
        t3_l = QVBoxLayout(tab_analysis)
        for heading, content in (
            ("Tổng quan 4 nhóm nghiên cứu (Related Work)", RELATED_WORK_SUMMARY),
            ("Khoảng trống nghiên cứu (Research Gap)", RESEARCH_GAP_TEXT),
            ("Phương pháp đề xuất áp dụng vào dự án (Proposed Approach)", PROPOSED_APPROACH_TEXT),
        ):
            gb = QGroupBox(heading)
            gbl = QVBoxLayout(gb)
            te = QTextEdit()
            te.setReadOnly(True)
            te.setPlainText(content)
            gbl.addWidget(te)
            t3_l.addWidget(gb)
        tabs.addTab(tab_analysis, "Related Work • Research Gap • Proposed Approach")

        root.addWidget(tabs, stretch=1)

    def _apply_filters(self) -> None:
        sel_group = self.cb_group.currentText()
        sel_year = self.cb_year.currentText()
        kw = self.txt_search.text().strip().lower()

        filtered = []
        for p in self.papers:
            if sel_group != "Tất cả nhóm" and p["group"] != sel_group:
                continue
            if sel_year != "Tất cả năm" and str(p["year"]) != sel_year:
                continue
            if kw:
                hay = f"{p['title']} {p['authors']} {p['method']} {p['dataset']} {p['behaviors']}".lower()
                if kw not in hay:
                    continue
            filtered.append(p)

        self.filtered_papers = filtered
        self._populate_cards()
        self._populate_table()
        self._draw_charts()

    def _populate_cards(self) -> None:
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not self.filtered_papers:
            lbl_empty = QLabel("Không có bài báo nào khớp với bộ lọc hiện tại.")
            lbl_empty.setStyleSheet("color: #94A3B8; padding: 20px;")
            self.cards_layout.addWidget(lbl_empty)
            self.cards_layout.addStretch(1)
            return

        for p in self.filtered_papers:
            card = QFrame()
            card.setObjectName("PaperCard")
            card.setStyleSheet(
                "QFrame#PaperCard { background-color: #101B30; border: 1px solid #1E3252; "
                "border-left: 4px solid #06B6D4; border-radius: 10px; }"
            )
            apply_card_shadow(card, blur=12, y_offset=2)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 10, 14, 10)
            cl.setSpacing(6)

            top_r = QHBoxLayout()
            lbl_title = QLabel(f"[{p['id']}] {p['title']}")
            lbl_title.setWordWrap(True)
            lbl_title.setStyleSheet("color: #38BDF8; font-size: 14px; font-weight: 700;")
            lbl_yr = QLabel(f"{p['year']} • {p['group']}")
            lbl_yr.setStyleSheet(
                "background-color: #0E293D; color: #7DD3FC; border: 1px solid #0284C7; "
                "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
            )
            top_r.addWidget(lbl_title, stretch=1)
            top_r.addWidget(lbl_yr, alignment=Qt.AlignTop)
            cl.addLayout(top_r)

            lbl_meta = QLabel(
                f"<b>Tác giả:</b> {p['authors']}  |  <b>Công bố:</b> {p['venue']}<br>"
                f"<b>Phương pháp AI:</b> {p['method']}<br>"
                f"<b>Dataset:</b> {p['dataset']}  |  <b>Accuracy:</b> {p['accuracy_display']}  |  <b>Chỉ số khác:</b> {p['other_metrics']}"
            )
            lbl_meta.setWordWrap(True)
            lbl_meta.setStyleSheet("color: #CBD5E1; font-size: 12px;")
            cl.addWidget(lbl_meta)

            btn_r = QHBoxLayout()
            b_open = QPushButton("Mở trang chính thức")
            b_open.setProperty("class", "PrimaryBtn")
            b_open.clicked.connect(lambda _c, u=p["url"]: webbrowser.open(u))

            b_read = QPushButton("Đọc & Dịch (Anh ↔ Việt)")
            b_read.clicked.connect(lambda _c, paper=p: PaperReaderDialog(paper, self.papers_dir, self).exec_())

            b_pdf = QPushButton("Mở PDF")
            b_pdf.clicked.connect(lambda _c, paper=p: self._open_pdf_for_paper(paper))

            btn_r.addWidget(b_open)
            btn_r.addWidget(b_read)
            btn_r.addWidget(b_pdf)
            btn_r.addStretch(1)
            cl.addLayout(btn_r)

            self.cards_layout.addWidget(card)
        self.cards_layout.addStretch(1)

    def _open_pdf_for_paper(self, p: dict[str, Any]) -> None:
        local_pdf = find_local_pdf(self.papers_dir, p["title"])
        if local_pdf is not None:
            os.startfile(str(local_pdf))
            return
        if p.get("pdf_url"):
            webbrowser.open(p["pdf_url"])
        else:
            QMessageBox.information(
                self,
                "Không có PDF trực tiếp",
                "Bài báo này chưa có đường dẫn PDF trực tiếp. Hãy bấm 'Mở trang chính thức' để xem trên trang nhà xuất bản.",
            )

    def _populate_table(self) -> None:
        self.table.setRowCount(len(self.filtered_papers))
        for i, p in enumerate(self.filtered_papers):
            vals = [
                str(p["id"]),
                p["title"],
                p["authors"],
                str(p["year"]),
                p["group"],
                p["objective"],
                p["method"],
                p["dataset"],
                p["videos_subjects"],
                p["behaviors"],
                p["accuracy_display"],
                p["precision"],
                p["recall"],
                p["f1_score"],
                p["other_metrics"],
                f"Ưu: {p['pros']} | Hạn chế: {p['cons']}",
                p["url"],
            ]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                item.setToolTip(v)
                if c == 1:
                    item.setForeground(Qt.cyan)
                self.table.setItem(i, c, item)
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(1, 270)
        self.table.setColumnWidth(6, 220)
        self.table.setColumnWidth(15, 250)
        self.table.setColumnWidth(16, 240)

    def _get_selected_paper(self) -> dict[str, Any] | None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.filtered_papers):
            return None
        return self.filtered_papers[row]

    def _on_row_selected(self) -> None:
        p = self._get_selected_paper()
        if not p:
            return
        local_pdf = find_local_pdf(self.papers_dir, p["title"])
        pdf_badge = f"Có PDF cục bộ ({local_pdf.name})" if local_pdf else (
            "Có PDF trực tuyến chính thức" if p.get("pdf_url") else "Xem qua trang chính thức"
        )
        self.lbl_selected_detail.setText(
            f"<b>{p['title']}</b> ({p['year']} — {p['venue']})<br>"
            f"• <b>Ưu điểm:</b> {p['pros']}<br>"
            f"• <b>Hạn chế:</b> {p['cons']}<br>"
            f"• <b>Trang chính thức:</b> <a style='color:#22D3EE;' href='{p['url']}'>{p['url']}</a>  |  <b>PDF:</b> {pdf_badge}"
        )

    def _on_cell_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self.filtered_papers):
            url = self.filtered_papers[row].get("url", "")
            if url:
                webbrowser.open(url)

    def _draw_charts(self) -> None:
        self.fig.clear()
        ax1 = self.fig.add_subplot(121)
        ax2 = self.fig.add_subplot(122)
        for ax in (ax1, ax2):
            ax.set_facecolor("#0A1322")
            ax.tick_params(colors="#E2E8F0", labelsize=8)

        acc_list = [p for p in self.filtered_papers if p.get("accuracy") is not None]
        if acc_list:
            labels = [f"{p['authors'].split(',')[0]} ({p['year']})" for p in acc_list]
            vals = [float(p["accuracy"]) for p in acc_list]
            bars = ax1.barh(labels, vals, color="#06B6D4")
            ax1.set_xlim(0, 108)
            ax1.set_xlabel("Accuracy (%)", color="#CBD5E1", fontsize=9)
            ax1.set_title("So sánh Accuracy (%) các bài báo có công bố", color="#FFFFFF", fontsize=10)
            for bar, v in zip(bars, vals):
                ax1.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", color="#F8FAFC", fontsize=8)
        else:
            ax1.text(0.5, 0.5, "Không có bài báo nào công bố Accuracy trong bộ lọc", color="#64748B", ha="center", va="center")
            ax1.set_title("So sánh Accuracy (%)", color="#FFFFFF", fontsize=10)

        mos_list = [p for p in self.filtered_papers if p.get("mos_value") is not None]
        if mos_list:
            labels2 = [f"{p['authors'].split(',')[0]} ({p['year']})" for p in mos_list]
            vals2 = [float(p["mos_value"]) for p in mos_list]
            bars2 = ax2.bar(labels2, vals2, color="#F59E0B", width=0.45)
            ax2.set_ylim(0, 1.0)
            ax2.set_ylabel("mOS / Overlap Score (0 – 1)", color="#CBD5E1", fontsize=9)
            ax2.set_title("Chỉ số định vị hành vi mOS (AI City Challenge)", color="#FFFFFF", fontsize=10)
            for bar, v in zip(bars2, vals2):
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.4f}", ha="center", color="#F8FAFC", fontsize=9)
        else:
            ax2.text(0.5, 0.5, "Không có bài báo nào công bố mOS trong bộ lọc", color="#64748B", ha="center", va="center")
            ax2.set_title("Chỉ số định vị hành vi mOS", color="#FFFFFF", fontsize=10)

        self.fig.tight_layout()
        self.canvas.draw()

    def _open_selected_paper(self) -> None:
        p = self._get_selected_paper()
        if not p:
            QMessageBox.information(self, "Chưa chọn bài báo", "Vui lòng chọn một bài báo trong bảng để mở trang chính thức.")
            return
        if p.get("url"):
            webbrowser.open(p["url"])

    def _open_selected_pdf(self) -> None:
        p = self._get_selected_paper()
        if not p:
            QMessageBox.information(self, "Chưa chọn bài báo", "Vui lòng chọn một bài báo trong bảng để mở PDF.")
            return
        local_pdf = find_local_pdf(self.papers_dir, p["title"])
        if local_pdf is not None:
            os.startfile(str(local_pdf))
            return
        if p.get("pdf_url"):
            webbrowser.open(p["pdf_url"])
        else:
            QMessageBox.information(
                self,
                "Không có PDF trực tiếp",
                "Bài báo này chưa có đường dẫn PDF trực tiếp. Hãy bấm 'Mở trang chính thức' để xem trên trang nhà xuất bản.",
            )

    def _open_reader_dialog(self) -> None:
        p = self._get_selected_paper()
        if not p:
            QMessageBox.information(self, "Chưa chọn bài báo", "Vui lòng chọn một bài báo trong bảng để đọc & dịch.")
            return
        dlg = PaperReaderDialog(p, self.papers_dir, self)
        dlg.exec_()

    def _open_papers_folder(self) -> None:
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(str(self.papers_dir))
