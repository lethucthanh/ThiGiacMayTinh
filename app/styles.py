"""He thong giao dien Dark Mode AI hien dai (QSS, do bong, bo goc, scrollbar, nut bam dong bo)."""

from __future__ import annotations

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QImage, QPixmap
from PyQt5.QtWidgets import QGraphicsDropShadowEffect, QWidget

DARK_AI_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #080E1A;
    color: #F1F5F9;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}

/* ===== SIDEBAR ===== */
#Sidebar {
    background-color: #0B1324;
    border-right: 1px solid #1B2A44;
}

#SidebarBrand {
    background-color: #0F1B33;
    border: 1px solid #1E3354;
    border-radius: 10px;
    padding: 10px;
}

#SidebarTitle {
    color: #38BDF8;
    font-size: 15px;
    font-weight: 800;
    letter-spacing: 0.6px;
}

#SidebarSub {
    color: #94A3B8;
    font-size: 11px;
}

QPushButton.NavButton {
    background-color: transparent;
    color: #CBD5E1;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 11px 14px;
    text-align: left;
    font-size: 13px;
    font-weight: 600;
}

QPushButton.NavButton:hover {
    background-color: #13213B;
    color: #FFFFFF;
    border-color: #1F3559;
}

QPushButton.NavButton[active="true"] {
    background-color: #0F2942;
    color: #38BDF8;
    border: 1px solid #0284C7;
    border-left: 4px solid #06B6D4;
}

/* ===== TOP HEADER BAR ===== */
#TopHeaderBar {
    background-color: #0B1324;
    border-bottom: 1px solid #1B2A44;
}

#HeaderPageTitle {
    color: #F8FAFC;
    font-size: 16px;
    font-weight: 700;
}

QLabel.StatusPill {
    background-color: #111F38;
    border: 1px solid #1E3354;
    border-radius: 12px;
    padding: 4px 11px;
    font-size: 11px;
    font-weight: 600;
    color: #CBD5E1;
}

/* ===== TYPOGRAPHY & CARDS ===== */
QLabel.PageTitle {
    color: #F8FAFC;
    font-size: 19px;
    font-weight: 700;
}

QLabel.PageSubtitle {
    color: #94A3B8;
    font-size: 12px;
}

QLabel.CardTitle {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

QLabel.CardValue {
    color: #38BDF8;
    font-size: 20px;
    font-weight: 800;
}

QFrame.Card {
    background-color: #101B30;
    border: 1px solid #1E3252;
    border-radius: 12px;
}

/* ===== GROUP BOX ===== */
QGroupBox {
    background-color: #101B30;
    border: 1px solid #1E3252;
    border-radius: 12px;
    margin-top: 14px;
    padding: 20px 12px 12px 12px;
    font-weight: 700;
    color: #38BDF8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    top: 2px;
    padding: 2px 8px;
    background-color: #0B1324;
    border: 1px solid #1E3252;
    border-radius: 6px;
}

/* ===== BUTTONS ===== */
QPushButton {
    background-color: #162542;
    color: #F1F5F9;
    border: 1px solid #27406B;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 600;
    min-height: 20px;
}

QPushButton:hover {
    background-color: #1E335A;
    border-color: #38BDF8;
    color: #FFFFFF;
}

QPushButton:pressed {
    background-color: #0F2340;
}

QPushButton:disabled {
    background-color: #0D1526;
    color: #475569;
    border-color: #1E293B;
}

QPushButton.PrimaryBtn {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284C7, stop:1 #06B6D4);
    color: #FFFFFF;
    border: 1px solid #38BDF8;
}

QPushButton.PrimaryBtn:hover {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0EA5E9, stop:1 #22D3EE);
}

QPushButton.SuccessBtn {
    background-color: #15803D;
    color: #FFFFFF;
    border: 1px solid #22C55E;
}

QPushButton.SuccessBtn:hover {
    background-color: #16A34A;
}

QPushButton.DangerBtn {
    background-color: #991B1B;
    color: #FEE2E2;
    border: 1px solid #EF4444;
}

QPushButton.DangerBtn:hover {
    background-color: #B91C1C;
}

/* ===== INPUTS & CHECKBOXES ===== */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #0A1222;
    color: #F8FAFC;
    border: 1px solid #243B61;
    border-radius: 7px;
    padding: 5px 9px;
    min-height: 20px;
}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border-color: #38BDF8;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QCheckBox {
    spacing: 7px;
    color: #E2E8F0;
    font-weight: 500;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #38BDF8;
    background-color: #0A1222;
}

QCheckBox::indicator:checked {
    background-color: #06B6D4;
    border-color: #22D3EE;
}

QTextEdit, QPlainTextEdit {
    background-color: #070D19;
    color: #E2E8F0;
    border: 1px solid #1E3252;
    border-radius: 8px;
    padding: 6px;
    font-family: Consolas, "Courier New", monospace;
    font-size: 12px;
}

/* ===== TABS ===== */
QTabWidget::pane {
    border: 1px solid #1E3252;
    border-radius: 10px;
    background-color: #0C1526;
    top: -1px;
}

QTabBar::tab {
    background-color: #101B30;
    color: #94A3B8;
    border: 1px solid #1E3252;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 22px;
    margin-right: 4px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #0F2942;
    color: #38BDF8;
    border-color: #06B6D4;
}

QTabBar::tab:hover:!selected {
    background-color: #162542;
    color: #F1F5F9;
}

/* ===== TABLES & LISTS ===== */
QTableWidget, QListWidget {
    background-color: #0A1222;
    alternate-background-color: #0F1A2E;
    gridline-color: #1B2D4A;
    border: 1px solid #1E3252;
    border-radius: 8px;
    color: #F1F5F9;
    selection-background-color: #0E3A5D;
    selection-color: #FFFFFF;
}

QHeaderView::section {
    background-color: #101D35;
    color: #38BDF8;
    padding: 7px 8px;
    border: none;
    border-right: 1px solid #1B2D4A;
    border-bottom: 1px solid #1E3252;
    font-weight: 700;
}

/* ===== PROGRESS BAR ===== */
QProgressBar {
    background-color: #0A1222;
    border: 1px solid #1E3252;
    border-radius: 7px;
    text-align: center;
    color: #FFFFFF;
    font-weight: 700;
    height: 20px;
}

QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284C7, stop:1 #22D3EE);
    border-radius: 6px;
}

/* ===== VIDEO CANVAS ===== */
QLabel.VideoCanvas {
    background-color: #050912;
    border: 2px solid #1E3252;
    border-radius: 12px;
    color: #64748B;
    font-size: 14px;
}

/* ===== SCROLLBARS ===== */
QScrollBar:vertical {
    background: #080E1A;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #1E3252;
    border-radius: 5px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #06B6D4;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background: #080E1A;
    height: 10px;
    margin: 0;
}
QScrollBar::handle:horizontal {
    background: #1E3252;
    border-radius: 5px;
    min-width: 28px;
}
QScrollBar::handle:horizontal:hover {
    background: #06B6D4;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}

QSplitter::handle {
    background-color: #1B2A44;
    width: 3px;
    height: 3px;
}
"""


def apply_card_shadow(widget: QWidget, blur: int = 16, y_offset: int = 4) -> None:
    """Ap dung hieu ung do bong nhe hien dai cho cac the card."""
    eff = QGraphicsDropShadowEffect(widget)
    eff.setBlurRadius(blur)
    eff.setXOffset(0)
    eff.setYOffset(y_offset)
    eff.setColor(QColor(0, 0, 0, 95))
    widget.setGraphicsEffect(eff)


def bgr_to_qpixmap(frame_bgr: np.ndarray, target_width: int, target_height: int) -> QPixmap:
    """Chuyen frame OpenCV BGR sang QPixmap giu dung ty le khung hinh."""
    if frame_bgr is None or frame_bgr.size == 0:
        return QPixmap()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(max(1, target_width), max(1, target_height), Qt.KeepAspectRatio, Qt.SmoothTransformation)
