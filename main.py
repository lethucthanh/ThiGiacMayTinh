"""Diem khoi chay ung dung Windows Desktop: Driver Behavior Recognition System."""

from __future__ import annotations

import os
import subprocess
import sys
import traceback
from pathlib import Path

# Dam bao thu muc goc du an luon nam trong sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Neu bi chay bang Python he thong (vi du bam nut Run trong VS Code)
# thi tu dong chuyen sang chay bang moi truong ao .venv cua du an
_VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
if (
    _VENV_PYTHON.is_file()
    and os.environ.get("DBR_USING_VENV") != "1"
    and Path(sys.executable).resolve() != _VENV_PYTHON.resolve()
):
    _env = os.environ.copy()
    _env["DBR_USING_VENV"] = "1"
    sys.exit(subprocess.call([str(_VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], env=_env))

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

from app.main_window import MainWindow
from src.config_utils import load_config, setup_logger

logger = setup_logger("main")


def install_exception_hook() -> None:
    """Bat moi ngoai le chua xu ly, ghi vao logs/app.log va thong bao an toan."""

    def handle_exception(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        err_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.error("Unhandled exception:\n%s", err_text)
        QMessageBox.critical(None, "Lỗi hệ thống", f"Đã xảy ra lỗi không mong muốn:\n{exc_value}\n\nChi tiết đã được ghi vào logs/app.log.")

    sys.excepthook = handle_exception


def main() -> int:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("Driver Behavior Recognition System")
    install_exception_hook()

    try:
        config = load_config()
    except Exception as exc:
        logger.exception("Khong the doc file config.yaml")
        QMessageBox.critical(None, "Lỗi cấu hình", f"Không thể đọc file config.yaml:\n{exc}")
        return 1

    window = MainWindow(config)
    window.show()
    logger.info("Ung dung Driver Behavior Recognition System da khoi dong thanh cong.")
    if "--check" in sys.argv:
        window.close()
        return 0
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
