"""Tien ich doc cau hinh config.yaml va thiet lap he thong ghi log."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Doc file config.yaml va chuan hoa cac duong dan tuong doi."""
    path = Path(config_path) if config_path else CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg.get("paths", {})
    for key in ("dataset_root", "annotations_dir"):
        if key in paths:
            p = Path(paths[key])
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            paths[key] = str(p)

    for key in ("models_dir", "checkpoints_dir", "results_dir", "exports_dir", "assets_dir", "logs_dir"):
        if key in paths:
            p = Path(paths[key])
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            p.mkdir(parents=True, exist_ok=True)
            paths[key] = str(p)

    cfg["paths"] = paths
    cfg["project_root"] = str(PROJECT_ROOT)
    return cfg


def setup_logger(name: str = "driver_behavior", log_file: str | Path | None = None) -> logging.Logger:
    """Khoi tao logger ghi ra ca console lan file log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is None:
        log_dir = PROJECT_ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "app.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def load_app_state(results_dir: str | Path) -> dict[str, Any]:
    """Doc trang thai ben vung cua ung dung (vi du: checkpoint da huan luyen gan nhat)."""
    state_file = Path(results_dir) / "app_state.json"
    if not state_file.is_file():
        return {}
    try:
        return json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_app_state(results_dir: str | Path, updates: dict[str, Any]) -> dict[str, Any]:
    """Cap nhat va luu trang thai ben vung vao results/app_state.json."""
    rdir = Path(results_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    state = load_app_state(rdir)
    state.update(updates)
    state_file = rdir / "app_state.json"
    state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def save_active_dataset_to_config(new_dataset_path: str | Path, config_path: Path | str | None = None) -> None:
    """Luu duong dan Dataset dang su dung vao config.yaml de lan mo ung dung tiep theo tu dong dung lai."""
    path = Path(config_path) if config_path else CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}

    raw_cfg.setdefault("paths", {})
    norm = str(Path(new_dataset_path).resolve()).replace("\\", "/")
    raw_cfg["paths"]["dataset_root"] = norm
    ann_candidate = Path(new_dataset_path) / "activities_3s"
    if ann_candidate.is_dir():
        raw_cfg["paths"]["annotations_dir"] = str(ann_candidate.resolve()).replace("\\", "/")

    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(raw_cfg, f, allow_unicode=True, sort_keys=False)
