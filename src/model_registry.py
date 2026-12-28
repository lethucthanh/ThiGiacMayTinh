"""Quan ly phien ban mo hinh da huan luyen theo cau truc models/trained_models/model_vX/."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from src.model import save_checkpoint


def get_trained_models_root(models_dir: str | Path) -> Path:
    root = Path(models_dir) / "trained_models"
    root.mkdir(parents=True, exist_ok=True)
    return root


def next_model_version_dir(models_dir: str | Path) -> tuple[str, Path]:
    """Tu dong sinh ten phien ban moi (model_v1, model_v2, ...), khong bao gio ghi de ban cu."""
    root = get_trained_models_root(models_dir)
    max_v = 0
    for d in root.iterdir():
        if d.is_dir():
            m = re.match(r"^model_v(\d+)$", d.name)
            if m:
                max_v = max(max_v, int(m.group(1)))
    v_name = f"model_v{max_v + 1}"
    v_dir = root / v_name
    v_dir.mkdir(parents=True, exist_ok=True)
    return v_name, v_dir


def save_versioned_model(
    models_dir: str | Path,
    model: torch.nn.Module,
    model_name: str,
    class_names: list[str],
    modality: str,
    clip_len: int,
    frame_size: int,
    epoch: int,
    val_accuracy: float,
    dataset_info: dict[str, Any],
    training_history: dict[str, Any],
    evaluation_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Luu tron bo model.pth, config.json, class_labels.json, training_results.json vao model_vX/."""
    version_name, v_dir = next_model_version_dir(models_dir)
    model_path = v_dir / "model.pth"

    save_checkpoint(
        save_path=model_path,
        model=model,
        model_name=model_name,
        class_names=class_names,
        modality=modality,
        clip_len=clip_len,
        frame_size=frame_size,
        epoch=epoch,
        val_accuracy=val_accuracy,
        extra_meta={"version": version_name, "dataset_info": dataset_info},
    )

    config_payload = {
        "version": version_name,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "modality": modality,
        "num_classes": len(class_names),
        "clip_len": int(clip_len),
        "frame_size": int(frame_size),
        "best_epoch": int(epoch),
        "best_val_accuracy": round(float(val_accuracy), 4),
        "dataset_info": dataset_info,
    }
    (v_dir / "config.json").write_text(json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    labels_payload = {
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "id_to_label": {str(i): lbl for i, lbl in enumerate(class_names)},
    }
    (v_dir / "class_labels.json").write_text(json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    results_payload = {
        "version": version_name,
        "saved_at": config_payload["saved_at"],
        "history": training_history,
        "evaluation": evaluation_result,
    }
    (v_dir / "training_results.json").write_text(
        json.dumps(results_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "version": version_name,
        "dir": str(v_dir),
        "model_path": str(model_path),
        "config": config_payload,
    }


def list_trained_models(models_dir: str | Path) -> list[dict[str, Any]]:
    """Liet ke tat ca cac phien ban mo hinh da luu trong models/trained_models/ (moi nhat len dau)."""
    root = get_trained_models_root(models_dir)
    items: list[dict[str, Any]] = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        m_file = d / "model.pth"
        cfg_file = d / "config.json"
        if not m_file.is_file():
            continue
        cfg = {}
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                cfg = {}
        items.append(
            {
                "version": cfg.get("version", d.name),
                "dir": str(d),
                "model_path": str(m_file),
                "model_name": cfg.get("model_name", "unknown"),
                "modality": cfg.get("modality", "unknown"),
                "val_accuracy": float(cfg.get("best_val_accuracy", 0.0)),
                "saved_at": cfg.get("saved_at", ""),
                "mtime": m_file.stat().st_mtime,
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items
