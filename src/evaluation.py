"""Danh gia mo hinh AI thuc te tren tap kiem thu (Accuracy, Precision, Recall, Macro-F1, Confusion Matrix)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    data_loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    results_dir: str | Path | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Chay danh gia thuc te tren DataLoader va luu ket qua JSON."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    gpu_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
    gpu_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)

    for clips, labels in data_loader:
        clips = clips.to(device, non_blocking=True)
        if clips.dtype == torch.uint8:
            clips = clips.float().div_(255.0).sub_(gpu_mean).div_(gpu_std)
        outputs = model(clips)
        preds = outputs.argmax(dim=1).cpu().numpy().tolist()
        y_pred.extend(preds)
        y_true.extend(labels.numpy().tolist())

    if not y_true:
        raise ValueError("Tap danh gia rong, khong co mau nao de tinh chi so.")

    acc = float(accuracy_score(y_true, y_pred))
    precision_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    present_labels = sorted(set(y_true) | set(y_pred))
    present_names = [class_names[i] for i in present_labels]
    cm = confusion_matrix(y_true, y_pred, labels=present_labels)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )

    per_class = []
    for name in present_names:
        cinfo = report_dict.get(name, {})
        per_class.append(
            {
                "class_name": name,
                "precision": round(float(cinfo.get("precision", 0.0)), 4),
                "recall": round(float(cinfo.get("recall", 0.0)), 4),
                "f1_score": round(float(cinfo.get("f1-score", 0.0)), 4),
                "support": int(cinfo.get("support", 0)),
            }
        )

    result = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_samples": len(y_true),
        "accuracy": round(acc, 4),
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "macro_f1": round(f1_macro, 4),
        "present_class_names": present_names,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "meta": meta or {},
    }

    if results_dir is not None:
        rdir = Path(results_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        latest_path = rdir / "latest_evaluation.json"
        with latest_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    return result
