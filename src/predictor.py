"""Bo suy luan (Predictor) dung chung cho ca che do Video va Webcam."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.config_utils import setup_logger
from src.model import inspect_checkpoint, load_model_from_checkpoint
from src.preprocessing import frames_to_clip_tensor

logger = setup_logger("predictor")


class BehaviorPredictor:
    """Quan ly mo hinh AI da huan luyen va chay du doan chuoi frame (Sliding Window + Smoothing)."""

    def __init__(self, device_preference: str = "auto", smoothing_window: int = 3) -> None:
        self.model: torch.nn.Module | None = None
        self.meta: dict[str, Any] = {}
        self.checkpoint_path: str | None = None
        self.smoothing_window = max(1, int(smoothing_window))
        self._prob_buffer: deque[np.ndarray] = deque(maxlen=self.smoothing_window)
        self.device = self._resolve_device(device_preference)

    @staticmethod
    def _resolve_device(preference: str) -> torch.device:
        pref = (preference or "auto").lower()
        if pref == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if pref == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def clip_len(self) -> int:
        return int(self.meta.get("clip_len", 16))

    @property
    def frame_size(self) -> int:
        return int(self.meta.get("frame_size", 112))

    @property
    def class_names(self) -> list[str]:
        return list(self.meta.get("class_names", []))

    def set_device(self, preference: str) -> torch.device:
        self.device = self._resolve_device(preference)
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()
        logger.info("Chuyen thiet bi suy luan sang: %s", self.device)
        return self.device

    def reset_smoothing(self) -> None:
        self._prob_buffer.clear()

    def check_checkpoint(self, path: str | Path) -> dict[str, Any]:
        return inspect_checkpoint(path)

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        model, meta = load_model_from_checkpoint(path, device=self.device)
        self.model = model
        self.meta = meta
        self.checkpoint_path = str(Path(path).resolve())
        self.reset_smoothing()
        logger.info(
            "Da tai mo hinh %s (%d lop) tu %s len %s",
            meta["model_name"],
            meta["num_classes"],
            self.checkpoint_path,
            self.device,
        )
        return meta

    def unload(self) -> None:
        self.model = None
        self.meta = {}
        self.checkpoint_path = None
        self.reset_smoothing()

    @torch.no_grad()
    def predict_clip(self, frames_bgr: Sequence[np.ndarray], use_smoothing: bool = True) -> dict[str, Any]:
        """Du doan hanh vi tu chuoi khung hinh BGR (khong gia lap khi chua co mo hinh)."""
        if self.model is None:
            raise RuntimeError("Chua tai mo hinh AI da huan luyen. Vui long tai checkpoint hoac huan luyen truoc.")

        if len(frames_bgr) < 2:
            raise ValueError("Can it nhat 2 khung hinh lien tiep de nhan dien chuoi hanh vi.")

        clip_tensor = frames_to_clip_tensor(
            frames_bgr, clip_len=self.clip_len, frame_size=self.frame_size
        )
        batch = clip_tensor.unsqueeze(0).to(self.device)  # (1, T, C, H, W)

        gpu_name = torch.cuda.get_device_name(0).lower() if self.device.type == "cuda" else ""
        use_amp = self.device.type == "cuda" and ("1650" not in gpu_name and "1660" not in gpu_name)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = self.model(batch)
            probs = F.softmax(logits, dim=1).squeeze(0).float().cpu().numpy()

        if use_smoothing:
            self._prob_buffer.append(probs)
            avg_probs = np.mean(np.stack(list(self._prob_buffer), axis=0), axis=0)
        else:
            avg_probs = probs

        top_idx = int(np.argmax(avg_probs))
        confidence = float(avg_probs[top_idx])
        label = self.class_names[top_idx] if top_idx < len(self.class_names) else f"class_{top_idx}"

        top3_indices = np.argsort(avg_probs)[::-1][:3]
        top3 = [
            {
                "label": self.class_names[int(i)] if int(i) < len(self.class_names) else f"class_{int(i)}",
                "confidence": round(float(avg_probs[int(i)]) * 100.0, 2),
            }
            for i in top3_indices
        ]

        return {
            "label": label,
            "confidence": round(confidence * 100.0, 2),
            "top3": top3,
        }
