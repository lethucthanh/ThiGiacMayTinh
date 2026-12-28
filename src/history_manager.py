"""Quan ly lich su nhan dien va xuat bao cao."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class HistoryManager:
    """Luu va truy van lich su cac phien nhan dien Video / Webcam vao results/history.json."""

    def __init__(self, results_dir: str | Path) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.history_file = self.results_dir / "history.json"

    def load_all(self) -> list[dict[str, Any]]:
        if not self.history_file.is_file():
            return []
        try:
            with self.history_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def add_record(
        self,
        mode: str,
        source: str,
        top_behavior: str,
        avg_confidence: float,
        segments: list[dict[str, Any]],
        output_video: str | None = None,
        csv_path: str | None = None,
    ) -> dict[str, Any]:
        records = self.load_all()
        record = {
            "id": datetime.now().strftime("%Y%m%d%H%M%S"),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "source": source,
            "top_behavior": top_behavior,
            "avg_confidence": round(float(avg_confidence), 2),
            "num_segments": len(segments),
            "segments": segments,
            "output_video": output_video or "",
            "csv_path": csv_path or "",
        }
        records.insert(0, record)
        with self.history_file.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        return record
