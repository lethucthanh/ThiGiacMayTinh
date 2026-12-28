"""Doc va tao PyTorch Dataset / DataLoader toc do cao cho Drive&Act (co Disk Clip Cache)."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.preprocessing import extract_raw_clip_rgb, normalize_rgb_clip

MODALITY_TO_ANNOTATION = {
    "kinect_color": "kinect_color",
    "kinect_depth_mp4": "kinect_depth",
    "a_column_driver": "a_column_driver",
    "inner_mirror": "inner_mirror",
    "steering_wheel": "steering_wheel",
}


def resolve_annotation_csv(
    dataset_root: str | Path,
    modality: str,
    split_part: str = "train",
    level: str = "midlevel",
    split_id: int = 0,
) -> Path:
    """Tra ve duong dan file CSV annotation tuong ung voi phuong thuc va tap du lieu."""
    ann_stream = MODALITY_TO_ANNOTATION.get(modality, modality)
    csv_path = (
        Path(dataset_root)
        / "activities_3s"
        / ann_stream
        / f"{level}.chunks_90.split_{split_id}.{split_part}.csv"
    )
    if not csv_path.is_file():
        raise FileNotFoundError(f"Khong tim thay file annotation: {csv_path}")
    return csv_path


def get_class_names(
    dataset_root: str | Path,
    modality: str = "kinect_color",
    level: str = "midlevel",
    split_id: int = 0,
) -> list[str]:
    """Lay danh sach ten lop hanh vi da sap xep nhat quan tu tap train."""
    train_csv = resolve_annotation_csv(dataset_root, modality, "train", level, split_id)
    df = pd.read_csv(train_csv)
    return sorted(df["activity"].dropna().astype(str).unique().tolist())


class DriveActClipDataset(Dataset):
    """PyTorch Dataset doc cac doan video 3 giay Drive&Act co ho tro Disk Cache .npy sieu nhanh."""

    def __init__(
        self,
        dataset_root: str | Path,
        modality: str = "kinect_color",
        split_part: str = "train",
        level: str = "midlevel",
        split_id: int = 0,
        clip_len: int = 8,
        frame_size: int = 112,
        class_names: list[str] | None = None,
        max_samples: int | None = None,
        seed: int = 42,
        cache_dir: str | Path | None = None,
        return_uint8: bool = False,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.modality = modality
        self.video_dir = self.dataset_root / modality
        self.clip_len = int(clip_len)
        self.frame_size = int(frame_size)
        self.return_uint8 = bool(return_uint8)

        self.cache_dir: Path | None = None
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir) / f"{modality}_s{split_id}_t{self.clip_len}_sz{self.frame_size}"
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Tai su dung VideoCapture handle de giam chi phi mo/dong file MP4 o Epoch 1
        self._cap_cache: dict[str, cv2.VideoCapture] = {}

        csv_path = resolve_annotation_csv(dataset_root, modality, split_part, level, split_id)
        df = pd.read_csv(csv_path)

        if class_names is None:
            class_names = get_class_names(dataset_root, modality, level, split_id)
        self.class_names = list(class_names)
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        valid_rows: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            act = str(row["activity"]).strip()
            if act not in self.class_to_idx:
                continue
            fid = str(row["file_id"]).strip().replace("\\", "/")
            video_path = self.video_dir / (fid if fid.lower().endswith(".mp4") else f"{fid}.mp4")
            if not video_path.is_file():
                continue
            valid_rows.append(
                {
                    "video_path": str(video_path),
                    "file_id": fid,
                    "frame_start": int(row["frame_start"]),
                    "frame_end": int(row["frame_end"]),
                    "label": self.class_to_idx[act],
                    "activity": act,
                }
            )

        if max_samples is not None and max_samples > 0 and len(valid_rows) > max_samples:
            df_valid = pd.DataFrame(valid_rows)
            df_sampled = df_valid.sample(n=max_samples, random_state=seed).reset_index(drop=True)
            self.samples = df_sampled.to_dict(orient="records")
        else:
            self.samples = valid_rows

    def _get_capture(self, video_path: str) -> cv2.VideoCapture:
        cap = self._cap_cache.get(video_path)
        if cap is None or not cap.isOpened():
            # Gioi han so handle mo cung luc de tiet kiem RAM
            if len(self._cap_cache) >= 8:
                old_k = next(iter(self._cap_cache))
                self._cap_cache.pop(old_k).release()
            cap = cv2.VideoCapture(video_path)
            self._cap_cache[video_path] = cap
        return cap

    def _cache_path(self, item: dict[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        key = f"{item['file_id']}_{item['frame_start']}_{item['frame_end']}"
        h = hashlib.md5(key.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{h}.npy"

    def compute_class_weights(self) -> torch.Tensor:
        """Tinh trong so nghich dao can bac hai theo tan suat lop de xu ly mat can bang du lieu."""
        counts = np.zeros(len(self.class_names), dtype=np.float32)
        for s in self.samples:
            counts[int(s["label"])] += 1.0
        counts = np.maximum(counts, 1.0)
        weights = 1.0 / np.sqrt(counts)
        weights = weights / weights.mean()
        return torch.from_numpy(weights)

    def close(self) -> None:
        for cap in self._cap_cache.values():
            cap.release()
        self._cap_cache.clear()

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.samples)

    def prebuild_cache_parallel(
        self,
        max_workers: int = 4,
        progress_cb: Callable[[int, int], None] | None = None,
        stop_check: Callable[[], bool] | None = None,
    ) -> tuple[int, int]:
        """Trich xuat truoc toan bo clip chua co cache bang doc tuan tu theo tung video tren da luong CPU.

        Nhanh hon 5-10x so voi random seek tung clip trong DataLoader.
        Tra ve (so_clip_moi_tao, tong_so_clip).
        """
        if self.cache_dir is None:
            return 0, len(self.samples)

        # Gom cac clip chua co cache theo tung video_path
        by_video: dict[str, list[tuple[dict[str, Any], Path]]] = defaultdict(list)
        total = len(self.samples)
        already_cached = 0
        for item in self.samples:
            cpath = self._cache_path(item)
            if cpath is not None and cpath.is_file():
                already_cached += 1
            elif cpath is not None:
                by_video[item["video_path"]].append((item, cpath))

        if not by_video:
            if progress_cb:
                progress_cb(total, total)
            return 0, total

        def process_one_video(vpath: str, tasks: list[tuple[dict[str, Any], Path]]) -> int:
            # Sap xep theo frame_start de doc luot tuan tu 1 luot tu dau den cuoi video
            tasks_sorted = sorted(tasks, key=lambda x: x[0]["frame_start"])
            cap = cv2.VideoCapture(vpath)
            if not cap.isOpened():
                return 0

            created = 0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cur_pos = -1

            for item, cpath in tasks_sorted:
                if stop_check and stop_check():
                    break
                start = max(0, min(int(item["frame_start"]), max(0, total_frames - 1)))
                end = max(start, min(int(item["frame_end"]), max(0, total_frames - 1)))
                if end == start:
                    target_indices = [start] * self.clip_len
                else:
                    target_indices = np.linspace(start, end, self.clip_len, dtype=int).tolist()

                # Chi seek khi can thiet (nhay xa > 30 frame hoac lui lai)
                if cur_pos < 0 or start < cur_pos or (start - cur_pos) > 30:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                    cur_pos = start
                else:
                    while cur_pos < start:
                        if not cap.grab():
                            break
                        cur_pos += 1

                target_set = set(target_indices)
                decoded: dict[int, np.ndarray] = {}
                while cur_pos <= end:
                    if not cap.grab():
                        break
                    if cur_pos in target_set:
                        ret, frame = cap.retrieve()
                        if ret and frame is not None:
                            rgb = (
                                cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
                                if frame.ndim == 2
                                else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            )
                            decoded[cur_pos] = cv2.resize(
                                rgb, (self.frame_size, self.frame_size), interpolation=cv2.INTER_AREA
                            )
                    cur_pos += 1

                out = np.zeros((self.clip_len, self.frame_size, self.frame_size, 3), dtype=np.uint8)
                last_valid: np.ndarray | None = None
                for pos, idx in enumerate(target_indices):
                    f = decoded.get(idx)
                    if f is not None:
                        out[pos] = f
                        last_valid = f
                    elif last_valid is not None:
                        out[pos] = last_valid

                try:
                    np.save(cpath, out)
                    created += 1
                except Exception:
                    pass

            cap.release()
            return created

        done_count = already_cached
        created_total = 0
        workers = max(1, min(max_workers, len(by_video)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(process_one_video, vp, tks) for vp, tks in by_video.items()]
            for fut in as_completed(futures):
                c = fut.result()
                created_total += c
                done_count += c
                if progress_cb:
                    progress_cb(min(total, done_count), total)

        return created_total, total

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        item = self.samples[idx]
        cpath = self._cache_path(item)

        raw_rgb: np.ndarray | None = None
        if cpath is not None and cpath.is_file():
            try:
                raw_rgb = np.load(cpath)
            except Exception:
                raw_rgb = None

        if raw_rgb is None:
            cap = self._get_capture(item["video_path"])
            raw_rgb = extract_raw_clip_rgb(
                video_path=item["video_path"],
                frame_start=item["frame_start"],
                frame_end=item["frame_end"],
                clip_len=self.clip_len,
                frame_size=self.frame_size,
                cap=cap,
            )
            if cpath is not None:
                try:
                    np.save(cpath, raw_rgb)
                except Exception:
                    pass

        if self.return_uint8:
            # Tra ve uint8 (T, 3, H, W) nhe hon 4x -> chuyen len GPU roi moi normalize tren CUDA!
            arr = np.ascontiguousarray(np.transpose(raw_rgb, (0, 3, 1, 2)))
            return torch.from_numpy(arr), int(item["label"])

        return normalize_rgb_clip(raw_rgb), int(item["label"])


def create_dataloaders(
    dataset_root: str | Path,
    modality: str = "kinect_color",
    level: str = "midlevel",
    split_id: int = 0,
    clip_len: int = 8,
    frame_size: int = 112,
    batch_size: int = 8,
    num_workers: int = 0,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    return_uint8: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Tao bo 3 DataLoader train / val / test chia chuan theo tai xe (subject-disjoint)."""
    class_names = get_class_names(dataset_root, modality, level, split_id)

    train_ds = DriveActClipDataset(
        dataset_root=dataset_root,
        modality=modality,
        split_part="train",
        level=level,
        split_id=split_id,
        clip_len=clip_len,
        frame_size=frame_size,
        class_names=class_names,
        max_samples=max_train_samples,
        seed=seed,
        cache_dir=cache_dir,
        return_uint8=return_uint8,
    )
    val_ds = DriveActClipDataset(
        dataset_root=dataset_root,
        modality=modality,
        split_part="val",
        level=level,
        split_id=split_id,
        clip_len=clip_len,
        frame_size=frame_size,
        class_names=class_names,
        max_samples=max_val_samples,
        seed=seed,
        cache_dir=cache_dir,
        return_uint8=return_uint8,
    )
    test_ds = DriveActClipDataset(
        dataset_root=dataset_root,
        modality=modality,
        split_part="test",
        level=level,
        split_id=split_id,
        clip_len=clip_len,
        frame_size=frame_size,
        class_names=class_names,
        max_samples=max_test_samples,
        seed=seed,
        cache_dir=cache_dir,
        return_uint8=return_uint8,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    return train_loader, val_loader, test_loader, class_names
