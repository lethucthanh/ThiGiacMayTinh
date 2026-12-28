"""Bo huan luyen mo hinh AI PyTorch (ho tro GPU CUDA + AMP, tam dung/dung va callback UI)."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from src.config_utils import setup_logger
from src.data_loader import create_dataloaders
from src.evaluation import evaluate_model
from src.model import build_model, save_checkpoint
from src.model_registry import save_versioned_model

logger = setup_logger("trainer")


class ModelTrainer:
    """Quan ly qua trinh huan luyen mo hinh khong lam treo giao dien."""

    def __init__(
        self,
        dataset_root: str | Path,
        checkpoints_dir: str | Path,
        results_dir: str | Path,
        models_dir: str | Path | None = None,
        device_str: str = "auto",
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.results_dir = Path(results_dir)
        self.models_dir = Path(models_dir) if models_dir else (self.checkpoints_dir.parent / "models")
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        if device_str == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif device_str == "cpu":
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._stop_requested = False
        self._pause_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True
        self._pause_requested = False

    def set_paused(self, paused: bool) -> None:
        self._pause_requested = paused

    def train(
        self,
        modality: str = "kinect_color",
        model_name: str = "resnet18_lstm",
        epochs: int = 10,
        batch_size: int = 8,
        learning_rate: float = 3e-4,
        clip_len: int = 8,
        frame_size: int = 112,
        split_id: int = 0,
        max_train_samples: int | None = None,
        max_val_samples: int | None = None,
        max_test_samples: int | None = None,
        use_cache: bool = True,
        freeze_backbone: bool = False,
        use_class_weights: bool = True,
        resume_checkpoint: str | Path | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Thuc hien huan luyen thuc te, luu checkpoint tot nhat va danh gia tren tap test."""
        self._stop_requested = False
        self._pause_requested = False

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        def emit_log(msg: str) -> None:
            logger.info(msg)
            if log_callback:
                log_callback(msg)

        cache_dir = (self.results_dir / "clip_cache") if use_cache else None
        emit_log(
            f"Khoi tao DataLoader | modality={modality} | split={split_id} | device={self.device} | "
            f"clip_len={clip_len}, size={frame_size} | cache={'ON' if use_cache else 'OFF'} | "
            f"freeze={'ON' if freeze_backbone else 'OFF'}"
        )
        train_loader, val_loader, test_loader, class_names = create_dataloaders(
            dataset_root=self.dataset_root,
            modality=modality,
            split_id=split_id,
            clip_len=clip_len,
            frame_size=frame_size,
            batch_size=batch_size,
            num_workers=0,  # An toan khi chay trong QThread tren Windows
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples,
            max_test_samples=max_test_samples,
            cache_dir=cache_dir,
            return_uint8=True,
        )
        emit_log(
            f"So mau: Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}, "
            f"Test={len(test_loader.dataset)} | So lop={len(class_names)}"
        )

        # Tien trich xuat cache tuan tu da luong CPU (nhanh 5-10x so voi random seek tung clip)
        if use_cache and hasattr(train_loader.dataset, "prebuild_cache_parallel"):
            t_cache = time.perf_counter()
            emit_log("Dang kiem tra / tao Disk Cache da luong tuan tu cho tap Train & Val...")
            c_tr, n_tr = train_loader.dataset.prebuild_cache_parallel(
                max_workers=4, stop_check=lambda: self._stop_requested
            )
            c_va, n_va = val_loader.dataset.prebuild_cache_parallel(
                max_workers=4, stop_check=lambda: self._stop_requested
            )
            emit_log(
                f"Hoan tat Cache ({time.perf_counter() - t_cache:.1f}s) | "
                f"Train moi: {c_tr}/{n_tr}, Val moi: {c_va}/{n_va}"
            )

        gpu_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 1, 3, 1, 1)
        gpu_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 1, 3, 1, 1)

        model = build_model(
            model_name=model_name,
            num_classes=len(class_names),
            pretrained=True,
            freeze_backbone=freeze_backbone,
        ).to(self.device)

        if resume_checkpoint and Path(resume_checkpoint).is_file():
            try:
                prev = torch.load(resume_checkpoint, map_location=self.device, weights_only=False)
                if (
                    prev.get("model_name") == model_name
                    and len(prev.get("class_names", [])) == len(class_names)
                ):
                    model.load_state_dict(prev["state_dict"])
                    emit_log(f"Da nap trong so cu de huan luyen tiep tu: {Path(resume_checkpoint).name}")
                else:
                    emit_log("Checkpoint cu khac kien truc/so lop, se huan luyen tu dau.")
            except Exception as exc:
                emit_log(f"Khong the nap checkpoint cu ({exc}), se huan luyen tu dau.")

        if use_class_weights and hasattr(train_loader.dataset, "compute_class_weights"):
            cls_w = train_loader.dataset.compute_class_weights().to(self.device)
            criterion = nn.CrossEntropyLoss(weight=cls_w)
        else:
            criterion = nn.CrossEntropyLoss()

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=1e-4)

        # Tranh loi NaN FP16 tren cac dong GPU GTX 16xx (Turing TU117 nhu GTX 1650 Ti)
        gpu_name = torch.cuda.get_device_name(0).lower() if self.device.type == "cuda" else ""
        use_amp = self.device.type == "cuda" and ("1650" not in gpu_name and "1660" not in gpu_name)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        history: dict[str, list[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        best_ckpt_path = self.checkpoints_dir / f"{model_name}_{modality}_best_{stamp}.pt"
        best_val_acc = -1.0
        best_epoch = 0
        train_t0 = time.perf_counter()

        total_batches = max(1, len(train_loader))
        emit_log(
            "Chien luoc chia du lieu 80/20 theo tai xe: "
            "80% Training-pool (12 tai xe: 10 Train + 2 Validation tach tu tap Train) / "
            "20% Testing (3 tai xe doc lap, khong dung dieu chinh tham so)."
        )

        for epoch in range(1, epochs + 1):
            if self._stop_requested:
                emit_log("Huan luyen da duoc dung theo yeu cau nguoi dung.")
                break

            epoch_t0 = time.perf_counter()
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for b_idx, (clips, labels) in enumerate(train_loader, start=1):
                while self._pause_requested and not self._stop_requested:
                    time.sleep(0.2)
                if self._stop_requested:
                    break

                clips = clips.to(self.device, non_blocking=True)
                if clips.dtype == torch.uint8:
                    clips = clips.float().div_(255.0).sub_(gpu_mean).div_(gpu_std)
                labels = labels.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(clips)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                running_loss += float(loss.item()) * labels.size(0)
                preds = outputs.argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += int(labels.size(0))

                if progress_callback:
                    overall_pct = int(((epoch - 1) + b_idx / total_batches) / epochs * 100)
                    progress_callback(
                        {
                            "epoch": epoch,
                            "epochs": epochs,
                            "batch": b_idx,
                            "total_batches": total_batches,
                            "progress": min(99, overall_pct),
                            "train_loss": running_loss / max(1, total),
                            "train_acc": correct / max(1, total),
                            "val_loss": history["val_loss"][-1] if history["val_loss"] else 0.0,
                            "val_acc": history["val_acc"][-1] if history["val_acc"] else 0.0,
                        }
                    )

            if self._stop_requested:
                break

            train_loss = running_loss / max(1, total)
            train_acc = correct / max(1, total)

            # Danh gia tren tap validation
            model.eval()
            val_loss_sum = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for clips, labels in val_loader:
                    if self._stop_requested:
                        break
                    clips = clips.to(self.device, non_blocking=True)
                    if clips.dtype == torch.uint8:
                        clips = clips.float().div_(255.0).sub_(gpu_mean).div_(gpu_std)
                    labels = labels.to(self.device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        outputs = model(clips)
                        loss = criterion(outputs, labels)
                    val_loss_sum += float(loss.item()) * labels.size(0)
                    val_correct += int((outputs.argmax(dim=1) == labels).sum().item())
                    val_total += int(labels.size(0))

            val_loss = val_loss_sum / max(1, val_total)
            val_acc = val_correct / max(1, val_total)

            history["train_loss"].append(round(train_loss, 4))
            history["train_acc"].append(round(train_acc, 4))
            history["val_loss"].append(round(val_loss, 4))
            history["val_acc"].append(round(val_acc, 4))

            epoch_sec = time.perf_counter() - epoch_t0
            emit_log(
                f"Epoch {epoch}/{epochs} ({epoch_sec:.1f}s) | Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%"
            )

            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                save_checkpoint(
                    save_path=best_ckpt_path,
                    model=model,
                    model_name=model_name,
                    class_names=class_names,
                    modality=modality,
                    clip_len=clip_len,
                    frame_size=frame_size,
                    epoch=epoch,
                    val_accuracy=val_acc,
                    extra_meta={"history": history},
                )
                emit_log(f"Da luu checkpoint tot nhat: {best_ckpt_path.name} (Val Acc={val_acc*100:.2f}%)")

            if progress_callback:
                progress_callback(
                    {
                        "epoch": epoch,
                        "epochs": epochs,
                        "batch": total_batches,
                        "total_batches": total_batches,
                        "progress": int(epoch / epochs * 100),
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                    }
                )

        total_train_sec = round(time.perf_counter() - train_t0, 2)

        eval_result = None
        if best_ckpt_path.is_file() and not self._stop_requested:
            emit_log("Dang chay danh gia thuc te tren tap Testing (20% tai xe doc lap)...")
            eval_result = evaluate_model(
                model=model,
                data_loader=test_loader,
                class_names=class_names,
                device=self.device,
                results_dir=self.results_dir,
                meta={"model_name": model_name, "modality": modality, "checkpoint": str(best_ckpt_path)},
            )
            emit_log(
                f"Ket qua Test: Accuracy={eval_result['accuracy']*100:.2f}% | "
                f"Precision={eval_result['precision_macro']*100:.2f}% | "
                f"Recall={eval_result['recall_macro']*100:.2f}% | "
                f"Macro-F1={eval_result['macro_f1']*100:.2f}%"
            )

        # Tu dong luu phien ban mo hinh moi vao models/trained_models/model_vX/ (khong ghi de ban cu)
        versioned_info = None
        if best_ckpt_path.is_file():
            # Nap lai trong so tot nhat de luu vao model_vX/model.pth
            try:
                best_state = torch.load(best_ckpt_path, map_location=self.device, weights_only=False)
                model.load_state_dict(best_state["state_dict"])
            except Exception:
                pass
            dataset_info = {
                "dataset_root": str(self.dataset_root),
                "modality": modality,
                "split_strategy": "80% Training-pool (10 Train + 2 Val subjects) / 20% Testing (3 unseen subjects)",
                "train_samples": len(train_loader.dataset),
                "val_samples": len(val_loader.dataset),
                "test_samples": len(test_loader.dataset),
                "total_train_sec": total_train_sec,
            }
            versioned_info = save_versioned_model(
                models_dir=self.models_dir,
                model=model,
                model_name=model_name,
                class_names=class_names,
                modality=modality,
                clip_len=clip_len,
                frame_size=frame_size,
                epoch=max(1, best_epoch),
                val_accuracy=max(0.0, best_val_acc),
                dataset_info=dataset_info,
                training_history=history,
                evaluation_result=eval_result,
            )
            emit_log(f"Da luu phien ban mo hinh moi tai: {versioned_info['dir']} ({versioned_info['version']})")

        # Luu lich su huan luyen de ve bieu do Loss/Accuracy
        hist_path = self.results_dir / "training_history.json"
        hist_payload = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_name": model_name,
            "modality": modality,
            "total_train_sec": total_train_sec,
            "checkpoint": versioned_info["model_path"] if versioned_info else (str(best_ckpt_path) if best_ckpt_path.is_file() else None),
            "version": versioned_info["version"] if versioned_info else None,
            "history": history,
        }
        with hist_path.open("w", encoding="utf-8") as f:
            json.dump(hist_payload, f, ensure_ascii=False, indent=2)

        return {
            "checkpoint_path": versioned_info["model_path"] if versioned_info else (str(best_ckpt_path) if best_ckpt_path.is_file() else None),
            "version_info": versioned_info,
            "best_val_acc": best_val_acc,
            "total_train_sec": total_train_sec,
            "history": history,
            "evaluation": eval_result,
            "stopped": self._stop_requested,
        }
