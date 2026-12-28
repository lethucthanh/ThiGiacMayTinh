"""Cac kien truc mo hinh AI nhan dien hanh vi tai xe tu chuoi video (PyTorch)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_MODELS = {
    "resnet18_lstm": "ResNet18 + LSTM (CNN-RNN, toi uu GTX 1650 Ti 4GB)",
    "mobilenetv3_lstm": "MobileNetV3-Small + LSTM (Sieu nhe, toc do cao Real-time)",
    "r3d_18": "3D ResNet-18 (3D CNN cho video)",
}


class CNNLSTMClassifier(nn.Module):
    """Mo hinh CNN trich xuat dac trung khong gian + LSTM hoc chuoi thoi gian."""

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "resnet18",
        hidden_size: int = 256,
        num_layers: int = 1,
        dropout: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            try:
                net = models.resnet18(weights=weights)
            except Exception:
                net = models.resnet18(weights=None)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        elif backbone_name == "mobilenetv3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            try:
                net = models.mobilenet_v3_small(weights=weights)
            except Exception:
                net = models.mobilenet_v3_small(weights=None)
            feat_dim = net.classifier[0].in_features
            net.classifier = nn.Identity()
            self.backbone = net
        else:
            raise ValueError(f"Backbone khong duoc ho tro: {backbone_name}")

        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        x_flat = x.reshape(b * t, c, h, w)
        feats = self.backbone(x_flat)  # (B*T, feat_dim)
        feats = feats.reshape(b, t, -1)
        lstm_out, _ = self.lstm(feats)  # (B, T, hidden_size)
        pooled = lstm_out.mean(dim=1)  # Temporal average pooling
        return self.head(pooled)


class R3D18Classifier(nn.Module):
    """Mo hinh 3D CNN (ResNet3D-18) cho chuoi khung hinh video."""

    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.video.R3D_18_Weights.DEFAULT if pretrained else None
        try:
            self.net = models.video.r3d_18(weights=weights)
        except Exception:
            self.net = models.video.r3d_18(weights=None)
        in_features = self.net.fc.in_features
        self.net.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W) -> (B, C, T, H, W)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        return self.net(x)


class MultimodalFeatureFusionNet(nn.Module):
    """Mo hinh ket hop da phuong thuc (Feature Fusion) cho 2 luong cam bien (vi du RGB + IR/Depth)."""

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "resnet18",
        hidden_size: int = 256,
        dropout: float = 0.35,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.stream_a = CNNLSTMClassifier(
            num_classes=hidden_size,
            backbone_name=backbone_name,
            hidden_size=hidden_size,
            dropout=dropout,
            pretrained=pretrained,
        )
        self.stream_b = CNNLSTMClassifier(
            num_classes=hidden_size,
            backbone_name=backbone_name,
            hidden_size=hidden_size,
            dropout=dropout,
            pretrained=pretrained,
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        feat_a = self.stream_a(x_a)
        feat_b = self.stream_b(x_b)
        fused = torch.cat([feat_a, feat_b], dim=1)
        return self.fusion_head(fused)


def late_fusion_probs(prob_list: list[torch.Tensor], weights: list[float] | None = None) -> torch.Tensor:
    """Ket hop xac suat du doan tu nhieu mo hinh don phuong thuc (Late Fusion)."""
    if not prob_list:
        raise ValueError("Danh sach xac suat rong.")
    if weights is None:
        weights = [1.0 / len(prob_list)] * len(prob_list)
    total_w = sum(weights)
    out = torch.zeros_like(prob_list[0])
    for p, w in zip(prob_list, weights):
        out = out + (w / total_w) * p
    return out


def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Khoi tao mo hinh theo ten kien truc, ho tro dong bang backbone de tang toc 2-3x."""
    if model_name == "resnet18_lstm":
        model: nn.Module = CNNLSTMClassifier(num_classes=num_classes, backbone_name="resnet18", pretrained=pretrained)
        if freeze_backbone:
            for name, p in model.backbone.named_parameters():
                if not name.startswith("layer4"):
                    p.requires_grad = False
        return model
    if model_name == "mobilenetv3_lstm":
        model = CNNLSTMClassifier(num_classes=num_classes, backbone_name="mobilenetv3_small", pretrained=pretrained)
        if freeze_backbone:
            for p in model.backbone.parameters():
                p.requires_grad = False
        return model
    if model_name == "r3d_18":
        model = R3D18Classifier(num_classes=num_classes, pretrained=pretrained)
        if freeze_backbone:
            for name, p in model.net.named_parameters():
                if not (name.startswith("layer4") or name.startswith("fc")):
                    p.requires_grad = False
        return model
    raise ValueError(f"Mo hinh khong duoc ho tro: {model_name}. Ho tro: {list(SUPPORTED_MODELS)}")


def save_checkpoint(
    save_path: str | Path,
    model: nn.Module,
    model_name: str,
    class_names: list[str],
    modality: str,
    clip_len: int,
    frame_size: int,
    epoch: int,
    val_accuracy: float,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Luu trong so mo hinh kem day du metadata de tai lai va kiem tra tuong thich."""
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_name": model_name,
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "modality": modality,
        "clip_len": int(clip_len),
        "frame_size": int(frame_size),
        "epoch": int(epoch),
        "val_accuracy": float(val_accuracy),
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "state_dict": model.state_dict(),
    }
    if extra_meta:
        payload["extra_meta"] = extra_meta
    torch.save(payload, path)
    return path


def inspect_checkpoint(checkpoint_path: str | Path) -> dict[str, Any]:
    """Kiem tra nhanh metadata va tinh tuong thich cua file checkpoint."""
    path = Path(checkpoint_path)
    if not path.is_file():
        return {"compatible": False, "error": f"Khong tim thay file: {path}"}
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return {"compatible": False, "error": f"Khong the doc checkpoint: {exc}"}

    required_keys = {"model_name", "class_names", "state_dict", "clip_len", "frame_size"}
    missing = required_keys - set(ckpt.keys())
    if missing:
        return {"compatible": False, "error": f"Checkpoint thieu truong bat buoc: {sorted(missing)}"}

    model_name = ckpt["model_name"]
    if model_name not in SUPPORTED_MODELS:
        return {"compatible": False, "error": f"Kien truc '{model_name}' khong duoc ho tro."}

    return {
        "compatible": True,
        "path": str(path),
        "model_name": model_name,
        "modality": ckpt.get("modality", "kinect_color"),
        "num_classes": len(ckpt["class_names"]),
        "class_names": ckpt["class_names"],
        "clip_len": int(ckpt["clip_len"]),
        "frame_size": int(ckpt["frame_size"]),
        "epoch": int(ckpt.get("epoch", 0)),
        "val_accuracy": float(ckpt.get("val_accuracy", 0.0)),
        "saved_at": ckpt.get("saved_at", "N/A"),
    }


def load_model_from_checkpoint(
    checkpoint_path: str | Path, device: torch.device | str = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Tai mo hinh va metadata tu file checkpoint."""
    meta = inspect_checkpoint(checkpoint_path)
    if not meta.get("compatible"):
        raise ValueError(meta.get("error", "Checkpoint khong tuong thich"))

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(
        model_name=meta["model_name"],
        num_classes=meta["num_classes"],
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, meta
