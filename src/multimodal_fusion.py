"""Ket hop da phuong thuc (Multimodal AI): Hinh anh (CNN) + Khop xuong (Pose 30D) + Mat/Huong nhin (Eye/Gaze 8D)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision import models


class TriModalFusionNet(nn.Module):
    """Kien truc Feature Fusion 3 nguon: Visual CNN + Pose MLP + Eye/Gaze MLP -> LSTM -> Classifier."""

    def __init__(
        self,
        num_classes: int,
        pose_dim: int = 30,
        eye_dim: int = 8,
        hidden_size: int = 256,
        dropout: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            net = models.resnet18(weights=weights)
        except Exception:
            net = models.resnet18(weights=None)
        vis_dim = net.fc.in_features
        net.fc = nn.Identity()
        self.visual_encoder = net

        self.pose_encoder = nn.Sequential(
            nn.Linear(pose_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.eye_encoder = nn.Sequential(
            nn.Linear(eye_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )

        fused_dim = vis_dim + 64 + 32
        self.temporal_lstm = nn.LSTM(
            input_size=fused_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, visual: torch.Tensor, pose_feat: torch.Tensor, eye_feat: torch.Tensor) -> torch.Tensor:
        # visual: (B, T, 3, H, W), pose_feat: (B, T, 30), eye_feat: (B, T, 8)
        b, t, c, h, w = visual.shape
        v = self.visual_encoder(visual.reshape(b * t, c, h, w)).reshape(b, t, -1)
        p = self.pose_encoder(pose_feat)
        e = self.eye_encoder(eye_feat)
        fused = torch.cat([v, p, e], dim=-1)
        out, _ = self.temporal_lstm(fused)
        return self.classifier(out.mean(dim=1))


class MultimodalDecisionEngine:
    """Bo tong hop quyet dinh thoi gian thuc ket hop Visual AI + Pose + Eye/Gaze."""

    @staticmethod
    def fuse(
        visual_label: str | None,
        visual_conf: float,
        pose_info: dict[str, Any],
        eye_info: dict[str, Any],
        min_safe_confidence: float = 50.0,
    ) -> dict[str, Any]:
        """Ket hop tin hieu tu 3 phuong thuc theo nguyen tac Fail-Safe (do tin cay thap = KHONG AN TOAN)."""
        reasons: list[str] = []
        alert_level = "NORMAL"  # NORMAL | WARNING | DANGER
        alert_text = "AN TOÀN — Tài xế tập trung"
        fused_behavior = visual_label or "Chưa nạp mô hình hình ảnh"
        is_accumulating = visual_label in (None, "Chưa nạp mô hình hình ảnh", "Đang gom khung hình...")

        # 1. Uu tien cao nhat: Canh bao buon ngu lien tuc theo thoi gian (Eye/Gaze)
        if eye_info.get("drowsy_alert"):
            alert_level = "DANGER"
            dur = eye_info.get("closed_duration_sec", 0.0)
            perclos = eye_info.get("perclos", 0.0)
            alert_text = f"NGUY HIỂM — BUỒN NGỦ! (Nhắm mắt {dur:.1f}s | PERCLOS {perclos:.0f}%)"
            fused_behavior = "Buồn ngủ / Nhắm mắt kéo dài"
            reasons.append(f"Mắt nhắm kéo dài ({dur:.1f}s), PERCLOS={perclos:.0f}%")

        # 2. Nhin xuong + Cui dau -> Nghi ngo mat tap trung / dung dien thoai
        elif eye_info.get("gaze_direction") == "Nhìn xuống" and pose_info.get("head_down"):
            alert_level = "WARNING"
            alert_text = "KHÔNG AN TOÀN — Mất tập trung (Nhìn xuống + Cúi đầu)"
            reasons.append("Mắt nhìn xuống kết hợp tư thế cúi đầu")
            if visual_label in ("interacting_with_phone", "working_on_laptop", "reading_magazine"):
                fused_behavior = f"{visual_label} (Xác nhận bởi Pose + Gaze)"
            else:
                fused_behavior = "Mất tập trung (Cúi đầu nhìn xuống)"

        # 3. Quay dau + Nhin sang hai ben
        elif pose_info.get("head_turn") in ("Quay trái", "Quay phải") and eye_info.get("gaze_direction") in ("Nhìn trái", "Nhìn phải"):
            alert_level = "WARNING"
            alert_text = f"KHÔNG AN TOÀN — Quay đầu ({pose_info['head_turn']} + {eye_info['gaze_direction']})"
            reasons.append("Quay đầu kết hợp liếc mắt sang bên")
            fused_behavior = f"Quay đầu ({pose_info['head_turn']})"

        # 4. Tay gan mat + mo hinh hinh anh du doan dien thoai/an/uong
        elif pose_info.get("hand_near_face") and visual_label in ("talking_on_phone", "eating", "drinking"):
            alert_level = "WARNING"
            alert_text = f"KHÔNG AN TOÀN — Hành vi mất tập trung ({visual_label})"
            reasons.append("Tư thế tay gần mặt trùng khớp dự đoán AI hình ảnh")
            fused_behavior = f"{visual_label} (Xác nhận bởi Pose)"

        # 5. Cac hanh vi mat tap trung khac tu mo hinh AI hinh anh
        elif not is_accumulating and visual_label != "sitting_still":
            alert_level = "WARNING"
            if visual_conf < min_safe_confidence:
                alert_text = f"KHÔNG AN TOÀN — {visual_label} (Độ tin cậy thấp: {visual_conf:.1f}%)"
                reasons.append(f"Phát hiện hành vi phụ {visual_label} với độ tin cậy thấp ({visual_conf:.1f}%)")
            else:
                alert_text = f"KHÔNG AN TOÀN — Hành vi phụ: {visual_label} ({visual_conf:.1f}%)"
                reasons.append(f"Mô hình hình ảnh dự đoán {visual_label} ({visual_conf:.1f}%)")

        # 6. Mat nhin lech khoi duong (du chua cui dau)
        elif eye_info.get("distracted_gaze"):
            alert_level = "WARNING"
            alert_text = f"KHÔNG AN TOÀN — Hướng nhìn lệch: {eye_info.get('gaze_direction')}"
            reasons.append(f"Hướng nhìn lệch: {eye_info.get('gaze_direction')}")

        # 7. DO TIN CAY THAP -> KHONG AN TOAN (Fail-Safe: khong xac nhan an toan khi AI chua chac chan)
        elif not is_accumulating and visual_conf < min_safe_confidence:
            alert_level = "WARNING"
            alert_text = f"KHÔNG AN TOÀN — Độ tin cậy thấp ({visual_conf:.1f}% < {min_safe_confidence:.0f}%)"
            reasons.append(
                f"Độ tin cậy AI ({visual_conf:.1f}%) thấp hơn ngưỡng an toàn ({min_safe_confidence:.0f}%), "
                "không đủ cơ sở xác nhận tài xế đang lái xe an toàn"
            )

        # 8. Khong phat hien duoc ca tu the lan mat trong khung hinh
        elif not pose_info.get("detected") and not eye_info.get("detected") and is_accumulating:
            alert_level = "WARNING"
            alert_text = "KHÔNG AN TOÀN — Chưa phát hiện rõ khuôn mặt / tư thế tài xế"
            reasons.append("Không nhận diện được khớp xương và mắt trong khung hình")

        if not reasons:
            reasons.append(f"Tư thế, ánh mắt ổn định và độ tin cậy AI đạt ngưỡng an toàn (>= {min_safe_confidence:.0f}%)")

        return {
            "fused_behavior": fused_behavior,
            "visual_label": visual_label or "—",
            "visual_confidence": round(float(visual_conf), 2),
            "alert_level": alert_level,
            "alert_text": alert_text,
            "reasons": "; ".join(reasons),
        }
