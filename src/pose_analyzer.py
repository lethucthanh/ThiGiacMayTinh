"""Phan tich khop xuong co the (Pose Estimation) bang MediaPipe Pose."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    mp = None
    HAS_MEDIAPIPE = False


# Cac diem khop than tren quan trong trong cabin xe:
# 0: Nose, 7/8: Ears, 11/12: Shoulders, 13/14: Elbows, 15/16: Wrists
UPPER_BODY_IDS = [0, 7, 8, 11, 12, 13, 14, 15, 16]
UPPER_BODY_CONNECTIONS = [
    (11, 12),  # Vai trai - vai phai
    (11, 13), (13, 15),  # Tay trai
    (12, 14), (14, 16),  # Tay phai
    (0, 7), (0, 8),  # Dau - hai tai
]


class PoseAnalyzer:
    """Phat hien khop xuong than tren, phan tich tu the ngoi va trich xuat dac trung 30 chieu."""

    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5) -> None:
        self.available = HAS_MEDIAPIPE
        self.pose = None
        if HAS_MEDIAPIPE:
            self.pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    def analyze(self, frame_bgr: np.ndarray, draw: bool = True) -> dict[str, Any]:
        """Phan tich 1 khung hinh: tra ve trang thai tu the, dac trung 30D va khung hinh da ve xuong."""
        out_frame = frame_bgr.copy()
        result: dict[str, Any] = {
            "detected": False,
            "posture": "Không phát hiện cơ thể",
            "head_down": False,
            "leaning": False,
            "head_turn": "Thẳng",
            "hand_near_face": False,
            "features": np.zeros(30, dtype=np.float32),
            "annotated_frame": out_frame,
        }
        if not self.available or self.pose is None or frame_bgr is None or frame_bgr.size == 0:
            return result

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        if not res.pose_landmarks:
            return result

        lm = res.pose_landmarks.landmark
        result["detected"] = True

        # Toa do chuan hoa [0..1]
        nose = lm[0]
        l_ear, r_ear = lm[7], lm[8]
        l_sh, r_sh = lm[11], lm[12]
        l_el, r_el = lm[13], lm[14]
        l_wr, r_wr = lm[15], lm[16]

        # Diem co (trung diem 2 vai)
        neck_x = (l_sh.x + r_sh.x) * 0.5
        neck_y = (l_sh.y + r_sh.y) * 0.5
        shoulder_width = max(1e-4, float(np.hypot(l_sh.x - r_sh.x, l_sh.y - r_sh.y)))

        # 1. Phan tich cui dau (khoang cach doc tu mui den co nho hon nguong tuong doi)
        head_drop_ratio = (neck_y - nose.y) / shoulder_width
        head_down = head_drop_ratio < 0.36

        # 2. Phan tich nghieng nguoi (do lech do cao 2 vai)
        shoulder_tilt = abs(l_sh.y - r_sh.y) / shoulder_width
        leaning = shoulder_tilt > 0.22

        # 3. Phan tich quay dau (ty le khoang cach mui den 2 tai / vai)
        nose_offset = (nose.x - neck_x) / shoulder_width
        if nose_offset > 0.20:
            head_turn = "Quay phải"
        elif nose_offset < -0.20:
            head_turn = "Quay trái"
        else:
            head_turn = "Thẳng"

        # 4. Phat hien tay dua gan mat/tai (nghi ngo nghe dien thoai / an uong)
        d_l_hand = float(np.hypot(l_wr.x - nose.x, l_wr.y - nose.y)) / shoulder_width
        d_r_hand = float(np.hypot(r_wr.x - nose.x, r_wr.y - nose.y)) / shoulder_width
        hand_near_face = (l_wr.visibility > 0.4 and d_l_hand < 0.65) or (r_wr.visibility > 0.4 and d_r_hand < 0.65)

        posture_tags = []
        if head_down:
            posture_tags.append("Cúi đầu")
        if leaning:
            posture_tags.append("Nghiêng người")
        if head_turn != "Thẳng":
            posture_tags.append(head_turn)
        if hand_near_face:
            posture_tags.append("Tay gần mặt")
        posture_str = ", ".join(posture_tags) if posture_tags else "Ngồi thẳng bình thường"

        # Trich xuat vector dac trung 30 chieu (9 khop * 3 [x,y,vis] + 3 chi so tu the)
        feats: list[float] = []
        for idx in UPPER_BODY_IDS:
            p = lm[idx]
            feats.extend([(p.x - neck_x) / shoulder_width, (p.y - neck_y) / shoulder_width, p.visibility])
        feats.extend([head_drop_ratio, shoulder_tilt, nose_offset])
        result["features"] = np.array(feats, dtype=np.float32)

        result["posture"] = posture_str
        result["head_down"] = bool(head_down)
        result["leaning"] = bool(leaning)
        result["head_turn"] = head_turn
        result["hand_near_face"] = bool(hand_near_face)

        if draw:
            pts: dict[int, tuple[int, int]] = {}
            for idx in UPPER_BODY_IDS:
                p = lm[idx]
                if p.visibility > 0.35:
                    pts[idx] = (int(p.x * w), int(p.y * h))

            # Ve duong noi co -> mui
            neck_px = (int(neck_x * w), int(neck_y * h))
            if 0 in pts:
                cv2.line(out_frame, neck_px, pts[0], (34, 211, 238), 2, cv2.LINE_AA)
            cv2.circle(out_frame, neck_px, 5, (0, 255, 255), -1)

            for a, b in UPPER_BODY_CONNECTIONS:
                if a in pts and b in pts:
                    cv2.line(out_frame, pts[a], pts[b], (6, 182, 212), 2, cv2.LINE_AA)
            for idx, pt in pts.items():
                color = (34, 197, 94) if idx in (11, 12) else (56, 189, 248)
                cv2.circle(out_frame, pt, 5, color, -1)

        result["annotated_frame"] = out_frame
        return result

    def close(self) -> None:
        if self.pose is not None:
            self.pose.close()
            self.pose = None
