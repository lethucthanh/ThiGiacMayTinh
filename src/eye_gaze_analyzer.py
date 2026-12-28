"""Phan tich cu chi mat, huong nhin va buon ngu (Eye/Gaze Recognition) bang MediaPipe Face Mesh.

Tuan thu nguyen tac khoa hoc:
- Su dung cong thuc Eye Aspect Ratio (EAR) cua Soukupova & Cech (2016).
- KHONG ket luan buon ngu chi tu 1 khung hinh don le: phai phan tich lien tuc theo thoi gian
  (thoi gian nham mat lien tuc >= nguong giay va tan suat chop mat / PERCLOS).
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    mp = None
    HAS_MEDIAPIPE = False

# 6 diem moc quanh moi mat trong MediaPipe Face Mesh (468/478 landmarks)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
LEFT_IRIS_IDX = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]


def _compute_ear(pts: np.ndarray) -> float:
    """Tinh Eye Aspect Ratio (EAR) tu 6 diem quanh mat."""
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3])
    if h < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * h))


class EyeGazeAnalyzer:
    """Theo doi hai mat, huong nhin, chop mat va canh bao buon ngu lien tuc theo thoi gian."""

    def __init__(
        self,
        ear_threshold: float = 0.21,
        drowsy_seconds: float = 1.5,
        min_blink_frames: int = 2,
    ) -> None:
        self.available = HAS_MEDIAPIPE
        self.ear_threshold = float(ear_threshold)
        self.drowsy_seconds = float(drowsy_seconds)
        self.min_blink_frames = int(min_blink_frames)

        self.face_mesh = None
        if HAS_MEDIAPIPE:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,  # Bat 10 diem mong mat (iris) de uoc luong huong nhin chinh xac
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

        self.reset_state()

    def reset_state(self) -> None:
        self._eyes_closed_since: float | None = None
        self._closed_frame_streak: int = 0
        self._blink_timestamps: deque[float] = deque(maxlen=120)
        self._eye_state_history: deque[tuple[float, bool]] = deque(maxlen=300)  # (ts, is_closed)
        self._gaze_history: deque[str] = deque(maxlen=8)
        self.total_blinks: int = 0

    def analyze(self, frame_bgr: np.ndarray, timestamp: float | None = None, draw: bool = True) -> dict[str, Any]:
        now = time.perf_counter() if timestamp is None else float(timestamp)
        out_frame = frame_bgr.copy()

        result: dict[str, Any] = {
            "detected": False,
            "ear_left": 0.0,
            "ear_right": 0.0,
            "ear_avg": 0.0,
            "eyes_closed": False,
            "closed_duration_sec": 0.0,
            "total_blinks": self.total_blinks,
            "blinks_per_min": 0.0,
            "perclos": 0.0,
            "gaze_direction": "Không rõ",
            "drowsy_alert": False,
            "distracted_gaze": False,
            "features": np.zeros(8, dtype=np.float32),
            "annotated_frame": out_frame,
        }

        if not self.available or self.face_mesh is None or frame_bgr is None or frame_bgr.size == 0:
            return result

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            self._eyes_closed_since = None
            return result

        lm = res.multi_face_landmarks[0].landmark
        result["detected"] = True

        left_pts = np.array([[lm[i].x * w, lm[i].y * h] for i in LEFT_EYE_IDX], dtype=np.float32)
        right_pts = np.array([[lm[i].x * w, lm[i].y * h] for i in RIGHT_EYE_IDX], dtype=np.float32)

        ear_l = _compute_ear(left_pts)
        ear_r = _compute_ear(right_pts)
        ear_avg = (ear_l + ear_r) * 0.5
        eyes_closed = ear_avg < self.ear_threshold

        # Theo doi lien tuc theo thoi gian (khong ket luan tu 1 khung hinh)
        self._eye_state_history.append((now, eyes_closed))
        while self._eye_state_history and (now - self._eye_state_history[0][0]) > 30.0:
            self._eye_state_history.popleft()

        if eyes_closed:
            self._closed_frame_streak += 1
            if self._eyes_closed_since is None:
                self._eyes_closed_since = now
            closed_duration = now - self._eyes_closed_since
        else:
            if self._closed_frame_streak >= self.min_blink_frames:
                self.total_blinks += 1
                self._blink_timestamps.append(now)
            self._closed_frame_streak = 0
            self._eyes_closed_since = None
            closed_duration = 0.0

        while self._blink_timestamps and (now - self._blink_timestamps[0]) > 60.0:
            self._blink_timestamps.popleft()

        blinks_per_min = float(len(self._blink_timestamps))
        perclos = (
            sum(1 for _, c in self._eye_state_history if c) / max(1, len(self._eye_state_history))
        ) * 100.0

        # Chi canh bao buon ngu khi nham mat keo dai >= drowsy_seconds hoac PERCLOS >= 40% (sau it nhat 20 frame)
        drowsy_alert = (closed_duration >= self.drowsy_seconds) or (
            len(self._eye_state_history) >= 20 and perclos >= 40.0
        )

        # Uoc luong huong nhin tu vi tri mong mat (iris) trong hop mat
        gaze_x_ratio = 0.5
        gaze_y_ratio = 0.5
        if len(lm) >= 478:
            l_iris = np.mean([[lm[i].x * w, lm[i].y * h] for i in LEFT_IRIS_IDX], axis=0)
            r_iris = np.mean([[lm[i].x * w, lm[i].y * h] for i in RIGHT_IRIS_IDX], axis=0)

            l_x = (l_iris[0] - left_pts[0][0]) / max(1e-4, left_pts[3][0] - left_pts[0][0])
            r_x = (r_iris[0] - right_pts[0][0]) / max(1e-4, right_pts[3][0] - right_pts[0][0])
            gaze_x_ratio = float(np.clip((l_x + r_x) * 0.5, 0.0, 1.0))

            l_top = (left_pts[1][1] + left_pts[2][1]) * 0.5
            l_bot = (left_pts[4][1] + left_pts[5][1]) * 0.5
            r_top = (right_pts[1][1] + right_pts[2][1]) * 0.5
            r_bot = (right_pts[4][1] + right_pts[5][1]) * 0.5
            l_y = (l_iris[1] - l_top) / max(1e-4, l_bot - l_top)
            r_y = (r_iris[1] - r_top) / max(1e-4, r_bot - r_top)
            gaze_y_ratio = float(np.clip((l_y + r_y) * 0.5, 0.0, 1.0))
        else:
            l_iris = left_pts.mean(axis=0)
            r_iris = right_pts.mean(axis=0)

        if eyes_closed:
            raw_gaze = "Đang nhắm mắt"
        elif gaze_y_ratio > 0.66:
            raw_gaze = "Nhìn xuống"
        elif gaze_x_ratio < 0.36:
            raw_gaze = "Nhìn trái"
        elif gaze_x_ratio > 0.64:
            raw_gaze = "Nhìn phải"
        else:
            raw_gaze = "Nhìn thẳng"

        self._gaze_history.append(raw_gaze)
        # Lam muot huong nhin qua nhieu khung hinh lien tiep
        gaze_dir = max(set(self._gaze_history), key=list(self._gaze_history).count)
        distracted_gaze = gaze_dir in ("Nhìn xuống", "Nhìn trái", "Nhìn phải")

        result.update(
            {
                "ear_left": round(ear_l, 3),
                "ear_right": round(ear_r, 3),
                "ear_avg": round(ear_avg, 3),
                "eyes_closed": bool(eyes_closed),
                "closed_duration_sec": round(closed_duration, 2),
                "total_blinks": self.total_blinks,
                "blinks_per_min": round(blinks_per_min, 1),
                "perclos": round(perclos, 1),
                "gaze_direction": gaze_dir,
                "drowsy_alert": bool(drowsy_alert),
                "distracted_gaze": bool(distracted_gaze),
                "features": np.array(
                    [ear_l, ear_r, ear_avg, float(eyes_closed), closed_duration, perclos / 100.0, gaze_x_ratio, gaze_y_ratio],
                    dtype=np.float32,
                ),
            }
        )

        if draw:
            eye_color = (0, 0, 255) if eyes_closed else (34, 211, 238)
            cv2.polylines(out_frame, [left_pts.astype(np.int32)], True, eye_color, 1, cv2.LINE_AA)
            cv2.polylines(out_frame, [right_pts.astype(np.int32)], True, eye_color, 1, cv2.LINE_AA)
            for p in np.vstack([left_pts, right_pts]):
                cv2.circle(out_frame, (int(p[0]), int(p[1])), 2, eye_color, -1)
            cv2.circle(out_frame, (int(l_iris[0]), int(l_iris[1])), 3, (0, 255, 255), -1)
            cv2.circle(out_frame, (int(r_iris[0]), int(r_iris[1])), 3, (0, 255, 255), -1)

        result["annotated_frame"] = out_frame
        return result

    def close(self) -> None:
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None
