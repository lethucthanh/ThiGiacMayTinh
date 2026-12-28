"""Bo kiem thu toan dien he thong Driver Behavior Recognition (UI + Pose + Eye/Gaze + Multimodal + ModelRegistry)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import torch
from PyQt5.QtWidgets import QApplication

from app.main_window import MainWindow
from src.config_utils import load_config
from src.eye_gaze_analyzer import EyeGazeAnalyzer
from src.model_registry import list_trained_models, save_versioned_model
from src.multimodal_fusion import MultimodalDecisionEngine, TriModalFusionNet
from src.pose_analyzer import PoseAnalyzer


def main() -> None:
    cfg = load_config()

    # 1. Kiem thu MediaPipe Pose + Eye/Gaze tren khung hinh that
    vid_p = Path(cfg["paths"]["exports_dir"]) / "phase2_test_clip_10s.mp4"
    cap = cv2.VideoCapture(str(vid_p))
    ret, frame = cap.read()
    cap.release()
    assert ret and frame is not None, f"Khong doc duoc frame mau tu {vid_p}"

    pa = PoseAnalyzer()
    ea = EyeGazeAnalyzer()
    assert pa.available and ea.available, "MediaPipe chua san sang"
    p_res = pa.analyze(frame, draw=True)
    e_res = ea.analyze(frame, timestamp=1.0, draw=True)
    print(f"[PASS] PoseAnalyzer: detected={p_res['detected']} | posture={p_res['posture']} | feat={p_res['features'].shape}")
    print(f"[PASS] EyeGazeAnalyzer: detected={e_res['detected']} | EAR={e_res['ear_avg']} | gaze={e_res['gaze_direction']} | feat={e_res['features'].shape}")
    pa.close()
    ea.close()

    # 2. Kiem thu TriModalFusionNet tren GPU CUDA
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tri = TriModalFusionNet(num_classes=34, pretrained=False).to(dev)
    with torch.no_grad():
        out = tri(
            torch.randn(2, 8, 3, 112, 112, device=dev),
            torch.randn(2, 8, 30, device=dev),
            torch.randn(2, 8, 8, device=dev),
        )
    print(f"[PASS] TriModalFusionNet forward tren {dev}: shape={tuple(out.shape)}")

    # 3. Kiem thu MultimodalDecisionEngine
    drowsy_out = MultimodalDecisionEngine.fuse(
        "sitting_still",
        60.0,
        {"posture": "Cúi đầu", "head_down": True, "head_turn": "Thẳng", "hand_near_face": False},
        {"drowsy_alert": True, "closed_duration_sec": 2.1, "perclos": 45.0, "gaze_direction": "Đang nhắm mắt"},
    )
    assert drowsy_out["alert_level"] == "DANGER"
    print(f"[PASS] MultimodalDecisionEngine: {drowsy_out['alert_text']}")

    # 4. Kiem thu save_versioned_model (model_v1, model_v2 khong ghi de)
    with tempfile.TemporaryDirectory() as td:
        v1 = save_versioned_model(td, tri, "resnet18_lstm", ["a", "b"], "kinect_color", 8, 112, 1, 0.5, {}, {})
        v2 = save_versioned_model(td, tri, "resnet18_lstm", ["a", "b"], "kinect_color", 8, 112, 2, 0.6, {}, {})
        listed = list_trained_models(td)
        assert v1["version"] == "model_v1" and v2["version"] == "model_v2" and len(listed) == 2
        print(f"[PASS] ModelRegistry: tao {v1['version']} va {v2['version']} khong ghi de.")

    # 5. Kiem thu MainWindow PyQt5 voi toan bo cac trang moi
    app = QApplication(sys.argv)
    win = MainWindow(cfg)
    for i in range(win.stack.count()):
        win._switch_page(i)
    print(f"[PASS] MainWindow PyQt5: khoi tao & chuyen doi {win.stack.count()} trang thanh cong | Auto-loaded model={win.predictor.is_loaded}")
    win.close()
    app.quit()
    print("[ALL COMPREHENSIVE TESTS PASSED]")


if __name__ == "__main__":
    main()
