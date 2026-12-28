"""
Script kiem thu va huan luyen thuc te Giai doan 2:
1. Chay phan tich va truc quan hoa dataset (EDA).
2. Huan luyen thuc te mo hinh RGB baseline (resnet18_lstm) tren GPU CUDA, luu checkpoint that
   vao checkpoints/ va danh gia thuc te tren tap Test (luu results/latest_evaluation.json).
3. Kiem thu suy luan Sliding Window tren 1 video thuc te cua Drive&Act bang checkpoint vua huan luyen,
   xuat file CSV kiem chung vao exports/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import torch

from src.config_utils import load_config, setup_logger
from src.eda_visualizer import run_eda
from src.history_manager import HistoryManager
from src.model import MultimodalFeatureFusionNet, late_fusion_probs
from src.predictor import BehaviorPredictor
from src.trainer import ModelTrainer
from src.video_processor import VideoBehaviorProcessor, export_segments_to_csv

logger = setup_logger("phase2_experiment")


def main() -> None:
    cfg = load_config()
    t0 = time.perf_counter()

    # Buoc 1: Chay EDA truc quan hoa dataset
    logger.info("=== BUOC 1: PHAN TICH & TRUC QUAN HOA DATASET ===")
    eda_res = run_eda()
    logger.info(
        "EDA OK: %d lop | Train=%d, Val=%d, Test=%d | Ti le mat can bang: %.2f:1 (%s vs %s)",
        eda_res["num_classes"],
        eda_res["train_samples"],
        eda_res["val_samples"],
        eda_res["test_samples"],
        eda_res["imbalance_ratio"],
        eda_res["most_frequent_class"]["name"],
        eda_res["least_frequent_class"]["name"],
    )

    # Buoc 2: Kiem thu kien truc Multimodal Fusion (Feature Fusion + Late Fusion)
    logger.info("=== BUOC 2: KIEM THU KIEN TRUC MULTIMODAL FUSION ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mm_net = MultimodalFeatureFusionNet(num_classes=34, backbone_name="resnet18", pretrained=False).to(device)
    dummy_rgb = torch.randn(2, 8, 3, 112, 112, device=device)
    dummy_ir = torch.randn(2, 8, 3, 112, 112, device=device)
    with torch.no_grad():
        mm_out = mm_net(dummy_rgb, dummy_ir)
        lf_out = late_fusion_probs([torch.softmax(mm_out, dim=1), torch.softmax(mm_out, dim=1)])
    logger.info("Multimodal Feature Fusion output shape: %s | Late Fusion shape: %s", tuple(mm_out.shape), tuple(lf_out.shape))
    del mm_net, dummy_rgb, dummy_ir, mm_out, lf_out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Buoc 3: Huan luyen thuc te RGB baseline (resnet18_lstm) tren GTX 1650 Ti
    logger.info("=== BUOC 3: HUAN LUYEN THUC TE RGB BASELINE (RESNET18_LSTM) ===")
    trainer = ModelTrainer(
        dataset_root=cfg["paths"]["dataset_root"],
        checkpoints_dir=cfg["paths"]["checkpoints_dir"],
        results_dir=cfg["paths"]["results_dir"],
        device_str="auto",
    )
    train_res = trainer.train(
        modality="kinect_color",
        model_name="resnet18_lstm",
        epochs=3,
        batch_size=8,
        learning_rate=3e-4,
        clip_len=8,
        frame_size=112,
        split_id=0,
        max_train_samples=240,
        max_val_samples=80,
        max_test_samples=100,
    )
    ckpt_path = train_res["checkpoint_path"]
    logger.info("Checkpoint da luu: %s | Best Val Acc: %.2f%%", ckpt_path, train_res["best_val_acc"] * 100.0)

    # Buoc 4: Kiem thu suy luan Sliding Window tren doan video thuc te (10 giay dau cua 1 video test vp5)
    logger.info("=== BUOC 4: KIEM THU SUY LUAN SLIDING WINDOW & XUAT CSV ===")
    predictor = BehaviorPredictor(device_preference="auto", smoothing_window=3)
    predictor.load_checkpoint(ckpt_path)

    test_vid_src = sorted((Path(cfg["paths"]["dataset_root"]) / "kinect_color" / "vp5").glob("*.mp4"))[0]
    short_clip_path = Path(cfg["paths"]["exports_dir"]) / "phase2_test_clip_10s.mp4"

    # Cat 10 giay dau (~150 frames o 15 FPS) tu video test vp5 de kiem thu nhanh Sliding Window
    cap = cv2.VideoCapture(str(test_vid_src))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(short_clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(int(fps * 10)):
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
    cap.release()
    writer.release()

    out_detected_vid = Path(cfg["paths"]["exports_dir"]) / "phase2_detected_sample.mp4"
    processor = VideoBehaviorProcessor(predictor=predictor, stride=8)
    vid_res = processor.process_video(video_path=short_clip_path, output_video_path=out_detected_vid)

    csv_out = Path(cfg["paths"]["exports_dir"]) / "phase2_detected_sample.csv"
    export_segments_to_csv(vid_res["segments"], csv_out)

    # Luu vao lich su he thong de hien thi luon tren Trang Tong quan & Quan ly Ket qua
    hm = HistoryManager(cfg["paths"]["results_dir"])
    segs = vid_res["segments"]
    if segs:
        counts = vid_res["behavior_counts"]
        top_b = max(counts.items(), key=lambda kv: kv[1])[0]
        avg_c = sum(s["confidence"] for s in segs) / len(segs)
        hm.add_record(
            mode="Video",
            source=str(short_clip_path),
            top_behavior=top_b,
            avg_confidence=avg_c,
            segments=segs,
            output_video=str(out_detected_vid),
            csv_path=str(csv_out),
        )

    elapsed = round(time.perf_counter() - t0, 1)
    final_summary = {
        "elapsed_sec": elapsed,
        "checkpoint_path": ckpt_path,
        "best_val_acc": round(train_res["best_val_acc"] * 100.0, 2),
        "test_accuracy": round(train_res["evaluation"]["accuracy"] * 100.0, 2) if train_res["evaluation"] else None,
        "test_macro_f1": round(train_res["evaluation"]["macro_f1"] * 100.0, 2) if train_res["evaluation"] else None,
        "video_test_segments": len(segs),
        "exported_video": str(out_detected_vid),
        "exported_csv": str(csv_out),
    }
    print("\n" + "=" * 70)
    print("KET QUA GIAI DOAN 2:")
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))
    print("=" * 70)


if __name__ == "__main__":
    main()
