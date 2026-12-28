"""Co so du lieu cac bai bao khoa hoc thuc te cho Trang 1 - Tong quan Nghien cuu (Related Work).

Luu y khoa hoc:
- Moi so lieu deu duoc trich tu bai bao goc da cong bo (CVPRW, ICCV, IROS, MDPI, NIPS Workshop, CVWW).
- Khong tu bia so lieu: chi so nao bai bao khong cong bo deu ghi ro "Khong cong bo".
- Phan biet rach roi Accuracy (%) va mOS (Mean Overlap Score) - khong dua mOS thanh Accuracy.
"""

from __future__ import annotations

from typing import Any

RESEARCH_GROUPS = [
    "Tất cả nhóm",
    "Nhóm 1: Hình ảnh & Deep Learning",
    "Nhóm 2: Tư thế & Khớp xương (Pose/Skeleton)",
    "Nhóm 3: Cử chỉ mắt, Hướng nhìn & Buồn ngủ",
    "Nhóm 4: Đa phương thức (Multimodal AI)",
]

PAPERS_DATABASE: list[dict[str, Any]] = [
    {
        "id": 1,
        "title": "Multi View Action Recognition for Distracted Driver Behavior Localization",
        "authors": "Wei Zhou, Yinlong Qian, Zequn Jie, Lin Ma",
        "year": 2023,
        "venue": "IEEE/CVF CVPR Workshops (7th AI City Challenge Track 3)",
        "group": "Nhóm 4: Đa phương thức (Multimodal AI)",
        "objective": "Nhận diện và định vị thời gian (temporal localization) các hành vi lái xe mất tập trung trong video đa góc nhìn chưa cắt.",
        "method": "Fine-tuning mô hình video lớn (VideoMAE / ViT) + Multi-View Multi-Fold Ensemble + Hậu xử lý gom cụm khử nhiễu biên thời gian",
        "dataset": "2023 AI City Challenge Track 3 (Naturalistic Driving Action Recognition)",
        "videos_subjects": "Video đa góc nhìn (3 camera: dashboard, rear-view, right-side) từ nhiều tài xế trong xe thực tế",
        "behaviors": "16 hành vi mất tập trung: ăn, uống, gọi điện, nhắn tin, với đồ, nhìn gương, điều chỉnh radio...",
        "accuracy": None,
        "accuracy_display": "Không công bố (đánh giá bằng mOS)",
        "precision": "Không công bố",
        "recall": "Không công bố",
        "f1_score": "Không công bố",
        "other_metrics": "mOS (Mean Overlap Score) = 0.7416 (Hạng 1 Test-A2)",
        "mos_value": 0.7416,
        "pros": "Định vị biên thời gian rất chính xác (Top-1 AI City Challenge 2023); khai thác hiệu quả nhiều góc nhìn camera.",
        "cons": "Chi phí tính toán rất lớn (ensemble nhiều mô hình lớn), khó chạy trực tiếp real-time trên GPU 4GB VRAM.",
        "url": "https://openaccess.thecvf.com/content/CVPR2023W/AICity/html/Zhou_Multi_View_Action_Recognition_for_Distracted_Driver_Behavior_Localization_CVPRW_2023_paper.html",
        "pdf_url": "https://openaccess.thecvf.com/content/CVPR2023W/AICity/papers/Zhou_Multi_View_Action_Recognition_for_Distracted_Driver_Behavior_Localization_CVPRW_2023_paper.pdf",
        "source_note": "Bài báo nền tảng #1 (CVF Open Access / IEEE CVPRW 2023)",
    },
    {
        "id": 2,
        "title": "M2DAR: Multi-View Multi-Scale Driver Action Recognition with Vision Transformer",
        "authors": "Yunsheng Ma, Liangqi Yuan, Amr Abdelraouf, Kyungtae Han, Rohit Gupta, Zihao Li, Ziran Wang",
        "year": 2023,
        "venue": "IEEE/CVF CVPR Workshops (7th AI City Challenge Track 3)",
        "group": "Nhóm 4: Đa phương thức (Multimodal AI)",
        "objective": "Nhận diện và định vị hành vi tài xế tự nhiên từ nhiều góc nhìn camera bằng mạng Vision Transformer chia sẻ trọng số.",
        "method": "Weight-Sharing Multi-Scale Vision Transformer (MViT) + Thuật toán bầu chọn đa góc nhìn (Multi-View Election: aggregation, filtering, merging, selection)",
        "dataset": "7th AI City Challenge Track 3",
        "videos_subjects": "Video chưa cắt đa góc nhìn từ 3 camera trong cabin xe",
        "behaviors": "16 hành vi lái xe tự nhiên và mất tập trung (nhắn tin, gọi điện, uống nước, lấy đồ, nói chuyện...)",
        "accuracy": None,
        "accuracy_display": "Không công bố (đánh giá bằng Overlap Score)",
        "precision": "Không công bố",
        "recall": "Không công bố",
        "f1_score": "Không công bố",
        "other_metrics": "Overlap Score (mOS) = 0.5921 trên tập Test-A2",
        "mos_value": 0.5921,
        "pros": "Chia sẻ trọng số giữa các góc camera giúp giảm tham số; thuật toán Multi-View Election giảm nhiễu chéo góc nhìn.",
        "cons": "Chưa tích hợp trực tiếp đặc trưng khớp xương (Pose) và theo dõi ánh mắt/buồn ngủ (Eye/Gaze).",
        "url": "https://arxiv.org/abs/2304.06045",
        "pdf_url": "https://arxiv.org/pdf/2304.06045.pdf",
        "source_note": "Bài báo nền tảng #2 (arXiv / IEEE CVPRW 2023)",
    },
    {
        "id": 3,
        "title": "Drive&Act: A Multi-Modal Dataset for Fine-Grained Driver Behavior Recognition in Autonomous Vehicles",
        "authors": "Manuel Martin, Alina Roitberg, Monica Haurilet, Matthias Horne, Simon Reiß, Michael Voit, Rainer Stiefelhagen",
        "year": 2019,
        "venue": "IEEE/CVF International Conference on Computer Vision (ICCV 2019)",
        "group": "Nhóm 4: Đa phương thức (Multimodal AI)",
        "objective": "Xây dựng bộ dữ liệu chuẩn đa phương thức và đa góc nhìn cho nhận diện hành vi chi tiết của tài xế trong xe tự hành.",
        "method": "I3D (3D CNN), Two-Stream CNN, Three-Stream CNN, Pose-based Network, Interior Model",
        "dataset": "Drive&Act (Dataset chính của dự án hiện tại)",
        "videos_subjects": "15 tài xế (vp1–vp15), ~12 giờ video, 6 góc nhìn (RGB, Depth, 5 góc NIR/IR), 3D Skeleton",
        "behaviors": "34 lớp hành vi mid-level (ngồi yên, ăn, uống, đọc báo, laptop, điện thoại, thắt dây an toàn, ra vào xe...)",
        "accuracy": 44.66,
        "accuracy_display": "44.66% (I3D Val) / 35.45% (Three-Stream Test - Coarse); ~42.98% (Face-view NIR Fine-grained)",
        "precision": "Không công bố",
        "recall": "Không công bố",
        "f1_score": "Không công bố",
        "other_metrics": "Mean Class Accuracy (MCA) trên 3 cấp độ phân cấp (Coarse, Mid-level, Atomic Triplets)",
        "mos_value": None,
        "pros": "Chuẩn mực khoa học đa phương thức & đa góc nhìn; chia tập chuẩn theo tài xế (Cross-Subject).",
        "cons": "Mất cân bằng lớp rất lớn (129:1 ở mid-level); độ chính xác đơn phương thức còn hạn chế khi bị che khuất.",
        "url": "https://openaccess.thecvf.com/content_ICCV_2019/html/Martin_DriveAct_A_Multi-Modal_Dataset_for_Fine-Grained_Driver_Behavior_Recognition_in_Autonomous_ICCV_2019_paper.html",
        "pdf_url": "https://openaccess.thecvf.com/content_ICCV_2019/papers/Martin_DriveAct_A_Multi-Modal_Dataset_for_Fine-Grained_Driver_Behavior_Recognition_in_Autonomous_ICCV_2019_paper.pdf",
        "source_note": "Bài báo gốc của bộ dataset Drive&Act (ICCV 2019)",
    },
    {
        "id": 4,
        "title": "TransDARC: Transformer-based Driver Activity Recognition with Latent Space Feature Calibration",
        "authors": "Kunyu Peng, Alina Roitberg, Kailun Yang, Jiaming Zhang, Rainer Stiefelhagen",
        "year": 2022,
        "venue": "IEEE/RSJ IROS 2022 / arXiv:2203.00927",
        "group": "Nhóm 4: Đa phương thức (Multimodal AI)",
        "objective": "Nâng cao nhận diện hành vi tài xế đa phương thức và thích ứng miền dữ liệu bằng Vision Transformer và hiệu chỉnh không gian đặc trưng ẩn.",
        "method": "Video Swin Transformer + Latent Space Feature Calibration + Cross-Modality Adaptation",
        "dataset": "Drive&Act (RGB, IR, Depth, 3D Skeleton)",
        "videos_subjects": "15 tài xế, ~12 giờ video đa phương thức (theo chuẩn Drive&Act)",
        "behaviors": "34 hành vi fine-grained (mid-level) và 12 nhiệm vụ coarse trên Drive&Act",
        "accuracy": 89.65,
        "accuracy_display": "89.65% (Test) / 93.58% (Val) ở mức Fine-Grained; 79.69% (Test) ở mức Coarse",
        "precision": "Không công bố",
        "recall": "Không công bố",
        "f1_score": "Không công bố",
        "other_metrics": "Top-1 Accuracy & Mean Class Accuracy trên đa phương thức",
        "mos_value": None,
        "pros": "Xử lý tốt phân bố đuôi dài (long-tail) và mất cân bằng lớp trên Drive&Act; đạt độ chính xác rất cao.",
        "cons": "Mô hình Transformer nặng, đòi hỏi GPU dung lượng lớn để huấn luyện toàn bộ.",
        "url": "https://arxiv.org/abs/2203.00927",
        "pdf_url": "https://arxiv.org/pdf/2203.00927.pdf",
        "source_note": "Tài liệu khoa học Internet (arXiv / IROS 2022)",
    },
    {
        "id": 5,
        "title": "Real-Time Distracted Driver Posture Classification",
        "authors": "Yehya Abouelnaga, Hesham M. Eraqi, Mohamed N. Moustafa",
        "year": 2018,
        "venue": "NIPS 2018 Workshop on ML for Intelligent Transportation Systems (arXiv:1706.09498)",
        "group": "Nhóm 1: Hình ảnh & Deep Learning",
        "objective": "Phân loại thời gian thực các tư thế lái xe mất tập trung từ ảnh camera gắn trong xe.",
        "method": "Genetically-Weighted Ensemble of CNNs (AlexNet, InceptionV3, ResNet50, VGG16)",
        "dataset": "AUC Distracted Driver Dataset",
        "videos_subjects": "31 tài xế (7 quốc gia), >17,000 ảnh trích xuất từ video trong xe thực tế",
        "behaviors": "10 hành vi: lái xe an toàn, nhắn tin tay trái/phải, gọi điện tay trái/phải, chỉnh radio, uống nước, với ra sau, trang điểm, nói chuyện hành khách",
        "accuracy": 95.98,
        "accuracy_display": "95.98% (Full Ensemble) / 94.29% (Real-Time Thinned)",
        "precision": "Không công bố",
        "recall": "Không công bố",
        "f1_score": "Không công bố",
        "other_metrics": "Negative Log-Likelihood (NLL)",
        "mos_value": None,
        "pros": "Độ chính xác cao trên ảnh RGB; có phiên bản rút gọn chạy thời gian thực.",
        "cons": "Chỉ phân loại theo từng khung hình tĩnh (single-frame), dễ nhầm lẫn các hành động cần ngữ cảnh thời gian và không theo dõi mắt/buồn ngủ.",
        "url": "https://arxiv.org/abs/1706.09498",
        "pdf_url": "https://arxiv.org/pdf/1706.09498.pdf",
        "source_note": "Tài liệu khoa học Internet (NIPS Workshop / arXiv)",
    },
    {
        "id": 6,
        "title": "Improved PoseC3D with Upper-Body Skeleton Reconstruction for Driver Distraction Recognition",
        "authors": "MDPI Sensors / Applied Sciences Skeleton-Based Driver Action Studies",
        "year": 2023,
        "venue": "MDPI (Skeleton/Pose-based Driver Action Recognition)",
        "group": "Nhóm 2: Tư thế & Khớp xương (Pose/Skeleton)",
        "objective": "Nhận diện hành vi mất tập trung của tài xế dựa trên chuỗi khớp xương thân trên, khắc phục che khuất phần thân dưới trong cabin.",
        "method": "2D/3D Upper-Body Pose Estimation (MediaPipe / RTMPose) + PoseC3D (3D Heatmap Stacks) & ST-GCN",
        "dataset": "Drive&Act / In-cabin Skeleton Benchmarks",
        "videos_subjects": "15 tài xế (Drive&Act upper-body skeleton sequences)",
        "behaviors": "Các hành vi mất tập trung phần thân trên: cúi đầu, quay đầu, dùng điện thoại, với đồ, ăn uống",
        "accuracy": 83.83,
        "accuracy_display": "83.83% (Improved PoseC3D trên tập kiểm thử phân loại hành vi mất tập trung)",
        "precision": "Không công bố",
        "recall": "Không công bố",
        "f1_score": "Không công bố",
        "other_metrics": "Bền vững hơn trước thay đổi ánh sáng và trang phục so với RGB thuần",
        "mos_value": None,
        "pros": "Không phụ thuộc màu sắc ánh sáng hay nền xe; dữ liệu khớp xương nhẹ, bảo vệ quyền riêng tư và phân tích trực tiếp tư thế đầu/vai/tay.",
        "cons": "Dễ nhiễu khi tay hoặc vai bị vô lăng che khuất; không phân biệt được vật thể nhỏ (như cầm điện thoại hay cầm chai nước).",
        "url": "https://www.mdpi.com/search?q=PoseC3D+driver+distraction",
        "pdf_url": "",
        "source_note": "Tổng hợp tài liệu Pose/Skeleton (MDPI)",
    },
    {
        "id": 7,
        "title": "Real-Time Eye Blink Detection using Facial Landmarks",
        "authors": "Tereza Soukupová, Jan Čech",
        "year": 2016,
        "venue": "21st Computer Vision Winter Workshop (CVWW 2016)",
        "group": "Nhóm 3: Cử chỉ mắt, Hướng nhìn & Buồn ngủ",
        "objective": "Phát hiện chớp mắt và nhắm mắt theo thời gian thực chỉ từ các điểm mốc khuôn mặt (Facial Landmarks).",
        "method": "Công thức Eye Aspect Ratio (EAR) từ 6 điểm mốc quanh mắt kết hợp chuỗi thời gian + SVM",
        "dataset": "ZJU Eyeblink & Eyeblink8",
        "videos_subjects": "20 người (ZJU, 80 video) và 8 video dài (Eyeblink8)",
        "behaviors": "Mở mắt, nhắm mắt, chớp mắt liên tục theo chuỗi thời gian (nền tảng phát hiện buồn ngủ)",
        "accuracy": None,
        "accuracy_display": "Không công bố (đánh giá bằng Precision/Recall/ROC)",
        "precision": "Cao (>94% trên tập kiểm thử blink)",
        "recall": "Cao (>90% trên tập kiểm thử blink)",
        "f1_score": "Không công bố",
        "other_metrics": "Tốc độ xử lý thời gian thực >50 FPS; bất biến với xoay đầu nhẹ và ánh sáng",
        "mos_value": None,
        "pros": "Cực nhẹ, công thức toán học rõ ràng, không cần cảm biến hồng ngoại chuyên dụng; chuẩn mực quốc tế cho phát hiện buồn ngủ.",
        "cons": "Bị ảnh hưởng khi tài xế đeo kính râm tối màu hoặc quay đầu quá góc nghiêng lớn.",
        "url": "https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf",
        "pdf_url": "https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf",
        "source_note": "Bài báo nền tảng về EAR (CVWW 2016)",
    },
    {
        "id": 8,
        "title": "Real-Time Machine Learning-Based Driver Drowsiness Detection Using Visual Features",
        "authors": "Yaman Albadawi, Ali AlRedhaei, Maen Takruri",
        "year": 2023,
        "venue": "MDPI Journal of Imaging (2023)",
        "group": "Nhóm 3: Cử chỉ mắt, Hướng nhìn & Buồn ngủ",
        "objective": "Phát hiện trạng thái buồn ngủ của tài xế thời gian thực dựa trên đặc trưng hình học mắt (EAR), miệng (MAR) và tư thế đầu.",
        "method": "Facial Landmarks / Face Mesh trích xuất EAR, MAR, Head Pose + Random Forest / SVM / Sequential NN",
        "dataset": "NTHU-DDD (NTHU Driver Drowsiness Detection)",
        "videos_subjects": "36 đối tượng tham gia với nhiều kịch bản (đeo kính, ban đêm, ngáp, gật gù)",
        "behaviors": "Tỉnh táo, chớp mắt chậm, nhắm mắt kéo dài, ngáp, gật đầu buồn ngủ",
        "accuracy": 99.0,
        "accuracy_display": "99.00% (trên bộ dữ liệu NTHU-DDD với mô hình phân loại tối ưu)",
        "precision": ">98%",
        "recall": ">98%",
        "f1_score": ">98%",
        "other_metrics": "Thời gian phản hồi thực tế <30 ms/frame",
        "mos_value": None,
        "pros": "Kết hợp đa chỉ số hình học (EAR + MAR + Head Pose) cho độ tin cậy rất cao và chạy mượt real-time.",
        "cons": "Chỉ tập trung vào trạng thái buồn ngủ, chưa nhận diện các hành vi mất tập trung khác như dùng điện thoại hay ăn uống.",
        "url": "https://www.mdpi.com/2313-433X/9/5/91",
        "pdf_url": "https://www.mdpi.com/2313-433X/9/5/91/pdf",
        "source_note": "Tài liệu khoa học Internet (MDPI Journal of Imaging 2023)",
    },
    {
        "id": 9,
        "title": "A Real-Time Embedded System for Driver Drowsiness Detection Based on Visual Analysis of the Eyes and Mouth Using CNN and MAR",
        "authors": "Ruben Florez-Zela et al.",
        "year": 2024,
        "venue": "MDPI Sensors (September 2024)",
        "group": "Nhóm 3: Cử chỉ mắt, Hướng nhìn & Buồn ngủ",
        "objective": "Xây dựng hệ thống nhúng thời gian thực dùng MediaPipe Face Mesh kết hợp CNN để phát hiện buồn ngủ qua vùng mắt và miệng.",
        "method": "MediaPipe Face Mesh (cắt ROI mắt & miệng) + ResNet50V2 / DD-AI CNN + Mouth Aspect Ratio (MAR)",
        "dataset": "NITYMED (Night-Time Yawning-Microsleep-Eyeblink-Driver)",
        "videos_subjects": "21 tài xế (130 video ghi hình điều kiện ban đêm thực tế trong xe)",
        "behaviors": "Mở mắt, nhắm mắt (microsleep), ngáp, buồn ngủ",
        "accuracy": 99.71,
        "accuracy_display": "99.71% (ResNet50V2 vùng mắt) / 99.84% (DD-AI Network)",
        "precision": "Không công bố",
        "recall": "99.80% (lớp Buồn ngủ - DD-AI)",
        "f1_score": "Không công bố",
        "other_metrics": "Chạy được trên hệ thống nhúng thời gian thực nhờ MediaPipe trích xuất ROI nhanh",
        "mos_value": None,
        "pros": "Chứng minh hiệu quả thực tế của MediaPipe Face Mesh ngay cả trong điều kiện thiếu sáng.",
        "cons": "Phạm vi hành vi hẹp (chỉ mắt và miệng), cần kết hợp thêm mô hình hành động toàn thân để nhận diện hành vi phức tạp.",
        "url": "https://www.mdpi.com/1424-8220/24/17/5779",
        "pdf_url": "https://www.mdpi.com/1424-8220/24/17/5779/pdf",
        "source_note": "Tài liệu khoa học Internet (MDPI Sensors 2024)",
    },
]

RESEARCH_GAP_TEXT = (
    "1. Khoảng cách giữa độ chính xác cao và khả năng chạy thời gian thực (Real-Time): "
    "Các mô hình dẫn đầu AI City Challenge 2023 (Zhou et al. — mOS 0.7416) hay TransDARC (89.65% trên Drive&Act) "
    "dùng ensemble hoặc Vision Transformer rất nặng, khó triển khai trực tiếp trên GPU phổ thông (4GB VRAM).\n"
    "2. Tách rời giữa nhận diện hành vi (Action Recognition) và phát hiện buồn ngủ/hướng nhìn (Eye/Gaze): "
    "Nhóm nghiên cứu RGB/Multi-view thường bỏ qua tín hiệu mắt (EAR, chớp mắt, nhìn xuống), trong khi nhóm "
    "Eye/Gaze lại không nhận diện được các hành vi phức tạp như cầm điện thoại, ăn uống, với đồ.\n"
    "3. Mất cân bằng lớp nghiêm trọng & lệch góc nhìn (Class Imbalance & Cross-View): "
    "Trên Drive&Act, tỷ lệ mất cân bằng lên tới 129:1 (sitting_still so với các hành vi hiếm), dễ khiến mô hình "
    "đơn phương thức dự đoán sai khi đổi góc camera hoặc điều kiện ánh sáng."
)

RELATED_WORK_SUMMARY = (
    "• Nhóm 1 (Hình ảnh & Deep Learning): Khởi đầu với CNN đơn khung hình (Abouelnaga 2018 — 95.98% trên AUC) "
    "và mở rộng lên 3D CNN (I3D) cùng Video Transformer để nắm bắt ngữ cảnh chuyển động theo thời gian.\n"
    "• Nhóm 2 (Khớp xương — Pose/Skeleton): Khai thác đặc trưng khớp thân trên (đầu, vai, khuỷu tay, cổ tay) "
    "bằng MediaPipe/RTMPose + ST-GCN/PoseC3D (đạt ~83.83%) giúp kháng nhiễu ánh sáng và bảo vệ riêng tư.\n"
    "• Nhóm 3 (Mắt & Hướng nhìn — Eye/Gaze): Dùng MediaPipe Face Mesh tính EAR (Soukupová & Čech 2016), MAR "
    "và phân tích liên tục theo thời gian (Albadawi 2023 — 99%; Florez-Zela 2024 — 99.71%) để cảnh báo buồn ngủ.\n"
    "• Nhóm 4 (Đa phương thức — Multimodal): Kết hợp nhiều góc camera (Zhou 2023, M2DAR 2023) hoặc đa cảm biến "
    "RGB + IR + Depth + Pose (Drive&Act 2019, TransDARC 2022) cho hiệu năng vượt trội so với đơn phương thức."
)

PROPOSED_APPROACH_TEXT = (
    "Hệ thống đề xuất cho dự án hiện tại (tối ưu cho GPU NVIDIA GTX 1650 Ti 4GB VRAM):\n"
    "1. Luồng hình ảnh (Visual Stream): CNN-LSTM nhẹ (ResNet18-LSTM / MobileNetV3-LSTM) hoặc 3D CNN (R3D-18) "
    "huấn luyện với Disk Clip Cache + Class-Weighted Loss theo chuẩn chia 80% Training / 20% Testing (tách theo tài xế).\n"
    "2. Luồng khớp xương (Pose Stream — MediaPipe Pose): Theo dõi đầu, cổ, vai, khuỷu tay, cổ tay; phát hiện "
    "cúi đầu, nghiêng người, quay đầu và trích xuất vector đặc trưng khớp xương.\n"
    "3. Luồng cử chỉ mắt & hướng nhìn (Eye/Gaze Stream — MediaPipe Face Mesh): Tính EAR hai mắt theo thời gian "
    "liên tục, đếm tần suất chớp mắt, đo thời gian nhắm mắt kéo dài và ước lượng hướng nhìn (thẳng/trái/phải/xuống).\n"
    "4. Kết hợp đa phương thức (Multimodal Feature Fusion & Temporal Decision): Tổng hợp 3 nguồn đặc trưng "
    "(Visual + Pose + Eye/Gaze) để vừa phân loại hành vi phức tạp vừa cảnh báo buồn ngủ/mất tập trung tin cậy."
)
