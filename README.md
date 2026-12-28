# Driver Behavior Recognition System

Ứng dụng Windows Desktop (PyQt5 + PyTorch + OpenCV) phục vụ đề tài nghiên cứu khoa học:

**Nhận diện hành vi tài xế từ dữ liệu đa phương thức và đa góc nhìn**  
*(Identifying Driving Behavior Using Various Types of Sensors and Camera Angles)*

## Cấu trúc dự án

```text
Driver_Behavior_Recognition/
├── app/            # Giao diện PyQt5 (Tổng quan, Video, Webcam, Mô hình, Huấn luyện, Đánh giá, Lịch sử)
├── src/            # Xử lý dữ liệu, mô hình AI, huấn luyện, dự đoán, webcam, đánh giá
├── models/         # Lưu cấu hình / mô hình xuất bản
├── checkpoints/    # Trọng số huấn luyện (.pt / .pth)
├── results/        # Báo cáo khảo sát dataset, lịch sử huấn luyện, kết quả đánh giá
├── exports/        # Video xuất ra, ảnh chụp webcam, báo cáo CSV
├── assets/         # Tài nguyên giao diện
├── logs/           # Nhật ký hoạt động & lỗi
├── config.yaml     # Cấu hình hệ thống
├── requirements.txt
├── main.py         # Điểm khởi chạy ứng dụng
└── run.bat         # File chạy nhanh trên Windows
```

## Cài đặt & Khởi chạy trên Windows (PowerShell)

```powershell
cd "d:\thi giac may tinh\Driver_Behavior_Recognition"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python main.py
```

Hoặc nhấp đúp vào file `run.bat`.
