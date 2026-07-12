# -*- coding: utf-8 -*-
"""
DPL302m - KỊCH BẢN HUẤN LUYỆN LẠI (FINE-TUNE) YOLO TRÊN DỮ LIỆU BIỂN BÁO VIỆT NAM
=============================================================================
Kịch bản này hỗ trợ bạn tải xuống và huấn luyện Transfer Learning (học chuyển giao)
mô hình YOLOv11/YOLOv10 từ checkpoint có sẵn lên tập dữ liệu giao thông Việt Nam công khai.

HƯỚNG DẪN CHUẨN BỊ DỮ LIỆU CÔNG KHAI (CHỈ TỐN 2 PHÚT):
---------------------------------------------------
1. Truy cập: https://universe.roboflow.com/dao-van-toan/viet-nam-traffic-signs-computer-vision-dataset
2. Bấm nút "Download Dataset" ở góc trên bên phải.
3. Chọn Format: "YOLOv8" (định dạng này hoàn toàn tương thích với YOLOv10 và YOLOv11).
4. Chọn "show download code" -> Copy đoạn code Python tải xuống. Nó sẽ có dạng:
   from roboflow import Roboflow
   rf = Roboflow(api_key="YOUR_API_KEY")
   project = rf.workspace("...").project("...")
   dataset = project.version(X).download("yolov8")

5. Dán đoạn mã đó vào phần cấu hình bên dưới và chạy file script này!
"""

import os
import shutil
import zipfile
from ultralytics import YOLO

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN HỆ THỐNG
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load .env file manually (dependency-free)
ENV_PATH = os.path.join(BASE_DIR, ".env")
if os.path.exists(ENV_PATH):
    with open(ENV_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                parts = line.strip().split("=", 1)
                if len(parts) == 2:
                    os.environ[parts[0].strip()] = parts[1].strip().strip('"').strip("'")

# Pretrained weight configuration (read env first, fallback to relative path, then absolute fallback)
env_pretrained_path = os.environ.get("YOLO_V11N_PATH")
if env_pretrained_path:
    # Check relative
    abs_pretrained_path = os.path.abspath(os.path.join(BASE_DIR, env_pretrained_path)) if not os.path.isabs(env_pretrained_path) else env_pretrained_path
else:
    abs_pretrained_path = os.path.abspath(os.path.join(BASE_DIR, "data/checkpoint/checkpoint_yolo/best_yolov11n.pt"))

if os.path.exists(abs_pretrained_path):
    PRETRAINED_WEIGHTS = abs_pretrained_path
else:
    fallback_path = r"D:\Project\Dự án Project\Dự án kì 5\DPL302m_Project_Main\data\R3_pipeline_main\train_yolov8_v10_v11\checkpoint_yolo\best_yolov11n.pt"
    if os.path.exists(fallback_path):
        PRETRAINED_WEIGHTS = fallback_path
    else:
        PRETRAINED_WEIGHTS = abs_pretrained_path  # Default rel path, might download yolov11n.pt as fallback in train function

# Nơi lưu trữ tập dữ liệu tải về
DATASET_DIR = os.path.join(BASE_DIR, "vietnam_dataset", "Vietnam Traffic Sign.yolov11")

def download_dataset_using_roboflow():
    """
    Hãy điền thông tin API Key và project Roboflow của bạn vào đây nếu muốn tải tự động.
    Nếu bạn tải thủ công tệp .zip từ web, hãy giải nén vào thư mục 'vietnam_dataset' kế bên file này.
    """
    print("[INFO] Bắt đầu thiết lập tải dữ liệu...")
    # Kiểm tra xem thư mục dataset đã tồn tại và có ảnh chưa
    if os.path.exists(DATASET_DIR) and len(os.listdir(DATASET_DIR)) > 0:
        print(f"[INFO] Thư mục dữ liệu '{DATASET_DIR}' đã tồn tại. Bỏ qua bước tải xuống.")
        return True
        
    try:
        import roboflow
    except ImportError:
        print("[INFO] Thư viện roboflow chưa cài đặt. Đang cài đặt tự động...")
        import subprocess
        subprocess.check_call(["pip", "install", "roboflow"])
        import roboflow

    # Read from environment variables (fallback to the previous public key if not configured)
    ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "unQ5X3w6JrWMK2Qfcrdx") 
    
    if ROBOFLOW_API_KEY == "YOUR_ROBOFLOW_API_KEY_HERE" or ROBOFLOW_API_KEY == "":
        print("\n" + "="*80)
        print("⚠️ CẢNH BÁO: BẠN CHƯA ĐIỀN ROBOFLOW API KEY.")
        print("Vui lòng đăng nhập Roboflow Universe, copy API Key dán vào biến 'ROBOFLOW_API_KEY' trong file này.")
        print("Hoặc tải thủ công file ZIP của bộ dữ liệu về, giải nén trực tiếp vào thư mục sau:")
        print(f"👉 {DATASET_DIR}")
        print("="*80 + "\n")
        return False
        
    try:
        from roboflow import Roboflow
        rf = Roboflow(api_key=ROBOFLOW_API_KEY)
        # Tải project 'viet-nam-traffic-signs-computer-vision-dataset' phiên bản 1
        project = rf.workspace("dao-van-toan").project("viet-nam-traffic-signs-computer-vision-dataset")
        dataset = project.version(1).download("yolov8", location=DATASET_DIR)
        print(f"[SUCCESS] Tải dữ liệu thành công về: {DATASET_DIR}")
        return True
    except Exception as e:
        print(f"[ERROR] Lỗi khi tải dữ liệu từ Roboflow: {e}")
        return False

def run_fine_tune(epochs=30, batch_size=8, imgsz=640):
    """
    Tiến hành chạy huấn luyện Transfer Learning (Fine-tune).
    """
    # 1. Kiểm tra tập dữ liệu
    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    if not os.path.exists(yaml_path):
        print(f"[ERROR] Không tìm thấy tệp data.yaml tại {yaml_path}.")
        print("Vui lòng tải hoặc giải nén đúng định dạng YOLOv8/YOLOv11 vào thư mục 'vietnam_dataset'.")
        return
        
    # 2. Khởi tạo mô hình YOLOv11 từ pretrained weights gốc để thừa hưởng khả năng detect cạnh/biển báo
    print(f"[INFO] Khởi tạo mô hình YOLO từ pretrained weights: {PRETRAINED_WEIGHTS}")
    if not os.path.exists(PRETRAINED_WEIGHTS):
        print(f"[WARNING] Không tìm thấy checkpoint pretrained {PRETRAINED_WEIGHTS}.")
        print("Hệ thống sẽ tải trọng số mặc định yolov11n.pt từ internet để train.")
        model = YOLO("yolov11n.pt")
    else:
        model = YOLO(PRETRAINED_WEIGHTS)
        
    # 3. Chạy huấn luyện (Fine-tune)
    # Tự động chọn GPU nếu máy của bạn có CUDA hỗ trợ, nếu không sẽ chạy trên CPU
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Bắt đầu huấn luyện mô hình trên thiết bị: {device.upper()} | Số epochs: {epochs}")
    
    try:
        model.train(
            data=yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            workers=2,
            project=os.path.join(BASE_DIR, "runs_vietnam"),
            name="yolov11_vietnam_finetuned"
        )
        print("\n" + "="*80)
        print("[SUCCESS] HUẤN LUYỆN HOÀN THÀNH THÀNH CÔNG!")
        print(f"Checkpoint tốt nhất được lưu tại: {os.path.join(BASE_DIR, 'runs_vietnam', 'yolov11_vietnam_finetuned', 'weights', 'best.pt')}")
        print("Bạn có thể copy file best.pt này dán đè vào thư mục app để chạy nhận diện biển Việt Nam.")
        print("="*80)
    except Exception as e:
        print(f"[ERROR] Quá trình huấn luyện bị lỗi: {e}")

if __name__ == "__main__":
    # Bước 1: Thử tải dữ liệu tự động (nếu có API Key)
    # Nếu bạn đã tải thủ công file zip giải nén vào thư mục 'vietnam_dataset' rồi, hàm này sẽ tự động bỏ qua.
    downloaded = download_dataset_using_roboflow()
    
    # Bước 2: Huấn luyện
    # Tùy chỉnh số epochs (ví dụ: 20-30 epochs để hội tụ nhanh vì học chuyển giao rất lẹ)
    run_fine_tune(epochs=30, batch_size=8, imgsz=640)
