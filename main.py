import os
import time
import uuid
import json
import asyncio
import base64
import cv2
import numpy as np
import torch
import shutil
import threading
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from PIL import Image

# Initialize directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
TEMP_DIR = os.path.join(STATIC_DIR, "temp")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# Load .env file manually (dependency-free)
ENV_PATH = os.path.join(BASE_DIR, ".env")
if os.path.exists(ENV_PATH):
    with open(ENV_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                parts = line.strip().split("=", 1)
                if len(parts) == 2:
                    os.environ[parts[0].strip()] = parts[1].strip().strip('"').strip("'")

# Background thread to clean up stale files in static/temp
def cleanup_stale_temp_files():
    while True:
        try:
            now = time.time()
            if os.path.exists(TEMP_DIR):
                for filename in os.listdir(TEMP_DIR):
                    file_path = os.path.join(TEMP_DIR, filename)
                    # Delete files older than 10 minutes (600 seconds)
                    if os.path.isfile(file_path) and (now - os.path.getmtime(file_path)) > 600:
                        try:
                            os.remove(file_path)
                            print(f"[SYSTEM] Cleaned up stale temp file: {file_path}")
                        except Exception:
                            pass
        except Exception as e:
            print(f"[ERROR] Temp file cleanup background thread error: {e}")
        time.sleep(300)  # Run every 5 minutes

# Start the background thread
cleanup_thread = threading.Thread(target=cleanup_stale_temp_files, daemon=True)
cleanup_thread.start()

app = FastAPI(title="MTSD YOLOv11 SAHI Florence-2 Web App")

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Jinja2 templates
templates = Jinja2Templates(directory=TEMPLATES_DIR)

def resolve_model_path(env_var: str, default_rel_path: str, fallback_abs_path: str) -> str:
    """Helper to find model checkpoint at env var path, relative path, or absolute fallback."""
    # 1. Check environment variable path
    path = os.environ.get(env_var)
    if path:
        abs_path = os.path.abspath(os.path.join(BASE_DIR, path)) if not os.path.isabs(path) else path
        if os.path.exists(abs_path):
            return abs_path
    
    # 2. Check default relative path
    abs_default_rel = os.path.abspath(os.path.join(BASE_DIR, default_rel_path))
    if os.path.exists(abs_default_rel):
        return abs_default_rel
        
    # 3. Check fallback absolute path
    if os.path.exists(fallback_abs_path):
        return fallback_abs_path
        
    # 4. Fall back to relative path (it might be downloaded automatically or fail gracefully)
    return abs_default_rel

# Configuration & Model Paths
YOLO_PATHS = {
    "yolov11n": resolve_model_path(
        "YOLO_V11N_PATH", 
        "data/checkpoint/checkpoint_yolo/best_yolov11n.pt", 
        r"D:\Project\Dự án Project\Dự án kì 5\DPL302m_Project_Main\data\R3_pipeline_main\train_yolov8_v10_v11\checkpoint_yolo\best_yolov11n.pt"
    ),
    "yolov10s": resolve_model_path(
        "YOLO_V10S_PATH", 
        "data/checkpoint/checkpoint_yolo/best_yolov10s.pt", 
        r"D:\Project\Dự án Project\Dự án kì 5\DPL302m_Project_Main\data\R3_pipeline_main\train_yolov8_v10_v11\checkpoint_yolo\best_yolov10s.pt"
    ),
    "yolov8n": resolve_model_path(
        "YOLO_V8N_PATH", 
        "data/checkpoint/checkpoint_yolo/best_yolov8n.pt", 
        r"D:\Project\Dự án Project\Dự án kì 5\DPL302m_Project_Main\data\R3_pipeline_main\train_yolov8_v10_v11\checkpoint_yolo\best_yolov8n.pt"
    ),
    "yolov11n_vietnam": resolve_model_path(
        "YOLO_V11N_VIETNAM_PATH", 
        "vietnam_finetune/best_finetunevn.onnx", 
        r"D:\Project\Dự án Project\Dự án kì 5\DPL302m_Project_Main\data\R3_pipeline_main\vietnam_finetune\best_finetunevn.onnx"
    )
}
FLORENCE_MODEL_PATH = "microsoft/Florence-2-base"  # Configurable target path

# Vietnam Traffic Sign class names mapping (56 classes)
VIETNAM_SIGN_NAMES = {
    'DP-135': 'Hết tất cả các lệnh cấm',
    'P-102': 'Cấm đi ngược chiều',
    'P-103a': 'Cấm ô tô',
    'P-103b': 'Cấm ô tô rẽ trái',
    'P-103c': 'Cấm ô tô rẽ phải',
    'P-104': 'Cấm mô tô',
    'P-106a': 'Cấm xe tải',
    'P-106b': 'Cấm xe tải trên N tấn',
    'P-107a': 'Cấm xe khách và xe tải',
    'P-112': 'Cấm người đi bộ',
    'P-115': 'Hạn chế tải trọng toàn bộ xe',
    'P-117': 'Cấm xe máy kéo',
    'P-123a': 'Cấm rẽ trái',
    'P-123b': 'Cấm rẽ phải',
    'P-124a': 'Cấm quay đầu xe',
    'P-124b': 'Cấm quay đầu bên trái',
    'P-124c': 'Cấm quay đầu bên phải',
    'P-127': 'Hạn chế tốc độ tối đa',
    'P-128': 'Cấm bóp còi',
    'P-130': 'Cấm dừng và đỗ xe',
    'P-131a': 'Cấm đỗ xe',
    'P-137': 'Cấm rẽ trái và quay đầu xe',
    'P-245a': 'Biển báo đi chậm',
    'R-301c': 'Các xe chỉ được rẽ trái',
    'R-301d': 'Các xe chỉ được rẽ phải',
    'R-301e': 'Các xe chỉ được rẽ trái',
    'R-302a': 'Đi vòng sang phải',
    'R-302b': 'Đi vòng sang trái',
    'R-303': 'Nơi giao nhau chạy theo vòng xuyến',
    'R-407a': 'Đường một chiều',
    'R-409': 'Chỗ quay xe',
    'R-425': 'Bệnh viện',
    'R-434': 'Trạm xăng dầu',
    'S-509a': 'Biển phụ chiều cao an toàn',
    'W-201a': 'Chỗ ngoặt nguy hiểm bên trái',
    'W-201b': 'Chỗ ngoặt nguy hiểm bên phải',
    'W-202a': 'Nhiều chỗ ngoặt liên tiếp bên trái',
    'W-202b': 'Nhiều chỗ ngoặt liên tiếp bên phải',
    'W-203b': 'Đường bị thu hẹp bên trái',
    'W-203c': 'Đường bị thu hẹp bên phải',
    'W-205a': 'Đường giao nhau cùng cấp',
    'W-205b': 'Giao nhau ngã ba cùng cấp (nhánh phải)',
    'W-205d': 'Giao nhau ngã ba cùng cấp (chữ T)',
    'W-207a': 'Giao nhau với đường không ưu tiên (hai bên)',
    'W-207b': 'Giao nhau với đường không ưu tiên (bên phải)',
    'W-207c': 'Giao nhau với đường không ưu tiên (bên trái)',
    'W-208': 'Giao nhau có tín hiệu đèn',
    'W-209': 'Nơi người đi bộ sang ngang',
    'W-210': 'Vực sâu phía trước',
    'W-219': 'Dốc xuống nguy hiểm',
    'W-224': 'Đường trơn',
    'W-225': 'Đá lở',
    'W-227': 'Công trường',
    'W-233': 'Nguy hiểm khác',
    'W-235': 'Trẻ em',
    'W-245a': 'Đoạn đường hay xảy ra tai nạn'
}

# Vietnam sign category mapping
VIETNAM_SIGN_CATEGORIES = {
    'P': 'Biển báo cấm',
    'W': 'Biển cảnh báo nguy hiểm',
    'R': 'Biển hiệu lệnh',
    'S': 'Biển chỉ dẫn',
    'DP': 'Biển phụ'
}

# Global variables for models
loaded_yolo_models = {}
sahi_models_cache = {}
florence_model = None
florence_processor = None
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[SYSTEM] Hardware acceleration device selected: {device.upper()}")

# Status flags for runtime modes
florence_loaded = False

# Video stream storage (task_id -> file_path)
stream_video_files = {}

from ultralytics import YOLO

def get_yolo_model(model_name: str = "yolov11n"):
    global loaded_yolo_models
    if model_name not in YOLO_PATHS:
        model_name = "yolov11n"
    
    if model_name not in loaded_yolo_models:
        path = YOLO_PATHS[model_name]
        if os.path.exists(path):
            print(f"[SYSTEM] Loading local YOLO model '{model_name}' from: {path}")
            loaded_yolo_models[model_name] = YOLO(path)
            print(f"[SYSTEM] YOLO model '{model_name}' loaded successfully.")
        else:
            print(f"[WARNING] YOLO model file not found at: {path}")
            # Fallback to any available model
            for k, p in YOLO_PATHS.items():
                if os.path.exists(p):
                    return get_yolo_model(k)
            return None
    return loaded_yolo_models[model_name]

# Pre-load default yolov11n model
try:
    get_yolo_model("yolov11n")
except Exception as e:
    print(f"[ERROR] Failed to load default YOLO model: {e}")

# Try loading Florence-2 OCR Model
try:
    # 1. Đăng ký Finder & Loader tùy chỉnh trong sys.meta_path để vượt qua kiểm tra import flash_attn hoàn toàn trong bộ nhớ (không tạo file/thư mục rác)
    import sys
    from importlib.machinery import ModuleSpec
    from types import ModuleType

    class DummyLoader:
        def create_module(self, spec):
            return ModuleType(spec.name)
        def exec_module(self, module):
            pass

    if not any(f.__class__.__name__ == 'FlashAttnFinder' for f in sys.meta_path):
        sys.meta_path.insert(0, type('FlashAttnFinder', (), {
            'find_spec': lambda self, name, path, target=None: ModuleSpec(name, DummyLoader()) if name == 'flash_attn' else None
        })())

    # 2. Vá tương thích thuộc tính _supports_sdpa của transformers mới
    import transformers
    from transformers import AutoModelForCausalLM, AutoProcessor
    import einops  # Required for Florence-2

    if hasattr(transformers.modeling_utils, "PreTrainedModel"):
        transformers.modeling_utils.PreTrainedModel._supports_sdpa = False

    print(f"[SYSTEM] Loading Florence-2 model from: {FLORENCE_MODEL_PATH} (device: {device})...")
    florence_model = AutoModelForCausalLM.from_pretrained(FLORENCE_MODEL_PATH, trust_remote_code=True).to(device).eval()
    florence_processor = AutoProcessor.from_pretrained(FLORENCE_MODEL_PATH, trust_remote_code=True)
    florence_loaded = True
    print("[SYSTEM] Florence-2 OCR model loaded successfully.")
except Exception as e:
    print(f"[WARNING] Could not load Florence-2 model from '{FLORENCE_MODEL_PATH}': {e}. Running in demo/mock mode for OCR.")

# Try loading SAHI
sahi_available = False
try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    sahi_available = True
    print("[SYSTEM] SAHI library imported successfully.")
except Exception as e:
    print(f"[WARNING] SAHI library import failed: {e}. SAHI will be bypassed or mocked.")

def get_mock_ocr_text(class_name: str) -> str:
    """Fallback generator for OCR text depending on class label."""
    lower_name = class_name.lower()
    if "50" in lower_name or "limit" in lower_name:
        return "50"
    elif "stop" in lower_name:
        return "STOP"
    elif "parking" in lower_name or "p" in lower_name:
        return "P"
    elif "yield" in lower_name:
        return "YIELD"
    return "TRAFFIC SIGN"

def run_florence_ocr(crop_img, task_prompt: str = "<OCR>") -> str:
    """Run Florence-2 OCR or VLM description on cropped image slice."""
    if not florence_loaded or florence_model is None or florence_processor is None:
        return ""
    try:
        # Convert OpenCV BGR to PIL RGB Image
        if isinstance(crop_img, np.ndarray):
            crop_pil = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
        else:
            crop_pil = crop_img
            
        inputs = florence_processor(text=task_prompt, images=crop_pil, return_tensors="pt")
        
        input_ids = inputs["input_ids"].to(device)
        pixel_values = inputs["pixel_values"].to(device)
        
        with torch.no_grad():
            generated_ids = florence_model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_new_tokens=64,
                num_beams=3
            )
            
        generated_text = florence_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return generated_text.strip()
    except Exception as e:
        print(f"[ERROR] Florence-2 OCR prediction failed: {e}")
        return ""

def mock_detection(img_shape) -> list:
    """Simulates realistic traffic sign bounding boxes for demo purposes."""
    h, w = img_shape[:2]
    return [
        {
            "bbox": [int(w * 0.15), int(h * 0.25), int(w * 0.35), int(h * 0.45)],
            "confidence": 0.94,
            "class_name": "Speed Limit 50",
            "class_name_vi": "Hạn chế tốc độ 50km/h",
            "ocr_text": "50"
        },
        {
            "bbox": [int(w * 0.65), int(h * 0.15), int(w * 0.82), int(h * 0.38)],
            "confidence": 0.89,
            "class_name": "Stop Sign",
            "class_name_vi": "Dừng lại",
            "ocr_text": "STOP"
        }
    ]

def predict_standard(img, conf_threshold: float, model_name: str = "yolov11n", track: bool = False) -> list:
    """Run standard YOLO prediction or tracking on an image/frame."""
    model = get_yolo_model(model_name)
    if model is None:
        return mock_detection(img.shape)
        
    try:
        if track:
            # Persistent tracking across video stream frames
            results = model.track(img, conf=conf_threshold, persist=True, verbose=False)
        else:
            results = model(img, conf=conf_threshold, verbose=False)
            
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                class_name = model.names[cls]
                # Add Vietnamese name if available
                class_name_vi = VIETNAM_SIGN_NAMES.get(class_name, class_name)
                
                # Extract track_id if available
                track_id = int(box.id[0].cpu().numpy()) if box.id is not None else None
                
                detections.append({
                    "bbox": [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])],
                    "confidence": conf,
                    "class_name": class_name,
                    "class_name_vi": class_name_vi,
                    "track_id": track_id,
                    "ocr_text": None
                })
        return detections
    except Exception as e:
        print(f"[ERROR] YOLO standard inference failed for {model_name}: {e}")
        return mock_detection(img.shape)

def predict_sahi_mode(img_path_or_numpy, conf_threshold: float, overlap_ratio: float, model_name: str = "yolov11n") -> list:
    """Run SAHI sliced inference using selected YOLO base model."""
    if not sahi_available:
        img = img_path_or_numpy if isinstance(img_path_or_numpy, np.ndarray) else cv2.imread(img_path_or_numpy)
        return mock_detection(img.shape)
        
    try:
        # Cache based on model_name only to avoid reloading weights and wasting GPU memory
        cache_key = model_name
        if cache_key not in sahi_models_cache:
            path = YOLO_PATHS.get(model_name, YOLO_PATHS["yolov11n"])
            if not os.path.exists(path):
                img = img_path_or_numpy if isinstance(img_path_or_numpy, np.ndarray) else cv2.imread(img_path_or_numpy)
                return predict_standard(img, conf_threshold, model_name)
                
            sahi_models_cache[cache_key] = AutoDetectionModel.from_pretrained(
                model_type='yolov8',
                model_path=path,
                confidence_threshold=conf_threshold,
                device=device
            )
            
        detection_model = sahi_models_cache[cache_key]
        # Update threshold dynamically
        detection_model.confidence_threshold = conf_threshold
        
        result = get_sliced_prediction(
            img_path_or_numpy,
            detection_model,
            slice_height=320,
            slice_width=320,
            overlap_height_ratio=overlap_ratio,
            overlap_width_ratio=overlap_ratio,
            verbose=0
        )
        
        detections = []
        for object_prediction in result.object_prediction_list:
            bbox = object_prediction.bbox.to_xyxy()
            score = object_prediction.score.value
            category_name = object_prediction.category.name
            class_name_vi = VIETNAM_SIGN_NAMES.get(category_name, category_name)
            detections.append({
                "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                "confidence": float(score),
                "class_name": category_name,
                "class_name_vi": class_name_vi,
                "track_id": None,
                "ocr_text": None
            })
        return detections
    except Exception as e:
        print(f"[ERROR] SAHI sliced inference failed: {e}. Falling back to standard YOLO.")
        img = img_path_or_numpy if isinstance(img_path_or_numpy, np.ndarray) else cv2.imread(img_path_or_numpy)
        return predict_standard(img, conf_threshold, model_name)

def draw_detections_on_frame(img, detections, use_vietnamese: bool = False) -> np.ndarray:
    """Draw bounding boxes and labels on frame. Optimized for speed (no OCR)."""
    h, w = img.shape[:2]
    
    for det in detections:
        xmin, ymin, xmax, ymax = det["bbox"]
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(w, xmax), min(h, ymax)
        
        # Draw Cyan Box
        cyan_color = (255, 230, 0)  # BGR
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), cyan_color, 2)
        
        # Label Text
        label = det.get("class_name_vi", det["class_name"]) if use_vietnamese else det["class_name"]
        conf = det["confidence"]
        track_id = det.get("track_id")
        
        overlay_text = f"{label} ({conf:.2f})"
        if track_id is not None:
            overlay_text = f"#{track_id} " + overlay_text
            
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.5
        thickness = 1
        
        (text_w, text_h), baseline = cv2.getTextSize(overlay_text, font, font_scale, thickness)
        
        text_ymin = max(text_h + 10, ymin)
        cv2.rectangle(img, (xmin, text_ymin - text_h - 10), (xmin + text_w + 10, text_ymin + baseline - 5), cyan_color, -1)
        cv2.putText(img, overlay_text, (xmin + 5, text_ymin - 5), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
        
    return img

def process_image_and_draw(img, detections, vlm_mode: str = "<OCR>", skip_ocr: bool = False, ocr_cache: dict = None) -> tuple:
    """Performs crop, Florence-2 VLM task on detections, draws bbox overlays and returns result image."""
    h, w = img.shape[:2]
    
    for det in detections:
        xmin, ymin, xmax, ymax = det["bbox"]
        # Ensure bounding boxes lie inside image shape
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(w, xmax), min(h, ymax)
        
        track_id = det.get("track_id")
        
        # 1. OCR text mapping or VLM inference
        if det["ocr_text"] is None:
            # Check cache first for track_id
            cached_text = None
            if ocr_cache is not None and track_id is not None:
                cached_text = ocr_cache.get(track_id)
                
            if cached_text is not None:
                det["ocr_text"] = cached_text
            else:
                # Tối ưu hóa: Chỉ chạy OCR nếu nhãn biển báo có chứa từ khóa có văn bản/chữ viết
                class_name_lower = det["class_name"].lower()
                text_keywords = ["speed", "limit", "parking", "stop", "zone", "information", "direction", "other-sign", "destination", "route", "complementary", "guide"]
                vn_text_codes = ["p-127", "p-115", "s-509a", "p-106b", "p-245a"]
                has_text = any(kw in class_name_lower for kw in text_keywords) or any(code in class_name_lower for code in vn_text_codes)
                
                if skip_ocr or not has_text:
                    det["ocr_text"] = ""
                else:
                    crop_img = img[ymin:ymax, xmin:xmax]
                    if crop_img.size > 0:
                        ocr_text = run_florence_ocr(crop_img, vlm_mode)
                        if not ocr_text:
                            ocr_text = get_mock_ocr_text(det["class_name"])
                        det["ocr_text"] = ocr_text
                        
                        # Cache the result
                        if ocr_cache is not None and track_id is not None:
                            ocr_cache[track_id] = ocr_text
                    else:
                        det["ocr_text"] = ""
                
        # 2. Draw Cyan Box
        cyan_color = (255, 230, 0)  # BGR representation of vibrant cyan/neon-blue
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), cyan_color, 2)
        
        # 3. Label Text
        label = det["class_name"]
        conf = det["confidence"]
        ocr = det["ocr_text"]
        
        overlay_text = f"{label} ({conf:.2f})"
        if track_id is not None:
            overlay_text = f"#{track_id} " + overlay_text
        if ocr:
            overlay_text += f" | OCR: {ocr}"
            
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.55
        thickness = 1
        
        (text_w, text_h), baseline = cv2.getTextSize(overlay_text, font, font_scale, thickness)
        
        # Background box for label text to enhance contrast
        text_ymin = max(text_h + 10, ymin)
        cv2.rectangle(img, (xmin, text_ymin - text_h - 10), (xmin + text_w + 10, text_ymin + baseline - 5), cyan_color, -1)
        # Black text overlayed on filled cyan box
        cv2.putText(img, overlay_text, (xmin + 5, text_ymin - 5), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
        
    return img, detections


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def read_index(request: Request = None):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/available-models")
async def get_available_models():
    """Return list of all models and their availability status."""
    models = []
    model_display_names = {
        "yolov11n_vietnam": "Yolo v11 vn",
        "yolov11n": "YOLOv11",
        "yolov10s": "YOLOv10s",
        "yolov8n": "YOLOv8"
    }
    for model_id in ["yolov11n_vietnam", "yolov11n", "yolov10s", "yolov8n"]:
        path = YOLO_PATHS.get(model_id)
        available = os.path.exists(path) if path else False
        models.append({
            "id": model_id,
            "name": model_display_names[model_id],
            "available": available
        })
    return JSONResponse({"models": models})

@app.post("/process-image")
async def process_image(
    file: UploadFile = File(...),
    sahi: bool = Form(False),
    conf_threshold: float = Form(0.25),
    overlap_ratio: float = Form(0.2),
    vlm_mode: str = Form("<OCR>"),
    model_name: str = Form("yolov11n_vietnam"),
    ocr_enabled: bool = Form(True)
):
    start_time = time.time()
    input_path = ""
    try:
        # Save upload image locally
        file_ext = os.path.splitext(file.filename)[1] if file.filename else ".jpg"
        unique_filename = f"upload_{uuid.uuid4()}{file_ext}"
        input_path = os.path.join(TEMP_DIR, unique_filename)
        
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Read image with OpenCV
        img = cv2.imread(input_path)
        if img is None:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
            
        # Detection (Run in threadpool to avoid blocking FastAPI event loop)
        if sahi:
            detections = await asyncio.to_thread(predict_sahi_mode, input_path, conf_threshold, overlap_ratio, model_name)
        else:
            detections = await asyncio.to_thread(predict_standard, img, conf_threshold, model_name, False)
            
        # Process OCR and Draw boxes (Run in threadpool)
        processed_img, final_detections = await asyncio.to_thread(
            process_image_and_draw, img, detections, vlm_mode, (not ocr_enabled), None
        )
        
        # Encode output image directly to Base64 in-memory
        is_webcam = (file.filename == "webcam_frame.jpg")
        result_url = ""
        
        if not is_webcam:
            _, encoded_img = cv2.imencode(".png", processed_img)
            base64_str = base64.b64encode(encoded_img).decode("utf-8")
            result_url = f"data:image/png;base64,{base64_str}"
            
        duration = time.time() - start_time
        
        return JSONResponse({
            "success": True,
            "original_url": "",
            "result_url": result_url,
            "processing_time": round(duration, 3),
            "detections": final_detections
        })
        
    except Exception as e:
        print(f"[ERROR] Image endpoint crashed: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)
    finally:
        # Guaranteed cleanup of input file
        if input_path and os.path.exists(input_path):
            try:
                os.remove(input_path)
            except Exception as e:
                print(f"[WARNING] Failed to remove temp upload file {input_path}: {e}")


@app.post("/upload-video-for-stream")
async def upload_video_for_stream(file: UploadFile = File(...)):
    """Upload video file and return a task_id for WebSocket streaming."""
    try:
        file_ext = os.path.splitext(file.filename)[1] if file.filename else ".mp4"
        task_id = str(uuid.uuid4())
        input_filename = f"video_stream_{task_id}{file_ext}"
        input_path = os.path.join(TEMP_DIR, input_filename)
        
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Store the file path for the WebSocket handler to pick up
        stream_video_files[task_id] = input_path
        
        return JSONResponse({
            "success": True,
            "task_id": task_id
        })
    except Exception as e:
        print(f"[ERROR] Video upload for stream failed: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


# Video output storage for compiled processed videos (task_id -> file_path)
stream_video_outputs = {}

@app.get("/download-video/{task_id}")
async def download_video(task_id: str):
    """Serve the compiled processed video for download."""
    video_path = stream_video_outputs.get(task_id)
    if not video_path or not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Processed video file not found or expired.")
    return FileResponse(video_path, media_type="video/mp4", filename=f"processed_{task_id}.mp4")


@app.websocket("/ws/video-stream/{task_id}")
async def websocket_video_stream(websocket: WebSocket, task_id: str):
    """WebSocket endpoint for real-time video streaming with YOLO detection."""
    await websocket.accept()
    
    # Parse query parameters
    params = websocket.query_params
    model_name = params.get("model_name", "yolov11n")
    conf_threshold = float(params.get("conf_threshold", "0.25"))
    sahi_enabled = params.get("sahi", "false").lower() == "true"
    overlap_ratio = float(params.get("overlap_ratio", "0.2"))
    ocr_enabled = params.get("ocr", "false").lower() == "true"
    
    is_vietnam_model = model_name == "yolov11n_vietnam"
    
    # Get video file path
    video_path = stream_video_files.get(task_id)
    if not video_path or not os.path.exists(video_path):
        await websocket.send_json({"type": "error", "message": "Video file not found for this task."})
        await websocket.close()
        return
    
    cap = None
    output_video_writer = None
    stop_requested = False
    ocr_cache = {}  # Cache OCR texts by Track ID to boost real-time FPS
    
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            await websocket.send_json({"type": "error", "message": "Failed to open video file."})
            await websocket.close()
            return
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0:
            total_frames = 1
        if fps <= 0:
            fps = 30.0
            
        # Set up VideoWriter to compile the annotated output video
        output_filename = f"processed_video_{task_id}.mp4"
        output_video_path = os.path.join(TEMP_DIR, output_filename)
        # Using 'mp4v' codec (very compatible)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        print(f"[STREAM] Task {task_id}: {width}x{height} @ {fps:.1f} FPS | Frames: {total_frames} | Model: {model_name}")
        
        # Send video info
        await websocket.send_json({
            "type": "info",
            "width": width,
            "height": height,
            "fps": round(fps, 1),
            "total_frames": total_frames,
            "model_name": model_name
        })
        
        frame_idx = 0
        total_detections = 0
        start_time = time.time()
        unique_detections_tracker = {}
        
        # Determine frame skip: process every N-th frame for speed
        # For high FPS videos, skip more frames to maintain near real-time display
        process_every_n = max(1, int(fps / 15))  # Target ~15 processed frames/sec
        
        # Determine if we need to resize for inference (speed boost)
        max_infer_dim = 640
        scale_factor = 1.0
        if max(width, height) > max_infer_dim:
            scale_factor = max_infer_dim / max(width, height)
        
        last_detections = []
        
        while cap.isOpened() and not stop_requested:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Check for stop message (non-blocking)
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.001)
                data = json.loads(msg)
                if data.get("action") == "stop":
                    stop_requested = True
                    print(f"[STREAM] Task {task_id}: Stop requested by client.")
                    break
            except asyncio.TimeoutError:
                pass
            except Exception:
                pass
            
            # Run detection on selected frames only
            if frame_idx % process_every_n == 0:
                frame_start = time.time()
                
                # Resize for faster inference if needed
                if scale_factor < 1.0:
                    infer_frame = cv2.resize(frame, (int(width * scale_factor), int(height * scale_factor)))
                else:
                    infer_frame = frame
                
                if sahi_enabled:
                    frame_rgb = cv2.cvtColor(infer_frame, cv2.COLOR_BGR2RGB)
                    detections = await asyncio.to_thread(predict_sahi_mode, frame_rgb, conf_threshold, overlap_ratio, model_name)
                else:
                    # Enable persistent tracking!
                    detections = await asyncio.to_thread(predict_standard, infer_frame, conf_threshold, model_name, True)
                
                # Scale bboxes back to original resolution
                if scale_factor < 1.0:
                    for det in detections:
                        det["bbox"] = [int(c / scale_factor) for c in det["bbox"]]
                
                last_detections = detections
                total_detections += len(detections)
                
                # Track unique detections
                for det in detections:
                    cn = det["class_name"]
                    ocr_val = det.get("ocr_text", "")
                    if cn not in unique_detections_tracker:
                        unique_detections_tracker[cn] = {
                            "count": 1,
                            "max_confidence": det["confidence"],
                            "class_name_vi": det.get("class_name_vi", cn),
                            "ocr_text": ocr_val
                        }
                    else:
                        unique_detections_tracker[cn]["count"] += 1
                        if det["confidence"] > unique_detections_tracker[cn]["max_confidence"]:
                            unique_detections_tracker[cn]["max_confidence"] = det["confidence"]
                        if ocr_val:
                            unique_detections_tracker[cn]["ocr_text"] = ocr_val
                
                # Draw detections on frame (with optional OCR caching)
                if ocr_enabled:
                    annotated_frame, detections = await asyncio.to_thread(
                        process_image_and_draw, frame.copy(), detections, "<OCR>", False, ocr_cache
                    )
                else:
                    annotated_frame = await asyncio.to_thread(draw_detections_on_frame, frame.copy(), detections, is_vietnam_model)
                
                # Encode frame as JPEG base64
                encode_params = [cv2.IMWRITE_JPEG_QUALITY, 70]
                _, jpeg_buffer = cv2.imencode('.jpg', annotated_frame, encode_params)
                frame_base64 = base64.b64encode(jpeg_buffer).decode('utf-8')
                
                # Calculate current FPS
                frame_duration = time.time() - frame_start
                current_fps = 1.0 / frame_duration if frame_duration > 0 else 0
                
                # Send frame to client
                await websocket.send_json({
                    "type": "frame",
                    "image": f"data:image/jpeg;base64,{frame_base64}",
                    "detections": [{
                        "class_name": d["class_name"],
                        "class_name_vi": d.get("class_name_vi", d["class_name"]),
                        "confidence": round(d["confidence"], 3),
                        "bbox": d["bbox"],
                        "ocr_text": d.get("ocr_text", "")
                    } for d in detections],
                    "frame_idx": frame_idx,
                    "total_frames": total_frames,
                    "fps": round(current_fps, 1)
                })
                
                # Small yield to allow stop messages to be processed
                await asyncio.sleep(0.001)
            else:
                # Interpolate skipped frames with last known detections to keep output video consistent
                if last_detections:
                    if ocr_enabled:
                        annotated_frame, _ = await asyncio.to_thread(
                            process_image_and_draw, frame.copy(), last_detections, "<OCR>", True, ocr_cache
                        )
                    else:
                        annotated_frame = await asyncio.to_thread(draw_detections_on_frame, frame.copy(), last_detections, is_vietnam_model)
                else:
                    annotated_frame = frame
            
            # Write annotated frame tocompiled video file
            if output_video_writer is not None:
                output_video_writer.write(annotated_frame)
            
            frame_idx += 1
        
        # Release the output video compiler
        if output_video_writer is not None:
            output_video_writer.release()
            stream_video_outputs[task_id] = output_video_path
            
        # Send completion message
        processing_time = time.time() - start_time
        unique_list = []
        for cn, info in unique_detections_tracker.items():
            # Determine category
            if cn.startswith('DP-'):
                prefix = 'DP'
            else:
                prefix = cn.split('-')[0] if '-' in cn else cn
            category = VIETNAM_SIGN_CATEGORIES.get(prefix, 'Khác')
            unique_list.append({
                "class_name": cn,
                "class_name_vi": info["class_name_vi"],
                "confidence": round(info["max_confidence"], 3),
                "count": info["count"],
                "category": category,
                "ocr_text": info.get("ocr_text", "")
            })
        
        await websocket.send_json({
            "type": "complete",
            "total_detections": total_detections,
            "processing_time": round(processing_time, 2),
            "total_frames_processed": frame_idx,
            "unique_detections": unique_list,
            "stopped": stop_requested,
            "download_url": f"/download-video/{task_id}"  # Return the video download endpoint!
        })
        
        print(f"[STREAM] Task {task_id}: Completed in {processing_time:.2f}s | Frames: {frame_idx} | Detections: {total_detections}")
        
    except WebSocketDisconnect:
        print(f"[STREAM] Task {task_id}: Client disconnected.")
    except Exception as e:
        print(f"[STREAM ERROR] Task {task_id}: {e}")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        if cap is not None:
            cap.release()
        if output_video_writer is not None:
            try:
                output_video_writer.release()
            except Exception:
                pass
        # Clean up temp input video file
        try:
            if video_path and os.path.exists(video_path):
                os.remove(video_path)
                print(f"[STREAM] Cleaned up temp input video: {video_path}")
        except Exception as e:
            print(f"[WARNING] Failed to remove temp input video {video_path}: {e}")
        # Remove from tracker
        stream_video_files.pop(task_id, None)
        try:
            await websocket.close()
        except Exception:
            pass


# Mount static directory AFTER defining all routes to avoid path conflicts
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

if __name__ == "__main__":
    import uvicorn
    # Start server
    print("[SYSTEM] Starting FastAPI local server on http://127.0.0.1:8000")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
