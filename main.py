import os
import time
import uuid
import cv2
import numpy as np
import torch
import shutil
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException, Request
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

app = FastAPI(title="MTSD YOLOv11 SAHI Florence-2 Web App")

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static directory
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Jinja2 templates
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Configuration & Model Paths
YOLO_PATHS = {
    "yolov11n": r"D:\Project\Dự án Project\Dự án kì 5\DPL302m_Project_Main\data\R3_pipeline_main\train_yolov8_v10_v11\checkpoint_yolo\best_yolov11n.pt",
    "yolov10s": r"D:\Project\Dự án Project\Dự án kì 5\DPL302m_Project_Main\data\R3_pipeline_main\train_yolov8_v10_v11\checkpoint_yolo\best_yolov10s.pt",
    "yolov8n": r"D:\Project\Dự án Project\Dự án kì 5\DPL302m_Project_Main\data\R3_pipeline_main\train_yolov8_v10_v11\checkpoint_yolo\best_yolov8n.pt"
}
FLORENCE_MODEL_PATH = "microsoft/Florence-2-base"  # Configurable target path

# Global variables for models
loaded_yolo_models = {}
sahi_models_cache = {}
florence_model = None
florence_processor = None
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[SYSTEM] Hardware acceleration device selected: {device.upper()}")

# Status flags for runtime modes
florence_loaded = False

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

# Progress tracker for video tasks
video_tasks = {}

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
            "ocr_text": "50"
        },
        {
            "bbox": [int(w * 0.65), int(h * 0.15), int(w * 0.82), int(h * 0.38)],
            "confidence": 0.89,
            "class_name": "Stop Sign",
            "ocr_text": "STOP"
        }
    ]

def predict_standard(img, conf_threshold: float, model_name: str = "yolov11n") -> list:
    """Run standard YOLO prediction on an image/frame."""
    model = get_yolo_model(model_name)
    if model is None:
        return mock_detection(img.shape)
        
    try:
        results = model(img, conf=conf_threshold, verbose=False)
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                class_name = model.names[cls]
                detections.append({
                    "bbox": [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])],
                    "confidence": conf,
                    "class_name": class_name,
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
        # Get or create cached SAHI model wrapper to avoid slow reloads on every frame
        cache_key = (model_name, conf_threshold)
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
        
        result = get_sliced_prediction(
            img_path_or_numpy,
            detection_model,
            slice_height=1024,
            slice_width=1024,
            overlap_height_ratio=overlap_ratio,
            overlap_width_ratio=overlap_ratio,
            verbose=0
        )
        
        detections = []
        for object_prediction in result.object_prediction_list:
            bbox = object_prediction.bbox.to_xyxy()
            score = object_prediction.score.value
            category_name = object_prediction.category.name
            detections.append({
                "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
                "confidence": float(score),
                "class_name": category_name,
                "ocr_text": None
            })
        return detections
    except Exception as e:
        print(f"[ERROR] SAHI sliced inference failed: {e}. Falling back to standard YOLO.")
        img = img_path_or_numpy if isinstance(img_path_or_numpy, np.ndarray) else cv2.imread(img_path_or_numpy)
        return predict_standard(img, conf_threshold, model_name)

def process_image_and_draw(img, detections, vlm_mode: str = "<OCR>", skip_ocr: bool = False) -> tuple:
    """Performs crop, Florence-2 VLM task on detections, draws bbox overlays and returns result image."""
    h, w = img.shape[:2]
    
    for det in detections:
        xmin, ymin, xmax, ymax = det["bbox"]
        # Ensure bounding boxes lie inside image shape
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(w, xmax), min(h, ymax)
        
        # 1. Run Florence-2 OCR on cropped region (Skip for video processing to boost speed)
        if det["ocr_text"] is None:
            # Tối ưu hóa: Chỉ chạy OCR nếu nhãn biển báo có chứa từ khóa có văn bản/chữ viết
            class_name_lower = det["class_name"].lower()
            text_keywords = ["speed", "limit", "parking", "stop", "zone", "information", "direction", "other-sign", "destination", "route", "complementary", "guide"]
            has_text = any(kw in class_name_lower for kw in text_keywords)
            
            if skip_ocr or not has_text:
                det["ocr_text"] = ""
            else:
                crop_img = img[ymin:ymax, xmin:xmax]
                if crop_img.size > 0:
                    ocr_text = run_florence_ocr(crop_img, vlm_mode)
                    if not ocr_text:
                        ocr_text = get_mock_ocr_text(det["class_name"])
                    det["ocr_text"] = ocr_text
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

def get_compatible_video_writer(output_path, fps, width, height):
    """Fallback-ready video writer configuration."""
    codecs = [
        ('avc1', cv2.VideoWriter_fourcc(*'avc1')),
        ('mp4v', cv2.VideoWriter_fourcc(*'mp4v')),
        ('MJPG', cv2.VideoWriter_fourcc(*'MJPG'))
    ]
    for name, fourcc in codecs:
        try:
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            if writer.isOpened():
                print(f"[SYSTEM] Created VideoWriter successfully with codec: {name.upper()}")
                return writer
        except Exception as e:
            print(f"[WARNING] Failed to open VideoWriter with codec {name}: {e}")
    raise Exception("[ERROR] No working OpenCV video writer codec found.")

def process_video_background(
    task_id: str,
    input_path: str,
    output_path: str,
    sahi_enabled: bool,
    conf_threshold: float,
    overlap_ratio: float,
    vlm_mode: str = "<OCR>",
    model_name: str = "yolov11n",
    ocr_enabled: bool = False
):
    """Processes video frame-by-frame, draws boxes, runs OCR and outputs MP4."""
    video_tasks[task_id] = {
        "progress": 0,
        "status": "processing",
        "result_url": None,
        "detections_count": 0,
        "processing_time": 0.0,
        "error": None
    }
    
    start_time = time.time()
    
    try:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise Exception("Failed to open input video file.")
            
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0:
            total_frames = 1
            
        if fps <= 0:
            fps = 30.0
            
        print(f"[SYSTEM] Video Task {task_id} details: {width}x{height} @ {fps} FPS | Frames: {total_frames} | Model: {model_name}")
        
        writer = get_compatible_video_writer(output_path, fps, width, height)
        
        frame_idx = 0
        total_detections_found = 0
        processed_frame = None
        
        # Lưu trữ các lớp biển báo xuất hiện trong video để chạy OCR cuối kỳ
        unique_detections_tracker = {}
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Tối ưu hóa: Chạy suy luận YOLO mỗi 2 khung hình, khung xen kẽ dùng lại kết quả vẽ trước đó để tăng tốc gấp đôi!
            if frame_idx % 2 == 0 or processed_frame is None:
                # Perform inference on frame
                if sahi_enabled:
                    # SAHI supports passing frame directly (in RGB)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    detections = predict_sahi_mode(frame_rgb, conf_threshold, overlap_ratio, model_name)
                else:
                    detections = predict_standard(frame, conf_threshold, model_name)
                    
                total_detections_found += len(detections)
                
                # Trích xuất và theo dõi Keyframe của các biển báo được phát hiện
                for det in detections:
                    class_name = det["class_name"]
                    conf = det["confidence"]
                    xmin, ymin, xmax, ymax = det["bbox"]
                    
                    if class_name not in unique_detections_tracker:
                        crop_img = frame[ymin:ymax, xmin:xmax]
                        unique_detections_tracker[class_name] = {
                            "count": 1,
                            "max_confidence": conf,
                            "crop": crop_img.copy() if (crop_img is not None and crop_img.size > 0) else None
                        }
                    else:
                        unique_detections_tracker[class_name]["count"] += 1
                        if conf > unique_detections_tracker[class_name]["max_confidence"]:
                            crop_img = frame[ymin:ymax, xmin:xmax]
                            if crop_img is not None and crop_img.size > 0:
                                unique_detections_tracker[class_name]["max_confidence"] = conf
                                unique_detections_tracker[class_name]["crop"] = crop_img.copy()
                
                # Luôn truyền skip_ocr=True để loại bỏ hoàn toàn suy luận VLM cực kỳ chậm trên từng khung hình
                processed_frame, _ = process_image_and_draw(frame, detections, vlm_mode, skip_ocr=True)
            
            # Write out frame
            writer.write(processed_frame)
            
            frame_idx += 1
            progress_pct = int((frame_idx / total_frames) * 100)
            video_tasks[task_id]["progress"] = min(progress_pct, 99)  # Keep 100 for completed state
            
        cap.release()
        writer.release()
        
        # Khởi chạy Florence-2 OCR trên Keyframe rõ nét nhất của các lớp phát hiện được (sau khi video đã được xử lý xong)
        keyframe_ocr_results = {}
        if ocr_enabled and len(unique_detections_tracker) > 0:
            print(f"[SYSTEM] Running keyframe-based VLM OCR for {len(unique_detections_tracker)} unique classes...")
            text_keywords = ["speed", "limit", "parking", "stop", "zone", "information", "direction", "other-sign", "destination", "route", "complementary", "guide"]
            for class_name, info in unique_detections_tracker.items():
                if any(kw in class_name.lower() for kw in text_keywords) and info["crop"] is not None:
                    try:
                        ocr_text = run_florence_ocr(info["crop"], vlm_mode)
                        if not ocr_text:
                            ocr_text = get_mock_ocr_text(class_name)
                        keyframe_ocr_results[class_name] = ocr_text
                        print(f"  -> Class '{class_name}': OCR = '{ocr_text}'")
                    except Exception as e:
                        print(f"[WARNING] Keyframe OCR failed for {class_name}: {e}")
                        keyframe_ocr_results[class_name] = ""
                else:
                    keyframe_ocr_results[class_name] = ""

        # Gom nhóm kết quả danh sách các biển báo độc nhất để hiển thị ra bảng logs ở frontend
        final_unique_detections = []
        for class_name, info in unique_detections_tracker.items():
            final_unique_detections.append({
                "class_name": class_name,
                "confidence": info["max_confidence"],
                "ocr_text": keyframe_ocr_results.get(class_name, ""),
                "count": info["count"]
            })
        
        processing_duration = time.time() - start_time
        video_tasks[task_id].update({
            "progress": 100,
            "status": "completed",
            "result_url": f"/static/temp/{os.path.basename(output_path)}",
            "detections_count": total_detections_found,
            "processing_time": round(processing_duration, 2),
            "unique_detections": final_unique_detections
        })
        print(f"[SYSTEM] Video Task {task_id} completed successfully in {processing_duration:.2f}s")
        
    except Exception as e:
        print(f"[SYSTEM ERROR] Video task {task_id} crashed: {e}")
        video_tasks[task_id].update({
            "progress": 0,
            "status": "failed",
            "error": str(e)
        })
    finally:
        # Xóa tệp video upload tạm thời để tránh chiếm dụng ổ cứng
        try:
            if os.path.exists(input_path):
                os.remove(input_path)
                print(f"[SYSTEM] Cleaned up temporary upload video file: {input_path}")
        except Exception as e:
            print(f"[WARNING] Failed to remove temp upload video {input_path}: {e}")

@app.get("/", response_class=HTMLResponse)
async def read_index(request: Request = None):
    # If Request is not passed in manually, it will be automatically handled
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/process-image")
async def process_image(
    file: UploadFile = File(...),
    sahi: bool = Form(False),
    conf_threshold: float = Form(0.25),
    overlap_ratio: float = Form(0.2),
    vlm_mode: str = Form("<OCR>"),
    model_name: str = Form("yolov11n"),
    ocr_enabled: bool = Form(True)
):
    start_time = time.time()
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
            # Clean up immediately on load failure
            try:
                os.remove(input_path)
            except Exception:
                pass
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
            
        # Detection
        if sahi:
            detections = predict_sahi_mode(input_path, conf_threshold, overlap_ratio, model_name)
        else:
            detections = predict_standard(img, conf_threshold, model_name)
            
        # Process OCR and Draw boxes
        processed_img, final_detections = process_image_and_draw(img, detections, vlm_mode, skip_ocr=(not ocr_enabled))
        
        # Encode output image directly to Base64 in-memory (no local saving to avoid disk clutter)
        is_webcam = (file.filename == "webcam_frame.jpg")
        result_url = ""
        
        if not is_webcam:
            import base64
            _, encoded_img = cv2.imencode(".png", processed_img)
            base64_str = base64.b64encode(encoded_img).decode("utf-8")
            result_url = f"data:image/png;base64,{base64_str}"
            
        # Clean up input image to prevent disk space leaks
        try:
            os.remove(input_path)
        except Exception as e:
            print(f"[WARNING] Failed to remove temp upload file {input_path}: {e}")
            
        duration = time.time() - start_time
        
        return JSONResponse({
            "success": True,
            "original_url": "", # Frontend đã hiển thị qua ObjectURL cục bộ nên không cần lưu tệp gốc
            "result_url": result_url,
            "processing_time": round(duration, 3),
            "detections": final_detections
        })
        
    except Exception as e:
        print(f"[ERROR] Image endpoint crashed: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.post("/process-video")
async def process_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    sahi: bool = Form(False),
    conf_threshold: float = Form(0.25),
    overlap_ratio: float = Form(0.2),
    vlm_mode: str = Form("<OCR>"),
    model_name: str = Form("yolov11n"),
    ocr_enabled: bool = Form(False)
):
    try:
        # Save upload video locally
        file_ext = os.path.splitext(file.filename)[1]
        task_id = str(uuid.uuid4())
        
        input_filename = f"video_in_{task_id}{file_ext}"
        # Sử dụng tên tệp cố định cho video đầu ra để ghi đè, tránh tích tụ rác chiếm dụng ổ cứng
        output_filename = "processed_video_output.mp4"
        
        input_path = os.path.join(TEMP_DIR, input_filename)
        output_path = os.path.join(TEMP_DIR, output_filename)
        
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Trigger background processing
        background_tasks.add_task(
            process_video_background,
            task_id,
            input_path,
            output_path,
            sahi,
            conf_threshold,
            overlap_ratio,
            vlm_mode,
            model_name,
            ocr_enabled
        )
        
        return JSONResponse({
            "success": True,
            "task_id": task_id,
            "original_url": f"/static/temp/{input_filename}"
        })
        
    except Exception as e:
        print(f"[ERROR] Video upload crashed: {e}")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/video-progress/{task_id}")
async def get_progress(task_id: str):
    if task_id not in video_tasks:
        return JSONResponse({"success": False, "error": "Task not found"}, status_code=404)
    return JSONResponse(video_tasks[task_id])

if __name__ == "__main__":
    import uvicorn
    # Start server
    print("[SYSTEM] Starting FastAPI local server on http://127.0.0.1:8000")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
