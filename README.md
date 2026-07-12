# Real-Time Traffic Sign Detection and Semantic OCR Pipeline (One-Stage End-to-End)
FPT University | Course: DPL302m - Deep Learning Project | Class: AI1913

This repository contains the complete source code and web application demo for the **Real-Time Traffic Sign Detection and Semantic Transcription** project. 

The system transitions from traditional multi-stage pipelines to a highly optimized **One-Stage End-to-End architecture** utilizing SOTA object detection models (YOLOv8, YOLOv10, and YOLOv11) combined with **Slicing Aided Hyper Inference (SAHI)** for small-scale targets, and **Florence-2 Vision-Language Model (VLM)** for selective scene text recognition (OCR).

---

## 🌟 Key Features
*   **One-Stage End-to-End Detection:** Predicts bounding boxes and detailed labels simultaneously for 387 classes on the Mapillary Traffic Sign Dataset (MTSD) and 56 classes on the Vietnam Traffic Sign Dataset.
*   **SAHI Integration:** Slices high-resolution panoramic dashcam frames ($1024\times1024$) into overlapping patches ($320\times320$) during inference, boosting Recall for distant/microscopic traffic signs by over $27\%$.
*   **Conditional Florence-2 VLM OCR:** Automatically crops bounding boxes of text-bearing signs (e.g., speed limits, directions) and runs Microsoft's Florence-2-Base VLM with the `<OCR>` prompt to extract semantic text.
*   **Generative Baseline (Pix2Seq):** Includes training scripts and evaluation for Pix2Seq (ViT Encoder + Autoregressive Transformer Decoder) as a generative object detection baseline.
*   **Interactive Web Application:** Built with **FastAPI** (Backend) and **Vanilla HTML/CSS/JS** (Frontend), featuring:
    *   Single Image / Video Upload and Analysis.
    *   Real-Time Webcam Streaming via **WebSockets** with bounding box and OCR text overlay.
    *   On-the-fly toggles for SAHI and Model Selection.

---

## 📁 Repository Structure
```text
mtsd_web_app/
├── main.py                # FastAPI main application server & inference pipelines
├── requirements.txt       # Python package dependencies
├── README.md              # Project documentation
├── templates/
│   └── index.html         # Web Application frontend UI
├── static/
│   ├── css/
│   │   └── style.css      # Custom styling & premium theme
│   └── js/
│   │   └── app.js         # Frontend interactive logic & WebSockets handler
└── data/
    └── checkpoint/        # Local directory for model weights (.pt, .onnx)
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd mtsd_web_app
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Model Checkpoints
Download the trained weights and place them under the appropriate paths referenced in `main.py`:
*   **YOLOv11 Vietnam (Fine-tuned):** Download [best_finetunevn.pt](https://huggingface.co/NhatMinh05/CNN_traffic_sign_yolo/resolve/main/best_finetunevn.pt) (or [best_finetunevn.onnx](https://huggingface.co/NhatMinh05/CNN_traffic_sign_yolo/resolve/main/best_finetunevn.onnx)) and place under `vietnam_finetune/`
*   **YOLOv10s (MTSD 387 Classes):** Download [best_yolov10s.pt](https://huggingface.co/NhatMinh05/CNN_traffic_sign_yolo/resolve/main/best_yolov10s.pt) and place under `checkpoint_yolo/`
*   **YOLOv11n (MTSD 387 Classes):** Download [best_yolov11n.pt](https://huggingface.co/NhatMinh05/CNN_traffic_sign_yolo/resolve/main/best_yolov11n.pt) and place under `checkpoint_yolo/`
*   **YOLOv8n (MTSD 387 Classes):** Download [best_yolov8n.pt](https://huggingface.co/NhatMinh05/CNN_traffic_sign_yolo/resolve/main/best_yolov8n.pt) and place under `checkpoint_yolo/`
*   **Pix2Seq (Generative Baseline):** Download [pix2seq_best.pth](https://huggingface.co/NhatMinh05/CNN_traffic_sign_yolo/resolve/main/pix2seq_best.pth) and place under `checkpoint_pix2seq/`
*   **Florence-2 VLM:** Download automatically from HuggingFace (`microsoft/Florence-2-base`) or save to a local cache.

---

## 🖥️ Running the Application

Start the FastAPI local development server using Uvicorn:
```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
Open your browser and navigate to: **`http://127.0.0.1:8000`**

---

## 📊 Training Telemetry Logs
The training metrics, loss convergence curves, and comparative hyperparameter sweeps for all models (YOLOv8, YOLOv10, YOLOv11, Pix2Seq) are publicly tracked and logged on **Weights & Biases (WandB)**:
🔗 **[WandB Project Dashboard](https://wandb.ai/minhle010919-fpt-university/mtsd_train_yolov8_v10_v11?nw=nwuserminhle010919)**

---

## 👥 Authors & Group Members
*   **Le Nhut Tan** - SE193867
*   **Pham Nhut An** - SE192571
*   **Le Nguyen Nhat Minh** - SE193041