# Lenskart AI — Virtual Eyewear Try-On & Frame Recommender

An end-to-end Computer Vision & Machine Learning system combining **YOLOv8-Face**, a **Custom YOLOv8n Eyeglasses Detector**, **MediaPipe Face Mesh (468 landmarks)**, **3D Head-Pose Estimation (`cv2.solvePnP`)**, **Hybrid MobileNetV3 + Geometric RandomForest Fusion**, **Cosine Similarity Frame Ranking**, **MySQL**, and **FastAPI** with a **60 FPS Virtual Try-On UI**.

![Virtual Try-On Demo](reports/demo.gif)

## Architecture

```mermaid
flowchart LR
    A[Webcam / Uploaded Photo] --> B[YOLOv8n-Face Crop]
    B --> C[MediaPipe Face Mesh]
    C --> D[Geometric Ratios & cv2.solvePnP 3D Pose]
    B --> E[Fine-Tuned MobileNetV3-Small]
    B --> F[Custom YOLOv8n Eyeglasses Detector]
    D --> G[Hybrid Fusion Classifier]
    E --> G
    G --> H[Cosine Similarity Frame Ranker + MySQL]
    H --> I[60 FPS 3D Canvas Overlay]
```

## Key ML & CV Components

1. **Face Detection & 3D Head Pose (`src/face_detector.py`):** Runs `models/yolov8n-face.pt` (`imgsz=320`) to crop the face bounding box, extracts key facial landmarks via MediaPipe Face Mesh, and computes `yaw / pitch / roll` via `cv2.solvePnP`.
2. **Custom YOLOv8n Eyeglasses Detector (`src/train_glasses_detector.py`):** Custom-trained `models/glasses_detector.pt` on labeled eyeglasses vs. bare-face images (**mAP@50: `0.9950`**, **Precision: `0.9971`**, **Recall: `1.0000`**) to warn users already wearing glasses.
3. **Geometric Feature Engineering (`src/feature_engineering.py`):** Computes 5 scale-invariant ratios (`length_to_width_ratio`, `jaw_to_cheek_ratio`, `forehead_to_jaw_ratio`, `chin_angle`, `pd_to_face_width_ratio`).
4. **Hybrid CNN + Geometric Fusion (`src/train_hybrid_cnn.py`):**
   - Baseline Geometric Random Forest: **Weighted F1 `0.5478`** (`5-Fold Stratified CV: 0.5389 ± 0.0049`).
   - Fine-tuned `MobileNetV3-Small` (`160×160`) on YOLO-cropped faces: **Weighted F1 `0.7431`**.
   - **Late Fusion (`0.5 * CNN + 0.5 * Geometric RF`):** **Weighted F1 `0.7650`** (`5-Fold CV Meta-Classifier: 0.7582 ± 0.0212`) across 4 classes (`Heart: 0.80`, `Oval: 0.70`, `Round: 0.76`, `Square: 0.80`).
5. **Cosine Similarity Frame Ranking (`src/recommender.py`):** Maps PD ratio to `Narrow / Medium / Wide`, scores frames via cosine similarity between the user's facial vector and frame style/size geometry (`match_score %`), and logs selections in MySQL `tryon_logs`.

## Model Evaluation & Benchmarks

| Confusion Matrix | Feature Importance |
| :---: | :---: |
| ![Confusion Matrix](reports/confusion_matrix.png) | ![Feature Importance](reports/feature_importance.png) |

**CPU Pipeline Latency (`scripts/benchmark.py` on Intel i7-6820HQ):**
| Resolution | p50 Latency | p95 Latency | Effective FPS |
| :--- | :---: | :---: | :---: |
| `320×240` | `250.5 ms` | `454.6 ms` | `3.99 FPS` |
| `640×480` | `252.6 ms` | `303.5 ms` | `3.96 FPS` |
| `1280×960` | `254.2 ms` | `336.6 ms` | `3.93 FPS` |

*(Live webcam rendering runs at **60 FPS** in-browser via EMA-smoothed MediaPipe FaceMesh JS.)*

## Quick Start

```bash
# 1. Activate Python 3.10 virtual environment
source venv/bin/activate

# 2. Setup MySQL database (optional; app includes 30-frame fallback catalog)
mysql -u root -p < database/schema.sql

# 3. Start FastAPI server
MYSQL_PASSWORD=your_password PYTHONPATH=. uvicorn backend.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

## Run Tests & Benchmark

```bash
PYTHONPATH=. ./venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=. ./venv/bin/python scripts/benchmark.py
```
