from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
import numpy as np
import cv2
import os
import time
import joblib
import onnxruntime as ort
import pandas as pd

from backend.db import get_db_connection
from src.face_detector import FaceDetector
from src.feature_engineering import (
    FEATURE_COLUMNS,
    analyze_skin_tone,
    compute_frame_dimensions_mm,
    extract_geometric_features,
)
from src.logger import get_logger
from src.recommender import FALLBACK_FRAMES, recommend_frames

logger = get_logger("lenskart_ai.api")
app = FastAPI(title="Lenskart Virtual Try-On & Recommender API")
TELEMETRY_BUFFER = []

detector = FaceDetector(static_image_mode=True)
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
MODEL_PATH = os.path.join(MODELS_DIR, "face_shape_classifier.pkl")
CNN_PATH = os.path.join(MODELS_DIR, "mobilenetv3_face_shape.pth")
CNN_ONNX_INT8_PATH = os.path.join(MODELS_DIR, "mobilenetv3_face_shape_int8.onnx")
FUSION_PATH = os.path.join(MODELS_DIR, "face_shape_fusion.pkl")

_CNN_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_CNN_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

fusion_bundle = joblib.load(FUSION_PATH) if os.path.exists(FUSION_PATH) else None
if fusion_bundle is not None and hasattr(fusion_bundle.get("rf"), "n_jobs"):
    fusion_bundle["rf"].n_jobs = 1

cnn_ort = None
cnn_model = None
cnn_transform = None
cnn_quantized = False

if fusion_bundle is not None and os.path.exists(CNN_ONNX_INT8_PATH):
    _opts = ort.SessionOptions()
    _opts.intra_op_num_threads = 1
    _opts.inter_op_num_threads = 1
    _opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cnn_ort = ort.InferenceSession(CNN_ONNX_INT8_PATH, sess_options=_opts, providers=["CPUExecutionProvider"])
    cnn_quantized = True
elif fusion_bundle is not None and os.path.exists(CNN_PATH):
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    torch.set_num_threads(1)
    _classes = fusion_bundle["classes"]
    cnn_transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    cnn_model = models.mobilenet_v3_small(weights=None)
    cnn_model.classifier[3] = nn.Linear(cnn_model.classifier[3].in_features, len(_classes))
    cnn_model.load_state_dict(torch.load(CNN_PATH, map_location="cpu"))
    cnn_model.eval()
    try:
        cnn_model = torch.quantization.quantize_dynamic(cnn_model, {nn.Linear}, dtype=torch.qint8)
        cnn_quantized = True
    except Exception:
        cnn_quantized = False

classifier = joblib.load(MODEL_PATH) if (cnn_ort is None and cnn_model is None and os.path.exists(MODEL_PATH)) else None
if classifier is not None and hasattr(classifier, "n_jobs"):
    classifier.n_jobs = 1


@app.on_event("startup")
def _schedule_warmup():
    import threading

    def _warmup():
        try:
            dummy = np.full((160, 160, 3), 128, dtype=np.uint8)
            cv2.cvtColor(dummy, cv2.COLOR_BGR2LAB)
            detector.face_mesh.process(dummy)
            if cnn_ort is not None:
                _ = cnn_ort.run(None, {"input": np.zeros((1, 3, 160, 160), dtype=np.float32)})
            elif cnn_model is not None:
                import torch
                with torch.no_grad():
                    _ = cnn_model(torch.zeros((1, 3, 160, 160), dtype=torch.float32))
            if fusion_bundle is not None:
                _ = fusion_bundle["rf"].predict_proba(np.zeros((1, len(FEATURE_COLUMNS))))
            _ = detector.detect_glasses(dummy)
            logger.info("Background ML warmup complete")
        except Exception as exc:
            logger.warning("Warmup skipped: %s", exc)

    threading.Thread(target=_warmup, daemon=True).start()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def serve_home():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/api/health")
def health_check():
    conn = get_db_connection()
    db_status = "connected" if conn and conn.is_connected() else "disconnected"
    if conn:
        conn.close()
    return {"status": "ok", "mysql": db_status}


@app.get("/api/frames")
def list_frames(face_shape: str = None, size: str = None):
    """Fetch eyewear frames from MySQL, or fallback catalog if MySQL is unavailable."""
    conn = get_db_connection()
    if not conn:
        frames = FALLBACK_FRAMES
        if face_shape:
            frames = [f for f in frames if face_shape in f["recommended_shapes"]]
        if size:
            frames = [f for f in frames if f["size_category"] == size]
        return {"frames": frames}

    cursor = conn.cursor(dictionary=True)
    query = "SELECT * FROM frames WHERE 1=1"
    params = []

    if face_shape:
        query += " AND FIND_IN_SET(%s, recommended_shapes) > 0"
        params.append(face_shape)
    if size:
        query += " AND size_category = %s"
        params.append(size)

    cursor.execute(query, params)
    frames = cursor.fetchall()
    cursor.close()
    conn.close()
    return {"frames": frames}


@app.post("/api/analyze")
async def analyze_face(file: UploadFile = File(...)):
    """
    Analyze uploaded/webcam face image:
    1. Decode image with OpenCV
    2. Run MediaPipe Face Mesh (YOLO fallback) + hybrid CNN/RF classifier
    3. Query MySQL for matching frames & log the result
    """
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    scale = 1.0
    if img.shape[1] > 360:
        scale = 360.0 / img.shape[1]
        img = cv2.resize(img, (360, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)

    def _run_ml_pipeline():
        t0 = time.perf_counter()
        landmarks = detector.extract_landmarks(img)
        if landmarks is None:
            return None

        features = extract_geometric_features(landmarks)
        skin_tone = analyze_skin_tone(img, landmarks)
        frame_dimensions = compute_frame_dimensions_mm(landmarks)
        pd_ratio = round(features["pd_to_face_width_ratio"], 4)

        t_cls = time.perf_counter()
        rf_shape, cnn_shape, ab_agreement = None, None, None
        if (cnn_ort is not None or cnn_model is not None) and fusion_bundle is not None:
            bx1, by1, bx2, by2 = [int(v) for v in landmarks["bbox"]]
            face_crop = img[max(0, by1):max(0, by2), max(0, bx1):max(0, bx2)]
            if face_crop.size == 0:
                face_crop = img
            if cnn_ort is not None:
                rgb_resized = cv2.resize(face_crop, (160, 160), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
                norm = (rgb_resized.astype(np.float32) * (1.0 / 255.0) - _CNN_MEAN) / _CNN_STD
                inp = norm.transpose(2, 0, 1)[None, ...]
                logits = cnn_ort.run(None, {"input": inp})[0][0]
                exp_l = np.exp(logits - np.max(logits))
                cnn_probs = exp_l / np.sum(exp_l)
            else:
                import torch
                from PIL import Image
                pil_crop = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
                with torch.no_grad():
                    cnn_probs = torch.softmax(cnn_model(cnn_transform(pil_crop).unsqueeze(0)), dim=1).numpy()[0]
            X_geo = np.array([[features[c] for c in FEATURE_COLUMNS]])
            rf_probs = fusion_bundle["rf"].predict_proba(X_geo)[0]
            classes_list = fusion_bundle["classes"]
            cnn_shape = str(classes_list[int(np.argmax(cnn_probs))])
            rf_shape = str(classes_list[int(np.argmax(rf_probs))])
            ab_agreement = cnn_shape == rf_shape

            alpha = fusion_bundle["alpha"]
            probs = alpha * cnn_probs + (1.0 - alpha) * rf_probs
            best_idx = int(np.argmax(probs))
            detected_shape = str(classes_list[best_idx])
            confidence = round(float(probs[best_idx]), 4)
        elif classifier is not None:
            X = pd.DataFrame([features])[FEATURE_COLUMNS]
            probs = classifier.predict_proba(X)[0]
            best_idx = int(np.argmax(probs))
            detected_shape = str(classifier.classes_[best_idx])
            confidence = round(float(probs[best_idx]), 4)
        else:
            detected_shape = "Oval"
            confidence = 0.0
        classifier_ms = round((time.perf_counter() - t_cls) * 1000.0, 2)

        wearing_glasses, glasses_conf = detector.detect_glasses(img, landmarks.get("bbox"))
        head_pose = detector.estimate_head_pose(landmarks, img.shape)
        inference_ms = round((time.perf_counter() - t0) * 1000, 1)
        return (
            landmarks, features, skin_tone, frame_dimensions, pd_ratio,
            rf_shape, cnn_shape, ab_agreement, detected_shape, confidence,
            classifier_ms, wearing_glasses, glasses_conf, head_pose, inference_ms,
        )

    pipeline_out = await run_in_threadpool(_run_ml_pipeline)
    if pipeline_out is None:
        raise HTTPException(status_code=422, detail="No face detected in image")

    (
        landmarks, features, skin_tone, frame_dimensions, pd_ratio,
        rf_shape, cnn_shape, ab_agreement, detected_shape, confidence,
        classifier_ms, wearing_glasses, glasses_conf, head_pose, inference_ms,
    ) = pipeline_out

    yolo_ms = getattr(detector, "last_yolo_ms", 0.0)
    mediapipe_ms = getattr(detector, "last_mediapipe_ms", 0.0)
    drift_alert = confidence < 0.55

    TELEMETRY_BUFFER.append({
        "yolo_ms": yolo_ms,
        "mediapipe_ms": mediapipe_ms,
        "classifier_ms": classifier_ms,
        "total_ms": inference_ms,
        "confidence": confidence,
        "low_confidence_drift": drift_alert,
        "rf_shape": rf_shape,
        "cnn_shape": cnn_shape,
        "ab_agreement": ab_agreement,
    })
    if len(TELEMETRY_BUFFER) > 200:
        TELEMETRY_BUFFER.pop(0)

    rec = recommend_frames(
        detected_shape,
        pd_ratio,
        limit=5,
        features=features,
        recommended_colors=skin_tone["recommended_colors"],
    )
    recommended_size = rec["recommended_size"]
    recommended_frames = rec["frames"]

    logger.info(
        "analyze shape=%s conf=%.3f size=%s pd=%s pose=(%s,%s,%s) glasses=%s ms=%.1f int8=%s ab=%s",
        detected_shape,
        confidence,
        recommended_size,
        frame_dimensions["spec"],
        head_pose["yaw"],
        head_pose["pitch"],
        head_pose["roll"],
        wearing_glasses,
        inference_ms,
        cnn_quantized,
        ab_agreement,
    )
    if drift_alert:
        logger.warning("Low-confidence drift alert: shape=%s conf=%.3f", detected_shape, confidence)

    log_id = None
    conn = get_db_connection()
    if conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO tryon_logs (detected_face_shape, confidence, recommended_size, pd_ratio)
            VALUES (%s, %s, %s, %s)
            """,
            (detected_shape, confidence, recommended_size, pd_ratio),
        )
        log_id = cursor.lastrowid
        cursor.execute(
            """
            INSERT INTO telemetry_logs (yolo_ms, mediapipe_ms, classifier_ms, total_ms, confidence, low_confidence_drift, rf_shape, cnn_shape, ab_agreement)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (yolo_ms, mediapipe_ms, classifier_ms, inference_ms, confidence, drift_alert, rf_shape, cnn_shape, ab_agreement),
        )
        conn.commit()
        cursor.close()
        conn.close()

    def _to_orig(pt):
        return (pt[0] / scale, pt[1] / scale)

    return {
        "log_id": log_id,
        "face_shape": detected_shape,
        "confidence": confidence,
        "recommended_size": recommended_size,
        "pd_ratio": pd_ratio,
        "frame_dimensions": frame_dimensions,
        "skin_tone": skin_tone,
        "head_pose": head_pose,
        "wearing_glasses": wearing_glasses,
        "glasses_confidence": glasses_conf,
        "warning": "Eyeglasses detected — please remove your glasses for accurate try-on." if wearing_glasses else None,
        "inference_ms": inference_ms,
        "telemetry": {
            "yolo_ms": yolo_ms,
            "mediapipe_ms": mediapipe_ms,
            "classifier_ms": classifier_ms,
            "drift_alert": drift_alert,
            "quantized_int8": cnn_quantized,
            "rf_shape": rf_shape,
            "cnn_shape": cnn_shape,
            "ab_agreement": ab_agreement,
        },
        "recommended_frames": recommended_frames,
        "landmarks": {
            "left_eye_center": _to_orig(landmarks["left_eye_center"]),
            "right_eye_center": _to_orig(landmarks["right_eye_center"]),
            "nose_bridge": _to_orig(landmarks["nose_bridge"]),
            "cheek_left": _to_orig(landmarks["cheek_left"]),
            "cheek_right": _to_orig(landmarks["cheek_right"]),
        },
    }


@app.get("/api/telemetry")
def get_telemetry():
    """Return aggregated per-stage latency, A/B shadow agreement, and drift metrics."""
    if not TELEMETRY_BUFFER:
        return {
            "requests": 0,
            "drift_alerts": 0,
            "ab_agreement_rate": 1.0,
            "quantized_int8": cnn_quantized,
            "avg_yolo_ms": 0.0,
            "avg_mediapipe_ms": 0.0,
            "avg_classifier_ms": 0.0,
        }
    n = len(TELEMETRY_BUFFER)
    ab_rows = [r["ab_agreement"] for r in TELEMETRY_BUFFER if r["ab_agreement"] is not None]
    ab_rate = round(sum(1 for x in ab_rows if x) / len(ab_rows), 3) if ab_rows else 1.0
    return {
        "requests": n,
        "drift_alerts": sum(1 for r in TELEMETRY_BUFFER if r["low_confidence_drift"]),
        "ab_agreement_rate": ab_rate,
        "quantized_int8": cnn_quantized,
        "avg_yolo_ms": round(sum(r["yolo_ms"] for r in TELEMETRY_BUFFER) / n, 2),
        "avg_mediapipe_ms": round(sum(r["mediapipe_ms"] for r in TELEMETRY_BUFFER) / n, 2),
        "avg_classifier_ms": round(sum(r["classifier_ms"] for r in TELEMETRY_BUFFER) / n, 2),
    }


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    """Expose ML pipeline telemetry in Prometheus exposition format."""
    t = get_telemetry()
    lines = [
        "# HELP lenskart_inference_requests_total Total analyzed face images",
        "# TYPE lenskart_inference_requests_total counter",
        f"lenskart_inference_requests_total {t['requests']}",
        "# HELP lenskart_drift_alerts_total Low-confidence (<0.55) predictions",
        "# TYPE lenskart_drift_alerts_total counter",
        f"lenskart_drift_alerts_total {t['drift_alerts']}",
        "# HELP lenskart_ab_agreement_ratio RF vs INT8 CNN A/B shadow agreement ratio",
        "# TYPE lenskart_ab_agreement_ratio gauge",
        f"lenskart_ab_agreement_ratio {t['ab_agreement_rate']}",
        "# HELP lenskart_yolo_latency_ms Average YOLOv8n-face latency in ms",
        "# TYPE lenskart_yolo_latency_ms gauge",
        f"lenskart_yolo_latency_ms {t['avg_yolo_ms']}",
        "# HELP lenskart_mediapipe_latency_ms Average MediaPipe latency in ms",
        "# TYPE lenskart_mediapipe_latency_ms gauge",
        f"lenskart_mediapipe_latency_ms {t['avg_mediapipe_ms']}",
        "# HELP lenskart_classifier_latency_ms Average Hybrid CNN+RF classifier latency in ms",
        "# TYPE lenskart_classifier_latency_ms gauge",
        f"lenskart_classifier_latency_ms {t['avg_classifier_ms']}",
    ]
    return "\n".join(lines) + "\n"


class FrameSelectionRequest(BaseModel):
    log_id: int
    frame_id: int


@app.post("/api/tryon/select")
def select_tryon_frame(payload: FrameSelectionRequest):
    """Record the selected frame ID on an existing tryon_logs entry."""
    conn = get_db_connection()
    if not conn:
        return {"status": "skipped", "reason": "mysql_unavailable"}
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE tryon_logs SET selected_frame_id = %s WHERE id = %s",
        (payload.frame_id, payload.log_id),
    )
    conn.commit()
    cursor.close()
    conn.close()
    return {"status": "updated", "log_id": payload.log_id, "frame_id": payload.frame_id}


@app.get("/api/analytics")
def get_analytics():
    """Aggregate face-shape distribution and confidence metrics from MySQL tryon_logs."""
    conn = get_db_connection()
    if not conn:
        return {
            "total_scans": 0,
            "avg_confidence": 0.0,
            "distribution": [
                {"shape": "Oval", "pct": 34},
                {"shape": "Round", "pct": 27},
                {"shape": "Square", "pct": 22},
                {"shape": "Heart", "pct": 17},
            ],
        }
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT COUNT(*) AS total, AVG(confidence) AS avg_conf FROM tryon_logs")
    summary = cursor.fetchone() or {"total": 0, "avg_conf": 0.0}
    total = summary["total"] or 0
    avg_conf = round(float(summary["avg_conf"] or 0.0) * 100, 1)

    cursor.execute(
        "SELECT detected_face_shape AS shape, COUNT(*) AS cnt FROM tryon_logs GROUP BY detected_face_shape"
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    distribution = [
        {"shape": r["shape"], "pct": round((r["cnt"] / total) * 100) if total else 0}
        for r in rows
    ]
    return {"total_scans": total, "avg_confidence": avg_conf, "distribution": distribution}
