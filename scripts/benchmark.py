import glob
import time
import cv2
import numpy as np
import torch
from PIL import Image

from backend.main import CNN_PATH, FUSION_PATH, cnn_model, cnn_transform, detector, fusion_bundle
from src.feature_engineering import FEATURE_COLUMNS, extract_geometric_features
from src.recommender import recommend_frames


def benchmark_resolution(base_img: np.ndarray, width: int, height: int, runs: int = 15):
    img = cv2.resize(base_img, (width, height), interpolation=cv2.INTER_AREA)
    # Match backend/main.py pre-inference downscale
    if img.shape[1] > 640:
        scale = 640.0 / img.shape[1]
        proc = cv2.resize(img, (640, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    else:
        proc = img

    # Warmup
    detector.extract_landmarks(proc)

    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        landmarks = detector.extract_landmarks(proc)
        if landmarks is None:
            continue
        feats = extract_geometric_features(landmarks)
        if cnn_model is not None and fusion_bundle is not None:
            bx1, by1, bx2, by2 = [int(v) for v in landmarks["bbox"]]
            crop = proc[max(0, by1):max(0, by2), max(0, bx1):max(0, bx2)]
            if crop.size == 0:
                crop = proc
            pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            with torch.no_grad():
                cnn_probs = torch.softmax(cnn_model(cnn_transform(pil_crop).unsqueeze(0)), dim=1).numpy()[0]
            rf_probs = fusion_bundle["rf"].predict_proba(np.array([[feats[c] for c in FEATURE_COLUMNS]]))[0]
            _ = fusion_bundle["alpha"] * cnn_probs + (1.0 - fusion_bundle["alpha"]) * rf_probs
        detector.detect_glasses(proc, landmarks.get("bbox"))
        detector.estimate_head_pose(landmarks, proc.shape)
        recommend_frames("Oval", feats["pd_to_face_width_ratio"], limit=5, features=feats)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    fps = 1000.0 / p50 if p50 > 0 else 0.0
    print(f"{width}x{height:<5} | p50: {p50:6.1f} ms | p95: {p95:6.1f} ms | Effective FPS: {fps:5.2f}")


if __name__ == "__main__":
    samples = sorted(glob.glob("data/face_shape_dataset/Oval/*.jpg"))
    if not samples:
        raise SystemExit("No sample images found in data/face_shape_dataset/Oval/")
    sample = cv2.imread(samples[0])
    print("=== End-to-End CPU Inference Benchmark (YOLO + MediaPipe + Hybrid CNN/RF + Glasses + Pose) ===")
    for w, h in [(320, 240), (640, 480), (1280, 960)]:
        benchmark_resolution(sample, w, h, runs=12)
