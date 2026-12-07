import math
from typing import Any, Dict, Tuple
import cv2
import numpy as np


FEATURE_COLUMNS = [
    "length_to_width_ratio",
    "jaw_to_cheek_ratio",
    "forehead_to_jaw_ratio",
    "chin_angle",
    "pd_to_face_width_ratio",
]


def _dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _angle_degrees(
    a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]
) -> float:
    """Compute angle ABC in degrees."""
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
    norm_product = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm_product < 1e-6:
        return 0.0
    cosine = np.clip(np.dot(ba, bc) / norm_product, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def extract_geometric_features(landmarks: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
    """Compute scale-invariant geometric ratios and chin angle from facial landmarks."""
    face_length = _dist(landmarks["forehead_top"], landmarks["chin"])
    cheek_width = max(_dist(landmarks["cheek_left"], landmarks["cheek_right"]), 1e-6)
    jaw_width = max(_dist(landmarks["jaw_left"], landmarks["jaw_right"]), 1e-6)
    forehead_width = _dist(landmarks["forehead_left"], landmarks["forehead_right"])
    pd = _dist(landmarks["left_eye_center"], landmarks["right_eye_center"])

    return {
        "length_to_width_ratio": face_length / cheek_width,
        "jaw_to_cheek_ratio": jaw_width / cheek_width,
        "forehead_to_jaw_ratio": forehead_width / jaw_width,
        "chin_angle": _angle_degrees(
            landmarks["jaw_left"], landmarks["chin"], landmarks["jaw_right"]
        ),
        "pd_to_face_width_ratio": pd / cheek_width,
    }


def compute_frame_dimensions_mm(landmarks: Dict[str, Tuple[float, float]]) -> Dict[str, Any]:
    """Calibrate pixels-to-mm using average human iris diameter (11.7 mm) to compute Lens-Bridge-Temple mm."""
    left_iris_px = _dist(landmarks["left_iris_a"], landmarks["left_iris_b"]) if "left_iris_a" in landmarks else 0.0
    right_iris_px = _dist(landmarks["right_iris_a"], landmarks["right_iris_b"]) if "right_iris_a" in landmarks else 0.0
    iris_px = (left_iris_px + right_iris_px) / 2.0

    cheek_px = max(_dist(landmarks["cheek_left"], landmarks["cheek_right"]), 1e-6)
    # Fallback to 138 mm average bizygomatic width if iris landmarks are unavailable
    mm_per_px = (11.7 / iris_px) if iris_px > 2.0 else (138.0 / cheek_px)

    pd_px = _dist(landmarks["left_eye_center"], landmarks["right_eye_center"])
    pd_mm = int(np.clip(round(pd_px * mm_per_px), 54, 74))

    inner_eye_px = _dist(landmarks["left_eye_inner"], landmarks["right_eye_inner"])
    bridge_mm = int(np.clip(round(inner_eye_px * mm_per_px * 0.55), 15, 22))

    face_width_mm = cheek_px * mm_per_px
    lens_mm = int(np.clip(round((face_width_mm - bridge_mm - 14.0) / 2.0), 46, 58))
    temple_mm = 135 if face_width_mm < 130 else (145 if face_width_mm > 144 else 140)

    return {
        "pd_mm": pd_mm,
        "lens_width_mm": lens_mm,
        "bridge_width_mm": bridge_mm,
        "temple_length_mm": temple_mm,
        "spec": f"{lens_mm}-{bridge_mm}-{temple_mm} mm",
        "calibrated_by": "iris" if iris_px > 2.0 else "face_width",
    }


def analyze_skin_tone(
    image_bgr: np.ndarray, landmarks: Dict[str, Tuple[float, float]]
) -> Dict[str, Any]:
    """Classify Warm vs. Cool skin undertone and lighting level using CIE LAB on cheek/forehead patches."""
    h, w = image_bgr.shape[:2]
    cx_l = (landmarks["cheek_left"][0] + landmarks["nose_bridge"][0]) / 2.0
    cx_r = (landmarks["cheek_right"][0] + landmarks["nose_bridge"][0]) / 2.0
    cy = (landmarks["cheek_left"][1] + landmarks["nose_bridge"][1]) / 2.0
    fx, fy = landmarks["forehead_top"][0], (landmarks["forehead_top"][1] + landmarks["nose_bridge"][1]) / 2.0

    l_vals, b_vals = [], []
    for px, py in [(cx_l, cy), (cx_r, cy), (fx, fy)]:
        ix, iy = int(np.clip(px, 6, w - 7)), int(np.clip(py, 6, h - 7))
        patch = image_bgr[iy - 5:iy + 6, ix - 5:ix + 6]
        if patch.size > 0:
            lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
            l_vals.append(float(np.mean(lab[:, :, 0])))
            b_vals.append(float(np.mean(lab[:, :, 2])))

    mean_l = float(np.mean(l_vals)) if l_vals else 145.0
    mean_b = float(np.mean(b_vals)) if b_vals else 135.0
    lighting_factor = round(float(np.clip(mean_l / 150.0, 0.60, 1.25)), 2)

    if mean_b > 136.0:
        return {
            "undertone": "Warm",
            "lab_b": round(mean_b, 1),
            "lab_l": round(mean_l, 1),
            "lighting_factor": lighting_factor,
            "recommended_colors": ["Gold", "Tortoise", "Rose Gold", "Emerald", "Burgundy"],
        }
    return {
        "undertone": "Cool",
        "lab_b": round(mean_b, 1),
        "lab_l": round(mean_l, 1),
        "lighting_factor": lighting_factor,
        "recommended_colors": ["Silver", "Black", "Gunmetal", "Navy", "Crystal"],
    }
