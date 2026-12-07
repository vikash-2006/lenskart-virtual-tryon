import os
import time
from typing import Dict, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort


# Key MediaPipe Face Mesh landmark indices (468-point topology)
LANDMARK_INDICES = {
    "left_eye_outer": 33,
    "left_eye_inner": 133,
    "right_eye_inner": 362,
    "right_eye_outer": 263,
    "nose_bridge": 168,
    "nose_tip": 1,
    "forehead_top": 10,
    "forehead_left": 54,
    "forehead_right": 284,
    "cheek_left": 234,
    "cheek_right": 454,
    "jaw_left": 172,
    "jaw_right": 397,
    "mouth_left": 61,
    "mouth_right": 291,
    "chin": 152,
    "left_iris_a": 469,
    "left_iris_b": 471,
    "right_iris_a": 474,
    "right_iris_b": 476,
}


def _create_ort_session(model_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


class FaceDetector:
    """Detects faces via MediaPipe Face Mesh (lazy YOLO fallback) and glasses via ONNX Runtime."""

    def __init__(
        self,
        yolo_model_path: str = "models/yolov8n-face.pt",
        conf_threshold: float = 0.4,
        static_image_mode: bool = True,
    ):
        self.conf_threshold = conf_threshold
        self._yolo_model_path = yolo_model_path
        self.yolo = None

        glasses_onnx_path = "models/glasses_detector.onnx"
        glasses_model_path = "models/glasses_detector.pt"
        self.glasses_ort = _create_ort_session(glasses_onnx_path) if os.path.exists(glasses_onnx_path) else None
        self.glasses_yolo = None
        if self.glasses_ort is None and os.path.exists(glasses_model_path):
            from ultralytics import YOLO
            self.glasses_yolo = YOLO(glasses_model_path)

        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _ensure_yolo(self):
        if self.yolo is None:
            from ultralytics import YOLO
            if os.path.exists(self._yolo_model_path):
                self.yolo = YOLO(self._yolo_model_path)
            elif os.path.exists("yolov8n.onnx"):
                self.yolo = YOLO("yolov8n.onnx")
            else:
                self.yolo = YOLO("yolov8n.pt")

    def detect_face_bbox(self, image_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Return (x1, y1, x2, y2) of the highest-confidence face/person, or None."""
        self._ensure_yolo()
        h, w = image_bgr.shape[:2]
        results = self.yolo.predict(image_bgr, conf=self.conf_threshold, imgsz=256, verbose=False)
        if not results or len(results[0].boxes) == 0:
            return None

        boxes = results[0].boxes
        best_idx = int(boxes.conf.argmax())
        x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy().astype(int)

        # Add 10% padding so forehead/chin aren't clipped
        pad_x = int((x2 - x1) * 0.1)
        pad_y = int((y2 - y1) * 0.1)
        return (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(w, x2 + pad_x),
            min(h, y2 + pad_y),
        )

    def extract_landmarks(self, image_bgr: np.ndarray) -> Optional[Dict[str, Tuple[float, float]]]:
        """Extract key MediaPipe landmarks directly first (~12ms), falling back to YOLOv8n crop if needed."""
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = 0, 0, w, h
        crop = image_bgr

        t_m = time.perf_counter()
        res = self.face_mesh.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        mp_ms = (time.perf_counter() - t_m) * 1000.0
        self.last_yolo_ms = 0.0

        if not res.multi_face_landmarks:
            t_y = time.perf_counter()
            bbox = self.detect_face_bbox(image_bgr)
            self.last_yolo_ms = round((time.perf_counter() - t_y) * 1000.0, 2)
            if bbox is None:
                self.last_mediapipe_ms = round(mp_ms, 2)
                return None
            x1, y1, x2, y2 = bbox
            crop = image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                self.last_mediapipe_ms = round(mp_ms, 2)
                return None
            t_m2 = time.perf_counter()
            res = self.face_mesh.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            mp_ms += (time.perf_counter() - t_m2) * 1000.0

        self.last_mediapipe_ms = round(mp_ms, 2)
        if not res.multi_face_landmarks:
            return None

        lm = res.multi_face_landmarks[0].landmark
        ch, cw = crop.shape[:2]

        points: Dict[str, Tuple[float, float]] = {}
        for name, idx in LANDMARK_INDICES.items():
            points[name] = (x1 + lm[idx].x * cw, y1 + lm[idx].y * ch)

        # Compute eye centers from inner/outer corners
        points["left_eye_center"] = (
            (points["left_eye_outer"][0] + points["left_eye_inner"][0]) / 2.0,
            (points["left_eye_outer"][1] + points["left_eye_inner"][1]) / 2.0,
        )
        points["right_eye_center"] = (
            (points["right_eye_inner"][0] + points["right_eye_outer"][0]) / 2.0,
            (points["right_eye_inner"][1] + points["right_eye_outer"][1]) / 2.0,
        )

        # Derive a padded face bbox from landmarks when YOLO fast-skipped
        xs = [lm[i].x * cw + x1 for i in (234, 454, 10, 152, 54, 284, 172, 397)]
        ys = [lm[i].y * ch + y1 for i in (10, 152, 234, 454)]
        bx1, bx2 = min(xs), max(xs)
        by1, by2 = min(ys), max(ys)
        bw, bh = bx2 - bx1, by2 - by1
        points["bbox"] = (
            float(max(0, int(bx1 - bw * 0.14))),
            float(max(0, int(by1 - bh * 0.18))),
            float(min(w, int(bx2 + bw * 0.14))),
            float(min(h, int(by2 + bh * 0.10))),
        )
        return points

    def detect_glasses(
        self, image_bgr: np.ndarray, bbox: Optional[Tuple[float, float, float, float]] = None
    ) -> Tuple[bool, float]:
        """Run custom eyeglasses detector via ONNX Runtime (or PyTorch YOLO fallback) on the face crop."""
        if bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            crop = image_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if crop.size == 0:
                crop = image_bgr
        else:
            crop = image_bgr

        if self.glasses_ort is not None:
            ch, cw = crop.shape[:2]
            r = min(128.0 / ch, 128.0 / cw)
            nw, nh = max(1, int(round(cw * r))), max(1, int(round(ch * r)))
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((128, 128, 3), 114, dtype=np.uint8)
            dx, dy = (128 - nw) // 2, (128 - nh) // 2
            canvas[dy:dy + nh, dx:dx + nw] = resized
            inp = (canvas[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...]
            out = self.glasses_ort.run(None, {self.glasses_ort.get_inputs()[0].name: inp})[0]
            max_conf = float(np.max(out[0, 4, :]))
            if max_conf < 0.5:
                return False, 0.0
            return True, round(max_conf, 4)

        if self.glasses_yolo is None:
            return False, 0.0
        res = self.glasses_yolo.predict(crop, conf=0.5, imgsz=128, verbose=False)
        if not res or len(res[0].boxes) == 0:
            return False, 0.0
        max_conf = float(res[0].boxes.conf.max())
        return True, round(max_conf, 4)

    def estimate_head_pose(
        self, landmarks: Dict[str, Tuple[float, float]], image_shape: Tuple[int, ...]
    ) -> Dict[str, float]:
        """Estimate 3D head pose (yaw, pitch, roll in degrees) using cv2.solvePnP."""
        h, w = image_shape[:2]
        model_points = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, 330.0, 65.0),       # Chin
            (-225.0, -170.0, 135.0),  # Left eye outer corner
            (225.0, -170.0, 135.0),   # Right eye outer corner
            (-150.0, 150.0, 125.0),   # Left mouth corner
            (150.0, 150.0, 125.0),    # Right mouth corner
        ], dtype=np.float64)

        image_points = np.array([
            landmarks["nose_tip"],
            landmarks["chin"],
            landmarks["left_eye_outer"],
            landmarks["right_eye_outer"],
            landmarks["mouth_left"],
            landmarks["mouth_right"],
        ], dtype=np.float64)

        focal_length = float(w)
        center = (w / 2.0, h / 2.0)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        ok, rvec, _ = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}

        rmat, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        pitch, yaw, roll = [round(float(a), 1) for a in angles]
        return {"yaw": yaw, "pitch": pitch, "roll": roll}
