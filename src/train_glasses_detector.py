import shutil
from pathlib import Path
import cv2
import mediapipe as mp
from ultralytics import YOLO


RAW_DIR = Path("data/glasses_raw/glasses-noglasses")
YOLO_DIR = Path("data/glasses_yolo")
MODEL_OUT = Path("models/glasses_detector.pt")


def _compute_eye_bbox_yolo(img_bgr, face_mesh) -> tuple[float, float, float, float] | None:
    """Compute normalized YOLO (cx, cy, w, h) bounding box covering eyeglasses region."""
    res = face_mesh.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    lm = res.multi_face_landmarks[0].landmark
    # Landmarks around eyebrows, temples, and upper cheekbones
    indices = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 127, 356, 111, 340, 168]
    xs = [lm[i].x for i in indices]
    ys = [lm[i].y for i in indices]
    x1, x2 = max(0.0, min(xs) - 0.04), min(1.0, max(xs) + 0.04)
    y1, y2 = max(0.0, min(ys) - 0.04), min(1.0, max(ys) + 0.04)
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1)


def prepare_yolo_dataset() -> Path:
    """Convert glasses/noglasses images into YOLO detection format with auto-labeled eye boxes."""
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, min_detection_confidence=0.3
    )

    split_map = {"train": "train", "validate": "val"}
    for raw_split, yolo_split in split_map.items():
        img_out_dir = YOLO_DIR / "images" / yolo_split
        lbl_out_dir = YOLO_DIR / "labels" / yolo_split
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        # Positive samples (wearing glasses)
        for img_path in sorted((RAW_DIR / raw_split / "glasses").iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            bbox = _compute_eye_bbox_yolo(img, face_mesh)
            if bbox is None:
                continue
            dst_img = img_out_dir / f"pos_{img_path.name}"
            shutil.copy(img_path, dst_img)
            with open(lbl_out_dir / f"pos_{img_path.stem}.txt", "w") as f:
                f.write(f"0 {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

        # Negative samples (no glasses -> empty label file)
        for img_path in sorted((RAW_DIR / raw_split / "noglasses").iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            dst_img = img_out_dir / f"neg_{img_path.name}"
            shutil.copy(img_path, dst_img)
            (lbl_out_dir / f"neg_{img_path.stem}.txt").write_text("")

    yaml_path = YOLO_DIR / "data.yaml"
    yaml_path.write_text(
        f"path: {YOLO_DIR.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: ['eyeglasses']\n"
    )
    return yaml_path


def train_and_evaluate(yaml_path: Path):
    """Train custom YOLOv8n eyeglasses detector and print mAP@50, Precision, Recall."""
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=25,
        imgsz=160,
        batch=16,
        project="runs/glasses_yolo",
        name="exp",
        exist_ok=True,
        verbose=False,
    )
    metrics = model.val(data=str(yaml_path), imgsz=160, verbose=False)
    print("\n=== Custom YOLOv8n Eyeglasses Detector Metrics ===")
    print(f"mAP@50    : {metrics.box.map50:.4f}")
    print(f"mAP@50-95 : {metrics.box.map:.4f}")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")

    best_weights = Path("runs/glasses_yolo/exp/weights/best.pt")
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    if best_weights.exists():
        shutil.copy(best_weights, MODEL_OUT)
        print(f"Saved custom weights to {MODEL_OUT}")


if __name__ == "__main__":
    data_yaml = prepare_yolo_dataset()
    train_and_evaluate(data_yaml)
