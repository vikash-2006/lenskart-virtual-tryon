import os
from pathlib import Path
import cv2
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from src.face_detector import FaceDetector
from src.feature_engineering import FEATURE_COLUMNS, extract_geometric_features


DATASET_DIR = Path("data/face_shape_dataset")
FEATURES_CSV = Path("data/face_shape_features.csv")
MODEL_PATH = Path("models/face_shape_classifier.pkl")


def build_feature_dataset(max_per_class: int | None = None) -> pd.DataFrame:
    """Extract geometric features from all images in DATASET_DIR."""
    detector = FaceDetector(static_image_mode=True)
    rows = []

    for class_dir in sorted(DATASET_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        image_paths = [
            p for p in class_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        if not image_paths:
            continue
        if max_per_class:
            image_paths = image_paths[:max_per_class]

        print(f"Processing {label}: {len(image_paths)} images...")
        for img_path in image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            landmarks = detector.extract_landmarks(img)
            if landmarks is None:
                continue
            feats = extract_geometric_features(landmarks)
            feats["label"] = label
            rows.append(feats)

    df = pd.DataFrame(rows)
    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CSV, index=False)
    print(f"Saved {len(df)} feature rows to {FEATURES_CSV}")
    return df


def train_and_evaluate(df: pd.DataFrame) -> None:
    """Train RandomForest and HistGradientBoosting, then save the best model."""
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, max_depth=6, random_state=42
        ),
    }

    best_name, best_model, best_f1 = None, None, -1.0
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        f1 = f1_score(y_test, preds, average="weighted")
        print(f"\n=== {name} (Weighted F1: {f1:.4f}) ===")
        print(classification_report(y_test, preds))
        if f1 > best_f1:
            best_name, best_model, best_f1 = name, model, f1

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved best model ({best_name}, F1={best_f1:.4f}) to {MODEL_PATH}")


if __name__ == "__main__":
    if FEATURES_CSV.exists():
        print(f"Loading cached features from {FEATURES_CSV}...")
        dataframe = pd.read_csv(FEATURES_CSV)
    else:
        dataframe = build_feature_dataset()
    train_and_evaluate(dataframe)
