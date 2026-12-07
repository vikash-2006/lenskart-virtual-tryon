from pathlib import Path
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.face_detector import FaceDetector
from src.feature_engineering import FEATURE_COLUMNS, extract_geometric_features

DATASET_DIR = Path("data/face_shape_dataset")
CROPS_DIR = Path("data/face_crops")
ALIGNED_CSV = Path("data/aligned_features.csv")
CNN_WEIGHTS_PATH = Path("models/mobilenetv3_face_shape.pth")
FUSION_MODEL_PATH = Path("models/face_shape_fusion.pkl")
REPORTS_DIR = Path("reports")
CLASSES = ["Heart", "Oval", "Round", "Square"]


class FaceCropDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def build_aligned_crops_and_features() -> pd.DataFrame:
    """Crop faces using YOLOv8n-face and extract aligned geometric ratios."""
    if ALIGNED_CSV.exists():
        print(f"Loading cached aligned dataset from {ALIGNED_CSV}...")
        return pd.read_csv(ALIGNED_CSV)

    detector = FaceDetector(static_image_mode=True)
    rows = []
    for label in CLASSES:
        src_dir = DATASET_DIR / label
        dst_dir = CROPS_DIR / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        paths = sorted(
            p for p in src_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        print(f"Cropping & extracting features for {label} ({len(paths)} images)...")
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            bbox = detector.detect_face_bbox(img)
            landmarks = detector.extract_landmarks(img)
            if landmarks is None:
                continue
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                crop = img[y1:y2, x1:x2]
            else:
                crop = img
            if crop.size == 0:
                continue
            crop_resized = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_AREA)
            crop_path = dst_dir / f"{p.stem}.jpg"
            cv2.imwrite(str(crop_path), crop_resized)

            feats = extract_geometric_features(landmarks)
            feats["crop_path"] = str(crop_path)
            feats["label"] = label
            rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(ALIGNED_CSV, index=False)
    print(f"Saved {len(df)} aligned crops + features to {ALIGNED_CSV}")
    return df


def plot_feature_importance(rf_model: RandomForestClassifier) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    importances = rf_model.feature_importances_
    order = np.argsort(importances)
    plt.figure(figsize=(7, 4))
    plt.barh([FEATURE_COLUMNS[i] for i in order], importances[order], color="#2563EB")
    plt.xlabel("Random Forest Importance")
    plt.title("Geometric Feature Importance")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, title: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def train_pipeline():
    df = build_aligned_crops_and_features()
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    df["y"] = df["label"].map(label_to_idx)

    # 1. StratifiedKFold CV on geometric ratios
    X_geo = df[FEATURE_COLUMNS].values
    y_all = df["y"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_cv = RandomForestClassifier(n_estimators=300, max_depth=14, random_state=42, n_jobs=-1)
    cv_scores = cross_val_score(rf_cv, X_geo, y_all, cv=skf, scoring="f1_weighted")
    print(f"5-Fold Stratified CV Geometric RF Weighted F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Train/Val split for end-to-end CNN + Fusion
    train_idx, val_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=42, stratify=y_all
    )

    rf_model = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    rf_model.fit(X_geo[train_idx], y_all[train_idx])
    rf_val_probs = rf_model.predict_proba(X_geo[val_idx])
    rf_f1 = f1_score(y_all[val_idx], np.argmax(rf_val_probs, axis=1), average="weighted")
    print(f"Geometric RF Val Weighted F1: {rf_f1:.4f}")
    plot_feature_importance(rf_model)

    # 2. Fine-tune MobileNetV3-Small end-to-end on YOLO face crops
    train_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    paths = df["crop_path"].values
    train_ds = FaceCropDataset(paths[train_idx], y_all[train_idx], train_tf)
    val_ds = FaceCropDataset(paths[val_idx], y_all[val_idx], val_tf)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    for param in model.features[:-4].parameters():
        param.requires_grad = False
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4, weight_decay=1e-4
    )
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    if CNN_WEIGHTS_PATH.exists():
        print(f"Loading trained MobileNetV3 weights from {CNN_WEIGHTS_PATH}...")
        model.load_state_dict(torch.load(CNN_WEIGHTS_PATH, map_location="cpu"))
        model.eval()
        all_probs = []
        with torch.no_grad():
            for xb, _ in val_loader:
                all_probs.append(torch.softmax(model(xb), dim=1).numpy())
        best_probs = np.vstack(all_probs)
        best_cnn_f1 = f1_score(y_all[val_idx], np.argmax(best_probs, axis=1), average="weighted")
    else:
        best_cnn_f1, best_probs, best_state = -1.0, None, None
        for epoch in range(1, epochs + 1):
            model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            all_probs = []
            with torch.no_grad():
                for xb, _ in val_loader:
                    all_probs.append(torch.softmax(model(xb), dim=1).numpy())
            cnn_val_probs = np.vstack(all_probs)
            cnn_f1 = f1_score(y_all[val_idx], np.argmax(cnn_val_probs, axis=1), average="weighted")
            print(f"Epoch {epoch}/{epochs} — Fine-tuned MobileNetV3 Val F1: {cnn_f1:.4f}")
            if cnn_f1 > best_cnn_f1:
                best_cnn_f1 = cnn_f1
                best_probs = cnn_val_probs
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        torch.save(best_state, CNN_WEIGHTS_PATH)
        print(f"Saved best MobileNetV3 weights (F1={best_cnn_f1:.4f}) to {CNN_WEIGHTS_PATH}")

    # 3. Late Fusion (CNN probabilities + Geometric RF probabilities)
    fusion_X = np.hstack([best_probs, rf_val_probs])
    fusion_cv_scores = cross_val_score(
        LogisticRegression(max_iter=500), fusion_X, y_all[val_idx], cv=skf, scoring="f1_weighted"
    )
    print(f"\n5-Fold Stratified CV Fusion Meta-Classifier F1: {fusion_cv_scores.mean():.4f} ± {fusion_cv_scores.std():.4f}")

    # Evaluate weighted blend & save fusion bundle
    best_blend_f1, best_alpha, best_preds = -1.0, 0.7, None
    for alpha in [0.5, 0.65, 0.75, 0.85, 1.0]:
        blend = alpha * best_probs + (1.0 - alpha) * rf_val_probs
        preds = np.argmax(blend, axis=1)
        f1 = f1_score(y_all[val_idx], preds, average="weighted")
        if f1 > best_blend_f1:
            best_blend_f1, best_alpha, best_preds = f1, alpha, preds

    print(f"\n=== Hybrid Fusion (alpha={best_alpha}) Weighted F1: {best_blend_f1:.4f} ===")
    print(classification_report(y_all[val_idx], best_preds, target_names=CLASSES))
    plot_confusion_matrix(
        y_all[val_idx], best_preds, f"Hybrid CNN + Geometric Confusion Matrix (F1={best_blend_f1:.2f})"
    )

    joblib.dump({"rf": rf_model, "alpha": best_alpha, "classes": CLASSES}, FUSION_MODEL_PATH, compress=3)
    print(f"Saved fusion bundle to {FUSION_MODEL_PATH} and plots to {REPORTS_DIR}/")


if __name__ == "__main__":
    train_pipeline()
