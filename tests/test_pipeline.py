import asyncio
import io
import os
import unittest
import cv2
import numpy as np
from starlette.datastructures import UploadFile

from src.feature_engineering import FEATURE_COLUMNS, analyze_skin_tone, extract_geometric_features
from src.recommender import FALLBACK_FRAMES, classify_frame_size, recommend_frames
from backend.main import analyze_face, get_telemetry, health_check, list_frames, prometheus_metrics


class TestLenskartPipeline(unittest.TestCase):
    def test_geometric_features_and_scale_invariance(self):
        base = {
            "forehead_top": (100.0, 20.0),
            "chin": (100.0, 220.0),
            "cheek_left": (30.0, 120.0),
            "cheek_right": (170.0, 120.0),
            "jaw_left": (50.0, 180.0),
            "jaw_right": (150.0, 180.0),
            "forehead_left": (45.0, 50.0),
            "forehead_right": (155.0, 50.0),
            "left_eye_center": (70.0, 95.0),
            "right_eye_center": (130.0, 95.0),
        }
        scaled = {k: (v[0] * 2.5, v[1] * 2.5) for k, v in base.items()}
        f1 = extract_geometric_features(base)
        f2 = extract_geometric_features(scaled)
        for col in FEATURE_COLUMNS:
            self.assertAlmostEqual(f1[col], f2[col], places=5)

    def test_classify_frame_size(self):
        self.assertEqual(classify_frame_size(0.39), "Narrow")
        self.assertEqual(classify_frame_size(0.44), "Medium")
        self.assertEqual(classify_frame_size(0.48), "Wide")

    def test_fallback_frames_synced_with_assets(self):
        self.assertEqual(len(FALLBACK_FRAMES), 30)
        for frame in FALLBACK_FRAMES:
            rel_path = frame["image_path"].replace("/static/", "frontend/")
            self.assertTrue(os.path.exists(rel_path), f"Missing asset: {rel_path}")

    def test_recommend_frames_returns_matches(self):
        feats = {
            "length_to_width_ratio": 1.35,
            "jaw_to_cheek_ratio": 0.78,
            "forehead_to_jaw_ratio": 1.06,
            "pd_to_face_width_ratio": 0.44,
        }
        rec = recommend_frames("Oval", 0.44, limit=5, features=feats)
        self.assertEqual(rec["recommended_size"], "Medium")
        self.assertGreaterEqual(len(rec["frames"]), 1)
        scores = [f["match_score"] for f in rec["frames"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(60 <= s <= 99 for s in scores))

    def test_api_endpoints(self):
        health = health_check()
        self.assertEqual(health["status"], "ok")
        frames_resp = list_frames(face_shape="Oval")
        self.assertGreaterEqual(len(frames_resp["frames"]), 1)
        tel = get_telemetry()
        self.assertIn("avg_yolo_ms", tel)
        self.assertIn("ab_agreement_rate", tel)
        self.assertTrue(tel["quantized_int8"])
        prom = prometheus_metrics()
        self.assertIn("lenskart_inference_requests_total", prom)
        self.assertIn("lenskart_ab_agreement_ratio", prom)

    def test_analyze_large_image_scales_landmarks(self):
        sample_dir = "data/face_shape_dataset/Oval"
        if not os.path.isdir(sample_dir) or not os.listdir(sample_dir):
            self.skipTest("Dataset sample not present")
        first_img = sorted(os.listdir(sample_dir))[0]
        img = cv2.imread(os.path.join(sample_dir, first_img))
        big = cv2.resize(img, (1280, 960))
        _, buf = cv2.imencode(".jpg", big)
        upload = UploadFile(filename="big.jpg", file=io.BytesIO(buf.tobytes()))
        res = asyncio.run(analyze_face(upload))
        self.assertIn("inference_ms", res)
        self.assertIn("head_pose", res)
        self.assertIn("yaw", res["head_pose"])
        self.assertIn("skin_tone", res)
        self.assertIn(res["skin_tone"]["undertone"], ("Warm", "Cool"))
        self.assertIn("lighting_factor", res["skin_tone"])
        self.assertIn("frame_dimensions", res)
        self.assertIn("mm", res["frame_dimensions"]["spec"])
        self.assertIn("telemetry", res)
        self.assertIn("yolo_ms", res["telemetry"])
        self.assertTrue(res["telemetry"]["quantized_int8"])
        self.assertIn("ab_agreement", res["telemetry"])
        self.assertGreater(res["landmarks"]["nose_bridge"][0], 400)
        self.assertTrue(os.path.exists("logs/app.log"))
        self.assertGreater(os.path.getsize("logs/app.log"), 0)

    def test_custom_glasses_detector(self):
        from backend.main import detector
        pos_dir = "data/glasses_raw/glasses-noglasses/validate/glasses"
        neg_dir = "data/glasses_raw/glasses-noglasses/validate/noglasses"
        if not os.path.isdir(pos_dir) or not os.path.exists("models/glasses_detector.pt"):
            self.skipTest("Custom glasses detector or dataset not present")
        pos_img = cv2.imread(os.path.join(pos_dir, sorted(os.listdir(pos_dir))[0]))
        neg_img = cv2.imread(os.path.join(neg_dir, sorted(os.listdir(neg_dir))[0]))
        has_g, conf = detector.detect_glasses(pos_img)
        no_g, _ = detector.detect_glasses(neg_img)
        self.assertTrue(has_g)
        self.assertGreater(conf, 0.5)
        self.assertFalse(no_g)


if __name__ == "__main__":
    unittest.main()
