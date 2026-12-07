import math
from typing import Any, Dict, List, Optional
from backend.db import get_db_connection


def classify_frame_size(pd_to_face_width_ratio: float) -> str:
    """Map PD-to-face-width ratio to Narrow, Medium, or Wide."""
    if pd_to_face_width_ratio < 0.42:
        return "Narrow"
    if pd_to_face_width_ratio <= 0.46:
        return "Medium"
    return "Wide"


FALLBACK_FRAMES: List[Dict[str, Any]] = [
    {"id": 1, "name": "Classic Black Wayfarer", "style": "Wayfarer", "recommended_shapes": "Round,Oval,Heart", "size_category": "Medium", "image_path": "/static/frames/wayfarer.png", "price_inr": 1999},
    {"id": 2, "name": "Gold Rim Aviator", "style": "Aviator", "recommended_shapes": "Square,Oval,Diamond", "size_category": "Wide", "image_path": "/static/frames/aviator.png", "price_inr": 2499},
    {"id": 3, "name": "Vintage Round Tortoise", "style": "Round", "recommended_shapes": "Square,Heart,Diamond", "size_category": "Narrow", "image_path": "/static/frames/round.png", "price_inr": 1799},
    {"id": 4, "name": "Sleek Matte Rectangle", "style": "Rectangle", "recommended_shapes": "Round,Oval", "size_category": "Medium", "image_path": "/static/frames/rectangle.png", "price_inr": 1599},
    {"id": 5, "name": "Chic Cat-Eye", "style": "Cat-Eye", "recommended_shapes": "Diamond,Square,Oval", "size_category": "Narrow", "image_path": "/static/frames/cateye.png", "price_inr": 2199},
    {"id": 6, "name": "Navy Blue Wayfarer", "style": "Wayfarer", "recommended_shapes": "Round,Oval,Heart", "size_category": "Wide", "image_path": "/static/frames/wayfarer_navy.png", "price_inr": 2099},
    {"id": 7, "name": "Tortoise Shell Wayfarer", "style": "Wayfarer", "recommended_shapes": "Round,Oval,Square", "size_category": "Medium", "image_path": "/static/frames/wayfarer_tortoise.png", "price_inr": 2299},
    {"id": 8, "name": "Crystal Clear Wayfarer", "style": "Wayfarer", "recommended_shapes": "Round,Oval,Heart", "size_category": "Narrow", "image_path": "/static/frames/wayfarer_crystal.png", "price_inr": 1899},
    {"id": 9, "name": "Silver Rim Aviator", "style": "Aviator", "recommended_shapes": "Square,Oval,Diamond", "size_category": "Wide", "image_path": "/static/frames/aviator_silver.png", "price_inr": 2599},
    {"id": 10, "name": "Rose Gold Aviator", "style": "Aviator", "recommended_shapes": "Heart,Oval,Diamond", "size_category": "Medium", "image_path": "/static/frames/aviator_rosegold.png", "price_inr": 2699},
    {"id": 11, "name": "Gunmetal Aviator", "style": "Aviator", "recommended_shapes": "Square,Oval", "size_category": "Wide", "image_path": "/static/frames/aviator_gunmetal.png", "price_inr": 2399},
    {"id": 12, "name": "Minimalist Gold Round", "style": "Round", "recommended_shapes": "Square,Heart,Diamond", "size_category": "Medium", "image_path": "/static/frames/round_gold.png", "price_inr": 1999},
    {"id": 13, "name": "Matte Black Round", "style": "Round", "recommended_shapes": "Square,Diamond,Oval", "size_category": "Medium", "image_path": "/static/frames/round_black.png", "price_inr": 1799},
    {"id": 14, "name": "Emerald Green Round", "style": "Round", "recommended_shapes": "Square,Heart,Oval", "size_category": "Narrow", "image_path": "/static/frames/round_emerald.png", "price_inr": 1899},
    {"id": 15, "name": "Gunmetal Rectangle", "style": "Rectangle", "recommended_shapes": "Round,Oval,Heart", "size_category": "Wide", "image_path": "/static/frames/rectangle_gunmetal.png", "price_inr": 1699},
    {"id": 16, "name": "Burgundy Rectangle", "style": "Rectangle", "recommended_shapes": "Round,Oval", "size_category": "Medium", "image_path": "/static/frames/rectangle_burgundy.png", "price_inr": 1799},
    {"id": 17, "name": "Cobalt Blue Rectangle", "style": "Rectangle", "recommended_shapes": "Round,Oval,Heart", "size_category": "Narrow", "image_path": "/static/frames/rectangle_blue.png", "price_inr": 1699},
    {"id": 18, "name": "Jet Black Cat-Eye", "style": "Cat-Eye", "recommended_shapes": "Diamond,Square,Heart", "size_category": "Medium", "image_path": "/static/frames/cateye_black.png", "price_inr": 2299},
    {"id": 19, "name": "Gold Wire Cat-Eye", "style": "Cat-Eye", "recommended_shapes": "Diamond,Oval,Heart", "size_category": "Narrow", "image_path": "/static/frames/cateye_gold.png", "price_inr": 2499},
    {"id": 20, "name": "Classic Black Clubmaster", "style": "Clubmaster", "recommended_shapes": "Round,Oval,Heart,Diamond", "size_category": "Medium", "image_path": "/static/frames/clubmaster_black.png", "price_inr": 2399},
    {"id": 21, "name": "Lenskart Air Studio Pro 1", "style": "Wayfarer", "recommended_shapes": "Round,Oval,Heart,Square", "size_category": "Medium", "image_path": "/static/frames/real_frame_1.png", "price_inr": 2499},
    {"id": 22, "name": "Lenskart Hustlr Classic 2", "style": "Rectangle", "recommended_shapes": "Round,Oval,Heart", "size_category": "Wide", "image_path": "/static/frames/real_frame_2.png", "price_inr": 2799},
    {"id": 23, "name": "Vincent Chase Sleek 3", "style": "Aviator", "recommended_shapes": "Square,Oval,Heart,Diamond", "size_category": "Wide", "image_path": "/static/frames/real_frame_3.png", "price_inr": 2199},
    {"id": 24, "name": "John Jacobs Executive 4", "style": "Round", "recommended_shapes": "Square,Heart,Oval", "size_category": "Medium", "image_path": "/static/frames/real_frame_4.png", "price_inr": 3499},
    {"id": 25, "name": "Lenskart Blu Zero 5", "style": "Wayfarer", "recommended_shapes": "Round,Oval,Square", "size_category": "Narrow", "image_path": "/static/frames/real_frame_5.png", "price_inr": 1999},
    {"id": 26, "name": "Vincent Chase Urban 6", "style": "Rectangle", "recommended_shapes": "Round,Oval,Heart", "size_category": "Medium", "image_path": "/static/frames/real_frame_6.png", "price_inr": 2299},
    {"id": 27, "name": "John Jacobs Minimal 7", "style": "Round", "recommended_shapes": "Square,Oval,Diamond", "size_category": "Narrow", "image_path": "/static/frames/real_frame_7.png", "price_inr": 3299},
    {"id": 28, "name": "Lenskart Air Flex 8", "style": "Cat-Eye", "recommended_shapes": "Heart,Oval,Diamond", "size_category": "Medium", "image_path": "/static/frames/real_frame_8.png", "price_inr": 2599},
    {"id": 29, "name": "Vincent Chase Browline 9", "style": "Clubmaster", "recommended_shapes": "Round,Oval,Heart,Square", "size_category": "Wide", "image_path": "/static/frames/real_frame_9.png", "price_inr": 2699},
    {"id": 30, "name": "Lenskart Bold Brow 10", "style": "Clubmaster", "recommended_shapes": "Round,Oval,Heart,Square", "size_category": "Medium", "image_path": "/static/frames/real_frame_10.png", "price_inr": 2899},
]


# Target facial geometry profiles [length_to_width, jaw_to_cheek, forehead_to_jaw, pd_ratio]
STYLE_PROFILES: Dict[str, List[float]] = {
    "Wayfarer": [1.28, 0.78, 1.05, 0.44],
    "Rectangle": [1.25, 0.80, 1.04, 0.44],
    "Aviator": [1.38, 0.82, 1.08, 0.45],
    "Round": [1.42, 0.85, 1.02, 0.43],
    "Cat-Eye": [1.35, 0.74, 1.12, 0.42],
    "Clubmaster": [1.34, 0.77, 1.09, 0.44],
}
SIZE_PD_TARGETS: Dict[str, float] = {"Narrow": 0.39, "Medium": 0.44, "Wide": 0.48}


def _cosine_similarity(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    return dot / (n1 * n2)


def rank_frames_by_similarity(
    frames: List[Dict[str, Any]],
    face_shape: str,
    pd_ratio: float,
    features: Optional[Dict[str, float]] = None,
    recommended_colors: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Score and sort frames using cosine similarity between facial vector and frame geometry."""
    user_vec = [
        features.get("length_to_width_ratio", 1.35) if features else 1.35,
        features.get("jaw_to_cheek_ratio", 0.78) if features else 0.78,
        features.get("forehead_to_jaw_ratio", 1.06) if features else 1.06,
        pd_ratio,
    ]
    # Normalize magnitudes so PD ratio carries balanced weight
    scale = [1.4, 0.85, 1.1, 0.45]
    u_norm = [u / s for u, s in zip(user_vec, scale)]

    ranked = []
    for frame in frames:
        base_profile = list(STYLE_PROFILES.get(frame.get("style", "Wayfarer"), [1.35, 0.78, 1.06, 0.44]))
        base_profile[3] = SIZE_PD_TARGETS.get(frame.get("size_category", "Medium"), 0.44)
        f_norm = [f / s for f, s in zip(base_profile, scale)]

        cos_sim = _cosine_similarity(u_norm, f_norm)
        shape_bonus = 0.04 if face_shape in frame.get("recommended_shapes", "") else 0.0
        size_bonus = 0.03 if frame.get("size_category") == classify_frame_size(pd_ratio) else 0.0
        color_bonus = (
            0.03
            if recommended_colors and any(c.lower() in frame.get("name", "").lower() for c in recommended_colors)
            else 0.0
        )
        match_pct = min(99, max(60, round((cos_sim * 0.90 + shape_bonus + size_bonus + color_bonus) * 100)))

        enriched = dict(frame)
        enriched["match_score"] = match_pct
        ranked.append(enriched)

    ranked.sort(key=lambda x: x["match_score"], reverse=True)
    return ranked


def recommend_frames(
    face_shape: str,
    pd_to_face_width_ratio: float,
    limit: int = 5,
    features: Optional[Dict[str, float]] = None,
    recommended_colors: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Query MySQL (or fallback catalog) and rank matching frames by cosine similarity."""
    recommended_size = classify_frame_size(pd_to_face_width_ratio)
    conn = get_db_connection()
    if conn is None:
        candidates = [f for f in FALLBACK_FRAMES if face_shape in f["recommended_shapes"]]
        if not candidates:
            candidates = list(FALLBACK_FRAMES)
        ranked = rank_frames_by_similarity(
            candidates, face_shape, pd_to_face_width_ratio, features, recommended_colors
        )
        return {"recommended_size": recommended_size, "frames": ranked[:limit]}

    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT id, name, style, recommended_shapes, size_category, image_path, price_inr
            FROM frames
            WHERE recommended_shapes LIKE %s
            """,
            (f"%{face_shape}%",),
        )
        candidates: List[Dict[str, Any]] = cursor.fetchall()
        if not candidates:
            cursor.execute("SELECT id, name, style, recommended_shapes, size_category, image_path, price_inr FROM frames")
            candidates = cursor.fetchall()

        ranked = rank_frames_by_similarity(
            candidates, face_shape, pd_to_face_width_ratio, features, recommended_colors
        )
        return {"recommended_size": recommended_size, "frames": ranked[:limit]}
    finally:
        conn.close()
