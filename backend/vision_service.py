"""
سرویس تحلیل چهره و تشخیص حس از تصویر وبکم یا سلفی (backend/vision_service.py)
---------------------------------------------------------------------------------
اجرا به صورت ۱۰۰٪ سمت سرور (بدون وابستگی به سرویس‌های خارجی):

۱. نرمال‌سازی نوری تطبیقی (LAB + CLAHE) برای وبکم‌های کم‌نور و ضدنور
۲. برش دو-مرحله‌ای ناحیه صورت با بزرگ‌نمایی ۳۸۴×۳۸۴ پیکسل
۳. استخراج ۸۰ ویژگی: ۵۲ شاخص عضلانی MediaPipe FACS + ۱۶ واحد حرکتی اکمن + ۱۲ نسبت هندسی
۴. تشخیص احساس بر اساس قوانین قوی روی ویژگی‌های چهره (بدون نیاز به دیتاسز/مدل ML)
   - شاد: لبخند بالا + چک بالابردن
   - غمگین: چابک-down + گوشه لب پایین + ابرو پایین‌inner
   - عصبانی: ابرو چین + لب فشار + دهان باز
   - تعجب: چشم باز + ابرو外ير بالا + دهان باز
   - خنثی: حالت عادی بدون علامت قوی
۵. میانگین‌گیری قرینه افقی (Flip-TTA) و burst ۵ فریمی برای پایداری وبکم زنده
"""

import base64
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.face_features import (
    ALL_FACE_FEATURE_COLS,
    create_face_landmarker,
    extract_features_from_bgr,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MOOD_FA = {
    "happy": "شاد و پرانرژی",
    "sad": "غمگین و دل‌گیر",
    "angry": "عصبانی و پرتنش",
    "surprise": "کنجکاو و هیجان‌زده",
    "neutral": "آرام و متمرکز",
}

# وزنها برای هر حس بر اساس ویژگی‌های استخراج‌شده
_RULE_WEIGHTS = {
    "happy": {
        "au12_smile": 1.0,
        "au6_cheek_squint": 0.7,
        "duchenne_joy": 0.6,
        "au15_frown": -0.8,
        "au4_brow_furrow": -0.5,
        "geo_lip_corner_drop": -0.8,
    },
    "sad": {
        "au15_frown": 1.2,
        "geo_lip_corner_drop": 0.9,
        "au1_inner_brow": 0.7,
        "au4_brow_furrow": 0.5,
        "au12_smile": -1.0,
        "au6_cheek_squint": -0.5,
    },
    "angry": {
        "au4_brow_furrow": 1.3,
        "au23_lip_press": 0.8,
        "au26_jaw_drop": 0.5,
        "au7_eye_squint": 0.5,
        "au12_smile": -0.8,
        "au6_cheek_squint": -0.4,
    },
    "surprise": {
        "au5_eye_wide": 1.2,
        "au2_outer_brow": 0.8,
        "au26_jaw_drop": 0.8,
        "au15_frown": -0.6,
        "au4_brow_furrow": -0.6,
    },
}


def _decode_frame(image_b64: str) -> Optional[np.ndarray]:
    if not image_b64:
        return None
    raw = image_b64.split(",", 1)[-1]
    try:
        img_bytes = base64.b64decode(raw)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _rule_based_mood(feats: dict) -> Tuple[str, float]:
    """
    تشخیص احساس بر اساس قوانین روی ویژگی‌های MediaPipe FACS و هندسی.
    برمی‌گرداند: (کلید حس، اطمینان ۰ تا ۱)
    """
    scores: dict[str, float] = {"neutral": 0.2}

    for mood, weights in _RULE_WEIGHTS.items():
        score = 0.0
        for feat_name, w in weights.items():
            score += feats.get(feat_name, 0.0) * w
        scores[mood] = score

    # نرمال‌سازی ساده برای اطمینان
    total_abs = sum(abs(v) for v in scores.values()) + 1e-6
    best_mood = max(scores, key=scores.get)
    best_score = scores[best_mood]

    if best_score <= 0.05:
        return "neutral", 0.35

    confidence = min(0.95, max(0.30, best_score / total_abs + 0.30))
    return best_mood, round(confidence, 2)


class FaceEmotionAnalyzer:
    def __init__(self):
        self.detector = create_face_landmarker(min_conf=0.22)
        self.classes: List[str] = ["happy", "sad", "angry", "surprise", "neutral"]
        print("[vision_service] Rule-based face emotion analyzer initialized (no dataset needed).")

    def _frame_mood(self, bgr: np.ndarray) -> Optional[Tuple[str, float, dict]]:
        """تشخیص احساس در یک فریم. برمی‌گرداند (حس، اطمینان، ویژگی‌ها) یا None اگر چهره پیدا نشد."""
        feats, _ = extract_features_from_bgr(self.detector, bgr, use_flip_tta=True)
        if feats is None:
            return None
        mood, conf = _rule_based_mood(feats)
        return mood, conf, feats

    def analyze_frames(self, frames_b64: List[str]) -> Dict:
        """
        تحلیل یک یا چند فریم (burst) و تجمیع برای نتیجه پایدار.
        """
        decoded = [bgr for bgr in (_decode_frame(f) for f in frames_b64) if bgr is not None]
        if not decoded:
            return {"face_detected": False, "message": "تصویری دریافت نشد."}

        results = []
        for bgr in decoded[:8]:
            r = self._frame_mood(bgr)
            if r is not None:
                results.append(r)

        if not results:
            return {
                "face_detected": False,
                "message": "چهره‌ای در تصویر دیده نشد؛ لطفاً صورت خود را روبه‌روی کادر و در نور مناسب قرار دهید.",
            }

        # رأی-aculty: احساس تکرارشده‌ترین + میانگین اطمینان
        from collections import Counter

        votes = [r[0] for r in results]
        majority_mood = Counter(votes).most_common(1)[0][0]
        avg_conf = round(sum(r[1] for r in results) / len(results), 2)

        # احتمالات ساده برای نمایش
        probs = {c: round((votes.count(c) / len(votes)), 3) for c in self.classes}

        return {
            "face_detected": True,
            "mood": majority_mood,
            "mood_fa": MOOD_FA.get(majority_mood, majority_mood),
            "confidence": avg_conf,
            "probabilities": probs,
            "frames_used": len(results),
        }

    def analyze_base64_image(self, image_b64: str) -> Dict:
        return self.analyze_frames([image_b64])
