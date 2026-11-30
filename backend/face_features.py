"""
استخراج ویژگی‌های آناتومیک و عضلانی چهره (backend/face_features.py)
------------------------------------------------------------------
ماژول مشترک بین پایپ‌لاین آموزش (RAF-DB + AffectNet) و سرویس استنتاج زنده وبکم:
۱. نرمال‌سازی تطبیقی روشنایی تصویر در فضای رنگی LAB با الگوریتم CLAHE
۲. برش دو-مرحله‌ای ناحیه صورت (Two-Pass Tight Face ROI Crop & Zoom 384x384) برای حذف اثر فاصله کاربر از وبکم
۳. استخراج کامل ۵۲ شاخص عضلانی صورت (MediaPipe FACS Blendshapes)
۴. محاسبه ۱۶ شاخص ترکیبی متقارن واحدهای حرکتی اکمن (Action Units)
۵. محاسبه ۱۲ نسبت هندسی بی‌نیاز از مقیاس و چرخش سر (Roll-Aligned 2D/3D Landmarks)
"""

import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK_PATH = os.path.join(BASE_DIR, "ml", "models", "face_landmarker.task")

# لیست استاندارد ۵۲ شاخص عضلانی چهره در MediaPipe
CANONICAL_BLENDSHAPES: List[str] = [
    "_neutral",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]

COMPOSITE_FEATURE_NAMES: List[str] = [
    "au12_smile",
    "au6_cheek_squint",
    "duchenne_joy",
    "au15_frown",
    "au1_inner_brow",
    "au4_brow_furrow",
    "au2_outer_brow",
    "au5_eye_wide",
    "au7_eye_squint",
    "au9_nose_sneer",
    "au17_chin_raiser",
    "au23_lip_press",
    "au26_jaw_drop",
    "sad_distress_au",
    "anger_tension_au",
    "surprise_shock_au",
]

GEOMETRIC_FEATURE_NAMES: List[str] = [
    "geo_mar",
    "geo_mouth_width",
    "geo_lip_corner_drop",
    "geo_upper_lip_arch",
    "geo_ear_mean",
    "geo_inner_brow_height",
    "geo_inner_brow_dist",
    "geo_mid_brow_arch",
    "geo_outer_brow_height",
    "geo_nose_upper_lip",
    "geo_chin_drop",
    "geo_brow_slope",
]

ALL_FACE_FEATURE_COLS: List[str] = (
    CANONICAL_BLENDSHAPES + COMPOSITE_FEATURE_NAMES + GEOMETRIC_FEATURE_NAMES
)


def create_face_landmarker(min_conf: float = 0.25) -> vision.FaceLandmarker:
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=TASK_PATH),
        output_face_blendshapes=True,
        num_faces=1,
        min_face_detection_confidence=min_conf,
        min_face_presence_confidence=min_conf,
    )
    return vision.FaceLandmarker.create_from_options(options)


def enhance_face_lighting(bgr: np.ndarray) -> np.ndarray:
    """بهبود روشنایی و کنتراست محلی تصویر برای وبکم‌های کم‌نور یا ضدنور"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    # اصلاح گاما در محیط‌های بسیار تاریک یا بیش‌ازحد روشن
    if mean_l < 95.0:
        gamma = max(0.58, mean_l / 128.0)
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        l_ch = cv2.LUT(l_ch, lut)
    elif mean_l > 195.0:
        lut = np.array([((i / 255.0) ** 1.25) * 255.0 for i in range(256)], dtype=np.uint8)
        l_ch = cv2.LUT(l_ch, lut)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    # ترکیب ملایم ۷۰٪ تصویر بهینه‌شده + ۳۰٪ تصویر اصلی برای جلوگیری از نویز مصنوعی
    l_blend = cv2.addWeighted(l_eq, 0.70, l_ch, 0.30, 0)
    merged = cv2.merge((l_blend, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _detect_once(detector: vision.FaceLandmarker, bgr: np.ndarray):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return detector.detect(mp_img)


def detect_zoomed_face(
    detector: vision.FaceLandmarker,
    bgr: np.ndarray,
    target_size: int = 384,
) -> Tuple[Optional[object], Optional[np.ndarray]]:
    """
    تشخیص دو-مرحله‌ای صورت:
    ۱. یافتن محدوده دقیق صورت در فریم کامل (یا افزودن حاشیه امن برای تصاویر برش‌خورده نزدیک)
    ۲. برش ناحیه چهره با حاشیه استاندارد ۲۴٪ و بزرگ‌نمایی به ۳۸۴×۳۸۴ پیکسل برای استخراج دقیق عضلات ریز صورت
    """
    if bgr is None or bgr.size == 0:
        return None, None

    h, w = bgr.shape[:2]
    # محدود کردن ابعاد بسیار بزرگ برای سرعت بالا
    if max(h, w) > 1080:
        scale = 1080.0 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

    enhanced = enhance_face_lighting(bgr)

    # اگر تصویر خیلی کوچک است (مانند دیتاست‌های استاندارد چهره)، ابتدا حاشیه ملایم اضافه می‌کنیم تا شبکه صورت را کامل ببیند
    work_img = enhanced
    if min(h, w) < 180:
        pad = int(max(h, w) * 0.20)
        work_img = cv2.copyMakeBorder(enhanced, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        work_img = cv2.resize(work_img, (target_size, target_size), interpolation=cv2.INTER_CUBIC)

    res1 = _detect_once(detector, work_img)
    if (not res1.face_blendshapes or not res1.face_landmarks) and min(h, w) >= 180:
        # تلاش دوم با حاشیه امن برای سلفی‌های خیلی نزدیک به دوربین
        pad = int(max(h, w) * 0.22)
        padded = cv2.copyMakeBorder(enhanced, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        work_img = padded
        res1 = _detect_once(detector, work_img)

    if not res1.face_blendshapes or not res1.face_landmarks:
        return None, None

    # استخراج کادر دقیق چهره از ۴۷۸ نقطه صورت و برش استاندارد ۳۸۴×۳۸۴
    wh, ww = work_img.shape[:2]
    lms = res1.face_landmarks[0]
    xs = [lm.x * ww for lm in lms]
    ys = [lm.y * wh for lm in lms]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    box_w = max(x_max - x_min, 16.0)
    box_h = max(y_max - y_min, 16.0)
    side = max(box_w, box_h) * 1.44
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    x1 = int(round(cx - side * 0.5))
    y1 = int(round(cy - side * 0.5))
    x2 = int(round(cx + side * 0.5))
    y2 = int(round(cy + side * 0.5))

    # در صورت خروج کادر از مرز تصویر، پدینگ تکرار لبه اعمال می‌کنیم تا نسبت ابعاد صورت تغییر نکند
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - ww)
    pad_b = max(0, y2 - wh)
    if pad_l or pad_t or pad_r or pad_b:
        padded_work = cv2.copyMakeBorder(work_img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        crop = padded_work[y1 + pad_t : y2 + pad_t, x1 + pad_l : x2 + pad_l]
    else:
        crop = work_img[y1:y2, x1:x2]

    if crop.size == 0:
        return res1, work_img

    interp = cv2.INTER_CUBIC if crop.shape[0] < target_size else cv2.INTER_AREA
    zoomed = cv2.resize(crop, (target_size, target_size), interpolation=interp)
    res2 = _detect_once(detector, zoomed)
    if res2.face_blendshapes and res2.face_landmarks:
        return res2, zoomed
    return res1, zoomed


def extract_feature_dict_from_result(result) -> Dict[str, float]:
    """تبدیل خروجی MediaPipe به بردار ۸۰ ویژگی عضلانی و هندسی بی‌نیاز از مقیاس و چرخش"""
    raw_bs = {b.category_name: float(b.score) for b in result.face_blendshapes[0]}
    feats: Dict[str, float] = {}
    for name in CANONICAL_BLENDSHAPES:
        feats[name] = round(raw_bs.get(name, 0.0), 6)

    # ۱۶ شاخص ترکیبی متقارن (FACS Action Units)
    au12 = 0.5 * (feats["mouthSmileLeft"] + feats["mouthSmileRight"])
    au6 = 0.5 * (feats["cheekSquintLeft"] + feats["cheekSquintRight"])
    au15 = 0.5 * (feats["mouthFrownLeft"] + feats["mouthFrownRight"])
    au1 = feats["browInnerUp"]
    au4 = 0.5 * (feats["browDownLeft"] + feats["browDownRight"])
    au2 = 0.5 * (feats["browOuterUpLeft"] + feats["browOuterUpRight"])
    au5 = 0.5 * (feats["eyeWideLeft"] + feats["eyeWideRight"])
    au7 = 0.5 * (feats["eyeSquintLeft"] + feats["eyeSquintRight"])
    au9 = 0.5 * (feats["noseSneerLeft"] + feats["noseSneerRight"])
    au17 = feats["mouthShrugLower"]
    au23 = 0.5 * (feats["mouthPressLeft"] + feats["mouthPressRight"]) + 0.35 * (
        feats["mouthRollLower"] + feats["mouthRollUpper"]
    )
    au26 = feats["jawOpen"]

    feats["au12_smile"] = round(au12, 6)
    feats["au6_cheek_squint"] = round(au6, 6)
    feats["duchenne_joy"] = round(au12 * (0.55 + au6) + 0.25 * (feats["mouthDimpleLeft"] + feats["mouthDimpleRight"]), 6)
    feats["au15_frown"] = round(au15, 6)
    feats["au1_inner_brow"] = round(au1, 6)
    feats["au4_brow_furrow"] = round(au4, 6)
    feats["au2_outer_brow"] = round(au2, 6)
    feats["au5_eye_wide"] = round(au5, 6)
    feats["au7_eye_squint"] = round(au7, 6)
    feats["au9_nose_sneer"] = round(au9, 6)
    feats["au17_chin_raiser"] = round(au17, 6)
    feats["au23_lip_press"] = round(au23, 6)
    feats["au26_jaw_drop"] = round(au26, 6)

    feats["sad_distress_au"] = round(1.35 * au1 + 1.55 * au15 + 0.65 * au17 - 0.80 * au12 - 0.35 * au5, 6)
    feats["anger_tension_au"] = round(1.60 * au4 + 0.70 * au7 + 0.75 * au9 + 0.65 * au23 - 0.85 * au1 - 0.85 * au12, 6)
    feats["surprise_shock_au"] = round(1.35 * au5 + 1.15 * au2 + 1.25 * au26 + 0.55 * feats["mouthFunnel"] - 0.90 * au4, 6)

    # ۱۲ نسبت هندسی با حذف چرخش سر حول محور دید (Eye-Roll Alignment)
    lm = result.face_landmarks[0]
    eye_l_x, eye_l_y = lm[33].x, lm[33].y
    eye_r_x, eye_r_y = lm[263].x, lm[263].y
    dx = eye_r_x - eye_l_x
    dy = eye_r_y - eye_l_y
    iod = max(math.hypot(dx, dy), 1e-4)
    angle = -math.atan2(dy, dx)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    cx0, cy0 = 0.5 * (eye_l_x + eye_r_x), 0.5 * (eye_l_y + eye_r_y)

    def aligned_pt(idx: int) -> Tuple[float, float]:
        px = (lm[idx].x - cx0) / iod
        py = (lm[idx].y - cy0) / iod
        return (px * cos_a - py * sin_a, px * sin_a + py * cos_a)

    def dist2d(i1: int, i2: int) -> float:
        p1, p2 = aligned_pt(i1), aligned_pt(i2)
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    mouth_w = max(dist2d(61, 291), 1e-4)
    mouth_h = dist2d(13, 14)
    mar = mouth_h / mouth_w

    _, y_c_l = aligned_pt(61)
    _, y_c_r = aligned_pt(291)
    _, y_lip_top = aligned_pt(13)
    _, y_lip_bot = aligned_pt(14)
    _, y_upper_vermilion = aligned_pt(0)
    lip_center_y = 0.5 * (y_lip_top + y_lip_bot)
    # مثبت یعنی گوشه‌های لب پایین‌تر از مرکز دهان (غم/ناراحتی)، منفی یعنی لبخند
    lip_corner_drop = 0.5 * (y_c_l + y_c_r) - lip_center_y
    upper_lip_arch = lip_center_y - y_upper_vermilion

    ear_l = dist2d(159, 145) / max(dist2d(33, 133), 1e-4)
    ear_r = dist2d(386, 374) / max(dist2d(362, 263), 1e-4)
    ear_mean = 0.5 * (ear_l + ear_r)

    _, y_ib_l = aligned_pt(107)
    _, y_ib_r = aligned_pt(336)
    _, y_ie_l = aligned_pt(133)
    _, y_ie_r = aligned_pt(362)
    inner_brow_height = 0.5 * ((y_ie_l - y_ib_l) + (y_ie_r - y_ib_r))
    inner_brow_dist = dist2d(107, 336)

    _, y_mb_l = aligned_pt(105)
    _, y_mb_r = aligned_pt(334)
    _, y_eyetop_l = aligned_pt(159)
    _, y_eyetop_r = aligned_pt(386)
    mid_brow_arch = 0.5 * ((y_eyetop_l - y_mb_l) + (y_eyetop_r - y_mb_r))

    _, y_ob_l = aligned_pt(70)
    _, y_ob_r = aligned_pt(300)
    outer_brow_height = 0.5 * ((aligned_pt(33)[1] - y_ob_l) + (aligned_pt(263)[1] - y_ob_r))

    nose_upper_lip = dist2d(1, 0)
    chin_drop = dist2d(13, 152)
    # شیب ابرو: در غم ابروی داخلی بالا می‌رود (مثبت)، در خشم ابروی داخلی پایین می‌آید (منفی)
    brow_slope = inner_brow_height - outer_brow_height

    feats["geo_mar"] = round(mar, 6)
    feats["geo_mouth_width"] = round(mouth_w, 6)
    feats["geo_lip_corner_drop"] = round(lip_corner_drop, 6)
    feats["geo_upper_lip_arch"] = round(upper_lip_arch, 6)
    feats["geo_ear_mean"] = round(ear_mean, 6)
    feats["geo_inner_brow_height"] = round(inner_brow_height, 6)
    feats["geo_inner_brow_dist"] = round(inner_brow_dist, 6)
    feats["geo_mid_brow_arch"] = round(mid_brow_arch, 6)
    feats["geo_outer_brow_height"] = round(outer_brow_height, 6)
    feats["geo_nose_upper_lip"] = round(nose_upper_lip, 6)
    feats["geo_chin_drop"] = round(chin_drop, 6)
    feats["geo_brow_slope"] = round(brow_slope, 6)

    return feats


def extract_features_from_bgr(
    detector: vision.FaceLandmarker,
    bgr: np.ndarray,
    use_flip_tta: bool = False,
) -> Tuple[Optional[Dict[str, float]], Optional[np.ndarray]]:
    """استخراج بردار ۸۰ ویژگی از تصویر BGR با امکان میانگین‌گیری قرینه افقی (Flip-TTA)"""
    res, zoomed = detect_zoomed_face(detector, bgr)
    if res is None:
        return None, None

    feats = extract_feature_dict_from_result(res)
    if use_flip_tta and zoomed is not None:
        flipped = cv2.flip(zoomed, 1)
        res_f = _detect_once(detector, flipped)
        if res_f.face_blendshapes and res_f.face_landmarks:
            feats_f = extract_feature_dict_from_result(res_f)
            # نگاشت قرینه چپ و راست برای دقت حداکثری در زوایای جانبی نور و سر
            paired_feats: Dict[str, float] = {}
            for k, v in feats.items():
                if "Left" in k:
                    mirror_k = k.replace("Left", "Right")
                elif "Right" in k:
                    mirror_k = k.replace("Right", "Left")
                else:
                    mirror_k = k
                paired_feats[k] = round(0.5 * (v + feats_f.get(mirror_k, v)), 6)
            return paired_feats, zoomed

    return feats, zoomed
