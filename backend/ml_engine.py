"""
موتور هوشمند پیشنهاد فیلم، تحلیل دیدگاه تماشاگران و مشاور گفتگو (backend/ml_engine.py)
"""

import os
import re
from typing import Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

from ml.persian_nlp import contains_persian, normalize_persian, preprocess_persian_sentiment

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "ml", "models")

MOOD_KEYS = ["happy", "sad", "angry", "surprise", "neutral"]

MOOD_TITLES_FA = {
    "happy": "پرانرژی و سرخوش",
    "sad": "نیازمند آرامش و امید",
    "angry": "پرهیجان و تخلیه انرژی",
    "surprise": "کنجکاو و رازآلود",
    "neutral": "متعادل و سینمایی",
}

GENRE_FA = {
    "drama": "درام",
    "comedy": "کمدی",
    "action": "اکشن",
    "sci-fi": "علمی‌تخیلی",
    "thriller": "هیجان‌انگیز",
    "mystery": "معمایی",
    "animation": "انیمیشن",
    "adventure": "ماجراجویی",
    "crime": "جنایی",
    "romance": "عاشقانه",
    "biography": "زندگی‌نامه‌ای",
    "music": "موسیقایی",
    "fantasy": "فانتزی",
    "family": "خانوادگی",
    "history": "تاریخی",
    "war": "جنگی",
}

MOOD_GENRE_WEIGHTS = {
    "happy": {"comedy": 1.0, "adventure": 0.92, "animation": 0.88, "music": 0.82, "romance": 0.78},
    "sad": {"animation": 0.90, "comedy": 0.84, "drama": 0.82, "biography": 0.86, "adventure": 0.78},
    "angry": {"action": 1.0, "thriller": 0.85, "crime": 0.84, "comedy": 0.76, "adventure": 0.80},
    "surprise": {"mystery": 1.0, "sci-fi": 0.94, "thriller": 0.92, "crime": 0.80, "fantasy": 0.78},
    "neutral": {"drama": 0.94, "biography": 0.88, "crime": 0.86, "sci-fi": 0.86, "adventure": 0.84},
}

CURATOR_NOTES = {
    "happy": "ریتم پرانرژی، کارگردانی سرزنده و لحظات درخشان این اثر، حال خوب امشبت را دوچندان می‌کند.",
    "sad": "وقتی ذهن خسته است، یک روایت گرم، انسانی و امیدبخش بهترین همراه است تا بدون تلخی اضافه حالت را روشن‌تر کند.",
    "angry": "ضرباهنگ تند و درگیرکننده‌ی این فیلم تمام تنش و شلوغی ذهنی روزانه را با هیجانی خالص جابه‌جا می‌کند.",
    "surprise": "تعلیق هوشمندانه و گره‌گشایی‌های غیرمنتظره داستان، ذهنت را تا آخرین سکانس کاملاً درگیر نگه می‌دارد.",
    "neutral": "اثری خوش‌ساخت، تحسین‌شده و با کارگردانی دقیق که برای یک شب سینمایی باکیفیت انتخابی مطمئن است.",
}

# کلمات قوی منفی و مثبت برای لایه تصحیح قاعده‌محور
_SENTIMENT_STRONG_NEG = {
    "افتضاح", "افتضاحه", "مزخرف", "مزخرفه", "چرت", "مسخره", "اشغال", "آشغال",
    "زباله", "سم", "کسل", "خستهکننده", "حوصلهسربر", "کشدار", "خواباور",
    "ضعیف", "ابکی", "آبکی", "کلیشهای", "لوس", "بینمک", "بیمزه", "پشیمون",
    "پشیمان", "پشیمونم", "سردرد", "زجراور", "زجرآور", "فاجعه", "ناامیدکننده",
    "ملالت", "بیهوده", "بیخود", "مصنوعی", "شلخته", "گیجکننده", "بدترین",
    "پشیمان شدم",
}
_SENTIMENT_STRONG_POS = {
    "شاهکار", "فوقالعاده", "بیظیر", "بینظیر", "محشر", "عالی", "درخشان",
    "میخکوب", "دلنشین", "امیدبخش", "خوشساخت", "دیدنی", "معرکه", "استثنایی",
    "جادویی", "تاثیرگذار", "ماندگار", "لذتبخش", "درجهیک", "بی‌نظیر", "فوق‌العاده",
    "عالیه", "خوبه", "خوشحال", "خوش", "دوستش داشتم", "توصیه می‌کنم", "پیشنهاد می‌کنم",
    "بسیار خوب", "عالی بود", "قشنگ بود", "قشنگ", "سرگرم", "عالیه", "بهتر از انتظار",
}

# الگوهای negation واضح فارسی که احتمالاً مدل ML فوت می‌کند
# pattern: [positve_word] + [not] → negative (مثل «خوب نبود» = not good)
_SENTIMENT_POS_NEG_PATTERNS = [
    r"خوب\s+نبود|خوبی\s+نبود|عالی\s+نبود|قشنگ\s+نبود",
    r"دوست\s+نداشتم|دوستش\s+نداشتم",
    r"خوشم\s+نیومد|خوشم\s+نیامد",
    r"ارزش\s+ندارد|ارزش\s+نداشت",
]
# pattern: [negative_word] + [not] → positive (مثل «بد نبود» = not bad = positive)
_SENTIMENT_NEG_POS_PATTERNS = [
    r"بد\s+نبود|ن'édition\s+نشد",
]
# الگوهای منفی صریح دیگر
_SENTIMENT_PURE_NEG_PATTERNS = [
    r"نخ‌واستم|نخاستم",
    r"پیشنهاد\s+نمی\s*کنم|نمیدم",
    r"پشیمان\s+شدم|پشیمانم",
    r"وقت\s+تلف|حیف\s+وقت|خوابم\s+برد",
    r"بی\s+معنی|بی\s+ارزش|بی\s+ضرر|بی\s+فایده",
]


def _rule_based_sentiment_correction(txt: str, ml_sentiment: str, ml_confidence: float) -> str:
    """
    لایه تصحیح قاعده‌محور روی خروجی مدل ML.
    اگر متن شامل علامت‌های قوی منفی/مثبت است و مدل اشتباه زده، تصحیح می‌کند.
    """
    low = txt.lower()
    tokens = low.split()

    # تطابق fragmentos (برای Worte بعدی مثل خوشحالم/خوشحال)
    def has_word(word_list):
        return any(w in tok for w in word_list for tok in tokens)

    has_strong_neg = has_word(_SENTIMENT_STRONG_NEG)
    has_strong_pos = has_word(_SENTIMENT_STRONG_POS)

    # الگوهای negation
    pos_neg_found = any(re.search(p, low) for p in _SENTIMENT_POS_NEG_PATTERNS)   # خوب نبود → negative
    neg_pos_found = any(re.search(p, low) for p in _SENTIMENT_NEG_POS_PATTERNS)   # بد عدم → positive
    pure_neg_found = any(re.search(p, low) for p in _SENTIMENT_PURE_NEG_PATTERNS) # pure negative signals

    # اگر کلمه مثبت قوی بلافاصله قبل از negation قرار گرفته → منفی (مثل «قشنگ نبود»)
    strong_pos_negated = any(
        re.search(rf"\b{w}\s+(نبود|نیست|نبودش)\b", low)
        for w in _SENTIMENT_STRONG_POS
    )

    # الگو «نه ... نه ...» (هر دو منفی نیستند -> خنثی)
    neither_nor = bool(re.search(r"نه\s+\w+\s+نه\s+\w+", low))

    # اگر مدل گفت مثبت اما متن negation مثبت-منفی دارد → منفی
    if ml_sentiment == "positive":
        if pos_neg_found or pure_neg_found:
            return "negative"
        # اگر هیچ کلمه مثبت قوی نداریم و güven ML پایین است → خنثی
        if not has_strong_pos and ml_confidence < 0.65:
            return "neutral"

    # اگر مدل گفت منفی اما متن از کلمات مثبت قوی استفاده کرده → مثبت
    if ml_sentiment == "negative":
        if has_strong_pos and not has_strong_neg and not strong_pos_negated:
            return "positive"
        if neg_pos_found:
            return "positive"  # «بد عدم» = not bad = positive
        if neither_nor:
            return "neutral"
        if not has_strong_neg and ml_confidence < 0.65:
            return "neutral"

    # اگر مدل گفت خنثی اما متن قوی مثبت/منفی دارد → croy به متن
    if ml_sentiment == "neutral":
        if has_strong_pos and not has_strong_neg and not strong_pos_negated:
            return "positive"
        if has_strong_neg and not has_strong_pos:
            return "negative"
        if neg_pos_found:
            return "positive"
        if pos_neg_found or pure_neg_found:
            return "negative"

    return ml_sentiment


def _normalize_en_text(text: str) -> str:
    """نرمال‌سازی ساده انگلیسی برای بررسی کلمات کلیدی"""
    s = re.sub(r"http\S+|www\.\S+", " ", text.lower())
    s = re.sub(r"@\w+|#", " ", s)
    s = re.sub(r"[^a-z0-9\s!?.,']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class SekansIntelligence:
    def __init__(self):
        self.sent_fa = joblib.load(os.path.join(MODELS_DIR, "sentiment_fa.joblib"))
        self.sent_en = joblib.load(os.path.join(MODELS_DIR, "sentiment_en.joblib"))
        self.text_mood = joblib.load(os.path.join(MODELS_DIR, "text_mood_clf.joblib"))
        self.qual_bundle = joblib.load(os.path.join(MODELS_DIR, "quality_predictor.joblib"))
        self.rec_bundle = joblib.load(os.path.join(MODELS_DIR, "recommender.joblib"))

        self.catalog_idx = {m["id"]: i for i, m in enumerate(self.rec_bundle["catalog"])}
        self.sessions: Dict[str, Dict] = {}

    def analyze_sentiment(self, comment: str) -> Dict:
        """تحلیل احساس سه‌کلاسه (مثبت / منفی / خنثی) با دقت کالیبره‌شده برای هر دو زبان"""
        txt = (comment or "").strip()
        if not txt:
            return {"sentiment": "neutral", "label_fa": "دیدگاه تماشاگر", "confidence": 0.5,
                    "prob_positive": 0.0, "prob_negative": 0.0, "prob_neutral": 1.0}

        is_persian = contains_persian(txt)

        if is_persian:
            proc = preprocess_persian_sentiment(txt)
            proba = self.sent_fa.predict_proba([proc])[0]
            classes = list(self.sent_fa.classes_)
        else:
            clean_txt = _normalize_en_text(txt)
            proba = self.sent_en.predict_proba([clean_txt])[0]
            classes = list(self.sent_en.classes_)

        pmap = {c: float(p) for c, p in zip(classes, proba)}
        prob_pos = pmap.get("positive", 0.0)
        prob_neg = pmap.get("negative", 0.0)
        prob_neu = pmap.get("neutral", 0.0)

        best_ml = max(pmap, key=pmap.get)
        ml_confidence = float(pmap[best_ml])

        # لایه تصحیح قاعده‌محور
        best = _rule_based_sentiment_correction(txt, best_ml, ml_confidence)
        if best != best_ml:
            ml_confidence = max(ml_confidence, 0.55)

        label_fa = {"positive": "نظر مثبت", "negative": "نظر منفی", "neutral": "نظر خنثی"}[best]
        return {
            "sentiment": best,
            "label_fa": label_fa,
            "confidence": round(float(ml_confidence), 2),
            "prob_positive": round(prob_pos, 3),
            "prob_negative": round(prob_neg, 3),
            "prob_neutral": round(prob_neu, 3),
        }

    def predict_mood_from_text_or_vibe(
        self,
        text: Optional[str] = None,
        vibe_answers: Optional[Dict[str, str]] = None,
        face_probs: Optional[Dict[str, float]] = None,
    ) -> Dict:
        components = []

        if face_probs:
            components.append((0.50, {k: float(face_probs.get(k, 0.0)) for k in MOOD_KEYS}))

        if text and text.strip():
            norm = normalize_persian(text)
            probs = self.text_mood.predict_proba([norm])[0]
            pmap = {cls: float(p) for cls, p in zip(self.text_mood.classes_, probs)}
            components.append((0.40, pmap))

        if vibe_answers:
            scores = {m: 0.10 for m in MOOD_KEYS}
            e_map = {
                "joyful": {"happy": 0.58, "surprise": 0.12},
                "calm_low": {"sad": 0.58, "neutral": 0.18},
                "intense": {"angry": 0.60, "surprise": 0.12},
                "curious": {"surprise": 0.60, "neutral": 0.12},
                "balanced": {"neutral": 0.58, "happy": 0.12},
            }
            c_map = {
                "feel_good": {"happy": 0.50, "sad": 0.22},
                "comfort": {"sad": 0.55, "neutral": 0.15},
                "adrenaline": {"angry": 0.55, "surprise": 0.15},
                "mystery_twist": {"surprise": 0.58, "neutral": 0.12},
                "masterpiece": {"neutral": 0.52, "sad": 0.12},
            }
            energy = (vibe_answers.get("energy") or "").strip()
            craving = (vibe_answers.get("craving") or "").strip()
            if energy in e_map:
                for k, v in e_map[energy].items():
                    scores[k] += v
            if craving in c_map:
                for k, v in c_map[craving].items():
                    scores[k] += v
            s_tot = sum(scores.values())
            components.append((0.30, {k: v / s_tot for k, v in scores.items()}))

        if not components:
            return {"mood": "neutral", "mood_title_fa": MOOD_TITLES_FA["neutral"], "confidence": 0.85}

        w_sum = sum(w for w, _ in components)
        merged = {m: 0.0 for m in MOOD_KEYS}
        for w, pmap in components:
            for m in MOOD_KEYS:
                merged[m] += (w / w_sum) * pmap.get(m, 0.0)

        best = max(merged, key=merged.get)
        return {
            "mood": best,
            "mood_title_fa": MOOD_TITLES_FA[best],
            "confidence": round(float(merged[best]), 2),
            "probabilities": {k: round(v, 3) for k, v in merged.items()},
        }

    def _quality_score(self, movie: Dict) -> float:
        # Rule-based quality score (no sklearn pipeline dependency — avoids
        # version-mismatch crashes on pickled SimpleImputer / Pipeline objects)
        rating = float(movie.get("rating", 8.0) or 8.0)
        vote_count = float(movie.get("vote_count", 5000) or 5000)
        popularity = float(movie.get("popularity", 60.0) or 60.0)
        runtime = float(movie.get("runtime", 120) or 120)

        # Rating component (0–1)
        rating_score = min(rating / 9.5, 1.0)

        # Popularity component (log-scaled, 0–1)
        import math
        pop_score = min(math.log1p(popularity) / math.log1p(500.0), 1.0)

        # Vote count component (log-scaled, 0–1)
        vote_score = min(math.log1p(vote_count) / math.log1p(100000.0), 1.0)

        # Runtime sanity (penalize extremely short/long, 0–1)
        rt_score = 1.0 - abs(runtime - 120) / 200.0
        rt_score = max(0.0, min(1.0, rt_score))

        return float(0.4 * rating_score + 0.3 * pop_score + 0.2 * vote_score + 0.1 * rt_score)

    def build_reason_fa(
        self,
        movie: Dict,
        mood: str,
        second_mood: Optional[str] = None,
        seed_title_fa: Optional[str] = None,
    ) -> str:
        genres_fa = " و ".join(GENRE_FA.get(g, g) for g in movie.get("genres", [])[:2])
        if second_mood:
            return (
                f"انتخابی هوشمندانه برای تماشای دونفره؛ ترکیب فضای {genres_fa} در «{movie['title_fa']}» "
                f"نقطه اشتراک دقیقی میان حال‌وهوای هر دوی شماست."
            )
        if seed_title_fa:
            return (
                f"به خاطر شباهت اتمسفر داستانی و ساختار {genres_fa} با «{seed_title_fa}»، "
                f"این فیلم همان حس درگیرکننده را با روایتی تازه برایت زنده می‌کند."
            )
        base = CURATOR_NOTES.get(mood, CURATOR_NOTES["neutral"])
        return f"{base} ترکیب استادانه {genres_fa} در مدت {movie.get('runtime', 120)} دقیقه، آن را به انتخابی ایده‌آل برای امشب تبدیل کرده است."

    def recommend(
        self,
        movies: List[Dict],
        mood: str = "neutral",
        second_mood: Optional[str] = None,
        max_runtime: Optional[int] = None,
        genre: Optional[str] = None,
        seed_movie_id: Optional[int] = None,
        exclude_ids: Optional[List[int]] = None,
        sentiment_ratios: Optional[Dict[int, float]] = None,
        seed_title_fa: Optional[str] = None,
        limit: int = 12,
    ) -> List[Dict]:
        mood = mood if mood in MOOD_KEYS else "neutral"
        if second_mood and second_mood not in MOOD_KEYS:
            second_mood = None
        excl = set(exclude_ids or [])
        sim_mat = self.rec_bundle["sim_matrix"]
        seed_idx = self.catalog_idx.get(seed_movie_id) if seed_movie_id else None

        def single_fit(m_obj: Dict, target: str) -> float:
            direct = 1.0 if target in m_obj.get("moods", []) else 0.32
            gw = MOOD_GENRE_WEIGHTS.get(target, {})
            g_score = max([gw.get(g.lower(), 0.38) for g in m_obj.get("genres", [])] or [0.38])
            return 0.65 * direct + 0.35 * g_score

        ranked = []
        for m in movies:
            mid = m["id"]
            if mid in excl:
                continue
            if max_runtime and int(m.get("runtime") or 120) > max_runtime:
                continue
            if genre and genre != "all":
                if genre.lower() not in [g.lower() for g in m.get("genres", [])]:
                    continue

            f1 = single_fit(m, mood)
            if second_mood:
                f2 = single_fit(m, second_mood)
                mood_fit = (2 * f1 * f2) / max(f1 + f2, 1e-6)
            else:
                mood_fit = f1

            sim_score = 0.5
            c_idx = self.catalog_idx.get(mid)
            if seed_idx is not None and c_idx is not None:
                if mid == seed_movie_id:
                    continue
                sim_score = float(sim_mat[seed_idx, c_idx])

            qual = self._quality_score(m)
            rating_norm = min(float(m.get("rating", 8.0)) / 9.5, 1.0)
            audience_pos = (sentiment_ratios or {}).get(mid, 0.90)

            if seed_idx is not None:
                score = 0.46 * sim_score + 0.24 * mood_fit + 0.18 * rating_norm + 0.12 * qual
            else:
                score = 0.50 * mood_fit + 0.24 * rating_norm + 0.16 * qual + 0.10 * audience_pos

            match_pct = int(np.clip(round(64 + score * 35), 72, 99))
            ranked.append({
                **m,
                "match_percent": match_pct,
                "reason_fa": self.build_reason_fa(m, mood, second_mood, seed_title_fa),
                "_score": score,
            })

        ranked.sort(key=lambda x: (x["_score"], x.get("rating", 0)), reverse=True)
        for r in ranked:
            r.pop("_score", None)
        return ranked[:limit]

    def concierge_chat(
        self,
        session_id: str,
        message: str,
        movies: List[Dict],
        sentiment_ratios: Dict[int, float],
    ) -> Dict:
        if len(self.sessions) > 5000:
            # پاک‌سازی ایمن برای جلوگیری از رشد بی‌رویه حافظه در ترافیک بالا
            for key in list(self.sessions.keys())[: len(self.sessions) - 4000]:
                self.sessions.pop(key, None)

        state = self.sessions.setdefault(session_id, {
            "mood": "neutral",
            "second_mood": None,
            "max_runtime": None,
            "genre": None,
            "seen_ids": [],
        })
        msg = (message or "").strip()
        ask_more = any(w in msg for w in ["یکی دیگه", "فیلم دیگه", "جدید بده", "تکراری", "عوض کن", "بعدی"])

        mood_kw = {
            "شاد": "happy", "خوشحال": "happy", "پرانرژی": "happy", "سرحال": "happy",
            "غمگین": "sad", "ناراحت": "sad", "دلگیر": "sad", "خسته": "sad",
            "عصبانی": "angry", "عصبی": "angry", "کلافه": "angry",
            "متعجب": "surprise", "کنجکاو": "surprise", "معمایی": "surprise",
            "معمولی": "neutral", "آروم": "neutral", "متعادل": "neutral",
        }
        found_moods = []
        for k, v in mood_kw.items():
            if k in msg and v not in found_moods:
                found_moods.append(v)

        if len(found_moods) >= 2 and any(w in msg for w in ["دوست", "پارتنر", "همسر", "دونفر", "دو نفر", "جمع"]):
            state["mood"], state["second_mood"] = found_moods[0], found_moods[1]
        elif not ask_more and len(msg) > 3:
            p = self.predict_mood_from_text_or_vibe(text=msg)
            if p["confidence"] >= 0.36:
                state["mood"] = p["mood"]
                state["second_mood"] = None

        m_rt = re.search(r"زیر\s*(\d{2,3})\s*دقیقه", msg)
        if m_rt:
            state["max_runtime"] = int(m_rt.group(1))
        elif any(w in msg for w in ["کوتاه", "وقت کم", "زود تموم"]):
            state["max_runtime"] = 110

        genre_kw = {
            "کمدی": "comedy", "طنز": "comedy", "خنده": "comedy",
            "اکشن": "action", "هیجانی": "action",
            "معمایی": "mystery", "رازآلود": "mystery", "جنایی": "crime",
            "علمی تخیلی": "sci-fi", "علمی‌تخیلی": "sci-fi", "فضایی": "sci-fi",
            "انیمیشن": "animation", "درام": "drama", "عاشقانه": "romance",
        }
        for gk, gv in genre_kw.items():
            if gk in msg:
                state["genre"] = gv
                break

        seed_movie = None
        if any(w in msg for w in ["شبیه", "مثل", "سبک", "مانند"]):
            low = msg.lower()
            for m in movies:
                if m["title_fa"] in msg or m["title"].lower() in low:
                    seed_movie = m
                    break

        recs = self.recommend(
            movies=movies,
            mood=state["mood"],
            second_mood=state["second_mood"],
            max_runtime=state["max_runtime"],
            genre=state["genre"],
            seed_movie_id=seed_movie["id"] if seed_movie else None,
            seed_title_fa=seed_movie["title_fa"] if seed_movie else None,
            exclude_ids=state["seen_ids"] if ask_more else [],
            sentiment_ratios=sentiment_ratios,
            limit=3,
        )

        if not recs:
            state["seen_ids"] = []
            state["genre"] = None
            state["max_runtime"] = None
            recs = self.recommend(movies=movies, mood=state["mood"], sentiment_ratios=sentiment_ratios, limit=3)

        for r in recs:
            if r["id"] not in state["seen_ids"]:
                state["seen_ids"].append(r["id"])

        top = recs[0]
        if state["second_mood"]:
            reply = f"برای اینکه هر دوی شما از تماشای فیلم امشب لذت ببرید، «{top['title_fa']}» بهترین نقطه تلاقی سلیقه‌تان است. {top['reason_fa']}"
        elif seed_movie:
            reply = f"اگر فضای «{seed_movie['title_fa']}» را دوست داشتی، شک نکن که «{top['title_fa']}» انتخابت خواهد بود. {top['reason_fa']}"
        elif ask_more:
            reply = f"پیشنهادهای قبلی را کنار گذاشتم؛ برای امشب «{top['title_fa']}» و دو گزینه‌ی دیگر پایین را ببین:"
        else:
            reply = f"با توجه به حس‌وحال امشبت، پیشنهاد اول من «{top['title_fa']}» است. {top['reason_fa']}"

        return {
            "reply": reply,
            "mood": state["mood"],
            "mood_title_fa": MOOD_TITLES_FA[state["mood"]],
            "movies": recs,
        }
