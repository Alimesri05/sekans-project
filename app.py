"""
سرور اصلی پلتفرم سینمایی «سکانس» (SEKANS Streaming & Discovery Platform)
------------------------------------------------------------------------
بدون حساب کاربری و بدون ذخیره‌سازی پایدار: هر بازدیدکننده با یک شناسهٔ تصادفی که فقط در حافظهٔ
مرورگر او (نه localStorage نه کوکی) نگه‌داری می‌شود معرفی می‌شود؛ حالت‌های مود/گفتگو هر کاربر در
رم سرور به تفکیک همان شناسه ایزوله و پس از ۲ ساعت عدم فعالیت پاک می‌شود.
"""

import os
import re
import threading
import time
import uuid
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.database import (
    add_review,
    get_movie,
    get_reviews,
    get_sentiment_ratios,
    init_db,
    list_all_movies,
    list_movies,
)
from backend.ml_engine import SekansIntelligence
from backend.vision_service import FaceEmotionAnalyzer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app = FastAPI(title="SEKANS Platform API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*", "X-Visitor-Id"],
)

ml_engine = SekansIntelligence()
vision_analyzer = FaceEmotionAnalyzer()
init_db(ml_engine=ml_engine)

VISITOR_TTL_SECONDS = 2 * 60 * 60  # دو ساعت عدم فعالیت = پاک‌سازی کامل حالت کاربر
_visitor_lock = threading.Lock()
_visitor_store: Dict[str, Dict] = {}
_VISITOR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _sweep_visitors(now: Optional[float] = None) -> None:
    now = now or time.time()
    stale = [k for k, v in _visitor_store.items() if now - v.get("last_seen", 0) > VISITOR_TTL_SECONDS]
    for k in stale:
        _visitor_store.pop(k, None)


def get_visitor_id(request: Request) -> str:
    """شناسهٔ تصادفی بازدیدکننده؛ فقط در RAM سرور و فقط برای ایزولاسیون حالت موقت نگه‌داری می‌شود"""
    vid = (request.headers.get("x-visitor-id") or "").strip()
    if not _VISITOR_ID_RE.match(vid):
        vid = uuid.uuid4().hex
    now = time.time()
    with _visitor_lock:
        if len(_visitor_store) > 20000:
            _sweep_visitors(now)
        entry = _visitor_store.get(vid)
        if entry is None:
            entry = {"last_seen": now, "face_probs": None, "mood": None, "seen_ids": []}
            _visitor_store[vid] = entry
        entry["last_seen"] = now
    return vid


class FaceImageRequest(BaseModel):
    image_base64: Optional[str] = None
    images_base64: Optional[List[str]] = None


class MoodDiscoverRequest(BaseModel):
    text: Optional[str] = None
    vibe_answers: Optional[Dict[str, str]] = None
    face_probs: Optional[Dict[str, float]] = None
    second_mood: Optional[str] = None
    max_runtime: Optional[int] = None
    genre: Optional[str] = None
    exclude_ids: Optional[List[int]] = None
    limit: int = Field(default=12, ge=1, le=48)


class RecommendByMoodRequest(BaseModel):
    mood: str = "neutral"
    second_mood: Optional[str] = None
    max_runtime: Optional[int] = None
    genre: Optional[str] = None
    exclude_ids: Optional[List[int]] = None
    limit: int = Field(default=12, ge=1, le=48)


class ReviewInput(BaseModel):
    author_name: Optional[str] = "تماشاگر سکانس"
    user_rating: int = Field(default=9, ge=1, le=10)
    comment: str = Field(..., min_length=2, max_length=1500)


class ConciergeInput(BaseModel):
    message: str = Field(..., min_length=1, max_length=600)


@app.get("/api/catalog")
def get_catalog(
    mood: str = "neutral",
    media_type: Optional[str] = None,
    genre: Optional[str] = None,
    search: Optional[str] = None,
    sort: Optional[str] = None,
    page: Optional[int] = None,
    page_size: Optional[int] = None,
):
    if media_type or genre or search or sort or page or page_size:
        data = list_movies(media_type=media_type, genre=genre, search=search, sort=sort, page=page, page_size=page_size)
        return {"movies": data["items"], "total": data["total"], "page": data["page"], "pages": data["pages"], "page_size": data["page_size"]}

    movies = list_all_movies()
    ratios = get_sentiment_ratios()
    ranked = ml_engine.recommend(movies=movies, mood=mood, sentiment_ratios=ratios, limit=len(movies))
    by_id = {m["id"]: m for m in ranked}
    ordered = [by_id.get(m["id"], m) for m in movies]
    return {
        "movies": ordered,
        "total": len(ordered),
        "personalized_top": ranked[:14],
    }


@app.get("/api/movies/{movie_id}")
def get_movie_detail(movie_id: int, mood: str = "neutral"):
    m = get_movie(movie_id)
    if not m:
        raise HTTPException(status_code=404, detail="این عنوان در کاتالوگ نیست.")
    all_movies = list_all_movies()
    ratios = get_sentiment_ratios()
    ranked_self = ml_engine.recommend(movies=[m], mood=mood, sentiment_ratios=ratios, limit=1)
    enriched = ranked_self[0] if ranked_self else m

    similar = ml_engine.recommend(
        movies=all_movies,
        mood=mood,
        seed_movie_id=movie_id,
        seed_title_fa=m["title_fa"],
        sentiment_ratios=ratios,
        limit=6,
    )
    reviews = get_reviews(movie_id)
    return {
        "movie": enriched,
        "similar": similar,
        "reviews": reviews,
    }


@app.post("/api/mood/analyze-face")
def analyze_face(payload: FaceImageRequest, request: Request):
    vid = get_visitor_id(request)
    frames = []
    if payload.images_base64:
        frames = [f for f in payload.images_base64 if f]
    elif payload.image_base64:
        frames = [payload.image_base64]
    if not frames:
        raise HTTPException(status_code=400, detail="تصویری دریافت نشد.")

    result = vision_analyzer.analyze_frames(frames[:8])
    with _visitor_lock:
        entry = _visitor_store.get(vid)
        if entry is not None:
            entry["last_seen"] = time.time()
            if result.get("face_detected"):
                entry["face_probs"] = result.get("probabilities")
                entry["mood"] = result.get("mood")
    return result


@app.post("/api/discover")
def discover_movies(payload: MoodDiscoverRequest, request: Request):
    get_visitor_id(request)
    mood_res = ml_engine.predict_mood_from_text_or_vibe(
        text=payload.text,
        vibe_answers=payload.vibe_answers,
        face_probs=payload.face_probs,
    )
    movies = list_all_movies()
    ratios = get_sentiment_ratios()
    recs = ml_engine.recommend(
        movies=movies,
        mood=mood_res["mood"],
        second_mood=payload.second_mood,
        max_runtime=payload.max_runtime,
        genre=payload.genre,
        exclude_ids=payload.exclude_ids,
        sentiment_ratios=ratios,
        limit=payload.limit,
    )
    return {
        "mood": mood_res["mood"],
        "mood_title_fa": mood_res["mood_title_fa"],
        "confidence": mood_res["confidence"],
        "recommendations": recs,
    }


@app.post("/api/recommend")
def recommend_by_mood(payload: RecommendByMoodRequest, request: Request):
    get_visitor_id(request)
    movies = list_all_movies()
    ratios = get_sentiment_ratios()
    recs = ml_engine.recommend(
        movies=movies,
        mood=payload.mood,
        second_mood=payload.second_mood,
        max_runtime=payload.max_runtime,
        genre=payload.genre,
        exclude_ids=payload.exclude_ids,
        sentiment_ratios=ratios,
        limit=payload.limit,
    )
    return {"mood": payload.mood, "recommendations": recs}


@app.post("/api/movies/{movie_id}/reviews")
def create_movie_review(movie_id: int, payload: ReviewInput):
    m = get_movie(movie_id)
    if not m:
        raise HTTPException(status_code=404, detail="این عنوان در کاتالوگ نیست.")
    sent = ml_engine.analyze_sentiment(payload.comment)
    saved = add_review(
        movie_id=movie_id,
        author_name=payload.author_name or "تماشاگر سکانس",
        user_rating=payload.user_rating,
        comment=payload.comment,
        sentiment_res=sent,
    )
    return {"review": saved, "analysis": sent}


@app.post("/api/concierge")
def concierge_endpoint(payload: ConciergeInput, request: Request):
    vid = get_visitor_id(request)
    movies = list_all_movies()
    ratios = get_sentiment_ratios()
    return ml_engine.concierge_chat(
        session_id=vid,
        message=payload.message,
        movies=movies,
        sentiment_ratios=ratios,
    )


NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}

app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIR, "assets")), name="assets")
app.mount("/js", StaticFiles(directory=os.path.join(FRONTEND_DIR, "js")), name="js")


@app.get("/manifest.json")
def serve_manifest():
    return FileResponse(
        os.path.join(FRONTEND_DIR, "manifest.json"),
        media_type="application/manifest+json",
        headers=NO_CACHE_HEADERS,
    )


@app.get("/sw.js")
def serve_sw():
    return FileResponse(
        os.path.join(FRONTEND_DIR, "sw.js"),
        media_type="application/javascript",
        headers=NO_CACHE_HEADERS,
    )


@app.get("/{full_path:path}")
def serve_index(full_path: str):
    return FileResponse(
        os.path.join(FRONTEND_DIR, "index.html"),
        headers=NO_CACHE_HEADERS,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=3000)
