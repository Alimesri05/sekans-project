"""
مدیریت دیتابیس SQLite پلتفرم سکانس (backend/database.py)
------------------------------------------------------------
کاتالوگ ۳۰۰ عنوانی (۲۵۰ فیلم + ۵۰ سریال) با لینک مستقیم به صفحه اختصاصی هر عنوان در سایت مرجع.
نظرات کاملاً عمومی هستند و هیچ حساب کاربری یا داده شخصی پایدار ذخیره نمی‌شود.
"""

import json
import os
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "sekans.db")
CATALOG_PATH = os.path.join(BASE_DIR, "data", "movies_catalog.json")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _migrate_schema(cur: sqlite3.Cursor) -> None:
    """مهاجرت امن از نسخه‌های قدیمی دیتابیس: افزودن ستون‌های جدید و حذف جدول کاربران"""
    cur.execute("PRAGMA table_info(movies)")
    cols = {r[1] for r in cur.fetchall()}
    for col, ddl in [
        ("media_type", "ALTER TABLE movies ADD COLUMN media_type TEXT DEFAULT 'movie'"),
        ("seasons_fa", "ALTER TABLE movies ADD COLUMN seasons_fa TEXT DEFAULT ''"),
        ("watch_url", "ALTER TABLE movies ADD COLUMN watch_url TEXT DEFAULT ''"),
    ]:
        if col not in cols:
            cur.execute(ddl)
    cur.execute("DROP TABLE IF EXISTS users")


def init_db(ml_engine=None):
    conn = get_conn()
    cur = conn.cursor()

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS movies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            title_fa TEXT NOT NULL,
            year INTEGER NOT NULL,
            runtime INTEGER DEFAULT 120,
            genres_json TEXT NOT NULL,
            moods_json TEXT NOT NULL,
            rating REAL NOT NULL,
            imdb_votes INTEGER DEFAULT 5000,
            age_rating TEXT DEFAULT '+13',
            is_hero INTEGER DEFAULT 0,
            director TEXT DEFAULT '',
            cast_json TEXT DEFAULT '[]',
            overview_fa TEXT DEFAULT '',
            overview_en TEXT DEFAULT '',
            keywords TEXT DEFAULT '',
            poster TEXT DEFAULT '',
            backdrop TEXT DEFAULT '',
            budget REAL DEFAULT 30000000,
            popularity REAL DEFAULT 60.0,
            vote_count INTEGER DEFAULT 5000,
            media_type TEXT DEFAULT 'movie',
            seasons_fa TEXT DEFAULT '',
            watch_url TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            movie_id INTEGER NOT NULL,
            author_name TEXT NOT NULL,
            user_rating INTEGER NOT NULL,
            comment TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            label_fa TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (movie_id) REFERENCES movies(id) ON DELETE CASCADE
        );
    """)

    _migrate_schema(cur)
    conn.commit()

    # همگام‌سازی کامل کاتالوگ ۳۰۰ عنوانی با دیتابیس (idempotent بر اساس id)
    if os.path.exists(CATALOG_PATH):
        with open(CATALOG_PATH, "r", encoding="utf-8") as f:
            catalog = json.load(f)
        for m in catalog:
            cur.execute(
                """
                INSERT INTO movies (
                    id, title, title_fa, year, runtime, genres_json, moods_json, rating,
                    imdb_votes, age_rating, is_hero, director, cast_json, overview_fa,
                    overview_en, keywords, poster, backdrop, budget, popularity, vote_count,
                    media_type, seasons_fa, watch_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title, title_fa=excluded.title_fa, year=excluded.year,
                    runtime=excluded.runtime, genres_json=excluded.genres_json, moods_json=excluded.moods_json,
                    rating=excluded.rating, imdb_votes=excluded.imdb_votes, age_rating=excluded.age_rating,
                    is_hero=excluded.is_hero, director=excluded.director, cast_json=excluded.cast_json,
                    overview_fa=excluded.overview_fa, overview_en=excluded.overview_en, keywords=excluded.keywords,
                    poster=excluded.poster, backdrop=excluded.backdrop, budget=excluded.budget,
                    popularity=excluded.popularity, vote_count=excluded.vote_count,
                    media_type=excluded.media_type, seasons_fa=excluded.seasons_fa, watch_url=excluded.watch_url
                """,
                (
                    m["id"], m["title"], m["title_fa"], int(m["year"]), int(m["runtime"]),
                    json.dumps(m.get("genres", []), ensure_ascii=False),
                    json.dumps(m.get("moods", []), ensure_ascii=False),
                    float(m["rating"]), int(m.get("imdb_votes", 5000)), m.get("age_rating", "+13"),
                    1 if m.get("is_hero") else 0, m.get("director", ""),
                    json.dumps(m.get("cast", []), ensure_ascii=False),
                    m.get("overview_fa", ""), m.get("overview_en", ""), m.get("keywords", ""),
                    m.get("poster", ""), m.get("backdrop", ""),
                    float(m.get("budget", 30000000)), float(m.get("popularity", 60.0)), int(m.get("vote_count", 5000)),
                    m.get("media_type", "movie"), m.get("seasons_fa", ""), m.get("watch_url", ""),
                ),
            )
        # حذف عناوینی که دیگر در کاتالوگ نیستند
        valid_ids = [int(m["id"]) for m in catalog]
        cur.execute(f"DELETE FROM movies WHERE id NOT IN ({','.join('?' * len(valid_ids))})", valid_ids)

    cur.execute("SELECT COUNT(*) AS cnt FROM reviews")
    if cur.fetchone()["cnt"] == 0:
        initial_reviews = [
            (1, "آرش کاظمی", 10, "اوپنهایمر در سکانس آزمایش ترینیتی نفس در سینه حبس می‌کند؛ بازی کیلین مورفی و موسیقی لودویگ گورانسون شاهکار است."),
            (3, "نگار رحیمی", 10, "میان‌ستاره‌ای فقط یک فیلم علمی‌تخیلی نیست، عمیق‌ترین تصویر سینما از عشق پدر و فرزند در بستر زمان است."),
            (7, "مانی تهرانی", 9, "تلقین بعد از چند بار تماشا هنوز هم جزئیات تازه‌ای برای کشف کردن دارد؛ ریتم فیلم لحظه‌ای افت نمی‌کند."),
            (9, "سارا موسوی", 10, "انگل هوشمندانه‌ترین تغییر لحن دهه اخیر سینما را دارد؛ نیمه اول می‌خندی و نیمه دوم میخکوب می‌شوی."),
            (25, "شایان فرهادی", 9, "دست‌نیافتنی‌ها هر چقدر هم دلت گرفته باشد در ده دقیقه اول لبخند واقعی روی لبت می‌آورد."),
            (40, "پریسا مرادی", 10, "رستگاری در شاوشنک آرام‌ترین امیدی است که سینما تا به حال ساخته؛ پایانش بی‌صدا آدم را بغض‌زده می‌کند."),
            (251, "بهادر", 10, "برکینگ بد از یک شیمی‌دبیر بیچاره به یکی از تاریک‌ترین و در عین حال باوقارترین شخصیت‌های تاریخ تلویزیون می‌رسد."),
            (17, "کامران", 5, "قطار سریع‌السیر خیلی شلوغ بود و شوخی‌هایش برای سلیقه من زیادی کش‌دار و خسته‌کننده شد، خیلی دوستش نداشتم."),
        ]
        for mid, author, urating, txt in initial_reviews:
            s = ml_engine.analyze_sentiment(txt) if ml_engine else {"sentiment": "positive", "label_fa": "نظر مثبت", "confidence": 0.94}
            cur.execute("""
                INSERT INTO reviews (movie_id, author_name, user_rating, comment, sentiment, label_fa, confidence, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (mid, author, urating, txt, s["sentiment"], s["label_fa"], s["confidence"], "۱۴۰۵/۰۸/۲۰"))

    conn.commit()
    conn.close()


def _row_to_dict(r: sqlite3.Row) -> Dict:
    return {
        "id": r["id"],
        "title": r["title"],
        "title_fa": r["title_fa"],
        "media_type": r["media_type"] if "media_type" in r.keys() else "movie",
        "seasons_fa": r["seasons_fa"] if "seasons_fa" in r.keys() else "",
        "watch_url": r["watch_url"] if "watch_url" in r.keys() else "",
        "year": r["year"],
        "runtime": r["runtime"],
        "genres": json.loads(r["genres_json"]),
        "moods": json.loads(r["moods_json"]),
        "rating": r["rating"],
        "imdb_votes": r["imdb_votes"],
        "age_rating": r["age_rating"],
        "is_hero": bool(r["is_hero"]),
        "director": r["director"],
        "cast": json.loads(r["cast_json"]),
        "overview_fa": r["overview_fa"],
        "overview_en": r["overview_en"],
        "keywords": r["keywords"],
        "poster": r["poster"],
        "backdrop": r["backdrop"],
        "budget": r["budget"],
        "popularity": r["popularity"],
        "vote_count": r["vote_count"],
    }


def _filter_clause(media_type: Optional[str], genre: Optional[str], search: Optional[str], sort: Optional[str]):
    where = []
    args: List = []
    if media_type and media_type in ("movie", "series"):
        where.append("media_type = ?")
        args.append(media_type)
    if genre and genre.lower() != "all":
        where.append("LOWER(genres_json) LIKE ?")
        args.append(f"%{genre.lower()}%")
    if search and search.strip():
        s = f"%{search.strip().lower()}%"
        where.append("(LOWER(title) LIKE ? OR LOWER(title_fa) LIKE ? OR LOWER(director) LIKE ? OR LOWER(cast_json) LIKE ?)")
        args.extend([s, s, s, s])
    sql_where = f"WHERE {' AND '.join(where)}" if where else ""
    order = "ORDER BY id ASC"
    if sort == "rating":
        order = "ORDER BY rating DESC, imdb_votes DESC"
    elif sort == "year":
        order = "ORDER BY year DESC"
    elif sort == "popularity":
        order = "ORDER BY popularity DESC"
    return sql_where, order, args


def list_movies(media_type: Optional[str] = None, genre: Optional[str] = None,
                search: Optional[str] = None, sort: Optional[str] = None,
                page: Optional[int] = None, page_size: Optional[int] = None) -> Dict:
    conn = get_conn()
    cur = conn.cursor()
    sql_where, order, args = _filter_clause(media_type, genre, search, sort)
    cur.execute(f"SELECT COUNT(*) AS cnt FROM movies {sql_where}", args)
    total = int(cur.fetchone()["cnt"])

    if page and page_size:
        page = max(1, int(page))
        page_size = max(1, min(60, int(page_size)))
        offset = (page - 1) * page_size
        cur.execute(f"SELECT * FROM movies {sql_where} {order} LIMIT ? OFFSET ?", args + [page_size, offset])
        pages = (total + page_size - 1) // page_size
    else:
        cur.execute(f"SELECT * FROM movies {sql_where} {order}", args)
        page, page_size, pages = 1, total, 1

    items = [_row_to_dict(r) for r in cur.fetchall()]
    conn.close()
    return {"items": items, "total": total, "page": page, "page_size": page_size, "pages": pages}


def list_all_movies() -> List[Dict]:
    return list_movies()["items"]


def get_movie(movie_id: int) -> Optional[Dict]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM movies WHERE id = ?", (movie_id,))
    r = cur.fetchone()
    conn.close()
    return _row_to_dict(r) if r else None


def get_reviews(movie_id: int) -> List[Dict]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT * FROM reviews WHERE movie_id = ? ORDER BY id DESC", (movie_id,))
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_sentiment_ratios() -> Dict[int, float]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT movie_id, COUNT(*) AS tot,
               SUM(CASE WHEN sentiment = 'positive' THEN 1 ELSE 0 END) AS pos
        FROM reviews GROUP BY movie_id
    """)
    out = {r["movie_id"]: round(float(r["pos"]) / max(int(r["tot"]), 1), 3) for r in cur.fetchall()}
    conn.close()
    return out


def add_review(movie_id: int, author_name: str, user_rating: int, comment: str, sentiment_res: Dict) -> Dict:
    conn = get_conn()
    cur = conn.cursor()
    date_str = datetime.utcnow().strftime("%Y/%m/%d")
    cur.execute("""
        INSERT INTO reviews (movie_id, author_name, user_rating, comment, sentiment, label_fa, confidence, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        movie_id,
        (author_name or "تماشاگر سکانس").strip()[:60],
        int(max(1, min(10, user_rating))),
        comment.strip()[:1200],
        sentiment_res["sentiment"],
        sentiment_res["label_fa"],
        float(sentiment_res["confidence"]),
        date_str,
    ))
    rid = cur.lastrowid
    conn.commit()
    cur.execute("SELECT * FROM reviews WHERE id = ?", (rid,))
    row = dict(cur.fetchone())
    conn.close()
    return row
