// شناسهٔ بازدیدکننده فقط در رم همین تب نگه‌داری می‌شود؛ با رفرش یا بستن صفحه از بین می‌رود و هیچ داده‌ای از کاربر در دستگاه ذخیره نمی‌شود.
const visitorId = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}${Math.random().toString(36).slice(2, 6)}`.slice(0, 24);

async function http(url, options = {}) {
  const headers = { "Content-Type": "application/json", "X-Visitor-Id": visitorId, ...(options.headers || {}) };

  const res = await fetch(url, { ...options, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "خطا در برقراری ارتباط");
  return data;
}

export const api = {
  getCatalog(mood = "neutral", params = {}) {
    const qs = new URLSearchParams({ mood, ...params });
    return http(`/api/catalog?${qs.toString()}`);
  },
  getMovie(id, mood = "neutral") {
    return http(`/api/movies/${id}?mood=${encodeURIComponent(mood)}`);
  },
  analyzeFace(frames) {
    const body = Array.isArray(frames) ? { images_base64: frames } : { image_base64: frames };
    return http("/api/mood/analyze-face", {
      method: "POST",
      body: JSON.stringify(body),
    });
  },
  discover(payload) {
    return http("/api/discover", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
  recommend(payload) {
    return http("/api/recommend", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
  postReview(movieId, payload) {
    return http(`/api/movies/${movieId}/reviews`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
  concierge(message) {
    return http("/api/concierge", {
      method: "POST",
      body: JSON.stringify({ message }),
    });
  },
};
