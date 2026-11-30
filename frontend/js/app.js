import { api } from "./api.js";

const MOODS = {
  neutral: { key: "neutral", label: "متعادل و سینمایی", short: "متعادل" },
  happy: { key: "happy", label: "پرانرژی و شاد", short: "شاد" },
  sad: { key: "sad", label: "آرامش‌بخش و امیددهنده", short: "آرامش و امید" },
  angry: { key: "angry", label: "پرهیجان و آدرنالین", short: "پرهیجان" },
  surprise: { key: "surprise", label: "کنجکاو و رازآلود", short: "رازآلود" },
};

const GENRES_FA = {
  drama: "درام",
  comedy: "کمدی",
  action: "اکشن",
  "sci-fi": "علمی‌تخیلی",
  thriller: "هیجان‌انگیز",
  mystery: "معمایی",
  animation: "انیمیشن",
  adventure: "ماجراجویی",
  crime: "جنایی",
  romance: "عاشقانه",
  biography: "زندگی‌نامه‌ای",
  music: "موسیقایی",
  fantasy: "فانتزی",
  family: "خانوادگی",
  history: "تاریخی",
  war: "جنگی",
};

const EXPLORE_PAGE_SIZE = 24;
const prefersReducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = {
  view: "home",
  exploreLimit: EXPLORE_PAGE_SIZE,
  mood: "neutral",
  movies: [],
  personalizedTop: [],
  heroList: [],
  heroIndex: 0,
  exploreMood: "all",
  exploreType: "all",
  lastFaceProbs: null,
  studioExcluded: [],
  cameraStream: null,
};

function esc(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatRuntimeFa(mins) {
  const m = Number(mins) || 120;
  const h = Math.floor(m / 60);
  const rem = m % 60;
  if (h === 0) return `${rem} دقیقه`;
  if (rem === 0) return `${h} ساعت`;
  return `${h} ساعت و ${rem} دقیقه`;
}

function setMood(newMood) {
  if (!MOODS[newMood]) return;
  state.mood = newMood;
  updateHeaderUI();
}

// ==================== ساخت کارت پوستر سینمایی ۲:۳ (استایل نتفلیکس / Apple TV) ====================

function posterCardHTML(movie, { compact = false } = {}) {
  const genresText = (movie.genres || [])
    .slice(0, 2)
    .map((g) => GENRES_FA[g] || g)
    .join(" · ");
  const isSeries = (movie.media_type || "movie") === "series";

  const seriesBadge = isSeries
    ? `<div class="px-1.5 py-0.5 rounded-md bg-[#E50914]/85 backdrop-blur-md border border-[#E50914]/60 text-[10px] font-extrabold text-white whitespace-nowrap">سریال${!compact && movie.seasons_fa ? " · «" + esc(movie.seasons_fa) + "»" : ""}</div>`
    : "";

  const infoRow = compact
    ? `<div class="text-[10px] text-zinc-400">${movie.year}</div>`
    : `<div class="flex items-center justify-between gap-2 text-[10px] text-zinc-400">
            <span class="truncate">${esc(genresText)}</span>
            <span class="shrink-0">${movie.year}</span>
          </div>`;

  return `
    <article class="poster-card group relative rounded-xl overflow-hidden bg-[#14141b] border border-white/[0.06] hover:border-white/25 transition-all duration-300 cursor-pointer select-none" data-movie-open="${movie.id}">
      <div class="aspect-[2/3] w-full overflow-hidden bg-zinc-900 relative">
        <img src="${esc(movie.poster)}" alt="${esc(movie.title_fa)}" loading="lazy" class="w-full h-full object-cover transition-transform duration-500 group-hover:scale-105" />
        <div class="absolute inset-0 bg-gradient-to-t from-black/95 via-black/25 to-transparent opacity-80 group-hover:opacity-95 transition-opacity"></div>

        <!-- نشان نوع اثر (فیلم/سریال) + امتیاز IMDb: اگر جا کم بود به خط بعد می‌رود، بریده نمی‌شود -->
        <div class="absolute top-2 right-2 left-2 flex flex-wrap items-center justify-start gap-1">
          ${seriesBadge}
          <div class="px-1.5 py-0.5 rounded-md bg-black/65 backdrop-blur-md border border-white/10 text-[10px] sm:text-[11px] font-bold text-[#f5c518] flex items-center gap-1 whitespace-nowrap">
            <span>★</span><span>${movie.rating}</span>
          </div>
        </div>

        <!-- اطلاعات پایین کارت -->
        <div class="absolute inset-x-0 bottom-0 ${compact ? "p-2" : "p-3"} space-y-1">
          <div class="${compact ? "text-[10px]" : "text-[11px]"} font-extrabold text-[#46d369] whitespace-nowrap">${movie.match_percent || 92}% مناسب تو</div>
          <h3 class="${compact ? "text-[11px]" : "text-xs sm:text-sm"} font-bold text-white truncate leading-snug">${esc(movie.title_fa)}</h3>
          ${infoRow}
        </div>
      </div>
    </article>
  `;
}

// ==================== به‌روزرسانی هدر و ناوبری ====================

function updateHeaderUI() {
  const m = MOODS[state.mood] || MOODS.neutral;
  document.getElementById("header-mood-text").textContent = m.short;

  document.querySelectorAll(".nav-link").forEach((el) => {
    const active = el.dataset.nav === state.view;
    el.classList.toggle("text-white", active);
    el.classList.toggle("font-bold", active);
    el.classList.toggle("text-zinc-400", !active);
  });

  document.querySelectorAll(".mob-nav").forEach((el) => {
    const active = el.dataset.nav === state.view;
    el.classList.toggle("text-white", active);
    el.classList.toggle("font-semibold", active);
    el.classList.toggle("text-zinc-500", !active);
  });
}

function navigateTo(view) {
  state.view = view;
  document.querySelectorAll(".app-view").forEach((sec) => {
    sec.classList.toggle("hidden", sec.id !== `view-${view}`);
  });
  if (view !== "studio") stopCameraStream();
  if (view === "explore") renderExploreView();
  if (view === "studio" && document.getElementById("studio-results-grid").children.length === 0) {
    runStudioDiscovery(true);
  }
  updateHeaderUI();
  window.scrollTo({ top: 0, behavior: prefersReducedMotion() ? "auto" : "smooth" });
}

// ==================== بیلبورد سینمایی و ردیف‌های افقی صفحه اصلی ====================

function renderHeroSlide() {
  if (!state.heroList.length) return;
  const movie = state.heroList[state.heroIndex % state.heroList.length];
  const backdropEl = document.getElementById("hero-backdrop-img");
  backdropEl.src = movie.backdrop || movie.poster;

  document.getElementById("hero-kicker").textContent =
    state.mood === "neutral" ? "پیشنهاد ویژه امشب" : `منتخب ویژه برای حس «${MOODS[state.mood].label}»`;
  document.getElementById("hero-title").textContent = movie.title_fa;

  const genresFa = (movie.genres || []).map((g) => GENRES_FA[g] || g).join(" ، ");
  document.getElementById("hero-meta").innerHTML = `
    <span class="text-[#46d369] font-extrabold">${movie.match_percent || 96}% مناسب سلیقه تو</span>
    <span class="text-zinc-300">${movie.year}</span>
    <span class="px-2 py-0.5 rounded border border-white/25 text-[11px] text-zinc-200">${esc(movie.age_rating || "+13")}</span>
    <span class="text-zinc-300">${formatRuntimeFa(movie.runtime)}</span>
    <span class="text-[#f5c518] font-bold">IMDb ${movie.rating}</span>
    <span class="text-zinc-400 hidden sm:inline">${esc(genresFa)}</span>
  `;

  document.getElementById("hero-overview").textContent = movie.overview_fa;

  const detailBtn = document.getElementById("hero-detail-btn");
  detailBtn.onclick = () => openMovieModal(movie.id);

  const heroWatchBtn = document.getElementById("hero-watch-btn");
  if (movie.watch_url) {
    heroWatchBtn.href = movie.watch_url;
    heroWatchBtn.classList.remove("hidden");
  } else {
    heroWatchBtn.classList.add("hidden");
  }


  document.getElementById("hero-dots").innerHTML = state.heroList
    .map(
      (_, idx) =>
        `<button type="button" data-hero-idx="${idx}" class="h-1.5 rounded-full transition-all ${
          idx === state.heroIndex ? "w-8 bg-[#E50914]" : "w-2.5 bg-white/30 hover:bg-white/60"
        }"></button>`
    )
    .join("");
}

function renderQuickMoodBar() {
  const bar = document.getElementById("quick-mood-bar");
  bar.innerHTML = Object.values(MOODS)
    .map((m) => {
      const active = m.key === state.mood;
      return `<button type="button" data-quick-mood="${m.key}" class="px-4 lg:px-3 xl:px-4 py-2 rounded-full text-xs font-bold whitespace-nowrap transition-all border ${
        active
          ? "bg-white text-black border-white shadow-lg"
          : "bg-white/[0.04] hover:bg-white/[0.10] text-zinc-300 border-white/10"
      }">${m.label}</button>`;
    })
    .join("");
}

function railHTML(railId, title, subtitle, list) {
  if (!list.length) return "";
  return `
    <section class="space-y-3.5 relative group/rail">
      <div class="flex items-baseline justify-between">
        <div>
          <h2 class="text-base sm:text-xl font-extrabold text-white tracking-tight">${esc(title)}</h2>
          ${subtitle ? `<p class="text-xs text-zinc-500 mt-0.5">${esc(subtitle)}</p>` : ""}
        </div>
        <div class="hidden sm:flex items-center gap-1.5">
          <button type="button" data-rail-scroll="${railId}" data-dir="right" class="w-8 h-8 rounded-full bg-white/[0.06] hover:bg-white/[0.14] border border-white/10 flex items-center justify-center text-zinc-300 transition">
            <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"></polyline></svg>
          </button>
          <button type="button" data-rail-scroll="${railId}" data-dir="left" class="w-8 h-8 rounded-full bg-white/[0.06] hover:bg-white/[0.14] border border-white/10 flex items-center justify-center text-zinc-300 transition">
            <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="15 18 9 12 15 6"></polyline></svg>
          </button>
        </div>
      </div>

      <div id="${railId}" class="flex gap-3.5 sm:gap-4 overflow-x-auto no-scrollbar scroll-smooth pb-2">
        ${list
          .map(
            (m) => `<div class="w-[148px] sm:w-[185px] lg:w-[205px] shrink-0">${posterCardHTML(m)}</div>`
          )
          .join("")}
      </div>
    </section>
  `;
}

function renderHomeRails() {
  renderQuickMoodBar();
  const mLabel = MOODS[state.mood].label;
  const modernHits = state.movies.filter((m) => m.year >= 2018).sort((a, b) => b.rating - a.rating).slice(0, 14);
  const mindBenders = state.movies.filter((m) => (m.moods || []).includes("surprise")).slice(0, 14);
  const feelGood = state.movies
    .filter((m) => (m.moods || []).includes("happy") || (m.moods || []).includes("sad"))
    .slice(0, 14);
  const highOctane = state.movies.filter((m) => (m.moods || []).includes("angry")).slice(0, 14);

  document.getElementById("home-rails-container").innerHTML = [
    railHTML("rail-personal", `منتخب امشب برای حس «${mLabel}»`, "چیدمان هوشمند متناسب با حال فعلی تو", state.personalizedTop),
    railHTML("rail-modern", "برترین‌های سینمای مدرن جهان", "تحسین‌شده‌ترین آثار سال‌های اخیر", modernHits),
    railHTML("rail-mystery", "رازآلود، پرتعلیق و ذهن‌درگیرکن", "فیلم‌هایی که تا ثانیه آخر غافلگیرت می‌کنند", mindBenders),
    railHTML("rail-warm", "حال‌خوب‌کن، دلگرم‌کننده و الهام‌بخش", "روایت‌هایی گرم برای روشن‌تر شدن شب تو", feelGood),
    railHTML("rail-action", "ریتم تند و آدرنالین خالص", "اکشن‌های خوش‌ساخت و میخکوب‌کننده", highOctane),
  ].join("");
}

async function refreshCatalogForCurrentMood() {
  const data = await api.getCatalog(state.mood);
  state.movies = data.movies;
  state.personalizedTop = data.personalized_top;

  const heroCandidates = state.personalizedTop.filter((m) => m.is_hero);
  state.heroList = (heroCandidates.length >= 3 ? heroCandidates : state.movies.filter((m) => m.is_hero)).slice(0, 6);
  state.heroIndex = 0;
  renderHeroSlide();
  renderHomeRails();
}

// ==================== استودیو تشخیص حس (وبکم زنده + عکس سلفی + متن) ====================

function stopCameraStream() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((t) => t.stop());
    state.cameraStream = null;
  }
  const video = document.getElementById("studio-video");
  video.srcObject = null;
  video.classList.add("hidden");
  document.getElementById("camera-oval-guide").classList.add("hidden");
  document.getElementById("capture-frame-btn").classList.add("hidden");
  document.getElementById("stop-camera-btn").classList.add("hidden");
  document.getElementById("start-camera-btn").classList.remove("hidden");
  if (document.getElementById("studio-photo-preview").classList.contains("hidden")) {
    document.getElementById("camera-idle-placeholder").classList.remove("hidden");
  }
}

async function startCameraStream() {
  const helper = document.getElementById("camera-helper-text");
  const placeholderMsg = document.getElementById("camera-placeholder-msg");
  const newTabBtn = document.getElementById("open-newtab-camera-btn");

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    placeholderMsg.textContent = "مرورگر فعلی اجازه دسترسی مستقیم به وبکم را در این قاب نمی‌دهد؛ عکس سلفی انتخاب کنید یا سایت را در تب مستقل باز کنید.";
    if (window.self !== window.top) newTabBtn.classList.replace("hidden", "inline-flex");
    return;
  }

  try {
    helper.textContent = "در حال اتصال به دوربین...";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    state.cameraStream = stream;
    const video = document.getElementById("studio-video");
    video.srcObject = stream;
    await video.play();

    document.getElementById("studio-photo-preview").classList.add("hidden");
    document.getElementById("camera-idle-placeholder").classList.add("hidden");
    video.classList.remove("hidden");
    document.getElementById("camera-oval-guide").classList.remove("hidden");
    document.getElementById("start-camera-btn").classList.add("hidden");
    document.getElementById("capture-frame-btn").classList.remove("hidden");
    document.getElementById("stop-camera-btn").classList.remove("hidden");
    helper.textContent = "صورت خود را درون کادر قرار دهید و دکمه «ثبت تصویر و تشخیص حس» را بزنید.";
  } catch (err) {
    const inIframe = window.self !== window.top;
    if (inIframe) {
      placeholderMsg.textContent =
        "پیش‌نمایش توکار مرورگر دسترسی مستقیم وبکم را محدود کرده است. از دکمه «انتخاب عکس چهره / سلفی» استفاده کنید یا برای وبکم زنده، صفحه را در تب مستقل باز کنید.";
      newTabBtn.classList.replace("hidden", "inline-flex");
    } else {
      placeholderMsg.textContent =
        "دسترسی به دوربین تایید نشد یا وبکمی متصل نیست؛ می‌توانید یک عکس سلفی از گالری انتخاب کنید.";
    }
    helper.textContent = "امکان استفاده از تصویر سلفی فعال است.";
  }
}

async function analyzeBase64FaceAndApply(dataUrl) {
  const helper = document.getElementById("camera-helper-text");
  const pill = document.getElementById("face-detected-pill");
  helper.textContent = "در حال تحلیل حالت چهره...";

  try {
    const res = await api.analyzeFace(dataUrl);
    if (!res.face_detected) {
      pill.classList.add("hidden");
      helper.textContent = res.message || "چهره‌ای در کادر تشخیص داده نشد.";
      return;
    }
    state.lastFaceProbs = res.probabilities;
    setMood(res.mood);
    const mInfo = MOODS[res.mood] || MOODS.neutral;
    pill.textContent = `چهره: ${mInfo.short} (${Math.round(res.confidence * 100)}٪)`;
    pill.classList.remove("hidden");
    helper.textContent = `حالت چهره شما «${mInfo.label}» تشخیص داده شد و فیلم‌ها به‌روزرسانی شدند.`;
    await runStudioDiscovery(true);
    refreshCatalogForCurrentMood();
  } catch (err) {
    helper.textContent = err.message;
  }
}

async function runStudioDiscovery(reset = true) {
  if (reset) state.studioExcluded = [];
  const text = document.getElementById("studio-mood-text").value.trim();
  const energy = document.getElementById("studio-energy").value;
  const craving = document.getElementById("studio-craving").value;
  const maxRt = document.getElementById("studio-runtime").value;
  const secondMood = document.getElementById("studio-second-mood").value || null;

  const res = await api.discover({
    text: text || null,
    vibe_answers: { energy, craving },
    face_probs: state.lastFaceProbs,
    second_mood: secondMood,
    max_runtime: maxRt ? Number(maxRt) : null,
    exclude_ids: state.studioExcluded,
    limit: 12,
  });

  setMood(res.mood);
  res.recommendations.forEach((m) => state.studioExcluded.push(m.id));

  document.getElementById("studio-result-title").textContent = secondMood
    ? `بهترین انتخاب‌های مشترک برای تماشای دونفره`
    : `پیشنهادهای امشب برای حس «${MOODS[res.mood].label}»`;

  const grid = document.getElementById("studio-results-grid");
  if (!res.recommendations.length) {
    state.studioExcluded = [];
    grid.innerHTML = `<div class="col-span-full py-10 text-center text-xs text-zinc-400">تمام پیشنهادهای این ترکیب نمایش داده شدند؛ یک بار دیگر کلیک کنید.</div>`;
  } else {
    grid.innerHTML = res.recommendations.map((m) => posterCardHTML(m)).join("");
  }
}

// ==================== نمای کاوش فیلم‌ها و لیست تماشای من ====================

function renderExploreView() {
  const chips = document.getElementById("explore-mood-chips");
  const allChip = `<button type="button" data-exp-mood="all" class="px-4 py-1.5 rounded-full text-xs font-bold border transition ${
    state.exploreMood === "all" ? "bg-white text-black border-white" : "bg-white/[0.04] text-zinc-300 border-white/10 hover:bg-white/[0.08]"
  }">همه حال‌وهواها</button>`;

  chips.innerHTML =
    allChip +
    Object.values(MOODS)
      .map((m) => {
        const act = state.exploreMood === m.key;
        return `<button type="button" data-exp-mood="${m.key}" class="px-4 py-1.5 rounded-full text-xs font-bold border transition ${
          act ? "bg-[#E50914] text-white border-[#E50914]" : "bg-white/[0.04] text-zinc-300 border-white/10 hover:bg-white/[0.08]"
        }">${m.label}</button>`;
      })
      .join("");

  document.querySelectorAll("[data-exp-type]").forEach((btn) => {
    const act = btn.dataset.expType === state.exploreType;
    btn.className = `px-4 py-1.5 rounded-full text-xs font-bold border transition ${
      act ? "bg-white text-black border-white" : "bg-white/[0.04] text-zinc-300 border-white/10 hover:bg-white/[0.08]"
    }`;
  });

  const q = document.getElementById("explore-search-input").value.trim().toLowerCase();
  const genre = document.getElementById("explore-genre-select").value;
  const sort = document.getElementById("explore-sort-select").value;

  const list = state.movies
    .filter((m) => {
      if (state.exploreType !== "all" && (m.media_type || "movie") !== state.exploreType) return false;
      if (state.exploreMood !== "all" && !(m.moods || []).includes(state.exploreMood)) return false;
      if (genre !== "all" && !(m.genres || []).includes(genre)) return false;
      if (q) {
        const hay = `${m.title_fa} ${m.title} ${m.director || ""} ${(m.cast || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    })
    .sort((a, b) => {
      if (sort === "rating") return b.rating - a.rating;
      if (sort === "newest") return b.year - a.year;
      if (sort === "classic") return a.year - b.year;
      return (b.match_percent || 0) - (a.match_percent || 0);
    });

  document.getElementById("explore-count-text").textContent = `${list.length} عنوان در آرشیو سکانس`;
  const grid = document.getElementById("explore-grid");
  const visible = list.slice(0, state.exploreLimit);
  grid.innerHTML = list.length
    ? visible.map((m) => posterCardHTML(m)).join("")
    : `<div class="col-span-full py-16 text-center text-sm text-zinc-500">فیلمی با این مشخصات پیدا نشد.</div>`;

  // به‌جای رندر همزمان صدها کارت (صفحهٔ بی‌نهایت‌بلند روی موبایل)، صفحه‌به‌صفحه نمایش می‌دهیم
  const moreWrap = document.getElementById("explore-more-wrap");
  const remaining = list.length - visible.length;
  moreWrap.classList.toggle("hidden", remaining <= 0);
  if (remaining > 0) {
    document.getElementById("explore-more-btn").textContent = `نمایش بیشتر (${remaining} عنوان دیگر)`;
  }
}

function resetExploreAndRender() {
  state.exploreLimit = EXPLORE_PAGE_SIZE;
  renderExploreView();
}


// ==================== مودال جزئیات فیلم (تمام‌عرض شبیه نتفلیکس) ====================

async function openMovieModal(movieId) {
  const modal = document.getElementById("movie-modal");
  const content = document.getElementById("movie-modal-content");
  modal.classList.remove("hidden");
  document.body.style.overflow = "hidden";
  content.innerHTML = `<div class="py-28 text-center text-xs text-zinc-400">در حال بارگذاری...</div>`;

  try {
    const data = await api.getMovie(movieId, state.mood);
    const m = data.movie;
    const genresFa = (m.genres || []).map((g) => GENRES_FA[g] || g).join(" ، ");
    const castText = (m.cast || []).join(" ، ") || "گروه بازیگران بین‌المللی";

    const reviewsHTML = data.reviews.length
      ? data.reviews
          .map((r) => {
            const isPos = r.sentiment === "positive";
            const isNeu = r.sentiment === "neutral";
            return `
              <div class="p-4 rounded-2xl bg-[#0a0a0e] border border-white/[0.06] space-y-2">
                <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div class="flex items-center gap-2">
                    <span class="font-bold text-zinc-100">${esc(r.author_name)}</span>
                    <span class="text-zinc-500">· امتیاز ${r.user_rating} از ۱۰</span>
                  </div>
                  <span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold border ${
                    isPos
                      ? "bg-[#46d369]/15 text-[#46d369] border-[#46d369]/30"
                      : isNeu
                        ? "bg-zinc-400/15 text-zinc-300 border-zinc-400/30"
                        : "bg-[#E50914]/15 text-[#ff5a62] border-[#E50914]/35"
                  }">
                    ${esc(r.label_fa)}
                  </span>
                </div>
                <p class="text-xs sm:text-sm text-zinc-300 leading-relaxed">${esc(r.comment)}</p>
              </div>`;
          })
          .join("")
      : `<p class="text-xs text-zinc-500">اولین دیدگاه را برای این فیلم ثبت کنید.</p>`;

    content.innerHTML = `
      <!-- بنر عریض سینمایی بالای مودال -->
      <div class="relative aspect-[16/9] sm:aspect-[21/9] w-full overflow-hidden bg-black">
        <img src="${esc(m.backdrop || m.poster)}" alt="${esc(m.title_fa)}" class="w-full h-full object-cover" />
        <div class="absolute inset-0 bg-gradient-to-t from-[#111116] via-[#111116]/40 to-transparent"></div>
        <div class="absolute bottom-5 right-6 left-6 space-y-2">
          <h2 class="text-2xl sm:text-4xl font-black text-white">${esc(m.title_fa)}</h2>
          <p class="text-xs sm:text-sm text-zinc-400 font-medium" dir="ltr">${esc(m.title)} (${m.year})</p>
        </div>
      </div>

      <div class="p-6 sm:p-8 space-y-8">
        <!-- متادیتا و خلاصه داستان -->
        <div class="grid md:grid-cols-12 gap-6 items-start">
          <div class="md:col-span-8 space-y-4">
            <div class="flex flex-wrap items-center gap-3 text-xs sm:text-sm font-semibold">
              <span class="text-[#46d369] font-extrabold">${m.match_percent || 95}% مناسب حال تو</span>
              <span class="text-zinc-300">${formatRuntimeFa(m.runtime)}</span>
              ${(m.media_type || "movie") === "series" && m.seasons_fa ? `<span class="px-2 py-0.5 rounded-md bg-[#E50914]/85 text-[11px] font-extrabold text-white">سریال · ${esc(m.seasons_fa)}</span>` : ""}
              <span class="px-2 py-0.5 rounded border border-white/20 text-[11px] text-zinc-200">${esc(m.age_rating || "+13")}</span>
              <span class="text-[#f5c518] font-bold">★ IMDb ${m.rating}</span>
            </div>

            <p class="text-sm sm:text-base text-zinc-200 leading-relaxed">${esc(m.overview_fa)}</p>

            <div class="p-4 rounded-2xl bg-white/[0.03] border border-white/[0.08] space-y-1">
              <div class="text-xs font-bold text-white">چرا این فیلم برای امشب تو انتخاب شده؟</div>
              <p class="text-xs text-zinc-300 leading-relaxed">${esc(m.reason_fa)}</p>
            </div>
          </div>

          <div class="md:col-span-4 space-y-4 text-xs">
            ${
              m.watch_url
                ? `<a id="modal_plus_direct_btn" href="${esc(m.watch_url)}" target="_blank" rel="noopener noreferrer" class="w-full py-3.5 px-4 rounded-xl font-black transition flex items-center justify-center gap-2 bg-[#E50914] hover:bg-[#f6121d] text-white shadow-[0_8px_30px_rgba(229,9,20,0.35)]">
                    <svg class="w-5 h-5" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"></polygon></svg>
                    <span>تماشا در myf2ms.top</span>
                   </a>`
                : ""
            }

            <div class="space-y-2 text-zinc-400 leading-relaxed pt-1">
              <div><span class="text-zinc-500">کارگردان:</span> <span class="text-zinc-200">${esc(m.director || "—")}</span></div>
              <div><span class="text-zinc-500">ستارگان:</span> <span class="text-zinc-200">${esc(castText)}</span></div>
              <div><span class="text-zinc-500">ژانرها:</span> <span class="text-zinc-200">${esc(genresFa)}</span></div>
            </div>
          </div>
        </div>

        <!-- فیلم‌های مشابه -->
        <div class="space-y-3.5 border-t border-white/[0.08] pt-6">
          <h3 class="text-base font-extrabold text-white">فیلم‌های مشابه که دوست خواهی داشت</h3>
          <div class="flex gap-3 overflow-x-auto no-scrollbar pb-2 -mx-6 px-6 sm:-mx-8 sm:px-8">
            ${(data.similar || []).map((sm) => `<div class="w-[128px] sm:w-[148px] shrink-0">${posterCardHTML(sm, { compact: true })}</div>`).join("")}
          </div>
        </div>

        <!-- دیدگاه تماشاگران -->
        <div class="space-y-4 border-t border-white/[0.08] pt-6">
          <h3 class="text-base font-extrabold text-white">دیدگاه تماشاگران</h3>
          <form id="review-submit-form" data-movie-id="${m.id}" class="p-4 rounded-2xl bg-[#0a0a0e] border border-white/[0.07] space-y-3 text-xs">
            <div class="grid sm:grid-cols-3 gap-2.5">
              <input id="rev-author" type="text" value="" placeholder="نام شما (اختیاری)" class="rounded-xl bg-[#121218] border border-white/10 px-3.5 py-2.5 text-white focus:outline-none focus:border-white/30" />
              <select id="rev-score" class="rounded-xl bg-[#121218] border border-white/10 px-3 py-2.5 text-zinc-200 focus:outline-none">
                <option value="10">امتیاز ۱۰ از ۱۰ (شاهکار)</option>
                <option value="9" selected>امتیاز ۹ از ۱۰ (عالی)</option>
                <option value="8">امتیاز ۸ از ۱۰ (خوب)</option>
                <option value="6">امتیاز ۶ از ۱۰ (متوسط)</option>
                <option value="4">امتیاز ۴ از ۱۰ (ضعیف)</option>
                <option value="2">امتیاز ۲ از ۱۰ (بسیار ضعیف)</option>
              </select>
              <button type="submit" class="rounded-xl bg-[#E50914] hover:bg-[#f6121d] text-white font-bold py-2.5 transition">ثبت دیدگاه</button>
            </div>
            <textarea id="rev-text" required rows="2" placeholder="نظر خود را درباره این فیلم بنویسید..." class="w-full rounded-xl bg-[#121218] border border-white/10 focus:border-white/30 focus:outline-none p-3 text-white"></textarea>
          </form>

          <div class="space-y-3">${reviewsHTML}</div>
        </div>
      </div>
    `;
  } catch (err) {
    content.innerHTML = `<div class="p-10 text-center text-xs text-[#E50914]">${esc(err.message)}</div>`;
  }
}

function closeMovieModal() {
  document.getElementById("movie-modal").classList.add("hidden");
  document.body.style.overflow = "";
}

// ==================== مشاور اختصاصی سکانس (Concierge Drawer) ====================

function addConciergeBubble(sender, text, movies = []) {
  const box = document.getElementById("concierge-messages");
  const isBot = sender === "bot";

  const cards =
    movies && movies.length
      ? `<div class="grid grid-cols-3 gap-2 mt-3">
          ${movies
            .map(
              (m) => `
            <div data-movie-open="${m.id}" class="cursor-pointer group rounded-lg overflow-hidden bg-black/50 border border-white/10 hover:border-white/30 transition">
              <img src="${esc(m.poster)}" alt="${esc(m.title_fa)}" class="w-full aspect-[2/3] object-cover" />
              <div class="p-1.5">
                <div class="text-[10px] font-bold text-white truncate">${esc(m.title_fa)}</div>
                <div class="text-[9px] text-[#46d369] font-semibold">${m.match_percent}% تناسب</div>
              </div>
            </div>`
            )
            .join("")}
         </div>`
      : "";

  const div = document.createElement("div");
  div.className = `flex ${isBot ? "justify-start" : "justify-end"}`;
  div.innerHTML = `
    <div class="max-w-[88%] rounded-2xl px-4 py-3 text-xs leading-relaxed ${
      isBot ? "bg-white/[0.06] border border-white/10 text-zinc-200" : "bg-[#E50914] text-white font-semibold"
    }">
      <p>${esc(text)}</p>
      ${cards}
    </div>
  `;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

async function sendConciergeMessage(text) {
  const clean = text.trim();
  if (!clean) return;
  addConciergeBubble("user", clean);
  document.getElementById("concierge-input").value = "";

  try {
    const res = await api.concierge(clean);
    if (res.mood) {
      setMood(res.mood);
      refreshCatalogForCurrentMood();
    }
    addConciergeBubble("bot", res.reply, res.movies || []);
  } catch (err) {
    addConciergeBubble("bot", err.message);
  }
}

// ==================== راه‌اندازی اولیه و اتصال رویدادها ====================

async function boot() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  window.addEventListener("scroll", () => {
    const header = document.getElementById("main-header");
    if (window.scrollY > 36) {
      header.classList.add("bg-[#08080b]/95", "backdrop-blur-xl", "border-b", "border-white/[0.07]");
    } else {
      header.classList.remove("bg-[#08080b]/95", "backdrop-blur-xl", "border-b", "border-white/[0.07]");
    }
  });

  updateHeaderUI();
  await refreshCatalogForCurrentMood();

  // چرخش خودکار ملایم بیلبورد هر ۸ ثانیه در صفحه اصلی
  setInterval(() => {
    if (state.view === "home" && state.heroList.length > 1 && !prefersReducedMotion() && !document.hidden) {
      state.heroIndex = (state.heroIndex + 1) % state.heroList.length;
      renderHeroSlide();
    }
  }, 8500);

  addConciergeBubble(
    "bot",
    "سلام، خوش آمدی به سکانس. از حال‌وهوای امشبت، زمان آزادت یا فیلمی که دوست داشتی بگو تا بهترین گزینه‌ها را برایت جدا کنم."
  );

  // رویدادهای کلیک سراسری
  document.body.addEventListener("click", async (e) => {
    const navEl = e.target.closest("[data-nav]");
    if (navEl) {
      navigateTo(navEl.dataset.nav);
      return;
    }

    const heroDot = e.target.closest("[data-hero-idx]");
    if (heroDot) {
      state.heroIndex = Number(heroDot.dataset.heroIdx);
      renderHeroSlide();
      return;
    }

    const qMood = e.target.closest("[data-quick-mood]");
    if (qMood) {
      setMood(qMood.dataset.quickMood);
      await refreshCatalogForCurrentMood();
      return;
    }

    const railBtn = e.target.closest("[data-rail-scroll]");
    if (railBtn) {
      const rail = document.getElementById(railBtn.dataset.railScroll);
      if (rail) {
        const delta = railBtn.dataset.dir === "left" ? -680 : 680;
        rail.scrollBy({ left: delta, behavior: "smooth" });
      }
      return;
    }



    const openMovie = e.target.closest("[data-movie-open]");
    if (openMovie) {
      document.getElementById("concierge-drawer").classList.add("hidden");
      openMovieModal(Number(openMovie.dataset.movieOpen));
      return;
    }

    const expType = e.target.closest("[data-exp-type]");
    if (expType) {
      state.exploreType = expType.dataset.expType;
      resetExploreAndRender();
      return;
    }

    const expMood = e.target.closest("[data-exp-mood]");
    if (expMood) {
      state.exploreMood = expMood.dataset.expMood;
      resetExploreAndRender();
      return;
    }

    const chip = e.target.closest("[data-concierge-chip]");
    if (chip) {
      sendConciergeMessage(chip.dataset.conciergeChip);
    }
  });

  // جستجوی سریع هدر -> هدایت مستقیم به نمای کاوش
  document.getElementById("header-search").addEventListener("input", (e) => {
    const val = e.target.value;
    document.getElementById("explore-search-input").value = val;
    if (state.view !== "explore" && val.trim().length > 0) {
      state.exploreLimit = EXPLORE_PAGE_SIZE;
      navigateTo("explore");
    } else if (state.view === "explore") {
      resetExploreAndRender();
    }
  });

  document.getElementById("explore-search-input").addEventListener("input", resetExploreAndRender);
  document.getElementById("explore-genre-select").addEventListener("change", resetExploreAndRender);
  document.getElementById("explore-sort-select").addEventListener("change", resetExploreAndRender);
  document.getElementById("explore-more-btn").addEventListener("click", () => {
    state.exploreLimit += EXPLORE_PAGE_SIZE;
    renderExploreView();
  });

  // دکمهٔ جستجو در هدر موبایل (نوار جستجوی هدر فقط از sm به بالا دیده می‌شود)
  document.getElementById("mobile-search-btn").addEventListener("click", () => {
    navigateTo("explore");
    setTimeout(() => document.getElementById("explore-search-input").focus(), 50);
  });

  // کنترل‌های دوربین و عکس سلفی در استودیو
  document.getElementById("start-camera-btn").addEventListener("click", startCameraStream);
  document.getElementById("stop-camera-btn").addEventListener("click", stopCameraStream);
  document.getElementById("open-newtab-camera-btn").addEventListener("click", () => {
    window.open(window.location.href, "_blank");
  });

  document.getElementById("capture-frame-btn").addEventListener("click", async () => {
    const video = document.getElementById("studio-video");
    if (!video.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.88);

    const preview = document.getElementById("studio-photo-preview");
    preview.src = dataUrl;
    preview.classList.remove("hidden");
    stopCameraStream();
    document.getElementById("camera-idle-placeholder").classList.add("hidden");
    await analyzeBase64FaceAndApply(dataUrl);
  });

  document.getElementById("selfie-file-input").addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    stopCameraStream();
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = async () => {
        const maxDim = 720;
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(img.width * scale);
        canvas.height = Math.round(img.height * scale);
        canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
        const resizedUrl = canvas.toDataURL("image/jpeg", 0.88);

        const preview = document.getElementById("studio-photo-preview");
        preview.src = resizedUrl;
        preview.classList.remove("hidden");
        document.getElementById("camera-idle-placeholder").classList.add("hidden");
        await analyzeBase64FaceAndApply(resizedUrl);
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
    e.target.value = "";
  });

  document.getElementById("studio-discover-btn").addEventListener("click", () => runStudioDiscovery(true));
  document.getElementById("studio-more-btn").addEventListener("click", () => runStudioDiscovery(false));

  // بستن مودال جزئیات فیلم و ثبت نظر
  document.getElementById("close-movie-modal").addEventListener("click", closeMovieModal);
  document.getElementById("movie-modal").addEventListener("click", (e) => {
    if (e.target.id === "movie-modal") closeMovieModal();
  });

  document.getElementById("movie-modal-content").addEventListener("submit", async (e) => {
    if (e.target.id !== "review-submit-form") return;
    e.preventDefault();
    const movieId = Number(e.target.dataset.movieId);
    const author_name = document.getElementById("rev-author").value.trim() || "تماشاگر سکانس";
    const user_rating = Number(document.getElementById("rev-score").value);
    const comment = document.getElementById("rev-text").value.trim();
    if (!comment) return;
    await api.postReview(movieId, { author_name, user_rating, comment });
    await openMovieModal(movieId);
  });

  // مشاور اختصاصی
  const drawer = document.getElementById("concierge-drawer");
  document.getElementById("open-concierge-btn").addEventListener("click", () => drawer.classList.remove("hidden"));
  document.getElementById("close-concierge-btn").addEventListener("click", () => drawer.classList.add("hidden"));
  drawer.addEventListener("click", (e) => {
    if (e.target.id === "concierge-drawer") drawer.classList.add("hidden");
  });
  document.getElementById("concierge-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendConciergeMessage(document.getElementById("concierge-input").value);
  });

}

boot().catch((err) => {
  console.error("Boot error:", err);
  const home = document.getElementById("view-home");
  if (home) {
    home.innerHTML = `<div class="max-w-md mx-auto py-20 text-center"><div class="bg-[#E50914]/20 border border-[#E50914]/40 rounded-2xl p-6 text-white"><h3 class="text-lg font-bold mb-2">خطا در بارگذاری سکانس</h3><p class="text-sm text-zinc-300 mb-4">${esc(String(err.message || err))}</p><button onclick="location.reload()" class="px-4 py-2 rounded-xl bg-[#E50914] text-white text-sm font-bold">بارگذاری مجدد</button></div></div>`;
  }
});
