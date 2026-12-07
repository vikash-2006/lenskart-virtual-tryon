// --- DOM Elements ---
const video = document.getElementById("webcam");
const uploadedPhoto = document.getElementById("uploadedPhoto");
const canvas = document.getElementById("overlay");
const startCamBtn = document.getElementById("startCamBtn");
const uploadBtn = document.getElementById("uploadBtn");
const photoUpload = document.getElementById("photoUpload");
const analyzeBtn = document.getElementById("analyzeBtn");
const analysisResult = document.getElementById("analysisResult");
const framesList = document.getElementById("framesList");
const sizeSlider = document.getElementById("sizeSlider");
const sizeVal = document.getElementById("sizeVal");
const catalogGrid = document.getElementById("catalogGrid");
const globalSearch = document.getElementById("globalSearch");
const searchSuggestions = document.getElementById("searchSuggestions");
const themeToggle = document.getElementById("themeToggle");
const sidebar = document.getElementById("sidebar");
const sidebarToggle = document.getElementById("sidebarToggle");
const authModal = document.getElementById("authModal");
const authOpenBtn = document.getElementById("authOpenBtn");
const authCloseBtn = document.getElementById("authCloseBtn");
const toastContainer = document.getElementById("toastContainer");

const ctx = canvas.getContext("2d");
let latestLandmarks = null;
let selectedFrameImg = null;
let frameScale = 1.05;
let faceMesh = null;
let isTracking = false;
let allFramesCache = [];
let lastLogId = null;
let wishlist = new Set(JSON.parse(localStorage.getItem("lenskart_wishlist") || "[]"));

// --- Toast Notifications ---
function showToast(msg) {
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  toastContainer.appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

// --- Theme Switcher ---
const savedTheme = localStorage.getItem("theme") || "dark";
document.documentElement.setAttribute("data-theme", savedTheme);
themeToggle.textContent = savedTheme === "dark" ? "☀️" : "🌙";

themeToggle.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme");
  const next = current === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("theme", next);
  themeToggle.textContent = next === "dark" ? "☀️" : "🌙";
  showToast(`Switched to ${next} mode`);
});

// --- Navigation & Sidebar ---
function switchView(viewName) {
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.getElementById(`view-${viewName}`)?.classList.add("active");
  document.querySelectorAll(".nav-item").forEach((n) => {
    n.classList.toggle("active", n.dataset.view === viewName);
  });
  sidebar.classList.remove("open");
  if (viewName === "catalog" && !allFramesCache.length) loadCatalog();
  if (viewName === "analytics") loadAnalytics();
}

async function loadAnalytics() {
  try {
    const [aRes, tRes] = await Promise.all([fetch("/api/analytics"), fetch("/api/telemetry")]);
    const data = await aRes.json();
    const tel = await tRes.json();
    const chart = document.querySelector("#view-analytics .bar-chart");
    if (chart && data.distribution?.length) {
      chart.innerHTML = data.distribution
        .map((d) => `<div class="bar-row"><span>${d.shape}</span><div class="bar-track"><div class="bar-fill" style="width:${d.pct}%"></div></div><span>${d.pct}%</span></div>`)
        .join("");
    }
    const kpiCards = document.querySelectorAll("#view-analytics .kpi-card");
    if (kpiCards.length >= 3 && tel.requests > 0) {
      kpiCards[1].querySelector(".kpi-label").textContent = "Avg Stage Latency (YOLO / MP)";
      kpiCards[1].querySelector(".kpi-value").textContent = `${tel.avg_yolo_ms} / ${tel.avg_mediapipe_ms} ms`;
      kpiCards[2].querySelector(".kpi-label").textContent = "A/B Agreement & Drift";
      kpiCards[2].querySelector(".kpi-value").textContent = `${Math.round((tel.ab_agreement_rate ?? 1) * 100)}% • ${tel.drift_alerts} Drift`;
    }
  } catch {}
}

document.querySelectorAll("[data-view]").forEach((el) => {
  el.addEventListener("click", () => switchView(el.dataset.view));
});
document.querySelectorAll("[data-goto]").forEach((el) => {
  el.addEventListener("click", () => switchView(el.dataset.goto));
});
sidebarToggle.addEventListener("click", () => {
  if (window.innerWidth <= 900) sidebar.classList.toggle("open");
  else sidebar.classList.toggle("collapsed");
});

// --- Auth Modal ---
authOpenBtn.addEventListener("click", () => (authModal.hidden = false));
authCloseBtn.addEventListener("click", () => (authModal.hidden = true));
authModal.addEventListener("click", (e) => {
  if (e.target === authModal) authModal.hidden = true;
});

document.querySelectorAll(".auth-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".auth-tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    const mode = tab.dataset.auth;
    document.getElementById("authTitle").textContent =
      mode === "login" ? "Welcome Back" : mode === "signup" ? "Create Account" : "Reset Password";
    document.getElementById("authSubmitBtn").textContent =
      mode === "login" ? "Sign In" : mode === "signup" ? "Sign Up" : "Send Reset Link";
    document.getElementById("authPasswordGroup").hidden = mode === "forgot";
  });
});

document.getElementById("authForm").addEventListener("submit", (e) => {
  e.preventDefault();
  authModal.hidden = true;
  showToast("Signed in as " + document.getElementById("authEmail").value);
});

document.getElementById("settingsForm").addEventListener("submit", (e) => {
  e.preventDefault();
  showToast("Preferences saved!");
});

// --- Catalog & Instant Search ---
async function loadCatalog() {
  catalogGrid.innerHTML = '<div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div>';
  try {
    const res = await fetch("/api/frames");
    const data = await res.json();
    allFramesCache = data.frames || [];
    renderFrameCards(catalogGrid, allFramesCache, true);
  } catch {
    catalogGrid.innerHTML = "<p>Could not load catalog.</p>";
  }
}

document.querySelectorAll("#view-catalog .pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll("#view-catalog .pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    const style = pill.dataset.filter;
    const filtered = style === "All" ? allFramesCache : allFramesCache.filter((f) => f.style === style);
    renderFrameCards(catalogGrid, filtered, true);
  });
});

globalSearch.addEventListener("input", async () => {
  const q = globalSearch.value.trim().toLowerCase();
  if (!q) { searchSuggestions.hidden = true; return; }
  if (!allFramesCache.length) {
    try { const r = await fetch("/api/frames"); allFramesCache = (await r.json()).frames || []; } catch {}
  }
  const matches = allFramesCache.filter(
    (f) => f.name.toLowerCase().includes(q) || f.style.toLowerCase().includes(q)
  ).slice(0, 5);
  if (!matches.length) { searchSuggestions.hidden = true; return; }
  searchSuggestions.innerHTML = matches
    .map((f) => `<div class="search-item" data-img="${f.image_path}"><span>${f.name}</span><strong>₹${f.price_inr}</strong></div>`)
    .join("");
  searchSuggestions.hidden = false;
  searchSuggestions.querySelectorAll(".search-item").forEach((item) => {
    item.addEventListener("click", () => {
      searchSuggestions.hidden = true;
      switchView("studio");
      selectFrameImage(item.dataset.img);
    });
  });
});

// --- Size & Vertical Position Sliders ---
const offsetYSlider = document.getElementById("offsetYSlider");
const offsetYVal = document.getElementById("offsetYVal");
let frameOffsetY = 0;

function setFrameOffsetY(val) {
  frameOffsetY = Math.max(-50, Math.min(50, Math.round(val)));
  if (offsetYSlider) offsetYSlider.value = frameOffsetY;
  if (offsetYVal) offsetYVal.textContent = `${frameOffsetY} px`;
  drawGlassesOverlay();
}

sizeSlider.addEventListener("input", () => {
  frameScale = parseFloat(sizeSlider.value);
  sizeVal.textContent = `${frameScale.toFixed(2)}x`;
  drawGlassesOverlay();
});

offsetYSlider?.addEventListener("input", () => {
  setFrameOffsetY(parseInt(offsetYSlider.value, 10));
});

// Slide glasses up/down directly on the video/photo without scrolling the page
const videoWrapper = document.getElementById("videoWrapper");
videoWrapper?.addEventListener("wheel", (e) => {
  e.preventDefault();
  setFrameOffsetY(frameOffsetY + (e.deltaY > 0 ? 2 : -2));
}, { passive: false });

let dragStartY = null;
let dragStartOffset = 0;
videoWrapper?.addEventListener("pointerdown", (e) => {
  dragStartY = e.clientY;
  dragStartOffset = frameOffsetY;
  videoWrapper.setPointerCapture(e.pointerId);
});
videoWrapper?.addEventListener("pointermove", (e) => {
  if (dragStartY === null) return;
  e.preventDefault();
  setFrameOffsetY(dragStartOffset + (e.clientY - dragStartY) * 0.5);
});
videoWrapper?.addEventListener("pointerup", () => { dragStartY = null; });
videoWrapper?.addEventListener("pointercancel", () => { dragStartY = null; });

let activeLensTint = "none";
let activePersonIdx = 0;
let selectedFrameImgs = [null, null];

document.querySelectorAll("#personTargetPills .pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll("#personTargetPills .pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    activePersonIdx = parseInt(pill.dataset.person, 10) || 0;
    showToast(`Selecting frames for Person ${activePersonIdx + 1}`);
  });
});

document.querySelectorAll("#tintPills .pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll("#tintPills .pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    activeLensTint = pill.dataset.tint;
    drawGlassesOverlay();
  });
});

// --- MediaPipe FaceMesh Multi-Face Live Tracking (up to 2 faces) ---
let targetFaces = [];
let latestFaces = [];
let targetPoses = [];
let latestPoses = [];
let isProcessingFrame = false;
let isScanning = false;
let overlayDirty = false;

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothFaces() {
  const alpha = 0.35;
  let changed = overlayDirty;
  overlayDirty = false;
  latestFaces = targetFaces.map((target, idx) => {
    const prev = latestFaces[idx];
    if (!prev) { changed = true; return target; }
    const out = {};
    for (const key of Object.keys(target)) {
      const dx = Math.abs(target[key][0] - prev[key][0]);
      const dy = Math.abs(target[key][1] - prev[key][1]);
      if (dx > 0.25 || dy > 0.25) {
        changed = true;
        out[key] = [lerp(prev[key][0], target[key][0], alpha), lerp(prev[key][1], target[key][1], alpha)];
      } else {
        out[key] = [target[key][0], target[key][1]];
      }
    }
    return out;
  });
  latestPoses = targetPoses.map((tp, idx) => {
    const prev = latestPoses[idx];
    if (!prev) { changed = true; return { ...tp }; }
    return { yaw: lerp(prev.yaw, tp.yaw, alpha), pitch: lerp(prev.pitch, tp.pitch, alpha) };
  });
  latestLandmarks = latestFaces[0] || null;
  latestPose = latestPoses[0] || { yaw: 0, pitch: 0 };
  return changed;
}

function initFaceMesh() {
  if (typeof FaceMesh === "undefined" || faceMesh) return;
  faceMesh = new FaceMesh({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`,
  });
  faceMesh.setOptions({ maxNumFaces: 2, refineLandmarks: false, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  faceMesh.onResults((results) => {
    isProcessingFrame = false;
    if (!results.multiFaceLandmarks?.length) {
      if (latestFaces.length) ctx.clearRect(0, 0, canvas.width, canvas.height);
      targetFaces = [];
      latestFaces = [];
      return;
    }
    const w = canvas.width, h = canvas.height;
    const parsed = results.multiFaceLandmarks.map((lm) => {
      const face = {
        left_eye_center: [((lm[33].x + lm[133].x) / 2) * w, ((lm[33].y + lm[133].y) / 2) * h],
        right_eye_center: [((lm[362].x + lm[263].x) / 2) * w, ((lm[362].y + lm[263].y) / 2) * h],
        nose_bridge: [lm[168].x * w, lm[168].y * h],
        cheek_left: [lm[234].x * w, lm[234].y * h],
        cheek_right: [lm[454].x * w, lm[454].y * h],
      };
      const pose = {
        yaw: Math.max(-45, Math.min(45, (lm[454].z - lm[234].z) * 180)),
        pitch: Math.max(-35, Math.min(35, (lm[152].z - lm[10].z) * 160)),
      };
      return { face, pose };
    });
    // Sort left-to-right so Person 1 is consistently left and Person 2 is right
    parsed.sort((a, b) => a.face.nose_bridge[0] - b.face.nose_bridge[0]);
    targetFaces = parsed.map((p) => p.face);
    targetPoses = parsed.map((p) => p.pose);
    overlayDirty = true;
  });
}

let lastMeshTime = 0;
function trackLoop(now = 0) {
  if (!isTracking) return;
  if (!isScanning && faceMesh && video.readyState >= 2 && !isProcessingFrame && now - lastMeshTime >= 65) {
    lastMeshTime = now;
    isProcessingFrame = true;
    faceMesh.send({ image: video }).catch(() => { isProcessingFrame = false; });
  }
  if (!isScanning && targetFaces.length && smoothFaces()) {
    drawGlassesOverlay();
  }
  requestAnimationFrame(trackLoop);
}

startCamBtn.addEventListener("click", async () => {
  try {
    uploadedPhoto.hidden = true;
    video.hidden = false;
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 480 }, height: { ideal: 360 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth || 480;
      canvas.height = video.videoHeight || 360;
      if (videoWrapper) videoWrapper.style.aspectRatio = `${canvas.width} / ${canvas.height}`;
      initFaceMesh();
      isTracking = true;
      trackLoop();
      showToast("Camera started — live tracking active");
    };
  } catch (err) {
    showToast("Camera error: " + err.message);
  }
});

let compressedUploadBlob = null;
function compressImageElement(imgEl, maxW = 360) {
  const natW = imgEl.naturalWidth || 360;
  const natH = imgEl.naturalHeight || 270;
  const scale = natW > maxW ? maxW / natW : 1.0;
  const w = Math.round(natW * scale);
  const h = Math.round(natH * scale);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  c.getContext("2d").drawImage(imgEl, 0, 0, w, h);
  return new Promise((resolve) => c.toBlob((b) => resolve({ blob: b, w, h }), "image/jpeg", 0.80));
}

uploadBtn.addEventListener("click", () => photoUpload.click());
photoUpload.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  isTracking = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const reader = new FileReader();
  reader.onload = (ev) => {
    uploadedPhoto.onload = async () => {
      video.hidden = true;
      uploadedPhoto.hidden = false;
      const { blob, w, h } = await compressImageElement(uploadedPhoto, 360);
      compressedUploadBlob = blob || file;
      canvas.width = w;
      canvas.height = h;
      if (videoWrapper) videoWrapper.style.aspectRatio = `${w} / ${h}`;
      analyzeBlob(compressedUploadBlob);
    };
    uploadedPhoto.src = ev.target.result;
  };
  reader.readAsDataURL(file);
});

async function analyzeBlob(blob, landmarkScale = 1) {
  const wrapper = document.getElementById("videoWrapper");
  isScanning = true;
  document.body.classList.add("is-scanning");
  wrapper?.classList.add("scanning");
  const formData = new FormData();
  formData.append("file", blob, "frame.jpg");
  analysisResult.innerHTML = '<div class="skeleton" style="height:68px;"></div>';
  framesList.innerHTML = '<div class="skeleton"></div><div class="skeleton"></div>';

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json();
      analysisResult.innerHTML = `<p>Error: ${err.detail || "Analysis failed"}</p>`;
      framesList.innerHTML = "";
      return;
    }
    const data = await res.json();
    lastLogId = data.log_id || null;
    let lm = data.landmarks || null;
    if (lm && landmarkScale !== 1) {
      const scaled = {};
      for (const [k, pt] of Object.entries(lm)) {
        scaled[k] = [pt[0] * landmarkScale, pt[1] * landmarkScale];
      }
      lm = scaled;
    }
    latestLandmarks = lm;
    latestFaces = latestLandmarks ? [latestLandmarks] : [];
    if (data.head_pose) {
      latestPose = { yaw: data.head_pose.yaw || 0, pitch: data.head_pose.pitch || 0 };
      latestPoses = [latestPose];
    }
    window.lastRecommendedFrames = data.recommended_frames || [];
    const dims = data.frame_dimensions || {};
    const estPdMm = dims.pd_mm || Math.round((data.pd_ratio || 0.44) * 138);
    const pose = data.head_pose || { yaw: 0, pitch: 0, roll: 0 };
    const skin = data.skin_tone || { undertone: "Neutral", recommended_colors: [], lighting_factor: 1.0 };
    window.latestLightingFactor = skin.lighting_factor || 1.0;
    const tel = data.telemetry || {};
    const warningHtml = data.warning
      ? `<p style="color:var(--danger);font-weight:600;margin-top:0.5rem;">⚠️ ${data.warning} (${Math.round((data.glasses_confidence || 0) * 100)}%)</p>`
      : "";
    analysisResult.innerHTML = `
      <p><strong>Face Shape:</strong> ${data.face_shape} (${Math.round(data.confidence * 100)}%)</p>
      <p><strong>Recommended Size:</strong> ${data.recommended_size} • <strong>PD:</strong> ${estPdMm} mm (${dims.calibrated_by || "auto"})</p>
      <p><strong>Exact Frame Spec:</strong> ${dims.spec || "52-18-140 mm"}</p>
      <p><strong>Skin Undertone:</strong> ${skin.undertone} (${(skin.recommended_colors || []).slice(0, 3).join(", ")})</p>
      <p><strong>3D Head Pose:</strong> Yaw ${pose.yaw}° • Pitch ${pose.pitch}° • Roll ${pose.roll}°</p>
      <p><strong>Latency:</strong> ${data.inference_ms ?? "—"} ms <small style="color:var(--muted)">(YOLO ${tel.yolo_ms ?? 0} | MP ${tel.mediapipe_ms ?? 0} | Cls ${tel.classifier_ms ?? 0}${tel.quantized_int8 ? " • INT8" : ""})</small></p>
      ${warningHtml}
    `;
    renderFrameCards(framesList, window.lastRecommendedFrames, false);
    drawGlassesOverlay();
    analyzeBtn.textContent = "↻ Rescan Face";
    const postScanActions = document.getElementById("postScanActions");
    if (postScanActions) postScanActions.hidden = false;
    showToast(data.warning || `Detected ${data.face_shape} face • ${data.recommended_size} fit`);
  } finally {
    isScanning = false;
    document.body.classList.remove("is-scanning");
    wrapper?.classList.remove("scanning");
  }
}

function triggerScan() {
  if (!uploadedPhoto.hidden && (compressedUploadBlob || photoUpload.files[0])) {
    analyzeBlob(compressedUploadBlob || photoUpload.files[0]);
    return;
  }
  if (!video.srcObject) { showToast("Start camera or upload a photo first."); return; }
  const cw = canvas.width || 480;
  const ch = canvas.height || 360;
  const sendW = Math.min(cw, 360);
  const sendH = Math.max(1, Math.round(ch * (sendW / cw)));
  const temp = document.createElement("canvas");
  temp.width = sendW;
  temp.height = sendH;
  temp.getContext("2d").drawImage(video, 0, 0, sendW, sendH);
  const landmarkScale = cw / sendW;
  temp.toBlob((blob) => analyzeBlob(blob, landmarkScale), "image/jpeg", 0.80);
}

analyzeBtn.addEventListener("click", triggerScan);
document.getElementById("rescanBtn")?.addEventListener("click", () => {
  document.getElementById("videoWrapper")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  triggerScan();
});

document.getElementById("newPersonBtn")?.addEventListener("click", () => {
  lastLogId = null;
  compressedUploadBlob = null;
  if (photoUpload) photoUpload.value = "";
  latestLandmarks = null;
  latestFaces = [];
  targetFaces = [];
  latestPoses = [];
  targetPoses = [];
  selectedFrameImg = null;
  selectedFrameImgs = [null, null];
  window.lastRecommendedFrames = [];
  frameScale = 1.05;
  if (sizeSlider) sizeSlider.value = "1.05";
  if (sizeVal) sizeVal.textContent = "1.05x";
  setFrameOffsetY(0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!video.srcObject) {
    uploadedPhoto.hidden = true;
    uploadedPhoto.removeAttribute("src");
    video.hidden = false;
  } else {
    uploadedPhoto.hidden = true;
    video.hidden = false;
  }

  analyzeBtn.textContent = "Analyze & Recommend";
  const postScanActions = document.getElementById("postScanActions");
  if (postScanActions) postScanActions.hidden = true;
  analysisResult.innerHTML = "<p>Ready for a <strong>new person</strong>! Position face in camera or upload a photo, then click <strong>Analyze &amp; Recommend</strong>.</p>";
  framesList.innerHTML = "";
  document.getElementById("videoWrapper")?.scrollIntoView({ behavior: "smooth", block: "center" });
  showToast("Cleared! Ready for a new person to scan.");
});

function selectFrameImage(src) {
  const img = new Image();
  img.onload = () => {
    selectedFrameImgs[activePersonIdx] = img;
    selectedFrameImg = selectedFrameImgs[0] || img;
    drawGlassesOverlay();
  };
  img.src = src;
}

function renderFrameCards(container, frames, switchToStudio) {
  if (!frames.length) { container.innerHTML = "<p>No matching frames found.</p>"; return; }
  const imgAttrs = switchToStudio ? 'loading="lazy" decoding="async"' : 'loading="eager" decoding="async"';
  container.innerHTML = frames
    .map((f, idx) => {
      const wished = wishlist.has(f.id);
      const matchBadge = f.match_score ? `<span style="display:inline-block;margin-bottom:0.35rem;padding:0.15rem 0.55rem;border-radius:999px;background:rgba(16,185,129,0.14);color:var(--success);font-size:0.74rem;font-weight:700;">${f.match_score}% Match</span>` : "";
      return `
      <div class="frame-card" data-img="${f.image_path}" style="animation-delay:${idx * 50}ms;">
        ${matchBadge}
        <img src="${f.image_path}" alt="${f.name}" ${imgAttrs} />
        <h4>${f.name}</h4>
        <p>${f.style} • ${f.size_category} • ★ 4.8</p>
        <div class="price">₹${f.price_inr}</div>
        <div class="card-actions">
          <button type="button" class="mini-btn qv-btn">Quick View</button>
          <button type="button" class="mini-btn bag-btn">+ Bag</button>
          <button type="button" class="mini-btn wish-btn" style="${wished ? "color:var(--danger);" : ""}">${wished ? "♥" : "♡"}</button>
        </div>
      </div>`;
    })
    .join("");
  container.querySelectorAll(".frame-card").forEach((card, i) => {
    const f = frames[i];
    card.addEventListener("click", (e) => {
      if (e.target.closest(".mini-btn")) return;
      container.querySelectorAll(".frame-card").forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      if (switchToStudio) switchView("studio");
      selectFrameImage(card.dataset.img);
      if (lastLogId && f.id) {
        fetch("/api/tryon/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ log_id: lastLogId, frame_id: f.id }),
        }).catch(() => {});
      }
    });
    card.querySelector(".qv-btn")?.addEventListener("click", () => openQuickView(f));
    card.querySelector(".bag-btn")?.addEventListener("click", () => addToCart(f.id, f.name, f.price_inr));
    card.querySelector(".wish-btn")?.addEventListener("click", (e) => {
      const btn = e.currentTarget;
      const saved = wishlist.has(f.id);
      if (saved) wishlist.delete(f.id);
      else wishlist.add(f.id);
      localStorage.setItem("lenskart_wishlist", JSON.stringify([...wishlist]));
      btn.textContent = saved ? "♡" : "♥";
      btn.style.color = saved ? "" : "var(--danger)";
      showToast(saved ? `Removed ${f.name} from wishlist` : `Saved ${f.name} to wishlist`);
    });
  });
}

const qvModal = document.getElementById("quickViewModal");
function openQuickView(f) {
  document.getElementById("qvImg").src = f.image_path;
  document.getElementById("qvTitle").textContent = f.name;
  document.getElementById("qvMeta").textContent = `${f.style} • ${f.size_category} Fit • Best for ${f.recommended_shapes}`;
  document.getElementById("qvPrice").textContent = `₹${f.price_inr}`;
  document.getElementById("qvTryBtn").onclick = () => {
    qvModal.hidden = true;
    switchView("studio");
    selectFrameImage(f.image_path);
  };
  qvModal.hidden = false;
}
document.getElementById("qvCloseBtn")?.addEventListener("click", () => (qvModal.hidden = true));
qvModal?.addEventListener("click", (e) => { if (e.target === qvModal) qvModal.hidden = true; });
document.getElementById("notifBtn")?.addEventListener("click", () => showToast("All 30+ frames & AI engine are up to date"));

function drawGlassesOverlay() {
  const faces = latestFaces.length ? latestFaces : (latestLandmarks ? [latestLandmarks] : []);
  if (!faces.length) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  faces.forEach((faceLm, idx) => {
    const frameImg = selectedFrameImgs[idx] || selectedFrameImgs[0] || selectedFrameImg;
    if (!frameImg) return;
    const pose = latestPoses[idx] || latestPose || { yaw: 0, pitch: 0 };
    const { left_eye_center, right_eye_center, nose_bridge, cheek_left, cheek_right } = faceLm;
    const faceWidth = Math.hypot(cheek_right[0] - cheek_left[0], cheek_right[1] - cheek_left[1]);
    const glassesWidth = faceWidth * frameScale;
    const glassesHeight = glassesWidth * (frameImg.height / frameImg.width);
    const angle = Math.atan2(right_eye_center[1] - left_eye_center[1], right_eye_center[0] - left_eye_center[0]);

    const yawDeg = pose.yaw || 0;
    const yawRad = (yawDeg * Math.PI) / 180;
    const pitchRad = ((pose.pitch || 0) * Math.PI) / 180;
    const scaleX = Math.max(0.55, Math.cos(yawRad));
    const scaleY = Math.max(0.7, Math.cos(pitchRad));
    const skewY = Math.sin(yawRad) * 0.12;

    ctx.save();
    ctx.translate(nose_bridge[0], nose_bridge[1] + frameOffsetY);
    ctx.rotate(angle);
    ctx.transform(scaleX, skewY, 0, scaleY, 0, 0);

    if (Math.abs(yawDeg) > 10) {
      const clipRatio = Math.min(0.14, (Math.abs(yawDeg) - 10) * 0.004);
      const clipX = yawDeg > 0 ? -glassesWidth / 2 : -glassesWidth / 2 + glassesWidth * clipRatio;
      const clipW = glassesWidth * (1 - clipRatio);
      ctx.beginPath();
      ctx.rect(clipX, -glassesHeight / 2, clipW, glassesHeight);
      ctx.clip();
    }

    const drawLensRect = (x, y, w, h) => {
      if (ctx.roundRect) ctx.roundRect(x, y, w, h, 12);
      else ctx.rect(x, y, w, h);
    };

    if (activeLensTint && activeLensTint !== "none") {
      ctx.fillStyle = activeLensTint;
      const lw = glassesWidth * 0.36;
      const lh = glassesHeight * 0.64;
      ctx.beginPath();
      drawLensRect(-glassesWidth * 0.43, -lh / 2, lw, lh);
      drawLensRect(glassesWidth * 0.07, -lh / 2, lw, lh);
      ctx.fill();
    }

    const lightFactor = window.latestLightingFactor || 1.0;
    ctx.globalAlpha = Math.max(0.82, Math.min(1.0, 0.72 + lightFactor * 0.25));
    ctx.drawImage(frameImg, -glassesWidth / 2, -glassesHeight / 2, glassesWidth, glassesHeight);
    ctx.globalAlpha = 1.0;

    const glareGrad = ctx.createLinearGradient(-glassesWidth * 0.4, -glassesHeight * 0.4, glassesWidth * 0.4, glassesHeight * 0.4);
    glareGrad.addColorStop(0, "rgba(255, 255, 255, 0.0)");
    glareGrad.addColorStop(0.45, "rgba(255, 255, 255, 0.14)");
    glareGrad.addColorStop(0.55, "rgba(255, 255, 255, 0.0)");
    ctx.fillStyle = glareGrad;
    const gw = glassesWidth * 0.34;
    const gh = glassesHeight * 0.56;
    ctx.beginPath();
    drawLensRect(-glassesWidth * 0.42, -gh / 2, gw, gh);
    drawLensRect(glassesWidth * 0.08, -gh / 2, gw, gh);
    ctx.fill();

    ctx.restore();
  });
}

// --- 1. Download Try-On Snapshot ---
document.getElementById("captureBtn")?.addEventListener("click", () => {
  const snap = document.createElement("canvas");
  snap.width = canvas.width || 640;
  snap.height = canvas.height || 480;
  const sctx = snap.getContext("2d");
  if (!uploadedPhoto.hidden) {
    sctx.drawImage(uploadedPhoto, 0, 0, snap.width, snap.height);
  } else if (video.srcObject) {
    sctx.drawImage(video, 0, 0, snap.width, snap.height);
  } else {
    showToast("Start camera or upload a photo first.");
    return;
  }
  sctx.drawImage(canvas, 0, 0, snap.width, snap.height);
  const link = document.createElement("a");
  link.download = "lenskart-tryon-snapshot.png";
  link.href = snap.toDataURL("image/png");
  link.click();
  showToast("Snapshot downloaded!");
});

// --- 2. Side-by-Side Frame Comparison ---
const compareModal = document.getElementById("compareModal");
document.getElementById("compareBtn")?.addEventListener("click", () => {
  const items = (window.lastRecommendedFrames || allFramesCache).slice(0, 3);
  if (!items.length) { showToast("Analyze a face or open Catalog first."); return; }
  document.getElementById("compareGrid").innerHTML = items.map((f) => `
    <div class="frame-card">
      <img src="${f.image_path}" alt="${f.name}" />
      <h4>${f.name}</h4>
      <p>${f.style} • ${f.size_category}</p>
      <div class="price">₹${f.price_inr}</div>
      <button type="button" class="mini-btn" style="margin-top:0.5rem;" onclick="addToCart(${f.id}, '${f.name.replace(/'/g, "\\'")}', ${f.price_inr})">+ Add to Bag</button>
    </div>
  `).join("");
  compareModal.hidden = false;
});
document.getElementById("compareCloseBtn")?.addEventListener("click", () => (compareModal.hidden = true));

// --- 3. Shopping Cart (localStorage) ---
let cart = JSON.parse(localStorage.getItem("lenskart_cart") || "[]");
function updateCartUI() {
  document.getElementById("cartCount").textContent = cart.length;
  const list = document.getElementById("cartItems");
  const totalEl = document.getElementById("cartTotal");
  if (!list) return;
  if (!cart.length) {
    list.innerHTML = "<p style='color:var(--muted)'>Your bag is empty.</p>";
    totalEl.textContent = "";
    return;
  }
  list.innerHTML = cart.map((item, idx) => `
    <div style="display:flex;justify-content:space-between;align-items:center;padding:0.5rem 0;border-bottom:1px solid var(--border);">
      <span>${item.name}</span>
      <span><strong>₹${item.price}</strong> <button class="mini-btn" onclick="removeFromCart(${idx})">✕</button></span>
    </div>
  `).join("");
  const sum = cart.reduce((acc, i) => acc + i.price, 0);
  totalEl.textContent = `Total: ₹${sum}`;
}
window.addToCart = (id, name, price) => {
  cart.push({ id, name, price });
  localStorage.setItem("lenskart_cart", JSON.stringify(cart));
  updateCartUI();
  showToast(`Added ${name} to bag`);
};
window.removeFromCart = (idx) => {
  cart.splice(idx, 1);
  localStorage.setItem("lenskart_cart", JSON.stringify(cart));
  updateCartUI();
};
const cartModal = document.getElementById("cartModal");
document.getElementById("cartBtn")?.addEventListener("click", () => { updateCartUI(); cartModal.hidden = false; });
document.getElementById("cartCloseBtn")?.addEventListener("click", () => (cartModal.hidden = true));
document.getElementById("checkoutBtn")?.addEventListener("click", () => {
  if (!cart.length) return;
  cart = [];
  localStorage.setItem("lenskart_cart", "[]");
  updateCartUI();
  cartModal.hidden = true;
  showToast("Order placed! Thank you for shopping with Lenskart AI.");
});
updateCartUI();
setTimeout(() => {
  if (!allFramesCache.length) {
    fetch("/api/frames")
      .then((r) => r.json())
      .then((d) => { allFramesCache = d.frames || []; })
      .catch(() => {});
  }
}, 900);

