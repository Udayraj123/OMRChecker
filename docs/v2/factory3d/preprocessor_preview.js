/**
 * Preprocessor bay miniatures from event attrs
 * (``preview_pre`` / ``preview_post`` / ``preview_steps``).
 * Shared by every ``omr.file.preprocessor.*`` / ``pp.*`` bay.
 */

const FALLBACK_URLS = Object.freeze([
  "/samples/factory/assets/crop_preview.jpg",
  "samples/factory/assets/crop_preview.jpg",
  "docs/v2/samples/factory/assets/crop_preview.jpg",
]);

/** Normalize ndjson preview paths to URLs that work under Vite (:8765) and static hosts. */
export function resolvePreviewAssetUrl(path) {
  if (!path) return null;
  const raw = String(path).trim();
  if (!raw) return null;
  if (
    /^https?:\/\//i.test(raw) ||
    raw.startsWith("blob:") ||
    raw.startsWith("data:")
  ) {
    return raw;
  }
  let cleaned = raw.replace(/^(\.\/)+/, "");
  if (cleaned.startsWith("docs/v2/samples/factory/")) {
    cleaned = cleaned.slice("docs/v2/".length);
  }
  if (cleaned.startsWith("samples/factory/")) {
    return `/${cleaned}`;
  }
  if (cleaned.startsWith("/samples/factory/")) {
    return cleaned;
  }
  if (cleaned.startsWith("assets/")) {
    return `/samples/factory/${cleaned}`;
  }
  return cleaned.startsWith("/") ? cleaned : `/${cleaned}`;
}

export function createPreviewImageCache({ maxEntries = 64 } = {}) {
  const cache = new Map();
  const listeners = new Set();

  function notify() {
    for (const fn of listeners) {
      try {
        fn();
      } catch (_err) {
        /* ignore */
      }
    }
  }

  function onUpdate(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  function get(url, cacheKey) {
    const resolved = resolvePreviewAssetUrl(url);
    if (!resolved) return null;
    const existing = cache.get(cacheKey);
    if (existing) {
      cache.delete(cacheKey);
      cache.set(cacheKey, existing);
      return existing;
    }
    while (cache.size >= maxEntries) {
      const oldest = cache.keys().next().value;
      cache.delete(oldest);
    }
    const entry = {
      url: resolved,
      image: new Image(),
      ready: false,
      failed: false,
    };
    entry.image.decoding = "async";
    entry.image.onload = () => {
      entry.ready = true;
      notify();
    };
    entry.image.onerror = () => {
      entry.failed = true;
      notify();
    };
    entry.image.src = resolved;
    cache.set(cacheKey, entry);
    return entry;
  }

  function clear() {
    cache.clear();
  }

  return { get, onUpdate, clear, FALLBACK_URLS };
}

/** @deprecated Use createPreviewImageCache */
export const createCropImageCache = createPreviewImageCache;

function snakeFromKind(kind) {
  const rest = String(kind || "").replace(/^omr\.file\.preprocessor\./, "");
  return rest.split(".")[0] || "";
}

function bayIdFromSnake(snake) {
  return snake ? `pp.${snake}` : null;
}

function formatShape(shape) {
  if (!Array.isArray(shape) || shape.length < 2) return null;
  const h = Number(shape[0]);
  const w = Number(shape[1]);
  if (!Number.isFinite(h) || !Number.isFinite(w)) return null;
  return `${Math.round(h)}×${Math.round(w)}`;
}

function normalizePreviewAttrs(event) {
  const attrs = event.attrs || {};
  const kind = event.kind || "";
  const snake = snakeFromKind(kind);
  const bayId = attrs.bay || bayIdFromSnake(snake);
  const pre = attrs.preview_pre || attrs.crop_preview_pre || null;
  const post = attrs.preview_post || attrs.crop_preview_post || null;
  // Latch only when both paths exist — never show a one-sided pre|post pair.
  if (!bayId || !pre || !post) return null;
  const steps = Array.isArray(attrs.preview_steps)
    ? attrs.preview_steps
        .map((step) => ({
          id: step.id || "step",
          label: step.label || step.id || "step",
          path: step.path || null,
          shape: step.shape || null,
        }))
        .filter((step) => step.path)
    : [];
  return {
    bayId,
    snake,
    sheetId: event.sheet_id || "sheet",
    seq: event.seq || 0,
    label: attrs.preprocessor || snake || bayId,
    pre,
    // Never alias post→pre: identical thumbs hide CropPage / warp bugs.
    post,
    preShape: attrs.pre_shape || attrs.preview_pre_shape || null,
    postShape: attrs.post_shape || attrs.preview_post_shape || null,
    steps,
  };
}

/**
 * Finished preprocessor previews indexed by bay → sheet → preview.
 * Prefers the parent kind (no extra ``.`` suffix); falls back to nested
 * ``apply_transform`` / step finishes when the parent lacks paths.
 */
export function preprocessorPreviewsByBayAndSheet(eventsUpTo) {
  const byBay = new Map();
  for (const event of eventsUpTo || []) {
    if (event.status !== "finished") continue;
    const kind = event.kind || "";
    if (!kind.startsWith("omr.file.preprocessor.")) continue;
    const suffix = kind.slice("omr.file.preprocessor.".length);
    const isParent = !suffix.includes(".");
    const preview = normalizePreviewAttrs(event);
    if (!preview) continue;
    let bySheet = byBay.get(preview.bayId);
    if (!bySheet) {
      bySheet = new Map();
      byBay.set(preview.bayId, bySheet);
    }
    const existing = bySheet.get(preview.sheetId);
    if (!existing) {
      preview._fromParent = isParent;
      bySheet.set(preview.sheetId, preview);
      continue;
    }
    // Prefer parent attrs; otherwise keep the newest nested finish.
    if (isParent || (event.seq || 0) >= (existing.seq || 0)) {
      if (isParent || !existing._fromParent) {
        preview._fromParent = isParent;
        bySheet.set(preview.sheetId, preview);
      }
    }
  }
  for (const bySheet of byBay.values()) {
    for (const preview of bySheet.values()) {
      delete preview._fromParent;
    }
  }
  return byBay;
}

/**
 * Preview for a bay restricted to sheets currently occupying it.
 * Returns null when the bay is empty so the panel does not linger on a
 * sheet that has already moved to the next station.
 */
export function previewForBayOccupancy(eventsUpTo, bayId, occupyingSheetIds) {
  if (!bayId || !occupyingSheetIds || !occupyingSheetIds.length) return null;
  const byBay = preprocessorPreviewsByBayAndSheet(eventsUpTo);
  const bySheet = byBay.get(bayId);
  if (!bySheet) return null;
  let best = null;
  for (const sheetId of occupyingSheetIds) {
    const preview = bySheet.get(sheetId);
    if (!preview) continue;
    if (!best || (preview.seq || 0) >= (best.seq || 0)) best = preview;
  }
  return best;
}

/**
 * Latest finished preprocessor span with preview attrs per ``pp.*`` bay
 * (any sheet). Prefer ``previewForBayOccupancy`` for live plant panels.
 */
export function latestPreprocessorPreviewsByBay(eventsUpTo) {
  const byBay = new Map();
  for (const [bayId, bySheet] of preprocessorPreviewsByBayAndSheet(
    eventsUpTo,
  )) {
    let best = null;
    for (const preview of bySheet.values()) {
      if (!best || (preview.seq || 0) >= (best.seq || 0)) best = preview;
    }
    if (best) byBay.set(bayId, best);
  }
  return byBay;
}

/** Latest preview for one bay (or null). */
export function latestPreprocessorPreviewForBay(eventsUpTo, bayId) {
  if (!bayId) return null;
  return latestPreprocessorPreviewsByBay(eventsUpTo).get(bayId) || null;
}

/** @deprecated CropPage-only helper — prefer latestPreprocessorPreviewForBay */
export function latestCropPreviewAttrs(eventsUpTo) {
  return latestPreprocessorPreviewForBay(eventsUpTo, "pp.crop_page");
}

/**
 * Paint a side-by-side pre | post strip (optional mid-step row when ``room``).
 * Light wipe / pulse when ``active``.
 */
export function paintPreprocessorPreviewCanvas(
  ctx,
  canvas,
  {
    preview,
    cache,
    active = false,
    room = false,
    birth = performance.now(),
  } = {},
) {
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = active
    ? "rgba(74, 222, 128, 0.75)"
    : "rgba(148, 163, 184, 0.45)";
  ctx.lineWidth = active ? 2 : 1;
  ctx.strokeRect(0.5, 0.5, w - 1, h - 1);

  const title = preview
    ? `${preview.label} · ${preview.sheetId}`
    : "preprocessor · pre | post";
  ctx.fillStyle = "#e2e8f0";
  ctx.font = room ? "600 13px sans-serif" : "600 11px sans-serif";
  ctx.fillText(title, 10, room ? 18 : 15);

  if (!preview) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px sans-serif";
    ctx.fillText("waiting for finished pre+post…", 10, h - 6);
    return;
  }

  const preUrl = resolvePreviewAssetUrl(preview.pre);
  const postUrl = resolvePreviewAssetUrl(preview.post);
  if (!preUrl || !postUrl) {
    ctx.fillStyle = "#fbbf24";
    ctx.font = "10px sans-serif";
    ctx.fillText("warn: need both preview_pre and preview_post", 10, h - 6);
    return;
  }

  const sheetKey = `${preview.bayId}|${preview.sheetId}|${preview.seq}`;
  const preEntry = cache.get(preUrl, `${sheetKey}|pre|${preUrl}`);
  const postEntry = cache.get(postUrl, `${sheetKey}|post|${postUrl}`);
  const preReady = Boolean(preEntry && preEntry.ready);
  const postReady = Boolean(postEntry && postEntry.ready);
  const preFailed = Boolean(preEntry && preEntry.failed);
  const postFailed = Boolean(postEntry && postEntry.failed);

  // Kick off loads, but do not paint the pair until both decodes succeed.
  if (!preReady || !postReady) {
    let wait = "loading pre|post…";
    if (preFailed || postFailed) {
      wait = `load fail · pre=${preFailed ? "err" : preReady ? "ok" : "…"} · post=${postFailed ? "err" : postReady ? "ok" : "…"}`;
    } else if (preReady && !postReady) {
      wait = "waiting for post…";
    } else if (!preReady && postReady) {
      wait = "waiting for pre…";
    }
    ctx.fillStyle = preFailed || postFailed ? "#fca5a5" : "#94a3b8";
    ctx.font = "10px sans-serif";
    ctx.fillText(wait, 10, h / 2);
    ctx.fillText(wait, 10, h - 6);
    return;
  }

  const preShapeTxt = formatShape(preview.preShape);
  const postShapeTxt = formatShape(preview.postShape);
  const steps =
    room && preview.steps && preview.steps.length ? preview.steps : [];
  const stepBand = steps.length ? Math.min(72, Math.floor(h * 0.28)) : 0;
  const pairTop = room ? 28 : 22;
  const pairBottom = h - 14 - stepBand;
  const pairH = Math.max(40, pairBottom - pairTop);
  const gap = 8;
  const halfW = (w - 20 - gap) / 2;
  const left = { x: 10, y: pairTop, w: halfW, h: pairH };
  const right = { x: 10 + halfW + gap, y: pairTop, w: halfW, h: pairH };

  const cycle = ((performance.now() - birth) % 2400) / 2400;
  const wipe = active ? (cycle < 0.55 ? cycle / 0.55 : 1) : 1;

  const preLabel = preShapeTxt ? `pre ${preShapeTxt}` : "pre";
  const postLabel = postShapeTxt ? `post ${postShapeTxt}` : "post";
  drawLabeledThumb(ctx, left, preEntry, preLabel, active);
  drawLabeledThumb(ctx, right, postEntry, postLabel, active);

  // Soft wipe highlight across the divider when the bay is busy.
  if (active) {
    const x = left.x + (left.w + gap + right.w) * wipe;
    const grad = ctx.createLinearGradient(x - 18, 0, x + 18, 0);
    grad.addColorStop(0, "rgba(74, 222, 128, 0)");
    grad.addColorStop(0.5, "rgba(74, 222, 128, 0.35)");
    grad.addColorStop(1, "rgba(74, 222, 128, 0)");
    ctx.fillStyle = grad;
    ctx.fillRect(left.x, left.y, left.w + gap + right.w, left.h);
  }

  const sameUrl = preUrl === postUrl;
  ctx.fillStyle = sameUrl ? "#fbbf24" : "#94a3b8";
  ctx.font = "10px sans-serif";
  let status = active ? "processing…" : "idle";
  if (sameUrl) status = "warn: pre==post path";
  else if (preShapeTxt && postShapeTxt && preShapeTxt === postShapeTxt) {
    status = "shapes equal — check crop";
  }
  ctx.fillText(status, 10, h - 6);

  if (steps.length) {
    const bandY = h - stepBand - 4;
    const cellW = Math.min(88, (w - 16) / steps.length - 6);
    steps.forEach((step, index) => {
      const stepUrl = resolvePreviewAssetUrl(step.path);
      const entry = stepUrl
        ? cache.get(stepUrl, `${sheetKey}|step|${step.id}|${stepUrl}`)
        : null;
      const x = 10 + index * (cellW + 6);
      const box = { x, y: bandY, w: cellW, h: stepBand - 10 };
      drawLabeledThumb(ctx, box, entry, step.label, false);
    });
  }
}

function drawLabeledThumb(ctx, box, entry, label, active) {
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(box.x, box.y, box.w, box.h);
  ctx.strokeStyle = active
    ? "rgba(148, 163, 184, 0.55)"
    : "rgba(71, 85, 105, 0.8)";
  ctx.strokeRect(box.x + 0.5, box.y + 0.5, box.w - 1, box.h - 1);
  const pad = 4;
  const labelH = 12;
  const imgBox = {
    x: box.x + pad,
    y: box.y + pad,
    w: box.w - pad * 2,
    h: box.h - pad * 2 - labelH,
  };
  if (entry && entry.ready) {
    drawContain(ctx, entry.image, imgBox);
  } else if (entry && entry.failed) {
    ctx.fillStyle = "#7f1d1d";
    ctx.fillRect(imgBox.x, imgBox.y, imgBox.w, imgBox.h);
    ctx.fillStyle = "#fecaca";
    ctx.font = "9px sans-serif";
    ctx.fillText("load fail", imgBox.x + 4, imgBox.y + 12);
  } else {
    ctx.fillStyle = "#475569";
    ctx.fillRect(imgBox.x, imgBox.y, imgBox.w, imgBox.h);
  }
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "9px sans-serif";
  ctx.fillText(String(label).slice(0, 22), box.x + pad, box.y + box.h - 4);
}

/** Letterbox (contain) so crop aspect changes stay visible — not cover-crop. */
function drawContain(ctx, image, box) {
  const iw = image.naturalWidth || image.width || 1;
  const ih = image.naturalHeight || image.height || 1;
  const scale = Math.min(box.w / iw, box.h / ih);
  const dw = iw * scale;
  const dh = ih * scale;
  const dx = box.x + (box.w - dw) / 2;
  const dy = box.y + (box.h - dh) / 2;
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(box.x, box.y, box.w, box.h);
  ctx.drawImage(image, dx, dy, dw, dh);
}
