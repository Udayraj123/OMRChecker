/**
 * Declarative bay-activity collector — mirrors Python
 * ``src.visualizers.bay_activity`` host rules (no invented thresholds).
 */

function clamp(value, lo, hi) {
  return Math.max(lo, Math.min(hi, value));
}

const NORMALIZE_MODES = {
  mean_0_255: (value) => clamp(value / 255, 0, 0.999),
  confidence_0_1: (value) => clamp(value, 0, 0.999),
  duration_s: (value) => clamp(Math.min(1, value * 40), 0, 0.999),
  score_raw: (value) => clamp(value, 0, 0.999),
};

export function normalizeForMode(mode, value) {
  const fn = NORMALIZE_MODES[mode] || NORMALIZE_MODES.mean_0_255;
  return fn(value);
}

function pushSignalFromMatch(
  signals,
  event,
  attrs,
  match,
  raw,
  labelSuffix,
  name,
) {
  const label = match.label_from_field_id
    ? event.field_id || attrs.field_id || null
    : labelSuffix != null
      ? String(labelSuffix)
      : null;
  signals.push({
    seq: event.seq || 0,
    value: Number(raw),
    unit: match.unit,
    label: label != null ? String(label) : null,
    name: name != null ? String(name) : null,
    confidence:
      match.confidence_attr != null && attrs[match.confidence_attr] != null
        ? Number(attrs[match.confidence_attr])
        : null,
    confidenceMinBubble:
      match.confidence_min_bubble_attr != null &&
      attrs[match.confidence_min_bubble_attr] != null
        ? Number(attrs[match.confidence_min_bubble_attr])
        : null,
    confidenceSplitMean:
      match.confidence_split_mean_attr != null &&
      attrs[match.confidence_split_mean_attr] != null
        ? Number(attrs[match.confidence_split_mean_attr])
        : null,
    // Largest unmarked/marked mean gap (GapSeparationConfidenceScorer.max_jump).
    confidenceMaxJump:
      attrs.confidence_max_jump != null
        ? Number(attrs.confidence_max_jump)
        : match.confidence_max_jump_attr != null &&
            attrs[match.confidence_max_jump_attr] != null
          ? Number(attrs[match.confidence_max_jump_attr])
          : null,
  });
}

function pushSignalsFromList(
  signals,
  event,
  attrs,
  match,
  { itemsAttr = null, valuesAttr = null, preferFieldIdLabel = false } = {},
) {
  if (itemsAttr && Array.isArray(attrs[itemsAttr])) {
    const fallbackField = event.field_id || attrs.field_id || null;
    const valueKey = match.item_value_key || "mean";
    attrs[itemsAttr].forEach((row, index) => {
      if (!row || typeof row !== "object") return;
      const raw = row[valueKey];
      // fill_pct / mean must come from Python emit (bubble_items); no FE invent.
      if (raw == null && valueKey === "mean") return;
      if (raw == null) return;
      const field = row.field || fallbackField || `b${index}`;
      const name = row.name || row.bubble || null;
      pushSignalFromMatch(
        signals,
        event,
        attrs,
        { ...match, label_from_field_id: false },
        raw,
        field,
        name,
      );
    });
    return true;
  }
  if (valuesAttr && Array.isArray(attrs[valuesAttr])) {
    attrs[valuesAttr].forEach((raw, index) => {
      if (raw == null || typeof raw === "object") return;
      pushSignalFromMatch(
        signals,
        event,
        attrs,
        {
          ...match,
          label_from_field_id: preferFieldIdLabel || match.label_from_field_id,
        },
        raw,
        `b${index}`,
        null,
      );
    });
    return true;
  }
  return false;
}

export function collectFromHostRule(rule, eventsUpTo, defaultLow) {
  const signals = [];
  const cuts = [];
  let lowConfidenceBelow = defaultLow;
  const match = rule.signal_match || null;
  const cutMatches = rule.cut_matches || [];
  const durationPrefixes = rule.duration_kind_prefixes || [];
  const finished = eventsUpTo.filter((event) => event.status === "finished");
  let signalEvents = finished;
  let usingFinalPlot = false;
  if (match && match.latest_event_only) {
    let latest = null;
    for (const event of finished) {
      const kind = event.kind || "";
      if (
        (match.kind_prefixes || []).some((prefix) => kind.startsWith(prefix))
      ) {
        latest = event;
      }
    }
    if (latest) {
      signalEvents = [latest];
      usingFinalPlot = true;
    } else if (
      (match.progressive_items_attr || match.progressive_values_attr) &&
      (match.progressive_kind_prefixes || []).length
    ) {
      signalEvents = finished.filter((event) =>
        (match.progressive_kind_prefixes || []).some((prefix) =>
          (event.kind || "").startsWith(prefix),
        ),
      );
    } else {
      signalEvents = [];
    }
  }
  // Mirror Python DeclarativeBayActivityStrategy._signals_for_event:
  // final plot → items/values_attr; else progressive attrs if set; else kind match.
  for (const event of signalEvents) {
    const kind = event.kind || "";
    const attrs = event.attrs || {};
    if (match) {
      if (usingFinalPlot) {
        if (
          (match.kind_prefixes || []).some((prefix) => kind.startsWith(prefix))
        ) {
          if (
            !pushSignalsFromList(signals, event, attrs, match, {
              itemsAttr: match.items_attr,
              valuesAttr: match.values_attr,
            }) &&
            match.value_attr != null
          ) {
            const raw = attrs[match.value_attr];
            if (raw != null && typeof raw !== "object") {
              pushSignalFromMatch(
                signals,
                event,
                attrs,
                match,
                raw,
                null,
                null,
              );
            }
          }
        }
      } else if (
        match.progressive_items_attr ||
        match.progressive_values_attr
      ) {
        pushSignalsFromList(signals, event, attrs, match, {
          itemsAttr: match.progressive_items_attr,
          valuesAttr: match.progressive_values_attr,
          preferFieldIdLabel: true,
        });
      } else if (
        (match.kind_prefixes || []).some((prefix) => kind.startsWith(prefix))
      ) {
        if (
          !pushSignalsFromList(signals, event, attrs, match, {
            itemsAttr: match.items_attr,
            valuesAttr: match.values_attr,
          }) &&
          match.value_attr != null
        ) {
          const raw = attrs[match.value_attr];
          if (raw != null && typeof raw !== "object") {
            pushSignalFromMatch(signals, event, attrs, match, raw, null, null);
          }
        }
      }
    }
    if (
      rule.duration_as_value &&
      durationPrefixes.some((prefix) => kind.startsWith(prefix)) &&
      typeof event.duration_s === "number"
    ) {
      signals.push({
        seq: event.seq || 0,
        value: Number(event.duration_s),
        unit: "duration_s",
        label: kind.split(".").pop(),
      });
    }
  }
  for (const event of finished) {
    if (
      match &&
      match.latest_event_only &&
      (!usingFinalPlot || !signalEvents.includes(event))
    )
      continue;
    const kind = event.kind || "";
    const attrs = event.attrs || {};
    for (const cutMatch of cutMatches) {
      if (!kind.includes(cutMatch.kind_includes)) continue;
      const raw = attrs[cutMatch.attr];
      if (raw == null || typeof raw === "object") continue;
      const value = Number(raw);
      if (cutMatch.sets_low_confidence_below) lowConfidenceBelow = value;
      cuts.push({
        seq: event.seq || 0,
        value,
        unit: cutMatch.unit,
        label: cutMatch.label,
      });
    }
  }
  // Progressive = filling from detect means before threshold_calculation.
  // Callers gate L0 interpret paint so walls don't look "live" while sheets
  // are still located in detect (placement uses located/bayForKind, not this).
  const progressive = Boolean(
    match && match.latest_event_only && !usingFinalPlot && signals.length,
  );
  return {
    strategyId: rule.strategy_id,
    title: rule.title,
    signals,
    cuts,
    color: rule.color,
    normalizeMode: rule.normalize_mode,
    lowConfidenceBelow,
    progressive,
    normalize: (value) => normalizeForMode(rule.normalize_mode, value),
  };
}

/** @param {object} host bay_activity_host.json bundle */
export function createBayActivityDriver(host) {
  const defaultLow = Number(host.default_low_confidence_below ?? 0.55);
  const strategies = host.strategies || [];
  return {
    histBuckets: Number(host.hist_buckets) || 20,
    meanBarBinSize: Math.max(1, Number(host.mean_bar_bin_size) || 1),
    plotDebounceMs: Math.max(0, Number(host.plot_debounce_ms) || 200),
    fieldPlotSlots: Math.max(1, Number(host.field_plot_slots) || 6),
    defaultLowConfidenceBelow: defaultLow,
    layersForBay(eventsUpTo, bayId) {
      // ``collector`` is the merge bay (legacy host JSON may still say fields/answers/interpret).
      const aliases =
        bayId === "collector" ||
        bayId === "fields" ||
        bayId === "answers" ||
        bayId === "interpret"
          ? ["collector", "fields", "answers", "interpret"]
          : [bayId];
      return strategies
        .filter((rule) =>
          (rule.bay_ids || []).some((id) => aliases.includes(id)),
        )
        .map((rule) => collectFromHostRule(rule, eventsUpTo, defaultLow))
        .filter((layer) => layer.signals.length || layer.cuts.length);
    },
  };
}

/** Faceplate summary for the evaluate room (only call when evaluate bay exists). */
export function evaluateHudSummary(driver, eventsUpTo) {
  const layers = driver.layersForBay(eventsUpTo, "evaluate");
  const byId = Object.fromEntries(
    layers.map((layer) => [layer.strategyId, layer]),
  );
  const lastValue = (layer) => {
    if (!layer || !layer.signals.length) return null;
    return layer.signals[layer.signals.length - 1].value;
  };
  const score = lastValue(byId.evaluate_score);
  const explanation = lastValue(byId.evaluate_explanation);
  const confidence = lastValue(byId.evaluate_sheet_confidence);
  return {
    score,
    explanation:
      explanation == null
        ? null
        : Number(explanation) >= 0.5
          ? "ready"
          : "missing",
    confidence,
  };
}

export const EMPTY_BAY_ACTIVITY_HOST = Object.freeze({
  version: 1,
  mean_bar_bin_size: 1,
  plot_debounce_ms: 200,
  field_plot_slots: 6,
  hist_buckets: 20,
  default_low_confidence_below: 0.55,
  strategies: [],
});
