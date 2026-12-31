# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Declarative bay-activity strategies: one collect implementation, data-driven rules."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.run_log.kinds import STATUS_FINISHED
from src.schemas.defaults.config import CONFIG_DEFAULTS
from src.visualizers.bay_activity.contract import (
    ActivityCut,
    ActivitySignal,
    StrategyActivity,
)


def _attrs(event: dict[str, object]) -> dict[str, object]:
    raw = event.get("attrs")
    return raw if isinstance(raw, dict) else {}


def _seq(event: dict[str, object]) -> int:
    raw = event.get("seq")
    return int(raw) if isinstance(raw, int) else 0


def _kind(event: dict[str, object]) -> str:
    return str(event.get("kind") or "")


def _events_up_to(
    events: list[dict[str, object]], cursor: int
) -> list[dict[str, object]]:
    return [event for event in events if _seq(event) <= cursor]


def _float_or_none(raw: object) -> float | None:
    return float(raw) if isinstance(raw, (int, float)) else None


@dataclass(frozen=True)
class SignalMatch:
    kind_prefixes: tuple[str, ...]
    value_attr: str | None = None
    unit: str = "mean_0_255"
    confidence_attr: str | None = None
    confidence_min_bubble_attr: str | None = None
    confidence_split_mean_attr: str | None = None
    label_from_field_id: bool = True
    # Expand a list attr (e.g. sorted_bubble_means) into one signal per value.
    values_attr: str | None = None
    # Expand [{mean, field, name, bubble}, ...] (preferred over values_attr).
    items_attr: str | None = None
    # Which key on each bubble_items row to plot (mean | fill_pct | blackness).
    item_value_key: str = "mean"
    # Keep only the latest matching event (sheet-level plot, not a plant pile-up).
    latest_event_only: bool = False
    # Before the final plot event, grow the barplot from per-field mean lists.
    progressive_kind_prefixes: tuple[str, ...] = ()
    progressive_values_attr: str | None = None
    progressive_items_attr: str | None = None


@dataclass(frozen=True)
class CutMatch:
    kind_includes: str
    attr: str
    unit: str
    label: str
    sets_low_confidence_below: bool = False


@dataclass(frozen=True)
class DeclarativeBayActivityStrategy:
    """OCP: add a new field type by registering another instance, not editing the host."""

    strategy_id: str
    bay_ids: frozenset[str]
    title: str
    color: str
    normalize_mode: str
    signal_match: SignalMatch | None
    cut_matches: tuple[CutMatch, ...] = ()
    duration_as_value: bool = False
    duration_kind_prefixes: tuple[str, ...] = ()

    def collect_layer(
        self, events: list[dict[str, object]], cursor: int, bay_id: str
    ) -> StrategyActivity:
        del bay_id
        signals: list[ActivitySignal] = []
        cuts: list[ActivityCut] = []
        low_confidence_below = _default_low_confidence_below()
        match = self.signal_match
        finished = [
            event
            for event in _events_up_to(events, cursor)
            if event.get("status") == STATUS_FINISHED
        ]
        signal_events, using_final_plot = _resolve_signal_events(finished, match)
        for event in signal_events:
            signals.extend(
                self._signals_for_event(event, match, using_final_plot=using_final_plot)
            )
            duration_signal = self._duration_signal(event, _kind(event))
            if duration_signal is not None:
                signals.append(duration_signal)
        for event in finished:
            if not _event_contributes_cuts(
                event,
                match,
                signal_events,
                using_final_plot=using_final_plot,
            ):
                continue
            low_confidence_below = self._append_cuts(
                _kind(event), _attrs(event), event, cuts, low_confidence_below
            )
        return StrategyActivity(
            strategy_id=self.strategy_id,
            title=self.title,
            signals=signals,
            cuts=cuts,
            color=self.color,
            normalize_mode=self.normalize_mode,
            low_confidence_below=low_confidence_below,
        )

    def _signals_for_event(
        self,
        event: dict[str, object],
        match: SignalMatch | None,
        *,
        using_final_plot: bool,
    ) -> list[ActivitySignal]:
        kind = _kind(event)
        attrs = _attrs(event)
        if using_final_plot or match is None:
            return self._match_signals(event, kind, attrs)
        confidence = (
            _float_or_none(attrs.get(match.confidence_attr))
            if match.confidence_attr
            else None
        )
        confidence_min_bubble = (
            _float_or_none(attrs.get(match.confidence_min_bubble_attr))
            if match.confidence_min_bubble_attr
            else None
        )
        confidence_split_mean = (
            _float_or_none(attrs.get(match.confidence_split_mean_attr))
            if match.confidence_split_mean_attr
            else None
        )
        if match.progressive_items_attr:
            return _attach_confidence(
                _signals_from_items_attr(
                    event,
                    attrs,
                    items_attr=match.progressive_items_attr,
                    unit=match.unit,
                    value_key=match.item_value_key,
                ),
                confidence=confidence,
                confidence_min_bubble=confidence_min_bubble,
                confidence_split_mean=confidence_split_mean,
            )
        if match.progressive_values_attr:
            return _attach_confidence(
                _signals_from_values_attr(
                    event,
                    attrs,
                    values_attr=match.progressive_values_attr,
                    unit=match.unit,
                    label_from_field_id=match.label_from_field_id,
                ),
                confidence=confidence,
                confidence_min_bubble=confidence_min_bubble,
                confidence_split_mean=confidence_split_mean,
            )
        return self._match_signals(event, kind, attrs)

    def _match_signals(
        self,
        event: dict[str, object],
        kind: str,
        attrs: dict[str, object],
    ) -> list[ActivitySignal]:
        if self.signal_match is None:
            return []
        if not kind.startswith(self.signal_match.kind_prefixes):
            return []
        return _signals_from_match(event, attrs, self.signal_match)

    def _duration_signal(
        self, event: dict[str, object], event_kind: str
    ) -> ActivitySignal | None:
        if not self.duration_as_value:
            return None
        if not event_kind.startswith(self.duration_kind_prefixes):
            return None
        duration = event.get("duration_s")
        if not isinstance(duration, (int, float)):
            return None
        return ActivitySignal(
            seq=_seq(event),
            value=float(duration),
            unit="duration_s",
            label=event_kind.rsplit(".", maxsplit=1)[-1],
        )

    def _append_cuts(
        self,
        kind: str,
        attrs: dict[str, object],
        event: dict[str, object],
        cuts: list[ActivityCut],
        low_confidence_below: float,
    ) -> float:
        for cut_match in self.cut_matches:
            if cut_match.kind_includes not in kind:
                continue
            raw = attrs.get(cut_match.attr)
            if not isinstance(raw, (int, float)):
                continue
            value = float(raw)
            if cut_match.sets_low_confidence_below:
                low_confidence_below = value
            cuts.append(
                ActivityCut(
                    seq=_seq(event),
                    value=value,
                    unit=cut_match.unit,
                    label=cut_match.label,
                )
            )
        return low_confidence_below

    def get_host_rule(self) -> dict[str, object]:
        rule: dict[str, object] = {
            "strategy_id": self.strategy_id,
            "bay_ids": sorted(self.bay_ids),
            "title": self.title,
            "color": self.color,
            "normalize_mode": self.normalize_mode,
        }
        if self.signal_match is not None:
            rule["signal_match"] = {
                "kind_prefixes": list(self.signal_match.kind_prefixes),
                "value_attr": self.signal_match.value_attr,
                "values_attr": self.signal_match.values_attr,
                "items_attr": self.signal_match.items_attr,
                "item_value_key": self.signal_match.item_value_key,
                "latest_event_only": self.signal_match.latest_event_only,
                "progressive_kind_prefixes": list(
                    self.signal_match.progressive_kind_prefixes
                ),
                "progressive_values_attr": self.signal_match.progressive_values_attr,
                "progressive_items_attr": self.signal_match.progressive_items_attr,
                "unit": self.signal_match.unit,
                "confidence_attr": self.signal_match.confidence_attr,
                "confidence_min_bubble_attr": self.signal_match.confidence_min_bubble_attr,
                "confidence_split_mean_attr": (
                    self.signal_match.confidence_split_mean_attr
                ),
                "label_from_field_id": self.signal_match.label_from_field_id,
            }
        if self.duration_as_value:
            rule["duration_as_value"] = True
            rule["duration_kind_prefixes"] = list(self.duration_kind_prefixes)
        rule["cut_matches"] = [
            {
                "kind_includes": cut_match.kind_includes,
                "attr": cut_match.attr,
                "unit": cut_match.unit,
                "label": cut_match.label,
                "sets_low_confidence_below": cut_match.sets_low_confidence_below,
            }
            for cut_match in self.cut_matches
        ]
        return rule


def _resolve_signal_events(
    finished: list[dict[str, object]],
    match: SignalMatch | None,
) -> tuple[list[dict[str, object]], bool]:
    if match is None or not match.latest_event_only:
        return finished, False
    latest_event = None
    for event in finished:
        if _kind(event).startswith(match.kind_prefixes):
            latest_event = event
    if latest_event is not None:
        return [latest_event], True
    if match.progressive_kind_prefixes and (
        match.progressive_items_attr or match.progressive_values_attr
    ):
        progressive_events = [
            event
            for event in finished
            if _kind(event).startswith(match.progressive_kind_prefixes)
        ]
        return progressive_events, False
    return [], False


def _event_contributes_cuts(
    event: dict[str, object],
    match: SignalMatch | None,
    signal_events: list[dict[str, object]],
    *,
    using_final_plot: bool,
) -> bool:
    if match is None or not match.latest_event_only:
        return True
    return using_final_plot and event in signal_events


def _signals_from_values_attr(
    event: dict[str, object],
    attrs: dict[str, object],
    *,
    values_attr: str,
    unit: str,
    label_from_field_id: bool,
) -> list[ActivitySignal]:
    raw_list = attrs.get(values_attr)
    if not isinstance(raw_list, list):
        return []
    label = None
    if label_from_field_id:
        field_id = event.get("field_id") or attrs.get("field_id")
        label = str(field_id) if field_id else None
    signals: list[ActivitySignal] = []
    for index, raw in enumerate(raw_list):
        value = _float_or_none(raw)
        if value is None:
            continue
        signals.append(
            ActivitySignal(
                seq=_seq(event),
                value=value,
                unit=unit,
                label=label or f"b{index}",
            )
        )
    return signals


def _item_plot_value(row: dict[str, object], value_key: str) -> float | None:
    """Read mean / fill_pct / blackness; derive fill_pct from mean when missing."""
    stored_value = _float_or_none(row.get(value_key))
    if stored_value is not None:
        return stored_value
    mean = _float_or_none(row.get("mean"))
    if mean is None:
        return None
    if value_key == "fill_pct":
        return max(0.0, min(1.0, (255.0 - mean) / 255.0))
    if value_key == "blackness":
        return max(0.0, min(255.0, 255.0 - mean))
    return None


def _signals_from_items_attr(
    event: dict[str, object],
    attrs: dict[str, object],
    *,
    items_attr: str,
    unit: str,
    value_key: str = "mean",
) -> list[ActivitySignal]:
    raw_list = attrs.get(items_attr)
    if not isinstance(raw_list, list):
        return []
    fallback_field = event.get("field_id") or attrs.get("field_id")
    signals: list[ActivitySignal] = []
    for index, raw in enumerate(raw_list):
        if not isinstance(raw, dict):
            continue
        value = _item_plot_value(raw, value_key)
        if value is None:
            continue
        field = raw.get("field") or fallback_field
        name = raw.get("name") or raw.get("bubble")
        signals.append(
            ActivitySignal(
                seq=_seq(event),
                value=value,
                unit=unit,
                label=str(field) if field else f"b{index}",
                name=str(name) if name is not None else None,
            )
        )
    return signals


def _attach_confidence(
    signals: list[ActivitySignal],
    *,
    confidence: float | None,
    confidence_min_bubble: float | None,
    confidence_split_mean: float | None,
) -> list[ActivitySignal]:
    if (
        confidence is None
        and confidence_min_bubble is None
        and confidence_split_mean is None
    ):
        return signals
    return [
        ActivitySignal(
            seq=signal.seq,
            value=signal.value,
            unit=signal.unit,
            label=signal.label,
            name=signal.name,
            confidence=confidence,
            confidence_min_bubble=confidence_min_bubble,
            confidence_split_mean=confidence_split_mean,
        )
        for signal in signals
    ]


def _signals_from_match(
    event: dict[str, object],
    attrs: dict[str, object],
    match: SignalMatch,
) -> list[ActivitySignal]:
    label = None
    if match.label_from_field_id:
        field_id = event.get("field_id") or attrs.get("field_id")
        label = str(field_id) if field_id else None
    confidence = (
        _float_or_none(attrs.get(match.confidence_attr))
        if match.confidence_attr
        else None
    )
    confidence_min_bubble = (
        _float_or_none(attrs.get(match.confidence_min_bubble_attr))
        if match.confidence_min_bubble_attr
        else None
    )
    confidence_split_mean = (
        _float_or_none(attrs.get(match.confidence_split_mean_attr))
        if match.confidence_split_mean_attr
        else None
    )
    if match.items_attr:
        return _attach_confidence(
            _signals_from_items_attr(
                event,
                attrs,
                items_attr=match.items_attr,
                unit=match.unit,
                value_key=match.item_value_key,
            ),
            confidence=confidence,
            confidence_min_bubble=confidence_min_bubble,
            confidence_split_mean=confidence_split_mean,
        )
    if match.values_attr:
        return _attach_confidence(
            _signals_from_values_attr(
                event,
                attrs,
                values_attr=match.values_attr,
                unit=match.unit,
                label_from_field_id=match.label_from_field_id,
            ),
            confidence=confidence,
            confidence_min_bubble=confidence_min_bubble,
            confidence_split_mean=confidence_split_mean,
        )
    if match.value_attr is None:
        return []
    value = _float_or_none(attrs.get(match.value_attr))
    if value is None:
        return []
    return [
        ActivitySignal(
            seq=_seq(event),
            value=value,
            unit=match.unit,
            label=label,
            confidence=confidence,
            confidence_min_bubble=confidence_min_bubble,
            confidence_split_mean=confidence_split_mean,
        )
    ]


def _default_low_confidence_below() -> float:
    outputs = CONFIG_DEFAULTS.outputs
    bay_activity = getattr(outputs, "bay_activity", None)
    raw = getattr(bay_activity, "low_confidence_below", 0.55)
    return float(raw) if isinstance(raw, (int, float)) else 0.55
