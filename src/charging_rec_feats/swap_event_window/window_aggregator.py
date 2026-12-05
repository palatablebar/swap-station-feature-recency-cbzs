"""Deterministic half-open window aggregator with single/batch invariance."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from charging_rec_feats.leakage_time_fence.contracts import FencedStationSlice
from charging_rec_feats.station_schema_evolver.contracts import BridgedSwapRecord
from charging_rec_feats.swap_event_window.contracts import StationWindowFeatures, WindowSpec

CANONICAL_FEATURE_ORDER: tuple[str, ...] = (
    "full_charged_bays",
    "queue_length",
    "queue_wait_sec",
    "swap_cycle_sec",
    "pack_soh_ratio",
    "grid_load_kw",
)


def _deterministic_percentile(sorted_vals: Sequence[float], ratio: float) -> float:
    """Nearest-rank linear interpolation percentile over sorted finite values."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 6)
    pos = (len(sorted_vals) - 1) * max(0.0, min(1.0, ratio))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(float(sorted_vals[lo]), 6)
    weight = pos - lo
    return round(float(sorted_vals[lo]) * (1.0 - weight) + float(sorted_vals[hi]) * weight, 6)


def resolve_weighting_mode(recency_half_life_sec: float) -> str:
    """Return the in-window metric weighting mode for a decay half-life setting."""
    return "exp_recency_decay" if float(recency_half_life_sec) > 0.0 else "uniform"


def _recency_weighted_mean(
    pairs: Sequence[tuple[float, float]],
    recency_half_life_sec: float,
) -> float:
    """Exponential recency-decay weighted mean over (value, age_sec) pairs.

    Weights follow ``2 ** (-(age - min_age) / half_life)`` so the freshest reading
    weighs 1.0 and older readings decay by half every ``half_life_sec`` seconds.
    Shifting ages by the minimum keeps the newest weight at 1.0, which is
    mathematically identical for the weighted mean while avoiding float
    underflow for very old samples. ``half_life_sec <= 0`` degrades to the
    classic uniform mean.
    """
    if not pairs:
        return 0.0
    half_life = float(recency_half_life_sec)
    if half_life <= 0.0:
        return round(sum(v for v, _ in pairs) / len(pairs), 6)
    min_age = min(age for _, age in pairs)
    weighted_sum = 0.0
    weight_total = 0.0
    for value, age in pairs:
        weight = math.pow(2.0, -(max(0.0, age - min_age) / half_life))
        weighted_sum += value * weight
        weight_total += weight
    if weight_total <= 0.0 or not math.isfinite(weight_total):
        # Defensive fallback: degenerate weights must never divide by zero.
        return round(sum(v for v, _ in pairs) / len(pairs), 6)
    return round(weighted_sum / weight_total, 6)


def _compute_feature_fingerprint(payload: dict[str, object]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class HalfOpenWindowAggregator:
    """Aggregates per-station swap streams strictly on [start_ts, end_ts) without cross-station coupling."""

    def filter_half_open(
        self,
        records: Sequence[BridgedSwapRecord],
        window: WindowSpec,
    ) -> tuple[list[BridgedSwapRecord], int]:
        """Enforce [start_ts, end_ts) inclusion and deterministic event_id dedup."""
        in_window = [rec for rec in records if window.contains(rec.event_ts)]
        # Canonical order independent of arrival order.
        in_window.sort(key=lambda r: (r.event_ts, r.event_id, r.source_schema))

        if not window.dedup_by_event_id:
            return in_window, 0

        deduped: list[BridgedSwapRecord] = []
        seen_ids: set[str] = set()
        dropped = 0
        for rec in in_window:
            if rec.event_id in seen_ids:
                dropped += 1
                continue
            seen_ids.add(rec.event_id)
            deduped.append(rec)
        return deduped, dropped

    def aggregate_station_slice(
        self,
        fenced_slice: FencedStationSlice,
        window: WindowSpec,
        recency_half_life_sec: float = 0.0,
    ) -> StationWindowFeatures:
        """Pure per-station aggregation ensuring identical output in single vs batch mode.

        In-window canonical metrics are averaged with generation-bound exponential
        recency decay when ``recency_half_life_sec > 0`` (fresh readings dominate so
        nascent congestion is not dragged down by stale samples) and with the classic
        uniform mean otherwise. Weights depend only on ``event_ts`` relative to the
        window end, never on arrival order, preserving single/batch invariance.
        """
        half_life = float(recency_half_life_sec)
        weighting_mode = resolve_weighting_mode(half_life)
        filtered, dedup_dropped = self.filter_half_open(fenced_slice.admitted_events, window)

        if not filtered:
            defaults = dict(fenced_slice.safe_empty_defaults)
            canonical = {
                name: round(float(defaults.get(name, 0.0)), 6)
                for name in CANONICAL_FEATURE_ORDER
            }
            aux = {
                "full_charged_bays_last": canonical["full_charged_bays"],
                "full_charged_bays_min": canonical["full_charged_bays"],
                "queue_length_max": 0.0,
                "queue_length_trend": 0.0,
                "queue_wait_sec_p90": canonical["queue_wait_sec"],
                "bay_pressure_index": 0.0,
            }
            fingerprint = _compute_feature_fingerprint(
                {
                    "station_id": fenced_slice.station_id,
                    "window": [window.start_ts, window.end_ts],
                    "generation": fenced_slice.schema_generation,
                    "param_digest": fenced_slice.param_digest,
                    "bucket_empty": True,
                    "weighting_mode": weighting_mode,
                    "recency_decay_half_life_sec": half_life,
                    "canonical": canonical,
                }
            )
            return StationWindowFeatures(
                station_id=fenced_slice.station_id,
                zone_id=fenced_slice.zone_id,
                window_start=window.start_ts,
                window_end=window.end_ts,
                schema_generation=fenced_slice.schema_generation,
                param_digest=fenced_slice.param_digest,
                event_count=0,
                dedup_dropped_count=dedup_dropped,
                leaked_blocked_count=fenced_slice.leaked_blocked_count,
                bucket_empty=True,
                latest_event_ts=None,
                canonical_features=canonical,
                auxiliary_stats=aux,
                bridged_event_count=0,
                feature_fingerprint=fingerprint,
                weighting_mode=weighting_mode,
                recency_decay_half_life_sec=half_life,
            )

        buckets: dict[str, list[tuple[float, float]]] = {name: [] for name in CANONICAL_FEATURE_ORDER}
        bridged_count = 0
        for rec in filtered:
            if rec.bridged_fields:
                bridged_count += 1
            age_sec = float(window.end_ts - rec.event_ts)
            for name in CANONICAL_FEATURE_ORDER:
                if name in rec.metrics:
                    buckets[name].append((float(rec.metrics[name]), age_sec))

        canonical_features: dict[str, float] = {}
        for name in CANONICAL_FEATURE_ORDER:
            series = buckets[name]
            if not series:
                canonical_features[name] = 0.0
            elif any(not math.isfinite(val) for val, _ in series):
                # Preserve non-finite anomaly explicitly so downstream OOD guard (M4) catches it.
                canonical_features[name] = next(val for val, _ in series if not math.isfinite(val))
            else:
                canonical_features[name] = _recency_weighted_mean(series, half_life)

        bays_series = [v for v, _ in buckets["full_charged_bays"] if math.isfinite(v)]
        queue_series = [v for v, _ in buckets["queue_length"] if math.isfinite(v)]
        wait_series = sorted(v for v, _ in buckets["queue_wait_sec"] if math.isfinite(v))

        bays_mean = canonical_features["full_charged_bays"]
        queue_mean = canonical_features["queue_length"]
        if math.isfinite(bays_mean) and math.isfinite(queue_mean):
            pressure = round(queue_mean / max(1.0, bays_mean), 6)
        else:
            pressure = 0.0

        aux_stats = {
            "full_charged_bays_last": round(bays_series[-1], 6) if bays_series else 0.0,
            "full_charged_bays_min": round(min(bays_series), 6) if bays_series else 0.0,
            "queue_length_max": round(max(queue_series), 6) if queue_series else 0.0,
            "queue_length_trend": (
                round(queue_series[-1] - queue_series[0], 6) if len(queue_series) >= 2 else 0.0
            ),
            "queue_wait_sec_p90": _deterministic_percentile(wait_series, 0.90),
            "bay_pressure_index": pressure,
        }

        latest_ts = filtered[-1].event_ts
        fingerprint = _compute_feature_fingerprint(
            {
                "station_id": fenced_slice.station_id,
                "window": [window.start_ts, window.end_ts],
                "generation": fenced_slice.schema_generation,
                "param_digest": fenced_slice.param_digest,
                "bucket_empty": False,
                "weighting_mode": weighting_mode,
                "recency_decay_half_life_sec": half_life,
                "event_ids": [rec.event_id for rec in filtered],
                "canonical": {
                    k: (str(v) if not math.isfinite(v) else v) for k, v in canonical_features.items()
                },
            }
        )

        return StationWindowFeatures(
            station_id=fenced_slice.station_id,
            zone_id=fenced_slice.zone_id,
            window_start=window.start_ts,
            window_end=window.end_ts,
            schema_generation=fenced_slice.schema_generation,
            param_digest=fenced_slice.param_digest,
            event_count=len(filtered),
            dedup_dropped_count=dedup_dropped,
            leaked_blocked_count=fenced_slice.leaked_blocked_count,
            bucket_empty=False,
            latest_event_ts=latest_ts,
            canonical_features=canonical_features,
            auxiliary_stats=aux_stats,
            bridged_event_count=bridged_count,
            feature_fingerprint=fingerprint,
            weighting_mode=weighting_mode,
            recency_decay_half_life_sec=half_life,
        )

    def split_adjacent_windows(
        self,
        records: Iterable[BridgedSwapRecord],
        windows: Sequence[WindowSpec],
    ) -> dict[tuple[int, int], list[BridgedSwapRecord]]:
        """Partition records across adjacent half-open windows with zero boundary overlap."""
        record_list = list(records)
        result: dict[tuple[int, int], list[BridgedSwapRecord]] = {}
        for spec in windows:
            matched, _ = self.filter_half_open(record_list, spec)
            result[(spec.start_ts, spec.end_ts)] = matched
        return result
