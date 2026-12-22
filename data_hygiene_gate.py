"""Model Specializer (arXiv:2612.25603v2) data hygiene and anti-leakage gate.

Pure Python stdlib implementation (zero external dependencies) enforcing:
1. Exact deduplication before splitting.
2. Group-disjoint train/val/test splitting on ``entity_key`` (0% entity overlap),
   with detection and full override of contaminated preassigned splits.
3. Extreme class-skew detection (``minority_frac < 0.01`` rejects ``accuracy`` /
   ``raw_accuracy`` and recommends ``macro_f1``) and rare-class sparsity
   warnings (any class with ``< 3`` instances).
4. Context-length outlier detection using a whitespace/4-char token heuristic.
5. Anti-mock evaluation prediction verification (exact row-count check plus
   constant-prediction / majority-collapse detection).
"""

from __future__ import annotations

import json
import math
import numbers
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

EXTREME_SKEW_THRESHOLD = 0.01
MIN_CLASS_INSTANCES = 3
DEFAULT_CONTEXT_LIMIT_TOKENS = 32768
_SPLIT_NAMES = ("train", "val", "test")
_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
}
_ACCURACY_METRICS = frozenset({"accuracy", "raw_accuracy", "acc"})


class DataHygieneError(ValueError):
    """Raised when a hard data hygiene or anti-leakage invariant is violated."""


@dataclass(frozen=True)
class DataHygieneReport:
    """Immutable audit summary returned by :meth:`DataHygieneGate.audit_and_split`."""

    input_records: int
    retained_records: int
    duplicates_removed: int
    entity_key: str | None
    unique_entities: int | None
    overrode_contaminated_splits: bool
    leaked_entities_found: tuple[Any, ...]
    class_counts: dict[Any, int]
    minority_class: Any
    minority_count: int
    minority_frac: float
    is_extremely_skewed: bool
    recommended_metric: str
    rejected_metrics: tuple[str, ...]
    sparsity_warnings: tuple[str, ...]
    context_limit_tokens: int
    context_outliers: int
    context_outlier_indices: tuple[int, ...]
    max_estimated_tokens: int
    split_counts: dict[str, int]
    split_entity_overlap: int
    seed: int
    ratios: tuple[float, float, float]
    warnings: tuple[str, ...] = ()


def estimate_tokens(text: str) -> int:
    """Estimate token count via ``max(len(text.split()), ceil(len(text) / 4))``.

    The whitespace term guards against very short space-separated words; the
    4-char term guards against dense/unspaced text and oversized single tokens.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a str, got {type(text).__name__}")
    if not text:
        return 0
    ws_count = len(text.split())
    char_count = (len(text) + 3) // 4
    return ws_count if ws_count >= char_count else char_count


def _freeze_value(val: Any) -> Any:
    """Convert a value into a deterministic hashable key."""
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, numbers.Integral):
        return ("int", int(val))
    if isinstance(val, numbers.Real):
        f = float(val)
        if math.isnan(f):
            return ("float", "nan")
        return ("float", f)
    if val is None or isinstance(val, (str, bytes)):
        return (type(val).__name__, val)
    try:
        hash(val)
    except TypeError:
        return ("json", json.dumps(val, sort_keys=True, default=repr))
    return (type(val).__name__, val)


def _sort_key(val: Any) -> tuple[str, str]:
    return (type(val).__name__, repr(val))


def _normalize_split_name(raw_split: Any, record_index: int) -> str:
    if not isinstance(raw_split, str):
        raise DataHygieneError(
            f"Invalid split value {raw_split!r} at record {record_index}; expected string"
        )
    key = raw_split.strip().lower()
    if key not in _SPLIT_ALIASES:
        raise DataHygieneError(
            f"Unknown split value {raw_split!r} at record {record_index}; "
            f"expected one of {sorted(_SPLIT_ALIASES)}"
        )
    return _SPLIT_ALIASES[key]


def _validate_records(
    records: Any,
    *,
    label_key: str,
    text_key: str,
    entity_key: str | None,
    existing_split_key: str | None,
) -> list[Mapping[str, Any]]:
    if isinstance(records, (str, bytes, dict)):
        raise ValueError("records must be a sequence of mapping records")
    try:
        items = list(records)
    except TypeError as err:
        raise ValueError("records must be a sequence of mapping records") from err
    if not items:
        raise ValueError("records must be non-empty")

    required_keys = [label_key, text_key]
    if entity_key is not None:
        required_keys.append(entity_key)
    if existing_split_key is not None:
        required_keys.append(existing_split_key)

    validated: list[Mapping[str, Any]] = []
    for idx, rec in enumerate(items):
        if not isinstance(rec, Mapping):
            raise ValueError(f"records[{idx}] must be a mapping, got {type(rec).__name__}")
        for key in required_keys:
            if key not in rec:
                raise ValueError(f"records[{idx}] missing required key {key!r}")
        if not isinstance(rec[text_key], str):
            raise ValueError(
                f"records[{idx}][{text_key!r}] must be a str, got {type(rec[text_key]).__name__}"
            )
        if entity_key is not None and rec[entity_key] is None:
            raise ValueError(f"records[{idx}][{entity_key!r}] must not be None")
        if existing_split_key is not None:
            _normalize_split_name(rec[existing_split_key], idx)
        validated.append(rec)
    return validated


def _validate_ratios(ratios: Any) -> tuple[float, float, float]:
    if isinstance(ratios, (str, bytes, dict)):
        raise ValueError("ratios must be a 3-tuple of (train, val, test) fractions")
    try:
        parts = list(ratios)
    except TypeError as err:
        raise ValueError("ratios must be a 3-tuple of (train, val, test) fractions") from err
    if len(parts) != 3:
        raise ValueError(f"ratios must have length 3 (train, val, test), got {len(parts)}")
    out: list[float] = []
    for i, part in enumerate(parts):
        if isinstance(part, bool) or not isinstance(part, (int, float, numbers.Real)):
            raise ValueError(f"ratios[{i}] must be a finite non-negative number")
        f = float(part)
        if not math.isfinite(f) or f < 0.0:
            raise ValueError(f"ratios[{i}] must be finite and >= 0, got {f}")
        out.append(f)
    total = sum(out)
    if not math.isclose(total, 1.0, abs_tol=1e-6):
        raise ValueError(f"ratios must sum to 1.0, got {total}")
    return (out[0], out[1], out[2])


def _validate_int_positive(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral) or int(val) < 1:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def _validate_int_any(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    return int(val)


def _validate_sequence(seq: Any, name: str) -> list[Any]:
    if isinstance(seq, (str, bytes, dict)):
        raise ValueError(f"{name} must be a sequence")
    try:
        return list(seq)
    except TypeError as err:
        raise ValueError(f"{name} must be a sequence") from err


def _compute_entity_overlap(
    splits: dict[str, list[Mapping[str, Any]]],
    entity_key: str,
) -> list[Any]:
    entity_splits: dict[Any, set[str]] = defaultdict(set)
    frozen_to_raw: dict[Any, Any] = {}
    for split_name in _SPLIT_NAMES:
        for rec in splits[split_name]:
            raw_ent = rec[entity_key]
            fk = _freeze_value(raw_ent)
            frozen_to_raw.setdefault(fk, raw_ent)
            entity_splits[fk].add(split_name)
    leaked = [frozen_to_raw[fk] for fk, names in entity_splits.items() if len(names) > 1]
    leaked.sort(key=_sort_key)
    return leaked


class DataHygieneGate:
    """Data hygiene, anti-leakage splitting, metric selection, and eval gate."""

    def __init__(
        self,
        *,
        skew_threshold: float = EXTREME_SKEW_THRESHOLD,
        min_class_count: int = MIN_CLASS_INSTANCES,
    ) -> None:
        if isinstance(skew_threshold, bool) or not isinstance(
            skew_threshold, (int, float, numbers.Real)
        ):
            raise ValueError("skew_threshold must be a float in (0, 1)")
        st = float(skew_threshold)
        if not math.isfinite(st) or not (0.0 < st < 1.0):
            raise ValueError(f"skew_threshold must be in (0, 1), got {st}")
        self.skew_threshold = st
        self.min_class_count = _validate_int_positive(min_class_count, "min_class_count")

    def audit_and_split(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        label_key: str,
        text_key: str,
        entity_key: str | None = None,
        context_limit_tokens: int = DEFAULT_CONTEXT_LIMIT_TOKENS,
        seed: int = 42,
        ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
        existing_split_key: str | None = None,
    ) -> tuple[dict[str, list[Mapping[str, Any]]], DataHygieneReport]:
        """Audit records and return ``(splits_dict, report)``.

        Steps executed in order:
        1. Input validation and pre-dedup contamination check on ``existing_split_key``
           (checking raw records ensures duplicate cross-split rows cannot mask leakage).
        2. Exact deduplication on ``(text_key, label_key)``.
        3. Group-disjoint splitting on ``entity_key`` (0% entity overlap across
           ``train``/``val``/``test``). Contaminated preassigned splits are overridden
           from scratch; clean preassigned splits are preserved on retained rows.
        4. Class-skew and rare-class sparsity auditing (``minority_frac < skew_threshold``
           rejects ``accuracy``/``raw_accuracy`` and recommends ``macro_f1``).
        5. Context-length outlier detection against ``context_limit_tokens``;
           ``context_outlier_indices`` holds 0-based indices into the input ``records``.
        """
        if not isinstance(label_key, str) or not label_key:
            raise ValueError("label_key must be a non-empty string")
        if not isinstance(text_key, str) or not text_key:
            raise ValueError("text_key must be a non-empty string")
        if entity_key is not None and (not isinstance(entity_key, str) or not entity_key):
            raise ValueError("entity_key must be None or a non-empty string")
        if existing_split_key is not None and (
            not isinstance(existing_split_key, str) or not existing_split_key
        ):
            raise ValueError("existing_split_key must be None or a non-empty string")

        raw_records = _validate_records(
            records,
            label_key=label_key,
            text_key=text_key,
            entity_key=entity_key,
            existing_split_key=existing_split_key,
        )
        ctx_limit = _validate_int_positive(context_limit_tokens, "context_limit_tokens")
        seed_int = _validate_int_any(seed, "seed")
        norm_ratios = _validate_ratios(ratios)

        warnings: list[str] = []

        # 1. Check preassigned splits on RAW records before dedup can hide leakage.
        overrode_contaminated = False
        leaked_entities: list[Any] = []
        if existing_split_key is not None:
            if entity_key is not None:
                ent_splits: dict[Any, set[str]] = defaultdict(set)
                ent_raw: dict[Any, Any] = {}
                for idx, rec in enumerate(raw_records):
                    sp = _normalize_split_name(rec[existing_split_key], idx)
                    fk = _freeze_value(rec[entity_key])
                    ent_raw.setdefault(fk, rec[entity_key])
                    ent_splits[fk].add(sp)
                leaked_entities = [
                    ent_raw[fk] for fk, sp_set in ent_splits.items() if len(sp_set) > 1
                ]
                leaked_entities.sort(key=_sort_key)
                if leaked_entities:
                    overrode_contaminated = True
                    warnings.append(
                        f"Overrode contaminated {existing_split_key!r} split: "
                        f"{len(leaked_entities)} entity/entities appeared in multiple splits."
                    )
            else:
                dup_splits: dict[Any, set[str]] = defaultdict(set)
                for idx, rec in enumerate(raw_records):
                    sp = _normalize_split_name(rec[existing_split_key], idx)
                    key = (rec[text_key], _freeze_value(rec[label_key]))
                    dup_splits[key].add(sp)
                leaked_dup_count = sum(1 for sp_set in dup_splits.values() if len(sp_set) > 1)
                if leaked_dup_count > 0:
                    overrode_contaminated = True
                    warnings.append(
                        f"Overrode contaminated {existing_split_key!r} split: "
                        f"{leaked_dup_count} exact duplicate (text, label) pair(s) crossed splits."
                    )

        # 2. Exact deduplication on (text, label).
        seen_keys: set[tuple[str, Any]] = set()
        retained: list[tuple[int, Mapping[str, Any]]] = []
        for idx, rec in enumerate(raw_records):
            dedup_key = (rec[text_key], _freeze_value(rec[label_key]))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            retained.append((idx, rec))
        duplicates_removed = len(raw_records) - len(retained)

        # 3. Context-length outlier detection on retained records (recording input indices).
        outlier_indices: list[int] = []
        max_tokens = 0
        for orig_idx, rec in retained:
            est = estimate_tokens(rec[text_key])
            if est > max_tokens:
                max_tokens = est
            if est > ctx_limit:
                outlier_indices.append(orig_idx)
        if outlier_indices:
            warnings.append(
                f"Detected {len(outlier_indices)} context-length outlier(s) exceeding "
                f"{ctx_limit} estimated tokens (max={max_tokens})."
            )

        # 4. Class-skew and sparsity analysis.
        class_counter: Counter[Any] = Counter()
        frozen_to_label: dict[Any, Any] = {}
        for _, rec in retained:
            lbl = rec[label_key]
            fk = _freeze_value(lbl)
            frozen_to_label.setdefault(fk, lbl)
            class_counter[fk] += 1

        sorted_class_keys = sorted(class_counter.keys(), key=lambda fk: _sort_key(frozen_to_label[fk]))
        class_counts: dict[Any, int] = {}
        for fk in sorted_class_keys:
            raw_lbl = frozen_to_label[fk]
            try:
                hash(raw_lbl)
                out_key: Any = raw_lbl
            except TypeError:
                out_key = fk[1]
            class_counts[out_key] = class_counter[fk]
        minority_fk = min(
            sorted_class_keys,
            key=lambda fk: (class_counter[fk], _sort_key(frozen_to_label[fk])),
        )
        minority_class = frozen_to_label[minority_fk]
        minority_count = class_counter[minority_fk]
        minority_frac = minority_count / len(retained)
        is_skewed = minority_frac < self.skew_threshold

        sparsity_warnings: list[str] = []
        for fk in sorted_class_keys:
            cnt = class_counter[fk]
            if cnt < self.min_class_count:
                lbl = frozen_to_label[fk]
                msg = (
                    f"Class {lbl!r} has only {cnt} instance(s) (< {self.min_class_count}); "
                    "per-class metrics and stratified splits are unstable."
                )
                sparsity_warnings.append(msg)
        if len(class_counter) == 1:
            only_lbl = frozen_to_label[sorted_class_keys[0]]
            sparsity_warnings.append(
                f"Dataset contains only 1 class ({only_lbl!r}); "
                "classification metrics cannot measure discrimination."
            )
        warnings.extend(sparsity_warnings)

        if is_skewed:
            recommended_metric = "macro_f1"
            rejected_metrics: tuple[str, ...] = ("accuracy", "raw_accuracy")
            warnings.append(
                f"Extreme class skew detected (minority_class={minority_class!r}, "
                f"minority_frac={minority_frac:.6f} < {self.skew_threshold}); "
                "accuracy/raw_accuracy rejected, use macro_f1."
            )
        else:
            recommended_metric = "accuracy"
            rejected_metrics = ()

        # 5. Split assignment (preserve clean existing splits, otherwise group-disjoint split).
        splits: dict[str, list[Mapping[str, Any]]] = {name: [] for name in _SPLIT_NAMES}
        unique_entities: int | None = None

        if existing_split_key is not None and not overrode_contaminated:
            for orig_idx, rec in retained:
                sp = _normalize_split_name(rec[existing_split_key], orig_idx)
                splits[sp].append(rec)
            if entity_key is not None:
                unique_entities = len({_freeze_value(rec[entity_key]) for _, rec in retained})
        else:
            if entity_key is not None:
                groups_map: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
                for _, rec in retained:
                    groups_map[_freeze_value(rec[entity_key])].append(rec)
                ordered_group_keys = sorted(groups_map.keys(), key=_sort_key)
                groups = [groups_map[k] for k in ordered_group_keys]
                unique_entities = len(groups)
            else:
                groups = [[rec] for _, rec in retained]

            rng = random.Random(seed_int)
            rng.shuffle(groups)

            active_splits = [
                name for name, ratio in zip(_SPLIT_NAMES, norm_ratios) if ratio > 0.0
            ]
            total_retained = len(retained)
            targets = {
                name: ratio * total_retained for name, ratio in zip(_SPLIT_NAMES, norm_ratios)
            }
            counts = {name: 0 for name in _SPLIT_NAMES}

            # Ensure each active split receives at least one group when feasible.
            idx_g = 0
            if len(groups) >= len(active_splits):
                for name in active_splits:
                    grp = groups[idx_g]
                    splits[name].extend(grp)
                    counts[name] += len(grp)
                    idx_g += 1

            # Greedy quota-deficit assignment keeps record counts near target ratios
            # while keeping every entity group intact in a single split.
            while idx_g < len(groups):
                grp = groups[idx_g]
                best_split = max(
                    active_splits,
                    key=lambda name: (targets[name] - counts[name], targets[name], -_SPLIT_NAMES.index(name)),
                )
                splits[best_split].extend(grp)
                counts[best_split] += len(grp)
                idx_g += 1

        # 6. Post-condition self-check: zero entity leakage across output splits.
        split_entity_overlap = 0
        if entity_key is not None:
            residual_leaks = _compute_entity_overlap(splits, entity_key)
            split_entity_overlap = len(residual_leaks)
            if split_entity_overlap != 0:
                raise DataHygieneError(
                    f"Internal invariant violation: {split_entity_overlap} entity/entities "
                    f"overlap across splits: {residual_leaks[:5]!r}"
                )

        report = DataHygieneReport(
            input_records=len(raw_records),
            retained_records=len(retained),
            duplicates_removed=duplicates_removed,
            entity_key=entity_key,
            unique_entities=unique_entities,
            overrode_contaminated_splits=overrode_contaminated,
            leaked_entities_found=tuple(leaked_entities),
            class_counts=class_counts,
            minority_class=minority_class,
            minority_count=minority_count,
            minority_frac=minority_frac,
            is_extremely_skewed=is_skewed,
            recommended_metric=recommended_metric,
            rejected_metrics=rejected_metrics,
            sparsity_warnings=tuple(sparsity_warnings),
            context_limit_tokens=ctx_limit,
            context_outliers=len(outlier_indices),
            context_outlier_indices=tuple(outlier_indices),
            max_estimated_tokens=max_tokens,
            split_counts={name: len(splits[name]) for name in _SPLIT_NAMES},
            split_entity_overlap=split_entity_overlap,
            seed=seed_int,
            ratios=norm_ratios,
            warnings=tuple(warnings),
        )
        return splits, report

    def validate_metric_choice(
        self,
        requested_metric: str,
        audit_report: DataHygieneReport,
    ) -> dict[str, Any]:
        """Validate ``requested_metric`` against ``audit_report``.

        Blocks ``accuracy`` / ``raw_accuracy`` (and ``acc``) when
        ``audit_report.minority_frac < self.skew_threshold`` with an explicit
        reason and recommended metric.
        """
        if not isinstance(requested_metric, str) or not requested_metric.strip():
            raise ValueError("requested_metric must be a non-empty string")
        if not isinstance(audit_report, DataHygieneReport):
            raise ValueError("audit_report must be a DataHygieneReport instance")

        metric_norm = requested_metric.strip().lower().replace("-", "_").replace(" ", "_")
        if metric_norm in _ACCURACY_METRICS and audit_report.minority_frac < self.skew_threshold:
            raise DataHygieneError(
                f"Metric {requested_metric!r} is blocked under extreme class skew "
                f"(minority_class={audit_report.minority_class!r}, "
                f"minority_frac={audit_report.minority_frac:.6f} < {self.skew_threshold}). "
                f"Recommended metric: {audit_report.recommended_metric!r}."
            )
        return {
            "allowed": True,
            "metric": metric_norm,
            "recommended_metric": audit_report.recommended_metric,
            "minority_frac": audit_report.minority_frac,
            "reason": "ok",
        }

    def verify_eval_predictions(
        self,
        predictions: Sequence[Any],
        test_records: Sequence[Mapping[str, Any]],
        *,
        label_key: str | None = None,
        raise_on_collapse: bool = True,
    ) -> dict[str, Any]:
        """Verify evaluation predictions against held-out ``test_records``.

        Enforces an exact anti-mock row-count check
        (``len(predictions) == len(test_records)``) and detects constant
        predictions / majority-class collapse.
        """
        preds = _validate_sequence(predictions, "predictions")
        records = _validate_sequence(test_records, "test_records")

        if len(preds) != len(records):
            raise DataHygieneError(
                f"Anti-mock row-count mismatch: got {len(preds)} prediction(s) "
                f"for {len(records)} test_record(s)."
            )
        if not records:
            raise DataHygieneError("test_records must be non-empty for evaluation verification")

        warnings: list[str] = []
        pred_counter: Counter[Any] = Counter(_freeze_value(p) for p in preds)
        unique_predictions = len(pred_counter)
        constant_prediction = len(preds) >= 2 and unique_predictions == 1

        majority_class: Any = None
        majority_frac: float | None = None
        unique_labels: int | None = None
        majority_collapse = False
        collapsed_to_majority = False

        if label_key is not None:
            if not isinstance(label_key, str) or not label_key:
                raise ValueError("label_key must be a non-empty string")
            label_counter: Counter[Any] = Counter()
            frozen_to_label: dict[Any, Any] = {}
            for idx, rec in enumerate(records):
                if not isinstance(rec, Mapping):
                    raise ValueError(
                        f"test_records[{idx}] must be a mapping, got {type(rec).__name__}"
                    )
                if label_key not in rec:
                    raise ValueError(f"test_records[{idx}] missing label_key {label_key!r}")
                lbl = rec[label_key]
                fk = _freeze_value(lbl)
                frozen_to_label.setdefault(fk, lbl)
                label_counter[fk] += 1
            unique_labels = len(label_counter)
            maj_fk = max(
                label_counter.keys(),
                key=lambda fk: (label_counter[fk], _sort_key(frozen_to_label[fk])),
            )
            majority_class = frozen_to_label[maj_fk]
            majority_frac = label_counter[maj_fk] / len(records)
            if constant_prediction:
                collapsed_to_majority = _freeze_value(preds[0]) == maj_fk
                if unique_labels > 1:
                    majority_collapse = True

        if constant_prediction:
            if label_key is not None and unique_labels is not None and unique_labels > 1:
                msg = (
                    f"Constant-prediction majority collapse detected: all {len(preds)} predictions "
                    f"equal {preds[0]!r} across {unique_labels} ground-truth classes "
                    f"(majority_class={majority_class!r}, majority_frac={majority_frac:.4f})."
                )
            else:
                msg = (
                    f"Constant-prediction warning: all {len(preds)} predictions "
                    f"equal {preds[0]!r}."
                )
            warnings.append(msg)
            if raise_on_collapse and (label_key is None or (unique_labels or 0) > 1):
                raise DataHygieneError(msg)

        return {
            "ok": not constant_prediction,
            "row_count": len(preds),
            "unique_predictions": unique_predictions,
            "constant_prediction": constant_prediction,
            "majority_collapse": majority_collapse,
            "collapsed_to_majority": collapsed_to_majority,
            "majority_class": majority_class,
            "majority_frac": majority_frac,
            "unique_labels": unique_labels,
            "warnings": tuple(warnings),
        }
