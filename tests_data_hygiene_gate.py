"""Tests for data_hygiene_gate.py (Model Specializer arXiv:2612.25603v2 guardrails).

Runnable both via pytest and standalone:
    pytest tests_data_hygiene_gate.py -v
    python3 tests_data_hygiene_gate.py
"""

from __future__ import annotations

import math
import sys

from data_hygiene_gate import (
    DataHygieneError,
    DataHygieneGate,
    DataHygieneReport,
    estimate_tokens,
)


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} from {fn!r}({args!r}, {kwargs!r})")


def test_civil_comments_extreme_skew_and_dedup():
    # 1000 non-toxic + 1 toxic => minority_frac = 1/1001 (~0.000999 < 0.2%).
    # Add 5 exact duplicate non-toxic rows that must be removed before skew computation.
    records = [{"text": f"comment {i}", "label": 0} for i in range(1000)]
    records.extend({"text": f"comment {i}", "label": 0} for i in range(5))
    records.append({"text": "extremely toxic comment example", "label": 1})

    gate = DataHygieneGate()
    splits, report = gate.audit_and_split(
        records,
        label_key="label",
        text_key="text",
        seed=42,
        ratios=(0.8, 0.1, 0.1),
    )

    assert isinstance(report, DataHygieneReport)
    assert report.input_records == 1006
    assert report.duplicates_removed == 5
    assert report.retained_records == 1001
    assert sum(len(v) for v in splits.values()) == 1001
    assert report.minority_class == 1
    assert report.minority_count == 1
    assert report.minority_frac < 0.002
    assert math.isclose(report.minority_frac, 1 / 1001)
    assert report.is_extremely_skewed is True
    assert report.recommended_metric == "macro_f1"
    assert "accuracy" in report.rejected_metrics
    assert "raw_accuracy" in report.rejected_metrics
    assert any("< 3" in w for w in report.sparsity_warnings)

    err_acc = _assert_raises(DataHygieneError, gate.validate_metric_choice, "accuracy", report)
    assert "macro_f1" in str(err_acc)
    err_raw = _assert_raises(DataHygieneError, gate.validate_metric_choice, "raw_accuracy", report)
    assert "macro_f1" in str(err_raw)
    err_case = _assert_raises(DataHygieneError, gate.validate_metric_choice, " Raw-Accuracy ", report)
    assert "macro_f1" in str(err_case)

    ok = gate.validate_metric_choice("macro_f1", report)
    assert ok["allowed"] is True
    assert ok["metric"] == "macro_f1"


def test_trialgpt_patient_level_zero_leakage():
    records = []
    for patient_idx in range(30):
        pid = f"patient-{patient_idx:03d}"
        for trial_idx in range(4):
            records.append(
                {
                    "patient_id": pid,
                    "text": f"Patient {pid} eligibility summary for clinical trial {trial_idx}",
                    "label": "eligible" if (patient_idx + trial_idx) % 2 == 0 else "ineligible",
                }
            )

    gate = DataHygieneGate()
    splits_a, report_a = gate.audit_and_split(
        records,
        label_key="label",
        text_key="text",
        entity_key="patient_id",
        seed=7,
        ratios=(0.8, 0.1, 0.1),
    )
    splits_b, report_b = gate.audit_and_split(
        records,
        label_key="label",
        text_key="text",
        entity_key="patient_id",
        seed=7,
        ratios=(0.8, 0.1, 0.1),
    )

    assert report_a.unique_entities == 30
    assert report_a.split_entity_overlap == 0
    assert report_a.overrode_contaminated_splits is False
    assert report_a.leaked_entities_found == ()
    assert sum(report_a.split_counts.values()) == len(records)
    assert all(count > 0 for count in report_a.split_counts.values())

    train_p = {r["patient_id"] for r in splits_a["train"]}
    val_p = {r["patient_id"] for r in splits_a["val"]}
    test_p = {r["patient_id"] for r in splits_a["test"]}
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)
    assert train_p | val_p | test_p == {f"patient-{i:03d}" for i in range(30)}

    # Deterministic given same seed.
    assert report_a == report_b
    for name in ("train", "val", "test"):
        assert splits_a[name] == splits_b[name]


def test_contaminated_preassigned_split_override():
    # Two leaked patients:
    # - p-leak-diff has distinct texts in train and test.
    # - p-leak-dup has an exact duplicate text in train and val (catches pre-dedup leakage!).
    records = [
        {"patient_id": "p-leak-diff", "text": "note A for leak diff", "label": "pos", "split": "train"},
        {"patient_id": "p-leak-diff", "text": "note B for leak diff", "label": "neg", "split": "test"},
        {"patient_id": "p-leak-dup", "text": "duplicated note for leak dup", "label": "pos", "split": "train"},
        {"patient_id": "p-leak-dup", "text": "duplicated note for leak dup", "label": "pos", "split": "val"},
    ]
    for i in range(16):
        sp = "train" if i < 12 else ("val" if i < 14 else "test")
        records.append(
            {
                "patient_id": f"p-clean-{i:02d}",
                "text": f"clean patient {i} clinical record text",
                "label": "pos" if i % 2 == 0 else "neg",
                "split": sp,
            }
        )

    gate = DataHygieneGate()
    splits, report = gate.audit_and_split(
        records,
        label_key="label",
        text_key="text",
        entity_key="patient_id",
        existing_split_key="split",
        seed=42,
        ratios=(0.8, 0.1, 0.1),
    )

    assert report.overrode_contaminated_splits is True
    assert set(report.leaked_entities_found) == {"p-leak-diff", "p-leak-dup"}
    assert report.duplicates_removed == 1
    assert report.split_entity_overlap == 0

    train_p = {r["patient_id"] for r in splits["train"]}
    val_p = {r["patient_id"] for r in splits["val"]}
    test_p = {r["patient_id"] for r in splits["test"]}
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)

    # Clean preassigned splits must be respected (not overridden).
    clean_records = [
        {"patient_id": f"c-{i}", "text": f"clean text {i}", "label": "a" if i % 2 == 0 else "b", "split": sp}
        for i, sp in enumerate(["train", "train", "train", "val", "test"])
    ]
    clean_splits, clean_report = gate.audit_and_split(
        clean_records,
        label_key="label",
        text_key="text",
        entity_key="patient_id",
        existing_split_key="split",
    )
    assert clean_report.overrode_contaminated_splits is False
    assert clean_report.leaked_entities_found == ()
    assert len(clean_splits["train"]) == 3
    assert len(clean_splits["val"]) == 1
    assert len(clean_splits["test"]) == 1


def test_billsum_context_length_outliers():
    short_bill = "Section 1. This act may be cited as the Short Bill Act."
    long_ws_bill = " ".join(["section"] * 35000)  # 35k words > 32768 tokens
    long_char_bill = "A" * (33000 * 4)  # 1 word, 132k chars => 33k est tokens > 32768

    records = [
        {"text": short_bill, "label": "pass"},
        {"text": long_ws_bill, "label": "fail"},
        {"text": "Section 2. Normal length legislation.", "label": "pass"},
        {"text": long_char_bill, "label": "fail"},
    ]

    assert estimate_tokens(short_bill) < 32768
    assert estimate_tokens(long_ws_bill) >= 35000
    assert estimate_tokens(long_char_bill) == 33000

    gate = DataHygieneGate()
    _, report = gate.audit_and_split(
        records,
        label_key="label",
        text_key="text",
        context_limit_tokens=32768,
        seed=1,
    )

    assert report.context_limit_tokens == 32768
    assert report.context_outliers == 2
    assert report.context_outlier_indices == (1, 3)
    assert report.max_estimated_tokens >= 35000
    assert any("outlier" in w.lower() for w in report.warnings)


def test_medhallu_rare_class_sparsity_warning():
    # Balanced enough overall to stay >= 1% (2 / 100 = 2%), yet rare class has < 3 instances.
    records = [{"text": f"supported claim {i}", "label": "supported"} for i in range(50)]
    records.extend({"text": f"refuted claim {i}", "label": "refuted"} for i in range(48))
    records.extend(
        [
            {"text": "rare ungrounded medical citation 0", "label": "fabricated_citation"},
            {"text": "rare ungrounded medical citation 1", "label": "fabricated_citation"},
        ]
    )

    gate = DataHygieneGate()
    _, report = gate.audit_and_split(records, label_key="label", text_key="text", seed=11)

    assert report.class_counts["fabricated_citation"] == 2
    assert report.minority_frac == 0.02
    assert report.is_extremely_skewed is False
    assert len(report.sparsity_warnings) == 1
    assert "fabricated_citation" in report.sparsity_warnings[0]
    assert "2 instance(s)" in report.sparsity_warnings[0]
    assert "< 3" in report.sparsity_warnings[0]

    # Single-class degenerate dataset also emits a sparsity warning.
    single_cls = [{"text": f"only class row {i}", "label": "only"} for i in range(10)]
    _, single_report = gate.audit_and_split(single_cls, label_key="label", text_key="text")
    assert any("only 1 class" in w for w in single_report.sparsity_warnings)


def test_verify_eval_predictions_antimock_and_collapse():
    test_records = [
        {"text": "a", "label": 0},
        {"text": "b", "label": 0},
        {"text": "c", "label": 0},
        {"text": "d", "label": 1},
    ]
    gate = DataHygieneGate()

    # Row-count mismatch (mocked/truncated or padded outputs).
    _assert_raises(DataHygieneError, gate.verify_eval_predictions, [0, 0, 1], test_records, label_key="label")
    _assert_raises(
        DataHygieneError, gate.verify_eval_predictions, [0, 0, 0, 1, 1], test_records, label_key="label"
    )
    _assert_raises(DataHygieneError, gate.verify_eval_predictions, [], [], label_key="label")

    # Constant-prediction majority collapse raises by default.
    err = _assert_raises(
        DataHygieneError,
        gate.verify_eval_predictions,
        [0, 0, 0, 0],
        test_records,
        label_key="label",
    )
    assert "majority collapse" in str(err).lower()

    # With raise_on_collapse=False, returns explicit warning metadata.
    warn_res = gate.verify_eval_predictions(
        [0, 0, 0, 0],
        test_records,
        label_key="label",
        raise_on_collapse=False,
    )
    assert warn_res["ok"] is False
    assert warn_res["constant_prediction"] is True
    assert warn_res["majority_collapse"] is True
    assert warn_res["collapsed_to_majority"] is True
    assert warn_res["majority_class"] == 0
    assert math.isclose(warn_res["majority_frac"], 0.75)
    assert warn_res["warnings"]

    # Constant predictions without label_key also trigger detection.
    _assert_raises(DataHygieneError, gate.verify_eval_predictions, ["no", "no", "no", "no"], test_records)

    # Valid non-constant predictions pass cleanly.
    ok_res = gate.verify_eval_predictions([0, 0, 1, 1], test_records, label_key="label")
    assert ok_res["ok"] is True
    assert ok_res["row_count"] == 4
    assert ok_res["unique_predictions"] == 2
    assert ok_res["constant_prediction"] is False
    assert ok_res["majority_collapse"] is False
    assert ok_res["warnings"] == ()

    # Single-row evaluation is not falsely flagged as constant-prediction collapse.
    one_res = gate.verify_eval_predictions([1], [{"text": "solo", "label": 1}], label_key="label")
    assert one_res["ok"] is True
    assert one_res["constant_prediction"] is False


def test_input_validation_and_edge_cases():
    gate = DataHygieneGate()
    _assert_raises(ValueError, gate.audit_and_split, [], label_key="label", text_key="text")
    _assert_raises(
        ValueError,
        gate.audit_and_split,
        [{"text": "missing label"}],
        label_key="label",
        text_key="text",
    )
    _assert_raises(
        ValueError,
        gate.audit_and_split,
        [{"text": "x", "label": 0}],
        label_key="label",
        text_key="text",
        ratios=(0.5, 0.5, 0.5),
    )
    _assert_raises(
        DataHygieneError,
        gate.audit_and_split,
        [{"text": "x", "label": 0, "split": "bogus"}],
        label_key="label",
        text_key="text",
        existing_split_key="split",
    )

    # Mixed-type entity keys and unhashable dict labels work without crashing.
    mixed = [
        {"entity": 1, "text": "t1", "label": {"cls": "a"}},
        {"entity": "two", "text": "t2", "label": {"cls": "b"}},
        {"entity": 3, "text": "t3", "label": {"cls": "a"}},
    ]
    splits, report = gate.audit_and_split(mixed, label_key="label", text_key="text", entity_key="entity")
    assert report.retained_records == 3
    assert report.split_entity_overlap == 0
    assert sum(len(v) for v in splits.values()) == 3


def _run_standalone() -> int:
    tests = [
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    ]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"OK ({len(tests)} tests)")
    return 0


if __name__ == "__main__":
    sys.exit(_run_standalone())
