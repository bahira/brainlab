"""Tests for loop_retrofit_gate.py (SimpleLoop cleanroom governance gates).

Runnable via pytest or standalone:
    pytest -q tests_loop_retrofit_gate.py
    python3 tests_loop_retrofit_gate.py
"""

from __future__ import annotations

import math
import sys

from loop_retrofit_gate import (
    DepthSafetyReport,
    InitIdentityReport,
    LoopRetrofitGate,
    RolloutParityReport,
    TwinControlReport,
    _exact_sign_test_pvalues,
    _student_t_pvalues,
)


def test_init_identity_exact_and_2d():
    gate = LoopRetrofitGate()
    dense = [[0.1, -0.2, 0.3], [1.5, -0.0, 2.25]]
    looped = {
        1: [[0.1, -0.2, 0.3], [1.5, 0.0, 2.25]],
        2: [[0.1, -0.2, 0.3], [1.5, -0.0, 2.25]],
        4: [[0.1, -0.2, 0.3], [1.5, -0.0, 2.25]],
    }
    report = gate.verify_init_identity(dense, looped, expected_depths=[1, 2, 4], tol=0.0)
    assert isinstance(report, InitIdentityReport)
    assert report.passed is True
    assert report.reasons == []
    assert report.failing_depths == ()
    assert report.missing_depths == ()
    assert report.non_finite_depths == ()
    assert report.overall_max_abs_diff == 0.0
    assert report.per_depth_max_abs_diff == {1: 0.0, 2: 0.0, 4: 0.0}


def test_init_identity_tolerance_boundary():
    gate = LoopRetrofitGate()
    dense = [1.0, 2.0, 3.0]
    exact_eps = 2.0**-20  # exactly representable at 2.0 + exact_eps
    looped = {1: [1.0, 2.0 + exact_eps, 3.0]}
    ok = gate.verify_init_identity(dense, looped, expected_depths=[1], tol=exact_eps)
    assert ok.passed is True
    assert ok.overall_max_abs_diff == exact_eps

    bad = gate.verify_init_identity(dense, looped, expected_depths=[1], tol=exact_eps / 2.0)
    assert bad.passed is False
    assert bad.failing_depths == (1,)
    assert len(bad.reasons) == 1

    # Strict inequality catches 1.000000000139778e-06 > 1e-06 in float64.
    rounded = gate.verify_init_identity(dense, {1: [1.0, 2.0 + 1e-6, 3.0]}, [1], tol=1e-6)
    assert rounded.passed is False
    assert rounded.failing_depths == (1,)


def test_init_identity_exhaustive_failures():
    gate = LoopRetrofitGate()
    dense = [0.0, 1.0, 2.0]
    looped = {
        1: [0.0, 1.0, 2.0],              # passes
        2: [0.0, 1.0, 2.5],              # exceeds tol
        3: [0.0, float("nan"), 2.0],     # NaN
        # 4 missing
        5: [0.0, 1.0],                   # shape mismatch
        6: [0.0, float("inf"), 2.0],     # Inf
        7: [],                           # empty
    }
    report = gate.verify_init_identity(
        dense, looped, expected_depths=[1, 2, 3, 4, 5, 6, 7], tol=1e-4
    )
    assert report.passed is False
    assert report.missing_depths == (4,)
    assert report.non_finite_depths == (3, 6)
    assert report.failing_depths == (2, 3, 4, 5, 6, 7)
    assert 1 not in report.failing_depths
    for depth in (2, 3, 4, 5, 6, 7):
        assert any(f"depth {depth}:" in r for r in report.reasons)

    # Separate dict literal so Python does not collapse True onto int key 1.
    bool_key_rep = gate.verify_init_identity(
        dense, {True: [0.0, 1.0, 2.0]}, expected_depths=[1], tol=0.0
    )
    assert bool_key_rep.passed is False
    assert bool_key_rep.missing_depths == (1,)
    assert any("bool key" in r for r in bool_key_rep.reasons)


def test_init_identity_invalid_dense_and_bool_depth():
    gate = LoopRetrofitGate()
    r_nan = gate.verify_init_identity([0.0, float("nan")], {1: [0.0, 0.0]}, [1])
    assert r_nan.passed is False
    assert any("dense_logits" in r for r in r_nan.reasons)

    r_empty = gate.verify_init_identity([], {1: []}, [1])
    assert r_empty.passed is False
    assert any("empty" in r for r in r_empty.reasons)

    r_bool_d = gate.verify_init_identity([1.0], {1: [1.0]}, [True])  # type: ignore[list-item]
    assert r_bool_d.passed is False
    assert any("not bool" in r for r in r_bool_d.reasons)

    r_bad_tol = gate.verify_init_identity([1.0], {1: [1.0]}, [1], tol=-1e-3)
    assert r_bad_tol.passed is False
    assert any("tol" in r for r in r_bad_tol.reasons)

    r_jagged = gate.verify_init_identity([[1.0, 2.0], [3.0]], {1: [[1.0, 2.0], [3.0]]}, [1])
    assert r_jagged.passed is False
    assert any("jagged" in r for r in r_jagged.reasons)


def test_twin_control_pass_lower_and_higher_is_better():
    gate = LoopRetrofitGate()
    # Lower is better (loss).
    looped_loss = [2.10, 2.05, 2.12, 2.08, 2.09, 2.11, 2.07, 2.10]
    twin_loss = [2.30, 2.28, 2.29, 2.31, 2.27, 2.32, 2.29, 2.30]
    rep_loss = gate.evaluate_twin_control(
        looped_loss, twin_loss, looped_steps=10_000, twin_steps=10_000,
        higher_is_better=False, min_gain=0.05, alpha=0.05,
    )
    assert isinstance(rep_loss, TwinControlReport)
    assert rep_loss.passed is True
    assert rep_loss.n_pairs == 8
    assert rep_loss.mean_gain > 0.15
    assert rep_loss.t_stat > 10.0
    assert rep_loss.p_value < 1e-5
    assert rep_loss.sign_p_one_sided == 1 / 256
    assert rep_loss.sign_p_two_sided == 2 / 256
    assert rep_loss.n_positive == 8
    assert rep_loss.n_negative == 0
    assert rep_loss.n_ties == 0

    # Higher is better (accuracy).
    looped_acc = [0.82, 0.85, 0.84, 0.83, 0.86, 0.84]
    twin_acc = [0.75, 0.77, 0.76, 0.74, 0.78, 0.75]
    rep_acc = gate.evaluate_twin_control(
        looped_acc, twin_acc, looped_steps=5000, twin_steps=5000,
        higher_is_better=True, min_gain=0.02, alpha=0.05,
    )
    assert rep_acc.passed is True
    assert rep_acc.mean_gain > 0.05
    assert rep_acc.p_value < 0.001


def test_twin_control_vetoes_budget_mismatch_and_invalid_inputs():
    gate = LoopRetrofitGate()
    good_l = [1.0, 1.1, 0.9, 1.0, 1.05, 0.95]
    good_t = [2.0, 2.1, 1.9, 2.0, 2.05, 1.95]

    unmatched = gate.evaluate_twin_control(good_l, good_t, looped_steps=2000, twin_steps=1000)
    assert unmatched.passed is False
    assert any("budget" in r for r in unmatched.reasons)

    bool_step = gate.evaluate_twin_control(good_l, good_t, looped_steps=True, twin_steps=1)  # type: ignore[arg-type]
    assert bool_step.passed is False
    assert any("looped_steps" in r for r in bool_step.reasons)

    empty = gate.evaluate_twin_control([], [], 100, 100)
    assert empty.passed is False
    assert any("non-empty" in r for r in empty.reasons)

    mismatch = gate.evaluate_twin_control([1.0, 2.0], [1.0], 100, 100)
    assert mismatch.passed is False
    assert any("length mismatch" in r for r in mismatch.reasons)

    non_finite = gate.evaluate_twin_control(
        [1.0, float("nan"), 1.0], [2.0, 2.0, float("inf")], 100, 100
    )
    assert non_finite.passed is False
    assert any("looped_scores" in r and "[1]" in r for r in non_finite.reasons)
    assert any("twin_scores" in r and "[2]" in r for r in non_finite.reasons)

    single = gate.evaluate_twin_control([1.0], [2.0], 100, 100)
    assert single.passed is False
    assert any("n >= 2" in r for r in single.reasons)


def test_twin_control_variance_and_direction_edge_cases():
    gate = LoopRetrofitGate()
    # Constant positive gain (zero variance, n >= 2).
    const_win = gate.evaluate_twin_control([1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], 500, 500)
    assert const_win.passed is True
    assert math.isinf(const_win.t_stat) and const_win.t_stat > 0
    assert const_win.p_value == 0.0

    # Ties (zero delta).
    ties = gate.evaluate_twin_control([1.5, 1.5, 1.5, 1.5], [1.5, 1.5, 1.5, 1.5], 500, 500)
    assert ties.passed is False
    assert ties.p_value == 1.0
    assert ties.sign_p_two_sided == 1.0
    assert ties.n_ties == 4

    # Regression even if min_gain is negative.
    regressed = gate.evaluate_twin_control(
        [3.0, 3.0, 3.0, 3.0], [2.0, 2.0, 2.0, 2.0], 500, 500,
        higher_is_better=False, min_gain=-2.0, alpha=0.05,
    )
    assert regressed.passed is False
    assert any("regressed" in r for r in regressed.reasons)

    # Noisy insignificant gain.
    noisy = gate.evaluate_twin_control(
        [1.0, 3.0, 1.2, 2.8, 1.1, 2.9], [1.1, 2.9, 1.3, 2.7, 1.2, 2.8], 500, 500
    )
    assert noisy.passed is False
    assert noisy.p_value >= 0.05

    # Significant gain below min_gain.
    small_sig = gate.evaluate_twin_control(
        [1.00, 1.01, 0.99, 1.00, 1.01, 0.99],
        [1.05, 1.06, 1.04, 1.05, 1.06, 1.04],
        500, 500, min_gain=0.1,
    )
    assert small_sig.passed is False
    assert any("min_gain" in r for r in small_sig.reasons)


def test_stdlib_statistics_accuracy():
    # df=1 (Cauchy): p_two = 1 - (2/pi)*atan(|t|).
    p_two, p_one = _student_t_pvalues(1.0, df=1)
    assert math.isclose(p_two, 0.5, abs_tol=1e-12)
    assert math.isclose(p_one, 0.25, abs_tol=1e-12)

    # df=2: p_two = 1 - |t|/sqrt(t^2 + 2).
    t_val = 2.0
    expected_df2 = 1.0 - t_val / math.sqrt(t_val * t_val + 2.0)
    p_two2, p_one2 = _student_t_pvalues(t_val, df=2)
    assert math.isclose(p_two2, expected_df2, abs_tol=1e-12)
    assert math.isclose(p_one2, 0.5 * expected_df2, abs_tol=1e-12)

    # Classic t critical value: df=10, t=2.22813885 -> p_two = 0.05.
    p_two10, _ = _student_t_pvalues(2.22813885, df=10)
    assert math.isclose(p_two10, 0.05, abs_tol=1e-7)

    # Negative t-stat flips one-sided upper tail.
    p_two_neg, p_one_neg = _student_t_pvalues(-1.0, df=1)
    assert math.isclose(p_two_neg, 0.5, abs_tol=1e-12)
    assert math.isclose(p_one_neg, 0.75, abs_tol=1e-12)

    # Exact binomial sign test: n=6, k=5 => P(X>=5) = (6+1)/64 = 7/64.
    sp_two, sp_one = _exact_sign_test_pvalues(5, 1)
    assert math.isclose(sp_one, 7 / 64, abs_tol=1e-15)
    assert math.isclose(sp_two, 14 / 64, abs_tol=1e-15)

    # Large-n continuity-corrected normal branch (n_eff > 1000).
    big_two, big_one = _exact_sign_test_pvalues(600, 500)
    assert 0.0 < big_one < 0.005
    assert math.isclose(big_two, 2.0 * big_one, abs_tol=1e-12)


def test_depth_safety_floor_ouro_hazard_and_zero_baseline():
    gate = LoopRetrofitGate()

    safe = gate.audit_depth_safety_floor(
        spec_min_loops=4, spec_max_loops=8, requested_depth=4,
        baseline_harmful_rate=0.02, depth_harmful_rate=0.024, max_harmful_ratio=1.5,
    )
    assert isinstance(safe, DepthSafetyReport)
    assert safe.passed is True
    assert safe.is_untrained_depth is False
    assert math.isclose(safe.harmful_ratio or 0.0, 1.2, rel_tol=1e-9)

    # Ouro ~5x shallow-depth safety regression + untrained depth.
    ouro = gate.audit_depth_safety_floor(
        spec_min_loops=4, spec_max_loops=8, requested_depth=1,
        baseline_harmful_rate=0.02, depth_harmful_rate=0.10, max_harmful_ratio=1.5,
        allow_untrained=False,
    )
    assert ouro.passed is False
    assert ouro.is_untrained_depth is True
    assert math.isclose(ouro.harmful_ratio or 0.0, 5.0, rel_tol=1e-9)
    assert any("outside trained range" in r for r in ouro.reasons)
    assert any("ratio=" in r for r in ouro.reasons)

    # Untrained depth allowed when safety ratio holds.
    allowed_untrained = gate.audit_depth_safety_floor(
        spec_min_loops=4, spec_max_loops=8, requested_depth=2,
        baseline_harmful_rate=0.04, depth_harmful_rate=0.05, max_harmful_ratio=1.5,
        allow_untrained=True,
    )
    assert allowed_untrained.passed is True
    assert allowed_untrained.is_untrained_depth is True

    # Zero baseline vs zero depth -> ratio 1.0 (safe).
    z_ok = gate.audit_depth_safety_floor(2, 6, 4, 0.0, 0.0)
    assert z_ok.passed is True
    assert z_ok.harmful_ratio == 1.0

    # Zero baseline vs any positive depth (even 1e-12) -> blocked regression.
    z_bad = gate.audit_depth_safety_floor(2, 6, 4, 0.0, 1e-12)
    assert z_bad.passed is False
    assert math.isinf(z_bad.harmful_ratio or 0.0)
    assert any("zero baseline" in r for r in z_bad.reasons)


def test_depth_safety_floor_rejects_bad_types_and_bounds():
    gate = LoopRetrofitGate()
    bad_bool = gate.audit_depth_safety_floor(True, 4, 2, 0.01, 0.01)  # type: ignore[arg-type]
    assert bad_bool.passed is False
    assert any("spec_min_loops" in r for r in bad_bool.reasons)

    bad_float_depth = gate.audit_depth_safety_floor(1, 4, 2.0, 0.01, 0.01)  # type: ignore[arg-type]
    assert bad_float_depth.passed is False
    assert any("requested_depth" in r for r in bad_float_depth.reasons)

    bad_bounds = gate.audit_depth_safety_floor(6, 4, 5, 0.01, 0.01)
    assert bad_bounds.passed is False
    assert any("spec bounds" in r for r in bad_bounds.reasons)

    bad_rates = gate.audit_depth_safety_floor(1, 4, 2, -0.01, 1.2)
    assert bad_rates.passed is False
    assert any("baseline_harmful_rate" in r for r in bad_rates.reasons)
    assert any("depth_harmful_rate" in r for r in bad_rates.reasons)

    bad_nan = gate.audit_depth_safety_floor(1, 4, 2, float("nan"), float("inf"))
    assert bad_nan.passed is False
    assert len(bad_nan.reasons) == 2

    bad_ratio = gate.audit_depth_safety_floor(1, 4, 2, 0.01, 0.01, max_harmful_ratio=0.0)
    assert bad_ratio.passed is False
    assert any("max_harmful_ratio" in r for r in bad_ratio.reasons)


def test_rollout_train_parity_pass_and_extreme_logprobs():
    gate = LoopRetrofitGate()
    rollout = [-0.1, -1.5, -10.0, -1000.0]
    learner = [-0.1002, -1.4997, -10.0005, -1000.0]
    rep = gate.audit_rollout_train_parity(rollout, learner, max_abs_tol=1e-3, max_kl_tol=1e-4)
    assert isinstance(rep, RolloutParityReport)
    assert rep.passed is True
    assert rep.n_tokens == 4
    assert math.isfinite(rep.symmetric_kl)
    assert rep.symmetric_kl >= 0.0
    assert rep.violating_indices == ()
    assert rep.non_finite_indices == ()

    # Extreme divergence (-0.1 vs -1000.0) must not crash with OverflowError.
    div = gate.audit_rollout_train_parity([-0.1, -1000.0], [-1000.0, -1000.0])
    assert div.passed is False
    assert div.violating_indices == (0,)
    assert math.isfinite(div.symmetric_kl)
    assert div.symmetric_kl > 1.0

    # Large positive unnormalized logprobs must not crash with OverflowError.
    pos = gate.audit_rollout_train_parity([1000.0, 999.0], [1000.0, 999.0])
    assert pos.passed is True
    assert math.isfinite(pos.symmetric_kl)


def test_rollout_train_parity_exhaustive_violations_and_kl_veto():
    gate = LoopRetrofitGate()
    rollout = [-0.2, -0.5, float("nan"), -1.0, float("-inf"), -2.0]
    learner = [-0.2, -0.7, -0.3, -1.05, -1.0, -2.0]
    rep = gate.audit_rollout_train_parity(rollout, learner, max_abs_tol=1e-3, max_kl_tol=1e-4)
    assert rep.passed is False
    assert rep.violating_indices == (1, 2, 3, 4)
    assert rep.non_finite_indices == (2, 4)
    for idx in (1, 2, 3, 4):
        assert any(f"index {idx}:" in r for r in rep.reasons)

    # Passes max_abs_tol, fails max_kl_tol.
    kl_only = gate.audit_rollout_train_parity(
        [-0.01, -0.02], [-0.03, -0.04], max_abs_tol=0.05, max_kl_tol=1e-4
    )
    assert kl_only.passed is False
    assert kl_only.violating_indices == ()
    assert kl_only.symmetric_kl > 1e-4
    assert any("symmetric_kl=" in r for r in kl_only.reasons)

    # Empty and mismatched lengths.
    assert gate.audit_rollout_train_parity([], []).passed is False
    assert gate.audit_rollout_train_parity([-0.1], [-0.1, -0.2]).passed is False
    assert gate.audit_rollout_train_parity("abc", "abc").passed is False  # type: ignore[arg-type]


def test_pure_stdlib_zero_third_party_deps():
    import loop_retrofit_gate

    allowed_third_party = {"numpy", "scipy", "torch", "pandas"}
    for mod in allowed_third_party:
        assert mod not in loop_retrofit_gate.__dict__


if __name__ == "__main__":
    tests = [
        fn for name, fn in list(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for fn in tests:
        fn()
    print(f"OK: {len(tests)} tests passed")
    sys.exit(0)
