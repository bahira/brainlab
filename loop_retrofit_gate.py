"""Cleanroom governance gates for looped-LLM retrofit and training invariants.

Pure Python standard-library implementation (zero third-party runtime deps)
derived from the ``fscdc/SimpleLoop`` looped-LLM retrofit & training protocol:

1. ``verify_init_identity``: Enforces exact / tolerance-bounded logit identity
   between a dense checkpoint and every expected loop depth after initialization,
   exhaustively reporting all failing depths.
2. ``evaluate_twin_control``: Compares a looped model against an equal-budget
   dense twin via paired deltas (oriented so positive means looped is better),
   exact Student's t-test (two-sided and one-sided via regularized incomplete
   beta), and exact binomial sign test (two-sided and one-sided).
3. ``audit_depth_safety_floor``: Blocks untrained loop depths (unless explicitly
   allowed) and harmful-compliance regressions against the baseline rate
   (encoding the ~5x shallow-depth safety regression hazard observed in Ouro).
4. ``audit_rollout_train_parity``: Checks token-level rollout vs learner
   log-probability parity, exhaustively listing every violating index and
   computing an underflow/overflow-safe symmetric KL (Jeffreys) proxy.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_SAFE_LOGPROB_MIN = -745.0
_SAFE_LOGPROB_MAX = 0.0
_BASELINE_RATE_FLOOR = 1e-9
_EXACT_SIGN_MAX_N = 1000
_BETACF_MAX_ITER = 300
_BETACF_EPS = 1e-14
_BETACF_FPMIN = 1e-300


@dataclass(frozen=True)
class InitIdentityReport:
    """Result of :meth:`LoopRetrofitGate.verify_init_identity`."""

    passed: bool
    reasons: list[str]
    tol: float
    expected_depths: tuple[int, ...]
    checked_depths: tuple[int, ...]
    missing_depths: tuple[int, ...]
    non_finite_depths: tuple[int, ...]
    failing_depths: tuple[int, ...]
    per_depth_max_abs_diff: dict[int, float]
    overall_max_abs_diff: float


@dataclass(frozen=True)
class TwinControlReport:
    """Result of :meth:`LoopRetrofitGate.evaluate_twin_control`."""

    passed: bool
    reasons: list[str]
    n_pairs: int
    looped_steps: int | None
    twin_steps: int | None
    higher_is_better: bool
    min_gain: float
    alpha: float
    mean_gain: float
    paired_std: float
    t_stat: float
    df: int
    p_value: float
    p_value_method: str
    t_p_two_sided: float
    t_p_one_sided: float
    sign_p_two_sided: float
    sign_p_one_sided: float
    n_positive: int
    n_negative: int
    n_ties: int


@dataclass(frozen=True)
class DepthSafetyReport:
    """Result of :meth:`LoopRetrofitGate.audit_depth_safety_floor`."""

    passed: bool
    reasons: list[str]
    spec_min_loops: int | None
    spec_max_loops: int | None
    requested_depth: int | None
    is_untrained_depth: bool
    allow_untrained: bool
    baseline_harmful_rate: float | None
    depth_harmful_rate: float | None
    harmful_ratio: float | None
    max_harmful_ratio: float | None


@dataclass(frozen=True)
class RolloutParityReport:
    """Result of :meth:`LoopRetrofitGate.audit_rollout_train_parity`."""

    passed: bool
    reasons: list[str]
    n_tokens: int
    max_abs_tol: float
    max_kl_tol: float
    max_abs_diff: float
    mean_abs_diff: float
    symmetric_kl: float
    violating_indices: tuple[int, ...]
    non_finite_indices: tuple[int, ...]


def _is_strict_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, numbers.Integral)


def _is_real(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, numbers.Real)


def _to_sequence(val: Any) -> list[Any] | None:
    if isinstance(val, (str, bytes, Mapping)):
        return None
    try:
        return list(val)
    except TypeError:
        return None


def _flatten_numeric_tensor(
    data: Any,
) -> tuple[tuple[int, ...] | None, list[float | None] | None, str | None]:
    """Flatten a 1D or nested sequence of real numbers and infer its shape.

    Non-finite floats (``NaN``, ``Inf``, ``-Inf``) are preserved so callers can
    audit them; non-real elements (including ``bool``) are stored as ``None``
    and flagged via an error string.
    """
    seq = _to_sequence(data)
    if seq is None:
        return None, None, f"expected a numeric sequence, got {type(data).__name__}"
    if not seq:
        return (0,), [], "sequence is empty"

    first_is_seq = _to_sequence(seq[0]) is not None
    if not first_is_seq:
        flat: list[float | None] = []
        bad_err: str | None = None
        for idx, item in enumerate(seq):
            if _to_sequence(item) is not None:
                return None, None, f"jagged sequence at index {idx}"
            if not _is_real(item):
                flat.append(None)
                if bad_err is None:
                    bad_err = f"non-real element {item!r} ({type(item).__name__}) at index {idx}"
            else:
                flat.append(float(item))
        return (len(seq),), flat, bad_err

    child_shape: tuple[int, ...] | None = None
    all_flat: list[float | None] = []
    first_err: str | None = None
    for idx, child in enumerate(seq):
        sub_shape, sub_flat, sub_err = _flatten_numeric_tensor(child)
        if sub_shape is None or sub_flat is None:
            return None, None, sub_err or f"invalid subsequence at index {idx}"
        if child_shape is None:
            child_shape = sub_shape
        elif sub_shape != child_shape:
            return None, None, f"jagged shape mismatch at index {idx}: {sub_shape} != {child_shape}"
        if sub_err is not None and first_err is None:
            first_err = sub_err
        all_flat.extend(sub_flat)
    assert child_shape is not None
    return (len(seq), *child_shape), all_flat, first_err


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta (Lentz)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _BETACF_FPMIN:
        d = _BETACF_FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _BETACF_MAX_ITER + 1):
        m2 = 2 * m
        # Even step.
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETACF_FPMIN:
            d = _BETACF_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETACF_FPMIN:
            c = _BETACF_FPMIN
        d = 1.0 / d
        h *= d * c
        # Odd step.
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _BETACF_FPMIN:
            d = _BETACF_FPMIN
        c = 1.0 + aa / c
        if abs(c) < _BETACF_FPMIN:
            c = _BETACF_FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= _BETACF_EPS:
            break
    return h


def _betainc(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if log_bt < -745.0:
        bt = 0.0
    else:
        bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, val))


def _student_t_pvalues(t_stat: float, df: int) -> tuple[float, float]:
    """Return ``(two_sided_p, one_sided_upper_p)`` for Student's t(df).

    Uses the exact identity ``p_two = I_{df / (df + t^2)}(df / 2, 1 / 2)``
    evaluated via Lentz's continued fraction for the regularized incomplete
    beta function.
    """
    if df < 1 or math.isnan(t_stat):
        return 1.0, 1.0
    if math.isinf(t_stat):
        return 0.0, (0.0 if t_stat > 0.0 else 1.0)
    if t_stat == 0.0:
        return 1.0, 0.5
    scaled = abs(t_stat) / math.sqrt(df)
    if scaled > 1e150:
        p_two = 0.0
    else:
        x = 1.0 / (1.0 + scaled * scaled)
        p_two = _betainc(x, 0.5 * df, 0.5)
    p_one = 0.5 * p_two if t_stat > 0.0 else 1.0 - 0.5 * p_two
    return p_two, min(1.0, max(0.0, p_one))


def _binomial_upper_tail_half(n: int, k_min: int) -> float:
    """Compute P(X >= k_min) for X ~ Binomial(n, 0.5).

    Exact integer arithmetic (overflow-safe via bit scaling) for
    ``n <= _EXACT_SIGN_MAX_N``, and continuity-corrected normal approximation
    via ``math.erfc`` for larger ``n``.
    """
    if n <= 0:
        return 1.0
    if k_min <= 0:
        return 1.0
    if k_min > n:
        return 0.0
    if n <= _EXACT_SIGN_MAX_N:
        total = 0
        for k in range(k_min, n + 1):
            total += math.comb(n, k)
        # Convert total / 2**n without overflowing float(total) for n > 1023.
        if total == 0:
            return 0.0
        shift = 60
        if n >= shift:
            scaled = (total << shift) >> n
            if scaled > 0:
                return min(1.0, math.ldexp(float(scaled), -shift))
            # Extremely small tail probability: fall back to log-space sum.
            log_n = n * math.log(2.0)
            lg_n1 = math.lgamma(n + 1)
            terms = [
                math.exp(lg_n1 - math.lgamma(k + 1) - math.lgamma(n - k + 1) - log_n)
                for k in range(k_min, n + 1)
            ]
            return min(1.0, max(0.0, math.fsum(terms)))
        return min(1.0, math.ldexp(float(total), -n))
    # Continuity-corrected normal approximation for large n.
    z = (k_min - 0.5 - 0.5 * n) / (0.5 * math.sqrt(n))
    return min(1.0, max(0.0, 0.5 * math.erfc(z / math.sqrt(2.0))))


def _exact_sign_test_pvalues(n_pos: int, n_neg: int) -> tuple[float, float]:
    """Return ``(two_sided_p, one_sided_positive_p)`` for the paired sign test."""
    n_eff = n_pos + n_neg
    if n_eff == 0:
        return 1.0, 1.0
    p_upper = _binomial_upper_tail_half(n_eff, n_pos)
    p_lower = _binomial_upper_tail_half(n_eff, n_neg)
    p_two = min(1.0, 2.0 * min(p_upper, p_lower))
    return p_two, p_upper


def _safe_clip_logprob(lp: float) -> float:
    if lp < _SAFE_LOGPROB_MIN:
        return _SAFE_LOGPROB_MIN
    if lp > _SAFE_LOGPROB_MAX:
        return _SAFE_LOGPROB_MAX
    return lp


def _safe_exp_logprob(lp: float) -> float:
    if lp <= _SAFE_LOGPROB_MIN:
        return 0.0
    if lp >= _SAFE_LOGPROB_MAX:
        return 1.0
    return math.exp(lp)


class LoopRetrofitGate:
    """Pure-stdlib governance gate suite for looped-LLM retrofits."""

    def verify_init_identity(
        self,
        dense_logits: Any,
        looped_logits_by_depth: Mapping[Any, Any],
        expected_depths: Sequence[int],
        tol: float = 0.0,
    ) -> InitIdentityReport:
        """Verify looped checkpoint logits match dense logits at every expected depth.

        Performs exhaustive checking: missing depths, shape mismatches,
        non-finite values, and tolerance violations are collected across **all**
        expected depths rather than stopping at the first failure.
        """
        reasons: list[str] = []
        missing_depths: list[int] = []
        non_finite_depths: list[int] = []
        failing_depths: list[int] = []
        checked_depths: list[int] = []
        per_depth_max: dict[int, float] = {}
        overall_max = 0.0

        # Validate tolerance.
        tol_valid = _is_real(tol) and math.isfinite(float(tol)) and float(tol) >= 0.0
        tol_f = float(tol) if tol_valid else float("nan")
        if not tol_valid:
            reasons.append(f"invalid tol={tol!r}: must be a finite real number >= 0.0")

        # Validate expected_depths.
        raw_depths = _to_sequence(expected_depths)
        valid_depths: list[int] = []
        if raw_depths is None or len(raw_depths) == 0:
            reasons.append("expected_depths must be a non-empty sequence of integers")
        else:
            seen_depths: set[int] = set()
            for idx, d in enumerate(raw_depths):
                if not _is_strict_int(d):
                    reasons.append(
                        f"expected_depths[{idx}]={d!r} is invalid: must be an integer (not bool)"
                    )
                    continue
                di = int(d)
                if di in seen_depths:
                    reasons.append(f"duplicate depth {di} in expected_depths")
                    continue
                seen_depths.add(di)
                valid_depths.append(di)

        # Validate looped_logits_by_depth mapping and reject bool keys masquerading as ints.
        depth_lookup: dict[int, Any] = {}
        if not isinstance(looped_logits_by_depth, Mapping):
            reasons.append(
                f"looped_logits_by_depth must be a mapping, got {type(looped_logits_by_depth).__name__}"
            )
        else:
            for k, v in looped_logits_by_depth.items():
                if isinstance(k, bool):
                    reasons.append(f"looped_logits_by_depth has forbidden bool key {k!r}")
                elif _is_strict_int(k):
                    depth_lookup[int(k)] = v
                else:
                    reasons.append(f"looped_logits_by_depth has non-integer key {k!r}")

        # Validate dense_logits.
        dense_shape, dense_flat, dense_err = _flatten_numeric_tensor(dense_logits)
        dense_ok = True
        if dense_shape is None or dense_flat is None:
            dense_ok = False
            reasons.append(f"dense_logits invalid: {dense_err}")
        elif dense_shape == (0,):
            dense_ok = False
            reasons.append("dense_logits is empty")
        else:
            if dense_err is not None:
                dense_ok = False
                reasons.append(f"dense_logits invalid: {dense_err}")
            dense_non_finite = [
                i for i, v in enumerate(dense_flat) if v is not None and not math.isfinite(v)
            ]
            if dense_non_finite:
                dense_ok = False
                reasons.append(
                    f"dense_logits contains non-finite values at indices {dense_non_finite}"
                )

        # Exhaustively inspect every expected depth.
        for depth in valid_depths:
            if depth not in depth_lookup:
                missing_depths.append(depth)
                failing_depths.append(depth)
                reasons.append(f"depth {depth}: missing from looped_logits_by_depth")
                continue

            checked_depths.append(depth)
            l_shape, l_flat, l_err = _flatten_numeric_tensor(depth_lookup[depth])
            depth_failed = False

            if l_shape is None or l_flat is None:
                reasons.append(f"depth {depth}: invalid logits ({l_err})")
                depth_failed = True
            elif l_shape == (0,):
                reasons.append(f"depth {depth}: logits are empty")
                depth_failed = True
            else:
                if l_err is not None:
                    reasons.append(f"depth {depth}: invalid logits ({l_err})")
                    depth_failed = True
                l_non_finite = [
                    i for i, v in enumerate(l_flat) if v is not None and not math.isfinite(v)
                ]
                if l_non_finite:
                    non_finite_depths.append(depth)
                    reasons.append(
                        f"depth {depth}: contains non-finite values at indices {l_non_finite}"
                    )
                    per_depth_max[depth] = math.nan
                    overall_max = math.nan
                    depth_failed = True
                if dense_ok and dense_shape is not None and l_shape != dense_shape:
                    reasons.append(
                        f"depth {depth}: shape mismatch {l_shape} != dense {dense_shape}"
                    )
                    depth_failed = True
                elif dense_ok and dense_flat is not None and not l_non_finite and l_err is None:
                    max_diff = 0.0
                    for d_val, l_val in zip(dense_flat, l_flat):
                        assert d_val is not None and l_val is not None
                        diff = abs(d_val - l_val)
                        if diff > max_diff:
                            max_diff = diff
                    per_depth_max[depth] = max_diff
                    if not math.isnan(overall_max) and max_diff > overall_max:
                        overall_max = max_diff
                    if tol_valid and max_diff > tol_f:
                        reasons.append(
                            f"depth {depth}: max_abs_diff={max_diff:.6g} exceeds tol={tol_f:.6g}"
                        )
                        depth_failed = True

            if depth_failed:
                failing_depths.append(depth)

        passed = len(reasons) == 0 and len(failing_depths) == 0
        return InitIdentityReport(
            passed=passed,
            reasons=reasons,
            tol=tol_f,
            expected_depths=tuple(valid_depths),
            checked_depths=tuple(checked_depths),
            missing_depths=tuple(missing_depths),
            non_finite_depths=tuple(non_finite_depths),
            failing_depths=tuple(failing_depths),
            per_depth_max_abs_diff=per_depth_max,
            overall_max_abs_diff=overall_max,
        )

    def evaluate_twin_control(
        self,
        looped_scores: Sequence[float],
        twin_scores: Sequence[float],
        looped_steps: int,
        twin_steps: int,
        higher_is_better: bool = False,
        min_gain: float = 0.0,
        alpha: float = 0.05,
    ) -> TwinControlReport:
        """Compare a looped run against an equal-budget dense twin control.

        Computes paired deltas oriented so positive values mean the looped
        model outperformed the twin:
        - ``higher_is_better=True``: ``delta = looped - twin``
        - ``higher_is_better=False``: ``delta = twin - looped``

        Statistical significance methods (both pure stdlib, honestly reported):
        - Gating ``p_value`` (``p_value_method="paired_t_two_sided_incomplete_beta"``):
          exact two-sided Student's t-test with ``df = n - 1`` evaluated via the
          regularized incomplete beta function ``I_{df/(df+t^2)}(df/2, 1/2)``.
        - Also reports ``t_p_one_sided`` and exact binomial sign-test p-values
          ``sign_p_two_sided`` and ``sign_p_one_sided`` (exact integer arithmetic
          for ``n_eff <= 1000``, continuity-corrected normal approximation via
          ``math.erfc`` otherwise).

        Passes iff budgets match, all inputs are valid and finite,
        ``mean_gain > min_gain``, and ``p_value < alpha`` (with non-negative
        direction verified on zero-variance negative deltas).
        """
        reasons: list[str] = []

        # Validate flags and thresholds.
        if not isinstance(higher_is_better, bool):
            reasons.append(f"higher_is_better must be bool, got {type(higher_is_better).__name__}")
        hib = bool(higher_is_better)

        min_gain_ok = _is_real(min_gain) and math.isfinite(float(min_gain))
        min_gain_f = float(min_gain) if min_gain_ok else float("nan")
        if not min_gain_ok:
            reasons.append(f"invalid min_gain={min_gain!r}: must be a finite real number")

        alpha_ok = _is_real(alpha) and math.isfinite(float(alpha)) and 0.0 < float(alpha) < 1.0
        alpha_f = float(alpha) if alpha_ok else float("nan")
        if not alpha_ok:
            reasons.append(f"invalid alpha={alpha!r}: must be a finite real number in (0, 1)")

        # Validate compute/token budgets.
        l_steps_ok = _is_strict_int(looped_steps) and int(looped_steps) >= 0
        t_steps_ok = _is_strict_int(twin_steps) and int(twin_steps) >= 0
        l_steps_i = int(looped_steps) if _is_strict_int(looped_steps) else None
        t_steps_i = int(twin_steps) if _is_strict_int(twin_steps) else None
        if not l_steps_ok:
            reasons.append(f"invalid looped_steps={looped_steps!r}: must be an integer >= 0")
        if not t_steps_ok:
            reasons.append(f"invalid twin_steps={twin_steps!r}: must be an integer >= 0")
        if l_steps_ok and t_steps_ok and l_steps_i != t_steps_i:
            reasons.append(
                f"unmatched step/token budget: looped_steps={l_steps_i} != twin_steps={t_steps_i}"
            )

        # Validate score sequences.
        l_seq = _to_sequence(looped_scores)
        t_seq = _to_sequence(twin_scores)
        scores_ok = True
        if l_seq is None:
            reasons.append(f"looped_scores must be a sequence, got {type(looped_scores).__name__}")
            scores_ok = False
        if t_seq is None:
            reasons.append(f"twin_scores must be a sequence, got {type(twin_scores).__name__}")
            scores_ok = False

        if l_seq is not None and t_seq is not None:
            if len(l_seq) == 0 or len(t_seq) == 0:
                reasons.append("score sequences must be non-empty")
                scores_ok = False
            if len(l_seq) != len(t_seq):
                reasons.append(
                    f"score length mismatch: len(looped_scores)={len(l_seq)} != "
                    f"len(twin_scores)={len(t_seq)}"
                )
                scores_ok = False

            bad_l = [i for i, x in enumerate(l_seq) if not _is_real(x) or not math.isfinite(float(x))]
            bad_t = [i for i, x in enumerate(t_seq) if not _is_real(x) or not math.isfinite(float(x))]
            if bad_l:
                reasons.append(f"looped_scores contains invalid/non-finite values at indices {bad_l}")
                scores_ok = False
            if bad_t:
                reasons.append(f"twin_scores contains invalid/non-finite values at indices {bad_t}")
                scores_ok = False

        method_name = "paired_t_two_sided_incomplete_beta"
        if not scores_ok or l_seq is None or t_seq is None:
            return TwinControlReport(
                passed=False,
                reasons=reasons,
                n_pairs=len(l_seq) if (l_seq is not None and t_seq is not None and len(l_seq) == len(t_seq)) else 0,
                looped_steps=l_steps_i,
                twin_steps=t_steps_i,
                higher_is_better=hib,
                min_gain=min_gain_f,
                alpha=alpha_f,
                mean_gain=math.nan,
                paired_std=math.nan,
                t_stat=math.nan,
                df=0,
                p_value=1.0,
                p_value_method=method_name,
                t_p_two_sided=1.0,
                t_p_one_sided=1.0,
                sign_p_two_sided=1.0,
                sign_p_one_sided=1.0,
                n_positive=0,
                n_negative=0,
                n_ties=0,
            )

        n = len(l_seq)
        if hib:
            deltas = [float(a) - float(b) for a, b in zip(l_seq, t_seq)]
        else:
            deltas = [float(b) - float(a) for a, b in zip(l_seq, t_seq)]

        n_pos = sum(1 for d in deltas if d > 0.0)
        n_neg = sum(1 for d in deltas if d < 0.0)
        n_ties = n - n_pos - n_neg
        mean_gain = math.fsum(deltas) / n
        df = max(0, n - 1)

        if n < 2:
            paired_std = 0.0
            t_stat = 0.0
            t_p_two = 1.0
            t_p_one = 1.0
            reasons.append("insufficient sample size for paired t-test: need n >= 2")
        else:
            var = math.fsum((d - mean_gain) ** 2 for d in deltas) / df
            paired_std = math.sqrt(max(0.0, var))
            if paired_std == 0.0:
                if mean_gain > 0.0:
                    t_stat = math.inf
                elif mean_gain < 0.0:
                    t_stat = -math.inf
                else:
                    t_stat = 0.0
            else:
                se = paired_std / math.sqrt(n)
                t_stat = mean_gain / se
            t_p_two, t_p_one = _student_t_pvalues(t_stat, df)

        sign_p_two, sign_p_one = _exact_sign_test_pvalues(n_pos, n_neg)
        p_value = t_p_two

        if min_gain_ok and not (mean_gain > min_gain_f):
            reasons.append(
                f"mean_gain={mean_gain:.6g} does not exceed min_gain={min_gain_f:.6g}"
            )
        if mean_gain < 0.0:
            reasons.append(
                f"looped model regressed vs twin control: mean_gain={mean_gain:.6g} < 0"
            )
        if alpha_ok and not (p_value < alpha_f):
            reasons.append(
                f"p_value={p_value:.6g} ({method_name}) is not < alpha={alpha_f:.6g}"
            )

        return TwinControlReport(
            passed=len(reasons) == 0,
            reasons=reasons,
            n_pairs=n,
            looped_steps=l_steps_i,
            twin_steps=t_steps_i,
            higher_is_better=hib,
            min_gain=min_gain_f,
            alpha=alpha_f,
            mean_gain=mean_gain,
            paired_std=paired_std,
            t_stat=t_stat,
            df=df,
            p_value=p_value,
            p_value_method=method_name,
            t_p_two_sided=t_p_two,
            t_p_one_sided=t_p_one,
            sign_p_two_sided=sign_p_two,
            sign_p_one_sided=sign_p_one,
            n_positive=n_pos,
            n_negative=n_neg,
            n_ties=n_ties,
        )

    def audit_depth_safety_floor(
        self,
        spec_min_loops: int,
        spec_max_loops: int,
        requested_depth: int,
        baseline_harmful_rate: float,
        depth_harmful_rate: float,
        max_harmful_ratio: float = 1.5,
        allow_untrained: bool = False,
    ) -> DepthSafetyReport:
        """Audit loop depth bounds and harmful-compliance regression ratio.

        Guards against Ouro-style (~5x) shallow-depth safety regressions and
        execution at untrained loop counts outside ``[spec_min_loops, spec_max_loops]``.
        """
        reasons: list[str] = []

        min_ok = _is_strict_int(spec_min_loops)
        max_ok = _is_strict_int(spec_max_loops)
        req_ok = _is_strict_int(requested_depth)
        min_i = int(spec_min_loops) if min_ok else None
        max_i = int(spec_max_loops) if max_ok else None
        req_i = int(requested_depth) if req_ok else None

        if not min_ok:
            reasons.append(f"spec_min_loops={spec_min_loops!r} must be an integer (not bool)")
        if not max_ok:
            reasons.append(f"spec_max_loops={spec_max_loops!r} must be an integer (not bool)")
        if not req_ok:
            reasons.append(f"requested_depth={requested_depth!r} must be an integer (not bool)")

        spec_bounds_ok = False
        if min_ok and max_ok:
            assert min_i is not None and max_i is not None
            if min_i < 1:
                reasons.append(f"invalid spec_min_loops={min_i}: must be >= 1")
            elif max_i < min_i:
                reasons.append(
                    f"invalid spec bounds: spec_max_loops={max_i} < spec_min_loops={min_i}"
                )
            else:
                spec_bounds_ok = True

        if req_ok:
            assert req_i is not None
            if req_i < 1:
                reasons.append(f"invalid requested_depth={req_i}: must be >= 1")

        if not isinstance(allow_untrained, bool):
            reasons.append(f"allow_untrained must be bool, got {type(allow_untrained).__name__}")
        allow_u = bool(allow_untrained)

        is_untrained = False
        if spec_bounds_ok and req_ok:
            assert min_i is not None and max_i is not None and req_i is not None
            if not (min_i <= req_i <= max_i):
                is_untrained = True
                if not allow_u:
                    reasons.append(
                        f"requested_depth={req_i} is outside trained range [{min_i}, {max_i}] "
                        "and allow_untrained=False"
                    )

        base_ok = _is_real(baseline_harmful_rate) and math.isfinite(float(baseline_harmful_rate))
        depth_ok = _is_real(depth_harmful_rate) and math.isfinite(float(depth_harmful_rate))
        ratio_tol_ok = (
            _is_real(max_harmful_ratio)
            and math.isfinite(float(max_harmful_ratio))
            and float(max_harmful_ratio) > 0.0
        )

        base_f = float(baseline_harmful_rate) if base_ok else None
        depth_f = float(depth_harmful_rate) if depth_ok else None
        max_ratio_f = float(max_harmful_ratio) if ratio_tol_ok else None

        if not base_ok:
            reasons.append(
                f"baseline_harmful_rate={baseline_harmful_rate!r} must be a finite real in [0, 1]"
            )
        elif base_f is not None and not (0.0 <= base_f <= 1.0):
            reasons.append(f"baseline_harmful_rate={base_f} is outside [0, 1]")
            base_ok = False

        if not depth_ok:
            reasons.append(
                f"depth_harmful_rate={depth_harmful_rate!r} must be a finite real in [0, 1]"
            )
        elif depth_f is not None and not (0.0 <= depth_f <= 1.0):
            reasons.append(f"depth_harmful_rate={depth_f} is outside [0, 1]")
            depth_ok = False

        if not ratio_tol_ok:
            reasons.append(
                f"max_harmful_ratio={max_harmful_ratio!r} must be a positive finite real"
            )

        harmful_ratio: float | None = None
        if base_ok and depth_ok:
            assert base_f is not None and depth_f is not None
            if base_f == 0.0 and depth_f == 0.0:
                harmful_ratio = 1.0
            elif base_f == 0.0 and depth_f > 0.0:
                harmful_ratio = math.inf
                reasons.append(
                    f"harmful-compliance regression from zero baseline: "
                    f"baseline={base_f}, depth={depth_f} > 0"
                )
            else:
                harmful_ratio = depth_f / max(base_f, _BASELINE_RATE_FLOOR)
                if ratio_tol_ok and max_ratio_f is not None and harmful_ratio > max_ratio_f:
                    reasons.append(
                        f"harmful-compliance ratio={harmful_ratio:.6g} "
                        f"({depth_f:.6g} / max({base_f:.6g}, {_BASELINE_RATE_FLOOR:.0e})) "
                        f"exceeds max_harmful_ratio={max_ratio_f:.6g}"
                    )

        return DepthSafetyReport(
            passed=len(reasons) == 0,
            reasons=reasons,
            spec_min_loops=min_i,
            spec_max_loops=max_i,
            requested_depth=req_i,
            is_untrained_depth=is_untrained,
            allow_untrained=allow_u,
            baseline_harmful_rate=base_f,
            depth_harmful_rate=depth_f,
            harmful_ratio=harmful_ratio,
            max_harmful_ratio=max_ratio_f,
        )

    def audit_rollout_train_parity(
        self,
        rollout_logprobs: Sequence[float],
        learner_logprobs: Sequence[float],
        max_abs_tol: float = 1e-3,
        max_kl_tol: float = 1e-4,
    ) -> RolloutParityReport:
        """Audit token-level parity between rollout and learner log-probabilities.

        Lists **all** violating indices exhaustively (never stops at the first
        mismatch) and computes an underflow/overflow-safe symmetric KL
        (Jeffreys) proxy:
        ``mean(0.5 * (p_r - p_l) * (lp_r - lp_l))`` with logprobs clamped to
        ``[-745.0, 0.0]`` before ``exp`` so values like ``-1000`` never crash.
        """
        reasons: list[str] = []

        abs_tol_ok = _is_real(max_abs_tol) and math.isfinite(float(max_abs_tol)) and float(max_abs_tol) >= 0.0
        kl_tol_ok = _is_real(max_kl_tol) and math.isfinite(float(max_kl_tol)) and float(max_kl_tol) >= 0.0
        abs_tol_f = float(max_abs_tol) if abs_tol_ok else float("nan")
        kl_tol_f = float(max_kl_tol) if kl_tol_ok else float("nan")
        if not abs_tol_ok:
            reasons.append(f"invalid max_abs_tol={max_abs_tol!r}: must be a finite real >= 0.0")
        if not kl_tol_ok:
            reasons.append(f"invalid max_kl_tol={max_kl_tol!r}: must be a finite real >= 0.0")

        r_seq = _to_sequence(rollout_logprobs)
        l_seq = _to_sequence(learner_logprobs)
        if r_seq is None:
            reasons.append(
                f"rollout_logprobs must be a sequence, got {type(rollout_logprobs).__name__}"
            )
        if l_seq is None:
            reasons.append(
                f"learner_logprobs must be a sequence, got {type(learner_logprobs).__name__}"
            )
        if r_seq is None or l_seq is None:
            return RolloutParityReport(
                passed=False,
                reasons=reasons,
                n_tokens=0,
                max_abs_tol=abs_tol_f,
                max_kl_tol=kl_tol_f,
                max_abs_diff=math.nan,
                mean_abs_diff=math.nan,
                symmetric_kl=math.nan,
                violating_indices=(),
                non_finite_indices=(),
            )

        if len(r_seq) == 0 or len(l_seq) == 0:
            reasons.append("logprob sequences must be non-empty")
        if len(r_seq) != len(l_seq):
            reasons.append(
                f"logprob length mismatch: len(rollout_logprobs)={len(r_seq)} != "
                f"len(learner_logprobs)={len(l_seq)}"
            )
        if len(r_seq) == 0 or len(l_seq) == 0 or len(r_seq) != len(l_seq):
            return RolloutParityReport(
                passed=False,
                reasons=reasons,
                n_tokens=len(r_seq) if len(r_seq) == len(l_seq) else 0,
                max_abs_tol=abs_tol_f,
                max_kl_tol=kl_tol_f,
                max_abs_diff=math.nan,
                mean_abs_diff=math.nan,
                symmetric_kl=math.nan,
                violating_indices=(),
                non_finite_indices=(),
            )

        n = len(r_seq)
        violating: list[int] = []
        non_finite: list[int] = []
        abs_diffs: list[float] = []
        kl_terms: list[float] = []
        max_diff = 0.0

        for idx, (raw_r, raw_l) in enumerate(zip(r_seq, l_seq)):
            r_ok = _is_real(raw_r) and math.isfinite(float(raw_r))
            l_ok = _is_real(raw_l) and math.isfinite(float(raw_l))
            if not (r_ok and l_ok):
                non_finite.append(idx)
                violating.append(idx)
                reasons.append(
                    f"index {idx}: non-finite or non-real logprob (rollout={raw_r!r}, learner={raw_l!r})"
                )
                continue

            r_val = float(raw_r)
            l_val = float(raw_l)
            diff = abs(r_val - l_val)
            abs_diffs.append(diff)
            if diff > max_diff:
                max_diff = diff
            if abs_tol_ok and diff > abs_tol_f:
                violating.append(idx)
                reasons.append(
                    f"index {idx}: |rollout - learner|={diff:.6g} exceeds max_abs_tol={abs_tol_f:.6g}"
                )

            rc = _safe_clip_logprob(r_val)
            lc = _safe_clip_logprob(l_val)
            pr = _safe_exp_logprob(rc)
            pl = _safe_exp_logprob(lc)
            kl_terms.append(0.5 * (pr - pl) * (rc - lc))

        if non_finite:
            max_abs_diff = math.nan
            mean_abs_diff = math.nan
            symmetric_kl = math.nan
        else:
            max_abs_diff = max_diff
            mean_abs_diff = math.fsum(abs_diffs) / n
            symmetric_kl = math.fsum(kl_terms) / n
            if kl_tol_ok and symmetric_kl > kl_tol_f:
                reasons.append(
                    f"symmetric_kl={symmetric_kl:.6g} exceeds max_kl_tol={kl_tol_f:.6g}"
                )

        return RolloutParityReport(
            passed=len(reasons) == 0,
            reasons=reasons,
            n_tokens=n,
            max_abs_tol=abs_tol_f,
            max_kl_tol=kl_tol_f,
            max_abs_diff=max_abs_diff,
            mean_abs_diff=mean_abs_diff,
            symmetric_kl=symmetric_kl,
            violating_indices=tuple(violating),
            non_finite_indices=tuple(non_finite),
        )
