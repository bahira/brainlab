"""Certified speculative-decoding drafter acceptance gate.

Extends ``gate.py``'s exact-integer worst-case pairwise certificate and paired
bootstrap interval to drafter acceptance-length evaluation and DFlash2-style
checkpoint selection (select by certified quantized acceptance, not BF16
validation loss).
"""

from __future__ import annotations

import argparse
import math
import numbers
import random
import sys
from collections.abc import Sequence
from typing import Any

try:
    from gate import bootstrap_pairwise, certify_pairwise

    GATE_BACKEND = "gate"
except ModuleNotFoundError as exc:
    # Only fall back when optional runtime dependencies of gate.py are absent;
    # re-raise anything else so broken imports are never masked.
    if (exc.name or "").split(".")[0] not in {"numpy", "omega_inference"}:
        raise
    GATE_BACKEND = "stdlib-fallback"

    def _validate_margins_fallback(margins_int: int | Sequence[int], n: int) -> list[int]:
        if isinstance(margins_int, numbers.Integral) and not isinstance(margins_int, bool):
            val = int(margins_int)
            if val < 0:
                raise ValueError("margins_int must be one non-negative int or one per prompt")
            return [val] * n
        if isinstance(margins_int, (str, bytes, dict)):
            raise ValueError("margins_int must be one non-negative int or one per prompt")
        try:
            items = list(margins_int)
        except TypeError as err:
            raise ValueError("margins_int must be one non-negative int or one per prompt") from err
        if len(items) != n:
            raise ValueError("margins_int must be one non-negative int or one per prompt")
        out: list[int] = []
        for x in items:
            if not isinstance(x, numbers.Integral) or isinstance(x, bool) or int(x) < 0:
                raise ValueError("margins_int must be one non-negative int or one per prompt")
            out.append(int(x))
        return out

    def certify_pairwise(scores_a: Sequence[int], scores_b: Sequence[int], margins_int: int | Sequence[int]) -> str:
        """Exact worst-case pairwise certificate equivalent to gate.certify_pairwise.

        Over the admissible box d_i in [(a_i - b_i) - m_i, (a_i - b_i) + m_i]:
        - A>B iff sum(d_i - m_i) >= 1 (strict margin required, matching gate.py).
        - B>A iff sum(d_i + m_i) <= -1.
        - UNCERTIFIED otherwise.
        """
        if len(scores_a) != len(scores_b):
            raise ValueError("paired scores must have equal length")
        n = len(scores_a)
        if n == 0:
            return "UNCERTIFIED"
        m = _validate_margins_fallback(margins_int, n)
        min_sum = 0
        max_sum = 0
        for a, b, u in zip(scores_a, scores_b, m):
            d = int(a) - int(b)
            min_sum += d - u
            max_sum += d + u
        if min_sum >= 1:
            return "A>B"
        if max_sum <= -1:
            return "B>A"
        return "UNCERTIFIED"

    def _percentile_linear(sorted_vals: list[float], pct: float) -> float:
        pos = (pct / 100.0) * (len(sorted_vals) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return sorted_vals[lo]
        frac = pos - lo
        return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])

    def bootstrap_pairwise(
        scores_a: Sequence[int],
        scores_b: Sequence[int],
        n: int = 2000,
        seed: int = 0,
    ) -> tuple[float, float]:
        """95% paired bootstrap percentile interval for the mean difference A - B."""
        if len(scores_a) != len(scores_b) or len(scores_a) == 0:
            raise ValueError("paired scores must be non-empty and equal length")
        if not isinstance(n, numbers.Integral) or isinstance(n, bool) or int(n) < 1:
            raise ValueError("n must be a positive integer")
        diff = [int(a) - int(b) for a, b in zip(scores_a, scores_b)]
        k = len(diff)
        n_resamples = int(n)
        rng = random.Random(int(seed))
        means: list[float] = []
        for _ in range(n_resamples):
            total = 0
            for _ in range(k):
                total += diff[rng.randrange(k)]
            means.append(total / k)
        means.sort()
        return float(_percentile_linear(means, 2.5)), float(_percentile_linear(means, 97.5))


def _validate_counts(seq: Any, label: str) -> list[int]:
    if isinstance(seq, (str, bytes, dict)):
        raise ValueError(f"{label} must be a sequence of non-negative integers")
    try:
        raw = list(seq)
    except TypeError as err:
        raise ValueError(f"{label} must be a sequence of non-negative integers") from err
    if len(raw) == 0:
        raise ValueError(f"{label} must be non-empty")
    out: list[int] = []
    for i, x in enumerate(raw):
        if not isinstance(x, numbers.Integral) or isinstance(x, bool):
            raise ValueError(f"{label}[{i}] must be an integer, got {type(x).__name__}")
        val = int(x)
        if val < 0:
            raise ValueError(f"{label}[{i}] must be non-negative, got {val}")
        out.append(val)
    return out


def _normalize_margin(margin_int: int | Sequence[int], n: int) -> int | list[int]:
    if isinstance(margin_int, numbers.Integral) and not isinstance(margin_int, bool):
        val = int(margin_int)
        if val < 0:
            raise ValueError("margin_int must be non-negative")
        return val
    if isinstance(margin_int, (str, bytes, dict)):
        raise ValueError("margin_int must be a non-negative int or length-n sequence of non-negative ints")
    try:
        items = list(margin_int)
    except TypeError as err:
        raise ValueError(
            "margin_int must be a non-negative int or length-n sequence of non-negative ints"
        ) from err
    if len(items) != n:
        raise ValueError(f"margin_int length {len(items)} does not match sequence length {n}")
    out: list[int] = []
    for i, x in enumerate(items):
        if not isinstance(x, numbers.Integral) or isinstance(x, bool) or int(x) < 0:
            raise ValueError(f"margin_int[{i}] must be a non-negative integer")
        out.append(int(x))
    return out


def _validate_positive_float(val: Any, label: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float, numbers.Real)):
        raise ValueError(f"{label} must be a positive finite number")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{label} must be a positive finite number, got {f}")
    return f


def _validate_optional_float(val: Any, label: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float, numbers.Real)):
        raise ValueError(f"{label} must be a finite number")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be a finite number, got {f}")
    return f


def _validate_n_boot(n_boot: Any) -> int:
    if not isinstance(n_boot, numbers.Integral) or isinstance(n_boot, bool) or int(n_boot) < 1:
        raise ValueError("n_boot must be a positive integer")
    return int(n_boot)


def evaluate_drafter_acceptance(
    accepted_a: Sequence[int],
    accepted_b: Sequence[int],
    margin_int: int | Sequence[int] = 0,
    pass_ms_a: float | None = None,
    pass_ms_b: float | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two drafters on paired integer accepted-tokens-per-pass counts.

    Uses ``gate.certify_pairwise`` for the exact worst-case verdict and
    ``gate.bootstrap_pairwise`` for the 95% paired bootstrap CI of A - B.
    When ``pass_ms_a`` and/or ``pass_ms_b`` are supplied (> 0), also reports
    effective throughput (tokens/sec) and their ratio.
    """
    a = _validate_counts(accepted_a, "accepted_a")
    b = _validate_counts(accepted_b, "accepted_b")
    if len(a) != len(b):
        raise ValueError(f"paired sequences must have equal length ({len(a)} != {len(b)})")
    margin = _normalize_margin(margin_int, len(a))
    ms_a = _validate_positive_float(pass_ms_a, "pass_ms_a")
    ms_b = _validate_positive_float(pass_ms_b, "pass_ms_b")
    n_boot_int = _validate_n_boot(n_boot)

    verdict = certify_pairwise(a, b, margin)
    ci_lo, ci_hi = bootstrap_pairwise(a, b, n=n_boot_int, seed=seed)

    n = len(a)
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    mean_diff = mean_a - mean_b

    tok_s_a = mean_a / (ms_a / 1000.0) if ms_a is not None else None
    tok_s_b = mean_b / (ms_b / 1000.0) if ms_b is not None else None
    throughput_ratio: float | None
    if tok_s_a is not None and tok_s_b is not None and tok_s_b > 0.0:
        throughput_ratio = tok_s_a / tok_s_b
    else:
        throughput_ratio = None

    return {
        "verdict": verdict,
        "n_passes": n,
        "margin_int": margin,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "n_boot": n_boot_int,
        "seed": int(seed),
        "pass_ms_a": ms_a,
        "pass_ms_b": ms_b,
        "tok_s_a": tok_s_a,
        "tok_s_b": tok_s_b,
        "throughput_ratio": throughput_ratio,
        "backend": GATE_BACKEND,
    }


def select_best_drafter_checkpoint(
    checkpoints: Sequence[dict[str, Any]],
    margin_int: int | Sequence[int] = 0,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Select the best drafter checkpoint using Liquid AI's DFlash2 rule.

    Ranks checkpoints by certified pairwise dominance over quantized
    accepted-tokens-per-pass counts (tie-breaking on highest mean quantized
    acceptance, then lowest ``bf16_val_loss`` when provided, then name).
    Flags ``diverged_from_val_loss`` when the selected checkpoint differs from
    the checkpoint with the lowest BF16 validation loss.
    """
    if isinstance(checkpoints, (str, bytes, dict)):
        raise ValueError("checkpoints must be a non-empty sequence of dicts")
    try:
        items = list(checkpoints)
    except TypeError as err:
        raise ValueError("checkpoints must be a non-empty sequence of dicts") from err
    if len(items) == 0:
        raise ValueError("checkpoints must be non-empty")

    n_boot_int = _validate_n_boot(n_boot)
    records: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    n_passes: int | None = None

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"checkpoints[{idx}] must be a dict")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"checkpoints[{idx}]['name'] must be a non-empty string")
        if name in records:
            raise ValueError(f"duplicate checkpoint name: {name!r}")
        if "accepted_quantized" not in item:
            raise ValueError(f"checkpoints[{idx}] missing 'accepted_quantized'")
        counts = _validate_counts(item["accepted_quantized"], f"checkpoints[{idx}]['accepted_quantized']")
        if n_passes is None:
            n_passes = len(counts)
        elif len(counts) != n_passes:
            raise ValueError(
                f"checkpoint {name!r} has {len(counts)} passes, expected {n_passes}"
            )
        val_loss = _validate_optional_float(item.get("bf16_val_loss"), f"{name}.bf16_val_loss")
        pass_ms = _validate_positive_float(item.get("pass_ms"), f"{name}.pass_ms")
        epoch_raw = item.get("epoch")
        if epoch_raw is not None:
            if not isinstance(epoch_raw, numbers.Integral) or isinstance(epoch_raw, bool):
                raise ValueError(f"{name}.epoch must be an integer")
            epoch: int | None = int(epoch_raw)
        else:
            epoch = None

        mean_acc = sum(counts) / len(counts)
        tok_s = mean_acc / (pass_ms / 1000.0) if pass_ms is not None else None
        records[name] = {
            "name": name,
            "epoch": epoch,
            "counts": counts,
            "mean_accepted": mean_acc,
            "bf16_val_loss": val_loss,
            "pass_ms": pass_ms,
            "tok_s": tok_s,
        }
        order.append(name)

    assert n_passes is not None
    margin = _normalize_margin(margin_int, n_passes)

    wins: dict[str, int] = {name: 0 for name in order}
    matrix: dict[tuple[str, str], str] = {}
    pairwise_ci: dict[tuple[str, str], tuple[float, float]] = {}

    for name in order:
        matrix[(name, name)] = "SELF"

    pair_idx = 0
    for i in range(len(order)):
        name_a = order[i]
        counts_a = records[name_a]["counts"]
        for j in range(i + 1, len(order)):
            name_b = order[j]
            counts_b = records[name_b]["counts"]
            verdict = certify_pairwise(counts_a, counts_b, margin)
            lo, hi = bootstrap_pairwise(counts_a, counts_b, n=n_boot_int, seed=int(seed) + pair_idx)
            pair_idx += 1

            pairwise_ci[(name_a, name_b)] = (float(lo), float(hi))
            pairwise_ci[(name_b, name_a)] = (-float(hi), -float(lo))

            if verdict == "A>B":
                matrix[(name_a, name_b)] = "A>B"
                matrix[(name_b, name_a)] = "B>A"
                wins[name_a] += 1
            elif verdict == "B>A":
                matrix[(name_a, name_b)] = "B>A"
                matrix[(name_b, name_a)] = "A>B"
                wins[name_b] += 1
            else:
                matrix[(name_a, name_b)] = "UNCERTIFIED"
                matrix[(name_b, name_a)] = "UNCERTIFIED"

    ranked_names = sorted(
        order,
        key=lambda name: (
            -wins[name],
            -records[name]["mean_accepted"],
            records[name]["bf16_val_loss"] if records[name]["bf16_val_loss"] is not None else math.inf,
            name,
        ),
    )

    ranking = [
        {
            "name": name,
            "epoch": records[name]["epoch"],
            "dominance_wins": wins[name],
            "mean_accepted": records[name]["mean_accepted"],
            "bf16_val_loss": records[name]["bf16_val_loss"],
            "pass_ms": records[name]["pass_ms"],
            "tok_s": records[name]["tok_s"],
        }
        for name in ranked_names
    ]

    selected = ranked_names[0]
    with_loss = [name for name in order if records[name]["bf16_val_loss"] is not None]
    if with_loss:
        val_loss_best: str | None = min(
            with_loss,
            key=lambda name: (records[name]["bf16_val_loss"], -records[name]["mean_accepted"], name),
        )
        diverged = val_loss_best != selected
    else:
        val_loss_best = None
        diverged = False

    return {
        "selected": selected,
        "val_loss_best": val_loss_best,
        "diverged_from_val_loss": diverged,
        "margin_int": margin,
        "ranking": ranking,
        "dominance_wins": wins,
        "pairwise": matrix,
        "pairwise_ci": pairwise_ci,
        "n_boot": n_boot_int,
        "seed": int(seed),
        "backend": GATE_BACKEND,
    }


def _demo() -> None:
    """Illustrate the DFlash2 epoch-13 vs epoch-15 divergence on synthetic data."""
    print(f"acceptance_gate demo [synthetic data] (backend={GATE_BACKEND})")
    checkpoints = [
        {
            "name": "epoch-11",
            "epoch": 11,
            "bf16_val_loss": 1.48,
            "pass_ms": 12.0,
            "accepted_quantized": [2, 3, 2, 2, 3, 2, 2, 3, 2, 2, 3, 2],
        },
        {
            "name": "epoch-13",
            "epoch": 13,
            "bf16_val_loss": 1.41,
            "pass_ms": 12.0,
            "accepted_quantized": [5, 5, 4, 5, 6, 5, 4, 5, 5, 6, 5, 5],
        },
        {
            "name": "epoch-15",
            "epoch": 15,
            "bf16_val_loss": 1.36,
            "pass_ms": 12.0,
            "accepted_quantized": [3, 4, 3, 3, 4, 3, 3, 4, 3, 3, 4, 3],
        },
    ]
    res = select_best_drafter_checkpoint(checkpoints, margin_int=0, n_boot=2000, seed=0)
    print(f"selected={res['selected']} val_loss_best={res['val_loss_best']} diverged={res['diverged_from_val_loss']}")
    for row in res["ranking"]:
        tok_s = f"{row['tok_s']:.1f}" if row["tok_s"] is not None else "n/a"
        print(
            f"  {row['name']:10s} wins={row['dominance_wins']} "
            f"mean_acc={row['mean_accepted']:.2f} bf16_loss={row['bf16_val_loss']:.2f} tok/s={tok_s}"
        )
    pair = ("epoch-13", "epoch-15")
    lo, hi = res["pairwise_ci"][pair]
    print(f"  cert({pair[0]} vs {pair[1]})={res['pairwise'][pair]} bootstrap_95%=[{lo:+.3f}, {hi:+.3f}]")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run the synthetic DFlash2 divergence demo")
    args = parser.parse_args(argv)
    if not args.demo:
        parser.print_help()
        return 2
    _demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
