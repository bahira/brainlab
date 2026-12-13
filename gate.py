"""Certified pairwise eval gate: decide A vs B on paired prompts without
turning a noisy mean into a conclusion.

margins_int are per-prompt non-negative integer uncertainty half-widths
(a single int is broadcast): each observed difference d_i is only trusted
inside [d_i - m_i, d_i + m_i]. Certification is worst-case over that box,
so it can only fire when the sign of the total is certain for every
admissible difference vector. The bootstrap is the honest fallback.
"""

import argparse
import sys

import numpy as np

from omega_inference.core import AffineModel


def _margins(margins_int, n):
    if isinstance(margins_int, (int, np.integer)):
        margins_int = [int(margins_int)] * n
    m = [int(x) for x in margins_int]
    if len(m) != n or any(x < 0 for x in m):
        raise ValueError("margins_int must be one non-negative int or one per prompt")
    return m


def certify_pairwise(scores_a, scores_b, margins_int):
    """Return 'A>B', 'B>A' or 'UNCERTIFIED' as an exact worst-case certificate."""
    if len(scores_a) != len(scores_b):
        raise ValueError("paired scores must have equal length")
    n = len(scores_a)
    if n == 0:
        return "UNCERTIFIED"
    diff = [int(a) - int(b) for a, b in zip(scores_a, scores_b)]
    m = _margins(margins_int, n)
    lower = [d - u for d, u in zip(diff, m)]
    upper = [d + u for d, u in zip(diff, m)]
    # candidate A totals the differences, candidate B stays at 0
    model = AffineModel(
        weights=((1,) * n, (0,) * n),
        bias=(0, 0),
        lower=lower,
        upper=upper,
    )
    cert = model.certify({})
    if cert is None:
        return "UNCERTIFIED"
    if cert.winner == 0:
        # the tie rule favors A, so demand a strict margin for A>B
        return "A>B" if model.margins(0, {})[1] >= 1 else "UNCERTIFIED"
    # for B the certificate already requires a strict margin
    return "B>A"


def bootstrap_pairwise(scores_a, scores_b, n=2000, seed=0):
    """95% paired bootstrap interval for the mean difference A - B."""
    a = np.asarray(scores_a, dtype=np.int64)
    b = np.asarray(scores_b, dtype=np.int64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired scores must be non-empty and equal length")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _demo():
    rng = np.random.default_rng(42)
    n = 200
    margin = 2  # integer scores are trusted to +-2 per prompt
    base = rng.integers(0, 10, size=n)
    regimes = {
        "clear A win": base + 5 + rng.integers(-1, 2, size=n),
        "clear B win": base - 5 + rng.integers(-1, 2, size=n),
        "pure noise": base + rng.integers(-1, 2, size=n),
    }
    verdicts = {}
    for name, a in regimes.items():
        b = base
        verdict = certify_pairwise(a, b, margin)
        lo, hi = bootstrap_pairwise(a, b)
        verdicts[name] = verdict
        print(f"{name:14s} certificate={verdict:12s} bootstrap 95% mean(A-B) = [{lo:+.3f}, {hi:+.3f}]")
    assert verdicts["pure noise"] == "UNCERTIFIED", "noise must never be certified"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run the three-regime demo")
    args = parser.parse_args(argv)
    if not args.demo:
        parser.print_help()
        return 2
    _demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
