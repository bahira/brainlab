"""Calibrate the certified pairwise gate against the paired bootstrap.

For each (score family, n, true effect) cell we simulate `trials` paired
scenarios, ask both the certificate (gate.certify_pairwise) and the 95% paired
bootstrap (gate.bootstrap_pairwise) for a verdict, and score each against the
known truth (the population mean difference A - B).

Two families:
  binary  -- paired 0/1 outcomes from a shared latent, margin 0 (exact scores)
  integer -- paired integer scores, margin 1 (one unit of score uncertainty)

Reported per (family, n):
  cert_coverage   P(verdict correct | certificate fires)
  cert_abstention fraction of trials left UNCERTIFIED
  boot_fp         P(bootstrap excludes 0 | true effect is 0)
  boot_coverage   P(true effect inside the 95% bootstrap interval)

Run: python calib_gate.py [--trials N] [--no-record]
"""

import argparse

import numpy as np

from artifacts import record
from gate import bootstrap_pairwise, certify_pairwise

N_VALUES = (8, 20, 50, 200)
EFFECTS = {
    "binary": (0.0, 0.15, 0.30, 0.45),
    "integer": (0, 1, 2, 4),
}
# The certificate solves an LP per trial (~0.06 s at n=200), so 200 trials per
# cell (~11 min on this 2-core box) is the light default; raise with --trials.
TRIALS = 200
BOOT_RESAMPLES = 400
SEED = 0


def _simulate(family, n, effect, rng):
    """Return (a, b, margin, truth) for one paired scenario."""
    if family == "binary":
        p_b = 0.5
        p_a = min(1.0, p_b + effect)
        u = rng.random(n)
        b = (u < p_b).astype(np.int64)
        a = (u < p_a).astype(np.int64)
        return a, b, 0, float(p_a - p_b)
    # integer scores 0..10 plus an integer effect and uniform noise in [-2, 2]
    base = rng.integers(0, 11, n)
    b = base
    a = base + int(effect) + rng.integers(-2, 3, n)
    return a, b, 1, float(effect)


def _sign(x):
    return (x > 0) - (x < 0)


def run(families=("binary", "integer"), n_values=N_VALUES, trials=TRIALS, seed=SEED):
    rng = np.random.default_rng(seed)
    table = {}
    for family in families:
        table[family] = {}
        for n in n_values:
            c = dict(trials=0, cert_fired=0, cert_correct=0,
                     boot_fired=0, boot_correct=0, boot_covers=0,
                     null_trials=0, null_boot_fired=0)
            for effect in EFFECTS[family]:
                for t in range(trials):
                    a, b, margin, truth = _simulate(family, n, effect, rng)
                    verdict = certify_pairwise(a, b, margin)
                    lo, hi = bootstrap_pairwise(a, b, n=BOOT_RESAMPLES, seed=seed + t)
                    c["trials"] += 1
                    if verdict != "UNCERTIFIED":
                        c["cert_fired"] += 1
                        won = 1 if verdict == "A>B" else -1
                        c["cert_correct"] += int(won == _sign(truth))
                    if lo > 0 or hi < 0:
                        c["boot_fired"] += 1
                        won = 1 if lo > 0 else -1
                        c["boot_correct"] += int(won == _sign(truth))
                    c["boot_covers"] += int(lo <= truth <= hi)
                    if truth == 0:
                        c["null_trials"] += 1
                        c["null_boot_fired"] += int(lo > 0 or hi < 0)
            T = c["trials"]
            fired = c["cert_fired"]
            table[family][str(n)] = {
                "trials": T,
                "cert_fires": fired,
                "cert_coverage": round(c["cert_correct"] / fired, 4) if fired else None,
                "cert_abstention": round(1 - fired / T, 4),
                "boot_fires": c["boot_fired"],
                "boot_precision": round(c["boot_correct"] / c["boot_fired"], 4) if c["boot_fired"] else None,
                "boot_fp": round(c["null_boot_fired"] / c["null_trials"], 4) if c["null_trials"] else None,
                "boot_coverage": round(c["boot_covers"] / T, 4),
            }
    return table


def _fmt(x, pct=True):
    if x is None:
        return "n/a"
    return f"{100 * x:5.1f}%" if pct else f"{x:.3f}"


def _print(table):
    print(f"{'family':8s} {'n':>4s} {'fires':>6s} {'cert_cov':>9s} "
          f"{'cert_abst':>10s} {'boot_fp':>8s} {'boot_cov':>9s}")
    for family, by_n in table.items():
        for n, r in by_n.items():
            print(f"{family:8s} {n:>4s} {r['cert_fires']:>6d} {_fmt(r['cert_coverage']):>9s} "
                  f"{_fmt(r['cert_abstention']):>10s} {_fmt(r['boot_fp']):>8s} "
                  f"{_fmt(r['boot_coverage']):>9s}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--no-record", action="store_true", help="print only, do not write an artifact")
    args = ap.parse_args(argv)

    table = run(trials=args.trials)
    _print(table)

    if not args.no_record:
        path = record(
            "gate-calibration",
            {"families": list(EFFECTS), "n": list(N_VALUES), "effects": EFFECTS,
             "trials_per_cell": args.trials, "boot_resamples": BOOT_RESAMPLES, "seed": SEED},
            table,
            controls={"margins": {"binary": 0, "integer": 1},
                      "limit": "bootstrap resamples capped at 400 for speed; gate default is 2000"},
            notes="certificate vs paired bootstrap scored against the known effect; "
                  "cert_coverage is precision (correct | fires), boot_fp is only over true-null trials",
        )
        print(f"recorded {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
