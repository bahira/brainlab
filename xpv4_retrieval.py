"""1M-key exactness + pruning run for the XPv4 index (runs in CI, not locally).

Checks O1/O2 against brute force at full dimension and under a 50% mask, measures the
opened-block fraction and Neff, and reports the OOD regime honestly (a far query opens
everything: pruning is a no-needle phenomenon, not a guarantee).
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from xpv4_index import XPv4Index, brute

HERE = Path(__file__).resolve().parent


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=1_000_000)
    a.add_argument("--d", type=int, default=64)
    a.add_argument("--clusters", type=int, default=8)
    a.add_argument("--queries", type=int, default=30)
    a.add_argument("--mask-frac", type=float, default=0.5)
    a.add_argument("--beta", type=float, default=2.0)
    a.add_argument("--block", type=int, default=256)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()

    rng = np.random.default_rng(args.seed)
    centers = rng.standard_normal((args.clusters, args.d))
    lab = rng.integers(0, args.clusters, args.n)
    K = centers[lab] + 0.5 * rng.standard_normal((args.n, args.d))
    order = np.argsort(lab)          # a real index builder groups similar keys
    K = K[order]
    V = rng.standard_normal(args.n)

    t0 = time.perf_counter()
    idx = XPv4Index(K, block=args.block)
    build_s = time.perf_counter() - t0

    mask = np.zeros(args.d)
    mask[rng.choice(args.d, int(args.mask_frac * args.d), replace=False)] = 1
    qs = centers[rng.integers(0, args.clusters, args.queries)] + 0.5 * rng.standard_normal((args.queries, args.d))

    res = {"full": {"o1_agree": 0, "lnz_err": 0.0, "ev_err": 0.0, "o1_open": [], "o2_open": [], "neff": [], "o1_ms": [], "o2_ms": []},
           "masked": {"o1_agree": 0, "lnz_err": 0.0, "o1_open": [], "o2_open": [], "neff": [], "o1_ms": [], "o2_ms": []}}
    for q in qs:
        for tag, m in (("full", None), ("masked", mask)):
            r = res[tag]
            t0 = time.perf_counter()
            t, frac = idx.o1(q, mask=m)
            r["o1_ms"].append((time.perf_counter() - t0) * 1e3)
            r["o1_open"].append(frac)
            r["o1_agree"] += t == brute(q, K, mask=m)["t"]
            t0 = time.perf_counter()
            o = idx.o2(q, beta=args.beta, mask=m, values=V)
            r["o2_ms"].append((time.perf_counter() - t0) * 1e3)
            b = brute(q, K, mask=m, beta=args.beta, values=V)
            r["lnz_err"] = max(r["lnz_err"], abs(o["lnZ"] - b["lnZ"]))
            if tag == "full":
                r["ev_err"] = max(r["ev_err"], abs(o["EV"] - b["EV"]))
            r["o2_open"].append(o["opened"])
            r["neff"].append(o["neff"])

    # analytic gradient (kernel covariance identity) vs finite differences on the exact index
    q = qs[0]
    g = idx.o2(q, beta=args.beta, values=V, grad=True)["grad"]
    eps, gerr = 1e-6, 0.0
    for d in rng.choice(args.d, 4, replace=False):
        qp, qm = q.copy(), q.copy()
        qp[d] += eps
        qm[d] -= eps
        fd = (idx.o2(qp, beta=args.beta, values=V)["EV"] - idx.o2(qm, beta=args.beta, values=V)["EV"]) / (2 * eps)
        gerr = max(gerr, abs(fd - g[d]) / max(1.0, abs(fd)))

    # OOD regime: a far query cannot be pruned
    q_far = 100 * rng.standard_normal(args.d)
    _, far_frac = idx.o1(q_far)

    summary = {
        "config": vars(args),
        "build_s": build_s,
        "grad_fd_rel_err": gerr,
        "full": {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in res["full"].items()},
        "masked": {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in res["masked"].items()},
        "ood_opened": far_frac,
        "checks": {
            "o1_exact_full": bool(res["full"]["o1_agree"] == args.queries),
            "o1_exact_masked": bool(res["masked"]["o1_agree"] == args.queries),
            "lnz_exact_full": bool(res["full"]["lnz_err"] < 1e-8),
            "lnz_exact_masked": bool(res["masked"]["lnz_err"] < 1e-8),
            "grad_exact": bool(gerr < 1e-6),
        },
    }
    summary["ok"] = all(summary["checks"].values())
    (HERE / "xpv4_retrieval.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if not summary["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
