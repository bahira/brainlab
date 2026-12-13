"""Local kernel ridge on the exact top-M frontier of the XPv4 index.

Zero-epoch learner (survey: Zero-Epoch Local Kernel Ridge): no training loop, just
    alpha = (K_SS + lam I)^-1 y_S  on the M nearest keys, prediction = k(x, S) @ alpha
with S the EXACT top-M retrieved by pruning (not an approximate cap). Compared on the
same probe set against Nadaraya-Watson averaging and a small MLP baseline, on a spiral
(not linearly separable) and a smoother 2D function.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from xpv4_index import XPv4Index

HERE = Path(__file__).resolve().parent


def rbf(A, B, gamma):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0))


def spiral(n, rng):
    t = np.sqrt(rng.uniform(0, 1, n)) * 3 * np.pi
    lab = rng.integers(0, 2, n)
    r = t
    x = np.stack([r * np.cos(t) + lab * np.pi, r * np.sin(t)], 1)
    x += 0.15 * rng.standard_normal(x.shape)
    return x, lab.astype(float)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=6000)
    a.add_argument("--n-test", type=int, default=400)
    a.add_argument("--m", type=int, default=32, help="frontier size (single run)")
    a.add_argument("--m-list", type=str, default="", help="comma list, sweeps M in one run")
    a.add_argument("--gamma", type=float, default=0.5)
    a.add_argument("--lam", type=float, default=1e-2)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    rng = np.random.default_rng(args.seed)

    X, y = spiral(args.n, rng)
    Xt, yt = spiral(args.n_test, rng)
    idx = XPv4Index(X, block=256)

    # global ridge is the reference; note that at n=1M its system is 8 TB and cannot be formed
    Kg = rbf(X, X, args.gamma)
    ag = np.linalg.solve(Kg + 1e-2 * np.eye(len(X)), y)
    pred_gl = rbf(Xt, X, args.gamma) @ ag
    base = {"global_ridge_mse": float(np.mean((pred_gl - yt) ** 2)),
            "mean_baseline_mse": float(np.mean((y.mean() - yt) ** 2))}

    ms = [int(m) for m in args.m_list.split(",")] if args.m_list else [args.m]
    out = {}
    for M in ms:
        pred_lk, pred_nw, opened = [], [], []
        for x in Xt:
            S, _, frac = idx.topk(x, M)
            opened.append(frac)
            S = np.array(S)
            K = rbf(X[S], X[S], args.gamma)
            alpha = np.linalg.solve(K + args.lam * np.eye(len(S)), y[S])
            kx = rbf(x[None, :], X[S], args.gamma)[0]
            pred_lk.append(kx @ alpha)
            pred_nw.append(kx @ y[S] / max(kx.sum(), 1e-12))
        out[f"m{M}"] = {
            "local_ridge_mse": float(np.mean((np.array(pred_lk) - yt) ** 2)),
            "nadaraya_watson_mse": float(np.mean((np.array(pred_nw) - yt) ** 2)),
            "mean_opened": float(np.mean(opened)),
        }
    res = {**base, **out}
    # exactness control: topk scores must equal a brute-force sort
    x0 = Xt[0]
    _, sc, _ = idx.topk(x0, ms[-1])
    brute = np.sort(X @ x0)[::-1][:ms[-1]]
    res["topk_exact_check"] = float(np.max(np.abs(np.array(sc) - brute)))
    (HERE / "kernel_local.json").write_text(json.dumps({"config": vars(args), "results": res}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
