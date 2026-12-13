"""OMP over a large random Fourier library, with exact ridge refit.

Survey source: Compact Random-Fourier Neural Networks. Greedy orthogonal matching
pursuit picks the neuron most correlated with the residual; the XPv4 index answers
that argmax exactly over the whole library (no cap), then ridge is solved in closed
form on the selected set. Control: the same number of neurons drawn at random,
same ridge - so the gain of selection is measured, not assumed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from xpv4_index import XPv4Index

HERE = Path(__file__).resolve().parent


def target(x):
    return np.sin(2 * x[:, 0]) + x[:, 1] ** 2


def features(x, W, b):
    return np.cos(x @ W.T + b)


def ridge_fit(Phi, y, lam):
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ y)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n-train", type=int, default=100)
    a.add_argument("--n-test", type=int, default=1000)
    a.add_argument("--atoms", type=int, default=100_000)
    a.add_argument("--k", type=int, default=12)
    a.add_argument("--sigma", type=float, default=1.0)
    a.add_argument("--lam", type=float, default=1e-6)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    rng = np.random.default_rng(args.seed)

    X = rng.uniform(-2, 2, (args.n_train, 2))
    y = target(X)
    Xt = rng.uniform(-2, 2, (args.n_test, 2))
    yt = target(Xt)
    W = rng.standard_normal((args.atoms, 2)) * args.sigma
    b = rng.uniform(0, 2 * np.pi, args.atoms)

    # the index lives in TRAINING-POINT space: each atom is its response vector on X
    A = features(X, W, b).T                   # [atoms, n_train]
    idx = XPv4Index(A, block=256)
    best, sel, steps = 0.0, [], []
    r = y.copy()
    for _ in range(args.k):
        t, _ = idx.o1(r)                      # exact argmax of <r, atom>
        steps.append((r.copy(), int(t)))
        sel.append(t)
        Phi = A[sel].T
        w = ridge_fit(Phi, y, args.lam)
        r = y - Phi @ w
    Phi = A[sel].T
    w = ridge_fit(Phi, y, args.lam)
    pred = features(Xt, W[sel], b[sel]) @ w
    mse_omp = float(np.mean((pred - yt) ** 2))

    rand_sel = rng.choice(args.atoms, args.k, replace=False)
    Phi_r = A[rand_sel].T
    w_r = ridge_fit(Phi_r, y, args.lam)
    pred_r = features(Xt, W[rand_sel], b[rand_sel]) @ w_r
    mse_rand = float(np.mean((pred_r - yt) ** 2))

    # exactness control: at every OMP step, the chosen atom must have the max correlation
    exact = True
    for r_i, t_i in steps:
        corr = A @ r_i
        exact &= bool(A[t_i] @ r_i >= corr.max() - 1e-12)
    res = {"omp_mse": mse_omp, "random_mse": mse_rand,
           "ratio_random_over_omp": mse_rand / max(mse_omp, 1e-12),
           "r2_omp": float(1 - mse_omp / np.var(yt)),
           "argmax_exact_all_steps": exact,
           "selected": [int(s) for s in sel]}
    (HERE / "omp_rff.json").write_text(json.dumps({"config": vars(args), "results": res}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
