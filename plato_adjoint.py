"""Plato's Key adjoint, ported from bahira/xpv4-plato-telepathy (and the D=128
variant from bahira/xpv4-plato-d128).

The donor index is a retrieval bank over donor keys K_A. The receiver queries it
with its OWN key Q_B. Orthogonal invariance of the dot product gives

    <Q_B, s R K_A> = <s R^T Q_B, K_A>

so the receiver's query is mapped into the donor space with the adjoint
x = (1/s) R^T y, the donor index is queried UNCHANGED (zero rebuild), and only
the retrieved value is mapped back with the forward key.

Controls: forward-mapped query (the naive mistake: apply R instead of R^T),
identity (no key at all), random rotation.

Rank note: with 400 anchors x 1536 dims the full Procrustes fit is
rank-deficient, so the key is restricted to the top-r singular directions and
the error is reported as a function of r.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from xpv4_index import XPv4Index

HERE = Path(__file__).resolve().parent


def fit_key(A, B, rank):
    """Plato's Key exactly as in xpv4-plato-telepathy's compute_platos_key_svd.

    C = X^T Y (no centering), SVD C = U S V^T, R = sum_{i<r} V_i U_i^T (rank
    truncated, so R is not orthogonal in general - the adjoint identity
    <Q_B, s R K_A> = <s R^T Q_B, K_A> holds for any R), s = sum(S[:r]) / ||X||^2.
    """
    C = A.T @ B
    U, S, Vt = np.linalg.svd(C)
    r = min(rank, len(S))
    R = Vt.T[:, :r] @ U[:, :r].T
    s = float(S[:r].sum() / max((A * A).sum(), 1e-30))
    return R, s


def r2(A, B, R, s):
    P = s * A @ R.T
    return float(1 - ((B - P) ** 2).sum() / max(((B - B.mean(0)) ** 2).sum(), 1e-30))


def query(idx, values, R, s, Q_B, mode):
    if mode == "adjoint":
        q = (R.T @ Q_B) / s
    elif mode == "forward":
        q = (R @ Q_B) * s
    else:                                  # no key at all
        q = Q_B
    t, _ = idx.o1(q)
    v = values[t]
    return (s * R @ v if mode == "adjoint" else v), int(t)


def run(dim, n_anchors, n_memories, rank, seed):
    rng = np.random.default_rng(seed)
    R_true, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    s_true = 1.85
    A = rng.standard_normal((n_anchors, dim))
    B = s_true * A @ R_true.T + 0.05 * rng.standard_normal((n_anchors, dim))

    K_A = rng.standard_normal((n_memories, dim))
    V_A = rng.standard_normal((n_memories, dim))
    truth = int(rng.integers(0, n_memories))
    Q_B = s_true * (R_true @ K_A[truth]) + 0.01 * rng.standard_normal(dim)
    target = s_true * R_true @ V_A[truth]   # the donor value as seen in B's space

    idx = XPv4Index(K_A, block=256)
    rows = []
    Qr, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    for r in sorted({min(rank, dim), dim}):
        R, s = fit_key(A, B, r)
        row = {"dim": dim, "rank": r, "scale_fit": s, "scale_true": s_true,
               "r2_fit": r2(A, B, R, s), "r2_identity": r2(A, B, np.eye(dim), 1.0),
               "r2_random": r2(A, B, Qr, s)}
        for mode in ("adjoint", "forward", "no_key"):
            v, t = query(idx, V_A, R, s, Q_B, mode)
            row[f"{mode}_top1_hit"] = int(t == truth)
            row[f"{mode}_value_cosine"] = float(v @ target / (np.linalg.norm(v) * np.linalg.norm(target)))
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--n-anchors", type=int, default=400)
    ap.add_argument("--n-memories", type=int, default=20000)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [row for dim in a.dim for row in run(dim, a.n_anchors, a.n_memories, a.rank, a.seed)]
    out = {"config": vars(a), "results": rows,
           "reading": "the adjoint queries the donor index unchanged; forward is the control that applies the key the wrong way, no_key is the control that assumes the spaces already align"}
    (HERE / "plato_adjoint.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
