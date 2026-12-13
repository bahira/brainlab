"""Plato's Key fit, square or rectangular: b = s * a @ W.T with W row/col orthonormal.

Square (da == db): W is orthogonal, the classic Procrustes polar factor.
Rectangular: W = U V^T from the SVD of B^T A, the closest isometry (projection when
db < da, embedding when db > da). The scale is the least-squares fit given W,
s = <B, A W^T> / ||A W^T||^2 - which equals sum(sigma)/||A||^2 only when W is square
orthogonal (a projection shrinks ||A W^T||, so the naive formula under-estimates s).
"""
import numpy as np


def procrustes(A, B):
    """A: [n, da] donor, B: [n, db] receiver. Returns W [db, da] and scale s."""
    M = B.T @ A
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    if U.shape[0] == Vt.shape[1] and np.linalg.det(U @ Vt) < 0:
        # canonical gauge: whose S has a zero singular value (rank-deficient anchors)
        # the polar factor is a reflection, and the sign of each null direction is
        # arbitrary. Fixing det(W) = +1 makes the fit reproducible across runs/LAPACK.
        U[:, -1] *= -1
    W = U @ Vt
    P = A @ W.T
    s = float((B * P).sum() / (P * P).sum())
    return W, s


def r2(A, B, W, s):
    P = s * (A @ W.T)
    return 1 - ((B - P) ** 2).sum() / (B ** 2).sum()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for da, db in [(896, 896), (896, 576), (576, 896)]:
        A = rng.standard_normal((3000, da)).astype(np.float32)   # n >> da: with n < da, A^T A is rank-deficient and W is not identifiable
        if db <= da:
            Q, _ = np.linalg.qr(rng.standard_normal((da, da)))
            Wt = Q[:, :db].T
        else:
            Wt = np.linalg.qr(rng.standard_normal((db, da)))[0]
        s_t = 1.85
        B = s_t * (A @ Wt.T) + 0.02 * rng.standard_normal((3000, db)).astype(np.float32)
        W, s = procrustes(A, B)
        orth = np.linalg.norm(W @ W.T - np.eye(db)) if db <= da else np.linalg.norm(W.T @ W - np.eye(da))
        W_id = np.eye(da, db).T
        print(f"d {da}->{db}: scale {s:.4f} (true {s_t})  orth_err {orth:.2e}  R2 {r2(A, B, W, s):.4f}  "
              f"R2 identity {r2(A, B, W_id, 1.0):.4f}")
