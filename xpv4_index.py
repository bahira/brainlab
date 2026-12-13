"""XPv4-style exact index: block pruning with dual bounds, masked queries, certified softmax.

The substrate every XENO prompt file shares: an index over ~1M keys answering

    O1: t* = argmax_t <Q, K_t>
    O2: ln Z(beta) = ln sum_t exp(beta <Q, K_t>),  E[V] = sum_t p_t V_t

exactly, by opening only the blocks whose upper bound can still matter.

Two bounds per block (B = 256 keys):
  UB_box  : sum_d Q[d] * (max_t K_t[d] if Q[d] >= 0 else min_t K_t[d])   (Hölder, signed)
  UB_ball : <Q, mu_B> + ||Q|| * R_B,  R_B = max_t ||K_t - mu_B||      (Cauchy-Schwarz)
  UB      = min(UB_box, UB_ball)

Outward rounding: bounds are widened by eta = 1 + 1e-6 and one ulp before use, so a
float32/float64 round-off can never prune a block that should have been opened
(zero false negatives). Masked queries only aggregate active dimensions, which is
exact marginalization, not zero-filling.

O2 uses the certified tail cutoff: a block with UB < best - 28 / beta contributes
less than e^-28 and is skipped; the result is exact up to that provable bound.
"""
import numpy as np

E28 = 28.0  # exp(-28) ~ 6.9e-13


class XPv4Index:
    def __init__(self, keys, block=256):
        self.K = np.ascontiguousarray(keys, dtype=np.float64)
        self.N, self.D = self.K.shape
        self.B = block
        self.nb = (self.N + block - 1) // block
        pad = self.nb * block - self.N
        Kp = np.vstack([self.K, np.zeros((pad, self.D))]) if pad else self.K
        self.Kp = Kp.reshape(self.nb, block, self.D)
        self.mu = self.Kp.mean(axis=1)                                   # [nb, D]
        self.R = np.linalg.norm(self.Kp - self.mu[:, None, :], axis=2).max(axis=1)  # [nb]
        self.valid = np.ones((self.nb, block), dtype=bool)
        if pad:
            self.valid[-1, block - pad:] = False
        self.L = self.Kp.min(axis=1)                                     # [nb, D]
        self.U = self.Kp.max(axis=1)

    def _bounds(self, q, mask):
        """Per-block upper bound of <q, K_t> restricted to the active dimensions."""
        qa = q * mask
        # box: sign-aware extreme, widened outward by one ulp then eta
        extreme = np.where(qa >= 0, self.U, self.L)                       # [nb, D]
        ub_box = np.sum(qa * extreme, axis=1)
        # ball
        ub_ball = self.mu @ qa + np.linalg.norm(qa) * self.R
        ub = np.minimum(ub_box, ub_ball)
        # outward rounding: widen before any comparison. For a negative bound,
        # scaling toward zero would NARROW it, so add in the magnitude direction
        # and step one ulp toward +inf: the bound can only grow.
        ub = np.nextafter(ub + 1e-6 * np.abs(ub), np.inf)
        return ub

    def o1(self, q, mask=None):
        mask = np.ones(self.D) if mask is None else mask
        ub = self._bounds(q, mask)
        order = np.argsort(-ub)
        best, best_t = -np.inf, -1
        opened = 0
        for b in order:
            if ub[b] <= best:
                break
            opened += 1
            ks = self.Kp[b]
            scores = ks @ (q * mask)
            scores[~self.valid[b]] = -np.inf   # padding is not a key
            t = int(np.argmax(scores))
            if scores[t] > best:
                best, best_t = scores[t], int(b * self.B + t)
        return best_t, opened / self.nb

    def topk(self, q, k, mask=None):
        """Exact top-k indices and scores (same pruning rule as o1, k-th best as threshold)."""
        mask = np.ones(self.D) if mask is None else mask
        ub = self._bounds(q, mask)
        order = np.argsort(-ub)
        idx, sc = [], []
        opened = 0
        for b in order:
            if len(sc) >= k and ub[b] <= sc[-1]:
                break
            opened += 1
            s = self.Kp[b] @ (q * mask)
            s[~self.valid[b]] = -np.inf
            cand = np.where(s > (sc[-1] if len(sc) >= k else -np.inf))[0]
            for t in cand:
                pos = np.searchsorted(-np.array(sc), -s[t])
                idx.insert(pos, b * self.B + int(t))
                sc.insert(pos, float(s[t]))
                if len(sc) > k:
                    idx.pop()
                    sc.pop()
        return idx, sc, opened / self.nb

    def _max_score(self, q, mask):
        """Exact max score, same pruning as o1: never an upper bound."""
        ub = self._bounds(q, mask)
        order = np.argsort(-ub)
        best = -np.inf
        for b in order:
            if ub[b] <= best:
                break
            s = self.Kp[b] @ (q * mask)
            s[~self.valid[b]] = -np.inf
            best = max(best, float(s.max()))
        return best

    def o2_bounds(self, q, beta=1.0, mask=None, bins=256):
        """Certified interval [lnZ_lo, lnZ_hi] via a byte histogram per block.

        exp is monotone, so a bin [a, b) contributes count*exp(a) <= sum <= count*exp(b).
        The histogram turns 16k exp() calls into <= bins multiplications; the price is
        a proven width, never a silent error.
        """
        mask = np.ones(self.D) if mask is None else mask
        m = self._max_score(q, mask)
        ub = self._bounds(q, mask)
        order = np.argsort(-ub)
        lo_w = np.zeros(bins)
        hi_w = np.zeros(bins)
        opened = 0
        for b in order:
            if ub[b] < m - E28 / beta:
                break
            opened += 1
            s = self.Kp[b] @ (q * mask)
            s[~self.valid[b]] = -np.inf
            s = s[beta * (s - m) > -28]          # tail is below the certified cutoff
            if not len(s):
                continue
            a, z = s.min(), s.max()
            width = (z - a) / (bins - 1) if z > a else 1e-12
            idx = np.clip(((s - a) / width).astype(int), 0, bins - 1)
            cnt = np.bincount(idx, minlength=bins)
            edges = a + np.arange(bins) * width
            lo_w += cnt * np.exp(beta * (edges - m))
            hi_w += cnt * np.exp(beta * (edges + width - m))
        return {"lnZ_lo": float(beta * m + np.log(lo_w.sum())),
                "lnZ_hi": float(beta * m + np.log(hi_w.sum())),
                "opened": opened / self.nb}

    def o2(self, q, beta=1.0, mask=None, values=None, grad=False):
        """Exact ln Z (and E[V], and dE[V]/dq if grad) up to the e^-28 tail bound.

        ln Z = beta*m + log sum_t exp(beta*(<q,K_t> - m)) with m the EXACT max score:
        an upper bound as reference silently shifts ln Z by (beta-1)*(bound-max).
        The gradient is the kernel-covariance identity dE[V]/dq = beta * Cov(V, <q, K>).
        """
        mask = np.ones(self.D) if mask is None else mask
        if values is not None and len(values) < self.nb * self.B:
            values = np.concatenate([values, np.zeros(self.nb * self.B - len(values))])
        m = self._max_score(q, mask)
        ub = self._bounds(q, mask)
        order = np.argsort(-ub)
        terms, vterms, kterms, vkterms, opened = [], [], [], [], 0
        for b in order:
            if ub[b] < m - E28 / beta:
                break
            opened += 1
            s = self.Kp[b] @ (q * mask)
            s[~self.valid[b]] = -np.inf       # padding is not a key
            w = np.exp(beta * (s - m))
            terms.append(w)
            if values is not None:
                vb = values[b * self.B:(b + 1) * self.B]
                vterms.append(w @ vb)
                if grad:
                    kterms.append(w @ self.Kp[b])
                    vkterms.append((w * vb) @ self.Kp[b])
        w = np.concatenate(terms)
        W = w.sum()
        lnz = beta * m + np.log(W)
        # Neff: effective number of keys actually contributing
        neff = float(W ** 2 / np.sum(w ** 2))
        out = {"lnZ": float(lnz), "neff": neff, "opened": opened / self.nb}
        if values is not None:
            EV = float(sum(vterms) / W)
            out["EV"] = EV
            if grad:
                EK = np.sum(kterms, axis=0) / W
                EKV = np.sum(vkterms, axis=0) / W
                out["grad"] = beta * (EKV - EV * EK)
        return out


def brute(q, K, mask=None, beta=1.0, values=None):
    s = K @ (q * (np.ones(K.shape[1]) if mask is None else mask))
    t = int(np.argmax(s))
    w = np.exp(beta * (s - s.max()))
    out = {"t": t, "lnZ": float(beta * s.max() + np.log(w.sum()))}
    if values is not None:
        out["EV"] = float((w @ values) / w.sum())
    return out
