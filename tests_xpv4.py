"""Self-check for xpv4_index: pruning must be exact, masked queries exact, bounds sound.

Small N on purpose (runs in the `fast` CI job); the 1M-scale run lives in xpv4_retrieval.py.
"""
import numpy as np
from xpv4_index import XPv4Index, brute

rng = np.random.default_rng(0)


def check(name, cond, detail=""):
    assert cond, f"FAIL {name} {detail}"
    print(f"ok {name} {detail}")


def main():
    # non-negative keys exercise the signed box bound (L < 0 < U)
    K = rng.standard_normal((5000, 32))
    idx = XPv4Index(K, block=256)
    V = rng.standard_normal(K.shape[0])
    full = np.ones(32)

    agree, max_err, opened = 0, 0.0, []
    for _ in range(20):
        q = rng.standard_normal(32) * rng.choice([1.0, 5.0])
        t, frac = idx.o1(q)
        agree += t == brute(q, K)["t"]
        opened.append(frac)
        r = idx.o2(q, beta=2.0, values=V)
        b = brute(q, K, beta=2.0, values=V)
        max_err = max(max_err, abs(r["lnZ"] - b["lnZ"]), abs(r["EV"] - b["EV"]))
        check("neff in range", 1.0 <= r["neff"] <= len(K), f"neff={r['neff']:.1f}")
    check("o1 exact", agree == 20, f"{agree}/20")
    check("o2 exact", max_err < 1e-9, f"max_err={max_err:.2e}")
    # pruning needs a needle AND coherent blocks: sort by cluster so each block
    # holds one cluster, as a real index over structured data would.
    centers = rng.standard_normal((8, 32))
    lab = rng.integers(0, 8, 5000)
    Kc = centers[lab] + 0.1 * rng.standard_normal((5000, 32))
    Kc = Kc[np.argsort(lab)]
    idc = XPv4Index(Kc, block=256)
    t, frac = idc.o1(centers[0])
    check("o1 prunes with a needle", frac < 0.8, f"opened={frac:.3f}")
    check("needle exact", t == brute(centers[0], Kc)["t"])

    # masked query = exact marginalization over active dims, never zero-fill
    mask = np.zeros(32)
    mask[rng.choice(32, 12, replace=False)] = 1
    agree, max_err = 0, 0.0
    for _ in range(20):
        q = rng.standard_normal(32)
        t, _ = idx.o1(q, mask=mask)
        agree += t == brute(q, K, mask=mask)["t"]
        r = idx.o2(q, beta=1.0, mask=mask)
        max_err = max(max_err, abs(r["lnZ"] - brute(q, K, mask=mask)["lnZ"]))
    check("masked o1 exact", agree == 20, f"{agree}/20")
    check("masked o2 exact", max_err < 1e-9, f"max_err={max_err:.2e}")

    # certified histogram bounds: the exact lnZ must lie inside [lo, hi], width small
    for _ in range(10):
        q = rng.standard_normal(32)
        b = idx.o2_bounds(q, beta=2.0)
        e = brute(q, K, beta=2.0)["lnZ"]
        check("hist bounds", b["lnZ_lo"] <= e + 1e-12 and e <= b["lnZ_hi"] + 1e-12,
              f"lo={b['lnZ_lo']:.4f} exact={e:.4f} hi={b['lnZ_hi']:.4f}")
        check("hist width bounded", b["lnZ_hi"] - b["lnZ_lo"] <= 2.0 * 28.0 / 255.0,
              f"width={b['lnZ_hi'] - b['lnZ_lo']:.2e} (theoretical max beta*28/(bins-1))")

    # adversarial: negative keys, zero query, zero mask
    Kn = -np.abs(rng.standard_normal((3000, 16))) - 0.1
    idn = XPv4Index(Kn, block=128)
    for _ in range(10):
        q = rng.standard_normal(16)
        check("neg-key o1", idn.o1(q)[0] == brute(q, Kn)["t"])
    q0 = np.zeros(16)
    check("zero-query o1", idn.o1(q0)[0] == int(np.argmax(Kn @ q0)))
    # padding must never win O1: with all-negative keys a padded zero row would beat them
    t_pad, _ = idn.o1(np.ones(16))
    check("padding excluded from o1", t_pad == brute(np.ones(16), Kn)["t"], f"t={t_pad}")
    zero_mask = np.zeros(16)
    r = idn.o2(q0, beta=1.0, mask=zero_mask)
    check("zero-mask o2", abs(r["lnZ"] - np.log(len(Kn))) < 1e-12, f"lnZ={r['lnZ']:.6f} logN={np.log(len(Kn)):.6f}")

    # analytic gradient = kernel covariance identity, checked against centered finite differences
    q = rng.standard_normal(32)
    g = idx.o2(q, beta=2.0, values=V, grad=True)["grad"]
    eps = 1e-6
    for d in rng.choice(32, 4, replace=False):
        qp, qm = q.copy(), q.copy()
        qp[d] += eps
        qm[d] -= eps
        fd = (idx.o2(qp, beta=2.0, values=V)["EV"] - idx.o2(qm, beta=2.0, values=V)["EV"]) / (2 * eps)
        check("grad fd", abs(fd - g[d]) < 1e-6 * max(1.0, abs(fd)), f"d={d} fd={fd:.6f} analytic={g[d]:.6f}")
    print("ALL CHECKS PASS")


if __name__ == "__main__":
    main()
