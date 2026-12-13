"""Gibbs thermodynamics over 2^q Pauli-Z sign vectors, ported from
bahira/xpv4-quantum-d128.

Basis state k maps to the hypercube vertex z_i = (-1)^{k_i}, padded with zeros
to D = 128. For a diagonal Hamiltonian H = sum_i h_i Z_i the energy is
E_k = sum_i h_i z_i, so maximizing <Q, K_k> with Q_i = -h_i is minimizing E_k
(ground state), and the Gibbs partition function at inverse temperature beta
is Z = sum_k exp(-beta E_k) = sum_k exp(beta <Q, K_k>).

Two oracles that must agree: the closed form Z = prod_i 2 cosh(beta h_i)
(separable Hamiltonian) and a brute-force logsumexp over every vertex.
The XPv4 index must reproduce both, plus <E> = -d lnZ / d beta and a certified
lnZ interval.

Note on int8: the C source quantizes keys to int8. Here the vertices are +-1,
which int8 represents exactly (scale 1), so the quantization the source pays
for is lossless for this key family - unlike generic embeddings.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from xpv4_index import XPv4Index

HERE = Path(__file__).resolve().parent


def vertices(q, D):
    k = np.arange(2 ** q, dtype=np.int64)
    z = np.empty((2 ** q, D))
    z[:, :q] = 1.0 - 2.0 * ((k[:, None] >> np.arange(q)) & 1)
    z[:, q:] = 0.0
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qubits", type=int, default=14)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--instances", type=int, default=5)
    ap.add_argument("--beta", type=float, nargs="+", default=[2.0])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Zv = vertices(a.qubits, a.dim)
    mask = np.zeros(a.dim); mask[:a.qubits] = 1.0
    rows = []
    for inst in range(a.instances):
        h = rng.standard_normal(a.qubits)
        Q = np.zeros(a.dim); Q[:a.qubits] = -h
        E = Zv[:, :a.qubits] @ h
        idx = XPv4Index(Zv, block=256)

        t, _ = idx.o1(Q)
        e_ground = float(E[t])
        e_min = float(-np.abs(h).sum())          # oracle: choose z_i = -sign(h_i)

        for beta in a.beta:
            lnz_closed = float(np.sum(np.log(2 * np.cosh(beta * h))))
            w = beta * E
            mx = w.max()
            lnz_brute = float(mx + np.log(np.exp(w - mx).sum()))
            r = idx.o2(Q, beta=beta, mask=mask, values=E)
            bnd = idx.o2_bounds(Q, beta=beta, mask=mask)
            ev_oracle = float(-(h * np.tanh(beta * h)).sum())

            row = {"instance": inst, "beta": beta,
                   "ground_energy_err": abs(e_ground - e_min),
                   "lnz_err_closed": abs(r["lnZ"] - lnz_closed),
                   "lnz_err_brute": abs(r["lnZ"] - lnz_brute),
                   "closed_vs_brute": abs(lnz_closed - lnz_brute),
                   "ev_err": abs(r["EV"] - ev_oracle),
                   "neff": r["neff"], "opened": r["opened"],
                   "bounds_contains_exact": bool(bnd["lnZ_lo"] <= lnz_brute <= bnd["lnZ_hi"]),
                   "bounds_width": bnd["lnZ_hi"] - bnd["lnZ_lo"]}
            rows.append(row)
            print(json.dumps(row), flush=True)

    out = {"config": vars(a),
           "summary": {k: float(np.max([r[k] for r in rows])) for k in
                       ("ground_energy_err", "lnz_err_closed", "lnz_err_brute",
                        "closed_vs_brute", "ev_err", "bounds_width")} |
                      {"all_bounds_contain_exact": all(r["bounds_contains_exact"] for r in rows),
                       "opened_by_beta": {str(b): float(np.mean([r["opened"] for r in rows if r["beta"] == b])) for b in a.beta},
                       "neff_by_beta": {str(b): float(np.mean([r["neff"] for r in rows if r["beta"] == b])) for b in a.beta}},
           "reading": "the two independent oracles (closed form and brute force) agree, so an index error would be visible; opened is the fraction of blocks the pruning had to touch - it only prunes at low temperature, at beta=2 the certified tail covers the whole spectrum"}
    (HERE / "gibbs_pauli.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
