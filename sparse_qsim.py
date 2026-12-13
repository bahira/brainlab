"""Sparse state-vector simulator, ported from bahira/xeno-quantum (top20.c #15).

What the C demo actually does: it starts from 64 nonzero amplitudes (indices
k << 14, each 1/sqrt(64)) and applies ONE Hadamard on qubit 0, giving 128
amplitudes of 1/sqrt(128), norm 1. That is the "1.5 KiB vs 8 MiB" claim: true
as a representation trick (128 nonzeros out of 2^20), but the circuit is
trivial. The README's honest-scope note says the same.

Reproduced here, plus the two limits the demo does not show:
- a full Hadamard wall: the state becomes dense, so the sparse form compresses
  nothing (ratio 1) - the compressed figure is circuit-specific;
- Grover on 15 qubits with threshold pruning: kept fraction, pruned mass, and
  the RIGOROUS error bound on any amplitude (|delta| <= pruned mass, because
  the pruned vector has that norm). The C demo reports recall only; recall is
  empirical, the bound is what is actually guaranteed.
"""
import argparse
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def h1(state, q):
    """Hadamard on qubit q, state = dict idx -> amplitude."""
    out = {}
    bit = 1 << q
    inv = 1.0 / np.sqrt(2.0)
    for i, a in state.items():
        j = i ^ bit
        if i & bit:
            out[i] = out.get(i, 0.0) + a * inv
            out[j] = out.get(j, 0.0) - a * inv
        else:
            out[i] = out.get(i, 0.0) + a * inv
            out[j] = out.get(j, 0.0) + a * inv
    return {i: a for i, a in out.items() if a != 0.0}


def top20_circuit(nq=20):
    state = {(k << 14): 1.0 / np.sqrt(64.0) for k in range(64)}
    state = h1(state, 0)
    norm = float(sum(abs(a) ** 2 for a in state.values()))
    return {"qubits": nq, "nonzero": len(state), "norm": norm,
            "dense_bytes": (1 << nq) * 8,
            "sparse_bytes_est": len(state) * 12}


def hadamard_wall(q):
    state = {0: 1.0}
    for k in range(q):
        state = h1(state, k)
    dense = 1 << q
    return {"qubits": q, "nonzero": len(state), "dense_states": dense,
            "compression_ratio": dense / len(state)}


def grover(nq, marked, prune_frac):
    N = 1 << nq
    theta = np.arcsin(1.0 / np.sqrt(N))
    t = int(np.floor(np.pi / (4 * theta)))
    amp = np.full(N, 1.0 / np.sqrt(N))
    for _ in range(t):
        amp[marked] *= -1                       # oracle
        mean = amp.mean()
        amp = 2 * mean - amp                   # diffusion
    exact = float(abs(amp[marked]) ** 2)
    order = np.argsort(-np.abs(amp))
    keep = max(1, int(round(N * prune_frac)))
    kept = order[:keep]
    pruned_mass = float(np.sum(np.abs(np.delete(amp, kept)) ** 2))
    kept_mass = float(np.sum(np.abs(amp[kept]) ** 2))
    kept_renorm = amp[kept] / np.sqrt(kept_mass)
    hit = int(np.argmax(np.abs(kept_renorm)))
    idx_kept = kept[hit]
    empirical = float(abs(kept_renorm[hit]) ** 2)
    return {"qubits": nq, "marked": marked, "iterations": t,
            "exact_marked_prob": exact, "keep_fraction": keep / N,
            "pruned_mass": pruned_mass, "kept_mass": kept_mass,
            "certified_amplitude_error_bound": float(np.sqrt(pruned_mass)),
            "argmax_is_marked": int(int(idx_kept) == marked),
            "empirical_prob_after_prune": empirical}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall-qubits", type=int, default=16)
    ap.add_argument("--grover-qubits", type=int, default=15)
    ap.add_argument("--prune-frac", type=float, nargs="+", default=[0.004, 0.02, 0.1])
    a = ap.parse_args()
    res = {"top20_circuit": top20_circuit(),
           "hadamard_wall": hadamard_wall(a.wall_qubits),
           "grover": [grover(a.grover_qubits, 21845, f) for f in a.prune_frac],
           "reading": "the 1.5 KiB figure is 128 nonzeros out of 2^20: real as a representation, trivial as a circuit; the wall shows the sparse form compresses nothing once the state is dense; in Grover the pruned vector has norm sqrt(pruned_mass), so any amplitude moves by at most that - recall is empirical, the bound is the guarantee"}
    (HERE / "sparse_qsim.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
