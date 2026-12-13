"""Turn the JSON results of the CI models job into validated artifacts, so the data lands in the repo.

Called by the `models` job after the experiments. Missing files are skipped with a note,
never silently: the report says what did not run.
"""
import json
from pathlib import Path
from artifacts import record

HERE = Path(__file__).resolve().parent


def load(name):
    p = HERE / name
    if not p.exists():
        print(f"missing: {name} (skipped)")
        return None
    try:
        return json.loads(p.read_text())
    except Exception as e:
        print(f"unreadable: {name} ({e})")
        return None


for fname, name in [("plato_key_results.json", "plato-square-pair"),
                    ("plato_key_1_5b.json", "plato-square-pair-1.5B")]:
    plato = load(fname)
    if not plato:
        continue
    inj = plato.get("injection", {})
    best = plato.get("best", {})
    record(name, {"donor": inj.get("donor_model"), "recv": inj.get("recv_model"),
                  "dtype": inj.get("dtype"), "anchor_layer": best.get("recv_layer")},
           {k: v for k, v in inj.items() if isinstance(v, (int, float))} | {"r2_identity_best": best.get("r2_identity"),
            "r2_fitted_best": best.get("r2_fit"), "r2_random_best": best.get("r2_random")},
           {"layers": [l.get("recv_layer") for l in plato.get("layers", [])],
            **({"reading": "1.5B is the scaling test of the identity result: if identity R2 stays ~1 at the matching layer, the finding is not a small-model artifact"} if "1_5b" in fname else {})},
           "CI models job")

xnt = load("xnt_plato_result.json")
if xnt:
    record("xnt-plato", {"question": "does lossless weight compression change Plato's Key?"},
           {**xnt.get("states", {}), **{f"weights_{k}": v for k, v in xnt.get("weights", {}).items()},
            **{f"key_{k}": v for k, v in xnt.get("key_matrix", {}).items()}},
           {"lossy_8bit_contrast": xnt.get("states_lossy_8bit", {})},
           "CI models job")

kl = load("kernel_local.json")
if kl:
    r = kl.get("results", {})
    record("kernel-local-frontier", kl.get("config", {}),
           {k: v for k, v in r.items() if not isinstance(v, dict)} | {
               f"{m}_{kk}": vv for m, d in r.items() if isinstance(d, dict) for kk, vv in d.items()},
           {"reading": "negative result kept: local ridge on the exact frontier loses to the global ridge on a spiral (nearest neighbours lie on both arms), but at 1M the global system is 8 TB and cannot be formed",
            "topk": "topk is exact (brute-force sort agreement), unlike the 256-candidate cap in the source file"},
           "CI models job")

om = load("omp_rff.json")
if om:
    r = om.get("results", {})
    record("omp-random-features", om.get("config", {}),
           {k: v for k, v in r.items() if not isinstance(v, list)},
           {"reading": "OMP selection beats the same number of random neurons; the argmax over the whole library is exact (checked at every step against brute-force correlation)"},
           "CI models job")

pa = load("plato_adjoint.json")
if pa:
    rows = pa.get("results", [])
    full = [r for r in rows if r.get("rank") == r.get("dim")]
    record("plato-adjoint", pa.get("config", {}),
           {f"{r['dim']}_rank{r['rank']}_{k}": v for r in rows for k, v in r.items()
            if k not in ("dim", "rank") and isinstance(v, (int, float))},
           {"reading": pa.get("reading"),
            "full_rank_fit_ok": all(r.get("r2_fit", 0) > 0.99 for r in full) if full else None},
           "CI models job")

gb = load("gibbs_pauli.json")
if gb:
    s = gb.get("summary", {})
    record("gibbs-pauli", gb.get("config", {}),
           {k: v for k, v in s.items() if isinstance(v, (int, float, bool))},
           {"opened_by_beta": s.get("opened_by_beta"), "neff_by_beta": s.get("neff_by_beta"),
            "reading": gb.get("reading")},
           "CI models job")

sq = load("sparse_qsim.json")
if sq:
    t20, wall = sq.get("top20_circuit", {}), sq.get("hadamard_wall", {})
    g = sq.get("grover", [{}])[0]
    record("sparse-qsim", {"source": "xeno-quantum top20.c #15"},
           {"top20_nonzero": t20.get("nonzero"), "top20_norm": t20.get("norm"),
            "top20_sparse_bytes": t20.get("sparse_bytes_est"), "top20_dense_bytes": t20.get("dense_bytes"),
            "wall_qubits": wall.get("qubits"), "wall_compression_ratio": wall.get("compression_ratio"),
            "grover_exact_prob": g.get("exact_marked_prob"), "grover_keep_fraction": g.get("keep_fraction"),
            "grover_pruned_mass": g.get("pruned_mass"),
            "grover_certified_amp_bound": g.get("certified_amplitude_error_bound"),
            "grover_argmax_is_marked": g.get("argmax_is_marked")},
           {"reading": sq.get("reading")},
           "CI models job")

abl = load("ablate_ablate.json")
if abl:
    record("ablate-ci", {"model": "Qwen2.5-0.5B-Instruct", "mode": abl.get("mode"), "layers": abl.get("edited_layers"), "alpha": abl.get("alpha")},
           {"refusal_before": abl.get("refusal_before"), "refusal_after": abl.get("refusal_after"),
            "ppl_before": abl.get("ppl_before"), "ppl_after": abl.get("ppl_after")},
           {"separation_max": max(abl.get("separation", [0]))},
           "CI models job")

xp = load("xpv4_retrieval.json")
if xp:
    full, masked = xp.get("full", {}), xp.get("masked", {})
    record("xpv4-index", xp.get("config", {}),
           {"ok": xp.get("ok"), "build_s": xp.get("build_s"),
            "o1_agree_full": full.get("o1_agree"), "lnz_err_full": full.get("lnz_err"),
            "o1_open_full": full.get("o1_open"), "o2_open_full": full.get("o2_open"),
            "neff_full": full.get("neff"), "o1_ms_full": full.get("o1_ms"), "o2_ms_full": full.get("o2_ms"),
            "o1_agree_masked": masked.get("o1_agree"), "lnz_err_masked": masked.get("lnz_err"),
            "o1_open_masked": masked.get("o1_open"), "o2_open_masked": masked.get("o2_open"),
            "neff_masked": masked.get("neff"), "grad_fd_rel_err": xp.get("grad_fd_rel_err")},
           {"ood_opened": xp.get("ood_opened"),
            "reading": "exactness vs brute force is the control; the OOD query opens every block, so pruning is a no-needle phenomenon"},
           "CI models job")
