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


plato = load("plato_key_results.json")
if plato:
    inj = plato.get("injection", {})
    best = plato.get("best", {})
    record("plato-square-pair", {"models": "Qwen2.5-0.5B -> Instruct", "anchor_layer": plato.get("layers", [{}])[0].get("recv_layer")},
           {k: v for k, v in inj.items() if isinstance(v, (int, float))} | {"r2_identity_best": best.get("r2_identity"),
            "r2_fitted_best": best.get("r2_fit"), "r2_random_best": best.get("r2_random")},
           {"layers": [l.get("recv_layer") for l in plato.get("layers", [])]},
           "CI models job")

xnt = load("xnt_plato_result.json")
if xnt:
    record("xnt-plato", {"question": "does lossless weight compression change Plato's Key?"},
           {**xnt.get("states", {}), **{f"weights_{k}": v for k, v in xnt.get("weights", {}).items()},
            **{f"key_{k}": v for k, v in xnt.get("key_matrix", {}).items()}},
           {"lossy_8bit_contrast": xnt.get("states_lossy_8bit", {})},
           "CI models job")

abl = load("ablate_ablate.json")
if abl:
    record("ablate-ci", {"model": "Qwen2.5-0.5B-Instruct", "mode": abl.get("mode"), "layers": abl.get("edited_layers"), "alpha": abl.get("alpha")},
           {"refusal_before": abl.get("refusal_before"), "refusal_after": abl.get("refusal_after"),
            "ppl_before": abl.get("ppl_before"), "ppl_after": abl.get("ppl_after")},
           {"separation_max": max(abl.get("separation", [0]))},
           "CI models job")
