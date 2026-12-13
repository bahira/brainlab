"""Does compression interact with Plato's Key?

Part 1 (states): fit the key on BF16 anchor states, store them with the XENO codec
(pack_bf16_storage), read them back, refit. Lossless => the key must be bit-identical.
Contrast: a naive lossy 8-bit block quantizer of the same states shows what a
non-exact codec would do to the key.

Part 2 (weights): a linear layer run on decoded weights must give the same output
as on the original weights - the chain weights -> compressed -> decoded -> activations
is exact, which is why .xnt cannot change the key.
"""
import json
from pathlib import Path
import numpy as np
import torch
import xenocodec
from safetensors.torch import load_file
from transfer import procrustes

HERE = Path(__file__).resolve().parent


def key_delta(X, W0, s0, W1, s1):
    """Compare what the keys DO, not the matrices.

    procrustes on rank-deficient anchors is non-unique in the null space, so a
    matrix difference measures an arbitrary rotation, not the codec. The transform
    of a probe X is well defined.
    """
    T0 = s0 * (X @ W0.T)
    T1 = s1 * (X @ W1.T)
    return {"transform_rel_error": float(np.linalg.norm(T0 - T1) / np.linalg.norm(T0)),
            "ds_rel": float(abs(s0 - s1) / s0),
            "note": "matrix dW_frobenius is not reported: it is null-space ambiguous here"}


def local_states(n=150, layer=16):
    """Receiver L16 last-token states, computed once and cached (no download: the model is already local)."""
    cache = HERE / f"states_local_n{n}.npz"
    if cache.exists():
        return np.load(cache)["L16"]
    import torch as _t
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import text_corpus
    _t.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=_t.float32).eval()
    texts = text_corpus.lines(n)
    out = []
    with _t.no_grad():
        for t in texts:
            enc = tok(t, return_tensors="pt", truncation=True, max_length=48)
            out.append(m(**enc, output_hidden_states=True).hidden_states[layer][0, -1].float())
    B = _t.stack(out).numpy()
    np.savez(cache, L16=B)
    return B


def main():
    res = {}
    # ---- Part 1: anchor states, receiver L16 (real hidden states, cached)
    B = local_states()[:300]
    Bt = torch.from_numpy(B).bfloat16()
    raw = Bt.numel() * 2
    blob = xenocodec.pack_bf16_storage(Bt)
    back = xenocodec.unpack_bf16_storage(blob, tuple(Bt.shape))
    same = bool(torch.equal(back, Bt))
    # baseline is the bf16 cast itself, so the lossless comparison isolates the codec,
    # not the float32 -> bf16 truncation.
    X = Bt.float().numpy().astype(np.float64)
    W0, s0 = procrustes(X, X)
    B2 = back.float().numpy().astype(np.float64)
    W1, s1 = procrustes(B2, B2)
    res["states"] = {"shape": list(B.shape), "raw_bytes": raw, "packed_bytes": len(blob),
                     "ratio": len(blob) / raw, "roundtrip_bit_exact": same,
                     **key_delta(X, W0, s0, W1, s1)}

    # lossy contrast: 8-bit block quantizer (32 values per block, per-block scale)
    def q8(x):
        b = x.reshape(-1, 32).astype(np.float64)
        s = np.abs(b).max(1, keepdims=True) / 127
        s[s == 0] = 1
        return (np.clip(np.round(b / s), -127, 127) * s).reshape(x.shape)
    Bl = q8(X)
    Wl, sl = procrustes(Bl, Bl)
    res["states_lossy_8bit"] = key_delta(X, W0, s0, Wl, sl)

    # ---- Part 2: a real weight matrix and a real input
    from huggingface_hub import hf_hub_download
    p = Path(hf_hub_download("Qwen/Qwen2.5-0.5B-Instruct", "model.safetensors"))
    sd = load_file(str(p))
    W = sd["model.layers.16.self_attn.q_proj.weight"].float()          # [896, 896]
    x = torch.randn(4, W.shape[1]) * 0.1
    y_ref = x @ W.T
    Wb = W.bfloat16()
    wblob = xenocodec.pack_bf16_storage(Wb)
    Wback = xenocodec.unpack_bf16_storage(wblob, tuple(Wb.shape)).float()
    y_dec = x @ Wback.T
    wraw = Wb.numel() * 2
    res["weights"] = {"shape": list(W.shape), "raw_bytes": wraw, "packed_bytes": len(wblob),
                      "ratio": len(wblob) / wraw,
                      "weight_bit_exact_vs_bf16": bool(torch.equal(Wback.bfloat16(), Wb)),
                      "layer_output_max_abs_diff": float((y_ref - y_dec).abs().max()),
                      "layer_output_rel": float((y_ref - y_dec).norm() / y_ref.norm())}

    # ---- the key itself compresses too (R is 896x896 fp32)
    Rb = torch.from_numpy(W0.astype(np.float32)).bfloat16()
    rblob = xenocodec.pack_bf16_storage(Rb)
    Rraw = Rb.numel() * 2
    Rback = xenocodec.unpack_bf16_storage(rblob, tuple(Rb.shape)).float().numpy().astype(np.float64)
    Wr, sr = procrustes(Rback, Rback)
    res["key_matrix"] = {"raw_bytes": Rraw, "packed_bytes": len(rblob), "ratio": len(rblob) / Rraw,
                         "bf16_rel_error": float(np.linalg.norm(Rback - W0) / np.linalg.norm(W0))}

    (HERE / "xnt_plato_result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
