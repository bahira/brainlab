"""Plato's Key, tested for real: fit an orthogonal rotation + scale between the
hidden states of two models on paired text, inject the mapped donor state into
the receiver, and measure whether the receiver's next-token distribution moves
toward the donor's. Controls: identity, random orthogonal rotation.

Corpus: English lines from local repo READMEs (no download needed).
Donor = Qwen2.5-0.5B, Receiver = Qwen2.5-0.5B-Instruct (same tokenizer, same width,
so an orthogonal map is exactly what Plato's Key is).
"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import text_corpus

torch.set_num_threads(2)
OUT = Path(__file__).resolve().parent

def corpus(n):
    return text_corpus.lines(n)

@torch.no_grad()
def states(model, tok, texts, layer, batch=8):
    hs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=48)
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[layer]
        last = enc["attention_mask"].sum(1) - 1
        hs.append(h[torch.arange(h.shape[0]), last].float())
    return torch.cat(hs).numpy()

@torch.no_grad()
def states_multi(model, tok, texts, layers, batch=8, cache=None):
    """One forward per text for ALL requested layers (hidden_states is already computed in full)."""
    import hashlib
    dig = hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]
    if cache and Path(cache).exists():
        z = np.load(cache)
        if all(f"L{L}" in z for L in layers) and int(z["n"]) == len(texts) and str(z["digest"]) == dig:
            return {L: z[f"L{L}"] for L in layers}
    got = {L: [] for L in layers}
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=48)
        out = model(**enc, output_hidden_states=True)
        last = enc["attention_mask"].sum(1) - 1
        for L in layers:
            h = out.hidden_states[L]
            got[L].append(h[torch.arange(h.shape[0]), last].float())
    res = {L: torch.cat(v).numpy() for L, v in got.items()}
    if cache:
        np.savez(cache, n=len(texts), digest=dig, **{f"L{L}": v for L, v in res.items()})
    return res

@torch.no_grad()
def logits_at(model, tok, texts, inject=None, layer=None, batch=8):
    """inject: (R, s, donor_states) applied to the last-token state at `layer`."""
    res = []
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=48)
        handle = None
        if inject is not None:
            R, s, D = inject
            d = torch.tensor(D[i:i + batch], dtype=torch.float32)
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                last = enc["attention_mask"].sum(1) - 1
                m = torch.tensor(R, dtype=torch.float32) @ d.T
                # the model may run in bf16: the injected state must match h's dtype
                h[torch.arange(h.shape[0]), last] = (s * m).T.to(h.dtype)
                return out
            handle = model.model.layers[layer - 1].register_forward_hook(hook)
        out = model(**enc)
        if handle: handle.remove()
        last = enc["attention_mask"].sum(1) - 1
        res.append(out.logits[torch.arange(out.logits.shape[0]), last].float())
    return torch.cat(res).numpy()

def procrustes(A, B):
    """b ~ s R a. R = V U^T from M = B A^T = U S V^T; s = trace(S)/||A||_F^2."""
    M = B.T @ A
    U, S, Vt = np.linalg.svd(M)
    R = Vt.T @ U.T
    s = S.sum() / (A ** 2).sum()
    return R, float(s)

def r2(A, B, R, s):
    P = s * (A @ R.T)
    return 1 - ((B - P) ** 2).sum() / (B ** 2).sum()

def agreement(logits_a, logits_b):
    return float((logits_a.argmax(1) == logits_b.argmax(1)).mean())

def kl(p_logits, q_logits):
    p = torch.softmax(torch.tensor(p_logits), 1); q = torch.softmax(torch.tensor(q_logits), 1)
    return float((p * (p.log() - q.log())).sum(1).mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--donor-model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--recv-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="bfloat16 halves the RAM: 2 models of 1.5B do not fit a 7 GB runner in fp32")
    ap.add_argument("--donor-layer", type=int, default=16)
    ap.add_argument("--recv-layers", type=int, nargs="+", default=[8, 12, 16, 20])
    ap.add_argument("--inject-n", type=int, default=60)
    ap.add_argument("--out", default="plato_key_results.json", help="output JSON name (models job runs several pairs)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    dt = torch.float32 if a.dtype == "float32" else torch.bfloat16
    # the cache key must carry the model: a 1.5B run must never silently reuse 0.5B states
    tag_d = a.donor_model.split("/")[-1]
    tag_r = a.recv_model.split("/")[-1]

    tok = AutoTokenizer.from_pretrained(a.recv_model)
    tok.pad_token = tok.pad_token or tok.eos_token
    texts = corpus(a.n)
    print(f"{len(texts)} anchors", flush=True)
    ntr = len(texts) * 4 // 5
    test = texts[ntr:ntr + a.inject_n]

    # ---- phase 1: donor only, then free it (memory: one model at a time)
    donor = AutoModelForCausalLM.from_pretrained(a.donor_model, dtype=dt).eval()
    t0 = time.time()
    A = states_multi(donor, tok, texts, [a.donor_layer],
                     cache=OUT / f"states_{tag_d}_n{len(texts)}_L{a.donor_layer}.npz")[a.donor_layer]
    A_t = states_multi(donor, tok, test, [a.donor_layer],
                       cache=OUT / f"states_{tag_d}_test{len(test)}_L{a.donor_layer}.npz")[a.donor_layer]
    Dlog = logits_at(donor, tok, test)
    print(f"donor states {A.shape} in {time.time()-t0:.0f}s", flush=True)
    del donor
    import gc; gc.collect()

    # ---- phase 2: receiver only; fitting is pure numpy on the cached donor states
    recv = AutoModelForCausalLM.from_pretrained(a.recv_model, dtype=dt).eval()
    results = []
    Bs = states_multi(recv, tok, texts, sorted(set(a.recv_layers + [a.recv_layers[0]])),
                      cache=OUT / f"states_{tag_r}_n{len(texts)}.npz")
    for L in a.recv_layers:
        B = Bs[L]
        R, s = procrustes(A[:ntr], B[:ntr])
        base = r2(A[ntr:], B[ntr:], np.eye(A.shape[1]), 1.0)
        fit = r2(A[ntr:], B[ntr:], R, s)
        rng = np.random.default_rng(a.seed)
        Q, _ = np.linalg.qr(rng.standard_normal((A.shape[1], A.shape[1])))
        ctrl = r2(A[ntr:], B[ntr:], Q, s)
        print(f"L{L:>2}: R2 identity {base:6.3f}  fitted {fit:6.3f}  random {ctrl:6.3f}  s={s:.3f}", flush=True)
        results.append({"recv_layer": L, "r2_identity": float(base), "r2_fit": float(fit),
                        "r2_random": float(ctrl), "scale": float(s)})

    best = max(results, key=lambda r: r["r2_fit"])
    L = best["recv_layer"]
    B = Bs[L]
    R, s = procrustes(A[:ntr], B[:ntr])
    Rlog = logits_at(recv, tok, test)
    Ilog = logits_at(recv, tok, test, inject=(R, s, A_t), layer=L)
    rng = np.random.default_rng(a.seed)
    Q, _ = np.linalg.qr(rng.standard_normal((A.shape[1], A.shape[1])))
    Clog = logits_at(recv, tok, test, inject=(Q, s, A_t), layer=L)
    # identity injection is the control that matters: at equal depth the two models already align,
    # so a fitted key must beat "inject the donor state unchanged" to be worth anything.
    Idlog = logits_at(recv, tok, test, inject=(np.eye(A.shape[1]), 1.0, A_t), layer=L)
    print(f"\nbest pair: donor L{a.donor_layer} -> receiver L{L}, {len(test)} sentences", flush=True)
    print(f"top-1 agreement with donor: baseline {agreement(Rlog, Dlog):.3f}  injected {agreement(Ilog, Dlog):.3f}  identity {agreement(Idlog, Dlog):.3f}  random-R {agreement(Clog, Dlog):.3f}")
    print(f"KL(donor || receiver):      baseline {kl(Dlog, Rlog):.3f}  injected {kl(Dlog, Ilog):.3f}  identity {kl(Dlog, Idlog):.3f}  random-R {kl(Dlog, Clog):.3f}")
    print(f"KL(receiver || donor):      baseline {kl(Rlog, Dlog):.3f}  injected {kl(Ilog, Dlog):.3f}  identity {kl(Idlog, Dlog):.3f}  random-R {kl(Clog, Dlog):.3f}")
    summary = {"donor_model": a.donor_model, "recv_model": a.recv_model, "dtype": a.dtype,
               "donor_layer": a.donor_layer, "recv_layer": int(L), "n_test": len(test),
               "top1_baseline": float(agreement(Rlog, Dlog)), "top1_injected": float(agreement(Ilog, Dlog)),
               "top1_identity": float(agreement(Idlog, Dlog)), "top1_random": float(agreement(Clog, Dlog)),
               "kl_d_r_baseline": float(kl(Dlog, Rlog)), "kl_d_r_injected": float(kl(Dlog, Ilog)),
               "kl_d_r_identity": float(kl(Dlog, Idlog)), "kl_d_r_random": float(kl(Dlog, Clog)),
               "kl_r_d_baseline": float(kl(Rlog, Dlog)), "kl_r_d_injected": float(kl(Ilog, Dlog)),
               "kl_r_d_identity": float(kl(Idlog, Dlog)), "kl_r_d_random": float(kl(Clog, Dlog))}
    (OUT / a.out).write_text(json.dumps({"layers": results, "best": best, "injection": summary}, indent=1))

if __name__ == "__main__":
    main()
