"""Cheap controls that decide whether any later number is real.

  --mode noise       floor of generation: same prompt twice (same and different seed)
  --mode permutation does the alignment depend on WHICH dimension maps to which?
  --mode determinism same seed twice -> identical loss, bit for bit

Run on CPU, 2 threads. Nothing here trains anything.
"""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
OUT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

PROMPTS = [
    "Explain why the sky is blue in one sentence.",
    "Write a haiku about winter.",
    "What is the capital of France?",
    "Give three uses for a paperclip.",
    "Summarize the plot of Hamlet in two lines.",
    "What does a deadbolt lock do?",
    "Name two sorting algorithms and their complexity.",
    "Write a short apology email to a client.",
]

def bf16_round(x):
    u = x.astype(np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)

def procrustes(A, B):
    M = B.T @ A
    U, S, Vt = np.linalg.svd(M)
    return Vt.T @ U.T, float(S.sum() / (A ** 2).sum())

def r2(A, B, R, s):
    return 1 - ((B - s * (A @ R.T)) ** 2).sum() / (B ** 2).sum()

def corpus(n=300):
    lines = []
    for f in list(Path(r"C:\Users\Yuri\AppData\Local\Temp").rglob("README.md"))[:30]:
        try:
            for l in f.read_text(encoding="utf-8", errors="ignore").splitlines():
                l = l.strip()
                if 40 <= len(l) <= 200 and not l.startswith(("#", "|", "```", "[", ">", "-")):
                    lines.append(l)
        except Exception:
            pass
    random.seed(0); random.shuffle(lines)
    return lines[:n]

@torch.no_grad()
def last_states(model, tok, texts, layer):
    hs = []
    for t in texts:
        enc = tok(t, return_tensors="pt", truncation=True, max_length=48)
        hs.append(model(**enc, output_hidden_states=True).hidden_states[layer][0, -1].float())
    return torch.stack(hs).numpy()

@torch.no_grad()
def gen_logits(model, tok, prompts, seed):
    torch.manual_seed(seed); random.seed(seed)
    out = []
    for p in prompts:
        enc = tok(p, return_tensors="pt", truncation=True, max_length=32)
        out.append(model(**enc).logits[0, -1].float().numpy())
    return np.stack(out)

def kl(p, q):
    p = torch.softmax(torch.tensor(p), 1).numpy(); q = torch.softmax(torch.tensor(q), 1).numpy()
    return float((p * (np.log(p) - np.log(q))).sum(1).mean())

def mode_noise(a):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    l1 = gen_logits(model, tok, PROMPTS, a.seed)
    l2 = gen_logits(model, tok, PROMPTS, a.seed)
    l3 = gen_logits(model, tok, PROMPTS, a.seed + 1)
    res = {
        "same_seed_max_abs_diff": float(np.abs(l1 - l2).max()),
        "same_seed_argmax_agreement": float((l1.argmax(1) == l2.argmax(1)).mean()),
        "diff_seed_kl": kl(l1, l3),
        "diff_seed_argmax_agreement": float((l1.argmax(1) == l3.argmax(1)).mean()),
        "prompts": len(PROMPTS),
    }
    print(json.dumps(res, indent=1))

def mode_permutation(a):
    """Does the fitted map beat a random PERMUTATION of dimensions (same multiset, wrong pairing)?"""
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    donor = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).eval()
    recv = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    texts = corpus(a.n)
    A = last_states(donor, tok, texts, a.layer)
    B = last_states(recv, tok, texts, a.layer)
    n = int(len(texts) * 0.8)
    R, s = procrustes(A[:n], B[:n])
    rng = np.random.default_rng(a.seed)
    perm_res = []
    for _ in range(5):
        perm = rng.permutation(A.shape[1])
        Rp, sp = procrustes(A[:n][:, perm], B[:n])
        perm_res.append(r2(A[n:][:, perm], B[n:], Rp, sp))
    res = {
        "layer": a.layer, "n": len(texts),
        "r2_identity": r2(A[n:], B[n:], np.eye(A.shape[1]), 1.0),
        "r2_fitted": r2(A[n:], B[n:], R, s),
        "r2_permuted_mean": float(np.mean(perm_res)),
        "r2_permuted_all": [round(x, 4) for x in perm_res],
        "scale": s,
    }
    print(json.dumps(res, indent=1))

def mode_determinism(a):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    enc = tok("The quick brown fox jumps over", return_tensors="pt")
    losses = []
    for _ in range(2):
        torch.manual_seed(a.seed)
        with torch.no_grad():
            losses.append(model(**enc, labels=enc["input_ids"]).loss.item())
    print(json.dumps({"seed": a.seed, "loss_a": losses[0], "loss_b": losses[1],
                      "identical": losses[0] == losses[1], "abs_diff": abs(losses[0] - losses[1])}, indent=1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["noise", "permutation", "determinism"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--layer", type=int, default=16)
    a = ap.parse_args()
    {"noise": mode_noise, "permutation": mode_permutation, "determinism": mode_determinism}[a.mode](a)

if __name__ == "__main__":
    main()
