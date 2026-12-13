"""Numbers that decide the training recipe: sequence length, epochs, which sessions to drop."""
import json, collections
from pathlib import Path
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
tok = Tokenizer.from_file(str(next(Path(r"C:\Users\Yuri\.cache\huggingface\hub").glob(
    "models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/tokenizer.json"))))
rows = [json.loads(l) for l in open(HERE / "dataset.jsonl", encoding="utf-8")]

lens, per_role, per_conv = [], collections.Counter(), []
for r in rows:
    tot = 0
    for m in r["messages"]:
        n = len(tok.encode(m["content"]).ids)
        lens.append(n); per_role[m["role"]] += n; tot += n
    per_conv.append((tot, r["session"]))

lens.sort(); per_conv.sort(reverse=True)
q = lambda p: lens[int(p * (len(lens) - 1))]
print(f"messages {len(lens)}  tokens {sum(lens):,}")
print(f"per message: p50 {q(.5):,}  p90 {q(.9):,}  p99 {q(.99):,}  max {lens[-1]:,}")
print(f"tokens by role: " + ", ".join(f"{k}={v:,}" for k, v in per_role.items()))
print("largest conversations:", [(c, s[:12]) for c, s in per_conv[:3]])
print("smallest conversations:", [(c, s[:12]) for c, s in per_conv[-3:]])
for L in (128, 256, 512):
    fit = sum(1 for n in lens if n <= L)
    print(f"messages that fit in {L} tokens: {fit}/{len(lens)} = {fit/len(lens)*100:.0f}%")
tot = sum(per_role.values())
print(f"supervised share (assistant): {per_role['assistant']/tot*100:.0f}%")
print(f"tokens per epoch at seq 512 (approx, all convs): {tot}")
