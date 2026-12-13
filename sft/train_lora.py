"""LoRA SFT of Qwen2.5-0.5B-Instruct on CPU on the extracted log dataset.

Usage: python train_lora.py [--epochs 3] [--rank 16] [--max-len 512] [--limit 400]

Dataset: dataset.jsonl from extract_logs.py ({"session", "messages"} per line).
Holds out the last sessions (by file order) for validation.
"""
import argparse, json, math, random, time
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
HERE = Path(__file__).resolve().parent

def load_convs(path, limit):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows = [r for r in rows if any(m["role"] == "assistant" for m in r["messages"])]
    return rows[:limit] if limit else rows

class SFT(Dataset):
    """One conversation -> one packed sequence; only assistant spans are supervised."""
    def __init__(self, convs, tok, max_len, session_cap=0):
        self.items, self.tok, self.max_len, self.cap = convs, tok, max_len, session_cap

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        msgs = self.items[i]["messages"]
        ids, labels, prev = [], [], 0
        for k, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prompt = self.tok.apply_chat_template(msgs[:k], add_generation_prompt=True, tokenize=True)
            answer = self.tok(m["content"], add_special_tokens=False).input_ids + [self.tok.eos_token_id]
            room = self.max_len - len(prompt)
            if room < 8:                      # prompt alone is too long: stop this conversation
                break
            answer = answer[:room]            # keep the prefix of a long answer instead of dropping it
            ids += prompt[prev:] + answer
            labels += [-100] * (len(prompt) - prev) + answer
            prev = len(prompt) + len(answer)
            if self.cap and len(ids) >= self.cap:   # one giant session must not dominate the corpus
                break
        return ids, labels

def collate(batch):
    n = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), n), 0, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
    return ids, att, lab

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); random.seed(a.seed)
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(MODEL)
    convs = load_convs(HERE / "dataset.jsonl", a.limit)
    random.shuffle(convs)
    val_n = max(1, len(convs) // 10)
    train, val = convs[val_n:], convs[:val_n]

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)

    tr = DataLoader(SFT(train, tok, a.max_len), batch_size=1, shuffle=True, collate_fn=collate)
    va = DataLoader(SFT(val, tok, a.max_len), batch_size=1, collate_fn=collate)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        for i, (ids, att, lab) in enumerate(tr):
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            (out.loss / a.accum).backward()
            if (i + 1) % a.accum == 0:
                opt.step(); opt.zero_grad(); step += 1
                dt = (time.time() - t0) / step
                print(f"ep{ep} step{step} loss {out.loss.item():.4f}  {dt:.2f}s/step", flush=True)
                if a.max_steps and step >= a.max_steps:
                    break
        model.eval()
        with torch.no_grad():
            vl = [model(input_ids=i, attention_mask=m, labels=l).loss.item() for i, m, l in va]
        print(f"ep{ep} val loss {sum(vl)/len(vl):.4f}", flush=True)
        model.train()

    model.save_pretrained(HERE / "lora-adapter")
    tok.save_pretrained(HERE / "lora-adapter")
    print(f"done in {(time.time()-t0)/60:.1f} min, adapter in {HERE/'lora-adapter'}")

if __name__ == "__main__":
    main()
