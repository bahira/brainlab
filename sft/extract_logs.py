"""Extract OpenCode session logs into an SFT-ready JSONL dataset.

Input : C:\\Users\\Yuri\\.local\\share\\opencode\\storage\\{session,message,part}
Output: dataset.jsonl  (one chat conversation per line)
        stats.txt     (what was kept, what was dropped, exact token counts)

Lazy by design: text parts only, synthetic parts dropped, consecutive same-role
messages merged, sessions without an assistant answer dropped.
"""
import json, sys, collections
from pathlib import Path

ROOT = Path(r"C:\Users\Yuri\.local\share\opencode\storage")
OUT = Path(__file__).resolve().parent
MAX_MSG_CHARS = 16000  # shortcut: per-message cap, raise if long contexts matter

def load(d):
    for f in sorted((ROOT / d).rglob("*.json")):
        try:
            yield json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue

sessions = {s["id"]: s for s in load("session")}
msgs = sorted(load("message"), key=lambda m: m.get("time", {}).get("created", 0))
parts_by_msg = collections.defaultdict(list)
for p in load("part"):
    parts_by_msg[p.get("messageID")].append(p)

part_types = collections.Counter()
for ps in parts_by_msg.values():
    for p in ps:
        part_types[p.get("type")] += 1

def text_of(m):
    out = []
    for p in sorted(parts_by_msg.get(m["id"], []), key=lambda x: x.get("time", {}).get("start", 0)):
        if p.get("type") != "text" or p.get("synthetic"):
            continue
        t = (p.get("text") or "").strip()
        if t:
            out.append(t)
    return "\n\n".join(out)[:MAX_MSG_CHARS]

conv = collections.defaultdict(list)
for m in msgs:
    t = text_of(m)
    if not t:
        continue
    role = m.get("role")
    if role not in ("user", "assistant"):
        continue
    if conv[m["sessionID"]] and conv[m["sessionID"]][-1]["role"] == role:
        conv[m["sessionID"]][-1]["content"] += "\n\n" + t
    else:
        conv[m["sessionID"]].append({"role": role, "content": t})

kept, dropped_no_answer = {}, 0
for sid, ms in conv.items():
    if not any(m["role"] == "assistant" for m in ms):
        dropped_no_answer += 1
        continue
    kept[sid] = ms

# exact token counts with the Qwen tokenizer when available
tok = None
try:
    from tokenizers import Tokenizer
    tp = next(Path(r"C:\Users\Yuri\.cache\huggingface\hub").glob("models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/tokenizer.json"))
    tok = Tokenizer.from_file(str(tp))
except Exception as e:
    print(f"tokenizer unavailable ({e}); falling back to chars/4", file=sys.stderr)

seen, lines, ntok = set(), [], 0
dupes = 0
for sid, ms in kept.items():
    key = json.dumps(ms, ensure_ascii=False)
    if key in seen:
        dupes += 1
        continue
    seen.add(key)
    if tok:
        ntok += sum(len(tok.encode(m["content"]).ids) for m in ms)
    lines.append(json.dumps({"session": sid, "messages": ms}, ensure_ascii=False))

with open(OUT / "dataset.jsonl", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

chars = sum(len(m["content"]) for ms in kept.values() for m in ms)
report = [
    f"sessions on disk        : {len(sessions)}",
    f"sessions kept           : {len(kept)}  (dropped without assistant answer: {dropped_no_answer}, duplicate: {dupes})",
    f"conversations written   : {len(lines)}",
    f"messages kept           : {sum(len(ms) for ms in kept.values())}",
    f"characters kept         : {chars:,}",
    f"tokens (Qwen tokenizer) : {ntok:,}" if tok else f"tokens (chars/4)        : {chars//4:,}",
    f"avg tokens / session    : {ntok // max(1, len(lines)):,}" if tok else "",
    "part types              : " + ", ".join(f"{k}={v}" for k, v in part_types.most_common(12)),
]
(OUT / "stats.txt").write_text("\n".join(r for r in report if r) + "\n", encoding="utf-8")
print("\n".join(r for r in report if r))
