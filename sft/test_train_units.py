"""Self-check for the SFT packing: length cap, answer truncation, session cap."""
from types import SimpleNamespace
import train_lora


class FakeTok:
    eos_token_id = 1

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True):
        return [10] * (2 * len(msgs))          # prompt grows with history

    def __call__(self, s, add_special_tokens=False):
        return SimpleNamespace(input_ids=[20] * len(s.split()))


def conv(n_pairs, words):
    m = []
    for _ in range(n_pairs):
        m += [{"role": "user", "content": "q"}, {"role": "assistant", "content": " ".join(["w"] * words)}]
    return {"session": "s", "messages": m}


tok, MAX = FakeTok(), 40
ds = train_lora.SFT([conv(3, 5)], tok, MAX)
ids, labels = ds[0]
assert len(ids) == len(labels) <= MAX, (len(ids), MAX)
assert sum(1 for x in labels if x != -100) > 0, "nothing supervised"

long = train_lora.SFT([conv(1, 200)], tok, MAX)[0]
assert len(long[0]) <= MAX, "a long answer must be truncated to fit, not dropped"
assert long[1].count(-100) < len(long[1]), "the truncated answer is still supervised"

capped = train_lora.SFT([conv(5, 5)], tok, MAX, session_cap=25)[0]
assert len(capped[0]) >= 25 and len(capped[0]) < len(train_lora.SFT([conv(5, 5)], tok, MAX)[0][0]), "session cap must stop early"

print("OK: cap, truncation and session cap behave as documented")
