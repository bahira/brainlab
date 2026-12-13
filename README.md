# brainlab

Direction surgery and cross-model state transfer on Qwen2.5-0.5B, on CPU.

| file | what it does | status |
|---|---|---|
| `plato_key_real.py` | fits an orthogonal rotation + scale between two models' hidden states (Plato's Key), injects the mapped donor state into the receiver, measures next-token agreement and KL against identity and random-rotation controls | running |
| `ablate.py` | computes a refusal/behavior direction per layer (mean last-token residual, set A minus set B), edits `o_proj`/`down_proj` (ablate or add) or steers at inference, evaluates refusal rate + perplexity before/after | written, not yet run |

## Dataset work (docs/sft)

- `extract_logs.py` -> `dataset.jsonl`: 20 conversations, 454 messages, 203,216 tokens from 30 local OpenCode sessions (10 dropped: no assistant answer).
- `train_lora.py`: LoRA SFT of Qwen2.5-0.5B-Instruct on that dataset (CPU, fp32, seq 512).

## Ground rules

Every claim gets a control: identity map, random rotation, or before/after on the same eval set.
A number that does not move outside the control is reported as noise, not as an effect.
