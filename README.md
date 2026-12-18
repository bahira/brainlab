# brainlab

[![CI](https://github.com/bahira/brainlab/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/brainlab/actions/workflows/ci.yml)

Direction surgery, cross-model state transfer and honest evaluation on Qwen2.5-0.5B, on CPU.

## What is in here

| file | what it does |
|---|---|
| `artifacts.py` / `report.py` | every result is a validated JSON artifact; `docs/REPORT.md` is generated from them, never hand-written |
| `gate.py` | certified pairwise eval gate (`omega-inference` exact integer certificates) with a paired-bootstrap fallback; the noise regime is never certified |
| `calib_gate.py` | measures the gate: certificate coverage/abstention vs bootstrap false positives |
| `power.py` | how many prompts are needed to detect a given refusal change (McNemar exact) |
| `controls.py` | noise floor, dimension-permutation control, bit-for-bit determinism |
| `plato_key_real.py` | fits an orthogonal rotation + scale between two models' hidden states (Plato's Key) and injects the mapped donor state into the receiver, with identity and random-rotation controls |
| `transfer.py` | the same fit, square or rectangular (d_donor != d_receiver), with a synthetic self-test |
| `ablate.py` | computes a behavior direction per layer and ablates / adds / steers it, then evaluates refusal rate and perplexity |
| `text_corpus.py` | repo-local text corpus so every script runs offline and on CI |
| `sft/` | extraction of local OpenCode logs (20 conversations, 203k tokens), corpus analysis, LoRA SFT script |
| `bench-pshufb.patch`, `bench-q8dot.c` | the measured `i32gather` -> `pshufb` LUT port for the XENO Q8 GGML kernel (1.48x, bit-identical) |

## Docs

- `docs/PLAN-TOP10.md` - the lab plan, 10 must-haves with kill criteria
- `docs/TOP25-TOP50.md` - the 50-item backlog, honesty-labelled (`S` standard, `V` variant, `N` unprecedented to my knowledge)
- `docs/FINDINGS.md` - what has actually been established, each line backed by a measurement
- `docs/STATUS.md` - state of every item
- `docs/REPORT.md` - generated from `artifacts/`

## Ground rules

Every claim gets a control: identity map, random rotation, or before/after on the same eval set.
A number that does not move outside the control is reported as noise, not as an effect.
Negative results stay in the repo.

## CI

`.github/workflows/ci.yml` runs on every push: the model-free checks (`fast`) and the XENO kernel
build with the pshufb patch applied (`kernels`). The `models` job (Qwen experiments) is manual
(`workflow_dispatch`) because it downloads a model and takes tens of minutes.

## Ecosystem

Part of a four-repo pipeline (superspear -> SpearVM -> brainlab -> experiments). See [SYNERGIES.md](SYNERGIES.md); siblings: [SpearVM](https://github.com/bahira/SpearVM), [brainlab](https://github.com/bahira/brainlab), [experiments](https://github.com/bahira/experiments), [superspear](https://github.com/bahira/superspear).
