# brainlab - an honesty lab for small LLMs

[![CI](https://github.com/bahira/brainlab/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/brainlab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/bahira/brainlab/blob/master/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![CPU](https://img.shields.io/badge/compute-CPU%20only-lightgrey.svg)](#)
[![Qwen2.5-0.5B](https://img.shields.io/badge/model-Qwen2.5--0.5B-orange.svg)](#)
[![artifacts](https://img.shields.io/badge/results-validated%20JSON%20artifacts-brightgreen.svg)](docs/REPORT.md)

Direction surgery, cross-model state transfer and honest evaluation on Qwen2.5-0.5B, on CPU.

This is the *decision chain* around a result: a certified eval gate, a power table, controls (identity, random rotation, permutation, determinism), abliteration and weight surgery - and every result goes through a validated JSON artifact. `docs/REPORT.md` is generated from those artifacts, never hand-written.

The machine is a 2-core i7-7660U, CPU only, and that is part of the point: every experiment has to fit in < 3 h and leave a reproducible artifact, or it does not enter the plan.

## Quick start

~~~
pip install numpy omega-inference       # model-free checks
python gate.py --demo                   # certified A vs B decision
python power.py                         # how many prompts to detect an effect
python tests_xpv4.py                     # exact top-k index vs brute force
powershell -ExecutionPolicy Bypass -File repro.ps1   # all fast checks, in order
~~~

Model experiments need the model stack:

~~~
pip install numpy torch transformers xenocodec
python plato_key_real.py --n 700 --donor-layer 16 --recv-layers 4 8 12 16 20 --inject-n 60
python ablate.py --mode ablate          # direction surgery + refusal / perplexity eval
~~~

## Dashboard

Every number below comes from a validated artifact or a generated report entry, not from this file.

| Metric | Value |
| --- | --- |
| Artifacts in the report | **36**, 36 valid, 0 invalid |
| Certified gate precision, when it fires | **100%** (1 error in 800) |
| Certified gate abstention rate | **25 - 40%** |
| Paired bootstrap coverage at n=8 (95% target) | **88.8%** - it under-covers |
| Power at 8 prompts, 20% / 30% effect | **0.1% / 1.1%** |
| Power at 40 prompts, 20% effect | **83.8%** |
| Q8 `pshufb` vs `i32gather` LUT | **1.48x** (0.66 -> 0.98 Gweight/s), bit-identical |
| XENO_Q6 relative L2 error, equal bit budget | **10.96% / 35.80%** (gaussian / outliers) vs **2.19% / 3.49%** for 6-bit per-block |
| Local corpus | 20 conversations, 454 messages, **203,216 tokens** |

Read the first block as one sentence: a benchmark over 8 prompts has no statistical power, and the gate that knows this refuses to certify the noise regime instead of guessing.

## Showcase

### What the gate does

`gate.py` decides "A beats B" with an exact integer argmax certificate on margins (`omega-inference`), and falls back on a paired bootstrap when the certificate cannot fire. The calibration harness (`calib_gate.py`) scores both against the known effect:

- certificate: **100% correct when it fires**, abstains 25-40% of the time;
- bootstrap: 88.8% coverage at n=8 for a 95% target - under-covered at small n.

### Negative results, kept

| Negative | What it shows |
| --- | --- |
| `ablate-layer23-null` | real weight edit (2.88% / 3.29% Frobenius), refusal unchanged 0.875 -> 0.875, ppl 4.629 -> 4.626 - a null result, not a bug |
| XENO_Q6 | not a Q6 at an equal bit budget: the bit allocation (4 exponent, 1 mantissa), not the escape path, is the cause |
| local kernel ridge | loses to global ridge on a spiral - but the global model is uncomputable at 1M points |

## What is in here

| file | what it does |
| --- | --- |
| `artifacts.py` / `report.py` | every result is a validated JSON artifact; `docs/REPORT.md` is generated from them, never hand-written |
| `gate.py` | certified pairwise eval gate (`omega-inference` exact integer certificates) with a paired-bootstrap fallback; the noise regime is never certified |
| `calib_gate.py` | measures the gate: certificate coverage/abstention vs bootstrap false positives |
| `power.py` | how many prompts are needed to detect a given refusal change (McNemar exact) |
| `controls.py` | noise floor, dimension-permutation control, bit-for-bit determinism |
| `plato_key_real.py` | fits an orthogonal rotation + scale between two models' hidden states (Plato's Key) and injects the mapped donor state into the receiver, with identity and random-rotation controls |
| `transfer.py` | the same fit, square or rectangular (d_donor != d_receiver), with a synthetic self-test |
| `ablate.py` | computes a behavior direction per layer and ablates / adds / steers it, then evaluates refusal rate and perplexity |
| `xpv4_index.py` | exact blocked top-k index (dual box/ball bounds, signed outward rounding, masked queries, certified tail e^-28, Neff, kernel-covariance gradient, certified ln Z bracket, exact top-k), checked against brute force in CI at 1M keys |
| `kernel_local.py` | local kernel ridge on the exact top-M frontier; kept negative (loses to global ridge on a spiral, but global is uncomputable at 1M) |
| `omp_rff.py` | OMP over 100k random features, exact argmax via the index at every step, ridge refit, random-neuron control (15x) |
| `plato_adjoint.py` | adjoint of Plato's Key (port of `xpv4-plato-telepathy`, D=64/128), zero reconstruction of the donor index |
| `gibbs_pauli.py` | Gibbs / ground state over 2^20 Pauli-Z vertices against the closed form and brute force (port of `xpv4-quantum-d128`) |
| `sparse_qsim.py` | sparse state-vector simulation reproduced from `xeno-quantum`: Hadamard wall (no compression), pruned Grover with a certified error bound |
| `text_corpus.py` | repo-local text corpus so every script runs offline and on CI |
| `sft/` | extraction of local OpenCode logs (20 conversations, 203k tokens), corpus analysis, LoRA SFT script |
| `bench-pshufb.patch`, `bench-q8dot.c` | the measured `i32gather` -> `pshufb` LUT port for the XENO Q8 GGML kernel (1.48x, bit-identical) |
| `acceptance_gate.py` | statistical acceptance gate verifying improvements exceed noise controls (`ec442cd`, `9/9` pytest) |
| `data_hygiene_gate.py` | pure-stdlib Model Specializer data hygiene & anti-leakage gate (`2b06c82`, pre-dedup contamination detection, group-disjoint split, `<1%` skew `accuracy` veto, anti-mock eval verifier, `7/7` pytest) |
| `loop_retrofit_gate.py` | pure-stdlib `LoopRetrofitGate` (`038fc42`, zero-init identity, compute-matched `--twin` control with exact paired t-test/binomial sign test, Ouro-style depth safety floor, rollout/learner parity with bounded Jeffreys KL, `29/29` combined pytest) |

## Ground rules

Every claim gets a control: identity map, random rotation, or before/after on the same eval set. A number that does not move outside the control is reported as noise, not as an effect. Negative results stay in the repo.

## Honest Limits

- **Pre-existing `kernels` CI failure**: `.github/workflows/ci.yml` job `kernels` currently fails when applying `bench-pshufb.patch` against `bahira/xeno-llamacpp` (`error: patch failed: xeno_ggml_types.h:103`); the pure-stdlib `fast` job passes on every push.
- **No GPU / model download in default CI**: `models` runs only via manual `workflow_dispatch`.
- **Governance gates scope**: `acceptance_gate.py`, `data_hygiene_gate.py`, and `loop_retrofit_gate.py` validate supplied metrics/predictions/splits offline; they do not execute training runs themselves.

## Docs

- [`docs/PLAN-TOP10.md`](docs/PLAN-TOP10.md) - the lab plan, 10 must-haves with kill criteria
- [`docs/TOP25-TOP50.md`](docs/TOP25-TOP50.md) - the 50-item backlog, honesty-labelled (`S` standard, `V` variant, `N` unprecedented to my knowledge)
- [`docs/FINDINGS.md`](docs/FINDINGS.md) - what has actually been established, each line backed by a measurement
- [`docs/STATUS.md`](docs/STATUS.md) - state of every item
- [`docs/REPORT.md`](docs/REPORT.md) - generated from `artifacts/`

## CI

`.github/workflows/ci.yml` runs on every push: the model-free checks (`fast`) and the XENO kernel build with the pshufb patch applied (`kernels`). The `models` job (Qwen experiments) is manual (`workflow_dispatch`) because it downloads a model and takes tens of minutes.

## Ecosystem

Part of a four-repo pipeline (superspear -> SpearVM -> brainlab -> experiments): **superspear** *discovers* closed-form kernels, **SpearVM** *runs* them on CPU, **brainlab** *measures* models honestly, **experiments** *publishes* every result. See [SYNERGIES.md](SYNERGIES.md); siblings: [SpearVM](https://github.com/bahira/SpearVM), [experiments](https://github.com/bahira/experiments), [superspear](https://github.com/bahira/superspear).
