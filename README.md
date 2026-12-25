<div align="center">

# `brainlab`

**An Honesty Lab for Small LLMs — Certified Eval Gates, Direction Surgery & Cross-Model State Transfer on CPU**

[![CI](https://github.com/bahira/brainlab/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/brainlab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![CPU](https://img.shields.io/badge/compute-CPU%20only-lightgrey.svg)](#)
[![Qwen2.5-0.5B](https://img.shields.io/badge/model-Qwen2.5--0.5B-orange.svg)](#)
[![artifacts](https://img.shields.io/badge/results-validated%20JSON%20artifacts-brightgreen.svg)](docs/REPORT.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/bahira/brainlab/blob/master/LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Quickstart](#quick-start)** · **[Architecture](#architecture)** · **[Dashboard](#dashboard)** · **[Negative Results](#negative-results-kept)** · **[Honest Limits](#honest-limits)** · **[Observatory (20 Sites)](#xeno-20-site-ecosystem-observatory)**

</div>

---

Direction surgery, cross-model state transfer, and honest evaluation on `Qwen2.5-0.5B`, on CPU. This is the *decision chain* around a result: a certified eval gate, a power table, controls (identity, random rotation, permutation, determinism), abliteration, and weight surgery — and every result goes through a validated JSON artifact. `docs/REPORT.md` is generated from those artifacts, never hand-written.

Target rig: 2-core i7-7660U, CPU only. Every experiment must fit in `< 3 h` and leave a reproducible artifact.

## Architecture

```mermaid
flowchart LR
    EXP["ablate.py · plato_key_real.py<br/>omp_rff.py · xpv4_index.py"] --> CTRL["controls.py · power.py<br/>noise floor · permutation · determinism"]
    CTRL --> GATE["gate.py · acceptance_gate.py<br/>data_hygiene_gate.py · loop_retrofit_gate.py"]
    GATE --> ART["artifacts.py<br/>36 validated JSON artifacts"]
    ART --> REP["report.py → docs/REPORT.md<br/>(never hand-written)"]
```

## Quick Start

```bash
pip install numpy omega-inference       # model-free checks
python gate.py --demo                   # certified A vs B decision
python power.py                         # how many prompts to detect an effect
python tests_xpv4.py                     # exact top-k index vs brute force
powershell -ExecutionPolicy Bypass -File repro.ps1   # all fast checks, in order
```

Model experiments need the model stack:

```bash
pip install numpy torch transformers xenocodec
python plato_key_real.py --n 700 --donor-layer 16 --recv-layers 4 8 12 16 20 --inject-n 60
python ablate.py --mode ablate          # direction surgery + refusal / perplexity eval
```

## Dashboard

Every number comes from a validated artifact or generated report entry:

| Metric | Value |
| :--- | :--- |
| Artifacts in the report | **`36`**, `36` valid, `0` invalid |
| Certified gate precision, when it fires | **`100%`** (`1` error in `800`) |
| Certified gate abstention rate | **`25 – 40%`** |
| Paired bootstrap coverage at `n=8` (`95%` target) | **`88.8%`** — it under-covers |
| Power at `8` prompts, `20% / 30%` effect | **`0.1% / 1.1%`** |
| Power at `40` prompts, `20%` effect | **`83.8%`** |
| `Q8` `pshufb` vs `i32gather` LUT | **`1.48×`** (`0.66 → 0.98 Gweight/s`), bit-identical |
| `XENO_Q6` relative L2 error, equal bit budget | **`10.96% / 35.80%`** (gaussian / outliers) vs **`2.19% / 3.49%`** for 6-bit per-block |
| Local corpus | `20` conversations, `454` messages, **`203,216` tokens** |

A benchmark over `8` prompts has no statistical power; the gate refuses to certify the noise regime instead of guessing.

## Showcase & Negative Results

`gate.py` decides "A beats B" with an exact integer argmax certificate on margins (`omega-inference`), falling back on a paired bootstrap when the certificate cannot fire (`calib_gate.py`: certificate **`100%`** correct when it fires, abstains `25–40%`; bootstrap `88.8%` coverage at `n=8` for a `95%` target).

### Negative Results, Kept

| Negative | What It Shows |
| :--- | :--- |
| `ablate-layer23-null` | Real weight edit (`2.88% / 3.29%` Frobenius), refusal unchanged `0.875 → 0.875`, ppl `4.629 → 4.626` — a null result, not a bug |
| `XENO_Q6` | Not a Q6 at equal bit budget: bit allocation (`4` exponent, `1` mantissa), not the escape path, is the cause |
| `local kernel ridge` | Loses to global ridge on a spiral — but the global model is uncomputable at `1M` points |

## What Is In Here

| File | Role |
| :--- | :--- |
| `artifacts.py` / `report.py` | Validated JSON artifacts; `docs/REPORT.md` generated from them |
| `gate.py` / `calib_gate.py` | Certified pairwise eval gate (`omega-inference`) + calibration harness |
| `power.py` / `controls.py` | Exact McNemar power table; noise floor, permutation, determinism controls |
| `plato_key_real.py` / `transfer.py` | Orthogonal rotation + scale (`Plato's Key`), square or rectangular |
| `ablate.py` | Behavior direction surgery + refusal/perplexity eval |
| `xpv4_index.py` | Exact blocked top-k index (dual box/ball, signed outward rounding, masked queries, certified `ln Z`), checked vs brute force at `1M` keys in CI |
| `kernel_local.py` / `omp_rff.py` | Local KRR (kept negative) & OMP over `100k` random features (`15×` vs random-neuron control) |
| `plato_adjoint.py` / `gibbs_pauli.py` / `sparse_qsim.py` | Adjoint Plato's Key (`D=64/128`), Gibbs over `2^20` Pauli-Z, sparse state-vector simulation |
| `text_corpus.py` / `sft/` | Offline corpus + local OpenCode log extraction (`203k` tokens) & LoRA SFT |
| `bench-pshufb.patch` / `bench-q8dot.c` | Measured `i32gather → pshufb` LUT port for XENO Q8 GGML (`1.48×`, bit-identical) |
| `acceptance_gate.py` | Statistical acceptance gate verifying improvements exceed noise controls (`ec442cd`, `9/9` pytest) |
| `data_hygiene_gate.py` | Pure-stdlib Model Specializer data hygiene & anti-leakage gate (`2b06c82`, `7/7` pytest) |
| `loop_retrofit_gate.py` | Pure-stdlib `LoopRetrofitGate` (`038fc42`, zero-init identity, `--twin` control, Ouro depth floor, Jeffreys KL, `29/29` combined pytest) |

## Ground Rules

Every claim gets a control: identity map, random rotation, or before/after on the same eval set. Anything inside the control noise floor is reported as noise. Negative results stay in the repo.

## Honest Limits

- **`kernels` CI job (`bench-pshufb.patch`):** pinned to `bahira/xeno-llamacpp` tag **`v0.1.0`** in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`# pinned: the patch targets v0.1.0; bump both together`); bumping `xeno-llamacpp` past `v0.1.0` without updating the patch will break patch application.
- **No GPU / model download in default CI:** `models` runs only via manual `workflow_dispatch` (tens of minutes).
- **Governance gates scope:** `acceptance_gate.py`, `data_hygiene_gate.py`, and `loop_retrofit_gate.py` validate supplied metrics/predictions/splits offline; they do not execute training runs themselves.

## Docs

- [`docs/PLAN-TOP10.md`](docs/PLAN-TOP10.md) · [`docs/TOP25-TOP50.md`](docs/TOP25-TOP50.md) · [`docs/FINDINGS.md`](docs/FINDINGS.md) · [`docs/STATUS.md`](docs/STATUS.md) · [`docs/REPORT.md`](docs/REPORT.md)

## XENO 20-Site Ecosystem Observatory

Part of the four-repo pipeline (`superspear` → `SpearVM` → `brainlab` → `experiments`; see [SYNERGIES.md](SYNERGIES.md)) and the 20-site Observatory:

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Silicon Studio Hub (14 zero-import WASMs) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `DS41-Fast`, `SimpleLoop` `LoopKV`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL v1.6.0` (`@packed`, `@warp_reduce`, `@kulisch`, `--cuda-graph`, `wasm32`) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent VFS (`LD_PRELOAD` / Win32 IAT) & `XVM v1`–`v6` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT, DFlash2 & LFlash | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (`AGPL-3.0-only`) | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certs + `S3` router (`Apache-2.0`) | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | `.xv v2` (`I-LZ`/`P-LZ`), `XSV1 v2`, `S6` GF(2) self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Columnar OLAP + `S7` exact `TOP-K` + `S8 PLATO-DB` | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `90` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`AGPL-3.0-only`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`AGPL-3.0-only`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |
