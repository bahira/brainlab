# Report

Generated from 4 artifact(s): 4 valid, 0 invalid.

## pshufb-lut-port

2-core i7-7660U, machine loaded by 2 model jobs; ratio measured within the same process

### results

| key | value |
|---|---|
| `ratio_pshufb_over_gather` | 1.48 |
| `gather_Gweight_s` | 0.66 |
| `pshufb_Gweight_s` | 0.98 |
| `bit_identical` | True |
| `test` | ALL CHECKS PASS |
| `avx2_vs_scalar_rel` | 9e-07 |

### controls

| key | value |
|---|---|
| `earlier_run_ratio` | 1.23 |
| `note` | absolute Gweight/s drift with machine load; the within-process ratio is the reliable number |

_git head: b6fcfae · 2026-12-13T13:39:51.364860Z_

## certified-eval-gate

gate.py --demo re-run by the auditor on 2-core CPU

### results

| key | value |
|---|---|
| `clear_A` | A>B |
| `clear_B` | B>A |
| `noise` | UNCERTIFIED |
| `noise_bootstrap` | [-0.035, 0.19] |
| `verified_by_rerun` | True |

### controls

| key | value |
|---|---|
| `control` | pure-noise regime must not be certified |
| `limit` | certificate is a worst-case box argument, conservative; margins are caller-supplied |

_git head: 5f05e81 · 2026-12-13T13:40:37.507678Z_

## ablate-layer23-null

run before the layer-range fix; superseded by the next run

### results

| key | value |
|---|---|
| `refusal_before` | 0.875 |
| `refusal_after` | 0.875 |
| `ppl_before` | 4.629 |
| `ppl_after` | 4.626 |
| `weight_rel_change_o_proj` | 0.0288 |
| `weight_rel_change_down_proj` | 0.0329 |
| `verdict` | NULL - real weight edit, no behavioural effect |

### controls

| key | value |
|---|---|
| `why` | layer chosen by argmax z, but z grows monotonically with depth -> always picks the last layer; n_eval=8 has 12.5% resolution |
| `note` | edit verified on disk: the weights did change, so this is a negative result, not a bug |

_git head: 2b5bfe7 · 2026-12-13T13:51:44.500445Z_

## corpus-dedup

Exact dups by sha256 of normalized text; near-dups greedy over 5-token shingles; token saving counted on dropped messages.

### results

| key | value |
|---|---|
| `messages` | 454 |
| `tokens_total` | 2.032e+05 |
| `exact_dup_messages` | 17 |
| `exact_dup_token_saving` | 34 |
| `near_dup_messages` | 1 |
| `near_dup_pairs_jaccard_0.8` | 1 |
| `near_dup_token_saving` | 863 |
| `total_token_saving` | 897 |
| `token_saving_pct` | 0.44 |
| `tokenizer` | Qwen2.5 tokenizer |
| `jaccard_threshold` | 0.8 |
| `shingle_tokens` | 5 |

### controls

_none_

_git head: 1650344 · 2026-12-13T14:52:04.249117Z_

