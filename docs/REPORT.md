# Report

Generated from 2 artifact(s): 2 valid, 0 invalid.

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

