# Report

Generated from 1 artifact(s): 1 valid, 0 invalid.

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

