# Survey index of `C:\Users\Yuri\Desktop\PROMPTS`

51 files read in full by 4 subagents across 6 parts; every "validated" quote is what the file itself reports, nothing was re-executed. Verdict counts:

| part | files | KEEP | MAYBE | SLOP |
|---|---|---|---|---|
| 1 (XENO dynamics, privacy, finance, geometry) | 9 | 7 | 2 | 0 |
| 2 (XENO/XPv4 papers) | 9 | 6 | 4 | 0 |
| 3 (research prompts: protein, tensor, qubit, retrieval) | 10 | 7 | 3 | 0 |
| 4 (fablecustom, RADIANCE, spectral, retrieval, kernel ridge) | 9 | 6 | 3 | 0 |
| 5 (SPEAR family) | 5 | 1 | 4 | 0 |
| 6 (MIRACULUS, sentinel personas, testpaper, TRIPLEHELIX, COPYQWEN) | 8 | 3 | 1 | 4 |
| **total** | **51** | **30** | **17** | **4** |

SLOP (all in part 6): `SENTINELPROMPT.txt`, `sentinelv2.txt`, `XENOPROMPTS.txt`, `prompts.txt` - personas and directives, no method or result.

Cross-part patterns, checked against the files when a sample was verifiable:
- The recurring substrate is XPv4: a ~1M-key block index with dual bounds, exact O1/O2, masked queries. That is what was integrated (`xpv4_index.py`, `kernel_local.py`, `omp_rff.py`).
- Repeated reuse of two primitives: outward-rounded signed bounds, and exact tail pruning with a certified cutoff.
- Weakest evidence patterns: injected-anomaly validation (circular), claimed exactness without a brute-force control (`XENO-FMM-64D` `r = 0.0000`), and audits that print a claimed precision instead of computing it (`testpaper.txt` WGS-84, confirmed by reading the script: it computes `s_spear` and never compares it to Vincenty).
- Duplication: the lattice-Fisher paper appears 3 times inside `fulloptimizationspear.txt` (grep-confirmed).

Full notes: `part1.md` ... `part6.md` in this directory. Synthesis: `docs/PROMPTS-SYNTHESIS.md`.
