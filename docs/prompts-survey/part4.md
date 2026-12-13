# Prompts survey — part 4

Scope: 9 files in `C:\Users\Yuri\Desktop\PROMPTS\`. Read fully; no code run.

## fablecustom.md
- Question: Full Claude chat system prompt (product info, artifacts, search, copyright, tool schemas).
- Validated content: none (prompt only).
- Reusable for brainlab:
  - Certified eval gate: its `self_check_before_responding` pattern (explicit pass/fail checklist before emitting) is a ready-made shape for a pre-declaration gate in eval reports.
  - Controls: the preferences examples (apply vs not apply, with rationale) show a clean labeled-contrast format for judging whether a rule fires.
- Verdict: MAYBE — product prompt, no research content, but the self-check and labeled-example structure is reusable prompt engineering.

## Program-Synth.md
- Question: Retrieve noisy symbolic expressions from a 1M-AST library by 64D semantic fingerprints, plus greedy residual pursuit for out-of-library targets.
- Validated content: "recovers ... #777123 in 0.499 ms while opening only 0.9735% of chunks"; "reduces signal MSE by 195× (0.1244 -> 0.00121 -> 0.000638) in 0.72 ms"; "985.33 ms build for 1,048,576 ASTs"; "ASAN/UBSAN rc = 0".
- Reusable for brainlab:
  - Retrieval indexing: evaluate every candidate on a fixed probe set to get a behavior vector, then index it — directly applicable to indexing model/checkpoint behaviors in brainlab's retrieval index.
  - Kernel methods: the residual re-query (`r = Q - K_A`) is a cheap 2-step matching pursuit; useful wherever brainlab needs a fast sparse approximation before an exact pass.
  - Controls: its explicit admission that greedy pursuit is not exhaustive (Step 2 only ~1.9×) is a good honesty template for reporting approximate search.
- Verdict: KEEP — concrete, measured, and the fingerprint-then-retrieve pattern transfers.

## RADIANCE.md
- Question: Deterministic zero-variance caustic radiance gather over 1M surfels as an exact Gaussian kernel Softmax with certified tail cutoff.
- Validated content: "opens an average of 6.297% of chunks"; "0.35–1.02 ms per surface-hit query"; "6.05e-08 RGB error" vs FP64 oracle; "zero Monte Carlo variance across repeated runs".
- Reusable for brainlab:
  - CPU kernels: the certified `e^-28` tail cutoff turns an approximate softmax into an exact one with a provable bound; reusable in brainlab's O2 softmax kernel.
  - Kernel methods: reporting `ln Z` alongside the normalized expectation gives a free density readout from the same pass.
  - Retrieval indexing: per-block AABB bounds on chunk centroids is the same pruning scheme brainlab's BVH index uses; the measured opening fraction is a useful baseline.
- Verdict: KEEP — exactness-vs-oracle and pruning fractions are properly reported.

## Repulsive Partition-Function Ascent (.md
- Question: Invert Hopfield descent into repulsive ascent (`-∇ ln Z`) on S^63 to find out-of-distribution voids among 1M stored patterns.
- Validated content: "expands 7.92× (0.1646 -> 1.3039)"; "log-density drops from +9.13 to -7.91"; "96.9% -> 100.0% of chunks (9.08 -> 201.57 ms/step)".
- Reusable for brainlab:
  - Controls: this is essentially an OOD-probe experiment; the probe-distance vs log-density trace is a reusable diagnostic for brainlab's embedding-space coverage.
  - Kernel methods: documents the pruning boundary — in empty interstitial space the bound prunes nothing, so cost collapses to full scan; a caveat any O2-based method should state.
- Verdict: MAYBE — the negative finding (pruning degrades to 100% opening) is the useful part; the ascent itself is a small demo.

## Spectral Heat-Kernel Forensics for Detec.md
- Question: Index 1M NetLSD 64D heat-kernel trace signatures and use O1/O2 queries to isolate cyclic money-laundering subgraphs.
- Validated content: "legitimate hub ... ln Z = 12.80, N_eff = 627,883.1"; "cyclic laundering query ... ln Z = 2.30, N_eff = 10.0"; "identifies exact injected ring #1048572 in 0.09 ms"; "1,076.69 ms BVH build".
- Reusable for brainlab:
  - Spectral methods: `h(τ) = Tr(e^{-τL})` over 64 log-spaced τ is a label-free, isometry-invariant graph fingerprint; directly usable as a key for weight-matrix or activation-graph structure.
  - Retrieval indexing: same fingerprint-then-index pipeline as Program-Synth, here on spectral features.
  - Controls: weak point to fix, not copy — the 10 anomalies are injected by the authors, so "N_eff = 10.0 exact" is near-tautological; brainlab should validate on held-out or real labeled data.
- Verdict: MAYBE — spectral fingerprint is reusable; the anomaly validation is circular.

## Sub-11 ms Exact Retrieval and Histogram Softmax over 1.074 Billion Residual-Quantized Vectors in 1 GiB RAM.md
- Question: Exact nearest-neighbor and exact softmax over 2^30 residual-quantized 64D vectors held in 1 GiB.
- Validated content: "Verified exact to 1.78e-15 (m_best) and 1.63e-13 (ln Z)"; "opens 1 / 65,536 buckets (0.002%) in 10.39 ms"; "N = 2^30 ... in 1.00 GiB of code storage"; "ASAN/UBSAN clean".
- Reusable for brainlab:
  - Retrieval indexing: coarse bucket + shared residual codebook + 256-bit presence mask scanned with ctz is a concrete, memory-lean index layout for brainlab's retrieval experiments.
  - CPU kernels: the 256-bin byte histogram reduces 16,384 `exp()` calls to ≤256 weighted terms — directly portable to the O2 softmax inner loop.
  - XENO BF16 codec: a worked example of exactness-tracking under 1-byte quantization, including the explicit "not lossless FP32" caveat.
- Verdict: KEEP — exactness checks against raw O(N) and a clear compression caveat.

## Sub-Millisecond Bayesian Hypocenter Inve.md
- Question: Bayesian hypocenter posterior inversion over 1M pre-computed travel-time vectors when stations drop out, using active-mask AABB-L2 pruning.
- Validated content: "recovers the full Bayesian posterior mean and standard deviations in 0.42–1.05 ms"; "4.26e-14 vs. FP64 brute force"; "0.708%–6.316% chunks opened"; "Lat: -73.2 -> -11.5 km".
- Reusable for brainlab:
  - Retrieval indexing: the core result is a masked distance bound `Σ_{s∈A} max(0, L[s]-Q_s, Q_s-U[s])²` that marginalizes missing dimensions exactly with zero index rebuild.
  - Controls: the demonstrated failure mode (zero-filling missing dims biases toward small-norm entries) is a clean, quantified bias-control experiment worth copying whenever brainlab handles partial embeddings.
  - Power analysis: reports posterior mean ± σ against known truth, not just a point estimate.
- Verdict: KEEP — exact marginalization argument plus oracle agreement.

## Zero-Epoch Local Kernel Ridge Regression.md
- Question: Compare zero-epoch local learners (RBF kernel ridge, Boltzmann classifier) built on exact BVH neighbor extraction against Adam-trained MLPs.
- Validated content: "Test MSE 0.00619 in 7.86 ms/query"; "O2 Nadaraya–Watson averaging (0.01304)"; "Adam ReLU MLP (0.04238, 6.9× lower error)"; "100.0% (64/64) ... vs. 90.6% (58/64)".
- Reusable for brainlab:
  - Kernel methods: solve `(K_SS + λI)α = y_S` on the top-M frontier only — a template for cheap local kernel fits in brainlab.
  - Retrieval indexing: frontier extraction doubles as exact top-K retrieval; the spiral benchmark is a reusable non-linear-separability test.
  - Controls: compares against two baselines (NW averaging and MLP) rather than one.
  - Caveat: the 256-candidate scan cap means top-K is not exact yet; the author says so.
- Verdict: KEEP — measured comparisons with baselines and an honest implementation limit.

## Zero-MCMC Exoplanet Transmission Retriev.md
- Question: Millisecond Bayesian atmospheric retrieval over 1M radiative-transfer spectra under saturated detector bands, via active-mask dual BVH.
- Validated content: "log[CH4] off by >1 dex (-3.20 vs. -2.12)"; "Teq off by 437 K (816 K vs. 1253 K)"; "reduces chunk opening 12.7× (14.77% -> 1.16%)"; "1.26 ms (4.23e-05 vs. FP64 oracle)".
- Reusable for brainlab:
  - Controls: quantifies the zero-fill bias as a controlled A/B (zero-pad vs active mask) with the physical consequence in parameter units.
  - Retrieval indexing: masked AABB pruning again, here with dual masks (saturated channels + missing bands).
  - Certified eval gate: oracle-error figure (4.23e-05) is reported alongside the speedup rather than instead of it.
  - Note: the file also contains a duplicate copy of the repulsive-ascent paper appended after the reference list.
- Verdict: KEEP — the bias demonstration is the strongest part; reusable as a partial-data control.

## Cross-file summary
- Recurring substrate: XPv4 (BVH + `UB_ball,L2` bound + O1/O2 queries), ~1M keys, 64D.
- Two ideas recur and are genuinely reusable: exact tail pruning with a certified bound, and masked distance bounds for missing dimensions.
- Weakest validations: injected-anomaly AML (circular) and the small repulsive-ascent demo.
