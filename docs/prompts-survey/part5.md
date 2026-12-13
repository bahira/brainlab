# Prompts survey — part 5 (SPEAR family)

Files read in full: SPEARpaper.txt (114 lines), spearsystemprompt.txt (73), GROUNDEDSPEAR1200ultra.txt (620), groundedspearv1000.txt (450), fulloptimizationspear.txt (1377). Skipped as instructed: X.ipynb, fable5.txt.

## SPEARpaper.txt
- Question: SPEAR v2.2 paper — symbolic policy evolution for control: architecture, four grounded experiments, stability analysis, honest limits.
- Validated content: "DLS 10–40 µs vs SPEAR 1.3–3 µs, ×8–×12 measured"; "SPEAR lock 100% vs DLS 36.6–85.3%"; "π* = −(3.1 sin θ + 1.6 θ̇), V̇ = −6.4 θ̇²"; "θ₂ plateau ~11° L∞, lifted by targeting cos θ₂"; "×300 000 flagged as projection, not measurement".
- Reusable for brainlab:
  - Certified eval gate: fitness includes 12·diss(P), the fraction of a (θ,θ̇) grid where V̇ ≤ 0, so brainlab's gate could accept a model only when its certificate holds on a grid, not on average reward; would cut false accepts in control evals.
  - Procrustes alignment: the cos θ₂ lesson (regress the variable that is affine, not the angle) suggests optimizing alignment losses in whitened coordinates rather than raw angles; would improve any Procrustes experiment on brainlab embeddings.
  - Power analysis: Chebyshev K=20 quadrature plus μ−βσ selection is a cheap variance-control scheme for experiments run with few seeds.
- Verdict: KEEP — measured numbers, a documented failure corrected, and limits stated explicitly.

## spearsystemprompt.txt
- Question: system prompt encoding the SPEAR doctrine: 6 invariants, 4-phase protocol, 6 falsification filters.
- Validated content: none (prompt only).
- Reusable for brainlab:
  - Certified eval gate: the six filters (F-RESOURCE, F-SINGULARITY, F-CONTINUITY, F-SAFETY, F-BLOAT, F-COUNTERFACTUAL) are a ready reject-list for brainlab's gate before any result is accepted.
  - Kernel methods: "Pareto Rank-0 = L∞ error vs AST/Kolmogorov size" is exactly model selection for sparse kernel expansions.
  - CPU kernels: the mandatory Amdahl decomposition (p, s, S) forces honest speedup reporting for brainlab's CPU kernels.
- Verdict: MAYBE — pure doctrine with no data, duplicated by the Ultra papers; only the falsification checklist adds value.

## GROUNDEDSPEAR1200ultra.txt
- Question: unified theory paper: 8 theorems on symplectic/Lie operators and Voronoi-Fisher geometry, 36 "breakthroughs", benchmark table, C99 kernel.
- Validated content: "Cardano 3x3 max error 1.696e-13 on 100,000 matrices"; "W1 |Δ| = 4.53e-14 exact"; "Root-E8-ZO 0.0000% error vs Gaussian 11.34%"; "AM/GM gain 2.58×–6.79× for κ∈[10²,10³]".
- Reusable for brainlab:
  - XENO BF16 codec: the Voronoi-Fisher law I(Q;R) ≈ G(Λ)V^(2/d)tr(J)/(2 ln 2) with A* = (det J)^(−1/2d)J^(1/2) gives a closed-form per-block whitening and bit-allocation rule; would improve codec rate-distortion by aligning the E8 grid to activation Fisher.
  - Procrustes alignment: A* is exactly Mahalanobis whitening, the operator inside generalized Procrustes; applying it first should reduce residual distortion by AM/GM.
  - Spectral methods: the O(1) Cardano 3×3 eigensolver removes LAPACK from hot loops.
- Verdict: MAYBE — Theorems 6–8 and the E8 decoder are reusable, but the 36-item audit is self-declared, and PSNR 319.91 dB is ε_mach·κ arithmetic, not an image measurement.

## groundedspearv1000.txt
- Question: earlier version of the same unified paper: 8 theorems, 32 breakthroughs, audit table, C99 kernel.
- Validated content: "W1 563.04× vs Sinkhorn, |Δ| = 5.5e-14"; "Cardano max error 1.696e-13"; "Mahalanobis-E8 gain 2.58×–6.79×"; "Root-E8-ZO 0.0000% vs Gaussian 11.34%".
- Reusable for brainlab:
  - XENO BF16 codec: same Voronoi-Fisher law, usable to predict residual leakage per lattice at a given bitrate.
  - CPU kernels: the E8 = D8 ∪ (D8+½) projection is a branchless C99 kernel directly usable in quantization hot loops.
  - Spectral methods: the Cardano 3×3 closed form (1.696e-13 error) replaces LAPACK in kernel-matrix eigen updates.
- Verdict: MAYBE — same reusable core as V1200 but thinner, and its speedups contradict V1200 (W1 563× vs 129×, KAN 297× vs 3794×).

## fulloptimizationspear.txt
- Question: "inspire from this paper to improve drastically if possible", followed by the pasted V600 paper, SPEAR v2.0/v2.2 papers and the lattice-Fisher paper.
- Validated content: "Monte-Carlo 2×10⁶ samples, 2D lattices, ratio 99.8–103%"; "E8 KV-cache KL 0.0714 vs 0.1412 standard E8"; "SPEAR v2.0: 52.7× faster than Deep RL, 1766× fewer FLOPs".
- Reusable for brainlab:
  - XENO BF16 codec: includes a runnable NumPy suite that checks the Voronoi-Fisher law per lattice and measures the Mahalanobis gain, so a codec design can be validated before committing.
  - Retrieval indexing: the VBR formula b*(t) = b0 + ½log2(tr(J_t)/E[tr J]) gives per-token bit widths for compressed embedding indexes.
  - CPU kernels: the E8/D8 projection kernel is branchless C99 and reusable in quantization hot loops.
- Verdict: MAYBE — the Fisher-alignment derivation and verification code are worth extracting, but the file is several papers concatenated, the lattice-Fisher paper appears twice verbatim, and the benchmark tables are unverifiable.
