# Prompt Files Survey — Part 3

## Anchor-Conditioned 3D Protein Loop Inpai.md
- Question: Anchor-conditioned 3D loop inpainting over 1M 32-residue backbone conformations, masking the 48 internal coordinates of 16 central residues.
- Validated content: "Neff = 1,862.9 in 1.63 ms; 2.708% chunks; Loop-Middle-RMSD = 0.0086" — on a synthetic 32-residue manifold only; real PDB loops are listed as future work.
- Reusable for brainlab:
  - Retrieval indexing: exact masked-query retrieval without index rebuild would improve dark-memory search under partial observation.
  - Kernel methods: Euclidean Boltzmann kernel with Neff as a cheap diversity estimate would improve coverage checks in the certified eval gate.
  - Procrustes alignment: the anchor-alignment step before kernel scoring maps directly to Plato's Key alignment experiments.
- Verdict: MAYBE — clean exact-retrieval result, but synthetic manifold only, no real protein validation.

## Arbitrary-Subset Marginalization over 1M.md
- Question: Conditioning a 1M-entry joint manifold on an arbitrary changing coordinate subset using sign-safe slack, 32-byte padding and active-mask AABB-L2 pruning.
- Validated content: "279x velocity RMSE cut (0.3906 -> 0.0014); chunks 12.798% -> 0.778%"; "logZ_err = 1.76e-10, Z0_err = 1.36e-08 vs FP64"; "D=256, 75% masked: 47.165% chunks, 198.50 ms" (stated boundary).
- Reusable for brainlab:
  - Retrieval indexing: masked pruning over active coordinates only would improve any brainlab index queried with partial keys.
  - Certified eval gate: the FP64 marginalized oracle comparison is a ready exactness check for approximate retrievers.
  - CPU kernels: the sign-safe outward slack fixes a real 1-ULP under-estimation bug in negative-bound pruning.
- Verdict: KEEP — exactness verified against an oracle, and it explicitly maps the practical dimensionality envelope.

## BASEFORRESEARCHPROMPT.md
- Question: A directive to base papers on a pasted XENO-PHOTON monograph, ending with an open "carte blanche" request for new research directions.
- Validated content: none (prompt only).
- Reusable for brainlab:
  - Plato's Key / Procrustes alignment: the monograph's cross-family KV-cache adjoint claim suggests a donor/receiver alignment experiment.
  - XENO BF16 codec: the looped-transformer KV-cache compression claim (146.75 MiB vs 4.0 GiB) suggests a memory-reduction experiment.
  - All cited numbers are unverified pasted claims; usable only as a direction list.
- Verdict: MAYBE — no results of its own, mostly pasted monograph text plus an open-ended instruction.

## Compact Random-Fourier Neural Networks v.md
- Question: Build a compact 12-neuron random-Fourier network by greedy OMP over 1M pre-evaluated cosine neurons plus exact ridge regression.
- Validated content: "12 neurons, 245.65 ms, Train MSE 0.00165, Test MSE 0.01907, R^2 = 0.9723".
- Reusable for brainlab:
  - Kernel methods: OMP over a fixed random-feature library is a cheap alternative to backprop for compact kernel models.
  - CPU kernels: the 1M-atom indexed selection is a reusable pattern for large-candidate sparse regression.
  - Controls: the fixed 64-point coreset at build time is an explicit scope limit to replicate in any follow-up.
- Verdict: KEEP — concrete numbers, clear method, honest scope statement.

## CRISPR.md
- Question: Genome-scale Cas9 off-target partition function and single-SNP mutant/WT guide selection over 1M loci via exact BVH and Dinkelbach.
- Validated content: "P_on = 0.8924, 47.01x Mutant/WT selectivity, 11.02 ms"; "Aff(Mut) = 1.5017 vs Aff(WT) = 1.2878".
- Reusable for brainlab:
  - Retrieval indexing: 64D one-hot BVH over 1M loci is a template for exact ensemble scoring instead of top-k only.
  - Kernel methods: inner product equals additive free energy, so any linear scoring model can reuse the partition operator.
  - Certified eval gate: exact partition function gives a principled alternative to hard mismatch thresholds.
- Verdict: KEEP — exact thermodynamic scoring with honest additive-model limitation.

## Data-Driven Subgrid-Scale LES Turbulence.md
- Question: Non-parametric kernel-lookup SGS closure over 1M pre-simulated eddy patches, predicting the subgrid stress tensor per query patch.
- Validated content: "0.84% relative error, 0.36 ms, 0.148% chunks opened" on synthetic Kolmogorov patches.
- Reusable for brainlab:
  - Kernel methods: Nadaraya-Watson expectation over an indexed patch library is a general surrogate-regression pattern.
  - Retrieval indexing: 99.85% chunk pruning at D=32 shows the index works well in low dimension.
  - Spectral methods: Kolmogorov E(k) ~ k^-5/3 feature construction is reusable for spectral-method experiments.
- Verdict: MAYBE — good low-D retrieval result, but synthetic patches, tuned bandwidth, no coupled LES validation.

## Exact 40-Qubit Bounded-Cut Spin-Glass Ground States and Partition Functions.md
- Question: Exact ground state and partition function over 2^40 Ising states by splitting into two 20-qubit halves coupled through an 8-spin interface.
- Validated content: "99.99128% chunk-pairs pruned; -E_min = 28.049337; ln Z(4.0) = 113.543826; 860.85 ms"; "logZ_err = 1.35e-09 on 1.05M-state brute force".
- Reusable for brainlab:
  - CPU kernels: 4-level Kronecker dual bounds give a concrete pruning kernel for any bilinear-coupled pair search.
  - Certified eval gate: exact E_min and ln Z verified against brute force is a strong correctness pattern.
  - Controls: the bounded-cut (D_cut <= 16) scope is an explicit control condition to reproduce.
- Verdict: KEEP — exact results with verified error bounds and a clearly stated scaling limit.

## Exact Bound-Pruned Transfer-Tensor Contraction over .md
- Question: Exact partition contraction over 2^128 states of an 8-block modular spin chain via a zero-false-negative thermal window and bound-pruned DP.
- Validated content: "1.02e-07 logZ agreement vs brute force (1,679,616 states, 0.13 ms)"; "ln Z = 518.912144, 1,110.79 ms, 3,029-12,327 states per layer".
- Reusable for brainlab:
  - Certified eval gate: the proven zero-false-negative window criterion is directly reusable as an exactness argument.
  - CPU kernels: prefix-log-weight sorting with an early-break condition is a small, portable DP kernel.
  - Spectral methods: transfer-tensor contraction is the same primitive used in spectral/tensor brainlab experiments.
- Verdict: KEEP — proof sketch, brute-force verification, and an explicit low-temperature scope.

## Exact Continuous-Query Retrieval over 100M.md
- Question: Exact argmax and Gibbs partition over 100M 64-bit bipolar vectors using dual bitmask and weighted-Hamming bounds in 768 MiB.
- Validated content: "3.108% (O1) and 5.598% (O2) chunks, 41.61 ms, logZ_err = 1.42e-14".
- Reusable for brainlab:
  - Retrieval indexing: MSD radix sort plus bitmask/Hamming intersection is a direct fit for brainlab's binary-hash retrieval.
  - XENO BF16 codec: 8-byte signatures for 100M vectors show the memory budget a codec must beat.
  - CPU kernels: the optimal-corner bitwise bound is a one-expression, branch-free pruning kernel.
- Verdict: KEEP — exact scoring against continuous queries, verified error, honest clustering assumption.

## Greedy Rank-1 Dictionary Pursuit for 3D Tensor CP Factorization over 1M Pre-Indexed Atoms.md
- Question: Greedy rank-1 matching pursuit over 1M pre-indexed rank-1 4x4x4 atoms to approximate a 3D tensor CP decomposition.
- Validated content: "93.02% tensor energy in 4 steps, 38.44 ms (4.8 ms/query)".
- Reusable for brainlab:
  - Spectral methods: discrete rank-1 pursuit is a cheap alternative to full ALS for CP factorization experiments.
  - Retrieval indexing: 1M-atom lookup with paired positive/negative probes is a reusable indexed-matching pattern.
  - Kernel methods: the atom library is a fixed dictionary, so the same index serves any inner-product pursuit.
- Verdict: KEEP — concrete energy-decay trace and an explicit discretization caveat.
