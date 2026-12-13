# Prompts survey — part 1

Subagent survey of nine XENO prompt files in `C:\Users\Yuri\Desktop\PROMPTS\`.
Method: full read of each file; no code executed. "Validated content" quotes only
results the file itself reports.

## XENO-3BODY-CHAOS.md
- Question: Can a pre-integrated 1M-encounter three-body library plus an isometric kernel lookup resolve coarse-grained ejection/periapsis statistics per impact parameter?
- Validated content: "1,048,576 symplectic three-body encounters"; "640.55 ms BVH build, -fsanitize=address,undefined clean"; "0.56–0.88 ms"; "6.012% chunks opened"; "b_imp=-0.80 → P(Ejection)=0.908"; "b_imp=+0.20 → P(Ejection)=0.153".
- Reusable for brainlab:
  - Kernel methods: pre-integrate a huge ensemble once, then answer queries by bandwidth lookup; would improve any expensive-simulation experiment that currently re-runs per query.
  - Controls: the file's own boundary note (finite bandwidth = coarse-grained measure, not a single orbit) is the caveat a control must test against brute-force Monte Carlo.
  - CPU kernels: BVH build/index timings are a usable baseline for the CPU-kernel budget.
- Verdict: KEEP — concrete 1M-encounter benchmark with per-query latencies, though no brute-force cross-check is shown.

## XENO-ACOUSTIC-SURGERY.md
- Question: Maximize target amplitude while nulling squared collateral intensity by a certified ball lower bound inside Dinkelbach branch-and-bound.
- Validated content: "converges in 3 iterations (1.64 ms, 51 chunks opened)"; "matches the unpruned FP64 oracle identically"; "0.7950 down to 7.926 × 10^-7"; "1,003,044× intensity suppression"; "79.3% of peak target amplitude"; naive signed ratio: "1.6× (phase flip only)".
- Reusable for brainlab:
  - Certified eval gate: a bound is only accepted when it matches the unpruned FP64 oracle exactly; this zero-false-negative criterion is a ready template for a certified gate.
  - Kernel methods: the proof pattern |⟨Q,K⟩| ≥ max(0,|⟨Q,μ| − |Q|R) is the reusable ball-lower-bound primitive for any squared-inner-product penalty.
  - CPU kernels: 51 chunks / 1.64 ms on 8-core AVX2 sets an efficiency target for branch-and-bound kernels.
- Verdict: KEEP — theorem plus exact-oracle match and measured suppression ratio.

## XENO-BLIND-ISOMETRY.md
- Question: Does a secret orthogonal rotation preserve the Euclidean ball bound and retrieval results when a vector index is offloaded to a semi-trusted server?
- Validated content: "0.00e+00 bound shift"; "bit-for-bit on argmax (720203 == 720203)"; "|ΔlnZ| = 6.73 × 10^-7"; "3.136% vs 3.130% chunks opened"; "2.25 ms vs 1.37 ms".
- Reusable for brainlab:
  - Procrustes alignment: the file states the rotation leaks K Kᵀ and is invertible from ≥64 plaintext-ciphertext pairs; that is exactly the alignment attack a "Plato's Key" obfuscation must be tested against.
  - XENO BF16 codec: bit-for-bit argmax and pruning-selectivity preservation is the invariance checklist any codec has to pass.
  - Certified eval gate: the explicit security boundary (coordinate obfuscation, not IND-CPA) is the honest-scope wording to copy.
- Verdict: KEEP — verified invariance plus an explicit, correctly scoped threat model.

## XENO-CAUSAL-RUNG3ANMORE.md
- Question: Can one quantized BVH engine serve 1M-prototype kernel memory, FHRR symbolic cleanup, and amortized Pearl rung-3 counterfactual lookup exactly?
- Validated content: "MSE 0.08966 -> 0.00608 (14.75× lower vs 256)"; "16/16 exact; ... depth 9 -> 1"; "err = 3.55e-08 (Neff = 39.0)"; "err = 1.30e-14 (Neff = 1287.7)"; "selects do(Drug 2) (B/R = 7.38)"; "25.54 ms/hop".
- Reusable for brainlab:
  - Power analysis: Neff is used both as an exactness diagnostic and as an effective-sample-size warning (Neff = 39 at 2.6% chunks); would improve any experiment that reports error without effective support.
  - Retrieval indexing: three distinct value dimensions (8D regression, VSA atoms, counterfactual outcomes) over one index; useful test matrix for the retrieval-indexing experiment.
  - Kernel methods: exact Nadaraya-Watson at 1M prototypes is a direct baseline for kernel-regression experiments.
  - Controls: the confounded-toxicity vs causal-benefit split is a built-in positive/negative control.
- Verdict: KEEP — three systems, FP64 error, chunk fractions, and a stated-limits section.

## XENO-DP-ORACLE.md
- Question: What is the correct way to sample from the exponential mechanism privately while pruning a 1M-candidate index, and when can pruning be allowed at all?
- Validated content: "26–139 ms, 0 errors"; "100.00%" chunks opened for "ε ≤ 8"; "δ ≤ N e^{ε/2−28} = 0.118" at ε=24; "exact categorical draw within total variation distance ≤ N e^{-Δcut}"; "sampled 920,673 (random)" at ε=0.5.
- Reusable for brainlab:
  - Certified eval gate: the privacy-pruning impossibility (for ε≤8 every chunk must stay open) is a negative result a gate should encode, not rediscover.
  - Controls: the two corrected bugs (deterministic expectation leaks at ε=∞; fixed cutoff breaks (ε,0)-DP) are concrete controls for any sampling-based eval.
  - Power analysis: the adaptive cutoff Δcut(ε,δ) = ε/2 + ln(N/δ) is the calibration formula linking tail risk to sample size.
- Verdict: KEEP — verified table plus a proved impossibility, though it is mostly a negative result.

## XENO-FMM-64D.md
- Question: Can isometric BVH pruning evaluate feature-localized Kuramoto mean fields across 1M oscillators in 32D without exponential octree blowup?
- Validated content: "732.47 ms index build"; "8.74–9.58 ms" per query; "r = 0.9999, mean phase 0.750 rad"; "r = 0.0000 (exact phase cancellation)".
- Reusable for brainlab:
  - CPU kernels: 32D, 1M oscillators, sub-10 ms local mean field is a solid datapoint for the CPU-kernel budget.
  - Kernel methods: the local order parameter r is a cheap diagnostic of how much kernel mass is coherent; reusable in kernel-regression reporting.
  - Controls: weak as written — only two query populations, no comparison against an exact FGT; a control run is what this experiment is missing.
- Verdict: MAYBE — clean formulation and timings, but a two-query demo; the exact "r = 0.0000" claim is not credible for 1M random phases (expect ≈1/√N) and is unverified in the file.

## XENO-HEAR-THE-DRUM.md
- Question: Invert 32-eigenvalue Dirichlet spectra of 1M perturbed disks to boundary Fourier coefficients and quantify quasi-isospectral ambiguity.
- Validated content: "738.58 ms index build"; "1.89 ms (13.098% chunks opened)"; "Neff = 1701.1"; gauge: "(a2,b2) by 2φ and (a3,b3) by 3φ"; "amplitudes toward zero (-0.0891 vs -0.1311)".
- Reusable for brainlab:
  - Procrustes alignment: the rotational gauge degeneracy is an alignment problem; the fix (canonical gauge b2=0, a2≥0 before indexing) is a concrete recipe for canonicalizing representations.
  - Spectral methods: 32-mode spectra as index keys is a direct template for spectral-fingerprint retrieval.
  - Power analysis: Neff as a measure of posterior ambiguity is a reusable way to report how many hypotheses a spectrum actually distinguishes.
- Verdict: KEEP — a concrete, quantified gauge finding, not just a benchmark.

## XENO-HESTON-COV.md
- Question: Price Asian, barrier, and vanilla Heston options and get Delta in one pass from a pre-simulated 1M-path library via a kernel covariance identity.
- Validated content: "3.02 ms" for all three prices; "Asian $7.408 (Δ = +0.671)"; "Barrier $3.968 (Δ = −0.046)"; "FD = 0.56693733 vs beta * Cov = 0.56693733 (diff = 3.02e-13)".
- Reusable for brainlab:
  - Kernel methods: Δ = β Cov_β(K_S0, V) gives the exact gradient of a kernel regressor in the same pass; useful wherever parameter sensitivity is wanted without re-querying.
  - Controls: the centered-finite-difference cross-check at 1e-6 step is the validation pattern to reuse for any analytic-gradient claim.
  - CPU kernels: 3 ms per quote over 1M paths is a reference throughput.
- Verdict: KEEP — closed-form identity plus an independent numerical check to 3e-13.

## XENO-KESSLER-ORBIT.md
- Question: Screen one satellite trajectory against 1M Keplerian debris trajectories over 10 epochs using the isometric dual BVH.
- Validated content: "759.05 ms parallel index build"; "0.125% of chunks in 0.44 ms"; "closest simultaneous conjunction (#573526, 4D tube miss-distance 0.0109)"; "ln Z(β) = 1020.55".
- Reusable for brainlab:
  - Retrieval indexing: a 30D multi-epoch key with a hard, verifiable answer (exact closest index) is a good retrieval correctness test.
  - CPU kernels: 0.125% opening at 0.44 ms is the strongest pruning selectivity figure in this set.
  - Controls: the stated discrete-epoch caveat (sub-step approach needs interpolation) is the limitation a control should exercise.
- Verdict: MAYBE — good selectivity number, but a 65-line abstract-only file with a single query and no error analysis.

---

### Summary
KEEP: 3BODY-CHAOS, ACOUSTIC-SURGERY, BLIND-ISOMETRY, CAUSAL-RUNG3ANMORE, DP-ORACLE, HEAR-THE-DRUM, HESTON-COV.
MAYBE: FMM-64D, KESSLER-ORBIT.
SLOP: none.

Unverified in this survey: all performance numbers are quoted as written; nothing was
re-executed, and no file's code was inspected.
