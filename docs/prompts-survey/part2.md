# Prompts survey, part 2

Nine XENO/XPv4 papers (Romain Abdel-Aal, Dec 2026). All retrieval numbers rest on the same XPv4 frozen index. "Validated" means the number appears in the file itself; nothing was re-run here.

## XENO-KNOT-B3.md
- Question: Compile and length-compress Fibonacci-anyon B3 braid words into SU(2) gates over a 1M-braid index.
- Validated content: "669.28 ms index build"; "T-gate fidelity 0.998986 at BraidLen 24 in 0.84 ms"; "Dinkelbach compresses 24 -> 4 crossings at Fid 0.945503"; "power-trace spectra classify equivalence classes in 0.39 ms".
- Reusable for brainlab:
  - Spectral methods: Tr(U^m) power traces are basis-invariant, so they are a cheap fingerprint that a weight-surgery edit (abliteration) changed the intended subspace and not just the basis.
  - Procrustes alignment: the two global-phase probes quotient out the Z2 center, the same gauge fix needed when comparing aligned weight matrices up to sign.
  - Retrieval indexing: the 24 -> 4 crossing compression is another Dinkelbach workload for the same index, useful as a benchmark case.
- Verdict: MAYBE. Narrow anyon domain; only the invariants and the phase-quotient trick transplant.

## XENO-METABOLIC-FBA.md
- Question: Maximize fractional product/ATP yield and exactly prune gene knockouts over 1M steady-state flux modes.
- Validated content: "ratio 0.96 -> 1.54, +60% ATP efficiency, 0.88 ms"; "knockout: rxn 4..7 at flux 0.792, 0.12 ms"; "ASAN/UBSAN clean".
- Reusable for brainlab:
  - Retrieval indexing: shows XPv4 Dinkelbach handles non-negative keys under equality constraints, a new workload for the same frozen index.
  - Certified eval gate: block pruning under v_r = 0 is an exact feasibility certificate (L_q[r] > 0), a reusable pattern for constrained retrieval.
  - Controls: the scope paragraph admits classical LP wins on genome-scale FBA, a good honesty template.
- Verdict: MAYBE. Application demo of XPv4 + Dinkelbach; no new method.

## XENO-MPPI.md
- Question: Kilohertz exact MPPI control over 1M pre-integrated RK4 rollouts using a single isometric Euclidean Softmax query.
- Validated content: "0.162–0.598 ms/step, 1,672–6,186 Hz at β=180"; "333 Hz broad kernel, 3.45% chunks opened"; "96.5%–99.35% of rollouts pruned"; "ASAN/UBSAN clean"; "library build 1,748.38 ms".
- Reusable for brainlab:
  - Kernel methods: the advantage embedding folds a weighted kernel (locality × Boltzmann) into plain L2, so any cost or score term can ride a Euclidean index query.
  - Retrieval indexing: the zero-padded query keeps the index isometric; reusable for weighted retrieval generally.
  - Controls: explicit d ≤ 6–8 envelope and honest comparison against online GPU MPPI.
- Verdict: KEEP. General embedding trick, validated on a real closed loop.

## XENO-RICCI-DIMENSION.md
- Question: Estimate local intrinsic dimension and flag OOD points from dual-scale Gaussian partition functions over 1M points.
- Validated content: "d-hat = {1.99, 3.97, 5.97, 7.62} for d = {2,4,6,8}, 6.48–7.36 ms"; "OOD void: lnZ = -173.81 in 3.01 ms"; "σ1 below spacing overestimates d-hat = 11.455".
- Reusable for brainlab:
  - Certified eval gate: lnZ is an exact index-backed density score, usable as an OOD/contamination gate before evals.
  - Controls: the window δ_nn ≪ σ1 ≪ R_curv is a calibration rule, reusable as a scale analysis for any kernel-density estimator.
  - Spectral methods: the dual-scale log-log slope is a cheap spectrum-like descriptor for layer-wise activation geometry.
- Verdict: KEEP. Validated and honest; note "Ricci" is only a subleading correction, so the name overstates.

## XENO-SCHRÖDINGER-FLOW.md
- Question: Evaluate the exact empirical Tweedie score and track memorization (N_eff) for diffusion at 1M samples in 64D.
- Validated content: "10^-8–10^-16 agreement vs FP64 oracle"; "0.18–4.26 ms per step"; "N_eff 889,622 -> 111 -> 7.83 along 18-step EDM-Heun"; "index build 730.75 ms, reproduced at 743.72 ms"; "transverse noise 0.24 saturates opening near 6.25%".
- Reusable for brainlab:
  - Certified eval gate: N_eff(σ) is an exact entropy observable, usable to gate synthetic-data generation or detect training-set memorization.
  - Kernel methods: one pass yields log-density, entropy and posterior expectation, reusable for Gaussian-kernel analysis over embedding banks.
  - Controls: FP64 brute-force oracle plus the transverse-noise sensitivity table form a solid verification protocol.
- Verdict: KEEP. Exactness is checked against an oracle and the limits are stated.

## XENO-SHANNON-RD.md
- Question: Compute pointwise rate-distortion and Blahut-Arimoto conditional rate in one Boltzmann pass over 1M codewords.
- Validated content: "1.33e-15 distortion error, 3.55e-15 bit-rate error"; "D 0.30945 -> 0.05117 as R 0.01 -> 10.20 bits, 4.62 ms"; "low β forces ~100% chunk evaluation".
- Reusable for brainlab:
  - XENO BF16 codec: R(D) gives a rate/distortion yardstick to score codec and quantization choices, not just bit ratio.
  - Power analysis: the explicit caveats (R(β) equals Shannon R(D) only in expectation; pruning only at high β) are a template for stating an estimator's valid regime.
  - Retrieval indexing: reuses the same partition-function traversal for an information-theoretic readout.
- Verdict: MAYBE. Short abstract only, no method section beyond the formula.

## XENO-SYNAPSE-LORA.md
- Question: Synthesize a 4×16 LoRA weight update from 8 noisy probes, zero backprop, by indexing 1M adapters.
- Validated content: "1.45–1.93 ms, 7.24% chunks opened"; "Test MSE 0.0442 vs 0.8643 for 80-step SGD (19.6×)"; "ASAN/UBSAN clean".
- Reusable for brainlab:
  - Abliteration / weight surgery: a gradient-free way to fit a weight delta from few probes, directly relevant to steering and refusal-direction edits.
  - Procrustes alignment: a manifold prior over adapter families could regularize cross-model alignment.
  - Controls gap: needs multiple seeds and a held-out-family test before it is trustworthy.
- Verdict: MAYBE. Seven-line abstract, one claim, no controls or method.

## XENOTRUEPAPER.md
- Question: Build a lossless BF16 codec plus exact integer arithmetic, sub-byte SIMD unpacking, and UB-safe float bijections.
- Validated content: "1T == 8T bit-identical"; "Kulisch error 0.000e+00 on [+1e18, 3.141593, -1e18]"; "v6 tANS 65.98–66.22% at 5.93–6.86 GiB/s"; "Top7-3Bit 71.94%"; "vmovntdq 1.72× (13.72 -> 23.61 GB/s)"; "φ32 verified over all 2^32 patterns, 0 errors"; "RoPE 0-ULP 60.30% vs 38.45% AR(2)"; "inside L3 raw BF16 faster (4.01 vs 6.62 ms/tok)".
- Reusable for brainlab:
  - XENO BF16 codec: this is the codec itself, directly usable for weight storage and bandwidth-bound inference.
  - Certified eval gate: exact Freivalds over F_{2^61-1} verifies matmul with zero floating-point tolerance, reusable to certify kernels.
  - CPU kernels: GPR-only tANS decodes without FPU; the vpsrlvd-free 3-bit unpacker is a portable AVX2 template.
- Verdict: KEEP. Core brainlab asset, with negative results reported.

## XPv4.md
- Question: Exact sub-millisecond retrieval over 1M vectors with quantized dual bounds, isometric L2, and algebraic liftings.
- Validated content: "25–35 µs at B=1, D=64"; "0 violations in 80,000 adversarial tests"; "0.507 ms at B=16"; "logZ_err ≤ 4.9e-6"; "no-needle: 95.66%–100% chunks open"; "D=128 energy subspace: 0 argmax agreement".
- Reusable for brainlab:
  - Retrieval indexing: the core frozen index and dual bounds that every other file builds on.
  - Procrustes alignment: the query-side adjoint rotates only the query, with 0 index rebuild.
  - Certified eval gate: outward-rounded bounds are exact or bounded by construction, int32-safe to D=516.
- Verdict: KEEP. Foundation document, with five negative boundaries documented.
