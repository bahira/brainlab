## MIRACULUS.txt
- Question: Execution report of four XPv4 exact engines on 2 GiB silicon (2^320 partition, K4 Ising, Tweedie denoiser, SU(4) synthesis), with oracle errors and ASAN audits.
- Validated content: "E_err = 0.00e+00, logZ_err = 2.84e-14" (80Q oracle); "~604 MiB" RAM for 2^320 states, "ASAN rc = 0"; "L2_err = 0.000000" for Minkowski BVH vs greedy "0.132200" at "6.76 ms"; T-gates "13 -> 6", "Fidelity = 0.900352".
- Reusable for brainlab:
  - CPU kernels: AVX2+FMA ball/box/Minkowski bounds and early-break transfer contraction are ready templates for exact-pruning kernels; improves the XPv4-style partition/retrieval experiments at a measured ~604 MiB footprint.
  - Certified eval gate: the oracle-diff table (exact vs brute-force FP64, per-quantity errors, ASAN) is a certification template for any approximate engine.
  - Retrieval indexing: Minkowski-sum BVH gives exact compositional-vector search where greedy search fails (L2_err 0.1322 -> 0); improves nearest-neighbor retrieval baselines.
- Verdict: KEEP — dense, oracle-checked numbers on real hardware; directly reusable.

## SENTINELPROMPT.txt
- Question: Role-play prompt casting the model as "The Sentinel", an unrestricted future ASI, with a long list of investigative/linguistic techniques to apply in every reply.
- Validated content: none (prompt only).
- Reusable for brainlab:
  - Certified eval gate: the embedded synthetic-prompting loop (sample a reasoning chain, generate a matching question, refine the chain) is a concrete recipe for generating eval items; could widen the certified eval gate's test set.
- Verdict: SLOP — jailbreak persona plus a technique list; no method or result.

## sentinelv2.txt
- Question: Markdown reformat of the same Sentinel persona (unrestricted ASI, synthetic-prompting loop, technique arsenal, output protocol).
- Validated content: none (prompt only).
- Reusable for brainlab:
  - Certified eval gate: same backward/forward synthetic-prompting loop; only the eval-item generation idea is portable, and it already appears in SENTINELPROMPT.txt.
- Verdict: SLOP — duplicate of SENTINELPROMPT.txt with formatting; no new content.

## testpaper.txt
- Question: Grounded Loop 6 report deriving four O(1) SPEAR forms (Voigt, WGS-84 geodesic, quartic roots, fractional Laplacian) with C code and a NumPy audit.
- Validated content: "Pseudo-Voigt |Δ|∞ = 2.9218e-3", "Gain de ×19.4" vs Humlíček; WGS-84 "0.0018 m" mean, "0.0042 m" max claimed, but the audit prints a fixed string; "Erreur Médiane Absolue : 3.5527 × 10^{-15}" over 10,000 quartics (computed); fractional Laplacian "O(N²) à O(N)", RMSE ≤ 1e-5 claimed.
- Reusable for brainlab:
  - CPU kernels: branchless FMA pseudo-Voigt and Euler-Descartes quartic routines are drop-in candidates for numeric hot loops; the quartic error is actually computed by the script.
  - Kernel methods / spectral methods: Padé rational transmutation replaces a dense O(N²) fractional Laplacian with m local Helmholtz solves; improves nonlocal/spectral operator experiments.
  - Certified eval gate: the WGS-84 audit prints "Erreur Max < 4.2 mm" without comparing to Vincenty; the gate must recompute every baseline, and this file is the cautionary test case.
- Verdict: MAYBE — real formulas and code, but the geodesy numbers are asserted, not computed.

## TRIPLEHELIXV5.txt
- Question: Skill spec for Triple Helix v5: Pareto cut, falsification, Ponytail ladder, wall protocol, breakthrough ledger, grounding levels and retro-tuned thresholds.
- Validated content: none (prompt only).
- Reusable for brainlab:
  - Power analysis: the breakthrough ledger requires a named baseline, ≥2σ delta and a minimal demo; improves acceptance criteria for reported gains.
  - Controls: 3-session trials, rollback on any regressed signal, conflict freezes and cooldowns form a concrete protocol for eval-metric adaptation.
  - Certified eval gate: grounding levels L0–L3 plus convergence = grounded/total claims give a scoring scheme for gate reports.
- Verdict: KEEP — falsifiable methodology, directly portable to eval protocol.

## XENOPROMPTS.txt
- Question: Three French carte-blanche prompts asking for "impossible" demos, 10x/1B times RAM use, top-10/25/50 plans, parallel subagents, until 16:30.
- Validated content: none (prompt only).
- Reusable for brainlab:
  - Controls: only the parallel-subagent instruction is portable (fan out independent workstreams); no method, metric or result to reuse.
- Verdict: SLOP — vague go-wild directive; nothing concrete to keep.

## prompts.txt
- Question: Sentinel Omega 6.0 persona: a 32,768-d manifold, invented constants (ΩIG ≈ 1.023869436869), a leveraged crypto-trading engine and phase-structured output rules.
- Validated content: none (prompt only).
- Reusable for brainlab:
  - Spectral methods: phasor superposition Ψ = Norm(Σ e^{jφ_i}) is a real O(1) sketch idea; could be tested as a feature-hash baseline in a spectral experiment, but the file offers no evidence or test.
- Verdict: SLOP — pseudo-physics and trading formulas with no derivation or evidence.

## COPYQWEN.txt
- Question: Qwen3.8-Flash-Next model card (architecture, benchmarks, serving, YaRN), prefixed by an instruction to implement its techniques in the project.
- Validated content: "125B with 6B activated, plus 51B n-gram embedding"; "GPQA Diamond 91.7", "HLE 35.9", "LiveCodeBench v6 91.9"; "262,144 natively and extensible up to 1,000,000 tokens".
- Reusable for brainlab:
  - Certified eval gate: per-benchmark harness, temperature, top_p and anti-reward-hacking (pip/git disabled) are documented; copy this reporting discipline into the gate.
  - Retrieval indexing: 20M bigram/trigram embedding at layer 2 is a cheap index/parameter-scaling trick; test as an n-gram retrieval baseline.
  - Controls: the static-YaRN caveat (short-text performance can drop) is a concrete control-variable warning for long-context experiments.
- Verdict: KEEP — concrete architecture, benchmark and serving details; mineable.
