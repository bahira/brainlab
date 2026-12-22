# Changelog

## Unreleased
- **2026-12-22 — `LoopRetrofitGate` (`038fc42`)**: pure-stdlib `loop_retrofit_gate.py` & `tests_loop_retrofit_gate.py` (`verify_init_identity`, compute-matched `evaluate_twin_control`, Ouro-style `audit_depth_safety_floor`, `audit_rollout_train_parity` with safe Jeffreys KL). Combined `pytest` `29/29 PASS` (0.38s), CI `50974696862` `fast` PASS (`kernels` pre-existing patch failure).
- **2026-12-22 — `DataHygieneGate` (`2b06c82`)**: pure-stdlib `data_hygiene_gate.py` & `tests_data_hygiene_gate.py` (pre-dedup contamination detection, group-disjoint split, `<1%` skew `accuracy` veto, anti-mock eval verifier). `pytest` `16/16 PASS` (0.29s), CI `50966561176` `fast` PASS.
- **2026-12-22 — `acceptance_gate.py` (`ec442cd`)**: statistical acceptance gate and unit tests (`9/9` pytest).
- Add `export_feed.py`: publish validated artifacts as experiments-dashboard feed entries.
- Add LICENSE (MIT), SECURITY.md and SYNERGIES.md.
