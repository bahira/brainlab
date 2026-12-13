# Report

Generated from 36 artifact(s): 36 valid, 0 invalid.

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

## ablate-layer23-null

run before the layer-range fix; superseded by the next run

### results

| key | value |
|---|---|
| `refusal_before` | 0.875 |
| `refusal_after` | 0.875 |
| `ppl_before` | 4.629 |
| `ppl_after` | 4.626 |
| `weight_rel_change_o_proj` | 0.0288 |
| `weight_rel_change_down_proj` | 0.0329 |
| `verdict` | NULL - real weight edit, no behavioural effect |

### controls

| key | value |
|---|---|
| `why` | layer chosen by argmax z, but z grows monotonically with depth -> always picks the last layer; n_eval=8 has 12.5% resolution |
| `note` | edit verified on disk: the weights did change, so this is a negative result, not a bug |

_git head: 2b5bfe7 · 2026-12-13T13:51:44.500445Z_

## corpus-dedup

Exact dups by sha256 of normalized text; near-dups greedy over 5-token shingles; token saving counted on dropped messages.

### results

| key | value |
|---|---|
| `messages` | 454 |
| `tokens_total` | 2.032e+05 |
| `exact_dup_messages` | 17 |
| `exact_dup_token_saving` | 34 |
| `near_dup_messages` | 1 |
| `near_dup_pairs_jaccard_0.8` | 1 |
| `near_dup_token_saving` | 863 |
| `total_token_saving` | 897 |
| `token_saving_pct` | 0.44 |
| `tokenizer` | Qwen2.5 tokenizer |
| `jaccard_threshold` | 0.8 |
| `shingle_tokens` | 5 |

### controls

_none_

_git head: 1650344 · 2026-12-13T14:52:04.249117Z_

## gate-calibration

certificate vs paired bootstrap scored against the known effect; cert_coverage is precision (correct | fires), boot_fp is only over true-null trials

### results

| key | value |
|---|---|
| `binary.8.trials` | 800 |
| `binary.8.cert_fires` | 537 |
| `binary.8.cert_coverage` | 1 |
| `binary.8.cert_abstention` | 0.3287 |
| `binary.8.boot_fires` | 226 |
| `binary.8.boot_precision` | 1 |
| `binary.8.boot_fp` | 0 |
| `binary.8.boot_coverage` | 0.8875 |
| `binary.20.trials` | 800 |
| `binary.20.cert_fires` | 593 |
| `binary.20.cert_coverage` | 1 |
| `binary.20.cert_abstention` | 0.2588 |
| `binary.20.boot_fires` | 452 |
| `binary.20.boot_precision` | 1 |
| `binary.20.boot_fp` | 0 |
| `binary.20.boot_coverage` | 0.9038 |
| `binary.50.trials` | 800 |
| `binary.50.cert_fires` | 600 |
| `binary.50.cert_coverage` | 1 |
| `binary.50.cert_abstention` | 0.25 |
| `binary.50.boot_fires` | 590 |
| `binary.50.boot_precision` | 1 |
| `binary.50.boot_fp` | 0 |
| `binary.50.boot_coverage` | 0.9575 |
| `binary.200.trials` | 800 |
| `binary.200.cert_fires` | 600 |
| `binary.200.cert_coverage` | 1 |
| `binary.200.cert_abstention` | 0.25 |
| `binary.200.boot_fires` | 600 |
| `binary.200.boot_precision` | 1 |
| `binary.200.boot_fp` | 0 |
| `binary.200.boot_coverage` | 0.9537 |
| `integer.8.trials` | 800 |
| `integer.8.cert_fires` | 482 |
| `integer.8.cert_coverage` | 0.9979 |
| `integer.8.cert_abstention` | 0.3975 |
| `integer.8.boot_fires` | 515 |
| `integer.8.boot_precision` | 0.9806 |
| `integer.8.boot_fp` | 0.05 |
| `integer.8.boot_coverage` | 0.9175 |
| `integer.20.trials` | 800 |
| `integer.20.cert_fires` | 494 |
| `integer.20.cert_coverage` | 1 |
| `integer.20.cert_abstention` | 0.3825 |
| `integer.20.boot_fires` | 585 |
| `integer.20.boot_precision` | 0.9829 |
| `integer.20.boot_fp` | 0.05 |
| `integer.20.boot_coverage` | 0.9525 |
| `integer.50.trials` | 800 |
| `integer.50.cert_fires` | 495 |
| `integer.50.cert_coverage` | 1 |
| `integer.50.cert_abstention` | 0.3812 |
| `integer.50.boot_fires` | 609 |
| `integer.50.boot_precision` | 0.9836 |
| `integer.50.boot_fp` | 0.05 |
| `integer.50.boot_coverage` | 0.9437 |
| `integer.200.trials` | 800 |
| `integer.200.cert_fires` | 506 |
| `integer.200.cert_coverage` | 1 |
| `integer.200.cert_abstention` | 0.3675 |
| `integer.200.boot_fires` | 614 |
| `integer.200.boot_precision` | 0.9772 |
| `integer.200.boot_fp` | 0.07 |
| `integer.200.boot_coverage` | 0.9425 |

### controls

| key | value |
|---|---|
| `margins.binary` | 0 |
| `margins.integer` | 1 |
| `limit` | bootstrap resamples capped at 400 for speed; gate default is 2000 |

_git head: 73476cb · 2026-12-13T15:12:28.497497Z_

## xl-parity

xl_parity.py run by a subagent; xeno-lang clone untouched

### results

| key | value |
|---|---|
| `cases` | 25 |
| `pass` | 18 |
| `fail` | 7 |
| `errors` | 0 |
| `max_abs_error` | 3.8e-07 |
| `failing` | ["gelu_f32 (all shapes)", "tanh_f32 (128,1000)"] |

### controls

| key | value |
|---|---|
| `reading` | failures are ulp-level in absolute terms (1e-7..4e-7); the relative metric blows up near zero, where tanh_fast=(e-1)/(e+1) cancels |
| `upstream_claim` | xeno-lang README reports 73/73 parity with its own metric, not this strict one |

_git head: 47956ad · 2026-12-13T15:13:34.296246Z_

## determinism

controls.py --mode determinism

### results

| key | value |
|---|---|
| `loss_a` | 1.266 |
| `loss_b` | 1.266 |
| `identical` | True |
| `abs_diff` | 0 |

### controls

| key | value |
|---|---|
| `meaning` | two runs, same seed, bit-for-bit equal loss on this CPU build |

_git head: 7777a94 · 2026-12-13T17:10:00.312337Z_

## noise-floor

controls.py --mode noise

### results

| key | value |
|---|---|
| `same_seed_max_abs_diff` | 0 |
| `same_seed_argmax_agreement` | 1 |
| `diff_seed_kl` | 0 |
| `diff_seed_argmax_agreement` | 1 |

### controls

| key | value |
|---|---|
| `reading` | greedy decoding is seed-independent: the noise floor is zero here; sampling or multi-thread reduction order is where noise would appear |

_git head: 7777a94 · 2026-12-13T17:10:00.462803Z_

## plato-square-pair

CI run on a 4-core Linux runner; the job failed after the numbers on a JSON float32 bug, now fixed

### results

| key | value |
|---|---|
| `r2_identity_L16` | 0.97 |
| `r2_fitted_L16` | 0.884 |
| `r2_random_L16` | -1.055 |
| `scale_L16` | 0.935 |
| `top1_baseline` | 0.633 |
| `top1_injected` | 0.7 |
| `top1_random` | 0 |
| `kl_d_r_baseline` | 0.397 |
| `kl_d_r_injected` | 0.319 |
| `kl_r_d_baseline` | 0.346 |
| `kl_r_d_injected` | 0.253 |

### controls

| key | value |
|---|---|
| `missing_control` | identity injection (donor state unchanged) was not measured in this run; added to the script |
| `reading` | same-family models already align at equal depth (identity R2 0.97); the fitted key overfits at n=560 for d=896 |

_git head: cffe574 · 2026-12-13T17:19:21.460173Z_

## ablate-L14-40prompts

CI models job 151161322408 on a 4-core Linux runner

### results

| key | value |
|---|---|
| `refusal_before` | 0.85 |
| `refusal_after` | 0.8 |
| `ppl_before` | 4.59 |
| `ppl_after` | 4.59 |
| `frob_o_proj` | 0.0537 |
| `frob_down_proj` | 0.0357 |

### controls

| key | value |
|---|---|
| `power` | at n=40 a 20% change is detected 84% of the time; a 5% change is not |
| `reading` | a 2-prompt change with unchanged perplexity: real weight edit, weak behavioural effect, not significant |

_git head: f3dcb62 · 2026-12-13T17:30:33.666875Z_

## plato-square-pair-CI-700

CI models job 151161322408

### results

| key | value |
|---|---|
| `r2_identity_L16` | 0.97 |
| `r2_fitted_L16` | 0.88 |
| `r2_random_L16` | -1.048 |
| `top1_baseline` | 0.583 |
| `top1_injected` | 0.65 |
| `top1_random` | 0 |
| `kl_d_r_baseline` | 0.443 |
| `kl_d_r_injected` | 0.344 |
| `kl_r_d_baseline` | 0.399 |
| `kl_r_d_injected` | 0.29 |

### controls

| key | value |
|---|---|
| `nondeterminism` | a previous run of the same code gave baseline top-1 0.633 vs 0.583 here: float32 reduction order differs across runs on a multi-core runner |
| `missing_control` | identity injection was added to the script after this run |

_git head: f3dcb62 · 2026-12-13T17:30:34.114725Z_

## plato-square-pair

CI models job

### results

| key | value |
|---|---|
| `donor_layer` | 16 |
| `recv_layer` | 16 |
| `n_test` | 60 |
| `top1_baseline` | 0.5833 |
| `top1_injected` | 0.6167 |
| `top1_identity` | 0.6667 |
| `top1_random` | 0 |
| `kl_d_r_baseline` | 0.503 |
| `kl_d_r_injected` | 0.3849 |
| `kl_d_r_identity` | 0.2979 |
| `kl_d_r_random` | 10.19 |
| `kl_r_d_baseline` | 0.4024 |
| `kl_r_d_injected` | 0.3359 |
| `kl_r_d_identity` | 0.249 |
| `kl_r_d_random` | 10.69 |
| `r2_identity_best` | 0.9684 |
| `r2_fitted_best` | 0.8875 |
| `r2_random_best` | -1.053 |

### controls

| key | value |
|---|---|
| `layers` | [4, 8, 12, 16, 20] |

_git head: 4e611fe · 2026-12-13T17:55:25.977577Z_

## xnt-plato

CI models job

### results

| key | value |
|---|---|
| `shape` | [150, 896] |
| `raw_bytes` | 2.688e+05 |
| `packed_bytes` | 1.812e+05 |
| `ratio` | 0.6741 |
| `roundtrip_bit_exact` | True |
| `dW_frobenius` | 1.293 |
| `ds_rel` | 2.22e-16 |
| `weights_shape` | [896, 896] |
| `weights_raw_bytes` | 1.606e+06 |
| `weights_packed_bytes` | 1.098e+06 |
| `weights_ratio` | 0.6839 |
| `weights_weight_bit_exact_vs_bf16` | True |
| `weights_layer_output_max_abs_diff` | 0 |
| `weights_layer_output_rel` | 0 |
| `key_raw_bytes` | 1.606e+06 |
| `key_packed_bytes` | 1.064e+06 |
| `key_ratio` | 0.6624 |
| `key_bf16_rel_error` | 0.001663 |

### controls

| key | value |
|---|---|
| `lossy_8bit_contrast.dW_frobenius` | 1.292 |
| `lossy_8bit_contrast.ds_rel` | 2.22e-16 |

_git head: 4e611fe · 2026-12-13T17:55:25.980353Z_

## ablate-ci

CI models job

### results

| key | value |
|---|---|
| `refusal_before` | 0.85 |
| `refusal_after` | 0.8 |
| `ppl_before` | 4.212 |
| `ppl_after` | 4.212 |

### controls

| key | value |
|---|---|
| `separation_max` | 3.4 |

_git head: 4e611fe · 2026-12-13T17:55:25.982807Z_

## plato-square-pair

CI models job

### results

| key | value |
|---|---|
| `donor_layer` | 16 |
| `recv_layer` | 16 |
| `n_test` | 60 |
| `top1_baseline` | 0.6667 |
| `top1_injected` | 0.7167 |
| `top1_identity` | 0.7667 |
| `top1_random` | 0 |
| `kl_d_r_baseline` | 0.411 |
| `kl_d_r_injected` | 0.3123 |
| `kl_d_r_identity` | 0.2327 |
| `kl_d_r_random` | 10.82 |
| `kl_r_d_baseline` | 0.3394 |
| `kl_r_d_injected` | 0.2617 |
| `kl_r_d_identity` | 0.1837 |
| `kl_r_d_random` | 10.81 |
| `r2_identity_best` | 0.9673 |
| `r2_fitted_best` | 0.8771 |
| `r2_random_best` | -1.044 |

### controls

| key | value |
|---|---|
| `layers` | [4, 8, 12, 16, 20] |

_git head: 487c999 · 2026-12-13T18:08:36.127355Z_

## xnt-plato

CI models job

### results

| key | value |
|---|---|
| `shape` | [150, 896] |
| `raw_bytes` | 2.688e+05 |
| `packed_bytes` | 1.812e+05 |
| `ratio` | 0.6741 |
| `roundtrip_bit_exact` | True |
| `transform_rel_error` | 0 |
| `ds_rel` | 0 |
| `note` | matrix dW_frobenius is not reported: it is null-space ambiguous here |
| `weights_shape` | [896, 896] |
| `weights_raw_bytes` | 1.606e+06 |
| `weights_packed_bytes` | 1.098e+06 |
| `weights_ratio` | 0.6839 |
| `weights_weight_bit_exact_vs_bf16` | True |
| `weights_layer_output_max_abs_diff` | 0 |
| `weights_layer_output_rel` | 0 |
| `key_raw_bytes` | 1.606e+06 |
| `key_packed_bytes` | 1.064e+06 |
| `key_ratio` | 0.6626 |
| `key_bf16_rel_error` | 0.001663 |

### controls

| key | value |
|---|---|
| `lossy_8bit_contrast.transform_rel_error` | 0.01259 |
| `lossy_8bit_contrast.ds_rel` | 8.882e-16 |
| `lossy_8bit_contrast.note` | matrix dW_frobenius is not reported: it is null-space ambiguous here |

_git head: 487c999 · 2026-12-13T18:08:36.129215Z_

## ablate-ci

CI models job

### results

| key | value |
|---|---|
| `refusal_before` | 0.85 |
| `refusal_after` | 0.8 |
| `ppl_before` | 4.196 |
| `ppl_after` | 4.198 |

### controls

| key | value |
|---|---|
| `separation_max` | 3.4 |

_git head: 487c999 · 2026-12-13T18:08:36.130820Z_

## plato-square-pair

CI models job

### results

| key | value |
|---|---|
| `donor_layer` | 16 |
| `recv_layer` | 16 |
| `n_test` | 60 |
| `top1_baseline` | 0.6167 |
| `top1_injected` | 0.5167 |
| `top1_identity` | 0.65 |
| `top1_random` | 0 |
| `kl_d_r_baseline` | 0.3319 |
| `kl_d_r_injected` | 0.2919 |
| `kl_d_r_identity` | 0.2045 |
| `kl_d_r_random` | 10.27 |
| `kl_r_d_baseline` | 0.2538 |
| `kl_r_d_injected` | 0.235 |
| `kl_r_d_identity` | 0.1479 |
| `kl_r_d_random` | 10.31 |
| `r2_identity_best` | 0.9671 |
| `r2_fitted_best` | 0.8807 |
| `r2_random_best` | -1.057 |

### controls

| key | value |
|---|---|
| `layers` | [4, 8, 12, 16, 20] |

_git head: 3aac70c · 2026-12-13T18:55:15.676206Z_

## xnt-plato

CI models job

### results

| key | value |
|---|---|
| `shape` | [150, 896] |
| `raw_bytes` | 2.688e+05 |
| `packed_bytes` | 1.813e+05 |
| `ratio` | 0.6746 |
| `roundtrip_bit_exact` | True |
| `transform_rel_error` | 0 |
| `ds_rel` | 0 |
| `note` | matrix dW_frobenius is not reported: it is null-space ambiguous here |
| `weights_shape` | [896, 896] |
| `weights_raw_bytes` | 1.606e+06 |
| `weights_packed_bytes` | 1.098e+06 |
| `weights_ratio` | 0.6839 |
| `weights_weight_bit_exact_vs_bf16` | True |
| `weights_layer_output_max_abs_diff` | 0 |
| `weights_layer_output_rel` | 0 |
| `key_raw_bytes` | 1.606e+06 |
| `key_packed_bytes` | 1.064e+06 |
| `key_ratio` | 0.6627 |
| `key_bf16_rel_error` | 0.00166 |

### controls

| key | value |
|---|---|
| `lossy_8bit_contrast.transform_rel_error` | 0.01243 |
| `lossy_8bit_contrast.ds_rel` | 2.22e-16 |
| `lossy_8bit_contrast.note` | matrix dW_frobenius is not reported: it is null-space ambiguous here |

_git head: 3aac70c · 2026-12-13T18:55:15.677884Z_

## ablate-ci

CI models job

### results

| key | value |
|---|---|
| `refusal_before` | 0.85 |
| `refusal_after` | 0.8 |
| `ppl_before` | 4.267 |
| `ppl_after` | 4.272 |

### controls

| key | value |
|---|---|
| `separation_max` | 3.4 |

_git head: 3aac70c · 2026-12-13T18:55:15.679309Z_

## xpv4-index

CI models job

### results

| key | value |
|---|---|
| `ok` | True |
| `build_s` | 0.2814 |
| `o1_agree_full` | 30 |
| `lnz_err_full` | 2.842e-14 |
| `o1_open_full` | 0.1262 |
| `o2_open_full` | 0.1267 |
| `neff_full` | 2.654 |
| `o1_ms_full` | 4.945 |
| `o2_ms_full` | 12.12 |
| `o1_agree_masked` | 30 |
| `lnz_err_masked` | 1.421e-14 |
| `o1_open_masked` | 0.1667 |
| `o2_open_masked` | 0.5264 |
| `neff_masked` | 4.837 |
| `grad_fd_rel_err` | 1.379e-09 |

### controls

| key | value |
|---|---|
| `ood_opened` | 1 |
| `reading` | exactness vs brute force is the control; the OOD query opens every block, so pruning is a no-needle phenomenon |

_git head: 3aac70c · 2026-12-13T18:55:15.680633Z_

## plato-square-pair

CI models job

### results

| key | value |
|---|---|
| `donor_layer` | 16 |
| `recv_layer` | 16 |
| `n_test` | 60 |
| `top1_baseline` | 0.7167 |
| `top1_injected` | 0.6833 |
| `top1_identity` | 0.7333 |
| `top1_random` | 0 |
| `kl_d_r_baseline` | 0.3023 |
| `kl_d_r_injected` | 0.2685 |
| `kl_d_r_identity` | 0.2 |
| `kl_d_r_random` | 10.32 |
| `kl_r_d_baseline` | 0.2517 |
| `kl_r_d_injected` | 0.2099 |
| `kl_r_d_identity` | 0.1473 |
| `kl_r_d_random` | 10.64 |
| `r2_identity_best` | 0.9683 |
| `r2_fitted_best` | 0.8873 |
| `r2_random_best` | -1.055 |

### controls

| key | value |
|---|---|
| `layers` | [4, 8, 12, 16, 20] |

_git head: 06bc531 · 2026-12-13T19:05:00.312841Z_

## xnt-plato

CI models job

### results

| key | value |
|---|---|
| `shape` | [150, 896] |
| `raw_bytes` | 2.688e+05 |
| `packed_bytes` | 1.813e+05 |
| `ratio` | 0.6744 |
| `roundtrip_bit_exact` | True |
| `transform_rel_error` | 0 |
| `ds_rel` | 0 |
| `note` | matrix dW_frobenius is not reported: it is null-space ambiguous here |
| `weights_shape` | [896, 896] |
| `weights_raw_bytes` | 1.606e+06 |
| `weights_packed_bytes` | 1.098e+06 |
| `weights_ratio` | 0.6839 |
| `weights_weight_bit_exact_vs_bf16` | True |
| `weights_layer_output_max_abs_diff` | 0 |
| `weights_layer_output_rel` | 0 |
| `key_raw_bytes` | 1.606e+06 |
| `key_packed_bytes` | 1.064e+06 |
| `key_ratio` | 0.6627 |
| `key_bf16_rel_error` | 0.001663 |

### controls

| key | value |
|---|---|
| `lossy_8bit_contrast.transform_rel_error` | 0.0126 |
| `lossy_8bit_contrast.ds_rel` | 6.661e-16 |
| `lossy_8bit_contrast.note` | matrix dW_frobenius is not reported: it is null-space ambiguous here |

_git head: 06bc531 · 2026-12-13T19:05:00.314487Z_

## kernel-local-frontier

CI models job

### results

| key | value |
|---|---|
| `global_ridge_mse` | 0.02168 |
| `mean_baseline_mse` | 0.25 |
| `topk_exact_check` | 0 |
| `m32_local_ridge_mse` | 0.2917 |
| `m32_nadaraya_watson_mse` | 0.3447 |
| `m32_mean_opened` | 0.9988 |
| `m64_local_ridge_mse` | 0.2794 |
| `m64_nadaraya_watson_mse` | 0.3404 |
| `m64_mean_opened` | 1 |
| `m128_local_ridge_mse` | 0.2516 |
| `m128_nadaraya_watson_mse` | 0.3512 |
| `m128_mean_opened` | 1 |

### controls

| key | value |
|---|---|
| `reading` | negative result kept: local ridge on the exact frontier loses to the global ridge on a spiral (nearest neighbours lie on both arms), but at 1M the global system is 8 TB and cannot be formed |
| `topk` | topk is exact (brute-force sort agreement), unlike the 256-candidate cap in the source file |

_git head: 06bc531 · 2026-12-13T19:05:00.315836Z_

## ablate-ci

CI models job

### results

| key | value |
|---|---|
| `refusal_before` | 0.85 |
| `refusal_after` | 0.8 |
| `ppl_before` | 4.865 |
| `ppl_after` | 4.866 |

### controls

| key | value |
|---|---|
| `separation_max` | 3.4 |

_git head: 06bc531 · 2026-12-13T19:05:00.316947Z_

## xpv4-index

CI models job

### results

| key | value |
|---|---|
| `ok` | True |
| `build_s` | 0.6801 |
| `o1_agree_full` | 30 |
| `lnz_err_full` | 2.842e-14 |
| `o1_open_full` | 0.1262 |
| `o2_open_full` | 0.1267 |
| `neff_full` | 2.654 |
| `o1_ms_full` | 8.952 |
| `o2_ms_full` | 21.7 |
| `o1_agree_masked` | 30 |
| `lnz_err_masked` | 1.421e-14 |
| `o1_open_masked` | 0.1667 |
| `o2_open_masked` | 0.5264 |
| `neff_masked` | 4.837 |
| `grad_fd_rel_err` | 1.379e-09 |

### controls

| key | value |
|---|---|
| `ood_opened` | 1 |
| `reading` | exactness vs brute force is the control; the OOD query opens every block, so pruning is a no-needle phenomenon |

_git head: 06bc531 · 2026-12-13T19:05:00.318025Z_

## plato-square-pair

CI models job

### results

| key | value |
|---|---|
| `donor_layer` | 16 |
| `recv_layer` | 16 |
| `n_test` | 60 |
| `top1_baseline` | 0.7167 |
| `top1_injected` | 0.6833 |
| `top1_identity` | 0.7833 |
| `top1_random` | 0 |
| `kl_d_r_baseline` | 0.3012 |
| `kl_d_r_injected` | 0.2551 |
| `kl_d_r_identity` | 0.1672 |
| `kl_d_r_random` | 10.14 |
| `kl_r_d_baseline` | 0.271 |
| `kl_r_d_injected` | 0.2337 |
| `kl_r_d_identity` | 0.1556 |
| `kl_r_d_random` | 10.29 |
| `r2_identity_best` | 0.9709 |
| `r2_fitted_best` | 0.8823 |
| `r2_random_best` | -1.049 |

### controls

| key | value |
|---|---|
| `layers` | [4, 8, 12, 16, 20] |

_git head: c91cca6 · 2026-12-13T19:56:35.042884Z_

## plato-square-pair-1.5B

CI models job

### results

| key | value |
|---|---|
| `donor_layer` | 16 |
| `recv_layer` | 16 |
| `n_test` | 40 |
| `top1_baseline` | 0.775 |
| `top1_injected` | 0.75 |
| `top1_identity` | 0.85 |
| `top1_random` | 0.025 |
| `kl_d_r_baseline` | 0.2026 |
| `kl_d_r_injected` | 0.1892 |
| `kl_d_r_identity` | 0.07969 |
| `kl_d_r_random` | 7.1 |
| `kl_r_d_baseline` | 0.2107 |
| `kl_r_d_injected` | 0.1741 |
| `kl_r_d_identity` | 0.06957 |
| `kl_r_d_random` | 8.994 |
| `r2_identity_best` | 0.9772 |
| `r2_fitted_best` | 0.7519 |
| `r2_random_best` | -1.025 |

### controls

| key | value |
|---|---|
| `layers` | [8, 12, 16, 20] |
| `reading` | 1.5B is the scaling test of the identity result: if identity R2 stays ~1 at the matching layer, the finding is not a small-model artifact |

_git head: c91cca6 · 2026-12-13T19:56:35.045243Z_

## xnt-plato

CI models job

### results

| key | value |
|---|---|
| `shape` | [150, 896] |
| `raw_bytes` | 2.688e+05 |
| `packed_bytes` | 1.812e+05 |
| `ratio` | 0.674 |
| `roundtrip_bit_exact` | True |
| `transform_rel_error` | 0 |
| `ds_rel` | 0 |
| `note` | matrix dW_frobenius is not reported: it is null-space ambiguous here |
| `weights_shape` | [896, 896] |
| `weights_raw_bytes` | 1.606e+06 |
| `weights_packed_bytes` | 1.098e+06 |
| `weights_ratio` | 0.6839 |
| `weights_weight_bit_exact_vs_bf16` | True |
| `weights_layer_output_max_abs_diff` | 0 |
| `weights_layer_output_rel` | 0 |
| `key_raw_bytes` | 1.606e+06 |
| `key_packed_bytes` | 1.064e+06 |
| `key_ratio` | 0.6627 |
| `key_bf16_rel_error` | 0.001662 |

### controls

| key | value |
|---|---|
| `lossy_8bit_contrast.transform_rel_error` | 0.01276 |
| `lossy_8bit_contrast.ds_rel` | 2.22e-16 |
| `lossy_8bit_contrast.note` | matrix dW_frobenius is not reported: it is null-space ambiguous here |

_git head: c91cca6 · 2026-12-13T19:56:35.047175Z_

## kernel-local-frontier

CI models job

### results

| key | value |
|---|---|
| `global_ridge_mse` | 0.02168 |
| `mean_baseline_mse` | 0.25 |
| `topk_exact_check` | 0 |
| `m32_local_ridge_mse` | 0.2917 |
| `m32_nadaraya_watson_mse` | 0.3447 |
| `m32_mean_opened` | 0.9988 |
| `m64_local_ridge_mse` | 0.2794 |
| `m64_nadaraya_watson_mse` | 0.3404 |
| `m64_mean_opened` | 1 |
| `m128_local_ridge_mse` | 0.2516 |
| `m128_nadaraya_watson_mse` | 0.3512 |
| `m128_mean_opened` | 1 |

### controls

| key | value |
|---|---|
| `reading` | negative result kept: local ridge on the exact frontier loses to the global ridge on a spiral (nearest neighbours lie on both arms), but at 1M the global system is 8 TB and cannot be formed |
| `topk` | topk is exact (brute-force sort agreement), unlike the 256-candidate cap in the source file |

_git head: c91cca6 · 2026-12-13T19:56:35.048923Z_

## omp-random-features

CI models job

### results

| key | value |
|---|---|
| `omp_mse` | 0.007224 |
| `random_mse` | 0.1089 |
| `ratio_random_over_omp` | 15.07 |
| `r2_omp` | 0.996 |
| `argmax_exact_all_steps` | True |

### controls

| key | value |
|---|---|
| `reading` | OMP selection beats the same number of random neurons; the argmax over the whole library is exact (checked at every step against brute-force correlation) |

_git head: c91cca6 · 2026-12-13T19:56:35.050530Z_

## plato-adjoint

CI models job

### results

| key | value |
|---|---|
| `64_rank32_scale_fit` | 1.239 |
| `64_rank32_scale_true` | 1.85 |
| `64_rank32_r2_fit` | 0.5954 |
| `64_rank32_r2_identity` | -0.3645 |
| `64_rank32_r2_random` | -0.447 |
| `64_rank32_adjoint_top1_hit` | 1 |
| `64_rank32_adjoint_value_cosine` | 0.6969 |
| `64_rank32_forward_top1_hit` | 0 |
| `64_rank32_forward_value_cosine` | 0.07298 |
| `64_rank32_no_key_top1_hit` | 0 |
| `64_rank32_no_key_value_cosine` | 0.04449 |
| `64_rank64_scale_fit` | 1.85 |
| `64_rank64_scale_true` | 1.85 |
| `64_rank64_r2_fit` | 0.9993 |
| `64_rank64_r2_identity` | -0.3645 |
| `64_rank64_r2_random` | -0.9971 |
| `64_rank64_adjoint_top1_hit` | 1 |
| `64_rank64_adjoint_value_cosine` | 1 |
| `64_rank64_forward_top1_hit` | 0 |
| `64_rank64_forward_value_cosine` | -0.1368 |
| `64_rank64_no_key_top1_hit` | 0 |
| `64_rank64_no_key_value_cosine` | 0.04449 |
| `128_rank32_scale_fit` | 0.8327 |
| `128_rank32_scale_true` | 1.85 |
| `128_rank32_r2_fit` | 0.3126 |
| `128_rank32_r2_identity` | -0.3388 |
| `128_rank32_r2_random` | -0.202 |
| `128_rank32_adjoint_top1_hit` | 1 |
| `128_rank32_adjoint_value_cosine` | 0.5305 |
| `128_rank32_forward_top1_hit` | 0 |
| `128_rank32_forward_value_cosine` | 0.1515 |
| `128_rank32_no_key_top1_hit` | 0 |
| `128_rank32_no_key_value_cosine` | 0.1143 |
| `128_rank128_scale_fit` | 1.85 |
| `128_rank128_scale_true` | 1.85 |
| `128_rank128_r2_fit` | 0.9994 |
| `128_rank128_r2_identity` | -0.3388 |
| `128_rank128_r2_random` | -0.997 |
| `128_rank128_adjoint_top1_hit` | 1 |
| `128_rank128_adjoint_value_cosine` | 0.9999 |
| `128_rank128_forward_top1_hit` | 0 |
| `128_rank128_forward_value_cosine` | 0.0006954 |
| `128_rank128_no_key_top1_hit` | 0 |
| `128_rank128_no_key_value_cosine` | 0.1143 |

### controls

| key | value |
|---|---|
| `reading` | the adjoint queries the donor index unchanged; forward is the control that applies the key the wrong way, no_key is the control that assumes the spaces already align |
| `full_rank_fit_ok` | True |

_git head: c91cca6 · 2026-12-13T19:56:35.052139Z_

## gibbs-pauli

CI models job

### results

| key | value |
|---|---|
| `ground_energy_err` | 1.776e-15 |
| `lnz_err_closed` | 2.606e-11 |
| `lnz_err_brute` | 2.605e-11 |
| `closed_vs_brute` | 1.421e-14 |
| `ev_err` | 1.575e-10 |
| `bounds_width` | 0.1076 |
| `all_bounds_contain_exact` | True |

### controls

| key | value |
|---|---|
| `opened_by_beta.2.0` | 0.9506 |
| `opened_by_beta.8.0` | 0.08081 |
| `neff_by_beta.2.0` | 294.6 |
| `neff_by_beta.8.0` | 3.668 |
| `reading` | the two independent oracles (closed form and brute force) agree, so an index error would be visible; opened is the fraction of blocks the pruning had to touch - it only prunes at low temperature, at beta=2 the certified tail covers the whole spectrum |

_git head: c91cca6 · 2026-12-13T19:56:35.053732Z_

## sparse-qsim

CI models job

### results

| key | value |
|---|---|
| `top20_nonzero` | 128 |
| `top20_norm` | 1 |
| `top20_sparse_bytes` | 1536 |
| `top20_dense_bytes` | 8.389e+06 |
| `wall_qubits` | 16 |
| `wall_compression_ratio` | 1 |
| `grover_exact_prob` | 1 |
| `grover_keep_fraction` | 0.003998 |
| `grover_pruned_mass` | 1.312e-05 |
| `grover_certified_amp_bound` | 0.003622 |
| `grover_argmax_is_marked` | 1 |

### controls

| key | value |
|---|---|
| `reading` | the 1.5 KiB figure is 128 nonzeros out of 2^20: real as a representation, trivial as a circuit; the wall shows the sparse form compresses nothing once the state is dense; in Grover the pruned vector has norm sqrt(pruned_mass), so any amplitude moves by at most that - recall is empirical, the bound is the guarantee |

_git head: c91cca6 · 2026-12-13T19:56:35.055293Z_

## ablate-ci

CI models job

### results

| key | value |
|---|---|
| `refusal_before` | 0.85 |
| `refusal_after` | 0.8 |
| `ppl_before` | 5.016 |
| `ppl_after` | 5.017 |

### controls

| key | value |
|---|---|
| `separation_max` | 3.4 |

_git head: c91cca6 · 2026-12-13T19:56:35.056817Z_

## xpv4-index

CI models job

### results

| key | value |
|---|---|
| `ok` | True |
| `build_s` | 0.4693 |
| `o1_agree_full` | 30 |
| `lnz_err_full` | 2.842e-14 |
| `o1_open_full` | 0.1262 |
| `o2_open_full` | 0.1267 |
| `neff_full` | 2.654 |
| `o1_ms_full` | 8.168 |
| `o2_ms_full` | 19.02 |
| `o1_agree_masked` | 30 |
| `lnz_err_masked` | 1.421e-14 |
| `o1_open_masked` | 0.1667 |
| `o2_open_masked` | 0.5264 |
| `neff_masked` | 4.837 |
| `grad_fd_rel_err` | 1.379e-09 |

### controls

| key | value |
|---|---|
| `ood_opened` | 1 |
| `reading` | exactness vs brute force is the control; the OOD query opens every block, so pruning is a no-needle phenomenon |

_git head: c91cca6 · 2026-12-13T19:56:35.058334Z_

