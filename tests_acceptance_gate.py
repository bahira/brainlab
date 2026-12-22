"""Tests for acceptance_gate.py.

Runnable both via pytest and standalone:
    pytest tests_acceptance_gate.py -v
    python3 tests_acceptance_gate.py
"""

import math
import sys

import acceptance_gate
from acceptance_gate import evaluate_drafter_acceptance, select_best_drafter_checkpoint


def _assert_raises_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError from {fn.__name__}({args!r}, {kwargs!r})")


def test_clear_a_win():
    a = [6, 5, 6, 7, 5, 6, 6, 5, 7, 6]
    b = [3, 3, 2, 3, 3, 3, 2, 3, 3, 3]
    res = evaluate_drafter_acceptance(a, b, margin_int=0, n_boot=2000, seed=0)
    assert res["verdict"] == "A>B", res
    assert res["ci_lo"] > 0.0 and res["ci_hi"] > res["ci_lo"], res
    assert math.isclose(res["mean_a"], sum(a) / len(a))
    assert math.isclose(res["mean_b"], sum(b) / len(b))
    assert math.isclose(res["mean_diff"], res["mean_a"] - res["mean_b"])
    assert res["tok_s_a"] is None and res["tok_s_b"] is None and res["throughput_ratio"] is None


def test_clear_b_win():
    a = [2, 2, 3, 2, 2, 3, 2, 2]
    b = [5, 6, 5, 6, 5, 5, 6, 5]
    res = evaluate_drafter_acceptance(a, b, margin_int=0, n_boot=2000, seed=1)
    assert res["verdict"] == "B>A", res
    assert res["ci_hi"] < 0.0 and res["ci_lo"] < res["ci_hi"], res


def test_noisy_tie_uncertified():
    # Equal mean with alternating +1 / -1 paired diffs: worst-case sign cannot be certified.
    a = [4, 2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2]
    b = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
    res = evaluate_drafter_acceptance(a, b, margin_int=0, n_boot=2000, seed=7)
    assert res["verdict"] == "UNCERTIFIED", res
    assert math.isclose(res["mean_diff"], 0.0)
    assert res["ci_lo"] <= 0.0 <= res["ci_hi"], res


def test_margin_flips_borderline_win_to_uncertified():
    # A exceeds B by exactly 1 token on every pass: certified at margin=0,
    # uncertified once per-pass uncertainty half-width >= 1.
    a = [4, 5, 4, 5, 4, 5, 4, 5]
    b = [3, 4, 3, 4, 3, 4, 3, 4]
    tight = evaluate_drafter_acceptance(a, b, margin_int=0, n_boot=1000, seed=0)
    uncertain = evaluate_drafter_acceptance(a, b, margin_int=1, n_boot=1000, seed=0)
    wider = evaluate_drafter_acceptance(a, b, margin_int=2, n_boot=1000, seed=0)
    assert tight["verdict"] == "A>B", tight
    assert uncertain["verdict"] == "UNCERTIFIED", uncertain
    assert wider["verdict"] == "UNCERTIFIED", wider


def test_throughput_calculation():
    a = [5, 5, 5, 5]
    b = [4, 4, 4, 4]
    res = evaluate_drafter_acceptance(a, b, margin_int=0, pass_ms_a=10.0, pass_ms_b=20.0, n_boot=500, seed=0)
    assert math.isclose(res["tok_s_a"], 500.0)
    assert math.isclose(res["tok_s_b"], 200.0)
    assert math.isclose(res["throughput_ratio"], 2.5)

    # Zero baseline acceptance must not divide by zero.
    zero_b = evaluate_drafter_acceptance([2, 2], [0, 0], pass_ms_a=10.0, pass_ms_b=10.0, n_boot=200, seed=0)
    assert math.isclose(zero_b["tok_s_b"], 0.0)
    assert zero_b["throughput_ratio"] is None


def test_dflash2_checkpoint_selection_divergence():
    # Synthetic DFlash2 divergence: epoch-13 has higher BF16 val loss than epoch-15,
    # yet strictly dominates epoch-15 on quantized (Q4) accepted tokens per pass.
    checkpoints = [
        {
            "name": "epoch-11",
            "epoch": 11,
            "bf16_val_loss": 1.48,
            "pass_ms": 12.5,
            "accepted_quantized": [2, 3, 2, 2, 3, 2, 2, 3, 2, 2],
        },
        {
            "name": "epoch-13",
            "epoch": 13,
            "bf16_val_loss": 1.41,
            "pass_ms": 12.5,
            "accepted_quantized": [5, 5, 4, 5, 6, 5, 4, 5, 5, 6],
        },
        {
            "name": "epoch-15",
            "epoch": 15,
            "bf16_val_loss": 1.36,
            "pass_ms": 12.5,
            "accepted_quantized": [3, 4, 3, 3, 4, 3, 3, 4, 3, 3],
        },
    ]
    res = select_best_drafter_checkpoint(checkpoints, margin_int=0, n_boot=2000, seed=42)
    assert res["selected"] == "epoch-13", res
    assert res["val_loss_best"] == "epoch-15", res
    assert res["diverged_from_val_loss"] is True, res
    assert res["dominance_wins"]["epoch-13"] == 2
    assert res["dominance_wins"]["epoch-15"] == 1
    assert res["dominance_wins"]["epoch-11"] == 0
    assert res["pairwise"][("epoch-13", "epoch-15")] == "A>B"
    assert res["pairwise"][("epoch-15", "epoch-13")] == "B>A"
    assert res["pairwise"][("epoch-13", "epoch-11")] == "A>B"
    assert res["pairwise"][("epoch-15", "epoch-11")] == "A>B"
    assert res["pairwise"][("epoch-13", "epoch-13")] == "SELF"
    assert [row["name"] for row in res["ranking"]] == ["epoch-13", "epoch-15", "epoch-11"]
    assert res["pairwise_ci"][("epoch-13", "epoch-15")][0] > 0.0
    assert math.isclose(res["ranking"][0]["tok_s"], 5.0 / 0.0125)


def test_checkpoint_selection_tiebreak_and_no_loss():
    checkpoints = [
        {"name": "ckpt-a", "accepted_quantized": [4, 2, 4, 2], "bf16_val_loss": 1.50},
        {"name": "ckpt-b", "accepted_quantized": [3, 3, 3, 3], "bf16_val_loss": 1.40},
    ]
    res = select_best_drafter_checkpoint(checkpoints, margin_int=0, n_boot=200, seed=0)
    assert res["pairwise"][("ckpt-a", "ckpt-b")] == "UNCERTIFIED"
    assert res["selected"] == "ckpt-b"
    assert res["val_loss_best"] == "ckpt-b"
    assert res["diverged_from_val_loss"] is False

    no_loss = [
        {"name": "x", "accepted_quantized": [4, 4, 4]},
        {"name": "y", "accepted_quantized": [2, 2, 2]},
    ]
    res_nl = select_best_drafter_checkpoint(no_loss, margin_int=0, n_boot=200, seed=0)
    assert res_nl["selected"] == "x"
    assert res_nl["val_loss_best"] is None
    assert res_nl["diverged_from_val_loss"] is False


def test_input_validation():
    _assert_raises_value_error(evaluate_drafter_acceptance, [], [])
    _assert_raises_value_error(evaluate_drafter_acceptance, [1, 2], [1])
    _assert_raises_value_error(evaluate_drafter_acceptance, [1, -1], [1, 1])
    _assert_raises_value_error(evaluate_drafter_acceptance, [1.5, 2], [1, 2])
    _assert_raises_value_error(evaluate_drafter_acceptance, [True, 2], [1, 2])
    _assert_raises_value_error(evaluate_drafter_acceptance, [1, 2], [1, 2], margin_int=-1)
    _assert_raises_value_error(evaluate_drafter_acceptance, [1, 2], [1, 2], margin_int=[0])
    _assert_raises_value_error(evaluate_drafter_acceptance, [1, 2], [1, 2], pass_ms_a=0.0)
    _assert_raises_value_error(evaluate_drafter_acceptance, [1, 2], [1, 2], pass_ms_b=-5.0)
    _assert_raises_value_error(evaluate_drafter_acceptance, [1, 2], [1, 2], n_boot=0)
    _assert_raises_value_error(select_best_drafter_checkpoint, [])
    _assert_raises_value_error(
        select_best_drafter_checkpoint,
        [
            {"name": "dup", "accepted_quantized": [2, 2]},
            {"name": "dup", "accepted_quantized": [3, 3]},
        ],
    )
    _assert_raises_value_error(
        select_best_drafter_checkpoint,
        [
            {"name": "a", "accepted_quantized": [2, 2]},
            {"name": "b", "accepted_quantized": [3]},
        ],
    )
    _assert_raises_value_error(select_best_drafter_checkpoint, [{"name": "a"}])


def test_demo_cli():
    assert acceptance_gate.main(["--demo"]) == 0
    assert acceptance_gate.main([]) == 2


def _run_standalone() -> int:
    tests = [
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    ]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"OK ({len(tests)} tests, backend={acceptance_gate.GATE_BACKEND})")
    return 0


if __name__ == "__main__":
    sys.exit(_run_standalone())
