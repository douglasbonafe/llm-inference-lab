"""The correctness gate: passes on the real kernels, fails on broken ones."""

import json

import numpy as np
import pytest

from inference_lab.attention import reference_attention
from inference_lab.bench import (
    TOLERANCES,
    checks_passed,
    correctness_checks,
    failed_checks,
    main,
    weight_bytes,
)
from inference_lab.faults import FAULT_KERNELS, missing_rescale

GOOD = {name: 0.0 for name in TOLERANCES} | {"cached_generation_matches_uncached": True}


def test_failed_checks_names_each_violation():
    assert failed_checks(GOOD) == []
    bad = GOOD | {"kv_cache_vs_full_max_abs": 2e-4, "int8_logits_rel_error": 0.05}
    # 0.05 sits exactly on the int8 tolerance and therefore still passes.
    assert failed_checks(bad) == ["kv_cache_vs_full_max_abs"]


def test_nan_and_token_mismatch_fail_the_gate():
    assert not checks_passed(GOOD | {"jax_vs_numpy_max_abs": float("nan")})
    assert not checks_passed(GOOD | {"cached_generation_matches_uncached": False})


def test_gate_passes_for_real_kernels(model):
    for kernel in ("blockwise", "reference"):
        checks = correctness_checks(model, kernel)
        assert checks_passed(checks), (kernel, failed_checks(checks))


@pytest.mark.parametrize("kernel", sorted(FAULT_KERNELS))
def test_gate_catches_each_fault_kernel(model, kernel):
    failed = failed_checks(correctness_checks(model, kernel))
    assert "blockwise_vs_reference_max_abs" in failed
    assert "torch_vs_numpy_max_abs" in failed


def test_missing_rescale_is_only_wrong_across_blocks(qkv):
    """The fault is subtle on purpose: a single block hides it."""
    q, k, v = qkv
    one_block = missing_rescale(q, k, v, 0, block_size=64)
    np.testing.assert_allclose(one_block, reference_attention(q, k, v, 0), atol=1e-5)
    assert np.max(np.abs(missing_rescale(q, k, v, 0, 4) - one_block)) > 1e-2


def test_int8_weight_bytes_follow_from_shapes(model):
    cfg = model.cfg
    d, f = cfg.d_model, cfg.d_ff
    emb = (cfg.vocab_size + cfg.max_seq_len) * d * 4 + d * 4
    linear_params = 4 * d * d + 2 * d * f
    out_cols = 4 * d + f + d  # one float32 scale per output column
    gains = 2 * d * 4
    per_layer_fp32 = linear_params * 4 + gains
    per_layer_int8 = linear_params + out_cols * 4 + gains
    assert weight_bytes(model) == emb + cfg.n_layers * per_layer_fp32
    assert weight_bytes(model.quantized()) == emb + cfg.n_layers * per_layer_int8


SMALL_RUN = ["--prompt-len", "4", "--new-tokens", "2", "--repeats", "1"]


def test_cli_exit_code_and_report(tmp_path, capsys):
    out = tmp_path / "report.json"
    assert main(SMALL_RUN + ["--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["correctness_passed"] is True
    assert report["kernel_under_test"] == "blockwise"
    assert report["torch_training"]["loss_end"] < report["torch_training"]["loss_start"]


def test_cli_fails_with_fault_kernel(capsys):
    assert main(SMALL_RUN + ["--kernel", "fault-causal-off-by-one"]) == 1
    assert "correctness gate FAILED" in capsys.readouterr().err
