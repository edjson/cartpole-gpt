"""model.py must load checkpoint 216696 and match the legacy TransformerModel exactly."""
import numpy as np
import torch

import model as M


def test_checkpoint_loads_strict(model216696):
    assert M.count_parameters(model216696) == 23136009


def _random_window(rng, B, T):
    xs = torch.tensor(rng.standard_normal((B, T, 5)).astype(np.float32))
    ctrl = torch.tensor(rng.standard_normal((B, T, 1)).astype(np.float32))
    sw = torch.tensor(rng.integers(0, 3, (B, T, 1)).astype(np.float32))
    return xs, torch.cat([ctrl, sw], dim=-1)


def test_forward_matches_legacy_batched(model216696, legacy_model216696, rng):
    for B, T in [(1, 1), (1, 50), (4, 25), (16, 50), (2, 120)]:
        xs, ys = _random_window(rng, B, T)
        with torch.no_grad():
            a = model216696(xs, ys)
            b = legacy_model216696(xs, ys)
        for x, y in zip(a, b):
            assert torch.equal(x, y), (B, T)


def test_forward_matches_legacy_inference_path(model216696, legacy_model216696, rng):
    """The old inf='yes' path: unbatched inputs, ys one row shorter than xs."""
    for T in (1, 2, 10, 50):
        xs, ys = _random_window(rng, 1, T)
        xs = xs[0]
        ys = ys[0, :-1]
        with torch.no_grad():
            a = model216696(xs, ys)
            b = legacy_model216696(xs, ys, inf="yes")
        for x, y in zip(a, b):
            assert torch.equal(x, y[0]), T


def test_padding_equals_explicit_zero_row(model216696, rng):
    xs, ys = _random_window(rng, 3, 20)
    ys[:, -1] = 0.0
    with torch.no_grad():
        a = model216696(xs, ys)
        b = model216696(xs, ys[:, :-1])
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_causal_prefix_consistency(model216696, rng):
    """Predictions for the first t steps do not depend on what comes after
    them (causal attention + RoPE + absolute positions)."""
    xs, ys = _random_window(rng, 2, 30)
    with torch.no_grad():
        full = model216696(xs, ys)
        short = model216696(xs[:, :12], ys[:, :12])
    for f, s in zip(full, short):
        assert torch.allclose(f[:, :12], s, atol=2e-5), float((f[:, :12] - s).abs().max())


def test_scaling_constants():
    assert tuple(M.STATES_SCALE) == (1.0, 2.0, 1.0, 1.0, 25.0)
    assert M.CONTROL_SCALE == 10.0 and M.CONTEXT == 50 and M.N_DIMS == 5
