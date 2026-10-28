"""train.py must reproduce the legacy trainer: the train_step loss and update,
the upright filter and the window sampler, and run end to end on both data
formats, writing checkpoints that model.load_checkpoint reads back."""
import ast
import copy
import math
import os
import random
import types

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

import model as M
import train
from tests.conftest import ARCHIVED_PICKLE
from tests.legacy import REF, legacy_train_step

SMALL = dict(n_dims=5, n_positions=1024, n_embd=64, n_layer=2, n_head=4)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
needs_pickle = pytest.mark.skipif(not os.path.exists(ARCHIVED_PICKLE), reason="archived pickle not present")


# ---- the legacy pieces the loader in tests/legacy does not expose ---------
def _legacy_mse(ys_pred, ys):
    """tasks.mean_squared_error @95c9a3d, the loss_func train_step was called with."""
    return (ys - ys_pred).square().mean()


def _legacy_window_class():
    """SegmentedCartpoleDataset from the frozen trainer (needs only torch and random)."""
    path = os.path.join(REF, "trainSequential_ebonye_cartpole_zerodyn.py")
    with open(path) as f:
        tree = ast.parse(f.read(), path)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SegmentedCartpoleDataset")
    ns = {"torch": torch, "random": random}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), path, "exec"), ns)
    return ns["SegmentedCartpoleDataset"]


def _legacy_upright(xs_tensor):
    """The filter inside the legacy train() (trainSequential lines 567-581), same expressions."""
    xs_cos_tensor = torch.cos(xs_tensor[:, :, 2])
    xs_sin_tensor = torch.sin(xs_tensor[:, :, 2])
    xs_tensor_updated = torch.cat((xs_tensor[:, :, :2], xs_cos_tensor.unsqueeze(-1),
                                   xs_sin_tensor.unsqueeze(-1), xs_tensor[:, :, 3:]), dim=-1)
    final_window = xs_tensor_updated[:, -40:, :5]
    is_upright = (torch.abs(final_window[:, :, 2]) > 0.9) & \
                 (torch.abs(final_window[:, :, 3]) < 0.5) & \
                 (torch.abs(final_window[:, :, 4]) < 1.0)
    return xs_tensor_updated, is_upright.all(dim=1)


def _synthetic_batch(rng, B, T, prefix=50):
    """A raw window batch as the DataLoader yields it: features (B,T,5) in the
    data's ranges, labels (B,T,2) with a passive prefix (-1), swing-up (0),
    then stabilize (1)."""
    theta = torch.tensor(rng.uniform(-math.pi, math.pi, (B, T)).astype(np.float32))
    xs = torch.stack([torch.tensor(rng.uniform(-2, 2, (B, T)).astype(np.float32)),
                      torch.tensor(rng.uniform(-4, 4, (B, T)).astype(np.float32)),
                      torch.cos(theta), torch.sin(theta),
                      torch.tensor(rng.uniform(-10, 10, (B, T)).astype(np.float32))], dim=-1)
    u = torch.tensor(rng.uniform(-15, 15, (B, T)).astype(np.float32))
    mode = torch.zeros(B, T)
    for b in range(B):
        k = int(rng.integers(0, prefix + 1))
        mode[b, :k] = -1.0
        mode[b, int(rng.integers(k, T)):] = 1.0
    u[mode == -1] = 0.0
    return xs, torch.stack([u, mode], dim=-1)


def _legacy_vs_new_step(xs, ys, arch, tmp_path):
    """Legacy train_step and train.train_step on two copies of one fresh model
    with identical AdamW optimizers -> (new record, legacy loss, legacy
    pre-clip grad norm, max |param diff| after the update)."""
    torch.manual_seed(0)
    net_new = M.build_model(arch).train()
    net_old = copy.deepcopy(net_new)
    opt_new = torch.optim.AdamW(net_new.parameters(), lr=1e-4, weight_decay=train.WEIGHT_DECAY)
    opt_old = torch.optim.AdamW(net_old.parameters(), lr=1e-4, weight_decay=train.WEIGHT_DECAY)
    args = types.SimpleNamespace(out_dir=str(tmp_path), model_logger_textfile="log.txt")
    loss_old, _, _, grad_norm_old = legacy_train_step()(net_old, xs, ys, opt_old, _legacy_mse, 0, args, 1)
    rec = train.train_step(net_new, xs, ys, opt_new)
    pdiff = max(float((a - b).abs().max()) for a, b in zip(net_new.parameters(), net_old.parameters()))
    return rec, loss_old, grad_norm_old, pdiff


# ---- loss -------------------------------------------------------------------
def test_compute_loss_matches_legacy_train_step(rng, tmp_path):
    xs, ys = _synthetic_batch(rng, 6, 120)
    torch.manual_seed(0)
    net = M.build_model(SMALL).train()
    ref = copy.deepcopy(net)
    args = types.SimpleNamespace(out_dir=str(tmp_path), model_logger_textfile="log.txt")
    frozen = torch.optim.SGD(ref.parameters(), lr=0.0)       # the legacy function always steps
    loss_old = legacy_train_step()(ref, xs, ys, frozen, _legacy_mse, 0, args, 1)[0]
    loss_new = float(train.compute_loss(net, xs, ys))
    print(f"compute_loss {loss_new:.8f} legacy {loss_old:.8f} diff {abs(loss_new - loss_old):.2e}")
    assert abs(loss_new - loss_old) < 1e-6
    # every term is active in this batch
    terms = train.loss_terms(net, xs, ys)
    assert all(float(v) > 0 for v in terms.values())
    assert float(train.total_loss(terms)) == pytest.approx(loss_new, abs=1e-6)


def test_update_matches_legacy_train_step(rng, tmp_path):
    """Loss, backward, clipping and the AdamW step together: the parameters
    after one update agree."""
    xs, ys = _synthetic_batch(rng, 6, 120)
    rec, loss_old, grad_norm_old, pdiff = _legacy_vs_new_step(xs, ys, SMALL, tmp_path)
    print(f"update: loss {rec['loss']:.8f} legacy {loss_old:.8f}; grad norm {rec['grad_norm']:.6f} "
          f"legacy {grad_norm_old:.6f}; max |param diff| {pdiff:.2e}")
    assert abs(rec["loss"] - loss_old) < 1e-6
    assert abs(rec["grad_norm"] - grad_norm_old) < 1e-4 * max(1.0, grad_norm_old)
    assert pdiff < 1e-6


def test_control_loss_is_masked_mean_over_active_steps(rng):
    """The control term is the mean squared error over the steps whose label
    mode is not -1: the passive prefix has no control target."""
    xs, ys = _synthetic_batch(rng, 4, 60, prefix=20)
    torch.manual_seed(0)
    net = M.build_model(SMALL).train()
    terms = train.loss_terms(net, xs, ys)
    ys_in = ys / torch.tensor([M.CONTROL_SCALE, 1.0])
    ys_in[..., 1] += 1
    with torch.no_grad():
        u_pred = net(xs / torch.tensor(M.STATES_SCALE), ys_in)[0][..., 0][:, :-1]
    err = (u_pred - ys[:, :-1, 0] / M.CONTROL_SCALE) ** 2
    active = ys[:, :-1, 1] != -1
    assert 0 < int(active.sum()) < active.numel()
    assert float(terms["control"]) == pytest.approx(float(err[active].mean()), rel=1e-5)
    assert float(terms["control"]) != pytest.approx(float(err.mean()), rel=1e-3)


@needs_pickle
def test_update_matches_legacy_on_archived_windows(tmp_path):
    """Real windows from the archived data through the checkpoint's architecture."""
    xs, ys = train.load_chunk(ARCHIVED_PICKLE)
    feats = train.state_features(xs)
    keep = train.upright_mask(feats)
    random.seed(3)
    data = train.WindowDataset(feats[keep], ys[keep])
    items = [data[i] for i in range(4)]
    xb = torch.stack([x for x, _ in items])
    yb = torch.stack([y for _, y in items])
    assert (yb[..., 1] == -1).any()                     # the passive prefix is in view
    rec, loss_old, grad_norm_old, pdiff = _legacy_vs_new_step(xb, yb, M.DEFAULT_ARCH, tmp_path)
    print(f"archived windows: loss {rec['loss']:.8f} legacy {loss_old:.8f} diff {abs(rec['loss'] - loss_old):.2e}; "
          f"grad norm {rec['grad_norm']:.6f} legacy {grad_norm_old:.6f}; max |param diff| {pdiff:.2e}")
    assert abs(rec["loss"] - loss_old) < 1e-6
    assert pdiff < 1e-6


# ---- filter and window sampler ---------------------------------------------
def test_upright_filter_matches_legacy(rng):
    N, T = 3000, 100
    # per-trajectory spreads straddle the thresholds so both outcomes occur
    theta_sd, theta_dot_sd = rng.uniform(0.05, 0.5, (N, 1)), rng.uniform(0.1, 1.0, (N, 1))
    xs = torch.tensor(np.stack([rng.uniform(-1, 1, (N, T)), rng.uniform(-2, 2, (N, T)),
                                rng.normal(0, 1, (N, T)) * theta_sd + rng.choice([0.0, math.pi], (N, 1)),
                                rng.normal(0, 1, (N, T)) * theta_dot_sd], axis=-1).astype(np.float32))
    feats_ref, mask_ref = _legacy_upright(xs)
    feats = train.state_features(xs)
    assert torch.equal(feats, feats_ref)
    mask = train.upright_mask(feats)
    assert torch.equal(mask, mask_ref)
    assert 0 < int(mask.sum()) < N
    # the thresholds, one at a time, on a trajectory that swings first
    def traj(theta_tail, theta_dot_tail):
        x = torch.zeros(1, T, 4)
        x[0, :, 2] = math.pi
        x[0, -40:, 2] = theta_tail
        x[0, -40:, 3] = theta_dot_tail
        return x
    cases = [(traj(0.0, 0.0), True),
             (traj(math.pi, 0.0), True),                         # hanging at rest passes |cos| > 0.9
             (traj(math.acos(0.9) - 1e-3, 0.0), True),
             (traj(math.acos(0.9) + 1e-3, 0.0), False),
             (traj(0.0, 0.999), True),
             (traj(0.0, 1.0), False)]
    spike = traj(0.0, 0.0)
    spike[0, -40, 3] = 1.5                                      # first step of the tail counts
    early = traj(0.0, 0.0)
    early[0, -41, 3] = 1.5                                      # the step before it does not
    cases += [(spike, False), (early, True)]
    for x, expected in cases:
        new, ref = train.upright_mask(train.state_features(x)), _legacy_upright(x)[1]
        assert bool(new[0]) == bool(ref[0]) == expected


@needs_pickle
def test_upright_filter_archived_count():
    xs, _ = train.load_chunk(ARCHIVED_PICKLE)
    mask = train.upright_mask(train.state_features(xs))
    assert torch.equal(mask, _legacy_upright(xs)[1])
    print(f"archived pickle: {int(mask.sum())}/{len(mask)} trajectories pass the upright filter")
    # 2801/3000 was the original archive's count; the generated stand-in keeps a different number
    expected = 2801 if "cartpole-gpt" not in ARCHIVED_PICKLE else int(mask.sum())
    assert int(mask.sum()) == expected and 0.6 < int(mask.sum()) / len(mask) < 1.0


def test_window_sampler_matches_legacy():
    Legacy = _legacy_window_class()
    for T in (560, 200):                                        # T <= window + prefix + 1 deviates on purpose (overrun fix)
        N = 6
        xs = torch.arange(N * T * 5, dtype=torch.float32).view(N, T, 5)
        ys = torch.arange(N * (T - 1) * 2, dtype=torch.float32).view(N, T - 1, 2)
        sys = torch.zeros(N)
        ref = Legacy(TensorDataset(xs, ys, sys, sys, sys), window_size=120)
        new = train.WindowDataset(xs, ys, window=120, zero_dyn_steps=50)
        random.seed(7)
        a = [ref[i % N][:2] for i in range(300)]
        random.seed(7)
        b = [new[i % N] for i in range(300)]
        starts = []
        for i, ((xa, ya), (xb, yb)) in enumerate(zip(a, b)):
            assert torch.equal(xa, xb) and torch.equal(ya, yb)
            starts.append(int(xa[0, 0].item()) // 5 - (i % N) * T)
        if T == 560:
            assert min(starts) >= 0 and max(starts) <= 439
            assert any(s <= 50 for s in starts) and any(s > 50 for s in starts)
            assert all(x.shape == (120, 5) and y.shape == (120, 2) for x, y in b)


# ---- data files -------------------------------------------------------------
def _write_npz(path, xs, ys):
    n = xs.shape[0]
    np.savez(path, xs=xs.numpy(), ys=ys.numpy(), cart_mass=np.full(n, 0.57), pole_mass=np.full(n, 0.127),
             pole_cog=np.full(n, 0.1778), dt=0.025, zero_dyn_steps=50, expert="lqr")


@needs_pickle
def test_load_chunk_pkl_and_npz(tmp_path):
    xs, ys = train.load_chunk(ARCHIVED_PICKLE)
    assert xs.shape == (3000, 560, 4) and ys.shape == (3000, 559, 2)
    assert xs.dtype == ys.dtype == torch.float32 and xs.device.type == "cpu"
    _write_npz(tmp_path / "batch_0.npz", xs[:32], ys[:32])
    x2, y2 = train.load_chunk(str(tmp_path / "batch_0.npz"))
    assert torch.equal(x2, xs[:32]) and torch.equal(y2, ys[:32])
    for i in (10, 2, 1):
        (tmp_path / f"batch_{i}.npz").touch()
    (tmp_path / "test_id_ctx50.npz").touch()
    names = [os.path.basename(f) for f in train.chunk_files(str(tmp_path))]
    assert names == ["batch_0.npz", "batch_1.npz", "batch_2.npz", "batch_10.npz"]
    assert train.chunk_files(ARCHIVED_PICKLE) == [ARCHIVED_PICKLE]


def _tiny_dataset(dir_, rng, n_files=2, n=40, T=200):
    """Synthetic npz chunks whose trajectories swing then settle upright, so
    the filter keeps them."""
    os.makedirs(dir_, exist_ok=True)
    for i in range(n_files):
        theta = np.concatenate([rng.uniform(-math.pi, math.pi, (n, T - 40)), rng.normal(0, 0.05, (n, 40))], axis=1)
        xs = np.stack([rng.uniform(-0.3, 0.3, (n, T)), rng.uniform(-1, 1, (n, T)), theta,
                       np.concatenate([rng.uniform(-5, 5, (n, T - 40)), rng.normal(0, 0.1, (n, 40))], axis=1)],
                      axis=-1).astype(np.float32)
        mode = np.ones((n, T - 1), dtype=np.float32)
        mode[:, :50] = -1.0
        mode[:, 50:100] = 0.0
        u = rng.uniform(-15, 15, (n, T - 1)).astype(np.float32) * (mode != -1)
        _write_npz(os.path.join(dir_, f"batch_{i}.npz"), torch.tensor(xs), torch.tensor(np.stack([u, mode], -1)))


def _small_args(data, out, extra):
    return ["--data", data, "--out", out, "--device", "cpu", "--workers", "0", "--batch", "8",
            "--n-layer", "2", "--n-embd", "64", "--n-head", "4", "--log-every", "1"] + extra


def test_npz_run_and_resume(tmp_path, rng):
    """Two npz chunks, 3 steps, resume from state.pt for 3 more: the step
    counter, the schedule and the checkpoint names continue."""
    data = str(tmp_path / "data")
    _tiny_dataset(data, rng)
    out = str(tmp_path / "run")
    net, losses = train.main(_small_args(data, out, ["--max-steps", "3", "--save-every", "2"]))
    assert len(losses) == 3
    assert sorted(os.listdir(out)) == ["checkpoint_epoch1_step2.pt", "checkpoint_epoch1_step3.pt", "config.yaml", "state.pt"]
    arch = M.arch_from_config(os.path.join(out, "config.yaml"))
    assert (arch["n_layer"], arch["n_embd"], arch["n_head"]) == (2, 64, 4)
    net2, losses2 = train.main(_small_args(data, out, ["--max-steps", "6", "--save-every", "2",
                                                        "--resume", os.path.join(out, "state.pt")]))
    assert len(losses2) == 3
    ck = torch.load(os.path.join(out, "checkpoint_epoch1_step6.pt"), map_location="cpu", weights_only=False)
    assert ck["train_step"] == 6 and ck["epoch"] == 1 and ck["lr_scheduler_state_dict"]["last_epoch"] == 6
    # the lr after the resumed run equals that of an uninterrupted 6-step run
    _, _ = train.main(_small_args(data, str(tmp_path / "straight"), ["--max-steps", "6"]))
    straight = torch.load(os.path.join(tmp_path, "straight", "checkpoint_epoch1_step6.pt"), map_location="cpu", weights_only=False)
    assert ck["optimizer_state_dict"]["param_groups"][0]["lr"] == straight["optimizer_state_dict"]["param_groups"][0]["lr"]
    # the first run's final weights are what the second run started from
    first = torch.load(os.path.join(out, "checkpoint_epoch1_step3.pt"), map_location="cpu", weights_only=False)
    reloaded = M.load_checkpoint(os.path.join(out, "checkpoint_epoch1_step3.pt"))
    for (k, v), p in zip(first["model_state_dict"].items(), reloaded.state_dict().values()):
        assert torch.equal(v, p), k


# ---- smoke run on the archived data ------------------------------------------
@needs_pickle
def test_smoke_run_on_archived_pickle(tmp_path):
    """20 steps on batch_test_0_50.pkl (CUDA when present, batch 16 to keep the
    memory modest): the loss decreases and the checkpoint reproduces the
    in-memory model."""
    out = tmp_path / "run"
    arch = [] if DEVICE == "cuda" else ["--n-layer", "2", "--n-embd", "64", "--n-head", "4"]
    net, losses = train.main(["--data", ARCHIVED_PICKLE, "--out", str(out), "--max-steps", "20", "--batch", "16",
                              "--device", DEVICE, "--log-every", "5", "--save-every", "10"] + arch)
    assert len(losses) == 20
    first, last = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
    print(f"smoke ({DEVICE}): loss {losses[0]:.4f} -> {losses[-1]:.4f}; mean of first 5 {first:.4f}, last 5 {last:.4f}")
    assert last < first
    ck = out / "checkpoint_epoch1_step20.pt"
    assert ck.exists() and (out / "checkpoint_epoch1_step10.pt").exists() and (out / "state.pt").exists()
    d = torch.load(ck, map_location="cpu", weights_only=False)
    assert {"model_state_dict", "optimizer_state_dict", "train_step", "lr_scheduler_state_dict", "epoch", "loss"} <= set(d)
    assert d["train_step"] == 20 and d["epoch"] == 1 and d["loss"] == losses[-1]
    assert not any(k.startswith("module.") for k in d["model_state_dict"])

    loaded = M.load_checkpoint(str(ck), DEVICE)
    xs, ys = train.load_chunk(ARCHIVED_PICKLE)
    xb = (train.state_features(xs[:4, :120]) / torch.tensor(M.STATES_SCALE)).to(DEVICE)
    yb = (ys[:4, :120] / torch.tensor([M.CONTROL_SCALE, 1.0])).to(DEVICE)
    yb[..., 1] += 1
    with torch.no_grad():
        a = net.eval()(xb, yb)
        b = loaded(xb, yb)
    worst = max(float((p - q).abs().max()) for p, q in zip(a, b))
    print(f"checkpoint reload: max |output diff| {worst:.2e}")
    assert worst < 1e-6
    del net, loaded
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
