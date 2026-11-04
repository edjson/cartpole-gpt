"""The realistic rig model (plant.RigConfig), its expert, and the rig data path."""
import math
import os

import numpy as np
import pytest
import torch
from scipy.linalg import solve_discrete_are

import expert
import plant
import train


def _nominal(n, **over):
    s = {k: np.full(n, float(v)) for k, v in plant.RIG_NOMINAL.items()}
    s.update({k: np.full(n, float(v)) for k, v in over.items()})
    return s


def test_rig_dynamics_reduce_to_the_voltage_plant():
    st = torch.tensor([[0.1, 0.4, math.pi - 0.5, 1.0], [0.0, -0.3, 0.2, -2.0]], dtype=torch.float64)
    v = torch.tensor([2.0, -4.0], dtype=torch.float64)
    p = {k: t.double() for k, t in plant.rig_tensors(_nominal(2, bp=0.0)).items()}
    # parameters pass through float32 in rig_tensors
    assert torch.allclose(plant.deriv_rig(st, v, p), plant.deriv_volts(st, v, plant.JEQ, plant.POLE_MASS, plant.POLE_COG), rtol=1e-6)


def test_delay_limits():
    cfg = plant.RigConfig()
    st = torch.tensor([[0.0, 0.1, math.pi - 0.3, 0.5]])
    vp, vn = torch.tensor([1.0]), torch.tensor([-3.0])
    p0, p1 = plant.rig_tensors(_nominal(1, delay=0.0)), plant.rig_tensors(_nominal(1, delay=1.0))
    assert torch.equal(plant.step_rig(st, vp, vn, p0, cfg), plant.step_rig(st, vn, vn, p0, cfg))
    assert torch.equal(plant.step_rig(st, vp, vn, p1, cfg), plant.step_rig(st, vp, vp, p1, cfg))
    big = plant.step_rig(st, torch.tensor([99.0]), torch.tensor([99.0]), p0, cfg)
    assert torch.equal(big, plant.step_rig(st, torch.tensor([cfg.v_limit]), torch.tensor([cfg.v_limit]), p0, cfg))


def test_sensor_quantizes_and_filters():
    cfg = plant.RigConfig()
    s = torch.tensor([[0.0, 0.2, math.pi, 0.0]], dtype=torch.float64)
    p = {k: torch.zeros(1, dtype=torch.float64) for k in plant.RIG_PARAMS}
    p.update(cart=torch.tensor([1e9], dtype=torch.float64), pole=torch.tensor([0.1], dtype=torch.float64),
             cog=torch.tensor([0.2], dtype=torch.float64))
    sens = plant.SensorFilter(s, cfg)
    assert float(sens.read()[0, 1]) == 0.0                       # the filter starts at rest
    for _ in range(20):
        s = plant.step_rig(s, torch.zeros(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64), p, cfg, sens)
    obs = sens.read()
    assert abs(float(obs[0, 1]) - 0.2) < 0.01                    # converged to the true speed
    assert abs(float(obs[0, 0]) - float(s[0, 0])) <= plant.K_EC / 2 + 1e-12
    assert abs(float(obs[0, 0]) / plant.K_EC - round(float(obs[0, 0]) / plant.K_EC)) < 1e-6


def test_fractional_delay_lqr_matches_scipy():
    cfg = plant.RigConfig()
    sysd = plant.sample_rig_systems(6, cfg, "id", np.random.default_rng(0))
    p = plant.rig_tensors(sysd)
    K, _ = expert.rig_lqr(p, cfg)
    A, B = expert.rig_linear({k: v.double() for k, v in p.items()})
    for i in range(6):
        d = round(sysd["delay"][i] * cfg.n_sub) / cfg.n_sub
        t = lambda x: torch.tensor([x], dtype=torch.float64)
        Ad, _ = expert._phi_gamma(A[i:i + 1], B[i:i + 1], t(cfg.dt))
        phr, gr = expert._phi_gamma(A[i:i + 1], B[i:i + 1], t((1 - d) * cfg.dt))
        _, gd = expert._phi_gamma(A[i:i + 1], B[i:i + 1], t(d * cfg.dt))
        Aa = np.zeros((5, 5)); Aa[:4, :4] = Ad[0]; Aa[:4, 4:] = (phr @ gd)[0]
        Ba = np.zeros((5, 1)); Ba[:4] = gr[0]; Ba[4, 0] = 1
        P = solve_discrete_are(Aa, Ba, np.diag(expert.RIG_LQR_Q), np.array([[expert.RIG_LQR_R]]))
        Ks = np.linalg.solve(expert.RIG_LQR_R + Ba.T @ P @ Ba, Ba.T @ P @ Aa)
        assert np.abs(K[i].numpy() - Ks[0]).max() < 1e-4 * np.abs(Ks).max()


def test_expert_swings_up_the_rig_point():
    """Nominal rig, mid-range pivot friction, full step of delay, sensors on.  (The weak
    corner is top pivot friction with a full step of delay: 6/16 at the rig point;
    train.py's upright filter drops those failures.)"""
    cfg = plant.RigConfig()
    offsets = np.linspace(-1, 1, 8)
    ics = np.zeros((8, 4)); ics[:, 2] = math.pi + offsets
    ex = expert.RigExpert(_nominal(8, bp=0.0005), cfg)
    _, ys, _ = ex.rollout(torch.tensor(ics, dtype=torch.float32), 401, 0, 0.0)
    tr = ex.true_states
    up = (plant.angle_from_upright(tr[:, :, 2]) < math.radians(5)).numpy()
    held = [max((len(r) for r in "".join("1" if u else "0" for u in row).split("0")), default=0) for row in up]
    assert sum(h >= 167 for h in held) == 8
    assert float(tr[:, :, 0].abs().max()) < plant.X_WATCHDOG
    assert float(ys[..., 0].abs().max()) <= cfg.v_limit + 1e-6


def test_array_split_is_reproducible(tmp_path):
    """A file is the same whether written alone (--first-file) or in a longer run."""
    common = ["--expert", "rig", "--batch", "3", "--steps", "40", "--device", "cpu", "--no-tests"]
    expert.main(["--out", str(tmp_path / "all"), "--n-train", "3"] + common)
    expert.main(["--out", str(tmp_path / "one"), "--n-train", "1", "--first-file", "2"] + common)
    a, b = np.load(tmp_path / "all" / "batch_2.npz"), np.load(tmp_path / "one" / "batch_2.npz")
    assert np.array_equal(a["xs"], b["xs"]) and np.array_equal(a["ys"], b["ys"]) and np.array_equal(a["rig_beq"], b["rig_beq"])
    assert sorted(os.listdir(tmp_path / "one")) == ["batch_2.npz"]


def test_rig_train_and_eval_smoke(tmp_path):
    import eval as E
    data, run = str(tmp_path / "data"), str(tmp_path / "run")
    expert.main(["--expert", "rig", "--out", data, "--smoke", "--device", "cpu"])
    meta = train.chunk_meta(os.path.join(data, "batch_0.npz"))
    assert float(meta["v_limit"]) == 5.0 and int(meta["zero_dyn_steps"]) == 25 and "rig_config" in meta
    train.main(["--data", data, "--out", run, "--device", "cpu", "--workers", "0", "--batch", "4", "--max-steps", "2",
                "--n-layer", "2", "--n-embd", "64", "--n-head", "4"])
    conf = E.run_config(run)
    assert conf["scaling"]["control_scale"] == 5.0 and conf["scaling"]["context"] == 25 and conf["data"]["plant"] == "rig"
    out = str(tmp_path / "eval.csv")
    assert E.main(["--checkpoint", run, "--device", "cpu", "--n", "2", "--episode-s", "1", "--beq", "6", "--delay", "0.5",
                   "--out", out]) == 0
    import csv
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 2 and all(float(r["rig_beq"]) == 6.0 and float(r["rig_delay"]) == 0.5 for r in rows)
    assert all(float(r["peak_abs_V"]) <= 5.0 + 1e-6 for r in rows)


def test_skip_existing_resumes_identically(tmp_path):
    """After a killed run (one truncated, one missing file), --skip-existing
    leaves complete files alone and refills the rest exactly."""
    common = ["--expert", "rig", "--batch", "3", "--steps", "40", "--device", "cpu", "--n-train", "3",
              "--contexts", "1"]
    full, part = tmp_path / "full", tmp_path / "part"
    expert.main(["--out", str(full)] + common)
    expert.main(["--out", str(part)] + common)
    (part / "batch_1.npz").write_bytes((part / "batch_1.npz").read_bytes()[:500])    # truncated
    os.remove(part / "batch_2.npz")                                                  # missing
    kept = os.path.getmtime(part / "batch_0.npz")
    expert.main(["--out", str(part), "--skip-existing"] + common)
    assert os.path.getmtime(part / "batch_0.npz") == kept
    for name in sorted(os.listdir(full)):
        a, b = np.load(full / name), np.load(part / name)
        assert np.array_equal(a["xs"], b["xs"]) and np.array_equal(a["ys"], b["ys"]), name
    with np.load(full / "batch_0.npz") as d:
        assert "xs_true" not in d.files and "peak_abs_x" in d.files      # training files: no true states
    with np.load(full / "test_id_ctx1.npz") as d:
        assert "xs_true" in d.files                                     # test files keep them
