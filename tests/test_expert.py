"""expert.py: the energy + LQR expert must reproduce the legacy generator
exactly; the DDP expert must solve the rig point within the force bound."""
import math
import os
import pickle

import numpy as np
import pytest
import torch

import expert
import plant
from tests.conftest import ARCHIVED_PICKLE
from tests.legacy import legacy_expert, legacy_sampler_ic


def _systems(rng, n):
    return plant.sample_systems(n, "id", rng)


def _legacy_run(systems, ics, context, test_mode, device="cpu", seed=None):
    ex = legacy_expert()
    cm, pm, pl = (torch.tensor(v, dtype=torch.float32, device=device) for v in systems)
    x0 = torch.tensor(ics, dtype=torch.float32, device=device)
    if seed is not None:
        torch.manual_seed(seed)
    _, ys, u, m = ex.checking(x0, 14, m_c=cm, m_1=pm, l_1=pl, dt=0.025, device=device,
                              test_mode={"on": test_mode, "context": context})
    return ys, u, m


@pytest.mark.parametrize("context", [1, 50])
def test_lqr_matches_legacy_test_mode(rng, context):
    """No noise: xs, u and modes bit-equal to legacy checking()."""
    n = 64
    systems = _systems(rng, n)
    ics = expert.sample_ics(n, rng)
    ys_ref, u_ref, m_ref = _legacy_run(systems, ics, context, True)
    xs, ys, ok = expert.generate("lqr", systems, ics, 560, context, 0.0, "cpu")
    assert torch.equal(xs, ys_ref) and torch.equal(ys[..., 0], u_ref) and torch.equal(ys[..., 1], m_ref)
    assert bool(ok.all())
    assert torch.all(ys[:, :context, 1] == -1) and torch.all(ys[:, context, 1] != -1)


def test_lqr_training_noise_matches_legacy(rng):
    """Training mode draws one randn (B,4) per step and kicks the stabilising
    trajectories: the same torch seed gives the same data as the old code."""
    n = 32
    systems = _systems(rng, n)
    ics = expert.sample_ics(n, rng)
    ys_ref, u_ref, m_ref = _legacy_run(systems, ics, 50, False, seed=7)
    torch.manual_seed(7)
    xs, ys, _ = expert.generate("lqr", systems, ics, 560, 50, expert.STAB_NOISE, "cpu")
    assert torch.equal(xs, ys_ref) and torch.equal(ys[..., 0], u_ref) and torch.equal(ys[..., 1], m_ref)
    assert float((ys[..., 1] == 1).float().mean()) > 0.3     # the batch does stabilise


def test_ic_sampler_matches_legacy():
    legacy_ic = legacy_sampler_ic()
    sampler = type("S", (), dict(theta_limit=np.pi / 2, thetadot_limit=1.0))()   # CartPoleSampler2's attributes
    np.random.seed(3)
    ref = legacy_ic(sampler, size=16)
    np.random.seed(3)
    new = expert.sample_ics(16)
    assert np.array_equal(ref, new)


@pytest.mark.skipif(not os.path.exists(ARCHIVED_PICKLE) or "cartpole-gpt" in ARCHIVED_PICKLE,
                    reason="original archived pickle not present")
def test_archived_pickle_regenerates():
    """The archived test batch (ctx 50, no noise) regenerated from its own
    systems and initial states."""
    orig = torch.load
    torch.load = lambda *a, **k: orig(*a, **{**k, "map_location": "cpu", "weights_only": False})
    try:
        with open(ARCHIVED_PICKLE, "rb") as f:
            xs_a, ys_a, cm, pm, pl = pickle.load(f)
    finally:
        torch.load = orig
    n = 256
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    systems = (np.asarray(cm)[:n], np.asarray(pm)[:n], np.asarray(pl)[:n])
    xs, ys, _ = expert.generate("lqr", systems, xs_a[:n, 0].numpy(), 560, 50, 0.0, dev)
    xs, ys = xs.cpu(), ys.cpu()
    prefix = float((xs[:, :51] - xs_a[:n, :51]).abs().max())
    early = float((xs[:, :100] - xs_a[:n, :100]).abs().max())
    close = float(((xs - xs_a[:n]).abs().amax(dim=(1, 2)) < 1e-3).float().mean())
    print(f"archived: prefix max|diff| {prefix:.2e}, first 100 steps {early:.2e}, "
          f"trajectories within 1e-3 over all 560 steps: {100 * close:.1f}%")
    assert prefix < 1e-4 and early < 1e-2


def test_ddp_derivatives_match_numdiff():
    crocoddyl = pytest.importorskip("crocoddyl")
    cm, pm, pl = plant.rig_system()
    for terminal in (False, True):
        dam = expert._CartpoleDAM.build(cm, pm, pl, terminal=terminal)
        nd = crocoddyl.DifferentialActionModelNumDiff(dam, True)
        d, dn = dam.createData(), nd.createData()
        rng = np.random.default_rng(0)
        for _ in range(20):
            x = rng.uniform(-1, 1, 4) * np.array([0.3, math.pi, 1.5, 6.0])
            u = rng.uniform(-15, 15, 1)
            dam.calc(d, x, u); dam.calcDiff(d, x, u)
            nd.calc(dn, x, u); nd.calcDiff(dn, x, u)
            assert abs(d.cost - dn.cost) < 1e-9
            for name, tol in (("Fx", 1e-4), ("Fu", 1e-5), ("Lx", 1e-5), ("Lu", 1e-6), ("Lxx", 1e-5), ("Luu", 1e-6)):
                a, b = np.asarray(getattr(d, name)), np.asarray(getattr(dn, name))
                assert np.abs(a - b).max() < tol * max(1.0, np.abs(b).max()), (name, terminal, np.abs(a - b).max())


def test_ddp_expert_rig_point():
    """Two initial conditions at the rig point: the DDP solution replays to a
    held upright within +-15 N, in the LQR expert's data format."""
    pytest.importorskip("crocoddyl")
    cm, pm, pl = plant.rig_system()
    ics = np.array([[0, 0, math.pi + 0.3, 0.0], [0, 0, math.pi - 1.0, 0.5]])
    systems = tuple(np.full(2, v) for v in (cm, pm, pl))
    xs, ys, ok = expert.generate("ddp", systems, ics, 560, 50, 0.0, "cpu")
    ex = expert.DDPExpert(*(torch.tensor(np.full(2, v), dtype=torch.float32) for v in (cm, pm, pl)))
    xs2, ys2, ok2 = ex.rollout(torch.tensor(ics, dtype=torch.float32), 560, 50, 0.0)
    for conv, iters, secs, acc in ex.stats:
        print(f"ddp: converged {conv} iters {iters} {secs:.1f} s accepted {acc}")
    assert xs.shape == (2, 560, 4) and ys.shape == (2, 559, 2)
    assert bool(ok.all()), "DDP solution rejected; fell back to LQR labels"
    assert float(ys[..., 0].abs().max()) <= 15.0 + 1e-6
    assert torch.all(ys[:, :50, 1] == -1) and set(ys[:, 50:, 1].unique().tolist()) <= {0.0, 1.0}
    dev = plant.angle_from_upright(xs[:, -100:, 2])
    assert float(dev.max()) < math.radians(5.0)
    assert float(xs[..., 0].abs().max()) <= plant.TRACK_HALF
    # the DDP labels differ from the LQR labels (it is a different optimizer)
    xs_l, ys_l, _ = expert.generate("lqr", systems, ics, 560, 50, 0.0, "cpu")
    assert float((ys[:, 50:, 0] - ys_l[:, 50:, 0]).abs().mean()) > 0.01


def test_cli_smoke(tmp_path):
    out = str(tmp_path / "smoke")
    expert.main(["--out", out, "--smoke", "--device", "cpu"])
    names = sorted(os.listdir(out))
    assert names == ["batch_0.npz", "batch_1.npz", "test_id_ctx1.npz", "test_id_ctx50.npz",
                     "test_ood_ctx1.npz", "test_ood_ctx50.npz"]
    with np.load(os.path.join(out, "batch_0.npz")) as d:
        assert d["xs"].shape == (4, 560, 4) and d["ys"].shape == (4, 559, 2)
        assert d["xs"].dtype == np.float32 and float(d["dt"]) == plant.DT and int(d["zero_dyn_steps"]) == 50
        assert str(d["expert"]) == "lqr" and d["expert_ok"].all()
    with np.load(os.path.join(out, "test_ood_ctx1.npz")) as d:
        assert np.all(d["ys"][:, 0, 1] == -1) and np.all(d["ys"][:, 1, 1] != -1)
        assert plant.SYSTEM_RANGES["ood"]["cart"][0] <= d["cart_mass"].min() <= d["cart_mass"].max() <= plant.SYSTEM_RANGES["ood"]["cart"][1]
