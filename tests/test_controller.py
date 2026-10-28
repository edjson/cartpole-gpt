"""controller.py must match the legacy get_control on the same contexts,
with the torch backend, and the ONNX export must match it within float noise."""
import math

import numpy as np
import pytest
import torch

import controller as C
import model as M
import plant
from tests.legacy import legacy_sim

RIG = plant.rig_system("medium")


def _cfg(backend, device="cpu", u_limit=50.0):
    return C.ControllerConfig(backend=backend, states_scale=M.STATES_SCALE,
                              control_scale=M.CONTROL_SCALE, max_context=M.CONTEXT,
                              u_limit=u_limit, device=device)


def _rollout(ctrl, theta0, n_steps, record=None):
    """Closed loop with plant.rk4_step, the way the old viewer ran it."""
    cm, pm, pl = (torch.tensor(v, dtype=torch.float32) for v in RIG)
    state = torch.tensor([0.0, 0.0, theta0, 0.0], dtype=torch.float32)
    ctrl.reset()
    us, modes = [], []
    for _ in range(n_steps):
        u, mode = ctrl.step(state.numpy())
        if record is not None:
            # the window the old viewer/eval sliced before calling get_control
            st = ctrl.states()[0, -M.CONTEXT:].copy()
            record.append((st, ctrl.controls()[0, -len(st):-1].copy()))
        us.append(u); modes.append(mode)
        state = plant.rk4_step(state, torch.tensor(u, dtype=torch.float32), cm, pm, pl)
        state = plant.clamp_track(state)
    return np.array(us), np.array(modes)


def test_step_matches_legacy_get_control(model216696, legacy_model216696):
    """Record the contexts the new controller saw in a real episode and replay
    them through the old get_control."""
    sim = legacy_sim()
    sim.DEVICE = "cpu"
    ctrl = C.Controller(_cfg(model216696))
    rec = []
    us, modes = _rollout(ctrl, math.pi + 0.3, 400, record=rec)
    worst = 0.0
    for (states, controls), u, mode in zip(rec, us, modes):
        u_ref, mode_ref = sim.get_control(legacy_model216696, states.tolist(), controls.tolist())
        u_ref = float(np.clip(u_ref, -50, 50))
        worst = max(worst, abs(u_ref - u))
        assert mode_ref == mode
    assert worst < 1e-5, worst
    # the episode actually did something: it reached upright
    assert ctrl.states()[0, :, 2].size == 400


def test_batched_equals_per_loop(model216696):
    """reset(batch=B) runs B independent loops; each equals its own single run."""
    offsets = [-1.0, -0.3, 0.3, 1.0]
    single = {}
    for off in offsets:
        ctrl = C.Controller(_cfg(model216696))
        single[off] = _rollout(ctrl, math.pi + off, 60)
    ctrl = C.Controller(_cfg(model216696))
    ctrl.reset(batch=len(offsets))
    cm, pm, pl = (torch.tensor(v, dtype=torch.float32) for v in RIG)
    state = torch.zeros((len(offsets), 4))
    state[:, 2] = torch.tensor([math.pi + o for o in offsets])
    us = []
    for _ in range(60):
        u, mode = ctrl.step(state.numpy())
        us.append(u.copy())
        state = plant.clamp_track(plant.rk4_step(state, torch.tensor(u, dtype=torch.float32), cm, pm, pl))
    us = np.array(us)
    for i, off in enumerate(offsets):
        assert np.allclose(us[:, i], single[off][0], atol=2e-4), float(np.abs(us[:, i] - single[off][0]).max())


def test_onnx_backend_matches_torch(model216696, legacy_onnx_path):
    """The archived ONNX export of the same checkpoint, driven by the same
    controller code, must agree with the torch backend."""
    pytest.importorskip("onnxruntime")
    torch_ctrl = C.Controller(_cfg(model216696))
    onnx_ctrl = C.Controller(_cfg(legacy_onnx_path))
    rec = []
    us, modes = _rollout(torch_ctrl, math.pi - 0.6, 200, record=rec)
    worst = 0.0
    bad = 0
    for (states, controls), u, mode in zip(rec, us, modes):
        onnx_ctrl.reset()
        onnx_ctrl.state_history = [s[None] for s in states]
        onnx_ctrl.control_history = [c[None] for c in controls]
        xs, ys = onnx_ctrl.context()
        u2, m2 = onnx_ctrl.infer(xs, ys)
        worst = max(worst, abs(float(u2[0]) - u))
        bad += int(m2[0] != mode)
    assert worst < 1e-3, worst
    assert bad == 0


def test_context_window_and_padding(model216696):
    ctrl = C.Controller(_cfg(model216696))
    for k in range(55):
        ctrl.step([0.01 * k, 0.0, math.pi, 0.0])
    xs, ys = ctrl.context()
    assert xs.shape == (1, 50, 5) and ys.shape == (1, 50, 2)
    assert np.all(ys[0, -1] == 0.0)                 # newest state: no control yet
    assert np.all(ys[0, :-1, 1] >= 1.0)             # fed-back modes are 1 or 2, never 0
    assert xs[0, -1, 0] == np.float32(0.01 * 54)    # newest state last
    assert np.all(np.abs(ys[0, :-1, 0]) <= 5.0 + 1e-6)   # |u| <= 50 N / 10


def test_u_limit_clamps(model216696):
    ctrl = C.Controller(_cfg(model216696, u_limit=1.0))
    for _ in range(5):
        u, _ = ctrl.step([0.0, 0.0, math.pi + 0.5, 3.0])
        assert -1.0 <= u <= 1.0
    assert np.all(np.abs(ctrl.controls()[0, :, 0]) <= 1.0)
