"""plant.py must reproduce the legacy integrators bit-for-bit (float32)."""
import math

import numpy as np
import pytest
import torch

import plant
from tests.legacy import legacy_expert, legacy_sim

RIG = plant.rig_system("medium")


def _random_states(rng, n):
    s = np.stack([rng.uniform(-0.4, 0.4, n), rng.uniform(-2, 2, n),
                  rng.uniform(-2 * math.pi, 2 * math.pi, n), rng.uniform(-8, 8, n)], axis=-1)
    return s.astype(np.float32)


def test_quanser_constants_match_handoff():
    assert plant.FORCE_PER_VOLT == pytest.approx(1.7265, abs=1e-3)
    assert plant.KV_BEMF == pytest.approx(7.7443, abs=2e-3)
    assert plant.JEQ == pytest.approx(0.70313, abs=1e-4)
    assert plant.rig_system() == (0.57, 0.127, 0.1778)
    assert plant.PENDULUMS["long"]["cog"] == 0.3302 and plant.PENDULUMS["long"]["mass"] == 0.230
    assert plant.TRACK_HALF == pytest.approx(0.407) and plant.X_WATCHDOG == 0.3


def test_rk4_matches_legacy_viewer_per_sample(rng):
    """sim_2d_cartpole.rk4_step (95c9a3d): single state, float32 tensors, u.item()."""
    sim = legacy_sim()
    states = _random_states(rng, 200)
    forces = rng.uniform(-50, 50, 200).astype(np.float32)
    cm, pm, pl = (torch.tensor(v, dtype=torch.float32) for v in RIG)
    worst = 0.0
    for s, f in zip(states, forces):
        st = torch.tensor(s)
        ref = sim.rk4_step(st, torch.tensor([f]), plant.DT, cm, pm, pl)
        new = plant.rk4_step(st, torch.tensor(f), cm, pm, pl)
        worst = max(worst, float((ref - new).abs().max()))
    assert worst == 0.0, f"max |diff| {worst}"


def test_rk4_matches_legacy_expert_batched(rng):
    """workCon_cartpole_aigym.step (95c9a3d): batched float32 with per-system params."""
    ex = legacy_expert()
    n = 512
    states = torch.tensor(_random_states(rng, n))
    forces = torch.tensor(rng.uniform(-15, 15, n).astype(np.float32))
    cm = torch.tensor(rng.uniform(0.3, 0.7, n).astype(np.float32))
    pm = torch.tensor(rng.uniform(0.05, 0.25, n).astype(np.float32))
    pl = torch.tensor(rng.uniform(0.08, 0.36, n).astype(np.float32))
    ref = ex.step(states, forces, cm, pm, pl, plant.DT)
    new = plant.rk4_step(states, forces, cm, pm, pl)
    assert float((ref - new).abs().max()) == 0.0


def test_clamp_track_matches_legacy(rng):
    sim = legacy_sim()
    for x in (-0.5, -0.407, -0.1, 0.0, 0.3, 0.407, 0.9):
        for xd in (-1.0, 0.0, 1.0):
            st = torch.tensor([x, xd, 1.0, -2.0], dtype=torch.float32)
            ref = sim.enforce_track_limits(st, plant.TRACK_HALF)
            new = plant.clamp_track(st)
            assert torch.equal(ref, new), (x, xd, ref, new)
    # batched call equals per-sample calls
    batch = torch.tensor([[0.5, 1.0, 0, 0], [-0.5, 1.0, 0, 0], [0.1, -1.0, 0, 0]], dtype=torch.float32)
    out = plant.clamp_track(batch)
    for i in range(3):
        assert torch.equal(out[i], plant.clamp_track(batch[i]))


def test_substeps_converge():
    """Finer substeps change the answer only at the integration-error level."""
    st = torch.tensor([0.0, 0.0, math.pi + 0.3, 0.0])
    cm, pm, pl = RIG
    a = plant.rk4_step(st.double(), 10.0, cm, pm, pl, substeps=1)
    b = plant.rk4_step(st.double(), 10.0, cm, pm, pl, substeps=8)
    assert float((a - b).abs().max()) < 1e-4   # RK4 truncation error of one 25 ms step


def test_motor_equation_round_trip():
    f = torch.tensor([-15.0, 0.0, 7.5])
    xd = torch.tensor([0.5, -0.2, 0.0])
    v = plant.force_to_volts(f, xd, drag=plant.KV_BEMF + plant.BEQ)
    assert torch.allclose(plant.motor_force(v, xd), f, atol=1e-5)
    # back-EMF-only compensation leaves the friction uncompensated
    v2 = plant.force_to_volts(f, xd)
    assert torch.allclose(plant.motor_force(v2, xd), f - plant.BEQ * xd, atol=1e-5)
    # 15 N at standstill is inside the 10 V DAC ceiling
    assert float(plant.force_to_volts(torch.tensor(15.0), torch.tensor(0.0))) < plant.V_CEILING


def test_voltage_plant_is_force_plant_with_motor_force():
    """deriv_volts is deriv() evaluated at the motor's net force, and the
    voltage integrator is self-consistent under substepping."""
    st = torch.tensor([[0.1, 0.4, math.pi - 0.5, 1.0], [0.0, -0.3, 0.2, -2.0]], dtype=torch.float64)
    v = torch.tensor([2.0, -7.0], dtype=torch.float64)
    f = plant.motor_force(v, st[:, 1])
    a = plant.deriv_volts(st, v, plant.JEQ, plant.POLE_MASS, plant.POLE_COG)
    b = plant.deriv(st, f, plant.JEQ, plant.POLE_MASS, plant.POLE_COG)
    assert torch.equal(a, b)
    one = plant.rk4_step_volts(st, v, substeps=1)
    eight = plant.rk4_step_volts(st, v, substeps=8)
    assert float((one - eight).abs().max()) < 1e-3   # RK4 truncation error, 7 V and 2 rad/s


def test_angle_helpers():
    th = torch.tensor([0.0, math.pi, -math.pi, 2 * math.pi + 0.1, -0.2])
    assert torch.allclose(plant.angle_from_upright(th), torch.tensor([0.0, math.pi, math.pi, 0.1, 0.2]), atol=1e-6)
    assert torch.allclose(plant.nearest_upright(th), torch.tensor([0.0, 0.0, 0.0, 2 * math.pi, 0.0]), atol=1e-6)
    assert np.allclose(plant.angle_from_upright(np.array([2 * math.pi + 0.1])), [0.1])
