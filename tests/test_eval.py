"""eval.py must reproduce the legacy run_episode (strict criterion, no track,
ideal actuator, one loop per trial) on the 16 rig initial conditions, and the
batched loop must agree with the per-trial loop up to what floating-point
rounding does to a chaotic swing-up, which is reported rather than hidden."""
import csv

import numpy as np
import pytest
import torch

# the repo's eval.py.  tests.legacy later registers a stub module of the same
# name (the old repo's eval.py) and, finding this one, hangs its attribute on it.
import eval as E
import model as M
import plant
from tests.legacy import legacy_eval, legacy_sim

RIG = plant.rig_system("medium")
OFFSETS = E.ic_offsets(16)
LEGACY_KW = dict(criterion="strict", track="none", actuator="ideal", n_steps=1000, hold_steps=500)
COMPARED = ("outcome", "steps", "time_to_upright_s", "longest_balance_steps", "peak_abs_x_m",
            "peak_theta_dev_deg", "control_effort")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _table(title, a, b):
    print(f"\n{title}")
    print(f"{'offset':>7} " + " ".join(f"{k:>23}" for k in COMPARED))
    for off, ra, rb in zip(OFFSETS, a, b):
        print(f"{off:7.3f} " + " ".join(f"{str(ra[k]):>11}{'=' if ra[k] == rb[k] else '#'}{str(rb[k]):<11}" for k in COMPARED))


@pytest.fixture(scope="module")
def legacy_rows(legacy_model216696):
    """The old loop on the CPU: 16 episodes of up to 1000 forward passes each."""
    sim = legacy_sim()
    sim.DEVICE = "cpu"
    ev = legacy_eval()
    ev.DEVICE = "cpu"
    return [ev.run_episode(*RIG, legacy_model216696, None, float(off))[0] for off in OFFSETS]


@pytest.fixture(scope="module")
def per_trial_rows(model216696):
    ctrl = E.build_controller(model216696, "cpu", 50.0)
    ics = E.initial_states(OFFSETS)
    return [E.run_episodes(ctrl, *RIG, ics[i:i + 1], **LEGACY_KW)[0] for i in range(len(ics))]


def test_per_trial_matches_legacy(legacy_rows, per_trial_rows):
    _table("legacy run_episode (CPU) | new per-trial (CPU)", legacy_rows, per_trial_rows)
    for leg, new in zip(legacy_rows, per_trial_rows):
        assert new["outcome"] == leg["outcome"]
        assert new["time_to_upright_s"] == leg["time_to_upright_s"]
        assert new["longest_balance_steps"] == leg["longest_balance_steps"]
        assert abs(new["peak_abs_x_m"] - leg["peak_abs_x_m"]) <= 1e-3
    identical = sum(all(n[k] == l[k] for k in COMPARED) for n, l in zip(per_trial_rows, legacy_rows))
    print(f"ICs identical in every compared column: {identical}/16; strict success "
          f"{sum(r['success'] for r in per_trial_rows)}/16 (legacy {sum(r['success'] for r in legacy_rows)}/16)")


def test_batched_matches_per_trial(ckpt_path, model216696, per_trial_rows):
    """One batch of 16 against 16 loops of 1.  Batched GEMMs (and, on the CPU,
    the vectorised sin/cos of the plant) round differently and the swing-up
    amplifies that, so a marginal IC can land differently; the table shows it."""
    model = M.load_checkpoint(ckpt_path, DEVICE) if DEVICE == "cuda" else model216696   # never move the shared fixture
    ctrl = E.build_controller(model, DEVICE, 50.0)
    batched = E.run_episodes(ctrl, *RIG, E.initial_states(OFFSETS), device=DEVICE, **LEGACY_KW)
    _table(f"new per-trial (CPU) | new batched ({DEVICE})", per_trial_rows, batched)
    differing = [round(off, 3) for off, a, b in zip(OFFSETS, per_trial_rows, batched) if any(a[k] != b[k] for k in COMPARED)]
    flips = [round(off, 3) for off, a, b in zip(OFFSETS, per_trial_rows, batched) if a["outcome"] != b["outcome"]]
    n_single = sum(r["success"] for r in per_trial_rows)
    n_batched = sum(r["success"] for r in batched)
    print(f"batched vs per-trial: {len(differing)}/16 ICs differ in some column {differing}; "
          f"outcome flips at offsets {flips}; strict success {n_single}/16 per-trial vs {n_batched}/16 batched")
    assert len(flips) <= 1 and abs(n_single - n_batched) <= 1
    for a, b in zip(per_trial_rows, batched):
        if a["outcome"] == b["outcome"] == "success":
            assert abs(a["time_to_upright_s"] - b["time_to_upright_s"]) <= 0.5


def test_readme_default_cli(tmp_path, ckpt_path):
    """`python eval.py`: angle criterion, rail, ideal actuator, 16 rig ICs, one batch."""
    out = tmp_path / "eval_results.csv"
    assert E.main(["--out", str(out), "--device", DEVICE]) == 0
    with open(out) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert reader.fieldnames == E.FIELDS
    assert len(rows) == 16
    for r in rows:
        assert r["outcome"] in ("success", "timeout")
        assert int(r["success"]) == int(int(r["longest_balance_steps"]) >= 500)
        assert int(r["success"]) <= int(r["reached_upright"]) and int(r["strict_success"]) <= int(r["success"])
        assert int(r["steps"]) <= 1000 and float(r["peak_abs_x_m"]) <= plant.TRACK_HALF + 5e-4   # rounded to 3 decimals
        if int(r["hit_rail"]):
            assert float(r["peak_abs_x_m"]) >= plant.TRACK_HALF - 5e-4
    print(f"README default ({DEVICE}): success {sum(int(r['success']) for r in rows)}/16, "
          f"strict {sum(int(r['strict_success']) for r in rows)}/16, hit rail {sum(int(r['hit_rail']) for r in rows)}/16, "
          f"x watchdog {sum(int(r['x_watchdog']) for r in rows)}/16, peak |V| {max(float(r['peak_abs_V']) for r in rows):.1f} V, "
          f"time to upright {[r['time_to_upright_s'] for r in rows]}")


def test_motor_actuator_and_sampled_plants(model216696):
    """The motor path and sampled plants run; the motor changes the trajectory
    and the voltage columns are populated in both modes."""
    ctrl = E.build_controller(model216696, "cpu", 50.0)
    cart, pole, cog, offsets = E.make_trials("ood", "medium", 2, np.random.default_rng(1))
    ics = E.initial_states(offsets)
    ideal = E.run_episodes(ctrl, cart, pole, cog, ics, actuator="ideal", n_steps=40, hold_steps=20)
    motor = E.run_episodes(ctrl, cart, pole, cog, ics, actuator="motor", n_steps=40, hold_steps=20)
    assert len(ideal) == len(motor) == 4
    for a, b in zip(ideal, motor):
        assert a["peak_abs_V"] > 0 and b["peak_abs_V"] > 0 and 0 <= b["sat_fraction"] <= 1
        assert a["peak_abs_x_m"] != b["peak_abs_x_m"]
        assert a["steps"] == b["steps"] == 40 and a["outcome"] == "timeout"


def test_wilson_ci_matches_legacy():
    ev = legacy_eval()
    for k, n in [(0, 0), (0, 16), (5, 16), (16, 16), (37, 50)]:
        assert E.wilson_ci(k, n) == ev.wilson_ci(k, n)


# ---- in-context mode: the old test12 rollout -------------------------------------
import expert as X
from tests.legacy import legacy_incontext


def _small_test_set(rng, n, context):
    systems = plant.sample_systems(n, "id", rng)
    ics = X.sample_ics(n, rng)
    xs, ys, _ = X.generate("lqr", systems, ics, 560, context, 0.0, "cpu")
    return xs.numpy(), ys.numpy(), systems


@pytest.mark.parametrize("context", [1, 5, 50])
def test_incontext_matches_legacy_rollout(model216696, legacy_model216696, context):
    """eval.run_incontext against the old run_inference_on_model on the same
    expert trajectories: same model states, controls and both error metrics."""
    leg = legacy_incontext()
    rng = np.random.default_rng(context)
    xs, ys, systems = _small_test_set(rng, 2, context)
    ctrl = E.build_controller(model216696, "cpu", u_limit=1e9, max_context=context)
    states, controls, rows = E.run_incontext(ctrl, xs, ys, systems, context, track="none", actuator="ideal")
    worst = 0.0
    for i in range(2):
        _, x_m, th_m, xd_m, thd_m, ys_m = leg.run_inference_on_model(
            legacy_model216696, torch.tensor(xs[i]), torch.tensor(ys[i]), 14, "cpu", dt=0.025,
            context=context, start_index=context,
            cartmass=float(systems[0][i]), polemass=float(systems[1][i]), polelength=float(systems[2][i]))
        traj = torch.stack([x_m, xd_m, th_m, thd_m], dim=1).numpy()
        assert traj.shape == states[i].shape and ys_m.shape == controls[i].shape
        worst = max(worst, float(np.abs(traj - states[i]).max()), float(np.abs(ys_m.numpy() - controls[i]).max()))
        mse_leg = leg.mse(torch.tensor(states[i, context:]) * 0 + torch.tensor(traj[context:]), torch.tensor(xs[i, context:]), "cpu")
        mae_leg = leg.mse_controls(ys_m[context - 1:, 0], torch.tensor(ys[i, context - 1:, 0]), "cpu")
        assert abs(rows[i]["state_mse"] - mse_leg) <= 1e-5 * max(1.0, mse_leg)
        assert abs(rows[i]["control_mae"] - mae_leg) <= 1e-5 * max(1.0, mae_leg)
    print(f"context {context}: max |new - legacy| over states and controls {worst:.2e}")
    # the old script fed float64 plant parameters, so its derivative was evaluated
    # in float64 and rounded to float32 per stage; plant.py is float32 throughout
    # (bit-exact with the old generator and viewer).  Over 560 chaotic steps that
    # leaves a few 1e-3 in the states; the metrics agree to 1e-5.
    assert worst < 2e-2


def test_incontext_cli(tmp_path, ckpt_path):
    data = str(tmp_path / "set")
    X.main(["--out", data, "--smoke", "--device", "cpu"])
    out = str(tmp_path / "incontext.csv")
    assert E.main(["--incontext", data, "--dist", "ood", "--contexts", "1", "50", "--n", "4",
                   "--out", out, "--device", DEVICE]) == 0
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert [r["context"] for r in rows] == ["1"] * 4 + ["50"] * 4
    assert all(float(r["state_mse"]) >= 0 and float(r["control_mae"]) >= 0 for r in rows)
    assert all(int(r["held_end"]) in (0, 1) and float(r["peak_abs_u_N"]) <= 50 + 1e-6 for r in rows)


def test_sweep_matches_old_grid():
    """--systems sweep is the old grid_results.csv sweep: 792 plants, one start at pi + 0.3."""
    cart, pole, cog, off = E.make_trials("sweep", "medium", 16, np.random.default_rng(0))
    assert len(cart) == 792
    assert sorted(set(np.round(cart, 2))) == [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    assert len(set(np.round(pole, 2))) == 11 and len(set(np.round(cog, 2))) == 8
    assert np.allclose(np.degrees(np.pi + off), 197.19, atol=0.01)
