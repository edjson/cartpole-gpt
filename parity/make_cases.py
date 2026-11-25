"""Write the open-loop test cases for the plant parity check.

    cases/<case>.csv      k, t, F       force F (N) held over [t, t + dt)
    cases/<case>_x0.csv   x, x_dot, theta, theta_dot   (theta = 0 upright, pi hanging)

Cases (medium pendulum, dt = 0.025 s):
    free_swing  F = 0, theta = pi + 0.1, 20 s
    step        F = 1 N for 0.5 s then 0, hanging at rest, 5 s
    replay      the force column of a closed-loop episode of checkpoint 216696

There is no logged cartpole_output.py episode to take the replay force from
(the old repo's run_log.csv has only its header), so the episode is made
here the way cartpole_output.py + quanser_plant('sim') would make it: same
start (hanging, theta = pi + 0.3), 30 s, |u| <= 50 N, the controller that
tests/ checks against the old get_control, and the RK4 plant with the rail
clamp.  It is saved as cases/replay_episode.csv with cartpole_output.py's
columns (full precision instead of 6 decimals).
"""

import argparse
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DT = 0.025
X_HANG = [0.0, 0.0, math.pi, 0.0]


def write_case(out, name, force, x0):
    with open(os.path.join(out, f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "t", "F"])
        for k, u in enumerate(force):
            w.writerow([k, repr(k * DT), repr(float(u))])
    with open(os.path.join(out, f"{name}_x0.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "x_dot", "theta", "theta_dot"])
        w.writerow([repr(float(v)) for v in x0])


def replay_episode(seconds, theta0_offset, u_limit, device):
    """Closed loop of checkpoint 216696 on plant.py (bit-exact with the old
    sim_2d_cartpole.rk4_step, see tests/test_plant.py) -> rows in
    cartpole_output.py's log format."""
    import torch
    import eval as E
    import plant

    ctrl = E.build_controller("torch", device, u_limit)
    state = torch.tensor([0.0, 0.0, math.pi + theta0_offset, 0.0], dtype=torch.float32)
    rows = []
    for k in range(int(round(seconds / DT))):
        s = state.tolist()
        u, mode = ctrl.step(s)
        rows.append([k, k * DT, *s, u, mode, "", "parity/make_cases.py"])
        state = plant.rk4_step(state, u, plant.CART_MASS, plant.POLE_MASS, plant.POLE_COG)
        state = plant.clamp_track(state)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "cases"))
    ap.add_argument("--replay-seconds", type=float, default=30.0)
    ap.add_argument("--replay-offset", type=float, default=0.3, help="initial theta - pi (quanser_plant sim uses 0.3)")
    ap.add_argument("--u-limit", type=float, default=50.0, help="cartpole_output.py's Cfg.u_limit")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    write_case(args.out, "free_swing", np.zeros(int(round(20.0 / DT))), [0.0, 0.0, math.pi + 0.1, 0.0])

    n = int(round(5.0 / DT))
    step = np.zeros(n)
    step[: int(round(0.5 / DT))] = 1.0
    write_case(args.out, "step", step, X_HANG)

    rows = replay_episode(args.replay_seconds, args.replay_offset, args.u_limit, args.device)
    with open(os.path.join(args.out, "replay_episode.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "t", "x", "x_dot", "theta", "theta_dot", "u_N", "mode", "infer_ms", "plant_status"])
        for r in rows:
            w.writerow([r[0], repr(r[1])] + [repr(float(v)) for v in r[2:7]] + r[7:])
    write_case(args.out, "replay", [r[6] for r in rows], rows[0][2:6])

    for name in ("free_swing", "step", "replay"):
        with open(os.path.join(args.out, f"{name}.csv")) as f:
            print(f"cases/{name}.csv: {sum(1 for _ in f) - 1} steps")
    th = np.array([r[4] for r in rows])
    up = np.abs(np.arctan2(np.sin(th), np.cos(th))) < math.radians(10)
    x = np.array([r[2] for r in rows])
    print(f"replay episode: max |u| {max(abs(r[6]) for r in rows):.2f} N, max |x| {np.abs(x).max():.3f} m, "
          f"upright (|theta| < 10 deg) at the end: {bool(up[-40:].all())}")


if __name__ == "__main__":
    main()
