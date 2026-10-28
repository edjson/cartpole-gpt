"""rig/make_ref.py - ref.csv, the parity reference for the S-function.

controller.Controller with the ONNX backend, closed around plant.rk4_step at
the rig point: pole at rest 1 rad past hanging (the widest of eval's 16
starts), 300 steps (7.5 s).  The pole is upright by step ~190, so the file
holds the swing-up, the switch to stabilize mode and 100 steps of balance.
test_ort_ctrl.m (on the rig PC) and tests/test_rig.py (here) replay the state
columns through ort_ctrl.c and compare its u and mode with the last two
columns.

Needs torch (plant.py), so run it on the dev box and copy ref.csv with the
rig folder.

    python rig/make_ref.py [--onnx rig/cartpole_transformer.onnx] [--out rig/ref.csv] [--steps 300]
"""

import argparse
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import controller  # noqa: E402
import model as M  # noqa: E402
import plant  # noqa: E402

THETA0 = math.pi + 1.0
STEPS = 300
U_LIMIT = 50.0                  # N, the same clamp as U_CLIP in ort_ctrl.c
HEADER = "step,x,x_dot,theta,theta_dot,u,mode"


def rollout(backend, steps=STEPS, theta0=THETA0):
    """Closed loop at the rig point -> (states (steps,4), controls (steps,2) = [u (N), mode])."""
    cfg = controller.ControllerConfig(backend=backend, states_scale=M.STATES_SCALE,
                                      control_scale=M.CONTROL_SCALE, max_context=M.CONTEXT,
                                      u_limit=U_LIMIT)
    ctrl = controller.Controller(cfg)
    cm, pm, pl = (torch.tensor(v, dtype=torch.float32) for v in plant.rig_system())
    state = torch.tensor([0.0, 0.0, theta0, 0.0], dtype=torch.float32)
    for _ in range(steps):
        u, _ = ctrl.step(state.numpy())
        state = plant.rk4_step(state, torch.tensor(u, dtype=torch.float32), cm, pm, pl)
    return ctrl.states()[0], ctrl.controls()[0]


def write_ref(path, states, controls):
    rows = np.column_stack([np.arange(len(states)), states, controls])
    np.savetxt(path, rows, delimiter=",", header=HEADER, comments="", fmt=["%d"] + ["%.17g"] * 6)


def read_ref(path):
    """(states (N,4), u (N,), mode (N,)), bit-exact: the file is written with %.17g."""
    ref = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return ref[:, 1:5], ref[:, 5], ref[:, 6]


def main(argv=None):
    p = argparse.ArgumentParser(description="write ref.csv from the Python controller (ONNX backend)")
    p.add_argument("--onnx", default=os.path.join(ROOT, "rig", "cartpole_transformer.onnx"))
    p.add_argument("--out", default=os.path.join(ROOT, "rig", "ref.csv"))
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--theta0", type=float, default=THETA0)
    args = p.parse_args(argv)
    states, controls = rollout(args.onnx, args.steps, args.theta0)
    write_ref(args.out, states, controls)
    final_dev = math.degrees(float(plant.angle_from_upright(states[-1, 2])))
    print(f"{len(states)} rows -> {args.out}: final |angle from upright| {final_dev:.1f} deg, "
          f"peak |x| {np.abs(states[:, 0]).max():.3f} m, peak |u| {np.abs(controls[:, 0]).max():.1f} N")


if __name__ == "__main__":
    main()
