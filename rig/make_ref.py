"""rig/make_ref.py - ref.csv, the parity reference for the S-function.

controller.Controller with the ONNX backend, closed around the plant at the
rig point: pole at rest 1 rad past hanging (the widest of eval's 16 starts).
The model's settings come from model_config.json next to the .onnx
(rig/model_settings.py).  A force model runs on plant.rk4_step at 25 ms, 300
steps (the pole is upright by step ~190); a volts model on the realistic rig
model with nominal parameters, a full step of actuation delay (the
deterministic Rate Transition of add_transformer.m) and the sensor model, and
the file records what the controller saw: the sensor readings.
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
from rig import model_settings  # noqa: E402
import model as M  # noqa: E402
import plant  # noqa: E402

THETA0 = math.pi + 1.0
STEPS = 300
U_LIMIT = 50.0                  # N, the same clamp as U_CLIP in ort_ctrl.c
HEADER = "step,x,x_dot,theta,theta_dot,u,mode"


def rollout(backend, steps=STEPS, theta0=THETA0, settings=None):
    """Closed loop at the rig point -> (states (steps,4) as the controller saw
    them, controls (steps,2) = [command, mode])."""
    s = settings or model_settings.DEFAULT
    cfg = controller.ControllerConfig(backend=backend, states_scale=M.STATES_SCALE, control_scale=s["u_scale"],
                                      max_context=s["context"], u_limit=s["u_clip"])
    ctrl = controller.Controller(cfg)
    if s["output"] == "volts":
        rig_cfg = plant.RigConfig(dt=s["ctrl_ts"], v_limit=s["u_clip"])
        p = plant.rig_tensors({k: [v] for k, v in plant.RIG_NOMINAL.items()})
        state = torch.tensor([[0.0, 0.0, theta0, 0.0]], dtype=torch.float32)
        sensor = plant.SensorFilter(state, rig_cfg)
        v_amp = torch.zeros(1)
        for _ in range(steps):
            u, _ = ctrl.step(sensor.read()[0].numpy())
            v_new = torch.tensor([u], dtype=torch.float32)
            state = plant.step_rig(state, v_amp, v_new, p, rig_cfg, sensor)
            v_amp = v_new
        return ctrl.states()[0], ctrl.controls()[0]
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
    settings = model_settings.load(os.path.dirname(os.path.abspath(args.onnx)))
    states, controls = rollout(args.onnx, args.steps, args.theta0, settings)
    write_ref(args.out, states, controls)
    final_dev = math.degrees(float(plant.angle_from_upright(states[-1, 2])))
    unit = "V" if settings["output"] == "volts" else "N"
    print(f"{settings['output']} model, {settings['ctrl_ts'] * 1000:g} ms: {len(states)} rows -> {args.out}: final "
          f"|angle from upright| {final_dev:.1f} deg, peak |x| {np.abs(states[:, 0]).max():.3f} m, "
          f"peak |u| {np.abs(controls[:, 0]).max():.1f} {unit}")


if __name__ == "__main__":
    main()
