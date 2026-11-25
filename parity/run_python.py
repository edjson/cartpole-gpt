"""Integrate every case with the old Python plant: rk4_step / cartpole_dynamics
of sim_2d_cartpole.py @95c9a3d (tests/legacy/ref, loaded unmodified).

    out/py_<case>.csv    float32, the way sim_2d_cartpole.py runs (float32 state and parameters)
    out/py64_<case>.csv  the same two functions with torch.float32 swapped for float64

Columns t, x, x_dot, theta, theta_dot; one row more than the case (the initial state).
No track limits: Tier A has none.
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from tests import legacy  # noqa: E402

CASES = ("free_swing", "step", "replay")
CART_MASS, POLE_MASS, POLE_LENGTH = 0.57, 0.127, 0.1778   # cartpole_output.py Cfg / sim_2d_cartpole.py @95c9a3d


class _Torch64:
    """`torch` with float32 meaning float64.  cartpole_dynamics hard-codes
    dtype=torch.float32 for its derivative; this runs the same code in double."""
    float32 = torch.float64

    def __getattr__(self, name):
        return getattr(torch, name)


def load_sims():
    sim32 = legacy.legacy_sim()
    assert sim32.DT == 0.025 and sim32.CARTMASS == CART_MASS and sim32.POLEMASS == POLE_MASS \
        and sim32.POLELENGTH == POLE_LENGTH, "sim_2d_cartpole.py is not the 25 ms medium-pendulum version"
    sim64 = legacy._exec("sim_2d_cartpole.py", "sim_2d_cartpole_f64")
    sim64.torch = _Torch64()
    return sim32, sim64


def read_case(name):
    with open(os.path.join(HERE, "cases", f"{name}.csv")) as f:
        force = [float(r["F"]) for r in csv.DictReader(f)]
    with open(os.path.join(HERE, "cases", f"{name}_x0.csv")) as f:
        x0 = [float(v) for v in next(csv.DictReader(f)).values()]
    return np.array(force), x0


def integrate(sim, force, x0, dtype, dt=0.025):
    cm = torch.tensor(CART_MASS, dtype=dtype)
    pm = torch.tensor(POLE_MASS, dtype=dtype)
    pl = torch.tensor(POLE_LENGTH, dtype=dtype)
    state = torch.tensor(x0, dtype=dtype)
    traj = [state.tolist()]
    for u in force:
        state = sim.rk4_step(state, torch.tensor(u, dtype=dtype), dt, cm, pm, pl)
        assert state.dtype == dtype
        traj.append(state.tolist())
    t = np.arange(len(traj)) * dt
    return np.column_stack([t, np.array(traj, dtype=np.float64)])


def write(path, traj):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "x_dot", "theta", "theta_dot"])
        for row in traj:
            w.writerow([repr(float(v)) for v in row])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    args = ap.parse_args(argv)
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    sim32, sim64 = load_sims()
    for name in args.cases:
        force, x0 = read_case(name)
        for tag, sim, dtype in (("py", sim32, torch.float32), ("py64", sim64, torch.float64)):
            traj = integrate(sim, force, x0, dtype)
            write(os.path.join(out, f"{tag}_{name}.csv"), traj)
            print(f"out/{tag}_{name}.csv: {len(traj)} rows ({len(force)} steps + initial state)")


if __name__ == "__main__":
    main()
