# Plant parity check: MATLAB `quanser_plant.m` vs Python `sim_2d_cartpole.py`

The rig loop uses a MATLAB plant (`quanser_plant.m`). Checkpoint 216696 was trained and evaluated
against a Python RK4 plant (`sim_2d_cartpole.py`). This check asks two things:

1. Do the two plants produce the same trajectory when given the same model and the same inputs?
2. How much does each MATLAB-only actuator effect change that trajectory?

The plan this follows is [SPEC.md](SPEC.md). The run below was made on 2026-11-25 with MATLAB R2026a
and Python (torch 2.15).

## Summary

| question | answer |
|---|---|
| Same model? | **Yes.** In float64, both plants agree to ≤ 1e-16 on the free swing and the step (the step is identical). On the replay they agree to 1e-15 over the first 2 s and to 6e-8 rad over all 30 s. |
| As the Python sim actually runs? | It runs in float32, which costs up to 2.1e-6 rad. That misses the plan's 1e-6 bar, but it is rounding, not physics. |
| Which pendulum inertia? | Both plants use a uniform rod (the 4/3 in the equations, Ip = m l²/3 = 1.34e-3 kg·m²). Neither uses Quanser's Ip = 1.20e-3. The measured free-swing period is 0.9085 s in both, +0.10% from the analytic uniform-rod value. |
| What does `quanser_plant('sim')` add to the ideal plant? | Back-EMF and cart friction cancel exactly (to 1e-15) in its conversion. Three things do act: the 40 V/s slew limit, the rail clamp and the safety trips. Its ±6 V clamp was never reached. |
| Are the real actuator effects small? | No. Applying a back-EMF-compensated voltage that is held for 25 ms acts like about 0.1 kg of extra cart mass, enough to move the free swing by 0.12 rad in 20 s. Cart friction and pivot damping change the open-loop replay within 0.1 s. |

## Method

**Open-loop replay.** Both plants receive the same pre-recorded force sequence; the controller is not
in the loop. In closed loop, the controller reacts to tiny differences and amplifies them, so a bug
can't be told apart from noise.

**Cases** (medium pendulum: M = 0.57 kg, m = 0.127 kg, l = 0.1778 m, g = 9.81, dt = 0.025 s):

| case | force | start | length |
|---|---|---|---|
| `free_swing` | F = 0 | θ = π + 0.1, everything else 0 | 20 s (800 steps) |
| `step` | 1 N for 0.5 s, then 0 | hanging at rest | 5 s (200 steps) |
| `replay` | forces from a closed-loop episode of checkpoint 216696 | θ = π + 0.3, hanging | 30 s (1,200 steps) |

θ = 0 is upright. Angle errors are wrapped: dθ = atan2(sin(θ1 − θ2), cos(θ1 − θ2)).

**The two plants:**

| | MATLAB | Python |
|---|---|---|
| Code | [`ref/quanser_plant.m`](ref/quanser_plant.m), a verbatim copy ([SOURCE.md](ref/SOURCE.md)) | [`tests/legacy/ref/sim_2d_cartpole.py`](../tests/legacy/ref/sim_2d_cartpole.py) at commit 95c9a3d, the code checkpoint 216696 was trained against |
| How it's called | `run_matlab.m` copies the file's plant functions (`dyn`, `rk4`, `force_to_volts`, `volts_to_force`, `track_limit`, `check_trips`) and its constants out of it on every run. The plant file itself is never edited. | `run_python.py` calls `rk4_step` and `cartpole_dynamics` unmodified |
| Precision | double | float32 as it runs (`py_*`), and the same code in float64 (`py64_*`) |

**The two plants are configured identically:**

| | quanser_plant.m | sim_2d_cartpole.py |
|---|---|---|
| M, m, l, dt, g | 0.57, 0.127, 0.1778, 0.025, 9.81 (from cartpole_output.py's handshake) | same constants |
| Angle convention | θ = 0 upright, π hanging | same equations, same signs |
| Inertia | uniform rod (4/3 factor) | same |
| RK4 | 1 step per 25 ms, force held | same |

**The replay episode.** No logged `cartpole_output.py` episode existed (the old repo's `run_log.csv`
holds only its header). `make_cases.py` therefore records one the way `cartpole_output.py` would have:
checkpoint 216696, |u| ≤ 50 N, the repo's controller and plant, saved as `cases/replay_episode.csv`.
The pole swings up and balances from about 9.5 s; `eval.py` also scores this start as a success. The
float32 Python replay reproduces the logged episode exactly (θ difference 0, x within 5e-6).

## Results

### Tier A: implementation parity (no actuator effects)

The pass bar is max |dx| and |dθ| < 1e-6, over the whole case for `free_swing` and `step` and over the
first 2 s for `replay`.

| case | Python | max \|dx\| (m) | max \|dθ\| (rad) | first 2 s | \|dθ\| > 1e-3 at | verdict |
|---|---|---|---|---|---|---|
| free_swing | float64 | 1.1e-16 | 0 | 1.4e-20 | never | PASS |
| step | float64 | 0 | 0 | 0 | never | PASS |
| replay | float64 | 1.9e-9 | 5.9e-8 | 1.3e-15 | never | PASS |
| free_swing | float32, as run | 1.4e-7 | 2.1e-6 | 1.2e-6 | never | FAIL (float32 rounding) |
| step | float32, as run | 5.6e-7 | 1.4e-6 | 5.6e-7 | never | FAIL (float32 rounding) |
| replay | float32, as run | 3.2e-2 | 3.1 | 5.7e-7 | 8.3 s | PASS |

![free swing, Tier A](figures/free_swing_A.png)

*Free swing, Tier A. The curves overlap. In the bottom panel, values at the 1e-18 floor are exact
zeros; the x difference grows only to 1e-16 over 20 s.*

![replay, Tier A](figures/replay_A.png)

*Replay, Tier A. The difference starts at the last bit of sin/cos and grows only while the pole is
near upright (from 7 to 10 s). It stays below 1e-7 rad for all 30 s. The open-loop pole falls off the
top after about 8.5 s in both plants: with no controller, the float64 runs can't follow the float32
episode through the unstable upright phase.*

The plan expected two double-precision implementations to drift apart to order 1 within about 5 s
of the replay. They don't, because both evaluate the same operations in the same order.

### Free-swing period and energy

| | period | vs analytic (uniform rod) |
|---|---|---|
| Python | 0.90849 s | +0.103% |
| MATLAB | 0.90849 s | +0.103% |
| Analytic, uniform rod, Ip = m l²/3 (what both plants use) | 0.90755 s | |
| Analytic, Quanser Ip = 1.20e-3 kg·m² | 0.89387 s | |
| Analytic, point mass | 0.76495 s | |

The analytic formula is ω² = m g l (M+m) / ((M+m)(Ip + m l²) − m² l²): small swings, cart free, no
friction. The 0.1 rad amplitude accounts for most of the +0.10% (a simple pendulum is +0.06% at that
amplitude). Both plants are within the plan's 0.5% bar for their own inertia.

Energy drift over the 20 s free swing is at most 3.3e-7 J in both plants, which is 1.5e-6 of m g l.

### Tier B: what each MATLAB effect costs

Each row is measured against the float64 Tier A Python run. These are measurements, not pass/fail.

| mode | change from Tier A | free_swing max \|dθ\| (rad) | step max \|dx\| (m) | replay, first 2 s | replay \|dθ\| > 1e-3 at |
|---|---|---|---|---|---|
| `B_volt_file` | The file's own conversion: force → volts → force, with the same sampled ẋ both ways | 1.3e-15 | 8.9e-16 | 4.4e-16 | never |
| `B_volt` | Motor integrated inside RK4: F(t) = A·v − B·ẋ(t), with v = 0.5802 F + 4.481 ẋ_k held for the step | 0.120 | 0.437 | 0.109 | 0.075 s |
| `B_damping` | Uncompensated cart friction (Beq = 4.3 N·s/m) and pivot damping (Bp = 0.0024 N·m·s/rad) | 0.101 | 3.30 | 0.697 | 0.075 s |
| `B_sat` | `B_volt` + the file's ±6 V clamp and 40 V/s slew limit | 0.120 | 0.437 | 0.109 | 0.075 s |
| `B_limits` | Tier A + the file's hard end stops at ±0.407 m | 0 | 3.25 | 1.3e-15 | never |
| `B_sim` | Everything `quanser_plant('sim')` does: conversion, clamp, slew, RK4, end stops | 1.3e-15 | 3.40 | 4.4e-16 | 3.0 s |

The motor constants come from `quanser_plant.m`: A = 1.7235 N/V and B = 7.724 N·s/m of back-EMF.
`B_volt` and `B_damping` are not in `quanser_plant.m`. `run_matlab.m` implements them, and on every run
checks its versions against the file's `dyn` and `rk4` (exact match with the extra terms off).

![free swing, B_volt](figures/free_swing_B_volt.png)

*Free swing with the motor model (`B_volt`). The swing slows down, consistent with extra cart mass.*

![step, B_sim](figures/step_B_sim.png)

*Step through `quanser_plant('sim')` (`B_sim`). The cart reaches the end stop at 0.85 s. The slew
limit then pushes it into the stop for four steps, which kicks the pendulum.*

## Findings

1. **The MATLAB and Python plants implement the same model.** They differ only in float precision.
   In float64 they agree to the last few bits.
2. **Both plants model the pendulum as a uniform rod** (Ip = m l²/3 = 1.34e-3 kg·m²). That is 11%
   more inertia than Quanser's 1.20e-3, and it makes the free-swing period 1.5% longer than the
   Quanser value implies. (`plant.py`'s docstring calls the model a point mass; the equations say
   otherwise.)
3. **`quanser_plant('sim')` models no back-EMF or friction.** It converts force to volts and back with
   the same sampled velocity, so both effects cancel exactly. It still budgets voltage and slew rate
   for friction compensation (13.1 N·s/m), and that is what causes trouble:
   - When the cart hits the end stop, its velocity is reset to 0, and the volts that were
     compensating should drop by about 5 V.
   - The 40 V/s slew limit lets them fall only 1 V per step, so 7.1, 5.4, 3.7 and 2.0 N push the
     cart into the stop. That kicks the pendulum by 0.45 rad (`step`, `B_sim`).
   - In the replay, the slew limit binds on 59 steps from 2.9 s.
4. **Holding a back-EMF-compensated voltage for a whole step is not a small effect.** The leftover
   force −B(ẋ(t) − ẋ_k) averages to an extra cart mass of B·dt/2 = 0.097 kg at 25 ms. That predicts
   a free-swing period of 0.917 s, and `B_volt` measures 0.9175 s. Over 20 s, θ moves by 0.12 rad.
5. **Cart friction and pivot damping are large effects.** With Beq = 4.3 and Bp = 0.0024, the
   free-swing period grows to 0.945 s (a fixed cart would give 0.977 s), and the open-loop replay
   departs within 0.1 s.
6. **The end stops never move the pendulum.** The rail clamp changes only x and ẋ, and in these
   equations θ̈ depends on neither, so θ is identical with and without the rail (`B_limits`). The
   Python sim's `enforce_track_limits` behaves the same way. A real end-stop impact would kick the
   pole.
7. **The safety supervisor would stop runs that the Python sim keeps going.** With a frictionless
   cart, the `step` case coasts 3.4 m in 5 s. `quanser_plant`'s position limit (x > 0.35 m) trips it
   at 0.75 s. In `replay`, the supervisor trips at 12.7 s under `B_sat` and 28.9 s under `B_sim`.

## Where this differs from the plan

- **The replay episode was recorded for this check**, because no logged episode existed (see
  Method).
- **`quanser_plant.m` was not given a Tier A flag.** Its `'sim'` mode always starts at π + 0.3 and
  always applies volts, slew limit and end stops, so the check calls the file's functions directly.
- **Two Tier B modes were added:** `B_volt_file` and `B_sim` show what the file actually does.
  `B_volt` follows the plan's physical motor model, which the file doesn't contain.
- **The B_volt constants come from `quanser_plant.m`:** 0.5802 F + 4.481 ẋ. The plan's
  0.5792 F + 4.486 ẋ comes from `plant.py`'s rounder constants (1.7265 N/V).
- **Trajectory files have one more row than the cases**, because they include the initial state.

## Reproduce

From the repo root in WSL (MATLAB on the Windows side, Python in `.venv`):

```bash
bash parity/run_all.sh              # everything, about 70 s; MATLAB=/path/to/matlab.exe to override D:\bin\matlab.exe
bash parity/run_all.sh A B_volt     # only these modes
```

Step by step (any OS with MATLAB and the repo's Python environment):

```bash
python parity/make_cases.py                                  # cases/: 3 force CSVs, 3 start states, the replay episode
python parity/run_python.py                                  # out/py_*.csv (float32) and out/py64_*.csv (float64)
matlab -batch "addpath('parity'); run_matlab('A')"           # out/ml_<case>_A.csv, also B_volt_file ... B_sim
python parity/compare.py --mode A                            # table, out/parity_report.csv, out/plots/
```

| file | job |
|---|---|
| `make_cases.py` | Writes the three cases and records the replay episode (needs checkpoint 216696 in `models/`) |
| `run_python.py` | Runs the old Python plant in float32 and float64 |
| `run_matlab.m` | Copies the plant out of `ref/quanser_plant.m` and runs one mode |
| `compare.py` | Differences, pass/fail, period, energy, supervisor trips, plots |
| `run_all.sh` | All of the above, then refreshes `figures/` |
| `ref/` | The frozen MATLAB plant and where it came from |
| `SPEC.md` | The plan this check follows |

`cases/` and `out/` are generated and not committed.
