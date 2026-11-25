# Plant Parity Check: MATLAB Quanser plant vs Python RK4 cart-pole

**Goal:** show that `quanser_plant.m` and the Python RK4 dynamics in `sim_2d_cartpole.py` produce the same trajectory when given the same model and the same inputs. Then measure how much each MATLAB-only actuator effect changes that trajectory.

**Method: open-loop replay.** Both models get the same pre-recorded force sequence. Don't close the loop with the controller. In closed loop the controller reacts to tiny differences and amplifies them, so you can't tell a bug from noise.

---

## 1. Make the two models identical first

| Parameter | Medium | Long |
|---|---|---|
| Cart mass M | 0.57 kg | 0.57 kg |
| Pole mass m | 0.127 kg | 0.230 kg |
| Pivot to CoG l | 0.1778 m | 0.3302 m |
| Inertia about CoG Ip | 1.20e-3 kg·m² | 7.88e-3 kg·m² |
| g | 9.81 | 9.81 |
| Control period dt | 0.025 s | 0.025 s |

**Tier A MATLAB settings:** force input directly (skip voltage→force), Beq = 0, Bp = 0, no back-EMF, no voltage saturation, no track limits. If `quanser_plant.m` has no such mode, add a flag for it.

**Check these before trusting any mismatch.** They're the usual causes of a gap that isn't a bug:
- **Angle convention:** where θ = 0 is and its sign. The Python sim appears to use θ = 0 upright and π hanging; confirm this in both files.
- **Point mass vs rod:** does the Python sim include Ip? If one model has it and the other doesn't, the free-swing periods will disagree (see section 4).
- **RK4 substeps per 25 ms sample:** they must be the same in both.
- **Force hold:** the force must be held constant over each step in both models.

---

## 2. Test cases (medium pendulum)

| Case | Input | Initial state | Length |
|---|---|---|---|
| `free_swing` | F = 0 | θ = π + 0.1 rad, everything else 0 | 20 s |
| `step` | F = 1 N for 0.5 s, then 0 | hanging at rest | 5 s |
| `replay` | force column from a logged medium-point episode (`cartpole_output.py` CSV) | that episode's first state | full episode |

All trajectory outputs use the columns `t, x, x_dot, theta, theta_dot`. Compute angle error with wrap-around: `dθ = atan2(sin(θ1−θ2), cos(θ1−θ2))`.

---

## 3. Files (suggested)

```
parity/
  make_cases.py   writes cases/<case>.csv (t, F) + cases/<case>_x0.csv
  run_python.py   integrates each case with sim_2d_cartpole's RK4 -> out/py_<case>.csv
  run_matlab.m    steps quanser_plant.m in mode A or B_* -> out/ml_<case>_<mode>.csv
  compare.py      per-state max |diff|, time to |dθ| > 1e-3, energy drift -> parity_report.csv + plots
```
Wire `run_python.py` to the real dynamics/step function in `sim_2d_cartpole.py`, and `run_matlab.m` to the real step function in `quanser_plant.m`.

---

## 4. Run (💻 local Windows, the machine with MATLAB; any Python with numpy)

1. 💻 `python parity/make_cases.py`. **Check:** `cases/` has 3 force CSVs and 3 x0 CSVs.
2. 💻 `python parity/run_python.py`. **Check:** `out/` has 3 `py_*.csv`, same row counts as the cases.
3. 💻 `matlab -batch "addpath('parity'); run_matlab('A')"`. **Check:** 3 `ml_*_A.csv`, same row counts.
4. 💻 `python parity/compare.py --mode A`. **Check:** the Tier A table below.
5. Then, one at a time: 💻 `matlab -batch "addpath('parity'); run_matlab('B_damping')"` → 💻 `python parity/compare.py --mode B_damping`, and so on for each Tier B row.

---

## 5. Pass criteria

**Tier A: implementation parity**
- `free_swing`, `step`: max |dx| and |dθ| < 1e-6 over the full case. Errors around 1e-4 or larger mean a modeling difference (convention, inertia, substeps), not float noise.
- `replay`: max error < 1e-6 over the **first 2 s only**, plus report the time when |dθ| first exceeds 1e-3. Near upright, even two perfect implementations drift apart at about e^(7t) for the medium pole, because upright is unstable. Double-precision noise reaches order 1 after about 5 s. That's physics, not a bug.

**Reference check (free swing).** For a small swing with the cart free and no friction:
`ω² = m g l (M+m) / ((M+m)(Ip + m l²) − m² l²)`, and the period is `T = 2π/ω`.

| | With Ip | Point mass (Ip = 0) |
|---|---|---|
| Medium | T = 0.894 s | T = 0.765 s |
| Long | T = 1.168 s | T = 0.973 s |

Measure the period from zero crossings of (θ − π). Each model should land within 0.5% of the value for its own inertia assumption.

**Energy check (free swing, all damping off).** With θ = 0 upright:
`E = ½(M+m)ẋ² + m l cosθ ẋ θ̇ + ½(Ip + m l²)θ̇² + m g l cosθ`. Report max |E(t) − E(0)|. It should stay tiny at dt = 0.025 with RK4.

**Tier B: what each MATLAB effect costs.** This is a measurement table, not pass/fail. Run each row against the Tier A Python trajectory.

| Mode | Change from Tier A | Report |
|---|---|---|
| `B_volt` | voltage input via `Vm = 0.5792 F + 4.486 ẋ`, no saturation | max |dx|, |dθ|. Should be small; not exactly 0, because ẋ is sampled once per step |
| `B_damping` | Bp = 0.0024, Beq = 4.3 (NO_LOAD config) | max |dx|, |dθ| |
| `B_sat` | `B_volt` + voltage saturation | max |dx|, |dθ| |
| `B_limits` | soft/hard track limits | max |dx|, |dθ| |

---

## 6. Resume line (fill in the real numbers)

> Cross-checked the MATLAB plant against an independent Python RK4 model (actuator effects off): max state divergence [X] over [N] steps; free-swing period within [Y]% of the analytic value.
