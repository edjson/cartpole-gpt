# cartpole-gpt

A minimal cart-pole stack for training a GPT controller and running it on a Quanser IP02.

Built on [ebonyelsmith/transformer_control](https://github.com/ebonyelsmith/transformer_control)
("Can Transformers Perform Low-Level Control In-Context?", Ebonye Smith et al.). See [Credits](#credits).

## Idea

1. An optimizer solves swing-up and balance offline and produces expert trajectories
   (`expert.py`: the energy-pump + LQR expert that labelled the existing checkpoint's
   data, and a DDP expert via crocoddyl).
2. A GPT transformer learns to imitate those trajectories (supervised).
3. On the rig, only the transformer runs. No optimizer at runtime.

The transformer replaces the optimizer, which is what makes sim-to-real practical.

## Files

| File | Job |
|---|---|
| plant.py | Cart-pole dynamics (RK4), Quanser params, voltage and track limits. The one source of truth |
| expert.py | Optimizer experts (energy + LQR, DDP via crocoddyl), generates expert data. The only file that uses an optimizer |
| model.py | GPT controller (TransformerModel only) and the I/O scaling constants |
| train.py | Supervised training on expert data |
| controller.py | reset() / step(state) -> (u, mode). Goes on the rig unchanged |
| eval.py | Closed loop of controller.py + plant.py, logs results |
| rig/ | Simulink side: ONNX export, ONNX Runtime S-function, MATLAB setup, parity and latency checks |
| cluster/ | Slurm scripts for the full data generation and training run (Pinnacles) |
| tests/ | Parity tests against the frozen old code in tests/legacy/ref (commit 95c9a3d of current_cartpole) |
| models/44fa9c62_step216696/ | The run config of the trained checkpoint (step 216696); the 175 MB .pt is a GitHub release asset, see below |
| parity/ | MATLAB plant (quanser_plant.m) vs the old Python RK4 plant: open-loop replay check and report (parity/README.md) |
| docs/ | PORT_SPEC.md (file contracts), PORT_NOTES.md (what changed and why), legacy Simulink block bodies |

## Quanser IP02 parameters

Source: Quanser SIP/SPG User Manual, Table 3.1. Cart value from config_ip02.m (NO_LOAD).

| Pendulum | Mass | Pivot to CoG | Full length |
|---|---|---|---|
| Long | 0.230 kg | 0.3302 m | 0.6413 m |
| Medium | 0.127 kg | 0.1778 m | 0.3365 m |

- Cart: 0.57 kg (effective inertia with the rotor reflected through the pinion: Jeq = 0.703 kg)
- Track: 0.814 m usable (0.407 m each side of center); the rig's cart watchdog trips at 0.3 m
- Pendulum damping: Bp = 0.0024 N.m.s/rad (not modelled)
- Motor: 1.7265 N per volt, back-EMF drag 7.74 N per m/s, cart damping Beq 4.3 N.s/m, 10 V DAC ceiling

The current model targets the **medium** pendulum. The long pendulum is outside what it can stabilize.

## Model

- Input: last 50 steps of state and control (dt = 0.025 s)
- State: 5 values, pole angle encoded as cos/sin(theta)
- Output: control, predicted next state, mode
- Modes (model class index): 0 = zero-dyn, 1 = swing-up, 2 = stabilize.
  In the data the labels are -1 / 0 / 1 and the model sees label + 1.
  `controller.step` returns max(class - 1, 0): 0 = swing-up, 1 = stabilize, like the old `get_control`.
- Scaling (done outside the model): states / [1, 2, 1, 1, 25], control / 10

Do not change the scaling or the model class. Checkpoint 216696 and the ONNX / S-function path depend on both.

## Controller

```python
from controller import Controller, ControllerConfig
import model as M

cfg = ControllerConfig(backend=M.load_checkpoint("models/44fa9c62_step216696/checkpoint_epoch1_step216696.pt"),
                       states_scale=M.STATES_SCALE, control_scale=M.CONTROL_SCALE,
                       max_context=M.CONTEXT, u_limit=50.0, device="cpu")
ctrl = Controller(cfg)          # backend may also be the path of an .onnx export (no torch needed)
ctrl.reset()
u, mode = ctrl.step(state)      # call every 25 ms; u in newtons
```

controller.py holds no config. The caller passes cfg in.

## Usage

```bash
# environment (either)
conda env create -f environment.yml && conda activate icl_ebonye_pendulum
uv venv --python 3.12 .venv && uv pip install -r requirements.txt     # what this tree was built with

# the checkpoint (175 MB, kept out of git as a release asset)
gh release download checkpoint-216696 -D models/44fa9c62_step216696/
sh rig/get_onnxruntime.sh                      # only for tests/test_rig.py (compiles the S-function on Linux)

python expert.py --out data/smoke --smoke     # tiny dataset; drop --smoke for the real one
python train.py --data data/smoke --out runs/smoke --max-steps 20
python eval.py                                 # closed-loop test in sim, 16 ICs at the rig point
python eval.py --incontext data/full --dist ood   # the in-context test: error vs the expert per prefix length 1/5/10/25/50
python -m pytest tests/ -q                     # parity against the old code
```

The full dataset and training run belong on a cluster: `cluster/README.md` (about 10 hours of
generation and 2 GPU-days of training for the checkpoint's recipe). Rig: see `rig/README.md`
(export the ONNX, build the S-function, check parity and latency, then arm).

## The two tests

1. **Closed loop** (`python eval.py`): from hanging, 16 initial angles, does the controller swing up and hold?
   This is `eval_cartpole.py` of the old repo.
2. **In context** (`python eval.py --incontext DIR`): for each prefix length c in 1/5/10/25/50 the model is
   given the expert's c passive states (the system "shown" to it), keeps a window of exactly c steps, and
   takes over; its trajectory and controls are scored against the expert's, averaged over 100 test plants,
   in and out of distribution. This is `test12ebonye_cartpole_noscale_RoPE_zerodyn.py` of the old repo and
   the reason `expert.py` writes five test files per distribution.

## Success criterion

The pole stays within 5 deg of upright for 500 consecutive steps (12.5 s). This is angle only. Peak |x| and control effort are logged but not scored.
`eval.py --criterion strict` reproduces the old harness (angle, |x| < 0.3 m and |theta_dot| < 0.5 rad/s all held).

## Rules

- One source of truth for dynamics: plant.py. expert.py and eval.py both import it.
- Port one file at a time and check parity against the old code before deleting anything.
- controller.py must match the old get_control output on the same contexts.

## Parity with the old code

Every new file was ported against a frozen copy of the old code (`tests/legacy/ref`, commit 95c9a3d of
`current_cartpole`, the code that produced checkpoint 216696 and the archived results) and checked by
`tests/`. Measured on 2026-10-27 on this machine (RTX 5060 Ti, torch 2.14, transformers 5.21):

| new file | checked against | result |
|---|---|---|
| plant.py | sim_2d_cartpole.rk4_step (per sample) and workCon_cartpole_aigym.step (batched) | bit-exact (float32), track clamp bit-exact |
| model.py | models_cartpole.TransformerModel on checkpoint 216696 | bit-exact, batched and inference paths, lengths 1 to 120 |
| controller.py | sim_2d_cartpole.get_control over a 400-step episode | max \|du\| < 1e-5 N, modes identical; legacy ONNX export vs torch backend max \|du\| < 1e-3 N |
| expert.py (energy + LQR) | workCon_cartpole_aigym.checking, test mode (prefix 1 and 50) and training mode with noise | bit-exact states, forces and modes |
| expert.py (DDP, crocoddyl) | derivatives vs crocoddyl NumDiff; rig point replay | derivatives agree to 1e-5 relative; held upright within 5 deg, \|u\| <= 15 N, \|x\| < 0.3 m; 7/8 sampled plants accepted under training noise |
| train.py | trainSequential train_step, window sampler, upright filter | loss identical (diff 0.0), parameters bit-equal after one AdamW step, windows and filter identical |
| eval.py | eval_cartpole.run_episode, 16 ICs at the rig point, strict criterion | outcome, time to upright and hold length identical on all 16; batched vs per-trial loops: 0 outcome flips, 3/16 ICs differ in a logged number |
| eval.py --incontext | test12 run_inference_on_model (model seeded with the expert's passive prefix, window = prefix length) | state and control errors agree to 1e-5; trajectories within 5e-3 (the old script evaluated the derivative in float64) |
| rig/export_onnx.py | torch model and the archived ONNX export | max diff 1.1e-5 (torch) and 7.3e-6 (legacy) over 15 batch/length pairs |
| rig/ort_ctrl.c | controller.py with the ONNX backend, compiled with gcc and driven through ctypes | max \|du\| = 0 N (ONNX backend), 1.5e-5 N (torch backend), 0 mode mismatches |
| rig/native_onnx_block | controller.py | identical from step 50 on; differs during the first 49 steps (zero-filled buffers), max 0.26 N |

Checkpoint 216696 on this simulator, medium pendulum, 16 initial conditions (`python eval.py`): 16/16 by the
angle criterion and 16/16 by the strict one, no rail hits, peak implied motor voltage 5.6 V (ceiling 10 V), time
to upright 4.7 to 11.9 s. The old `ic_sweep.csv` has the same per-IC outcomes.

Local cost of the original recipe (6400 batches of 3000 trajectories, 300,000 training steps of 64 windows):
data generation 6.5 s per batch (about 12 hours, 258 GB), training 0.55 s per step (about 46 hours; the
checkpoint's 216,696 steps are about 33 hours). The DDP expert is about 10 s per trajectory on one CPU core.

## The realistic rig model (`--expert rig`)

Checkpoint 216696 and the cluster retrain were trained in an ideal world: cart force, no friction, exact
state. `plant.RigConfig` is the rig as the model will meet it, randomized per training plant so one model
covers a range:

| effect | training range (rig nominal) |
|---|---|
| command | motor volts, clipped at `--v-limit` (5 V) |
| motor strength | 0.8-1.2 x 1.7265 N/V, plus back-EMF drag |
| cart inertia (cart + geared rotor) | 0.55-0.85 kg (0.703) |
| cart friction | 2-7 N.s/m (4.3) |
| pivot friction | 0-0.001 N.m.s/rad (Quanser lists 0.0024; unmeasured, see below) |
| actuation delay | 0-1 control step |
| sensing | encoder resolution, velocities from the rig's 10 Hz filter |

The expert sees the true state and knows each plant (energy swing-up, then an LQR designed for that plant's
motor, friction and delay); the model learns from what the sensors report. The control period (`--dt`,
75 ms) and voltage limit are fixed per model; everything else can be changed when testing:

```bash
python eval.py --checkpoint runs/rig_1 --beq 6.0 --delay 0.5 --kf 0.9   # any value inside the trained ranges
```

At Quanser's listed pivot friction (0.0024) the expert cannot swing up at 5 V without the cart passing the
0.3 m watchdog, so the range stops at 0.001. Measure it on the rig (let the pendulum swing freely and fit
the decay) before trusting either number; the expert's weak corner is top pivot friction with a full step of
delay. Training keeps only trajectories that end upright with the cart inside 0.3 m (`--max-x 0.3`).

## Sim-to-real knobs

`eval.py` can put the known plant mismatches into the simulation before the rig is touched:

| flag | what it changes |
|---|---|
| `--actuator motor` | force -> volts with back-EMF compensation, 10 V DAC clip, motor force with friction, cart inertia Jeq |
| `--track rail` (default) | hard end stops at +-0.407 m; `--track none` is the old eval |
| `--pendulum long` | the long pendulum |
| `--systems id|ood` | the dataset's in- and out-of-distribution plant ranges |

`docs/PORT_NOTES.md` lists what the old tree contained, what was kept, and what was dropped.

## Credits

This repository is a rewrite of the cart-pole part of
[ebonyelsmith/transformer_control](https://github.com/ebonyelsmith/transformer_control), the code for
"Can Transformers Perform Low-Level Control In-Context?" by Ebonye Smith, Aidan Andrews, Phoenix Wilson,
Alex Frias, Ayush Pandey and Gireeja Ranade (UC Berkeley, UIUC, USC, UC Merced).

- `model.py`, `train.py`, the energy + LQR expert in `expert.py` and `eval.py --incontext` are ports of
  that code, checked for parity against it (see "Parity with the old code").
- Checkpoint 216696 was trained with that code, retargeted at the Quanser IP02 in `current_cartpole`.
- `tests/legacy/ref` keeps copies of its files (as modified in `current_cartpole`) as the parity reference.

New here: the crocoddyl DDP expert, the realistic rig model, the Simulink / ONNX Runtime rig path and the
cluster scripts.
