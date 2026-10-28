# cartpole-gpt port specification

Read this before touching any file.  It is the contract between the files
of this repo and the frozen legacy code in `tests/legacy/ref/` (the
`current_cartpole` tree at commit 95c9a3d, the code that produced checkpoint
44fa9c62 / step 216696, the archived CSVs and the ONNX export).

## Ground rules (from README.md)

* One source of truth for the dynamics: `plant.py`.  `expert.py` and
  `eval.py` import it.  No file may contain its own copy of the equations.
* Port one file at a time and check parity against the old code before
  deleting anything.  "Parity" means a pytest in `tests/` that runs the new
  code and the legacy code on the same inputs.
* `controller.py` must match the old `get_control` on the same contexts.
* Do not change the I/O scaling or the model class (`model.py`).  Checkpoint
  216696 and the ONNX / S-function path depend on both.
* `controller.py` holds no config; the caller passes cfg in.
* The question being studied is unchanged: an optimizer solves swing-up and
  balance offline; the GPT imitates it; on the rig only the GPT runs.

## Environment

* Interpreter: `/home/ediso/cartpole-gpt/.venv/bin/python` (3.12).  torch
  2.14 (CUDA, RTX 5060 Ti 16 GB), transformers 5.21, onnxruntime 1.31,
  onnx, numpy 2.5, scipy, crocoddyl 3.2.1 + pinocchio 4.1, pytest, pyyaml,
  matplotlib, pandas.  16 CPU cores.  No MATLAB on this machine.
* Run tests from the repo root: `.venv/bin/python -m pytest tests/ -q`.
* Checkpoint: `models/44fa9c62_step216696/checkpoint_epoch1_step216696.pt`
  (+ `config.yaml`).  Load with `model.load_checkpoint(path, device)`.
* Legacy ONNX export of that checkpoint:
  `tests/legacy/ref/cartpole_transformer_legacy.onnx` (inputs `states`
  (B,T,5), `controls` (B,T,2); outputs `control_pred`, `state_pred`,
  `switch_logits`; opset 14; dynamic batch and seq axes).
* ONNX Runtime C headers + Linux shared library (for compiling the
  S-function on Linux): `rig/third_party/onnxruntime-linux-x64-1.31.1/{include,lib}`,
  fetched by `rig/get_onnxruntime.sh` (gitignored).
* Archived expert data: the original `~/transformer_control` tree was deleted
  on 2026-10-27; `tests/conftest.py` generates a same-format stand-in
  (`data/archive_stand_in/batch_test_0_50.pkl`) with the bit-exact LQR expert.  Pickle = tuple
  `(xs, ys, cartmass, polemass, polelength)`: `xs` torch.float32 (3000, 560, 4)
  raw states, `ys` torch.float32 (3000, 559, 2) = [force N, mode], `cartmass`
  etc. float64 numpy (3000,).  The tensors were saved on CUDA: load with
  `torch.load` patched to `map_location="cpu", weights_only=False` (see
  `tests/legacy/ref/eval_cartpole.py::load_dataset_masses`).  The file
  `batch_test_0_{c}.pkl` was generated in test mode with a zero-dynamics
  prefix of `c` steps and NO stabilisation noise; the five files share the
  same systems but have different random initial conditions.
* Legacy loaders: `from tests.legacy import legacy_sim, legacy_eval,
  legacy_expert, legacy_models, legacy_train_step, legacy_sampler_ic`.

## Conventions shared by every file

* State `[x, x_dot, theta, theta_dot]`, theta = 0 upright, pi hanging.
* Control = cart force in newtons, dt = 0.025 s, one RK4 step per period.
* Mode labels in DATA: -1 zero-dynamics (passive prefix), 0 swing-up,
  1 stabilize.  The model sees mode + 1 (classes 0/1/2) and its switch head
  predicts that class.  The controller returns max(class - 1, 0), i.e. 0
  swing-up / 1 stabilize, never -1 (exactly like the old get_control).
* Model features: `[x, x_dot, cos th, sin th, th_dot] / [1, 2, 1, 1, 25]`,
  control `u / 10`.  Constants live in `model.py` (`STATES_SCALE`,
  `CONTROL_SCALE`, `CONTEXT = 50`).
* The rig point: `plant.rig_system("medium")` = (0.57, 0.127, 0.1778).

## Contract files (done, tested bit-exact against the legacy code)

### plant.py
`DT, G`, Quanser constants (`CART_MASS`, `PENDULUMS`, `POLE_MASS`, `POLE_COG`,
`TRACK_HALF`, `X_WATCHDOG`, `ALPHA_WATCHDOG`, motor constants
`FORCE_PER_VOLT`, `KV_BEMF`, `BEQ`, `JEQ`, `V_CEILING`, `FORCE_LIMIT = 15`),
`SYSTEM_RANGES` + `sample_systems(n, "id"|"ood", rng)`, `rig_system()`.
Dynamics (torch, broadcasting over leading dims):
`deriv(state, force, cart_mass, pole_mass, pole_cog)`,
`rk4_step(state, force, cart_mass, pole_mass, pole_cog, dt=DT, substeps=1)`,
`clamp_track(state, half=TRACK_HALF)`, motor: `force_to_volts(force, x_dot,
drag=KV_BEMF)`, `motor_force(volts, x_dot, kf, beq)`, `rk4_step_volts(...)`,
angle helpers `wrap_pi`, `angle_from_upright`, `nearest_upright`.

### model.py
`TransformerModel(n_dims, n_positions, n_embd, n_layer, n_head)`;
`forward(xs, ys)` with xs (B,T,5), ys (B,T,2) or (B,T-1,2) (zero row
appended), unbatched (T,5)/(T-1,2) also accepted; returns
`(control_pred (B,T,1), state_pred (B,T,5), switch_logits (B,T,3))`.
`build_model(arch)`, `load_checkpoint(path, device, arch=None)`,
`arch_from_config(yaml)`, `count_parameters`.

### controller.py
`ControllerConfig(backend, states_scale, control_scale, max_context, u_limit,
device="cpu")`; `backend` is a torch model or a path to an .onnx file.
`Controller(cfg)`: `reset(batch=1)`, `step(state) -> (u, mode)` (scalars for
batch 1, arrays (B,) otherwise), `context() -> (xs (B,T,5), ys (B,T,2))`,
`infer(xs, ys) -> (u (B,), mode (B,))` unclamped, `states() -> (B,k,4)`,
`controls() -> (B,k,2)`.  Also `encode_states`, `encode_controls`,
`TorchBackend`, `OnnxBackend`, `make_backend`.

Do NOT modify plant.py, model.py or controller.py.  If a change is needed,
say so in your report with the reason.

## expert.py (to port)

Legacy: `tests/legacy/ref/workCon_cartpole_aigym.py` (`checking`,
`simulate_cartpole_batch`, `make_batched_controller`, `step`),
`tests/legacy/ref/samplers.py::CartPoleSampler2`,
`tests/legacy/ref/generate_dataset_cartpole_ebonye.py`.

The energy-pump + LQR expert that labelled checkpoint 216696's data:

* per system (batched over B trajectories, float32, torch on
  `device`): LQR gain from `scipy.linalg.solve_continuous_are` with the
  linearisation `alpha = l*(4*m_p + m_c)/(3*M)`, `a23 = -g*m_p*l/(M*alpha)`,
  `a43 = g/alpha`, `b2 = 1/M + m_p*l/(M^2*alpha)`, `b4 = -1/(M*alpha)`,
  `Q = diag(10,1,10,1)`, `R = 1`, `K = R^-1 B^T P`.  (The 75 ms branch
  claims this linearisation has m_c and m_p swapped; keep it as is - it is
  what the data was made with - and note it in a comment.)
* switching: `eq_theta = 2*pi*round(theta/(2*pi))`;
  `switch_to_true = ~switched & (|theta - eq_theta| < 0.3) & (|theta_dot| < 1)`;
  latched (`switched |= switch_to_true`); `u = -K . (state - [0,0,eq_theta,0])`.
* swing-up: `theta2 = theta + pi`, `theta2_dot = -theta_dot`,
  `Etilde = -g*l*m_p + 0.5*l*m_p*(-2*g*cos(theta2) + l*theta2_dot^2)`,
  `xpp = K_e*cos(theta2)*theta2_dot*Etilde - K_p*x - K_d*x_dot` with
  `K_e = K_p = K_d = 1`, `theta2_pp = -cos(theta2)/l*xpp - g/l*sin(theta2)`,
  `f = (m_p+m_c)*xpp + cos(theta2)*l*m_p*theta2_pp - sin(theta2)*l*m_p*theta2_dot^2`.
* `u = clamp(u, -15, 15)` (plant.FORCE_LIMIT), mode 0 swing / 1 stabilize.
* episode: `num_steps = int(total_time/dt)`, `total_time = int(n_points*0.025)`
  = 14 s -> 560 states, 559 controls.  Steps `i < 50` (training) or
  `i < context` (test mode) apply u = 0 with mode -1.
* training mode only: after each step, `noise = 0.02 * randn_like(state)`
  is added to the trajectories that are in stabilize mode (`switched`).
  Test mode: no noise.
* initial conditions (`CartPoleSampler2.sample_initial_conditions`):
  x = 0, x_dot = 0, theta ~ U(pi - pi/2, pi + pi/2), theta_dot ~ U(-1, 1).
* systems: `plant.sample_systems(n, "id")` / `"ood"`; seeds: numpy global
  seed 42 in the old generator.
* dataset layout: train files `batch_{i}` (i < n_train, 3000 trajectories
  each, 6400 files in the checkpoint's run); test ID files
  `batch_test_0_{c}` for c in [1, 5, 10, 25, 50] (same systems, fresh ICs
  per file, zero-dyn prefix c, no noise); OOD likewise.

New `expert.py`:
* `EnergyLQRExpert` reproducing the above exactly through `plant.rk4_step`
  (the integrator is already bit-exact).
* `DDPExpert` using crocoddyl (the README's "DDP via crocoddyl"): a
  `DifferentialActionModelAbstract` of the gym cart-pole with force input,
  integrated at 0.025 s (`IntegratedActionModelRK` with four stages, or
  Euler with substeps - document the choice), running cost on
  `[x, sin th, 1 - cos th, x_dot, th_dot]` and `u`, terminal cost on the
  same residual, force bounds +-15 N via `SolverBoxFDDP` (fall back to a
  quadratic barrier if the bounded solver is unavailable).  Labels: open-loop
  `us` plus the solver's feedback gains `K` closed around `plant.rk4_step`
  with the same stabilisation noise, mode by the same switching rule as the
  LQR expert so the data semantics match.  Must swing up and hold the rig
  point from the sampled IC range within the bounds; report the solve time
  per trajectory honestly (it is per-system Python, so orders of magnitude
  slower than the batched LQR expert - say so in the docstring).
* CLI: `python expert.py --out DIR [--expert lqr|ddp] [--n-train N]
  [--batch 3000] [--n-test 1] [--contexts 1 5 10 25 50] [--steps 560]
  [--seed 42] [--device cuda] [--smoke]` writing `.npz` files
  (`xs` float32 (N,T,4), `ys` float32 (N,T-1,2), `cart_mass`, `pole_mass`,
  `pole_cog` float64 (N,), `dt`, `zero_dyn_steps`, `expert`).  Keep the
  file names `batch_{i}.npz`, `test_id_ctx{c}.npz`, `test_ood_ctx{c}.npz`.
* Python API usable by train.py tests: `generate(expert, systems, ics,
  n_steps, zero_dyn_steps, noise, device)`.

Tests (`tests/test_expert.py`):
1. test mode (no noise), 64 random systems + ICs, CPU float32: new
   `EnergyLQRExpert` rollout == legacy `checking(...)` (xs, controls, modes)
   exactly (`torch.equal`), for context 1 and 50.
2. training mode with noise: seed torch identically before both and compare;
   if not bit-equal explain why and compare statistics instead.
3. archived data: regenerate `batch_test_0_50.pkl` (ID) from its X0 and
   systems with the new expert in test mode, on CUDA if available; report
   max |diff| over the first 100 steps and the fraction of trajectories
   within 1e-3 over all 560 steps.  Assert the first 50 steps (passive) are
   exact and the overall agreement is high; print the numbers.
4. DDP expert: rig point, 4 ICs from the IC range, success by the README
   criterion when replayed through `plant.rk4_step` (angle within 5 deg for
   500 consecutive steps within 560 + prefix) and |u| <= 15; data shapes
   identical to the LQR expert's.
5. CLI smoke: `--smoke` writes a tiny dataset that loads back.

## eval.py (to port)

Legacy: `tests/legacy/ref/eval_cartpole.py` (`run_episode`, metrics,
`wilson_ci`) with `sim_2d_cartpole.py` (`get_control`, `rk4_step`).  Old
semantics:
* 16 initial conditions `theta0 = pi + offset`, `offset in linspace(-1, 1, 16)`,
  x = x_dot = theta_dot = 0, at the rig point (cart 0.57, pole 0.127, cog
  0.1778).  `EPISODE_TIME = 25 s` (1000 steps).
* per step: window = last 50 states + the controls after them; `u =
  clip(get_control(...), +-50)`; `state = rk4_step(state, u)`; NO track
  clamp (`TRACK_LIMIT = 1e9`, so `out_of_bounds` never fires in that version).
* metrics: `dev = angle_from_upright`; `peak_theta_dev_deg`; `peak_abs_x_m`;
  `control_effort = sum(u^2 * dt)`; `time_to_upright_s` = first step with
  dev < 5 deg; strict settled = dev < 5 deg & |x| < 0.3 & |theta_dot| < 0.5;
  `longest_balance_steps`; success when the run reaches 500 settled steps,
  and the episode stops there (`steps = step + 1`, `duration_s = steps*dt`);
  otherwise `timeout`.  CSV columns: idx, cartmass, polemass, polelength,
  outcome, success, steps, duration_s, reached_upright, time_to_upright_s,
  longest_balance_steps, longest_balance_s, peak_theta_dev_deg,
  peak_abs_x_m, control_effort, mean_infer_ms, n_errors, theta0_deg.
* README criterion (new default): pole within 5 deg of upright for 500
  consecutive steps, ANGLE ONLY; peak |x| and effort logged, not scored.

New `eval.py`: closed loop of `controller.Controller` + `plant`, batched over
all trials (`Controller.reset(batch=B)`), CLI:
`--criterion angle|strict` (default angle), `--track rail|none` (rail =
`plant.clamp_track`, the viewer's end stops; none = legacy eval), `--actuator
ideal|motor` (motor: `plant.force_to_volts` with back-EMF compensation,
clip to `plant.V_CEILING`, `plant.motor_force` with BEQ, cart inertia
`plant.JEQ`; log peak |V| and saturation fraction in both modes),
`--pendulum medium|long`, `--systems rig|id|ood|grid`, `--n`, `--episode-s`,
`--hold-s`, `--backend torch|PATH.onnx`, `--checkpoint`, `--device`,
`--u-limit 50`, `--seed`, `--out CSV`, `--render` (optional pygame),
`--per-trial` (B = 1 loops, bit-faithful to the old per-episode loop).
Keep the old CSV columns and add peak_abs_V, sat_fraction, hit_rail,
x_watchdog (peak |x| > 0.3), strict_success.  Print a summary with Wilson
CIs like the old one.  Exit code 0.

Tests (`tests/test_eval.py`): new eval with `--criterion strict --track
none --actuator ideal --per-trial --device cpu` on the 16 rig ICs vs legacy
`run_episode` on the same ICs with the legacy model: outcome equal for every
IC and `time_to_upright_s`, `longest_balance_steps`, `peak_abs_x_m` within
tolerance; then batched vs per-trial outcomes (report any divergence); then
the README default (angle criterion, rail) runs and writes a CSV.  Keep the
test runtime reasonable (the legacy loop is ~16 x 1000 CPU forward passes;
use the GPU for the legacy model if it helps, `sim.DEVICE`).

### eval.py --incontext (added after the port)
The old `test12ebonye_cartpole_noscale_RoPE_zerodyn.py` (frozen in
`tests/legacy/ref`): per test file `test_{id,ood}_ctx{c}.npz`, the controller
is seeded with the first c expert states and c-1 controls (mode -1), its
window is exactly c states, it acts from the newest seeded state to the end;
state_mse over steps c.., control_mae over controls c-1.., 100 plants.
`tests/test_eval.py::test_incontext_matches_legacy_rollout` compares it with
the old `run_inference_on_model` (with its stale scaling constants replaced by
the checkpoint's).

## train.py (to port)

Legacy: `tests/legacy/ref/trainSequential_ebonye_cartpole_zerodyn.py`
(`train_step`, `SegmentedCartpoleDataset`, the upright filter, the
optimizer/scheduler, checkpoint dicts) and the run config
`models/44fa9c62_step216696/config.yaml`.

* data: every `batch_*.npz` (new) or `batch_*.pkl` (legacy) in a dataset
  dir, one file per "chunk"; `xs -> [x, x_dot, cos th, sin th, th_dot]`
  (raw); keep trajectories whose last 40 steps satisfy |cos| > 0.9, |sin| <
  0.5, |theta_dot| < 1.0 at every step; windows of 120 steps: with prob 0.5
  start in [0, min(50, L-121)] (passive prefix in view) else start in
  [min(50, L-121), max(low+1, L-121)]; batch 64 (global), shuffled.
* loss (`train_step`): scale xs by STATES_SCALE and u by CONTROL_SCALE;
  model input mode = label + 1; control loss = MSE over steps [:-1] masked
  where label mode == -1 (sum / count); state loss = MSE(state_pred[:, :-1],
  xs_scaled[:, 1:]); switch loss = cross-entropy(logits[:, :-1], label+1);
  total = 1*control + 5*state + 1*switch; AdamW(lr 1e-4, weight_decay 1e-4);
  cosine schedule, warmup 1% of `epochs*n_files*3000/64`; grad clip 1.0.
* checkpoints: dict `model_state_dict, optimizer_state_dict, train_step,
  lr_scheduler_state_dict, epoch, loss`, named
  `checkpoint_epoch{e}_step{s}.pt`, every 200 steps before step 5000 then
  every `keep_every` (1000), plus `state.pt` and a final checkpoint; the run
  dir gets `config.yaml` with a `model:` block so `model.load_checkpoint`
  works on it.
* single GPU by default; `torchrun` DDP optional (NCCL); wandb optional.
* CLI: `python train.py --data DIR --out DIR [--epochs 1] [--batch 64]
  [--lr 1e-4] [--window 120] [--zero-dyn-steps 50] [--save-every 200]
  [--keep-every 1000] [--max-steps N] [--device cuda] [--resume PATH]
  [--wandb]`.

Tests (`tests/test_train.py`): loss parity (same random window batch, fresh
models with identical weights: `train.compute_loss` == legacy `train_step`
total loss within 1e-6; the legacy function also does backward + optimizer
step, so give it its own model copy and a dummy `args` with `out_dir` and
`model_logger_textfile`); upright filter and window sampler reproduce the
legacy logic on a synthetic trajectory set; a 20-step smoke run on the
archived pickle finishes, decreases the loss, writes a checkpoint that
`model.load_checkpoint` loads and that produces the same outputs as the
in-memory model.

## rig/ (Simulink; port of current_cartpole/rig to 25 ms, force output)

Legacy: `/home/ediso/current_cartpole/rig/*` (75 ms, +-3 V, volts output,
one-step delay) and the 25 ms Lab-1 attempts in
`/home/ediso/current_cartpole/Lab 1 - Position Control/Code/`
(`cartpole_ctrl.py`, `s_ip02_position.mdl` whose "Transformer Controller"
subsystem used Simulink's ONNX Model Predict block with MATLAB Function
buffers; their bodies are documented in the task brief).

Deliverables, all at 25 ms, context 50, control scale 10, FORCE output:
* `rig/export_onnx.py`: checkpoint -> `cartpole_transformer.onnx` (opset 14,
  dynamic batch/seq, inputs `states`/`controls`, outputs `control_pred`,
  `state_pred`, `switch_logits`), then verifies against torch at lengths
  1, 5, 25, 50, 128 and against the legacy ONNX; `torch.onnx.export(...,
  dynamo=False)` works in this torch.
* `rig/ort_ctrl.c` + `rig/ort_ctrl.h`: ONNX Runtime C-API controller,
  state history of 50, zero-padded newest control row, features scaled as
  controller.py, output u (N, clamped to U_CLIP = 50 like `u_limit`), mode
  (max(class-1, 0)), status; `ort_ctrl_start(dir, threads, spin)`,
  `ort_ctrl_step(x, x_dot, theta, theta_dot, enable, &u, &mode, &status)`,
  `ort_ctrl_term()`.  Portable: `#ifdef _WIN32` LoadLibrary path (the rig)
  and a POSIX `dlopen` path so it compiles and runs on Linux for the parity
  harness.  No one-step delay inside.
* `rig/build_ort_ctrl.m` (legacy_code, SampleTime [0.025 0]),
  `rig/setup_transformer.m` (runs setup_ip02_sip, then CTRL_TS = 0.025,
  U_LIMIT, F_TO_V = Rm*r_mp/(eta_g*Kg*eta_m*Kt), KV_COMP = Kg*Km/r_mp
  (back-EMF only; note the +Beq option), V_LIMIT (default the 10 V DAC
  ceiling, with a comment on using a lower value for first runs),
  SIGN_ALPHA, ARM, ORT_*), `rig/add_transformer.m` (S-function at CTRL_TS ->
  force -> volts gain/sum -> saturation +-V_LIMIT -> amplifier; rate
  transitions documented: the 25 ms data has NO actuation delay, so the
  slow->fast transition should not add one; keep `test_rate_lag.m` to
  measure what the wiring does), `rig/test_ort_ctrl.m` (parity of the
  S-function against `ref.csv`), `rig/test_rate_lag.m`, `rig/make_ref.py`
  (writes `ref.csv` from `controller.Controller` with the ONNX backend
  closed around `plant.rk4_step`), `rig/ort_latency.py` (p50/p99 at
  contexts 25 and 50 against the 25 ms budget), `rig/setup_ip02_sip.m`
  (copy), `rig/README.md` (the rig checklist).
* `rig/native_onnx_block/`: the MATLAB Function bodies for the no-compiler
  alternative (Simulink ONNX Model Predict block): feature, state buffer,
  control buffer, decode - with the caveat that the zero-initialised 50-row
  buffers differ from controller.py's growing window for the first 50
  steps.
* `tests/test_rig.py`: export the ONNX (to a tmp dir), compile
  `rig/ort_ctrl.c` with gcc into a shared library against the downloaded
  ONNX Runtime, drive it through ctypes with the exact state sequence of
  `make_ref.py`, and compare u and mode against `controller.Controller`
  (ONNX backend and torch backend): max |du| < 1e-3 N, 0 mode mismatches,
  status counts 1..50.  Skip cleanly if gcc or the runtime tarball is
  missing.

## Reporting

Every agent reports: files written, the tests it added, the exact pytest
command and its output summary, every deviation from the legacy semantics
with the reason, anything it could not verify, and any change it needs in
the contract files.
