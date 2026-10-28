# Port notes: current_cartpole -> cartpole-gpt

What the old tree was, what was kept, what was dropped, and why.

## The three attempts that existed

| tree | what it is |
|---|---|
| `~/transformer_control` (git `eec6f60`, 2026-08-24; deleted from this machine on 2026-10-27 together with `~/tc_pinnacles`) | the Berkeley "Can Transformers Perform Low-Level Control In-Context?" repo with the cart-pole retargeted at the medium Quanser pendulum: 25 ms, force command, checkpoint 44fa9c62 / 216696, the Python/MATLAB TCP split (`cartpole_output.py` + `quanser_plant.m`) |
| `~/current_cartpole` = `~/tc_pinnacles` (git `0c2cd5b`, 2026-09-21) | the same tree plus the ONNX export, the Lab-1 Simulink attempt (virtual pole dead-reckoned from the cart, ONNX Model Predict block, Python-in-MATLAB bridge) and, at HEAD, the **75 ms / +-3 V / one-step-delay retarget** (`QUANSER_PORT.md`) that was never trained |
| `~/9_28/tc_pinnacles` | the Pinnacles copy of the 75 ms branch with a partial (403-file) 75 ms dataset and four failed `train_rig_*.log` runs (`python` instead of `torchrun`, so `dist.init_process_group` had no RANK) |

The checkpoint that exists, 216696, was trained at **25 ms with a force
command**, which is what this repo keeps (README: do not change the scaling
or the model class).  The 75 ms branch is documented, not ported: its
conclusion (gate 0) was that the 25 ms checkpoint cannot be re-timed, and no
75 ms model was ever trained.

## File mapping

| old (95c9a3d) | new | notes |
|---|---|---|
| `sim_2d_cartpole.py::cartpole_dynamics/rk4_step/enforce_track_limits`, `workCon_cartpole_aigym.py::step` | `plant.py` | one copy of the equations; bit-exact (tests/test_plant.py); Quanser constants and the motor equation added |
| `models_cartpole.py::TransformerModel` (+ 600 lines of unused baselines) | `model.py` | identical math and attribute names; bit-exact on checkpoint 216696 (tests/test_model.py) |
| `sim_2d_cartpole.py::get_control`, `cartpole_input.py::CartpoleController`, `rig/cartpole_ctrl.py` | `controller.py` | one implementation, torch or ONNX backend, batched; matches `get_control` (tests/test_controller.py) |
| `workCon_cartpole_aigym.py`, `samplers.py::CartPoleSampler2`, `generate_dataset_cartpole_ebonye.py` | `expert.py` | the energy + LQR expert (what labelled the data) plus the README's DDP-via-crocoddyl expert; `.npz` datasets |
| `eval_cartpole.py` | `eval.py` | same metrics and CSV columns; angle-only success per README, strict legacy criterion as a flag; rail / motor options for the sim-to-real study |
| `test12ebonye_cartpole_noscale_RoPE_zerodyn.py` (MSE vs context length) | `eval.py --incontext` | same rollout (expert prefix as context, window = prefix length) and metrics; `controller.seed()` preloads the prefix |
| `trainSequential_ebonye_cartpole_zerodyn.py` (+ quinine schema, tasks.py, curriculum.py) | `train.py` | same loss, windows, filter, optimizer, checkpoints; no quinine/wandb dependency |
| `convert_pt_to_onnx.py`, `rig/*` (75 ms) | `rig/` | 25 ms, force output; portable S-function source so it is tested on Linux |
| `Lab 1 - Position Control/Code/s_ip02_position.mdl` Transformer Controller | `rig/native_onnx_block/`, `docs/legacy_simulink_native_blocks.md` | kept as the no-compiler alternative |

## Dropped on purpose

* The acrobot, pendulum and linear-system pipelines and their notebooks.
* `eval.py` (the in-context-learning evaluation framework), `tasks.py`,
  `schema.py`/quinine configs, `curriculum.py`, wandb coupling.
* The Lab-1 virtual-pole bridge (`getctrl.m`, `Pole Model`): the rig has a
  pendulum encoder; dead-reckoning the pole from cart acceleration was a
  workaround for the position-control lab model.
* The Python/MATLAB TCP loop (`cartpole_output.py`, `quanser_plant*.m`):
  a MATLAB script loop cannot hold 25 ms; the Simulink S-function path
  replaces it.  The force -> volts conversion it contained lives on in
  `plant.force_to_volts` and `rig/setup_transformer.m`.
* The 75 ms / +-3 V retarget (`quanser_plant.py`, gates 0-2, the delayed
  LQR).  Its findings are recorded in `~/current_cartpole/QUANSER_PORT.md`.
  If the rig really cannot run faster than 75 ms, that branch is the
  starting point for a retrain; nothing here prevents it.

## Known sim-to-real gaps carried over (unchanged from the old model)

* Cart inertia: the data uses the bare cart mass 0.57 kg; the rig's
  effective inertia is Jeq = 0.703 kg (rotor inertia through the pinion).
* No viscous friction (Beq = 4.3 N.s/m) and no back-EMF in the training
  plant; on the rig the force -> volts stage compensates back-EMF only.
* Pendulum inertia Jp and damping Bp are not in the gym equations.
* No actuator bound in the data beyond the expert's 15 N clip; the DAC
  ceiling is 10 V (= 17.3 N at standstill, less when the cart moves).
* No sensor model: the rig differentiates encoder counts through a
  second-order low-pass (setup_ip02_sip.m, 10 Hz) - a lag of ~30 ms.

`eval.py --actuator motor` puts the first three of these into the
simulation so the gap can be measured before the rig is touched.
