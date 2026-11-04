# Simulink startup: instructions for the next Claude session

You are picking up the Simulink / rig side of `cartpole-gpt`
(https://github.com/edjson/cartpole-gpt, private, branch `main`). Read this file, then
`README.md`, then `rig/README.md`. This file says what exists, what has and has not been verified,
what to do next, and what must never be done without the user.

## The project in three sentences

An optimizer (the "expert": energy swing-up + LQR) solves swing-up and balance of a cart-pole
offline; a GPT transformer is trained to imitate it; on the Quanser IP02 rig only the transformer
runs, as an ONNX model inside a Simulink S-function. The research question is whether the trained
transformer can replace the optimizer at runtime, in simulation and on hardware (sim-to-real). The
user trains models on the Pinnacles cluster; the code and the Simulink side are ours.

## Two kinds of model, one rig path

| | force models | volts models |
|---|---|---|
| examples | checkpoint 216696 (`models/44fa9c62_step216696`), the ideal-world cluster retrain (`models/cartpole_1`) | trained on the realistic rig model (`expert.py --expert rig`): first one is `rig_1`, training on the cluster |
| trained on | ideal plant: cart force, no friction, exact state | motor volts, friction, inertia, 0-1 step delay, encoder + filter sensing, all randomized per plant |
| period / context | 25 ms / 50 steps | 75 ms / 25 steps |
| command | force (N), converted to volts in the diagram with `F_TO_V` and `KV_COMP` (back-EMF + friction) | volts, straight to the amplifier, clipped at the model's +-5 V |
| output Rate Transition | data integrity only (no delay) | deterministic (exactly one step, inside the trained 0-1 step range) |

`rig/export_onnx.py --checkpoint <run dir or .pt>` exports the ONNX, verifies it against torch, and
writes the model's settings next to it: `ort_ctrl_config.h` (compiled into the S-function),
`model_config.m` (read by `build_ort_ctrl.m`, `setup_transformer.m`, `add_transformer.m`,
`test_ort_ctrl.m`, `test_rate_lag.m`) and `model_config.json` (read by `make_ref.py`,
`ort_latency.py`). `rig/model_settings.py` derives them from the run's `config.yaml`. The files
committed in `rig/` are checkpoint 216696's (force, 25 ms, 50, 10 N, 50 N clamp). Changing models
means re-exporting into `rig/`, rebuilding the S-function and rewiring.

## State as of 2026-11-04

Verified on the dev box (Linux/WSL, no MATLAB):
- `rig/ort_ctrl.c` compiled with gcc against ONNX Runtime 1.31.1 and driven through ctypes:
  identical to `controller.py` for checkpoint 216696 (max |du| 0 N) and for a tiny rig-trained
  volts model exported with its settings (max |du| 0 V, window capped at 25). `tests/test_rig.py`.
- The ONNX export matches torch to about 1e-5 at lengths 1-128, batch 1-3.
- The full Python stack has parity tests against the old code (`tests/`, about 70 tests).

Written but NEVER RUN (no MATLAB on the dev box), so expect to debug them:
- `rig/build_ort_ctrl.m`, `rig/setup_transformer.m`, `rig/add_transformer.m`,
  `rig/test_ort_ctrl.m`, `rig/test_rate_lag.m`. Their numbers are pinned by `tests/test_rig.py`,
  their behavior is not.

Not existing yet:
- No `.slx` in the repo. `add_transformer.m` creates `ip02_transformer.slx` on the rig PC by copying
  Quanser's `ip02_quick_start_hardwareSuccess.slx` and rewiring it.
- The first volts model. Pinnacles jobs: data array `381710` (4 tasks on `medium`), then training
  `381711` (`gpu`, waits on the data), output `~/data/runs/rig_1` on the cluster. The user gets
  emails when they end. If they failed, see "Cluster" below.

`rig/README.md` steps 2-6 still quote the force model's numbers in places (25 ms, status 50,
"no control-step delay"); its first section, "Which model: force or volts", has the volts values.
Trust `model_config.m` over the prose.

## Rules

- Never energize the motor or set `ARM = 1` yourself. The user arms the rig by hand, after the
  disarmed sign checks (rig/README.md step 7), with a person at the rig and the cart watchdog on.
- Do not change the model class, the I/O scaling, or `plant.py`'s ideal functions: checkpoints and
  the parity tests depend on them. `plant.py` is the only place dynamics live.
- Never edit `tests/legacy/ref/` (the frozen old code).
- Commit or push only when the user asks. Never add a `Co-Authored-By` line to commit messages.
- On the dev box (WSL, 16 GB GPU that is also the desktop's), keep GPU jobs small:
  `eval.py --max-batch 64` is the default for a reason; a full-GPU job has crashed the VM before.
  Long jobs: `setsid nohup ... &` so they survive a session restart.
- The user cannot be expected to know Slurm or MATLAB details: give complete commands to paste.

## What to do next

### A. Dev box: prepare the rig folder for the model being run

```bash
cd ~/cartpole-gpt && source .venv/bin/activate
python rig/export_onnx.py                              # checkpoint 216696 (force), the default
# or, for the volts model once it is trained and copied back (see "Cluster"):
python rig/export_onnx.py --checkpoint models/rig_1 --legacy ""
python rig/make_ref.py                                 # ref.csv: the Python controller's reference run
python -m pytest tests/test_rig.py -q                  # must pass before anything goes to the rig
```

`export_onnx.py` must end with `VERIFIED` and print the settings it wrote. `--legacy ""` skips the
comparison with the old export, which only applies to checkpoint 216696.

### B. Rig PC (Windows, MATLAB + Simulink + QUARC)

Needs: a C compiler for MEX (`mex -setup C`), `onnxruntime-win-x64-1.31.1.zip` (its `lib\*.dll`
next to the `.onnx`, its `include\` as `rig\onnxruntime\include`; header and DLL must be the same
release), Python with `numpy` + `onnxruntime` (no torch), the Quanser courseware on the path
(`config_ip02.m`, `config_sp.m`, `SIP_ABCD_eqns.m`, `d_ip02_sip_lqr.m`, `d_swing_up.m`) and
`ip02_quick_start_hardwareSuccess.slx`.

Order (rig/README.md has the details of each step):

1. `python rig\ort_latency.py` - p99 of one inference must leave margin inside the period
   (25 ms force, 75 ms volts). Put the best `ORT_THREADS` / `ORT_SPIN` into `setup_transformer.m`.
2. `setup_transformer` then `build_ort_ctrl` - compiles `sfun_ort_ctrl` with the model's
   `ort_ctrl_config.h` and sample time.
3. `test_ort_ctrl` - expected `OK: the S-function reproduces controller.py`.
4. `test_rate_lag` - expected about 0.1 control step for a force model, 1.00 for a volts model.
5. `add_transformer`, inspect the new blocks, `save_system('ip02_transformer')`.
6. Hand to the user: disarmed sign checks (step 7), first armed run at a low voltage limit (step 8).

Do 2-4 before touching the hardware; with checkpoint 216696 they take 15 minutes and flush out
script problems ahead of the real session.

### Likely problems, and where to look

- `legacy_code compile` fails on undeclared `_Xxx_` names with MinGW: add a fallback to the
  `#ifdef __MINGW32__` block at the top of `ort_ctrl.c` (it defines `_stdcall` and
  `_Frees_ptr_opt_`; the ONNX Runtime header may want more). With Visual Studio as the MEX compiler
  the block is not used.
- `ort_ctrl_start` status -1/-2/-3/-5 (`ort_ctrl.log` in the folder): DLL not found / not ONNX
  Runtime / DLL older than the header / the `.onnx` did not load. `ORT_DIR` is `uint8([pwd 0])`:
  run from the rig folder.
- `add_transformer.m` looks up quick-start blocks by SID: 217 Amplifier Voltage Limit, 226 the
  state mux, 228 the plant subsystem, 284 its Switch (from the earlier 75 ms work). If this copy of
  the Quanser model differs, `Simulink.ID.getHandle` errors: find the blocks by name with
  `find_system` and update the SIDs. Check that the Switch's other input is 0 V, so `ARM = 0` means
  no voltage.
- `SIGN_ALPHA = -sign(B(3)*B(4))` is inferred from Quanser's linearization; the disarmed hand-tilt
  check in step 7 confirms it. A wrong sign makes the controller push the pole the wrong way.
- QUARC needs `CTRL_TS` to be a whole multiple of the base step (`BASE_TS = 0.0025` in
  `add_transformer.m`): true for 25 and 75 ms.
- A volts model was trained with pivot friction 0-0.001 N.m.s/rad (Quanser lists 0.0024; at that
  value the expert could not swing up at 5 V inside the 0.3 m watchdog) and cart friction 2-7.
  Measuring both on the rig (free-swing decay with the motor off; constant-voltage cart runs) tells
  whether the rig is inside the trained ranges.

When a MATLAB step fails, get the exact error text from the user, fix the script in the repo, re-run
`python -m pytest tests/test_rig.py -q` on the dev box, and send the corrected file.

## Cluster (Pinnacles, user `etran52`)

- Repo clone: `~/data/cartpole-gpt`; conda env `cartpole-gpt`; data `~/data/cartpole_rig`;
  runs `~/data/runs/<name>`. Quotas: `medium` 6 jobs, `gpu` 4; `/data` 500 GB, `/home` 70 GB (home
  is nearly full). The scripts put the env's `bin` first on PATH because a spack python module in
  the user's shell once shadowed it.
- Data generation resumes: `gen_rig.sbatch` passes `--skip-existing`, so resubmitting refills only
  missing or truncated files. Submit pattern:
  `GEN=$(sbatch --parsable cluster/gen_rig.sbatch)` then
  `OUT=~/data/runs/rig_1 EPOCHS=2 TRAIN_ARGS="--max-x 0.3" sbatch --dependency=afterok:$GEN cluster/train.sbatch`.
  A failed dependency leaves the train job in `DependencyNeverSatisfied`: `scancel` it and resubmit.
- Pinnacles accepts only password logins from the dev box, so the user runs the copies. Fetch a
  finished run (list the files separately; the cluster's scp does not expand `{a,b}`):

```bash
mkdir -p ~/cartpole-gpt/models/rig_1 && cd ~/cartpole-gpt/models/rig_1
ssh etran52@login.rc.ucmerced.edu 'ls ~/data/runs/rig_1 | tail -3'      # the highest-step checkpoint
scp etran52@login.rc.ucmerced.edu:data/runs/rig_1/config.yaml \
    etran52@login.rc.ucmerced.edu:data/runs/rig_1/checkpoint_epoch2_stepNNNNNN.pt .
```

Then evaluate it before the rig: `python eval.py --checkpoint models/rig_1` runs it on the realistic
plant (detected from its config), and `--beq 6 --delay 0.5 --kf 0.9 --bp 0.0005` vary the plant
inside the trained ranges. Compare with the old checkpoint on the same plant.

## Done means

- `ip02_transformer.slx` saved on the rig PC, built for the target, with `test_ort_ctrl` OK and
  `test_rate_lag` reporting the value for the model's type.
- Any script fixes committed to the repo (when the user asks) with `tests/test_rig.py` passing.
- The user has run the disarmed sign checks; arming is their call.
