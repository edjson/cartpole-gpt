# rig - the transformer controller on the Quanser IP02

The Simulink side of the repo.  The model commands cart FORCE every 25 ms with
a context of 50 steps, exactly as `controller.py` runs it in simulation; the
diagram turns the force into motor volts.  Nothing in this folder changes the
controller: `ort_ctrl.c` is `controller.py` in C, and the parity test proves
it step by step before anything drives a motor.

| file | job | runs on |
|---|---|---|
| `export_onnx.py` | checkpoint -> `cartpole_transformer.onnx`, verified against torch and the legacy export | dev box |
| `make_ref.py` | `ref.csv`: the Python controller (ONNX backend) closed around `plant.rk4_step`, 300 steps | dev box |
| `ort_latency.py` | p50 / p99 of one forward pass at contexts 25 and 50 against the 25 ms period | rig PC |
| `ort_ctrl.c`, `ort_ctrl.h` | the controller on the ONNX Runtime C API (Windows `LoadLibrary` or POSIX `dlopen`) | both |
| `build_ort_ctrl.m` | `legacy_code` wrapper -> S-function `sfun_ort_ctrl`, sample time 25 ms | MATLAB |
| `setup_transformer.m` | Quanser `setup_ip02_sip` plus the controller variables (gains, limits, ARM, ORT_*) | MATLAB |
| `add_transformer.m` | copies the quick-start model and wires the S-function in; leaves it open, unsaved | MATLAB |
| `test_ort_ctrl.m` | parity of the S-function against `ref.csv` | MATLAB |
| `test_rate_lag.m` | the command delay of the two Rate Transitions, in control steps | MATLAB |
| `setup_ip02_sip.m` | Quanser's SIP setup, unchanged copy | MATLAB |
| `native_onnx_block/` | the no-compiler alternative (ONNX Model Predict block), see its README | MATLAB |

`tests/test_rig.py` does the parity run on Linux: it exports the ONNX,
compiles `ort_ctrl.c` with gcc against an extracted ONNX Runtime release and
drives it through ctypes next to `controller.Controller`.

## Which model: force or volts

Every model is exported with its own settings (`rig/export_onnx.py` writes `ort_ctrl_config.h`,
`model_config.m` and `model_config.json` next to the `.onnx`), and every script below reads them, so
the steps are the same for both kinds. What changes:

| | force models (216696, the ideal-world retrain) | volts models (trained with `--expert rig`) |
|---|---|---|
| period | 25 ms | the run's `--dt` (75 ms) |
| context | 50 steps | 25 steps |
| command | cart force, N; the diagram converts it with `F_TO_V` and `KV_COMP` (friction compensated) | motor volts, straight to the amplifier, no conversion |
| voltage limit | `V_LIMIT` in `setup_transformer.m` (10 V; 5 V for first runs) | the model's own limit (5 V), set automatically |
| output Rate Transition | data integrity only: no delay (`test_rate_lag.m` expects about 0.1 step) | deterministic: exactly one step, inside the model's trained 0-1 step (`test_rate_lag.m` expects 1.00) |
| latency budget | 25 ms | 75 ms |
| friction measurement | needed: `KV_COMP` cancels it | not needed for the controller (it was trained on 2-7 N.s/m); still worth knowing |

Switching models means exporting the new checkpoint into this folder, then rebuilding
(`build_ort_ctrl`) and rewiring (`setup_transformer; add_transformer`): the S-function's window and
scale are compiled in. `rig/native_onnx_block/` is written for the force model only.

## Rig day

Everything below can be done in one session at the rig, about 1-2 hours if nothing breaks.  The
MATLAB scripts have not been run yet (there is no MATLAB on the dev box), so run the build and the
two test scripts first, before touching the hardware: a compiler or header mismatch, or block IDs in
`add_transformer.m` that do not match this copy of the Quanser model, show up there.  Running steps
3-5 a day early with checkpoint 216696 (the committed default settings) takes 15 minutes and takes
that risk off the day.

| step | time |
|---|---|
| copy `rig/`, unzip ONNX Runtime next to it, `mex -setup C` if needed | 10-15 min |
| `setup_transformer`, `build_ort_ctrl` (step 3) | 5 min |
| `ort_latency.py`, `test_ort_ctrl`, `test_rate_lag` (steps 2, 4, 5) | 10 min |
| `add_transformer`, inspect the wiring, `save_system` (step 6) | 10-20 min |
| signs disarmed, first armed run at a low voltage limit (steps 7-8) | 30+ min |

Bring: the `rig/` folder exported for the model being run (`export_onnx.py` writes the `.onnx` and
its settings into it), `onnxruntime-win-x64-1.31.1.zip` (the version of the headers), and a Python
with `numpy` and `onnxruntime` for the latency check.  Already on the rig PC: the Quanser courseware
(`config_ip02.m`, `config_sp.m`, `SIP_ABCD_eqns.m`, `d_ip02_sip_lqr.m`, `d_swing_up.m`) and the
quick-start model `ip02_quick_start_hardwareSuccess.slx`.

## What the rig PC needs

* MATLAB, Simulink, QUARC and a C compiler set up for MEX (`mex -setup C`;
  MinGW-w64 or Visual Studio, the 1.31.1 header compiles with both).
* ONNX Runtime **1.31.1** Windows x64 release (`onnxruntime-win-x64-1.31.1.zip`):
  `onnxruntime.dll` and `onnxruntime_providers_shared.dll` from its `lib/` go
  next to the `.onnx` in this folder, its `include/` becomes
  `rig/onnxruntime/include`.  Header and DLL must be the same release: a DLL
  older than the header makes `ort_ctrl_start` fail with status -3.
* Python 3 with `numpy` and `onnxruntime` for `ort_latency.py`.  It imports
  `controller.py` from the repo root, so copy the repo checkout (no torch is
  needed on the rig; `make_ref.py` and `export_onnx.py` need torch and run on
  the dev box).
* The Quanser courseware on the MATLAB path: `config_ip02.m`, `config_sp.m`,
  `SIP_ABCD_eqns.m`, `d_ip02_sip_lqr.m`, `d_swing_up.m` (called by
  `setup_ip02_sip.m`) and the quick-start model
  `ip02_quick_start_hardwareSuccess.slx`.  They come with the rig, not with
  this repo.

## Checklist

Each step has a printed verdict.  Do not go on to the next step without it.

### 1. Dev box: export and reference

For a volts model, point the export at its run (the highest-step checkpoint is used):
`.venv/bin/python rig/export_onnx.py --checkpoint models/rig_1 --legacy ""` (the legacy comparison only
applies to checkpoint 216696). The commands below are the same for both kinds.

```bash
.venv/bin/python rig/export_onnx.py        # rig/cartpole_transformer.onnx, must end with VERIFIED
.venv/bin/python rig/make_ref.py           # rig/ref.csv, 300 steps from theta = pi + 1 rad
.venv/bin/python -m pytest tests/test_rig.py -q
```

`VERIFIED` means the file matches torch and the legacy export below 1e-4 at
lengths 1, 5, 25, 50, 128 and batch 1-3 (measured: 1.1e-5 and 7.3e-6).  The
reference run swings up from the widest of eval's 16 starts: the mode
switches to stabilize at step 186, the pole is within 5 deg from step 189,
peak |x| 0.271 m, peak |u| 4.3 N (2.5 V at standstill, 5.6 V with the
back-EMF term).  Peak |x| 0.271 m is inside the rig's 0.3 m cart watchdog,
but not by much; `eval.py` at the rig point has the same 0.27 m worst case
over its 16 starts.  The pytest prints the same comparisons the MATLAB test
makes: `C vs Python (ONNX): max|du| 0.00e+00 N, mode mismatches 0, status
1..50`.

Copy `rig/` with the `.onnx` and `ref.csv` to the rig PC.

### 2. Rig PC: latency

```
python rig/ort_latency.py                  # contexts 25 and 50, default threads, spin 0/1
python rig/ort_latency.py --threads 0 2 4
```

The controller runs context 50: its p99 has to leave a few ms of the 25 ms
period for the rest of the base-rate task.  Pick the thread count / spin
pair with the lowest p99 and put it in `setup_transformer.m` (`ORT_THREADS`,
`ORT_SPIN`).  A shorter `MAX_CTX` in `ort_ctrl.c` is a change to the
controller; `eval.py` has to validate it in simulation first.

Dev-box example, 16 cores shared with three other jobs (load average
15-18 while measuring), so only the shape of the table is meaningful, not
the numbers:

```
 ctx  thr  spin     p50     p99     max
  25    0     0    28.2    36.2    37.3
  25    4     1    17.0    32.9    36.4
  50    0     0    41.7    49.1    50.6
  50    4     1    30.4    53.5    60.5
```

The forward pass is about 4 GFLOP (12 layers, 256 wide, 200 tokens), so
an idle machine with a few cores should land well under the period;
measure it, do not assume it.

### 3. Build the S-function

In MATLAB, `cd` into this folder (the headers in `onnxruntime\include`):

```
mex -setup C
build_ort_ctrl
```

This writes `sfun_ort_ctrl.mexw64` plus the `.tlc` and `rtwmakecfg.m` that
QUARC's code generation needs.  The 25 ms sample time is baked into the
block; `CTRL_TS` in the diagram must stay 0.025.  The DLL is not linked:
`ort_ctrl.c` loads it at run time from `ORT_DIR`.

### 4. Parity

```
test_ort_ctrl
```

Expected last line: `OK: the S-function reproduces controller.py`, with
`max|du|` below 1e-3 N, 0 mode mismatches, status 1 on the first row and 50
on the last.  On `MISMATCH` read `ort_ctrl.log` in this folder: a start error
is logged there (-1 DLL not found, -3 DLL older than the header, -5 the
`.onnx` did not load), and a wrong `ref.csv` (made from another `.onnx`)
shows as large `du` with status still counting correctly.

### 5. Rate lag

```
test_rate_lag
```

Expected: `OK: no control-step delay in the wiring` (median age of the held
command at most 0.15 control steps).  `1.00` means the output Rate
Transition is deterministic, the 75 ms wiring that applied every command one
period late; the 25 ms data has no such delay, so the model would see a plant
it was not trained on.  On the target the inference time adds to the wiring
lag: `ort_ctrl.log` counts the steps whose inference took more than 20 ms
(see 9), and QUARC reports sample-time overruns of the 25 ms task.

### 6. Wire the diagram

```
setup_transformer      % runs setup_ip02_sip (clear all), then prints the controller settings
add_transformer        % leaves ip02_transformer open and UNSAVED
```

Look the new strip of blocks over, then `save_system('ip02_transformer')`
and build it for the target in external mode.  `setup_transformer` prints
what it set; the expected values with the medium pendulum and `NO_LOAD`:

| variable | value | meaning |
|---|---|---|
| `CTRL_TS` | 0.025 s | controller period = the data's dt; the base step 0.0025 s divides it |
| `U_LIMIT` | 50 N | the controller's own clamp (`U_CLIP` in `ort_ctrl.c`), for the record |
| `F_TO_V` | 0.5792 V/N | `Rm*r_mp/(eta_g*Kg*eta_m*Kt)` = 1/`plant.FORCE_PER_VOLT` |
| `KV_COMP` | 6.977 V/(m/s) | `Kg*Km/r_mp + Beq*F_TO_V`: cancels back-EMF and the cart friction the training data does not have. Back-EMF only (4.486) fails in simulation, 0/16 vs 14/16 (`eval.py --actuator motor --comp bemf`). Beq = 4.3 is nominal: measure it (constant-voltage runs, steady speed) and update it |
| `V_LIMIT` | 10 V | the DAC ceiling, 17.3 N at standstill; 5 V for the first armed run (step 8) |
| `SIGN_ALPHA` | +1 or -1 | theta = SIGN_ALPHA * alpha, from the sign of the Quanser linearisation; confirmed by hand in step 7 |
| `ARM` | 0 | 0 = motor gated off and the controller's history cleared; 1 = hand over |
| `ORT_DIR`, `ORT_THREADS`, `ORT_SPIN` | this folder, 0, 1 | passed to `ort_ctrl_start`; threads/spin from step 2 |
| `ALPHA_LIM_ENABLE` | 0 | the +-20 deg angle watchdog is off: the swing-up leaves that window on purpose |
| `X_LIM_ENABLE`, `X_MAX` | 1, 0.3 m | the cart watchdog stays ON |

Signal path: `[xc; alpha; xc_dot; alpha_dot]` at the base rate -> Rate
Transition to 25 ms -> `[1; SIGN_ALPHA; 1; SIGN_ALPHA]` -> `sfun_ort_ctrl(x,
x_dot, theta, theta_dot, ARM)` -> u (N), mode, status -> Rate Transition to
the base rate (data integrity on, deterministic OFF, so no control-period
delay) -> `F_TO_V` -> `+ KV_COMP * xc_dot` (live cart speed, base rate) ->
saturation `+-V_LIMIT` -> Amplifier Voltage Limit.  `status < 0` stops the
model.  Inside the plant subsystem the `ARM` constant drives the Switch that
the quick start's upright latch used to drive.

`add_transformer.m` finds the quick-start blocks by SID (217 Amplifier
Voltage Limit, 226 the state mux, 228 the plant subsystem, 284 its Switch),
taken from the legacy script.  Check them once in the saved model: the
Switch's other input must be 0 V, so that `ARM = 0` means no voltage at all.

### 7. Signs, disarmed

Run the model in external mode with `ARM = 0`.  The pole must hang still
when the model starts (QUARC's HIL Initialize block zeroes the encoder
counts then, so a pole that is not hanging is measured wrongly for the whole
run).  On the scopes:

* `u mode status` reads 0, 0, 0 the whole time (disarmed: no inference, no
  history) and `V to amp` is 0.
* Push the cart by hand: the motor must not help or resist.  If it does, the
  `ARM` Switch is not gating the amplifier; stop.
* Note the direction in which `xc` increases on the quick start's scopes:
  that is +x.
* Hanging at rest, theta (the S-function's third input, after the sign gain)
  reads +pi or -pi.  Raise the pole to upright by hand: theta goes to 0.
  Tilt its tip a little toward +x: theta must go POSITIVE (model convention:
  theta = 0 upright, positive when the tip leans the way the cart moves for a
  positive force).  If it goes negative, `SIGN_ALPHA = -SIGN_ALPHA` in the
  workspace, update the diagram, and record the value that works.
* `theta_dot` follows theta's sign; `x_dot` follows `xc`'s.

### 8. First armed run, conservative V_LIMIT

`V_LIMIT = 5` (8.6 N at standstill, less once the cart moves; the sim's
rig-point runs peak at 3.7-5.6 V, so 5 V clips the swing-up but is enough
to show the signs).  Cart centred, pole hanging still, hands clear.  Set
`ARM = 1`, update the diagram, and watch:

* `status` counts 1, 2, ... 50 and stays there; `u` becomes non-zero at the
  first armed step (the first armed call already infers from one state,
  exactly like `controller.Controller.step()`; nothing is delayed inside).
* The cart moves in the direction of the sign of `u`.  If it moves the other
  way, disarm: cart encoder or amplifier polarity is reversed and the model
  is fighting itself.
* The cart starts rocking the pole (mode 0, swing-up, pumping energy).  With
  the cart watchdog at 0.3 m and a simulated worst case of 0.27 m, a
  watchdog trip near the ends is the safety working, not a fault; it stops
  the model.
* `ARM = 0` disarms at any time: the motor is gated off and the controller
  forgets its history, so the next `ARM = 1` starts a fresh window like
  `reset()`.

Then `V_LIMIT = 10` (the DAC ceiling) for a real attempt: catch (mode 1,
stabilize), then the README's criterion, within 5 deg of upright for 500
consecutive steps (12.5 s).  Log `xc`, alpha, `u`, mode, status and `V to
amp` from the first armed run on; `eval.py --actuator motor --track rail`
is the simulation to compare the traces against.

### 9. Logs

`ort_ctrl.log` in `ORT_DIR`: `started: onnxruntime 1.31.1, threads N, spin S`
on every start, every ONNX Runtime error with its message, and at
termination `runs N   mean X ms   max Y ms   over 20 ms: K`.  K must be 0:
steps whose inference took more than 20 ms of the 25 ms period.  If it is
not, go back to step 2.

## Known differences from the simulation

Carried over from the trained model, listed in `docs/PORT_NOTES.md`: the
data used the bare cart mass 0.57 kg, the rig's effective inertia is Jeq
0.703 kg; the cart friction Beq 4.3 N.s/m is not compensated (back-EMF is);
the rig's velocities come through a 10 Hz second-order filter (about 30 ms
of lag); pendulum inertia and damping are not in the gym equations; the
expert's 15 N bound is 8.7 V at standstill and meets the 10 V ceiling from
0.3 m/s of cart speed on (the trained model asks for much less: 5.6 V peak
in the reference run).  `eval.py --actuator motor` puts the inertia, the
friction and the voltage ceiling into the simulation before the rig is
touched.
