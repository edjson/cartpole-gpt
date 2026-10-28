# Legacy reference code (frozen)

Verbatim copies taken from `~/current_cartpole` at commit `95c9a3d`
("update", 2026-09-11): the last commit before the 75 ms / 3 V retarget and
the code that produced checkpoint 44fa9c62 step 216696, the archived
grid/IC sweep CSVs and the ONNX export.

| file | role in the old repo |
|---|---|
| models_cartpole.py | TransformerModel (same file is stored next to the checkpoint) |
| sim_2d_cartpole.py | get_control, rk4_step, cartpole_dynamics, enforce_track_limits |
| eval_cartpole.py | run_episode and the success criterion behind ic_sweep.csv etc. |
| workCon_cartpole_aigym.py | the energy-pump + LQR expert (batched, 25 ms, +-15 N) |
| generate_dataset_cartpole_ebonye.py | system / dataset sampling ranges |
| samplers.py | CartPoleSampler2 (initial-condition sampling) |
| trainSequential_ebonye_cartpole_zerodyn.py | train_step: the loss the checkpoint was trained with |
| cartpole_input.py | CartpoleController (rig-side wrapper of get_control) |
| convert_pt_to_onnx.py | the ONNX export used for the rig |
| cartpole_transformer_legacy.onnx | the ONNX file exported from checkpoint 216696 |

Do not edit these files. `tests/legacy/__init__.py` loads them with stub
modules for the heavy imports (pygame, wandb, quinine, sklearn, ...).
