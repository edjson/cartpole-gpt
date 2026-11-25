# Frozen MATLAB plant (do not edit)

`quanser_plant.m` is a verbatim copy of `quanser_plant.m` from the old repo
(`~/9_28/tc_pinnacles`, GitHub `edjson/transformer_control`, branch
`quanser-75ms-3v`), git blob `c033631cc066f6e319aa6960ff92a736cd980e59`. The
file is unchanged since commit `7d4630d` and is the same at `95c9a3d`.

`run_matlab.m` does not edit it. On every run it copies the plant's local
functions (`dyn`, `rk4`, `force_to_volts`, `volts_to_force`, `track_limit`,
`check_trips`) and its `R.*` / `S.*` constants out of this file into
`out/ml_fns/qp_extracted.m` and calls them from there. To check another
version of the plant, replace this file.

The Python side is `tests/legacy/ref/sim_2d_cartpole.py` (commit `95c9a3d`
of the old repo: 25 ms, force input), loaded unmodified through
`tests/legacy.legacy_sim()`.
