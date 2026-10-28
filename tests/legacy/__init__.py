"""Loaders for the frozen legacy code in tests/legacy/ref (see SOURCE.md).

Each loader execs the original file with stub modules standing in for the
heavy or irrelevant imports, and returns the module.  The functions used for
parity are untouched."""

import ast
import importlib
import os
import sys
import types

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref")


def _stub(name, **attrs):
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _exec(filename, modname, extra_globals=None):
    path = os.path.join(REF, filename)
    mod = types.ModuleType(modname)
    mod.__file__ = path
    if extra_globals:
        mod.__dict__.update(extra_globals)
    with open(path) as f:
        code = compile(f.read(), path, "exec")
    sys.modules[modname] = mod
    exec(code, mod.__dict__)
    return mod


_cache = {}


def legacy_models():
    """models_cartpole.py: the TransformerModel the checkpoint was trained with."""
    if "models" in _cache:
        return _cache["models"]
    class _Dummy:                                  # sklearn / xgboost baselines are never used
        def __init__(self, *a, **k): pass
    sk = _stub("sklearn")
    sk.tree = _stub("sklearn.tree", DecisionTreeRegressor=_Dummy)
    _stub("sklearn.svm", LinearSVC=_Dummy)
    _stub("sklearn.linear_model", LogisticRegression=_Dummy, Lasso=_Dummy)
    _stub("xgboost", XGBRegressor=_Dummy)
    _stub("ipdb", set_trace=lambda: None)
    _stub("pytorch_lightning")
    _stub("base_models", NeuralNetwork=_Dummy, ParallelNetworks=_Dummy)
    import transformers
    for name in ("Trainer", "TrainingArguments"):
        try:
            getattr(transformers, name)
        except Exception:
            setattr(transformers, name, _Dummy)
    _cache["models"] = _exec("models_cartpole.py", "legacy_models_cartpole")
    return _cache["models"]


def legacy_sim():
    """sim_2d_cartpole.py @95c9a3d: get_control, rk4_step, cartpole_dynamics,
    enforce_track_limits.  Registered as `sim_2d_cartpole` so that
    eval_cartpole.py finds it by name."""
    if "sim" in _cache:
        return _cache["sim"]
    pg = _stub("pygame", QUIT=0, KEYDOWN=1, K_q=2)
    pg.draw = _stub("pygame.draw"); pg.display = _stub("pygame.display")
    pg.font = _stub("pygame.font"); pg.time = _stub("pygame.time"); pg.event = _stub("pygame.event")
    pg.Rect = lambda *a, **k: None
    _stub("eval", get_model_from_run=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("use the new loader")))
    _cache["sim"] = _exec("sim_2d_cartpole.py", "sim_2d_cartpole")
    return _cache["sim"]


def legacy_eval():
    """eval_cartpole.py @95c9a3d: run_episode and the success metrics."""
    if "eval" in _cache:
        return _cache["eval"]
    legacy_sim()
    _cache["eval"] = _exec("eval_cartpole.py", "legacy_eval_cartpole")
    return _cache["eval"]


def legacy_expert():
    """workCon_cartpole_aigym.py @95c9a3d: the batched energy + LQR expert."""
    if "expert" in _cache:
        return _cache["expert"]
    _cache["expert"] = _exec("workCon_cartpole_aigym.py", "legacy_workCon_cartpole_aigym")
    return _cache["expert"]


def legacy_train_step():
    """train_step() from trainSequential_ebonye_cartpole_zerodyn.py @95c9a3d,
    the loss checkpoint 216696 was trained with (states_scale and
    control_scale are hardcoded inside it)."""
    if "train_step" in _cache:
        return _cache["train_step"]
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    path = os.path.join(REF, "trainSequential_ebonye_cartpole_zerodyn.py")
    with open(path) as f:
        tree = ast.parse(f.read(), path)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_step")
    module = ast.Module(body=[fn], type_ignores=[])
    ns = {"torch": torch, "nn": nn, "F": F, "os": os}
    exec(compile(module, path, "exec"), ns)
    _cache["train_step"] = ns["train_step"]
    return _cache["train_step"]


def legacy_sampler_ic():
    """CartPoleSampler2.sample_initial_conditions @95c9a3d (no heavy imports needed)."""
    import numpy as np
    path = os.path.join(REF, "samplers.py")
    with open(path) as f:
        tree = ast.parse(f.read(), path)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CartPoleSampler2")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "sample_initial_conditions")
    ns = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), ns)
    return ns["sample_initial_conditions"]


def legacy_incontext():
    """run_inference_on_model (+ mse, mse_controls, cartpole_dynamics, rk4_step)
    from test12ebonye_cartpole_noscale_RoPE_zerodyn.py @95c9a3d: the old
    in-context evaluation rollout.  The frozen file carries the scaling of an
    earlier run ([7, 8, 1, 1, 5] / 15) inside that function; it is replaced by
    checkpoint 216696's ([1, 2, 1, 1, 25] / 10) before compiling, otherwise the
    function is untouched."""
    if "incontext" in _cache:
        return _cache["incontext"]
    import numpy as np
    import torch
    path = os.path.join(REF, "test12ebonye_cartpole_noscale_RoPE_zerodyn.py")
    with open(path) as f:
        src = f.read()
    stale = ("states_scale = [7.0, 8.0, 1.0, 1.0, 5.0]", "control_scale = 15.0")
    assert all(t in src for t in stale), "unexpected constants in the frozen test12"
    src = src.replace(stale[0], "states_scale = [1.0, 2.0, 1.0, 1.0, 25.0]").replace(stale[1], "control_scale = 10.0")
    tree = ast.parse(src, path)
    wanted = {"mse", "mse_controls", "cartpole_dynamics", "rk4_step", "run_inference_on_model"}
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert {f.name for f in fns} == wanted
    ns = {"np": np, "torch": torch}
    exec(compile(ast.Module(body=fns, type_ignores=[]), path, "exec"), ns)
    mod = types.SimpleNamespace(**{k: ns[k] for k in wanted})
    _cache["incontext"] = mod
    return mod
