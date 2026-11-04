"""rig/ort_ctrl.c (the S-function controller) must reproduce controller.Controller.

Exports the ONNX with rig/export_onnx.py into a temp dir, compiles ort_ctrl.c
with gcc against the downloaded ONNX Runtime, loads it through ctypes and
replays the ref.csv state sequence of rig/make_ref.py through it, step by
step, next to the Python controller with the ONNX backend and with the torch
backend.  Also checks the MATLAB Function bodies of rig/native_onnx_block by
transliteration, and pins the constants of the C and MATLAB sources (which
cannot run here) to the Python contract.  Skips cleanly when gcc or the
runtime is missing.  CPU only."""
import ctypes
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

import controller as C
import model as M
import plant

pytest.importorskip("onnxruntime")
from rig import export_onnx, make_ref, ort_latency  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORT_DIR = os.environ.get(
    "ORT_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rig", "third_party", "onnxruntime-linux-x64-1.31.1"))
U_TOL = 1e-3        # N, the spec's bound for C vs Python
FULL = M.CONTEXT    # the native block's buffers hold controller.py's window from this step on


def _cfg(backend):
    return C.ControllerConfig(backend=backend, states_scale=M.STATES_SCALE, control_scale=M.CONTROL_SCALE,
                              max_context=M.CONTEXT, u_limit=make_ref.U_LIMIT)


@pytest.fixture(scope="module")
def rig_dir(tmp_path_factory, model216696):
    """A folder laid out like the rig's: the exported ONNX and ref.csv."""
    d = tmp_path_factory.mktemp("rig")
    export_onnx.export(model216696, str(d / "cartpole_transformer.onnx"))
    states, controls = make_ref.rollout(str(d / "cartpole_transformer.onnx"))
    make_ref.write_ref(str(d / "ref.csv"), states, controls)
    back = make_ref.read_ref(str(d / "ref.csv"))
    assert np.array_equal(back[0], states) and np.array_equal(back[1], controls[:, 0])   # %.17g round-trips
    return d


@pytest.fixture(scope="module")
def ref(rig_dir):
    return make_ref.read_ref(str(rig_dir / "ref.csv"))


@pytest.fixture(scope="module")
def sfun(rig_dir):
    """rig/ort_ctrl.c compiled, loaded through ctypes and started on rig_dir."""
    if shutil.which("gcc") is None:
        pytest.skip("gcc not available")
    if not (os.path.isdir(os.path.join(ORT_DIR, "include")) and os.path.isdir(os.path.join(ORT_DIR, "lib"))):
        pytest.skip(f"ONNX Runtime not found at {ORT_DIR} (set ORT_DIR to an extracted linux-x64 release)")
    so = rig_dir / "libortctrl.so"
    subprocess.run(["gcc", "-O2", "-Wall", "-fPIC", "-shared", "-I", os.path.join(ORT_DIR, "include"),
                    os.path.join(ROOT, "rig", "ort_ctrl.c"), "-o", str(so), "-ldl", "-lm"], check=True)
    os.symlink(os.path.join(ORT_DIR, "lib", "libonnxruntime.so"), rig_dir / "libonnxruntime.so")
    lib = ctypes.CDLL(str(so))
    lib.ort_ctrl_start.argtypes = [ctypes.c_char_p, ctypes.c_double, ctypes.c_double]
    lib.ort_ctrl_step.argtypes = [ctypes.c_double] * 5 + [ctypes.POINTER(ctypes.c_double)] * 3
    lib.ort_ctrl_term.argtypes = []
    lib.ort_ctrl_start(str(rig_dir).encode(), 0.0, 0.0)
    status = _c_steps(lib, np.zeros((1, 4)), enable=0.0)[0, 2]   # a disarmed step surfaces start errors
    assert status == 0.0, f"ort_ctrl_start failed, status {status}: see {rig_dir}/ort_ctrl.log"
    yield lib
    lib.ort_ctrl_term()


def _c_steps(lib, states, enable=1.0):
    """ort_ctrl_step on each state -> (n, 3) array of (u, mode, status)."""
    u, mode, status = (ctypes.c_double() for _ in range(3))
    out = []
    for s in np.asarray(states, dtype=np.float64).reshape(-1, 4):
        lib.ort_ctrl_step(s[0], s[1], s[2], s[3], enable, u, mode, status)
        out.append((u.value, mode.value, status.value))
    return np.array(out)


@pytest.fixture(scope="module")
def c_run(sfun, ref):
    """The reference states through the S-function, armed from the first row."""
    states = ref[0]
    return _c_steps(sfun, states)


def test_export_matches_torch_and_legacy(model216696, rig_dir, legacy_onnx_path):
    worst_torch, worst_legacy, rows = export_onnx.verify(model216696, str(rig_dir / "cartpole_transformer.onnx"),
                                                         legacy_onnx_path)
    print(f"\nexport: max|onnx-torch| {worst_torch:.2e}, max|onnx-legacy| {worst_legacy:.2e} "
          f"over {len(rows)} (batch, length) pairs")
    assert worst_torch < export_onnx.TOL and worst_legacy < export_onnx.TOL


def test_reference_covers_both_modes(ref):
    states, u, mode = ref
    assert states.shape == (make_ref.STEPS, 4)
    assert np.all(np.abs(u) <= make_ref.U_LIMIT) and set(np.unique(mode)) == {0.0, 1.0}
    assert np.abs(states[:, 0]).max() < 0.407          # stays on the track


def test_sfunction_matches_onnx_controller(ref, c_run):
    states, u_ref, mode_ref = ref
    du = np.abs(c_run[:, 0] - u_ref)
    mismatches = int((c_run[:, 1] != mode_ref).sum())
    print(f"\nC vs Python (ONNX): max|du| {du.max():.2e} N, mode mismatches {mismatches}, "
          f"status {c_run[0, 2]:.0f}..{c_run[-1, 2]:.0f}")
    assert du.max() < U_TOL
    assert mismatches == 0
    assert np.array_equal(c_run[:, 2], np.minimum(np.arange(1, len(states) + 1), M.CONTEXT))


def test_sfunction_matches_torch_controller(ref, c_run, model216696):
    """The same states into the torch-backed controller, each feeding back its own u."""
    ctrl = C.Controller(_cfg(model216696))
    res = np.array([ctrl.step(s) for s in ref[0]])
    du = np.abs(c_run[:, 0] - res[:, 0])
    mismatches = int((c_run[:, 1] != res[:, 1]).sum())
    print(f"\nC vs Python (torch): max|du| {du.max():.2e} N, mode mismatches {mismatches}")
    assert du.max() < U_TOL
    assert mismatches == 0


def test_disarm_clears_history(sfun, ref, c_run):
    states = ref[0]
    off = _c_steps(sfun, states[:3], enable=0.0)
    assert np.all(off == 0.0)                               # u, mode, status all 0 while disarmed
    again = _c_steps(sfun, states[:2])
    assert list(again[:, 2]) == [1.0, 2.0]                  # the window restarts
    assert np.allclose(again[:, 0], c_run[:2, 0], atol=1e-6)   # and the first steps repeat


def _native_block_run(onnx_path, states, u_prev, mode_prev):
    """rig/native_onnx_block transliterated: feature -> buffers -> ONNX Model Predict -> decode.
    u_prev/mode_prev[k] is what the Unit Delay would hand step k (the step k-1 controls)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    B = np.zeros((FULL, 5), np.float32)
    Cb = np.zeros((FULL, 2), np.float32)
    windows, outs = [], []
    for k, s in enumerate(states):
        f = np.array([np.float32(s[0]), np.float32(s[1]) / np.float32(2), np.float32(np.cos(s[2])),
                      np.float32(np.sin(s[2])), np.float32(s[3]) / np.float32(25)], np.float32)
        B = np.vstack([B[1:], f])
        if k > 0:
            row = np.array([np.float32(u_prev[k]) / np.float32(10), np.float32(mode_prev[k]) + np.float32(1)])
            Cb = np.vstack([Cb[1:-1], row, np.zeros((1, 2), np.float32)])
        cp, sl = sess.run(["control_pred", "switch_logits"], {"states": B[None], "controls": Cb[None]})
        u = min(max(float(cp[0, -1, 0]) * 10, -50.0), 50.0)
        mode = max(int(np.argmax(sl[0, -1, :])) - 1, 0)      # MATLAB: max index - 2
        windows.append((B.copy(), Cb.copy()))
        outs.append((u, mode))
    return windows, np.array(outs)


def test_native_block_bodies_match_after_fill(rig_dir, ref):
    """With the reference controls fed to the control buffer (as the Unit Delay would), the
    native block's window must equal controller.context() bit for bit once the buffers are
    full, and its decode must return the reference u and mode from then on."""
    states, u_ref, mode_ref = ref
    u_prev = np.concatenate([[0.0], u_ref[:-1]])
    mode_prev = np.concatenate([[0.0], mode_ref[:-1]])
    windows, outs = _native_block_run(str(rig_dir / "cartpole_transformer.onnx"), states, u_prev, mode_prev)
    ctrl = C.Controller(_cfg(str(rig_dir / "cartpole_transformer.onnx")))
    for k in range(FULL - 1, len(states)):
        ctrl.state_history = [s[None] for s in states[:k + 1]]
        ctrl.control_history = [np.array([[u, m]]) for u, m in zip(u_ref[:k], mode_ref[:k])]
        xs, ys = ctrl.context()
        assert np.array_equal(xs[0], windows[k][0]) and np.array_equal(ys[0], windows[k][1]), k
    du = np.abs(outs[:, 0] - u_ref)
    print(f"\nnative block vs controller.py: first {FULL - 1} steps max|du| {du[:FULL - 1].max():.2f} N "
          f"({int((outs[:FULL - 1, 1] != mode_ref[:FULL - 1]).sum())} mode mismatches); "
          f"from step {FULL} max|du| {du[FULL - 1:].max():.2e} N")
    assert du[FULL - 1:].max() < U_TOL
    assert np.array_equal(outs[FULL - 1:, 1], mode_ref[FULL - 1:])


def test_latency_script_runs(rig_dir):
    assert ort_latency.STATES_SCALE == M.STATES_SCALE and ort_latency.CONTROL_SCALE == M.CONTROL_SCALE
    (n, thr, spin, p50, p99, mx), = ort_latency.measure(str(rig_dir / "cartpole_transformer.onnx"),
                                                         str(rig_dir / "ref.csv"), contexts=(50,),
                                                         threads=(0,), spins=(0,), trials=3)
    assert n == 50 and 0 < p50 <= p99 <= mx


def _matlab_assignments(name):
    """{NAME: rhs} for the first 'NAME = expr;' line of each name in a rig/*.m
    script, comments stripped (later ones sit in branches, e.g. the volts
    model's V_LIMIT in setup_transformer.m)."""
    out = {}
    with open(os.path.join(ROOT, "rig", name)) as f:
        for line in f:
            m = re.match(r"([A-Za-z_]\w*)\s*=\s*(.+?);\s*$", line.split("%", 1)[0].strip())
            if m:
                out.setdefault(m.group(1), m.group(2))
    return out


def test_rig_sources_agree_with_the_contract():
    """ort_ctrl.c's constants and the MATLAB scripts' numbers against model.py, plant.py and
    make_ref.py: the MATLAB side cannot run on this machine, so at least its numbers are pinned."""
    with open(os.path.join(ROOT, "rig", "ort_ctrl.c")) as f:
        c = f.read()
    assert '#include "ort_ctrl_config.h"' in c and not re.search(r"#define\s+(MAX_CTX|U_SCALE|U_CLIP)\b", c)
    with open(os.path.join(ROOT, "rig", "ort_ctrl_config.h")) as f:       # the committed default: 216696
        defs = dict(re.findall(r"#define\s+(\w+)\s+([\d.]+)", f.read()))
    assert float(defs["MAX_CTX"]) == M.CONTEXT and float(defs["U_SCALE"]) == M.CONTROL_SCALE
    assert float(defs["U_CLIP"]) == make_ref.U_LIMIT and float(defs["CTRL_TS"]) == plant.DT
    mc = _matlab_assignments("model_config.m")
    assert mc["MODEL_OUTPUT"] == "'force'" and float(mc["CTRL_TS"]) == plant.DT and float(mc["U_LIMIT"]) == make_ref.U_LIMIT
    scale = re.search(r"S_SCALE\[NS\] = \{([^}]*)\}", c).group(1)
    assert tuple(float(v.strip().rstrip("f")) for v in scale.split(",")) == M.STATES_SCALE

    quanser = dict(Rm=plant.RM, r_mp=plant.R_MP, eta_g=plant.ETA_G, Kg=plant.KG, eta_m=plant.ETA_M,
                   Kt=plant.KT, Km=plant.KM, Beq=plant.BEQ, VMAX_AMP=plant.V_MAX_AMP, VMAX_DAC=plant.V_MAX_DAC,
                   K_AMP=1.0)
    setup = _matlab_assignments("setup_transformer.m")
    assert "CTRL_TS" not in setup and "U_LIMIT" not in setup         # both come from model_config.m
    assert eval(setup["F_TO_V"], {}, quanser) == pytest.approx(1 / plant.FORCE_PER_VOLT)
    assert eval(setup["KV_COMP"], dict(quanser, F_TO_V=1 / plant.FORCE_PER_VOLT), quanser) == \
        pytest.approx((plant.KV_BEMF + plant.BEQ) / plant.FORCE_PER_VOLT)          # back-EMF + friction
    assert eval(setup["V_LIMIT"], {}, quanser) == plant.V_CEILING
    assert setup["ARM"] == "0" and setup["ALPHA_LIM_ENABLE"] == "0"

    with open(os.path.join(ROOT, "rig", "build_ort_ctrl.m")) as f:
        build = f.read()
    assert re.search(r"SampleTime\s*=\s*\[CTRL_TS 0\]", build) and "model_config;" in build
    for name in ("test_ort_ctrl.m", "test_rate_lag.m", "setup_transformer.m"):
        with open(os.path.join(ROOT, "rig", name)) as f:
            assert "model_config;" in f.read(), name
    lag = _matlab_assignments("test_rate_lag.m")
    wiring = _matlab_assignments("add_transformer.m")
    assert lag["BASE_TS"] == wiring["BASE_TS"]
    for ts in (0.025, 0.075):                                        # both periods are whole multiples of the base step
        assert ts / float(lag["BASE_TS"]) == pytest.approx(round(ts / float(lag["BASE_TS"])))
    with open(os.path.join(ROOT, "rig", "add_transformer.m")) as f:
        wiring_src = f.read()
    assert "'Deterministic', 'off'" in wiring_src and "'Deterministic', 'on'" in wiring_src   # force / volts

    native = os.path.join(ROOT, "rig", "native_onnx_block")
    with open(os.path.join(native, "decode_fcn.m")) as f:
        decode = f.read()
    assert f"* {M.CONTROL_SCALE:g}" in decode and f"-{make_ref.U_LIMIT:g}), {make_ref.U_LIMIT:g})" in decode
    with open(os.path.join(native, "feature_fcn.m")) as f:
        feature = f.read()
    assert f"/ single({M.STATES_SCALE[1]:g})" in feature and f"/ single({M.STATES_SCALE[4]:g})" in feature



# ---- a model trained on the realistic rig model: volts, 75 ms, context 25 ----------
def test_volts_model_sfunction_parity(tmp_path):
    """A tiny model trained on rig data, exported with its settings, run through
    ort_ctrl.c compiled with its ort_ctrl_config.h, against controller.py on the
    same sensor readings.  This is the rig path for the new models."""
    if shutil.which("gcc") is None or not os.path.isdir(os.path.join(ORT_DIR, "include")):
        pytest.skip("gcc or ONNX Runtime missing")
    import expert
    import train
    from rig import model_settings
    data, run, rig_dir = tmp_path / "data", tmp_path / "run", tmp_path / "rig"
    expert.main(["--expert", "rig", "--out", str(data), "--smoke", "--device", "cpu"])
    train.main(["--data", str(data), "--out", str(run), "--device", "cpu", "--workers", "0", "--batch", "4",
                "--max-steps", "2", "--n-layer", "2", "--n-embd", "64", "--n-head", "4"])
    ck = next(p for p in run.iterdir() if p.name.startswith("checkpoint_"))
    rig_dir.mkdir()
    onnx = rig_dir / "cartpole_transformer.onnx"
    assert export_onnx.main(["--checkpoint", str(ck), "--out", str(onnx), "--legacy", ""]) == 0
    settings = model_settings.load(str(rig_dir))
    assert settings == dict(output="volts", ctrl_ts=0.075, context=25, u_scale=5.0, u_clip=5.0)
    with open(rig_dir / "ort_ctrl_config.h") as f:
        assert "MODEL_OUTPUT_VOLTS" in f.read()
    # the rig folder holds the sources next to the model's header, as on the rig PC
    for name in ("ort_ctrl.c", "ort_ctrl.h"):
        shutil.copy(os.path.join(ROOT, "rig", name), rig_dir / name)
    states, controls = make_ref.rollout(str(onnx), 120, settings=settings)
    so = rig_dir / "libortctrl.so"
    subprocess.run(["gcc", "-O2", "-Wall", "-fPIC", "-shared", "-I", str(rig_dir), "-I", os.path.join(ORT_DIR, "include"),
                    str(rig_dir / "ort_ctrl.c"), "-o", str(so), "-ldl", "-lm"], check=True)
    os.symlink(os.path.join(ORT_DIR, "lib", "libonnxruntime.so"), rig_dir / "libonnxruntime.so")
    lib = ctypes.CDLL(str(so))
    lib.ort_ctrl_start.argtypes = [ctypes.c_char_p, ctypes.c_double, ctypes.c_double]
    lib.ort_ctrl_step.argtypes = [ctypes.c_double] * 5 + [ctypes.POINTER(ctypes.c_double)] * 3
    lib.ort_ctrl_start(str(rig_dir).encode(), 0.0, 0.0)
    try:
        out = _c_steps(lib, states)
    finally:
        lib.ort_ctrl_term()
    du = np.abs(out[:, 0] - controls[:, 0])
    print(f"\nvolts model, C vs Python (ONNX): max|du| {du.max():.2e} V, peak |V| {np.abs(controls[:, 0]).max():.2f}")
    assert du.max() < U_TOL and np.array_equal(out[:, 1], controls[:, 1])
    assert np.array_equal(out[:, 2], np.minimum(np.arange(1, len(states) + 1), 25))   # window capped at 25
    assert np.abs(out[:, 0]).max() <= 5.0 + 1e-9
