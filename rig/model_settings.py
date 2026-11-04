"""rig/model_settings.py - what the rig needs to know about a trained model.

A run's config.yaml (train.py) says how the model was trained; the rig needs
five numbers from it.  rig/export_onnx.py writes them next to the .onnx in
three forms, so every consumer reads the same values:

    ort_ctrl_config.h   the S-function (ort_ctrl.c includes it at compile time)
    model_config.m      build_ort_ctrl.m, setup_transformer.m, add_transformer.m, test_*.m
    model_config.json   make_ref.py, ort_latency.py

    output    "force": the command is cart force (N); the diagram converts it to
              volts with back-EMF and friction compensation (checkpoint 216696,
              the ideal-world retrain).
              "volts": the command is motor voltage and goes straight to the
              amplifier (models trained on the realistic rig model).
    ctrl_ts   control period, s
    context   steps of history the model is run with
    u_scale   command scale the model was trained with
    u_clip    |command| clamp inside the S-function (N or V)
"""

import json
import os

import yaml

DEFAULT = dict(output="force", ctrl_ts=0.025, context=50, u_scale=10.0, u_clip=50.0)   # checkpoint 216696


def run_dir(checkpoint):
    return checkpoint if os.path.isdir(checkpoint) else os.path.dirname(os.path.abspath(checkpoint))


def from_run(checkpoint):
    """Settings for a checkpoint file or run dir; runs without a scaling block
    (216696, written before train.py existed) get DEFAULT."""
    path = os.path.join(run_dir(checkpoint), "config.yaml")
    conf = {}
    if os.path.exists(path):
        with open(path) as f:
            conf = yaml.safe_load(f) or {}
    sc, data = conf.get("scaling"), conf.get("data") or {}
    if not sc:
        return dict(DEFAULT)
    if data.get("plant") == "rig":
        v_limit = float((data.get("rig_config") or {}).get("v_limit", sc["control_scale"]))
        return dict(output="volts", ctrl_ts=float(data["dt"]), context=int(sc["context"]),
                    u_scale=float(sc["control_scale"]), u_clip=v_limit)
    return dict(output="force", ctrl_ts=float(data.get("dt", DEFAULT["ctrl_ts"])), context=int(sc["context"]),
                u_scale=float(sc["control_scale"]), u_clip=DEFAULT["u_clip"])


def write_all(s, folder):
    """ort_ctrl_config.h, model_config.m and model_config.json into folder."""
    os.makedirs(folder, exist_ok=True)
    unit = "V" if s["output"] == "volts" else "N"
    with open(os.path.join(folder, "ort_ctrl_config.h"), "w") as f:
        f.write(f"""/* ort_ctrl_config.h - written by rig/export_onnx.py for the exported model; do not edit. */
#ifndef ORT_CTRL_CONFIG_H
#define ORT_CTRL_CONFIG_H
#define MODEL_OUTPUT_{s['output'].upper()} 1
#define MAX_CTX {s['context']}          /* context length in steps */
#define U_SCALE {s['u_scale']!r}       /* control head scale, {unit} */
#define U_CLIP {s['u_clip']!r}        /* |command| clamp, {unit} */
#define CTRL_TS {s['ctrl_ts']!r}       /* control period, s */
#endif
""")
    with open(os.path.join(folder, "model_config.m"), "w") as f:
        f.write(f"""% model_config.m - written by rig/export_onnx.py for the exported model; do not edit.
MODEL_OUTPUT = '{s['output']}';      % 'force': N, converted to volts in the diagram; 'volts': straight to the amplifier
CTRL_TS = {s['ctrl_ts']!r};          % controller period (s)
MODEL_CONTEXT = {s['context']};      % steps of history (MAX_CTX in ort_ctrl.c)
U_SCALE = {s['u_scale']!r};          % command scale the model was trained with ({unit})
U_LIMIT = {s['u_clip']!r};           % |command| clamp inside the S-function ({unit})
""")
    with open(os.path.join(folder, "model_config.json"), "w") as f:
        json.dump(s, f, indent=2)


def load(folder):
    """The settings next to an exported model (DEFAULT when there are none)."""
    path = os.path.join(folder, "model_config.json")
    if not os.path.exists(path):
        return dict(DEFAULT)
    with open(path) as f:
        return json.load(f)
