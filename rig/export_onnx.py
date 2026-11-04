"""rig/export_onnx.py - checkpoint -> cartpole_transformer.onnx, then verify it.

The rig runs the model through ONNX Runtime (ort_ctrl.c, or Simulink's ONNX
Model Predict block), so this is the one file that turns a checkpoint into
what the rig loads.  Inputs `states` (B,T,5) and `controls` (B,T,2); outputs
`control_pred` (B,T,1), `state_pred` (B,T,5), `switch_logits` (B,T,3); batch
and sequence axes dynamic, so the controller's growing window (T = 1..50)
runs without padding.

Two exporters, both checked here against torch at lengths 1..128 and batch
1..3 (worst 1.4e-5) and against the archived legacy export (worst 1.4e-5):
  torchscript (default)  opset 14 like the legacy file the rig was first run
                         with, one self-contained file, about a second.
                         transformers 5.x builds its attention mask through
                         torch.diff, which the TorchScript exporter cannot
                         translate; that helper is patched out for the export
                         (for one unpadded sequence it returns None anyway).
  dynamo                 opset 18 through torch.export, 13 s.  The example
                         batch is 2 so the batch axis is not specialised to 1,
                         and the weights stay inside the file.

    python rig/export_onnx.py [--checkpoint PATH] [--out rig/cartpole_transformer.onnx]
                              [--exporter torchscript|dynamo] [--legacy PATH]
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import model as M  # noqa: E402
from rig import model_settings  # noqa: E402

DEFAULT_CKPT = os.path.join(ROOT, "models", "44fa9c62_step216696", "checkpoint_epoch1_step216696.pt")
DEFAULT_OUT = os.path.join(ROOT, "rig", "cartpole_transformer.onnx")
LEGACY_ONNX = os.path.join(ROOT, "tests", "legacy", "ref", "cartpole_transformer_legacy.onnx")
INPUT_NAMES = ["states", "controls"]
OUTPUT_NAMES = ["control_pred", "state_pred", "switch_logits"]
EXPORTERS = ("torchscript", "dynamo")
VERIFY_LENGTHS = (1, 5, 25, 50, 128)
VERIFY_BATCHES = (1, 2, 3)
TOL = 1e-4          # float32 noise through 12 layers is ~1e-5; anything above this is a wrong graph


def example_window(batch, length, rng):
    xs = rng.standard_normal((batch, length, 5)).astype(np.float32)
    ys = np.concatenate([rng.standard_normal((batch, length, 1)).astype(np.float32),
                         rng.integers(0, 3, (batch, length, 1)).astype(np.float32)], axis=-1)
    return xs, ys


def export(model, path, exporter="torchscript"):
    """Write the ONNX file; returns the seconds the export took."""
    model = model.cpu().eval()
    rng = np.random.default_rng(0)
    t0 = time.time()
    if exporter == "torchscript":
        import transformers.masking_utils as mu
        xs, ys = (torch.from_numpy(a) for a in example_window(1, 128, rng))
        original = mu.find_packed_sequence_indices
        mu.find_packed_sequence_indices = lambda position_ids: None
        try:
            torch.onnx.export(model, (xs, ys), path, input_names=INPUT_NAMES, output_names=OUTPUT_NAMES,
                              dynamic_axes={n: {0: "batch", 1: "seq_len"} for n in INPUT_NAMES + OUTPUT_NAMES},
                              opset_version=14, do_constant_folding=True, dynamo=False)
        finally:
            mu.find_packed_sequence_indices = original
    elif exporter == "dynamo":
        from torch.export import Dim
        xs, ys = (torch.from_numpy(a) for a in example_window(2, 50, rng))
        torch.onnx.export(model, (xs, ys), path, input_names=INPUT_NAMES, output_names=OUTPUT_NAMES,
                          dynamic_shapes={"xs": {0: Dim("batch"), 1: Dim("seq_len")},
                                          "ys": {0: Dim("batch"), 1: Dim("seq_len")}},
                          opset_version=18, dynamo=True, external_data=False)
    else:
        raise ValueError(f"exporter must be one of {EXPORTERS}, got {exporter!r}")
    return time.time() - t0


def verify(model, path, legacy=None, lengths=VERIFY_LENGTHS, batches=VERIFY_BATCHES):
    """Run the file through onnxruntime next to torch (and the legacy ONNX) on
    random windows.  Returns (worst |onnx - torch|, worst |onnx - legacy| or
    nan, rows of (batch, length, d_torch, d_legacy))."""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == INPUT_NAMES, [i.name for i in sess.get_inputs()]
    old = ort.InferenceSession(legacy, providers=["CPUExecutionProvider"]) if legacy else None
    model = model.cpu().eval()
    rng = np.random.default_rng(1)
    rows = []
    for b in batches:
        for t in lengths:
            xs, ys = example_window(b, t, rng)
            feed = {"states": xs, "controls": ys}
            with torch.no_grad():
                ref = [o.numpy() for o in model(torch.from_numpy(xs), torch.from_numpy(ys))]
            new = sess.run(OUTPUT_NAMES, feed)
            assert all(a.shape == r.shape for a, r in zip(new, ref)), (b, t, [a.shape for a in new])
            d_torch = max(float(np.abs(a - r).max()) for a, r in zip(new, ref))
            d_legacy = float("nan")
            if old is not None:
                d_legacy = max(float(np.abs(a - r).max()) for a, r in zip(new, old.run(OUTPUT_NAMES, feed)))
            rows.append((b, t, d_torch, d_legacy))
    worst_torch = max(r[2] for r in rows)
    worst_legacy = max(r[3] for r in rows) if old is not None else float("nan")
    return worst_torch, worst_legacy, rows


def main(argv=None):
    p = argparse.ArgumentParser(description="export checkpoint 216696 (or another) to ONNX and verify it")
    p.add_argument("--checkpoint", default=DEFAULT_CKPT, help=".pt file or run dir (its highest-step checkpoint)")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--exporter", choices=EXPORTERS, default="torchscript")
    p.add_argument("--legacy", default=LEGACY_ONNX if os.path.exists(LEGACY_ONNX) else None,
                   help="legacy ONNX to compare against (default: the archived export, when present)")
    args = p.parse_args(argv)

    if os.path.isdir(args.checkpoint):                  # a run dir: its highest-step checkpoint
        import glob, re
        found = glob.glob(os.path.join(args.checkpoint, "checkpoint_*step*.pt"))
        args.checkpoint = max(found, key=lambda p: int(re.search(r"step(\d+)", os.path.basename(p)).group(1)))
    model = M.load_checkpoint(args.checkpoint, "cpu")
    secs = export(model, args.out, args.exporter)
    print(f"{args.exporter}: wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB) in {secs:.1f} s")
    worst_torch, worst_legacy, rows = verify(model, args.out, args.legacy)
    print(f"{'batch':>5} {'len':>4} {'max|onnx-torch|':>16} {'max|onnx-legacy|':>17}")
    for b, t, d_torch, d_legacy in rows:
        print(f"{b:>5} {t:>4} {d_torch:16.2e} {d_legacy:17.2e}")
    print(f"worst: vs torch {worst_torch:.2e}, vs legacy {worst_legacy:.2e}")
    ok = worst_torch < TOL and not worst_legacy > TOL      # nan when there is no legacy file
    print("VERIFIED" if ok else "MISMATCH: do not put this file on the rig")
    if ok:
        settings = model_settings.from_run(args.checkpoint)
        model_settings.write_all(settings, os.path.dirname(os.path.abspath(args.out)))
        print(f"model settings ({settings['output']}, {settings['ctrl_ts'] * 1000:g} ms, context {settings['context']}, "
              f"scale {settings['u_scale']:g}, clamp {settings['u_clip']:g}) -> ort_ctrl_config.h, model_config.m, "
              f"model_config.json in {os.path.dirname(os.path.abspath(args.out))}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
