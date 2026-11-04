"""rig/ort_latency.py - does a forward pass fit in the control period on THIS machine?

p50 / p99 / max of ONNX Runtime CPU inference at contexts 25 and 50 (the
controller runs 50), on real windows from ref.csv, for the thread / spin
settings ORT_THREADS and ORT_SPIN take in setup_transformer.m.  Run it on the
rig PC before the first hardware run; the dev-box numbers in README.md are
only an example.  Spinning keeps the worker threads hot between steps at the
price of CPU, which is why the S-function defaults to ORT_SPIN = 1.

    python rig/ort_latency.py [--onnx cartpole_transformer.onnx] [--ref ref.csv]
                              [--contexts 25 50] [--threads 0 4] [--trials 200]
"""

import argparse
import os
import sys
import time

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import controller  # noqa: E402

STATES_SCALE = (1.0, 2.0, 1.0, 1.0, 25.0)   # model.py's constant, repeated so the rig PC
                                            # needs only numpy and onnxruntime (no torch)


def settings_for(onnx_path):
    """Period (ms) and command scale from the model_config.json export_onnx.py
    wrote next to the .onnx (checkpoint 216696's 25 ms / 10 N without one)."""
    import json
    path = os.path.join(os.path.dirname(os.path.abspath(onnx_path)), "model_config.json")
    s = json.load(open(path)) if os.path.exists(path) else dict(ctrl_ts=0.025, u_scale=10.0, context=50)
    return 1000.0 * s["ctrl_ts"], s["u_scale"], s["context"]


PERIOD_MS, CONTROL_SCALE = 25.0, 10.0       # replaced from model_config.json in main()
HERE = os.path.dirname(os.path.abspath(__file__))


def window(ref_csv, n):
    """The last n rows of ref.csv encoded as controller.context() would."""
    ref = np.loadtxt(ref_csv, delimiter=",", skiprows=1)
    xs = controller.encode_states(ref[-n:, 1:5], STATES_SCALE)[None]
    ys = np.zeros((1, n, 2), np.float32)
    ys[0, :n - 1] = controller.encode_controls(ref[-n:-1, 5:7], CONTROL_SCALE)
    return xs, ys


def bench(path, xs, ys, threads, spin, trials):
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    feed = {"states": xs, "controls": ys}
    for _ in range(20):
        sess.run(None, feed)
    t = np.empty(trials)
    for i in range(trials):
        t0 = time.perf_counter()
        sess.run(None, feed)
        t[i] = (time.perf_counter() - t0) * 1e3
    return float(np.median(t)), float(np.percentile(t, 99)), float(t.max())


def measure(path, ref_csv, contexts=(25, 50), threads=(0,), spins=(0, 1), trials=200):
    """rows of (context, threads, spin, p50 ms, p99 ms, max ms)."""
    rows = []
    for n in contexts:
        xs, ys = window(ref_csv, n)
        for thr in threads:
            for spin in spins:
                rows.append((n, thr, spin) + bench(path, xs, ys, thr, spin, trials))
    return rows


def main(argv=None):
    global PERIOD_MS, CONTROL_SCALE
    p = argparse.ArgumentParser(description="ONNX Runtime latency against the model's control period")
    p.add_argument("--onnx", default=os.path.join(HERE, "cartpole_transformer.onnx"))
    p.add_argument("--ref", default=os.path.join(HERE, "ref.csv"))
    p.add_argument("--contexts", type=int, nargs="+", default=None, help="default: the model's context and twice it")
    p.add_argument("--threads", type=int, nargs="+", default=[0], help="intra-op threads, 0 = runtime default")
    p.add_argument("--trials", type=int, default=200)
    args = p.parse_args(argv)
    PERIOD_MS, CONTROL_SCALE, context = settings_for(args.onnx)
    args.contexts = args.contexts or [context, 2 * context]
    print(f"control period {PERIOD_MS:.0f} ms, {args.onnx}\n")
    print(f"{'ctx':>4} {'thr':>4} {'spin':>5} {'p50':>7} {'p99':>7} {'max':>7}   verdict")
    for n, thr, spin, p50, p99, mx in measure(args.onnx, args.ref, args.contexts, args.threads, trials=args.trials):
        head = PERIOD_MS - p99
        verdict = f"p99 leaves {head:.0f} ms of the period" if head > 0 else f"p99 OVER budget by {-head:.0f} ms"
        print(f"{n:>4} {thr:>4} {spin:>5} {p50:7.1f} {p99:7.1f} {mx:7.1f}   {verdict}")
    print(f"\nThe controller runs context {context}.  If its p99 does not leave a few ms, try more threads"
          " and spinning first; a shorter MAX_CTX in ort_ctrl.c is a change to the controller"
          " that eval.py has to validate in simulation before it goes on the rig.")


if __name__ == "__main__":
    main()
