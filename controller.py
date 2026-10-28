"""controller.py - reset() / step(state) -> (u, mode).

This file goes onto the rig unchanged.  It holds no configuration: the caller
passes a cfg with

    backend         a torch TransformerModel, or the path of an .onnx export
    states_scale    (5,)   divides [x, x_dot, cos th, sin th, th_dot]
    control_scale   float  divides the force before it enters the model
    max_context     int    steps of history fed to the model
    u_limit         float  |u| clamp on the command (N)
    device          str    torch device for the torch backend ("cpu", "cuda")

model.py exports the values checkpoint 216696 was trained with.  Only numpy
(and onnxruntime for an .onnx backend) is needed on the rig; torch is only
imported when a torch model is passed.

step() is one control period:
    1. append the measured state to the history
    2. window = last max_context states; the controls that followed the first
       window-1 of them; the newest state gets a zero control row (padding)
    3. one forward pass; the newest step's control head and mode logits
    4. u = clamp(control * control_scale, +-u_limit);
       mode = max(argmax(logits) - 1, 0)   (0 swing-up, 1 stabilize; the
       model's zero-dyn class is never fed back, exactly as the old get_control)
    5. [u, mode] is appended to the control history and returned

A batch of B independent loops can be run at once: reset(batch=B) and pass
state as (B, 4).  Every loop sees only its own history.  seed() preloads a
history (eval.py's in-context mode gives the model the expert's passive
prefix that way); observe() and act() are the two halves of step().
"""

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class ControllerConfig:
    backend: Any
    states_scale: Sequence[float]
    control_scale: float
    max_context: int
    u_limit: float
    device: str = "cpu"


# --------------------------------------------------------------------------
# feature encoding (numpy; the rig has no torch)
# --------------------------------------------------------------------------
def encode_states(states, states_scale):
    """(..., 4) raw [x, x_dot, theta, theta_dot] -> (..., 5) float32 model features."""
    s = np.asarray(states, dtype=np.float64)
    feats = np.stack([s[..., 0], s[..., 1], np.cos(s[..., 2]), np.sin(s[..., 2]), s[..., 3]], axis=-1)
    return feats.astype(np.float32) / np.asarray(states_scale, dtype=np.float32)


def encode_controls(controls, control_scale):
    """(..., 2) raw [u (N), mode (-1/0/1)] -> (..., 2) float32 [u/scale, mode + 1]."""
    c = np.asarray(controls, dtype=np.float32).reshape(controls.shape if hasattr(controls, "shape") else (-1, 2))
    out = c / np.asarray([control_scale, 1.0], dtype=np.float32)
    out[..., 1] += 1.0
    return out


# --------------------------------------------------------------------------
# backends: (xs (B,T,5) float32, ys (B,T,2) float32) -> three float32 arrays
# --------------------------------------------------------------------------
class TorchBackend:
    def __init__(self, model, device="cpu"):
        import torch
        self.torch = torch
        self.model = model.to(device).eval()
        self.device = device

    def __call__(self, xs, ys):
        torch = self.torch
        with torch.no_grad():
            u, s, logits = self.model(torch.as_tensor(xs, device=self.device),
                                      torch.as_tensor(ys, device=self.device))
        return u.cpu().numpy(), s.cpu().numpy(), logits.cpu().numpy()


class OnnxBackend:
    def __init__(self, path, providers=("CPUExecutionProvider",), intra_op_threads=0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if intra_op_threads:
            so.intra_op_num_threads = int(intra_op_threads)
        self.session = ort.InferenceSession(str(path), so, providers=list(providers))
        names = [i.name for i in self.session.get_inputs()]
        assert names == ["states", "controls"], names
        self.out_names = ["control_pred", "state_pred", "switch_logits"]

    def __call__(self, xs, ys):
        outs = self.session.run(self.out_names,
                                {"states": np.ascontiguousarray(xs, dtype=np.float32),
                                 "controls": np.ascontiguousarray(ys, dtype=np.float32)})
        return tuple(np.asarray(o, dtype=np.float32) for o in outs)


def make_backend(backend, device="cpu"):
    if isinstance(backend, (TorchBackend, OnnxBackend)) or callable(backend) and not hasattr(backend, "parameters"):
        return backend
    if isinstance(backend, (str, bytes)) or hasattr(backend, "__fspath__"):
        return OnnxBackend(backend)
    return TorchBackend(backend, device)


# --------------------------------------------------------------------------
# the controller
# --------------------------------------------------------------------------
class Controller:
    def __init__(self, cfg):
        self.backend = make_backend(cfg.backend, getattr(cfg, "device", "cpu"))
        self.states_scale = np.asarray(cfg.states_scale, dtype=np.float32)
        self.control_scale = float(cfg.control_scale)
        self.max_context = int(cfg.max_context)
        self.u_limit = float(cfg.u_limit)
        self.reset()

    def reset(self, batch=1):
        self.batch = int(batch)
        self.state_history = []     # list of (B, 4) float64
        self.control_history = []   # list of (B, 2) float64: [u (N), mode]

    # -- the window the model sees ------------------------------------------
    def context(self):
        """(xs (B,T,5), ys (B,T,2)) float32 for the current history, T <= max_context.
        The newest state carries a zero control row."""
        states = np.stack(self.state_history[-self.max_context:], axis=1)          # (B,T,4)
        n_ctrl = states.shape[1] - 1
        xs = encode_states(states, self.states_scale)
        ys = np.zeros((self.batch, states.shape[1], 2), dtype=np.float32)
        if n_ctrl > 0:
            ctrls = np.stack(self.control_history[-n_ctrl:], axis=1)                # (B,n_ctrl,2)
            ys[:, :n_ctrl] = encode_controls(ctrls, self.control_scale)
        return xs, ys

    def infer(self, xs, ys):
        """Raw model call on an encoded window -> (u (B,), mode (B,)), unclamped."""
        u_pred, _, logits = self.backend(xs, ys)
        u = u_pred[:, -1, 0].astype(np.float64) * self.control_scale
        mode = np.maximum(np.argmax(logits[:, -1, :], axis=-1) - 1, 0)
        return u, mode

    def observe(self, state):
        """Append a measured state (4,) or (B,4) to the history."""
        self.state_history.append(np.asarray(state, dtype=np.float64).reshape(self.batch, 4))

    def act(self):
        """Command for the newest state in the history -> (u, mode); scalars
        for a single loop.  The command is appended to the control history."""
        xs, ys = self.context()
        u, mode = self.infer(xs, ys)
        u = np.clip(u, -self.u_limit, self.u_limit)
        self.control_history.append(np.stack([u, mode.astype(np.float64)], axis=-1))
        if self.batch == 1:
            return float(u[0]), int(mode[0])
        return u, mode

    def step(self, state):
        """One control period: observe(state), then act()."""
        self.observe(state)
        return self.act()

    def seed(self, states, controls):
        """Preload a history: states (T,4) or (B,T,4) and the raw controls
        [u (N), mode (-1/0/1)] taken at the first T-1 of them, (T-1,2) or
        (B,T-1,2).  A passive prefix is mode -1.  The newest state has no
        control yet, so the next call is act()."""
        states = np.asarray(states, dtype=np.float64)
        controls = np.asarray(controls, dtype=np.float64)
        if states.ndim == 2:
            states = states[None]
            controls = controls.reshape(1, -1, 2)
        batch, T = states.shape[:2]
        if controls.shape != (batch, T - 1, 2):
            raise ValueError(f"controls {controls.shape} must be ({batch}, {T - 1}, 2)")
        self.batch = batch
        self.state_history = [states[:, t] for t in range(T)]
        self.control_history = [controls[:, t] for t in range(T - 1)]

    # -- logs ----------------------------------------------------------------
    def states(self):
        return np.stack(self.state_history, axis=1) if self.state_history else np.zeros((self.batch, 0, 4))

    def controls(self):
        return np.stack(self.control_history, axis=1) if self.control_history else np.zeros((self.batch, 0, 2))
