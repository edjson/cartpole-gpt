"""model.py - the GPT controller.  TransformerModel only.

Do not change the architecture, the token layout, the RoPE variant or the
I/O scaling: checkpoint 216696 (models/44fa9c62_step216696) and the ONNX /
S-function path on the rig depend on all of them.

Input   xs  (B, T, 5)   scaled state features   [x, x_dot, cos th, sin th, th_dot] / STATES_SCALE
        ys  (B, T, 2)   scaled control history  [u / CONTROL_SCALE, mode + 1]
                        T-1 rows are accepted too: the newest state has no
                        control yet and a zero row is appended for it.
Output  control_pred (B, T, 1)   scaled force for each state in the window
        state_pred   (B, T, 5)   predicted next scaled state
        switch_logits(B, T, 3)   mode logits: 0 zero-dyn, 1 swing-up, 2 stabilize

Each step of the window becomes four tokens [state, distance-to-goal, mode,
control]; the heads read the state token of every step.  Rotary position
embeddings are applied to the interleaved token stream and the GPT-2 backbone
adds its own learned absolute positions on top.
"""

import os

import torch
import torch.nn as nn
import yaml
from transformers import GPT2Config, GPT2Model

# ---- checkpoint contract: the scaling done outside the model -------------
STATES_SCALE = (1.0, 2.0, 1.0, 1.0, 25.0)   # x, x_dot, cos(theta), sin(theta), theta_dot
CONTROL_SCALE = 10.0                        # newtons -> model units
CONTEXT = 50                                # steps of history the model is run with
N_DIMS = 5
MODE_NAMES = ("zero_dyn", "swing_up", "stabilize")   # switch-head class index
GOAL_STATE = (0.0, 0.0, 1.0, 0.0, 0.0)      # upright, at rest, scaled units

DEFAULT_ARCH = dict(n_dims=N_DIMS, n_positions=1024, n_embd=256, n_layer=12, n_head=8)


class TransformerModel(nn.Module):
    def __init__(self, n_dims=5, n_positions=1024, n_embd=256, n_layer=12, n_head=8):
        super().__init__()
        configuration = GPT2Config(
            n_positions=3 * n_positions,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            use_cache=False,
        )
        self.name = f"gpt2_embd={n_embd}_layer={n_layer}_head={n_head}"
        self.n_dims = n_dims
        self.n_embd = n_embd

        # attribute names are part of the checkpoint; keep them.
        self.state_embedding = nn.Linear(n_dims, n_embd)
        self.control_embedding = nn.Linear(1, n_embd)
        self.switch_embedding = nn.Embedding(3, n_embd)
        self.distance_embedding = nn.Linear(1, n_embd)
        self.embed_ln = nn.LayerNorm(n_embd, eps=1e-5)
        self._backbone = GPT2Model(configuration)
        self._state_head = nn.Linear(n_embd, n_dims)
        self.switch_head = nn.Linear(n_embd, 3)
        self._control_head = nn.Linear(n_embd, 1)

    # -- rotary embedding over the interleaved token stream -----------------
    @staticmethod
    def _rope_tables(seq_len, n_embd, device, dtype=torch.float32):
        inv_freq = 1.0 / (10000 ** (torch.arange(0, n_embd, 2, device=device).float() / n_embd))
        t = torch.arange(seq_len, device=device).type_as(inv_freq)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        return freqs.cos().to(dtype), freqs.sin().to(dtype)

    @staticmethod
    def _apply_rope(x, cos, sin):
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, xs, ys):
        """xs (B,T,5) or (T,5); ys (B,T,2), (B,T-1,2) or the unbatched versions."""
        squeeze = xs.dim() == 2
        if squeeze:
            xs = xs.unsqueeze(0)
            ys = ys.unsqueeze(0)
        if xs.shape[1] == ys.shape[1] + 1:
            padding = torch.zeros((ys.shape[0], 1, 2), dtype=ys.dtype, device=xs.device)
            ys = torch.cat((ys, padding), dim=1)

        states_embed = self.state_embedding(xs)
        controls_embed = self.control_embedding(ys[..., 0].unsqueeze(-1))
        switch_embed = self.switch_embedding(ys[..., 1].long())
        goal_state = torch.tensor(GOAL_STATE, dtype=xs.dtype, device=xs.device)
        distance = torch.norm(xs - goal_state, dim=-1, keepdim=True)
        distance_embed = self.distance_embedding(distance)

        stacked = torch.stack((states_embed, distance_embed, switch_embed, controls_embed), dim=2)
        zs = stacked.view(xs.shape[0], 4 * xs.shape[1], -1)

        cos, sin = self._rope_tables(zs.shape[1], zs.shape[2], zs.device, zs.dtype)
        zs = self._apply_rope(zs, cos, sin)
        zs = self.embed_ln(zs)

        output = self._backbone(inputs_embeds=zs).last_hidden_state
        state_tokens = output[:, ::4, :]
        control_prediction = self._control_head(state_tokens)
        switch_logits = self.switch_head(state_tokens)
        state_prediction = self._state_head(state_tokens)
        if squeeze:
            return control_prediction[0], state_prediction[0], switch_logits[0]
        return control_prediction, state_prediction, switch_logits


def build_model(arch=None):
    """arch: dict or object with n_dims, n_positions, n_embd, n_layer, n_head."""
    kw = dict(DEFAULT_ARCH)
    if arch is not None:
        for k in kw:
            v = arch.get(k) if isinstance(arch, dict) else getattr(arch, k, None)
            if v is not None:
                kw[k] = int(v)
    return TransformerModel(**kw)


def arch_from_config(config_path):
    """The model block of a run's config.yaml (the trainer writes one)."""
    with open(config_path) as f:
        conf = yaml.safe_load(f)
    return conf.get("model", conf)


def load_checkpoint(path, device="cpu", arch=None):
    """Build the model and load a trainer checkpoint (or a bare state dict).

    Reads the architecture from config.yaml next to the checkpoint when
    `arch` is not given.  Strips the DistributedDataParallel "module." prefix.
    Returns the model in eval mode on `device`."""
    if arch is None:
        cfg = os.path.join(os.path.dirname(os.path.abspath(path)), "config.yaml")
        if os.path.exists(cfg):
            arch = arch_from_config(cfg)
    model = build_model(arch)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
