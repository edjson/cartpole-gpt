"""train.py - imitation training of the GPT controller on expert data.

Port of trainSequential_ebonye_cartpole_zerodyn.py @95c9a3d, the script that
trained checkpoint 216696, cut down to what the math needs: the loss
(`compute_loss`), the upright filter, the random window sampler, AdamW with
the warmup-cosine schedule, gradient clipping and the checkpoint format.
tests/test_train.py checks each piece against the frozen legacy code.

Data    a dataset dir with one file per chunk: `batch_*.npz` written by
        expert.py or the legacy `batch_*.pkl`.  Both hold xs (N,T,4) raw
        states [x, x_dot, theta, theta_dot] and ys (N,T-1,2) = [force N,
        mode -1/0/1].  --data may also name one such file.
Model   model.TransformerModel.  The trainer applies model.STATES_SCALE and
        model.CONTROL_SCALE itself, exactly as the legacy train_step did.
Output  --out DIR: config.yaml (with the model: block model.load_checkpoint
        reads), state.pt (the latest state) and checkpoint_epoch{e}_step{s}.pt
        in the legacy dict format (model_state_dict, optimizer_state_dict,
        train_step, lr_scheduler_state_dict, epoch, loss).

One GPU by default.  `torchrun --nproc_per_node=N train.py ...` trains with
DistributedDataParallel over NCCL; --batch is the global batch and is split
across the ranks (the legacy run used 64 across its GPUs).  --wandb logs the
losses, grad norm and lr from rank 0 (project, entity and run name come from
the WANDB_* environment variables).
"""

import argparse
import functools
import json
import os
import pickle
import random
import re
import shutil
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import get_scheduler

import model as M

# ---- the legacy recipe ------------------------------------------------------
LOSS_WEIGHTS = dict(control=1.0, state=5.0, switch=1.0)
WEIGHT_DECAY = 1e-4
WARMUP_FRACTION = 0.01
GRAD_CLIP = 1.0
DENSE_SAVES_UNTIL = 5000          # --save-every applies below this step, --keep-every from it on
UPRIGHT_STEPS = 40                # the filter looks at the last 40 states of a trajectory
UPRIGHT_COS, UPRIGHT_SIN, UPRIGHT_THETA_DOT = 0.9, 0.5, 1.0
PREFIX_WINDOW_PROB = 0.5          # chance that a window starts inside the passive prefix

log = functools.partial(print, flush=True)


# ---- data -------------------------------------------------------------------
def chunk_files(data):
    """The chunk files of a dataset: `data` is a dir of batch_*.npz / batch_*.pkl
    (natural order, batch_2 before batch_10) or a single file."""
    if os.path.isfile(data):
        return [data]
    names = [n for n in os.listdir(data) if re.fullmatch(r"batch_.*\.(npz|pkl)", n)]
    if not names:
        raise FileNotFoundError(f"no batch_*.npz or batch_*.pkl in {data}")
    key = lambda n: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", n)]
    return [os.path.join(data, n) for n in sorted(names, key=key)]


def load_chunk(path):
    """One chunk -> (xs (N,T,4), ys (N,T-1,2)) float32 CPU tensors."""
    if path.endswith(".npz"):
        with np.load(path) as d:
            return torch.as_tensor(d["xs"], dtype=torch.float32), torch.as_tensor(d["ys"], dtype=torch.float32)
    # the legacy pickles hold CUDA tensors; torch.load is patched while
    # unpickling so they land on the CPU (as eval_cartpole.load_dataset_masses did)
    orig_load = torch.load
    torch.load = lambda *a, **k: orig_load(*a, **{**k, "map_location": "cpu", "weights_only": False})
    try:
        with open(path, "rb") as f:
            xs, ys = pickle.load(f)[:2]
    finally:
        torch.load = orig_load
    return xs.float(), ys.float()


def chunk_meta(path):
    """What a .npz chunk says about itself (empty for legacy pickles): dt,
    v_limit, zero_dyn_steps, rig_config, and peak_abs_x per trajectory."""
    if not path.endswith(".npz"):
        return {}
    with np.load(path) as d:
        meta = {k: d[k] for k in ("dt", "v_limit", "zero_dyn_steps", "peak_abs_x") if k in d.files}
        if "rig_config" in d.files:
            meta["rig_config"] = json.loads(str(d["rig_config"]))
    return meta


def state_features(xs):
    """(N,T,4) raw states -> (N,T,5) [x, x_dot, cos th, sin th, th_dot], unscaled."""
    theta = xs[..., 2]
    return torch.cat((xs[..., :2], torch.cos(theta).unsqueeze(-1), torch.sin(theta).unsqueeze(-1), xs[..., 3:]), dim=-1)


def upright_mask(feats, steps=UPRIGHT_STEPS):
    """Trajectories whose last `steps` states all have |cos th| > 0.9,
    |sin th| < 0.5 and |th_dot| < 1.  The legacy filter: |cos| also admits a
    pole hanging at rest, and that is how the checkpoint's data was selected."""
    tail = feats[:, -steps:]
    ok = ((tail[..., 2].abs() > UPRIGHT_COS) & (tail[..., 3].abs() < UPRIGHT_SIN)
          & (tail[..., 4].abs() < UPRIGHT_THETA_DOT))
    return ok.all(dim=1)


def window_start(length, window, zero_dyn_steps):
    """Start of a training window, drawn with Python's `random` as
    SegmentedCartpoleDataset did.  `last` is the last start that leaves a full
    window in ys (length-1 rows).  The legacy upper bound was max(low + 1,
    last), which overruns ys by one row when length <= window + zero_dyn_steps
    + 1 (never the case for 560-step data); the bound is `last` here, which is
    identical whenever the legacy one was valid."""
    last = length - window - 1
    if random.random() < PREFIX_WINDOW_PROB:
        return random.randint(0, min(zero_dyn_steps, last))
    low = min(zero_dyn_steps, last)
    return random.randint(low, last)


class WindowDataset(Dataset):
    """Random windows of the kept trajectories; every access draws a new start
    (the DataLoader seeds `random` per worker).  Items are (xs (W,5) raw
    features, ys (W,2) raw labels)."""

    def __init__(self, feats, ys, window=120, zero_dyn_steps=50):
        if feats.shape[1] < window + 1:
            raise ValueError(f"trajectories of {feats.shape[1]} steps cannot hold a {window}-step window plus a label row")
        self.feats, self.ys, self.window, self.zero_dyn_steps = feats, ys, window, zero_dyn_steps

    def __len__(self):
        return self.feats.shape[0]

    def __getitem__(self, i):
        s = window_start(self.feats.shape[1], self.window, self.zero_dyn_steps)
        return self.feats[i, s:s + self.window], self.ys[i, s:s + self.window]


# ---- loss -------------------------------------------------------------------
def loss_terms(model, xs, ys, control_scale=M.CONTROL_SCALE):
    """The three unweighted losses of one raw window batch: xs (B,T,5)
    features, ys (B,T,2) = [command (N, or V for rig data), mode -1/0/1].
    Scaling and the mode shift to classes 0/1/2 happen here, as in the legacy
    train_step."""
    xs = xs / torch.tensor(M.STATES_SCALE, device=xs.device)
    ys = ys / torch.tensor([control_scale, 1.0], device=ys.device)
    mode = ys[..., 1]
    ys_in = ys.clone()
    ys_in[..., 1] = mode + 1
    u_pred, s_pred, logits = model(xs, ys_in)
    # the passive prefix has no control target: masked mean over the active steps
    active = (mode[:, :-1] != -1).float()
    control = ((u_pred.squeeze(-1)[:, :-1] - ys[:, :-1, 0]).pow(2) * active).sum() / (active.sum() + 1e-8)
    state = (xs[:, 1:] - s_pred[:, :-1]).square().mean()
    switch = F.cross_entropy(logits[:, :-1].reshape(-1, 3), (mode[:, :-1] + 1).long().reshape(-1))
    return dict(control=control, state=state, switch=switch)


def total_loss(terms):
    return (LOSS_WEIGHTS["control"] * terms["control"] + LOSS_WEIGHTS["state"] * terms["state"]
            + LOSS_WEIGHTS["switch"] * terms["switch"])


def compute_loss(model, xs, ys, control_scale=M.CONTROL_SCALE):
    """The legacy train_step loss: 1*control + 5*state + 1*switch (a scalar tensor)."""
    return total_loss(loss_terms(model, xs, ys, control_scale))


def train_step(model, xs, ys, optimizer, control_scale=M.CONTROL_SCALE):
    """One update: loss, backward, clip to GRAD_CLIP, optimizer step.
    Returns the loss, its terms and the pre-clip grad norm as floats."""
    optimizer.zero_grad()
    terms = loss_terms(model, xs, ys, control_scale)
    loss = total_loss(terms)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    return dict(loss=loss.item(), grad_norm=grad_norm.item(), **{k: v.item() for k, v in terms.items()})


# ---- checkpoints ------------------------------------------------------------
def save_checkpoint(out_dir, net, optimizer, scheduler, step, epoch, loss, file_idx):
    """state.pt and checkpoint_epoch{e}_step{s}.pt: the legacy dict plus
    `file`, the chunk being trained on, so --resume can continue from it."""
    state = dict(model_state_dict=net.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                 train_step=step, lr_scheduler_state_dict=scheduler.state_dict(), epoch=epoch,
                 loss=loss, file=file_idx)
    latest = os.path.join(out_dir, "state.pt")
    torch.save(state, latest)
    path = os.path.join(out_dir, f"checkpoint_epoch{epoch}_step{step}.pt")
    shutil.copyfile(latest, path)
    return path


def load_resume(path, net, optimizer, scheduler):
    """-> (step, epoch index, file index, had scheduler state) to continue from."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict({k.removeprefix("module."): v for k, v in ck["model_state_dict"].items()})
    optimizer.load_state_dict(ck["optimizer_state_dict"])
    has_schedule = "lr_scheduler_state_dict" in ck
    if has_schedule:
        scheduler.load_state_dict(ck["lr_scheduler_state_dict"])
    return ck["train_step"], ck["epoch"] - 1, ck.get("file", 0), has_schedule


def write_config(out_dir, arch, args, meta=None):
    meta = meta or {}
    conf = dict(model=dict(family="gpt2", **arch),
                scaling=dict(states_scale=list(M.STATES_SCALE), control_scale=float(args.control_scale),
                             context=int(args.context)),
                data=dict(dt=float(meta.get("dt", 0.025)), plant="rig" if "rig_config" in meta else "ideal",
                          rig_config=meta.get("rig_config")),
                training=dict(vars(args), weight_decay=WEIGHT_DECAY, warmup_fraction=WARMUP_FRACTION,
                              grad_clip=GRAD_CLIP, loss_weights=LOSS_WEIGHTS))
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(conf, f, sort_keys=False)


# ---- the run ----------------------------------------------------------------
def batches(files, args, first_epoch, first_file, world, ddp, rank):
    """(epoch, file index, xs, ys) over epochs x files x window batches, one
    file in memory at a time.  With --max-steps the epochs keep cycling
    until the run() loop stops (a smoke run on a tiny dataset still gets its
    N steps)."""
    n_epochs = sys.maxsize if args.max_steps else args.epochs
    for epoch in range(first_epoch, n_epochs):
        for fi in range(first_file if epoch == first_epoch else 0, len(files)):
            xs, ys = load_chunk(files[fi])
            feats = state_features(xs)
            keep = upright_mask(feats)
            if args.max_x:
                # trajectories whose cart went past the rig's watchdog are not imitated
                peak = chunk_meta(files[fi]).get("peak_abs_x")
                peak = xs[..., 0].abs().amax(1) if peak is None else torch.as_tensor(peak)
                keep &= peak <= args.max_x
            data = WindowDataset(feats[keep], ys[keep], args.window, args.zero_dyn_steps)
            sampler = DistributedSampler(data, shuffle=True, seed=args.seed) if ddp else None
            if sampler is not None:
                sampler.set_epoch(epoch * len(files) + fi)
            loader = DataLoader(data, batch_size=args.batch // world, shuffle=sampler is None,
                                sampler=sampler, num_workers=args.workers)
            if rank == 0:
                log(f"epoch {epoch + 1} file {fi + 1}/{len(files)} {os.path.basename(files[fi])}: "
                    f"kept {int(keep.sum())}/{len(keep)} trajectories")
            for xb, yb in loader:
                yield epoch, fi, xb, yb


def run(args):
    """Train per `args` (see parse_args); returns (model, list of step losses)."""
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank, world = 0, 1
    device = torch.device(args.device)
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    files = chunk_files(args.data)
    meta = chunk_meta(files[0])
    rig = "rig_config" in meta
    if args.control_scale is None:
        args.control_scale = float(meta["v_limit"]) if rig else M.CONTROL_SCALE
    if args.zero_dyn_steps is None:
        args.zero_dyn_steps = int(meta.get("zero_dyn_steps", 50))
    if args.context is None:
        args.context = 25 if rig else M.CONTEXT
    arch = dict(M.DEFAULT_ARCH, n_layer=args.n_layer, n_embd=args.n_embd, n_head=args.n_head)
    net = M.build_model(arch).to(device).train()
    # GPT2's token embedding never gets a gradient (the model feeds
    # inputs_embeds), so DDP must be told to expect an unused parameter
    model = DistributedDataParallel(net, device_ids=[device.index], find_unused_parameters=True) if ddp else net
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    # the legacy schedule length counts the trajectories per file before the
    # filter (epochs * files * 3000 / 64 = 300000 for the checkpoint's run); a
    # --max-steps run is scheduled over its own length instead
    per_file = load_chunk(files[0])[0].shape[0]
    total_steps = args.max_steps or max(1, args.epochs * len(files) * per_file // args.batch)
    scheduler = get_scheduler("cosine", optimizer, num_warmup_steps=int(WARMUP_FRACTION * total_steps),
                              num_training_steps=total_steps)
    step, first_epoch, first_file = 0, 0, 0
    if args.resume:
        step, first_epoch, first_file, has_schedule = load_resume(args.resume, net, optimizer, scheduler)
        if not has_schedule:
            # a legacy final checkpoint (216696 is one) has no scheduler state and
            # its schedule length is unknown: continue at the lr it was saved with
            saved_lr = [g["lr"] for g in optimizer.param_groups]
            for g, lr in zip(optimizer.param_groups, saved_lr):
                g["initial_lr"] = lr
            scheduler = get_scheduler("constant", optimizer)
            if rank == 0:
                log(f"no scheduler state in {args.resume}: continuing at the saved lr "
                    f"{optimizer.param_groups[0]['lr']:.3g}")
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        write_config(args.out, arch, args, meta)
        log(f"{len(files)} files of {per_file} trajectories, {total_steps} scheduled steps, "
            f"{M.count_parameters(net)} parameters, {device}, starting at step {step}")
        if args.wandb:
            import wandb
            wandb.init(dir=args.out, config=vars(args))

    losses = []
    t0 = time.time()
    epoch, fi, saved_at = first_epoch, first_file, step
    for epoch, fi, xb, yb in batches(files, args, first_epoch, first_file, world, ddp, rank):
        if args.max_steps and step >= args.max_steps:
            break
        lr = optimizer.param_groups[0]["lr"]
        rec = train_step(model, xb.to(device), yb.to(device), optimizer, args.control_scale)
        scheduler.step()
        step += 1
        losses.append(rec["loss"])
        if rank == 0:
            rec["lr"] = lr
            if step % args.log_every == 0:
                log(f"step {step} " + " ".join(f"{k} {v:.4g}" for k, v in rec.items())
                    + f" ({(time.time() - t0) / len(losses):.2f} s/step)")
                if args.wandb:
                    wandb.log(rec, step=step)
            every = args.save_every if step < DENSE_SAVES_UNTIL else args.keep_every
            if every and step % every == 0:
                log("saved " + save_checkpoint(args.out, net, optimizer, scheduler, step, epoch + 1, rec["loss"], fi))
                saved_at = step
    if rank == 0:
        if step != saved_at:
            log("saved " + save_checkpoint(args.out, net, optimizer, scheduler, step, epoch + 1, losses[-1], fi))
        if device.type == "cuda":
            log(f"peak GPU memory {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB")
        if args.wandb:
            wandb.finish()
    if ddp:
        dist.destroy_process_group()
    return net, losses


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="imitation training of the GPT controller (see the module docstring)")
    p.add_argument("--data", required=True, help="dir of batch_*.npz / batch_*.pkl chunks, or one such file")
    p.add_argument("--out", required=True, help="run dir for config.yaml and the checkpoints")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=64, help="global batch, split across DDP ranks")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--window", type=int, default=120, help="steps per training window")
    p.add_argument("--zero-dyn-steps", type=int, default=None,
                   help="passive prefix the window sampler favours (default: the data's own, 50 for legacy data)")
    p.add_argument("--control-scale", type=float, default=None,
                   help="command scale (default: the rig data's voltage limit, else model.CONTROL_SCALE = 10 N)")
    p.add_argument("--context", type=int, default=None,
                   help="inference window recorded in config.yaml (default 25 for rig data, else 50)")
    p.add_argument("--max-x", type=float, default=0.0,
                   help="drop trajectories whose cart went past this |x| (0.3 = the rig's watchdog; 0 = off)")
    p.add_argument("--save-every", type=int, default=200, help=f"checkpoint period before step {DENSE_SAVES_UNTIL}")
    p.add_argument("--keep-every", type=int, default=1000, help=f"checkpoint period from step {DENSE_SAVES_UNTIL}")
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0: run the epochs)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", help="checkpoint or state.pt to continue from")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-layer", type=int, default=M.DEFAULT_ARCH["n_layer"])
    p.add_argument("--n-embd", type=int, default=M.DEFAULT_ARCH["n_embd"])
    p.add_argument("--n-head", type=int, default=M.DEFAULT_ARCH["n_head"])
    return p.parse_args(argv)


def main(argv=None):
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
