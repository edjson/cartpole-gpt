"""Adversarial review repros for train.py.  Not part of the port's suite.

Every test asserts what docs/PORT_SPEC.md or README.md promise, so a FAILING
test here is a confirmed defect and a passing one is a refuted suspicion
(the docstrings say which hazards are spec-compliant and merely documented).
Run:  cd /home/ediso/cartpole-gpt && .venv/bin/python -m pytest tests/review_train.py -o addopts="" -q -rA
The DDP test launches this file under torchrun (2 ranks, gloo, both on cuda:0).
"""
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import model as M                                   # noqa: E402
import train                                        # noqa: E402
from tests.conftest import ARCHIVED_PICKLE, CKPT    # noqa: E402
from tests.test_train import _small_args, _tiny_dataset   # noqa: E402

needs_pickle = pytest.mark.skipif(not os.path.exists(ARCHIVED_PICKLE), reason="archived pickle not present")
needs_ckpt = pytest.mark.skipif(not os.path.exists(CKPT), reason="checkpoint 216696 not present")


def _lrs_from_log(text):
    """The lr the trainer logs after each step (post scheduler.step(), i.e. the lr of the NEXT step)."""
    return [float(m) for m in re.findall(r"\blr (\S+)", text)]


# ---- README smoke flow: expert.py --smoke -> train.py --max-steps 20 ------------
def test_readme_smoke_reaches_max_steps(tmp_path, rng, capsys):
    """README: `python train.py --data data/smoke --out runs/smoke --max-steps 20`
    on `expert.py --smoke` output (2 files x 4 trajectories).  One epoch over
    two 4-trajectory files is two batches, so the run stops at step 2."""
    data = str(tmp_path / "smoke")
    _tiny_dataset(data, rng, n_files=2, n=4, T=200)
    net, losses = train.main(_small_args(data, str(tmp_path / "run"), ["--batch", "64", "--max-steps", "20"]))
    out = capsys.readouterr().out
    print(out)
    assert len(losses) == 20, f"README smoke ran {len(losses)} steps, not 20"


def test_schedule_not_degenerate_for_small_files(tmp_path, rng, capsys):
    """Spec: warmup 1% of epochs*n_files*3000/64.  train.py uses the first
    file's trajectory count instead, so per_file < batch gives 0 scheduled
    steps and transformers' cosine then alternates lr between base and 0."""
    data = str(tmp_path / "smoke")
    _tiny_dataset(data, rng, n_files=2, n=4, T=200)
    train.main(_small_args(data, str(tmp_path / "run"), ["--batch", "64", "--max-steps", "20"]))
    out = capsys.readouterr().out
    print(out)
    lrs = _lrs_from_log(out)
    assert not re.search(r"\b0 scheduled steps", out), "schedule length collapsed to 0"
    assert all(lr > 0 for lr in lrs), f"lr hit 0 inside the run: {lrs}"


# ---- --resume on the released checkpoint (no lr_scheduler_state_dict) ------------
@needs_pickle
@needs_ckpt
def test_resume_released_checkpoint_continues_lr(tmp_path, capsys):
    """checkpoint 216696 is a legacy FINAL dict (no scheduler state).  A resume
    should carry on near the lr it was saved with (1.82e-5, cosine 72% through
    its schedule; one step moves it by ~1e-10), not restart a fresh warmup
    from 0 while reporting 'starting at step 216696'."""
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    saved_lr = ck["optimizer_state_dict"]["param_groups"][0]["lr"]
    assert "lr_scheduler_state_dict" not in ck
    step0 = ck["train_step"]
    train.main(["--data", ARCHIVED_PICKLE, "--out", str(tmp_path / "run"), "--device", "cpu", "--workers", "0",
                "--batch", "2", "--resume", CKPT, "--max-steps", str(step0 + 2), "--log-every", "1"])
    out = capsys.readouterr().out
    print(out)
    lrs = _lrs_from_log(out)
    print(f"saved lr {saved_lr:.4e}; lr after the first resumed step {lrs[0]:.4e}, after the second {lrs[1]:.4e}")
    assert all(abs(lr - saved_lr) < 0.05 * saved_lr for lr in lrs), \
        f"resume restarted the schedule: saved {saved_lr:.3e}, then {lrs}"


def test_load_resume_restores_weights(tmp_path, rng):
    """The port's test_npz_run_and_resume compares checkpoint_epoch1_step3.pt
    with model.load_checkpoint(checkpoint_epoch1_step3.pt), i.e. the file with
    itself; this checks the thing it meant to: train.load_resume puts the
    saved weights (with or without the DDP prefix) into the model."""
    data = str(tmp_path / "data")
    _tiny_dataset(data, rng)
    out = str(tmp_path / "run")
    train.main(_small_args(data, out, ["--max-steps", "3"]))
    ck = torch.load(os.path.join(out, "state.pt"), map_location="cpu", weights_only=False)
    ck_ddp = dict(ck, model_state_dict={"module." + k: v for k, v in ck["model_state_dict"].items()})
    torch.save(ck_ddp, tmp_path / "ddp_state.pt")
    for path in (os.path.join(out, "state.pt"), str(tmp_path / "ddp_state.pt")):
        torch.manual_seed(1)
        net = M.build_model(dict(M.DEFAULT_ARCH, n_layer=2, n_embd=64, n_head=4))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=train.WEIGHT_DECAY)
        from transformers import get_scheduler
        sched = get_scheduler("cosine", opt, num_warmup_steps=0, num_training_steps=10)
        assert not all(torch.equal(v, ck["model_state_dict"][k]) for k, v in net.state_dict().items())
        assert train.load_resume(path, net, opt, sched) == (3, 0, 0, True)
        assert all(torch.equal(v, ck["model_state_dict"][k]) for k, v in net.state_dict().items())
        assert sched.last_epoch == 3


# ---- unverified items of the port report, checked by running ---------------------
def test_checkpoint_cadence_switch(tmp_path, rng, monkeypatch):
    """Legacy: save every save_every while step < 5000, every 1000 from 5000.
    DENSE_SAVES_UNTIL is patched to 5 so a 9-step run crosses the switch."""
    monkeypatch.setattr(train, "DENSE_SAVES_UNTIL", 5)
    data = str(tmp_path / "data")
    _tiny_dataset(data, rng)                     # 2 x 40 trajectories, batch 8 -> 10 steps available
    out = str(tmp_path / "run")
    train.main(_small_args(data, out, ["--save-every", "2", "--keep-every", "3", "--max-steps", "9"]))
    steps = sorted(int(m) for m in re.findall(r"checkpoint_epoch1_step(\d+)\.pt", " ".join(os.listdir(out))))
    print("checkpoints at steps", steps)
    assert steps == [2, 4, 6, 9]


def test_expert_npz_loads_with_legacy_label_encoding(tmp_path):
    """train.load_chunk on expert.py's own --smoke output (not a test-written file)."""
    import expert
    out = str(tmp_path / "smoke")
    expert.main(["--out", out, "--smoke", "--device", "cpu"])
    files = train.chunk_files(out)
    assert [os.path.basename(f) for f in files] == ["batch_0.npz", "batch_1.npz"]
    xs, ys = train.load_chunk(files[0])
    assert xs.shape == (4, 560, 4) and ys.shape == (4, 559, 2)
    assert xs.dtype == ys.dtype == torch.float32
    modes = set(ys[..., 1].unique().tolist())
    assert modes <= {-1.0, 0.0, 1.0}, modes
    assert torch.all(ys[:, :50, 1] == -1) and torch.all(ys[:, :50, 0] == 0) and torch.all(ys[:, 50, 1] != -1)
    keep = train.upright_mask(train.state_features(xs))
    print(f"expert smoke chunk: modes {sorted(modes)}, kept {int(keep.sum())}/4")


def test_loader_windows_deterministic_across_workers(tmp_path, rng):
    """--workers 2 (the default): the per-worker `random` seeding gives the
    same windows for the same --seed and different starts within a batch."""
    data = str(tmp_path / "data")
    _tiny_dataset(data, rng, n_files=1, n=16, T=200)
    xs, ys = train.load_chunk(os.path.join(data, "batch_0.npz"))
    feats = train.state_features(xs)
    ds = train.WindowDataset(feats, ys, window=120, zero_dyn_steps=50)

    def draw():
        torch.manual_seed(42)
        loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True, num_workers=2)
        return next(iter(loader))
    a, b = draw(), draw()
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    starts = []
    for k in range(a[0].shape[0]):
        hit = torch.nonzero((feats == a[0][k, 0]).all(-1))        # (trajectory, step) of the window's first row
        assert hit.shape[0] == 1
        starts.append(int(hit[0, 1]))
    print("window starts of one batch:", starts)
    assert len(set(starts)) > 1 and max(starts) <= 79


def test_chunk_files_takes_archived_test_files_too(tmp_path):
    """Hazard, spec-compliant: the spec's glob batch_*.pkl also matches the
    archived test files batch_test_0_{c}.pkl, so a dir holding both trains on
    the test files.  Upstream kept them in separate dirs; expert.py names its
    test files test_*.npz, which are excluded."""
    for n in ("batch_0.pkl", "batch_1.pkl", "batch_test_0_1.pkl", "test_id_ctx50.npz"):
        (tmp_path / n).touch()
    names = [os.path.basename(f) for f in train.chunk_files(str(tmp_path))]
    print(names)
    assert names == ["batch_0.pkl", "batch_1.pkl", "batch_test_0_1.pkl"]


def test_short_trajectories_window_overrun(tmp_path, rng):
    """The legacy off-by-one (for T <= window + zero_dyn + 1 the second branch
    could draw start = last + 1, one ys row short) was CONFIRMED and fixed:
    windows never overrun now, and trajectories too short for a window are
    rejected with a clear error."""
    data = str(tmp_path / "data")
    _tiny_dataset(data, rng, n_files=1, n=40, T=160)
    xs, ys = train.load_chunk(os.path.join(data, "batch_0.npz"))
    ds = train.WindowDataset(train.state_features(xs), ys, window=120, zero_dyn_steps=50)
    import random
    random.seed(0)
    short = sum(ds[i % len(ds)][1].shape[0] != 120 for i in range(400))
    assert short == 0
    _, losses = train.main(_small_args(data, str(tmp_path / "run"), ["--max-steps", "5", "--seed", "0"]))
    assert len(losses) == 5
    with pytest.raises(ValueError):
        train.WindowDataset(train.state_features(xs), ys, window=160, zero_dyn_steps=50)


def test_resume_at_or_past_max_steps_runs_one_more_step(tmp_path, rng):
    """Edge: --resume from step 3 with --max-steps 3 still trains one step
    (the stop test runs after the step), writing checkpoint step 4."""
    data = str(tmp_path / "data")
    _tiny_dataset(data, rng)
    out = str(tmp_path / "run")
    train.main(_small_args(data, out, ["--max-steps", "3"]))
    _, losses = train.main(_small_args(data, out, ["--max-steps", "3", "--resume", os.path.join(out, "state.pt")]))
    print("steps run on resume with max-steps already reached:", len(losses), sorted(os.listdir(out)))
    assert len(losses) == 0


# ---- the DDP path: 2 ranks over gloo on the one GPU --------------------------------
def _ddp_worker(data, out):
    os.environ["LOCAL_RANK"] = "0"                     # both ranks share cuda:0
    orig = train.dist.init_process_group
    train.dist.init_process_group = lambda backend, **kw: orig("gloo", **kw)
    net, losses = train.main(["--data", data, "--out", out, "--workers", "0", "--batch", "8",
                              "--n-layer", "2", "--n-embd", "64", "--n-head", "4", "--log-every", "1",
                              "--save-every", "2", "--max-steps", "4"])
    rank = int(os.environ["RANK"])
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, os.path.join(out, f"review_rank{rank}.pt"))
    with open(os.path.join(out, f"review_rank{rank}.txt"), "w") as f:
        f.write(repr(losses))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_ddp_two_ranks_one_gpu_gloo(tmp_path, rng):
    data = str(tmp_path / "data")
    _tiny_dataset(data, rng)                           # 2 x 40 trajectories, T=200
    out = str(tmp_path / "run")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--master_port=29617",
           os.path.abspath(__file__), "--ddp-worker", data, out]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=600,
                       env=dict(os.environ, GLOO_SOCKET_IFNAME="lo"))
    print(r.stdout[-4000:])
    print(r.stderr[-4000:])
    assert r.returncode == 0
    names = sorted(os.listdir(out))
    print(names)
    assert {"checkpoint_epoch1_step2.pt", "checkpoint_epoch1_step4.pt", "state.pt", "config.yaml"} <= set(names)
    ck = torch.load(os.path.join(out, "checkpoint_epoch1_step4.pt"), map_location="cpu", weights_only=False)
    assert ck["train_step"] == 4 and not any(k.startswith("module.") for k in ck["model_state_dict"])
    r0 = torch.load(os.path.join(out, "review_rank0.pt"), weights_only=False)
    r1 = torch.load(os.path.join(out, "review_rank1.pt"), weights_only=False)
    assert all(torch.equal(r0[k], r1[k]) for k in r0), "ranks diverged"
    assert all(torch.equal(r0[k], ck["model_state_dict"][k].cpu()) for k in r0)
    print("rank losses:", open(os.path.join(out, "review_rank0.txt")).read(), open(os.path.join(out, "review_rank1.txt")).read())
    M.load_checkpoint(os.path.join(out, "checkpoint_epoch1_step4.pt"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--ddp-worker":
        _ddp_worker(sys.argv[2], sys.argv[3])
