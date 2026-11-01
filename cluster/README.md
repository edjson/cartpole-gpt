# Running on the cluster

Slurm scripts, written for Pinnacles (the same partition and env name the
old `gen_dataset.sh` / `train.sh` used).  Set `REPO`, `DATA`, `OUT` to taste.

```bash
conda env create -f environment.yml -n cartpole-gpt      # once (about 10 minutes); the env name is free
export CONDA_ENV=cartpole-gpt DATA=/data/$USER/cartpole_lqr      # keep the 258 GB dataset off $HOME
sbatch cluster/gen_dataset_cpu.sbatch                    # full dataset on CPU, about 5 h (N_TRAIN=320 for a 5 % pilot)
# or: sbatch cluster/gen_dataset.sbatch                  # the same on a GPU node (not faster, 6.5 s vs 2.7 s per file)
OUT=/data/$USER/runs/cartpole_1 sbatch cluster/train.sbatch      # when the data is there
# after a time limit:
RESUME=$OUT/state.pt OUT=$OUT sbatch cluster/train.sbatch
```

`squeue -u $USER` shows the jobs; `tail -f gen_dataset_<jobid>.log` / `train_<jobid>.log` their progress
(the trainer prints loss, grad norm and lr every 100 steps and the checkpoint paths it writes).

When the run is done, bring back one checkpoint and its `config.yaml`:

```bash
scp cluster:$OUT/checkpoint_epoch1_step300000.pt cluster:$OUT/config.yaml models/<run>/
python eval.py --checkpoint models/<run>/                      # 16 ICs, angle criterion
python eval.py --checkpoint models/<run>/ --criterion strict   # the old harness
python rig/export_onnx.py --checkpoint models/<run>/checkpoint_epoch1_step300000.pt
```

`train.py --max-steps N` is for smoke runs only: it schedules the cosine over N
steps.  The real run takes its schedule length from the dataset size.

## Evaluating on the cluster

`cluster/eval.sbatch` runs every test of the old repo on a run directory (and
optionally a second one for comparison): the 16 rig starts in four plant
settings, the old 792-plant grid sweep three ways, sampled in- and
out-of-distribution plants, and the in-context test on the run's own test sets.
About an hour per checkpoint on an A100; it needs a GPU (the sweep alone is
about 11 hours on CPU).

```bash
CONDA_ENV=cartpole-gpt CKPT=~/data/runs/cartpole_1 DATA=~/data/cartpole_lqr sbatch cluster/eval.sbatch
cat ~/data/runs/cartpole_1/eval/summary.txt          # when it is done
```

## The realistic rig model

```bash
CONDA_ENV=cartpole-gpt DATA=~/data/cartpole_rig sbatch cluster/gen_rig.sbatch     # 4 array tasks, ~4.5 h (fit --array to your job limit)
# when all tasks are done:
CONDA_ENV=cartpole-gpt DATA=~/data/cartpole_rig OUT=~/data/runs/rig_1 EPOCHS=2 \
    TRAIN_ARGS="--max-x 0.3" sbatch cluster/train.sbatch
```

Or chain them: `sbatch --dependency=afterok:<array job id> ...` on the train command.  The trainer
reads the voltage scale, passive prefix and control period from the data and records them, with a
25-step context, in the run's config.yaml; eval.py and the rig tools take them from there.

Every script emails `edisonggacc@gmail.com` when the job ends or fails (one email for a whole array).
Change the `#SBATCH --mail-user` line, or override per job with `sbatch --mail-user=you@example.com ...`.
