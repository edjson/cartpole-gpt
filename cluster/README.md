# Running on the cluster

Two Slurm scripts, written for Pinnacles (the same partition and env name the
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
