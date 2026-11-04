#!/bin/bash
#SBATCH --job-name=cartpole_gen_rig
#SBATCH --partition=medium
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-3
#SBATCH --output=gen_rig_%A_%a.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=edisonggacc@gmail.com
# Usage (from the repo root):
#   CONDA_ENV=cartpole-gpt DATA=~/data/cartpole_rig sbatch cluster/gen_rig.sbatch
#
# The realistic-rig dataset (plant.RigConfig): motor volts limited to V_LIMIT,
# randomized cart inertia / motor strength / cart and pivot friction /
# actuation delay, encoder resolution and the rig's velocity filter, at a
# control period of DT.  N_TRAIN files (6400 x 3000 trajectories x 300 steps,
# about 10 s per file on 8 cores) are split evenly over the array tasks; the
# last task also writes the ID and OOD test sets.  Every file has its own
# seed, so tasks are independent.  Fit the array to your job limit
# (sacctmgr show qos format=name,maxsubmitpu): --array=0-3 (default) is about
# 4.5 h per task, --array=0-1 about 9 h, --array=0-0 one job of about 18 h.
# Files are compressed (100 GB for 6400) and --skip-existing keeps complete
# files, so resubmitting after a failure only fills in what is missing.
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-cartpole-gpt}"
# a module loaded in the submitting shell (spack python-venv, ...) can put its own
# python ahead of the env's: the env's bin goes first
export PATH="$CONDA_PREFIX/bin:$PATH"
if ! python -c "import torch, numpy" 2>/dev/null; then
    echo "ERROR: env '${CONDA_ENV:-cartpole-gpt}' did not activate or lacks torch/numpy"
    echo "  active env: ${CONDA_DEFAULT_ENV:-none}   python: $(which python)"
    conda env list
    exit 1
fi
echo "env ${CONDA_DEFAULT_ENV}: $(which python)"
cd "${REPO:-$SLURM_SUBMIT_DIR}" || exit 1    # submit from the repo root, or set REPO
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
DATA=${DATA:-$HOME/data/cartpole_rig}
COMMON="--expert rig --out $DATA --dt ${DT:-0.075} --v-limit ${V_LIMIT:-5.0} --seed 42 --device cpu"
N_TRAIN=${N_TRAIN:-6400}
TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
TASK=${SLURM_ARRAY_TASK_ID:-0}
PER_TASK=$(( (N_TRAIN + TASKS - 1) / TASKS ))
FIRST=$(( TASK * PER_TASK ))
COUNT=$(( N_TRAIN - FIRST < PER_TASK ? N_TRAIN - FIRST : PER_TASK ))
python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
echo "task $TASK of $TASKS: training files $FIRST .. $((FIRST + COUNT - 1))"
if [ "$TASK" -eq $((TASKS - 1)) ]; then
    python expert.py $COMMON --n-train $COUNT --first-file $FIRST --skip-existing   # last task: + the test sets
else
    python expert.py $COMMON --n-train $COUNT --first-file $FIRST --no-tests --skip-existing
fi
