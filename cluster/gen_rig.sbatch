#!/bin/bash
#SBATCH --job-name=cartpole_gen_rig
#SBATCH --partition=medium
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-8
#SBATCH --output=gen_rig_%A_%a.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=edisonggacc@gmail.com
# Usage (from the repo root):
#   CONDA_ENV=cartpole-gpt DATA=~/data/cartpole_rig sbatch cluster/gen_rig.sbatch
#
# The realistic-rig dataset (plant.RigConfig): motor volts limited to V_LIMIT,
# randomized cart inertia / motor strength / cart and pivot friction /
# actuation delay, encoder resolution and the rig's velocity filter, at a
# control period of DT.  Array tasks 0-7 write 800 training files each
# (6400 x 3000 trajectories x 300 steps, about 10 s per file on 8 cores, so
# about 2.5 h per task); task 8 writes the ID and OOD test sets.  Every file
# has its own seed, so tasks are independent and a failed one can be rerun alone
# (sbatch --array=3 cluster/gen_rig.sbatch).
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-cartpole-gpt}"
cd "${REPO:-$SLURM_SUBMIT_DIR}" || exit 1    # submit from the repo root, or set REPO
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
DATA=${DATA:-$HOME/data/cartpole_rig}
COMMON="--expert rig --out $DATA --dt ${DT:-0.075} --v-limit ${V_LIMIT:-5.0} --seed 42 --device cpu"
PER_TASK=${PER_TASK:-800}
python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
if [ "$SLURM_ARRAY_TASK_ID" -eq 8 ]; then
    python expert.py $COMMON --n-train 0
else
    python expert.py $COMMON --n-train $PER_TASK --first-file $((SLURM_ARRAY_TASK_ID * PER_TASK)) --no-tests
fi
