#!/bin/bash
#SBATCH --job-name=cartpole_gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=gen_dataset_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=edisonggacc@gmail.com
# Usage: CONDA_ENV=cartpole-gpt DATA=/data/$USER/cartpole_lqr sbatch cluster/gen_dataset.sbatch

# The checkpoint's dataset: 6400 files x 3000 trajectories x 560 steps at 25 ms,
# energy + LQR expert (bit-exact with the old generator), ID and OOD test sets
# with zero-dynamics prefixes 1/5/10/25/50.  About 6.5 s per file on an RTX
# 5060 Ti (faster on an A100): roughly 10 hours, 258 GB of float32 .npz.
# A 5 % pilot:  --n-train 320        (about 35 minutes)
# Smoke test:   --smoke              (seconds)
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
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python expert.py --out "${DATA:-$HOME/data/cartpole_lqr}" --expert lqr --n-train "${N_TRAIN:-6400}" --seed 42 --device cuda
