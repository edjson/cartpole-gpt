#!/bin/bash
#SBATCH --job-name=cartpole_gen_cpu
#SBATCH --partition=medium
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=gen_dataset_cpu_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=edisonggacc@gmail.com
# Usage: CONDA_ENV=cartpole-gpt DATA=~/data/cartpole_lqr sbatch cluster/gen_dataset_cpu.sbatch

# Same dataset as gen_dataset.sbatch, on CPU.  The expert's batch is small
# enough that the GPU spends its time launching kernels: 8 CPU threads did a
# 3000-trajectory file in 2.7 s against 6.5 s on a GPU, so this is about 5 h
# for 6400 files and needs no GPU queue.  More threads do not help (32
# threads: 9 s per file).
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
python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
python expert.py --out "${DATA:-$HOME/data/cartpole_lqr}" --expert lqr --n-train "${N_TRAIN:-6400}" --seed 42 --device cpu
