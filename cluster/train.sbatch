#!/bin/bash
#SBATCH --job-name=cartpole_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=train_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=edisonggacc@gmail.com
# Usage: CONDA_ENV=cartpole-gpt DATA=/data/$USER/cartpole_lqr OUT=/data/$USER/runs/cartpole_1 sbatch cluster/train.sbatch

# The checkpoint's recipe: 1 epoch over the dataset, 64 windows of 120 steps per
# step, AdamW 1e-4 / wd 1e-4, cosine with 1 % warmup, grad clip 1, checkpoints
# every 200 steps before step 5000 then every 1000.  300,000 steps for the full
# dataset: about 46 hours at 0.55 s/step on an RTX 5060 Ti, less on an A100.
# Resume after a time limit:  --resume $OUT/state.pt   (appended through RESUME).
# Several GPUs: torchrun --standalone --nproc_per_node=N train.py ... (the
# batch is global and is split across ranks).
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
export WANDB_MODE=${WANDB_MODE:-offline}
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
OUT="${OUT:-$HOME/runs/cartpole_$(date +%Y%m%d_%H%M)}"
torchrun --standalone --nproc_per_node=1 train.py --data "${DATA:-$HOME/data/cartpole_lqr}" --out "$OUT" \
    --epochs ${EPOCHS:-1} --batch 64 --lr 1e-4 --window 120 --save-every 200 --keep-every 1000 ${RESUME:+--resume "$RESUME"} ${TRAIN_ARGS}
