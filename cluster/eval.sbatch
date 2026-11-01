#!/bin/bash
#SBATCH --job-name=cartpole_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=eval_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=edisonggacc@gmail.com
# Usage (from the repo root):
#   CONDA_ENV=cartpole-gpt CKPT=~/data/runs/cartpole_1 DATA=~/data/cartpole_lqr sbatch cluster/eval.sbatch
#   OLD=~/data/runs/old216696 ...      also evaluate a second checkpoint dir for comparison
#   DRY=1 bash cluster/eval.sbatch     print the commands without running them
#
# Every test of the old repo on one or two checkpoints, results under $OUT
# (default $CKPT/eval), one summary at the end ($OUT/summary.txt):
#   closed loop, 16 rig starts: ideal force (angle and strict criteria), rig
#     motor with friction compensation, rig motor with back-EMF only
#   the old grid_results.csv sweep (792 plants): strict/no track as the old
#     CSV, angle/rail, rig motor
#   20 sampled plants x 20 starts, in and out of distribution
#   in-context error vs prefix length 1/5/10/25/50, ID and OOD test sets
# Needs a GPU: on CPU the 792-plant sweep alone is about 11 hours.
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
cd "${REPO:-${SLURM_SUBMIT_DIR:-.}}" || exit 1    # submit from the repo root, or set REPO
CKPT=${CKPT:-$HOME/data/runs/cartpole_1}
DATA=${DATA:-$HOME/data/cartpole_lqr}
OUT=${OUT:-$CKPT/eval}
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

run() {  # name, eval.py args...
    local name=$1; shift
    if [ -n "$DRY" ]; then echo "python eval.py $* --out $DIR/$name.csv"; return; fi
    python eval.py "$@" --out "$DIR/$name.csv" > "$DIR/$name.log" 2>&1 || echo "FAILED: $name (see $DIR/$name.log)"
    echo "$TAG $name: $(grep -E '^SUCCESS|in-context \(' "$DIR/$name.log" | head -1)"
}

evaluate() {  # checkpoint dir, tag
    local ck=$1; TAG=$2; DIR=$OUT/$TAG; mkdir -p "$DIR"
    run rig_ideal_angle          --checkpoint "$ck"
    run rig_ideal_strict         --checkpoint "$ck" --criterion strict --track none
    run rig_motor_full           --checkpoint "$ck" --actuator motor --comp full
    run rig_motor_bemf           --checkpoint "$ck" --actuator motor --comp bemf
    run sweep_strict_notrack     --checkpoint "$ck" --systems sweep --criterion strict --track none
    run sweep_angle_rail         --checkpoint "$ck" --systems sweep
    run sweep_motor_full         --checkpoint "$ck" --systems sweep --actuator motor --comp full
    run sampled_id               --checkpoint "$ck" --systems id --n 20
    run sampled_ood              --checkpoint "$ck" --systems ood --n 20
    run incontext_id             --checkpoint "$ck" --incontext "$DATA" --dist id
    run incontext_ood            --checkpoint "$ck" --incontext "$DATA" --dist ood
}

[ -n "$DRY" ] || mkdir -p "$OUT"
evaluate "$CKPT" new | tee -a "$OUT/summary.txt"
if [ -n "$OLD" ]; then evaluate "$OLD" old | tee -a "$OUT/summary.txt"; fi
if [ -z "$DRY" ]; then
    for f in "$OUT"/*/incontext_*.log; do echo "== $f"; sed -n '/=== in-context/,/results written/p' "$f"; done >> "$OUT/summary.txt"
    echo "summary: $OUT/summary.txt"
fi
