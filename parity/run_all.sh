#!/usr/bin/env bash
# Whole plant parity check from WSL: Python in the repo's .venv, MATLAB on the
# Windows side (R2026a at D:\, override with MATLAB=/path/to/matlab.exe).
#   bash parity/run_all.sh            all modes
#   bash parity/run_all.sh A B_volt   only these modes (cases and Python are always rebuilt)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MATLAB=${MATLAB:-/mnt/d/bin/matlab.exe}
MODES=("$@")
[ ${#MODES[@]} -eq 0 ] && MODES=(A B_volt_file B_volt B_damping B_sat B_limits B_sim)

$PY parity/make_cases.py
$PY parity/run_python.py

list=$(printf "'%s'," "${MODES[@]}"); list=${list%,}
"$MATLAB" -batch "addpath('$(wslpath -w parity)'); for m = {$list}, run_matlab(m{1}); end" 2>&1 \
  | grep -v -E "change notification|^\[?> In |^In addpath|^\]?\s*$" || true

for m in "${MODES[@]}"; do
  echo
  $PY parity/compare.py --mode "$m"
done

# the figures parity/README.md shows (only when their modes were run)
mkdir -p parity/figures
for f in free_swing_A replay_A free_swing_B_volt step_B_sim; do
  if [ -f "parity/out/plots/$f.png" ]; then cp "parity/out/plots/$f.png" parity/figures/; fi
done
