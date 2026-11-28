#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/d/LatentState-assets/retrostar-reproduction
RUN_BASE=${RUN_BASE:-"$ROOT/runs/full-190-checkpoint"}
SRC="$ROOT/source"
PYTHON=/home/USER/retrostar-reproduction/env-copied/bin/python
export PYTHONPATH="$SRC:$SRC/retro_star/packages/mlp_retrosyn:$SRC/retro_star/packages/rdchiral"
export PYTHONHASHSEED=1234 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/USER/retrostar-reproduction
mkdir -p "$RUN_BASE"
cd "$SRC"
"$PYTHON" "$ROOT/verify_source.py" > "$RUN_BASE/source-check-before.json"
"$PYTHON" "$ROOT/verify_environment.py" > "$RUN_BASE/environment-check.json"
df -B1 /mnt/d > "$RUN_BASE/disk-before.txt"
free -b > "$RUN_BASE/memory-before.txt"
for method in retrostar retrostar0; do
  RUN="$RUN_BASE/$method"
  mkdir -p "$RUN/results"
  if [ -f "$RUN/results/plan.pkl" ] && [ -f "$RUN/exit-code.txt" ] && [ "$(cat "$RUN/exit-code.txt")" = 0 ]; then continue; fi
  if [ "$method" = retrostar ]; then value_flag=(--use_value_fn); else value_flag=(); fi
  available=$(df -B1 --output=avail /mnt/d | tail -n 1)
  memory=$(free -b | awk '/^Mem:/ {print $7}')
  if [ "$available" -lt 2147483648 ] || [ "$memory" -lt 2147483648 ]; then
    printf 'Resource limit before %s: disk=%s ram=%s\n' "$method" "$available" "$memory" > "$RUN/stopped-resource.txt"
    exit 2
  fi
  printf '%q ' "$PYTHON" "$ROOT/checkpoint_plan.py" "${value_flag[@]}" --gpu -1 --seed 1234 --iterations 500 --expansion_topk 50 --result_folder "$RUN/results" > "$RUN/command.txt"
  printf '\n' >> "$RUN/command.txt"
  if [ ! -f "$RUN/started-at.txt" ]; then date -Is > "$RUN/started-at.txt"; fi
  date -Is >> "$RUN/launches.log"
  set +e
  /usr/bin/time -v "$PYTHON" "$ROOT/checkpoint_plan.py" "${value_flag[@]}" --gpu -1 --seed 1234 --iterations 500 --expansion_topk 50 --result_folder "$RUN/results" >> "$RUN/stdout.log" 2>> "$RUN/stderr.log" &
  job=$!
  while kill -0 "$job" 2>/dev/null; do
    sleep 30
    available=$(df -B1 --output=avail /mnt/d | tail -n 1)
    memory=$(free -b | awk '/^Mem:/ {print $7}')
    printf '%s disk_available=%s memory_available=%s\n' "$(date -Is)" "$available" "$memory" >> "$RUN/resources.log"
    if [ "$available" -lt 2147483648 ] || [ "$memory" -lt 1073741824 ]; then
      printf 'Resource limit during %s: disk=%s ram=%s\n' "$method" "$available" "$memory" > "$RUN/stopped-resource.txt"
      kill -TERM "$job" 2>/dev/null
      break
    fi
  done
  wait "$job"
  status=$?
  set -e
  printf '%s\n' "$status" > "$RUN/exit-code.txt"
  date -Is > "$RUN/finished-at.txt"
  if [ -f plan.log ]; then cp plan.log "$RUN/plan.log"; fi
  if [ "$status" -ne 0 ]; then exit "$status"; fi
  if [ ! -f "$RUN/results/plan.pkl" ]; then exit 3; fi
  "$PYTHON" "$ROOT/verify_source.py" > "$RUN/source-check-after.json"
done
