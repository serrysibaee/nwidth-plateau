#!/usr/bin/env bash
# Run a manifest of training commands, several at a time on each GPU.
#
#   bash scripts/launch.sh manifest.txt --gpus 0-7 --per-gpu 4
#   bash scripts/launch.sh manifest.txt --cpu --per-gpu 4      # laptop or CI, no GPU
#
# Each manifest line is one shell command (lines starting with # are skipped). Lines are
# dealt round-robin to (number of GPUs x per-gpu) workers; each worker runs its lines one
# after another with CUDA_VISIBLE_DEVICES set to its GPU. A finished run skips itself
# and a killed run resumes from its checkpoint, so relaunching the same manifest
# continues where it stopped. Logs go to $NW_ROOT/logs/<manifest name>/, and failed
# commands are listed in failed.txt there.
set -uo pipefail

manifest=""
gpus="0"
per_gpu=1
cpu=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) gpus="$2"; shift 2 ;;
    --per-gpu) per_gpu="$2"; shift 2 ;;
    --cpu) cpu=1; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) manifest="$1"; shift ;;
  esac
done
[[ -n "$manifest" && -f "$manifest" ]] || { echo "manifest not found: '$manifest'" >&2; exit 1; }
: "${NW_ROOT:?set NW_ROOT first}"

expand_gpus() {  # "0-3,6" -> "0 1 2 3 6"
  local out=() part i
  IFS=',' read -ra parts <<< "$1"
  for part in "${parts[@]}"; do
    if [[ "$part" == *-* ]]; then
      for ((i=${part%-*}; i<=${part#*-}; i++)); do out+=("$i"); done
    else
      out+=("$part")
    fi
  done
  echo "${out[@]}"
}

manifest="$(cd "$(dirname "$manifest")" && pwd)/$(basename "$manifest")"
read -ra gpu_list <<< "$(expand_gpus "$gpus")"
[[ $cpu -eq 1 ]] && gpu_list=("cpu")
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
name="$(basename "$manifest")"
logdir="$NW_ROOT/logs/${name%.*}"
mkdir -p "$logdir"
: > "$logdir/failed.txt"

n_slots=$(( ${#gpu_list[@]} * per_gpu ))
n_runs=$(grep -cvE '^\s*(#|$)' "$manifest" || true)
echo "$n_runs runs on $n_slots workers (${gpu_list[*]} x $per_gpu); logs in $logdir"

slot=0
for g in "${gpu_list[@]}"; do
  for ((k=0; k<per_gpu; k++)); do
    (
      [[ "$g" != "cpu" ]] && export CUDA_VISIBLE_DEVICES="$g"
      grep -vE '^\s*(#|$)' "$manifest" | awk -v n="$n_slots" -v s="$slot" '(NR-1) % n == s' |
      while IFS= read -r cmd; do
        echo "[$(date '+%F %T')] $cmd" >> "$logdir/worker$slot.log"
        if ! bash -c "$cmd" >> "$logdir/worker$slot.log" 2>&1; then
          echo "$cmd" >> "$logdir/failed.txt"
        fi
      done
    ) &
    slot=$((slot + 1))
  done
done
wait

n_failed=$(grep -c . "$logdir/failed.txt" || true)
echo "finished: $n_failed failed (see $logdir/failed.txt)"
[[ "$n_failed" -eq 0 ]]
