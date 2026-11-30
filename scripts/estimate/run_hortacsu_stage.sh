#!/usr/bin/env bash
# Run the Hortaçsu stage to completion, restarting it whenever the chain in progress pushes
# resident memory past RSS_LIMIT_GB. The stage skips chains already in its CSV, so a restart
# costs at most the chain in progress, and each restart releases the memory the sampler
# accumulates across chains (10+ GB over five chains, on a machine with 15).
#
#   bash scripts/estimate/run_hortacsu_stage.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
JULIA="${JULIA:-julia}"; RSS_LIMIT_GB="${RSS_LIMIT_GB:-9}"; MAX_RESTARTS="${MAX_RESTARTS:-40}"
LOG="$ROOT/work/run_logs/hortacsu_stage_$(date +%Y%m%d).log"
mkdir -p "$ROOT/work/run_logs"
for attempt in $(seq 1 "$MAX_RESTARTS"); do
  echo "=== attempt $attempt $(date '+%F %T') ===" >> "$LOG"
  "$JULIA" --project=. scripts/estimate/hortacsu_stage.jl >> "$LOG" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    rss=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ')
    if [ -n "$rss" ] && [ "$rss" -gt $(( RSS_LIMIT_GB * 1024 * 1024 )) ]; then
      echo "=== $(date '+%F %T') rss $(( rss / 1024 )) MB > ${RSS_LIMIT_GB} GB; restarting ===" >> "$LOG"
      kill "$pid"; sleep 20; kill -9 "$pid" 2>/dev/null
      break
    fi
    sleep 60
  done
  wait "$pid"; rc=$?
  if grep -q "HORTACSU STAGE DONE" "$LOG" && [ "$rc" -eq 0 ]; then
    echo "=== stage complete $(date '+%F %T') ===" >> "$LOG"; exit 0
  fi
  sleep 10
done
echo "=== gave up after $MAX_RESTARTS attempts ===" >> "$LOG"; exit 1
