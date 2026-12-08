#!/usr/bin/env bash
# Periodically probe Colab 24+ GB bf16 GPUs (L4 -> A100 -> G4) and immediately start ASR v3 Phase 2
# once recovered. Exits 0 the instant Phase 2 is confirmed running, or non-zero on unexpected error.
#
# Usage:
#   bash scripts/patrol_v3_gpu.sh [STYLE] [INTERVAL_SEC] [MAX_ROUNDS] [INITIAL_DELAY_SEC]

set -uo pipefail

STYLE="${1:-prb_prx}"
INTERVAL_SEC="${2:-1200}"
MAX_ROUNDS="${3:-24}"
INITIAL_DELAY_SEC="${4:-1200}"
LOG_FILE="/tmp/v3_gpu_patrol.log"

log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "${LOG_FILE}"
}

log "[patrol] Started GPU recovery patrol for style=${STYLE} (interval=${INTERVAL_SEC}s, max_rounds=${MAX_ROUNDS}, initial_delay=${INITIAL_DELAY_SEC}s)"

if [[ "${INITIAL_DELAY_SEC}" -gt 0 ]]; then
  log "[patrol] Sleeping ${INITIAL_DELAY_SEC}s before next probe..."
  sleep "${INITIAL_DELAY_SEC}"
fi

for ((round=1; round<=MAX_ROUNDS; round++)); do
  log "[patrol] === Round ${round}/${MAX_ROUNDS}: probing L4 -> A100 -> G4 ==="
  bash scripts/launch_v3_when_gpu_ready.sh "${STYLE}" 2>&1 | tee -a "${LOG_FILE}"
  rc=${PIPESTATUS[0]}
  if [[ "${rc}" -eq 0 ]]; then
    log "[patrol] SUCCESS on round ${round}: GPU allocated and ${STYLE} v3 Phase 2 is RUNNING!"
    exit 0
  elif [[ "${rc}" -eq 10 ]]; then
    log "[patrol] Round ${round}: all 24+ GB GPUs still 503 (0 CU billed)."
    if [[ "${round}" -lt "${MAX_ROUNDS}" ]]; then
      log "[patrol] Sleeping ${INTERVAL_SEC}s until round $((round + 1))..."
      sleep "${INTERVAL_SEC}"
    fi
  else
    log "[patrol] UNEXPECTED EXIT CODE ${rc} on round ${round}; stopping patrol for manual inspection."
    exit "${rc}"
  fi
done

log "[patrol] Completed ${MAX_ROUNDS} rounds without GPU allocation (0 CU billed). Exiting with code 10."
exit 10
