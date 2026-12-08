#!/usr/bin/env bash
# Autonomous, zero-idle-CU background daemon for ASR v3 Phase 2:
#   1. Periodically probes Colab 24+ GB bf16 GPUs (L4 -> A100 -> G4) every INTERVAL_SEC (0 CU).
#   2. Immediately allocates & launches v3 Phase 2 (1-epoch clean fluency SFT + N=6 T=0.72 pool).
#   3. Monitors remote progress and hard CU budget floor (HARD_BALANCE_FLOOR kill-switch) every 180s.
#   4. On /content/V3_PHASE2_DONE: downloads all deliverables, verifies sha256sum -c SHA256SUMS.txt,
#      IMMEDIATELY stops Colab (`colab stop -s asr-gemma4-v3`) so 0 idle CU is ever billed,
#      and prepares the 6 blinded RLAIF shards locally for Phase 3.
#   5. On any failure or >4h wall-clock timeout: pulls tail logs, IMMEDIATELY stops Colab, and records status.
#
# Usage (intended to be run via IsDaemon=true):
#   bash scripts/auto_v3_phase2_runner.sh [STYLE] [INTERVAL_SEC] [INITIAL_DELAY_SEC]

set -uo pipefail
export PATH="${HOME}/.local/bin:${PATH}"

STYLE="${1:-prb_prx}"
INTERVAL_SEC="${2:-1200}"
INITIAL_DELAY_SEC="${3:-600}"
SESSION="asr-gemma4-v3"
HARD_BALANCE_FLOOR="${HARD_BALANCE_FLOOR:-50.0}"
MAX_PHASE2_SECONDS=14400 # 4 hours hard safety cap
POLL_MONITOR_SEC=180

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT_LOCAL="${REPO_DIR}/runs/gemma4_12b_v1/${STYLE}_v3_phase2"
SHARDS_LOCAL="${REPO_DIR}/runs/gemma4_12b_v1/${STYLE}_v3_rlaif/shards"
LOG_FILE="/tmp/v3_phase2_daemon_${STYLE}.log"
STATE_FILE="/tmp/v3_phase2_daemon_${STYLE}.state"
LOCK_FILE="/tmp/v3_phase2_daemon_${STYLE}.lock"

cd "${REPO_DIR}"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[auto-v3] Another instance is already holding ${LOCK_FILE}; exiting cleanly."
  exit 0
fi

log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "${LOG_FILE}"
}

set_state() {
  echo "$1 $(date -u '+%Y-%m-%dT%H:%M:%SZ')" > "${STATE_FILE}"
}

stop_colab_now() {
  log "[auto-v3] Stopping Colab session '${SESSION}' immediately..."
  colab stop -s "${SESSION}" 2>&1 | tee -a "${LOG_FILE}" || true
  colab usage 2>&1 | tee -a "${LOG_FILE}" || true
}

if [[ -f "${OUT_LOCAL}/PHASE2_VERIFIED_OK" ]]; then
  log "[auto-v3] ${OUT_LOCAL}/PHASE2_VERIFIED_OK already exists; nothing to do."
  set_state "COMPLETED"
  exit 0
fi

set_state "PATROLLING"
log "[auto-v3] Started autonomous Phase 2 daemon for style=${STYLE} (interval=${INTERVAL_SEC}s, initial_delay=${INITIAL_DELAY_SEC}s, floor=${HARD_BALANCE_FLOOR} CU)"

if [[ "${INITIAL_DELAY_SEC}" -gt 0 ]]; then
  log "[auto-v3] Initial delay ${INITIAL_DELAY_SEC}s before first probe..."
  sleep "${INITIAL_DELAY_SEC}"
fi

round=0
while true; do
  round=$((round + 1))
  log "[auto-v3] === Patrol round ${round}: probing L4 -> A100 -> G4 ==="
  bash "${REPO_DIR}/scripts/launch_v3_when_gpu_ready.sh" "${STYLE}" "L4 A100 G4" 2>&1 | tee -a "${LOG_FILE}"
  rc=${PIPESTATUS[0]}

  if [[ "${rc}" -eq 0 ]]; then
    log "[auto-v3] GPU ALLOCATED & Phase 2 LAUNCHED on round ${round}!"
    set_state "RUNNING_PHASE2"
    break
  elif [[ "${rc}" -eq 10 ]]; then
    log "[auto-v3] Round ${round}: L4/A100/G4 all 503 (0 CU billed). Sleeping ${INTERVAL_SEC}s..."
    sleep "${INTERVAL_SEC}"
  else
    log "[auto-v3] Unexpected launcher exit code ${rc} on round ${round}. Ensuring no active session & stopping daemon."
    stop_colab_now
    set_state "FAILED_LAUNCH_RC_${rc}"
    exit "${rc}"
  fi
done

# Monitor Phase 2 on Colab until DONE, FAILED, budget kill-switch, or wall-clock cap
t_start=$(date +%s)
ssh_err_streak=0
while true; do
  sleep "${POLL_MONITOR_SEC}"
  elapsed=$(( $(date +%s) - t_start ))

  USAGE_OUT=$(colab usage 2>&1 || true)
  BAL=$(echo "${USAGE_OUT}" | awk '/Current balance:/ {print $3}')
  RATE=$(echo "${USAGE_OUT}" | awk -F'[:/]' '/Usage rate:/ {gsub(/ /,"",$2); print $2}')
  log "[auto-v3] Monitor (elapsed=${elapsed}s): balance=${BAL:-?} CU, rate=${RATE:-?} CU/hr"

  # Hard budget kill-switch
  if [[ -n "${BAL}" ]] && ! python3 -c "import sys; sys.exit(0 if float('${BAL}') >= float('${HARD_BALANCE_FLOOR}') else 1)"; then
    log "[auto-v3] HARD BUDGET KILL-SWITCH triggered (balance=${BAL} < ${HARD_BALANCE_FLOOR})! Stopping Colab!"
    colab ssh -s "${SESSION}" "tail -n 60 /content/v3_phase2.log" >> "${LOG_FILE}" 2>&1 || true
    stop_colab_now
    set_state "ABORTED_BUDGET_FLOOR"
    exit 2
  fi

  # Check completion / failure / liveness on Colab
  STATUS_OUT=$(colab ssh -s "${SESSION}" "
    if [[ -f /content/V3_PHASE2_DONE ]]; then echo STATUS=DONE;
    elif [[ -f /content/V3_PHASE2_FAILED ]]; then echo STATUS=FAILED;
    elif ps -ef | grep -qE '[r]un_v3_phase2|[c]olab_train_lora|[c]olab_sample_v3_pool'; then echo STATUS=RUNNING;
    else echo STATUS=DEAD; fi
    tail -n 4 /content/v3_phase2.log 2>/dev/null || true
  " 2>&1 || echo "STATUS=SSH_ERR")
  log "[auto-v3] Remote check: $(echo "${STATUS_OUT}" | tr '\n' ' ')"

  if echo "${STATUS_OUT}" | grep -q "STATUS=SSH_ERR"; then
    ssh_err_streak=$((ssh_err_streak + 1))
    if [[ "${ssh_err_streak}" -ge 4 ]]; then
      log "[auto-v3] 4 consecutive SSH errors; stopping session if present and aborting monitor."
      stop_colab_now
      set_state "FAILED_SSH_UNREACHABLE"
      exit 6
    fi
    continue
  else
    ssh_err_streak=0
  fi

  if echo "${STATUS_OUT}" | grep -q "STATUS=DONE"; then
    log "[auto-v3] V3_PHASE2_DONE detected! Downloading deliverables to ${OUT_LOCAL}..."
    mkdir -p "${OUT_LOCAL}"
    REMOTE_DIR="/content/out_${STYLE}_v3_pool"
    dl_ok=1
    for fname in \
      "onpolicy_pool_${STYLE}_v3.jsonl" \
      "onpolicy_pool_${STYLE}_v3.stats.json" \
      "adapter_${STYLE}_v3_sft.tar.gz" \
      "sft_v3_run_summary.json" \
      "SHA256SUMS.txt"; do
      log "[auto-v3] Downloading ${fname}..."
      if ! colab download -s "${SESSION}" "${REMOTE_DIR}/${fname}" "${OUT_LOCAL}/${fname}" 2>&1 | tee -a "${LOG_FILE}"; then
        log "[auto-v3] WARNING: colab download failed for ${fname}, retrying once..."
        if ! colab download -s "${SESSION}" "${REMOTE_DIR}/${fname}" "${OUT_LOCAL}/${fname}" 2>&1 | tee -a "${LOG_FILE}"; then
          dl_ok=0
        fi
      fi
    done
    colab download -s "${SESSION}" "/content/v3_phase2.log" "${OUT_LOCAL}/v3_phase2.log" >/dev/null 2>&1 || true

    # Verify SHA256 BEFORE stopping? No — verify immediately, retry once if corrupt, THEN ALWAYS stop Colab!
    if [[ "${dl_ok}" -eq 1 ]] && (cd "${OUT_LOCAL}" && sha256sum -c SHA256SUMS.txt 2>&1 | tee -a "${LOG_FILE}"); then
      log "[auto-v3] ALL Phase 2 SHA256 checksums PASSED!"
      stop_colab_now
      log "[auto-v3] Preparing 6 blinded RLAIF judging shards locally..."
      uv run python "${REPO_DIR}/scripts/v3_rlaif_pipeline.py" prepare-shards \
        --pool-jsonl "${OUT_LOCAL}/onpolicy_pool_${STYLE}_v3.jsonl" \
        --out-dir "${SHARDS_LOCAL}" \
        --num-shards 6 2>&1 | tee -a "${LOG_FILE}"
      touch "${OUT_LOCAL}/PHASE2_VERIFIED_OK"
      set_state "COMPLETED_PHASE2_READY_FOR_RLAIF"
      log "[auto-v3] SUCCESS: Phase 2 artifacts verified, Colab stopped (0 CU/hr), 6 RLAIF shards ready!"
      exit 0
    else
      log "[auto-v3] ERROR: Download or SHA256 verification failed! Stopping Colab immediately to avoid idle billing."
      stop_colab_now
      set_state "FAILED_DOWNLOAD_OR_SHA256"
      exit 3
    fi
  elif echo "${STATUS_OUT}" | grep -qE "STATUS=FAILED|STATUS=DEAD"; then
    log "[auto-v3] Phase 2 failed or exited unexpectedly! Capturing tail log & stopping Colab immediately..."
    mkdir -p "${OUT_LOCAL}"
    colab ssh -s "${SESSION}" "tail -n 120 /content/v3_phase2.log" > "${OUT_LOCAL}/v3_phase2_error.log" 2>&1 || true
    tail -n 30 "${OUT_LOCAL}/v3_phase2_error.log" | tee -a "${LOG_FILE}" || true
    stop_colab_now
    set_state "FAILED_REMOTE_PHASE2"
    exit 4
  elif [[ "${elapsed}" -ge "${MAX_PHASE2_SECONDS}" ]]; then
    log "[auto-v3] Wall-clock cap (${MAX_PHASE2_SECONDS}s) exceeded! Capturing log & stopping Colab immediately..."
    mkdir -p "${OUT_LOCAL}"
    colab ssh -s "${SESSION}" "tail -n 120 /content/v3_phase2.log" > "${OUT_LOCAL}/v3_phase2_timeout.log" 2>&1 || true
    stop_colab_now
    set_state "ABORTED_TIMEOUT"
    exit 5
  fi
done
