#!/usr/bin/env bash
set -euo pipefail

: "${CONTROLLER_URL:?set CONTROLLER_URL to the trusted controller HTTPS/private-VPN address}"
: "${CONTROLLER_TOKEN:?set the scoped controller token}"
: "${HTK_INSTANCE_SLOT:?set HTK_INSTANCE_SLOT (Vast fleet manager does this)}"

GPUS_PER_INSTANCE="${GPUS_PER_INSTANCE:-8}"
CUDA_ARCH="${CUDA_ARCH:-sm_120}"
MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-0}"
JOB_POLL_SEC="${JOB_POLL_SEC:-45.0}"
SELFTEST="${SELFTEST:-1}"
RUN_LABEL="${RUN_LABEL:-vast_${HTK_INSTANCE_SLOT}_$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_DIR="logs/${RUN_LABEL}"
mkdir -p "$LOG_DIR"
SELFTEST_SNAPSHOT="frozen/job_snapshot.json"

if [ ! -s "$SELFTEST_SNAPSHOT" ]; then
  echo "ERROR: worker bundle is missing $SELFTEST_SNAPSHOT; refusing to start before CUDA compilation" >&2
  exit 3
fi

DETECTED_GPUS=$(python3 - <<'PY'
import pycuda.driver as drv
drv.init()
print(drv.Device.count())
PY
)
if [ "$DETECTED_GPUS" -ne "$GPUS_PER_INSTANCE" ]; then
  echo "ERROR: expected exactly $GPUS_PER_INSTANCE visible GPUs, detected $DETECTED_GPUS" >&2
  exit 2
fi

if [ "$SELFTEST" = "1" ]; then
  echo "Running exact kernel/nonce/Keccak self-test on all 8 GPUs..."
  selftest_pids=()
  for LOCAL_GPU in $(seq 0 $((GPUS_PER_INSTANCE - 1))); do
    CUDA_VISIBLE_DEVICES="$LOCAL_GPU" python3 selftest_live_runtime.py \
      --snapshot "$SELFTEST_SNAPSHOT" --gpu 0 --arch "$CUDA_ARCH" \
      > "$LOG_DIR/selftest_gpu${LOCAL_GPU}.log" 2>&1 &
    selftest_pids+=("$!")
  done
  selftest_status=0
  for pid in "${selftest_pids[@]}"; do
    if ! wait "$pid"; then
      selftest_status=1
    fi
  done
  if [ "$selftest_status" -ne 0 ]; then
    echo "ERROR: at least one GPU self-test failed; refusing to mine" >&2
    exit 3
  fi
  echo "All 8 GPU self-tests passed."
fi

pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
}
trap cleanup INT TERM EXIT

for LOCAL_GPU in $(seq 0 $((GPUS_PER_INSTANCE - 1))); do
  WORKER_LABEL="vast-${HTK_INSTANCE_SLOT}-gpu-${LOCAL_GPU}"
  LOG_FILE="$LOG_DIR/${WORKER_LABEL}.log"
  echo "Starting $WORKER_LABEL -> $LOG_FILE"
  CUDA_VISIBLE_DEVICES="$LOCAL_GPU" GPU_ID=0 WORKER_LABEL="$WORKER_LABEL" \
    CUDA_ARCH="$CUDA_ARCH" MAX_RUNTIME_SEC="$MAX_RUNTIME_SEC" JOB_POLL_SEC="$JOB_POLL_SEC" \
    python3 htk_gpu_worker.py > "$LOG_FILE" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
trap - EXIT
cleanup
echo "All 8 workers stopped; status=$status"
exit "$status"
