#!/usr/bin/env bash
# Continuous unified-memory guard for Muse-Glimmer-1.5 TensorFold.
set -Eeuo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."

MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-40}"
MIN_FREE_MIB="${MUSE_TENSORFOLD_MIN_FREE_MIB:-32768}"
RUNTIME_FREE_MIB="${MUSE_TENSORFOLD_RUNTIME_FREE_MIB:-4096}"
INTERVAL="${MUSE_GUARD_INTERVAL_S:-2}"
START_GRACE_S="${MUSE_TENSORFOLD_GUARD_GRACE_S:-300}"
LOG="${MUSE_GUARD_LOG:-$PWD/logs/memory-guard.log}"
MODE="${1:-daemon}"
ACTION="${MUSE_MEMORY_GUARD_ACTION:-stop}"
FAIL_CLOSED="${MUSE_MEMORY_GUARD_FAIL_CLOSED:-1}"
RESTART_WAIT_S="${MUSE_MEMORY_GUARD_RESTART_WAIT_S:-300}"
COOLDOWN_S="${MUSE_MEMORY_GUARD_COOLDOWN_S:-60}"
MEMINFO="${MUSE_MEMINFO_PATH:-/proc/meminfo}"
PID_FILE="${MUSE_GUARD_PID_FILE:-$PWD/.cache/memory.guard.pid}"

mkdir -p "$(dirname "$LOG")" "$(dirname "$PID_FILE")"

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"
}

mem_available_mib() {
  if [[ -n "${MUSE_HOST_AVAILABLE_MIB:-}" ]]; then
    printf '%s\n' "$MUSE_HOST_AVAILABLE_MIB"
    return 0
  fi
  if [[ ! -r "$MEMINFO" ]]; then
    return 2
  fi
  awk '/^MemAvailable:/ {printf "%d", $2 / 1024; found=1} END {if (!found) exit 2}' "$MEMINFO"
}

mem_available_gib() {
  local mib
  mib=$(mem_available_mib) || return $?
  printf '%d' "$((mib / 1024))"
}

device_free_mib() {
  if [[ -n "${MUSE_DEVICE_FREE_MIB:-}" ]]; then
    printf '%s\n' "$MUSE_DEVICE_FREE_MIB"
    return 0
  fi
  python3 - <<'PY'
import ctypes
import glob

candidates = sorted(glob.glob('/usr/local/cuda*/lib64/libcudart.so*'), reverse=True)
candidates.append('libcudart.so')
for candidate in candidates:
    try:
        lib = ctypes.CDLL(candidate)
        lib.cudaMemGetInfo.restype = ctypes.c_int
        lib.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        free = ctypes.c_size_t()
        total = ctypes.c_size_t()
        if lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0:
            print(free.value // (1024 * 1024))
            raise SystemExit(0)
    except OSError:
        pass
raise SystemExit(2)
PY
}

PRESSURE_REASON=""

pressure() {
  local avail_mib avail_gib free rc

  if ! avail_mib=$(mem_available_mib); then
    rc=$?
    if [[ "$FAIL_CLOSED" == 1 ]]; then
      PRESSURE_REASON="BLOCK host memory probe unavailable (MemAvailable)"
      return 1
    fi
    log "WARN host memory probe unavailable; continuing because MUSE_MEMORY_GUARD_FAIL_CLOSED=0"
  else
    avail_gib=$((avail_mib / 1024))
    if (( avail_gib < MIN_AVAIL_GIB)); then
      PRESSURE_REASON="BLOCK host MemAvailable=${avail_gib}GiB threshold=${MIN_AVAIL_GIB}GiB"
      return 1
    fi
  fi

  if [[ "${MUSE_DEVICE_MEMORY_GUARD:-1}" == 1 ]]; then
    free_threshold="$MIN_FREE_MIB"
    [[ "$MODE" == once ]] || free_threshold="$RUNTIME_FREE_MIB"
    set +e
    free=$(device_free_mib)
    rc=$?
    set -e
    if (( rc != 0 )) || [[ ! "$free" =~ ^[0-9]+$ ]]; then
      if [[ "$FAIL_CLOSED" == 1 ]]; then
        PRESSURE_REASON="BLOCK CUDA device-free probe unavailable; threshold=${MIN_FREE_MIB}MiB"
        return 1
      fi
      log "WARN CUDA device-free probe unavailable; continuing because MUSE_MEMORY_GUARD_FAIL_CLOSED=0"
    elif (( free < free_threshold)); then
      PRESSURE_REASON="BLOCK device-free=${free}MiB threshold=${free_threshold}MiB"
      return 1
    fi
  fi

  PRESSURE_REASON=""
  return 0
}

cleanup_pid() {
  if [[ -s "$PID_FILE" ]] && [[ "$(cat "$PID_FILE" 2>/dev/null || true)" == "$$" ]]; then
    rm -f "$PID_FILE"
  fi
}

case "$ACTION" in
  stop|stop-restart) ;;
  *) echo "MUSE_MEMORY_GUARD_ACTION must be stop or stop-restart (got '$ACTION')" >&2; exit 2 ;;
esac

case "$MODE" in
  once)
    if pressure; then
      exit 0
    fi
    printf '%s\n' "$PRESSURE_REASON" >&2
    exit 1
    ;;
  daemon|watch)
    mkdir -p "$(dirname "$PID_FILE")"
    echo "$$" > "$PID_FILE"
    trap cleanup_pid EXIT
    trap 'cleanup_pid; exit 143' TERM
    trap 'cleanup_pid; exit 130' INT

    log "guard start host>=${MIN_AVAIL_GIB}GiB startup-device>=${MIN_FREE_MIB}MiB runtime-device>=${RUNTIME_FREE_MIB}MiB grace=${START_GRACE_S}s interval=${INTERVAL}s action=${ACTION} fail_closed=${FAIL_CLOSED}"
    LAST_REASON=""
    started_at=$(date +%s)
    while :; do
      now=$(date +%s)
      if (( now - started_at < START_GRACE_S)); then
        sleep "$INTERVAL"
        continue
      fi
      if pressure; then
        if [[ -n "$LAST_REASON" ]]; then
          log "pressure cleared"
        fi
        LAST_REASON=""
      else
        if [[ "$LAST_REASON" != "$PRESSURE_REASON" ]]; then
          log "$PRESSURE_REASON"
          LAST_REASON="$PRESSURE_REASON"
        fi

        log "stopping TensorFold to release unified memory"
        MUSE_STOP_KEEP_GUARD=1 ./stop.sh >>"$LOG" 2>&1 || true

        if [[ "$ACTION" == "stop" ]]; then
          cleanup_pid
          exit 0
        fi

        log "stop-restart waiting up to ${RESTART_WAIT_S}s for memory to recover; cooldown=${COOLDOWN_S}s"
        waited=0
        recovered=0
        while (( waited < RESTART_WAIT_S)); do
          sleep "$INTERVAL"
          waited=$((waited + INTERVAL))
          if pressure; then
            recovered=1
            break
          fi
        done

        if (( recovered == 1)); then
          sleep "$COOLDOWN_S"
          if pressure; then
            log "memory recovered; restarting TensorFold"
            exec env MUSE_STOP_KEEP_GUARD=1 ./start.sh restart >>"$LOG" 2>&1
          fi
        fi

        log "memory did not recover within ${RESTART_WAIT_S}s; guard exiting"
        cleanup_pid
        exit 0
      fi
      sleep "$INTERVAL"
    done
    ;;
  *)
    echo "usage: $0 {once|daemon|watch}" >&2
    exit 2
    ;;
esac
