#!/usr/bin/env bash
# Continuous unified-memory guard for Muse-Glimmer-1.5 TensorFold.
set -Eeuo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."

MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-40}"
MIN_FREE_MIB="${MUSE_TENSORFOLD_MIN_FREE_MIB:-32768}"
INTERVAL="${MUSE_GUARD_INTERVAL_S:-2}"
LOG="${MUSE_GUARD_LOG:-$PWD/logs/memory-guard.log}"
MODE="${1:-daemon}"

mkdir -p "$(dirname "$LOG")"

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$LOG"
}

mem_available_gib() {
  awk '/^MemAvailable:/ {printf "%d", $2 / 1048576}' /proc/meminfo
}

device_free_mib() {
  python3 - <<'PY'
import ctypes, glob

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

pressure() {
  local avail free rc
  avail=$(mem_available_gib)

  if (( avail < MIN_AVAIL_GIB)); then
    log "BLOCK host MemAvailable=${avail}GiB threshold=${MIN_AVAIL_GIB}GiB"
    return 1
  fi

  if [[ "${MUSE_DEVICE_MEMORY_GUARD:-1}" == 1 ]]; then
    set +e
    free=$(device_free_mib)
    rc=$?
    set -e
    if (( rc == 0 && free < MIN_FREE_MIB)); then
      log "BLOCK device-free=${free}MiB threshold=${MIN_FREE_MIB}MiB"
      return 1
    fi
  fi

  return 0
}

case "$MODE" in
  once)
    pressure
    exit $?
    ;;
  daemon|watch)
    log "guard start host>=${MIN_AVAIL_GIB}GiB device>=${MIN_FREE_MIB}MiB interval=${INTERVAL}s"
    while sleep "$INTERVAL"; do
      if ! pressure; then
        log "stopping TensorFold to release unified memory"
        ./stop.sh >/dev/null 2>&1 || true
        exit 0
      fi
    done
    ;;
  *)
    echo "usage: $0 {once|daemon}" >&2
    exit 2
    ;;
esac
