#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."

expect_rc() {
  local expected=$1
  shift
  set +e
  "$@" >/dev/null 2>&1
  local rc=$?
  set -e
  if [[ $rc -ne $expected ]]; then
    echo "memory_guard test failed: expected rc=$expected, got rc=$rc: $*" >&2
    exit 1
  fi
}

expect_rc 0 env \
  MIN_AVAIL_GIB=40 \
  MUSE_TENSORFOLD_MIN_FREE_MIB=32768 \
  MUSE_HOST_AVAILABLE_MIB=51200 \
  MUSE_DEVICE_FREE_MIB=40000 \
  ./scripts/memory_guard.sh once

expect_rc 1 env \
  MIN_AVAIL_GIB=40 \
  MUSE_TENSORFOLD_MIN_FREE_MIB=32768 \
  MUSE_HOST_AVAILABLE_MIB=30720 \
  MUSE_DEVICE_FREE_MIB=40000 \
  ./scripts/memory_guard.sh once

expect_rc 1 env \
  MIN_AVAIL_GIB=40 \
  MUSE_TENSORFOLD_MIN_FREE_MIB=32768 \
  MUSE_HOST_AVAILABLE_MIB=51200 \
  MUSE_DEVICE_FREE_MIB=30000 \
  ./scripts/memory_guard.sh once

printf 'memory_guard tests: ok\n'
