#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
case "$1" in
  4) launch=launch_correctness.sh ;;
  2) launch=launch_correctness_2gpu.sh ;;
  *) exit 2 ;;
esac
for attempt in $(seq 1 120); do
  if grep -q '17 passed' "$root/turn08_cpu.log" && grep -q 'capture-hook-condition-hash-and-valid-codec-rows-pass' "$root/hook_capture_selftest06.log"; then
    exec bash "$root/$launch"
  fi
  if grep -qE 'FAILED|ERROR|failed,' "$root/turn08_cpu.log"; then
    echo 'CPU validation failed; no GPU reservation requested'
    exit 1
  fi
  sleep 5
done
echo 'CPU validation timed out; no GPU reservation requested'
exit 1
