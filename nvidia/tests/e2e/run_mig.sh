#!/usr/bin/env bash
# MIG as tools and programs use it: nvidia-smi -mig / mig ..., the NVML MIG
# entry points, and CUDA on a MIG device (mig.py). Each case runs on a machine
# of its own: MIG state lives in the telemetry directory.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
build="$(cd "${VGPU_BUILD_DIR:-$root/build}" && pwd)"
vgpu="$build/vgpu"
[[ -x "$vgpu" ]] || { echo "no vgpu at $vgpu"; exit 1; }
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
unset CUDA_VISIBLE_DEVICES CUDA_DEVICE_ORDER VGPU_VRAM
export VGPU_QUIET=1 VGPU_TELEMETRY_PATH="$tmp/t" VGPU_STATE_DIR="$tmp/s" VGPU_GPU=nvidia/a100 VGPU_DEVICE_COUNT=2
smi() { "$vgpu" smi "$@" 2>&1; }
fail=0
expect() {  # expect <name> <expected> <actual>
  if [[ "$3" == "$2" ]]; then echo "ok    $1"; else
    echo "FAIL  $1"; echo "      expected: $2"; echo "      actual:   $3"; fail=1; fi
}
query() { smi --query-gpu=mig.mode.current --format=csv,noheader "$@" | paste -sd' '; }

expect "MIG is off until enabled" "Disabled Disabled" "$(query)"
expect "a card without MIG reads N/A" "[N/A] [N/A]" "$(VGPU_GPU=nvidia/t4 query)"
expect "a card without MIG cannot enable it" "3" "$(VGPU_GPU=nvidia/t4 smi -i 0 -mig 1 >/dev/null; echo $?)"
expect "mig commands need MIG enabled" "No MIG-enabled devices found." "$(smi mig -lgi)"
smi -i 0 -mig 1 >/dev/null
expect "-mig 1 enables the selected GPU only" "Enabled Disabled" "$(query)"
expect "seven GPU instance profiles" "7" "$(smi mig -lgip | grep -c 'MIG ')"
expect "the 3g.40gb row" "9 2/2 39.00 42" \
  "$(smi mig -lgip | awk '/MIG 3g.40gb/ {print $5, $6, $7, $9}')"
out="$(smi mig -i 0 -cgi 9,3g.40gb -C)"
expect "two 3g.40gb instances, IDs 1 and 2" "1 2" \
  "$(sed -n 's/^Successfully created GPU instance ID  *\([0-9]*\) .*/\1/p' <<< "$out" | paste -sd' ')"
expect "no room for a third" "1" "$(smi mig -cgi 9 >/dev/null; echo $?)"
expect "-lgi lists both" "2" "$(smi mig -lgi | grep -c '3g.40gb')"
expect "a GPU instance with a compute instance is in use" "1" "$(smi mig -dgi -gi 2 >/dev/null; echo $?)"
expect "-L lists the MIG devices" "2" "$(smi -L | grep -c '  MIG 3g.40gb  *Device')"
uuid1="$(smi -L | sed -n 's/.*Device  1: (UUID: \(.*\))/\1/p')"

# Split GPU instance 2 into compute instances.
smi mig -dci -gi 2 >/dev/null
smi mig -cci 1c.3g.40gb,1c.3g.40gb,1c.3g.40gb -gi 2 >/dev/null
expect "three 1c compute instances" "3" "$(smi mig -lci -gi 2 | grep -c '1c.3g.40gb')"
smi mig -dci -gi 2 >/dev/null; smi mig -cci -gi 2 >/dev/null
expect "the default compute instance again, with its UUID" "$uuid1" \
  "$(smi -L | sed -n 's/.*Device  1: (UUID: \(.*\))/\1/p')"

# ctypes loads the shims into python, which a sanitizer runtime refuses.
if command -v python3 >/dev/null && [[ -e "$build/shim/libcuda.so.1" && -z "$(shim_sanitizer "$build/shim")" ]]; then
  VGPU_BUILD_DIR="$build" python3 -I "$root/nvidia/tests/e2e/mig.py" "$build" || fail=1
else
  echo "SKIP: CUDA and NVML checks (no python3, no shim, or a sanitizer build)"
fi

smi mig -dci >/dev/null; smi mig -dgi >/dev/null
expect "everything destroyed" "0" "$(smi -L | grep -c ' MIG ')"
smi -mig 0 >/dev/null
expect "-mig 0 disables" "Disabled Disabled" "$(query)"

# H100: seven 1g.10gb.
export VGPU_GPU=nvidia/h100 VGPU_TELEMETRY_PATH="$tmp/h"
smi -i 0 -mig 1 >/dev/null
smi mig -cgi 19,19,19,19,19,19,19 -C >/dev/null
expect "seven 1g.10gb on an H100" "7" "$(smi -L | grep -c ' MIG 1g.10gb ')"
expect "no eighth" "1" "$(smi mig -cgi 19 >/dev/null; echo $?)"
exit $fail
