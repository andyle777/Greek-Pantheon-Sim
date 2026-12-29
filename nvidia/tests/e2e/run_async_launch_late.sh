#!/usr/bin/env bash
# VGPU_ASYNC_LAUNCH=late: missing synchronizes show (async_launch_late.cu), and what async_launch_events.cu checks still holds.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
dir="$root/nvidia/tests/e2e"
out="${TMPDIR:-/tmp}/vgpu_e2e_async_late_$$"
if ! command -v nvcc >/dev/null 2>&1; then
  echo "SKIP: nvcc not found (e2e needs the CUDA toolkit to compile the app)"; exit 0
fi
shopt -s nullglob
cudart_libs=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
if (( ${#cudart_libs[@]} == 0 )); then
  echo "SKIP: libvgpucudart not built (CUDA ABI headers absent at build time)"; exit 0
fi
trap 'rm -f "$out"' EXIT
rc=0
for name in async_launch_late async_launch_events; do
  nvcc -std=c++17 -cudart shared -arch=compute_75 -code=compute_75 \
       -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$dir/$name.cu" -o "$out" -lcuda -lpthread
  require_shim_libs "$shim" "$out" || exit 0
  for threads in 1 3; do
    echo "== $name VGPU_THREADS=$threads"
    result="$(VGPU_ASYNC_LAUNCH=late VGPU_THREADS=$threads VGPU_GPU=nvidia/t4 LD_LIBRARY_PATH="$shim" timeout 300 "$out" 2>&1)" || rc=$?
    echo "$result"
    if grep -qE 'is not implemented by VirtualGPU|symbol lookup error' <<< "$result"; then
      echo "FAIL: the program reached an unimplemented entry point"; exit 1
    fi
  done
done
exit $rc
