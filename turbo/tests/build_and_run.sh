#!/bin/sh
# Builds and runs the Turbo timing-annex tests against an existing Simple
# build of the tree. Turbo is not part of the Simple build (turbo/README.md:
# Simple builds and passes its tests with this folder deleted), so these
# tests compile standalone against the built libvgpu and the generated
# embedded-profiles header.
#
# Usage: turbo/tests/build_and_run.sh [build-dir]   (default: build)
set -e
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
BUILD=${1:-"$ROOT/build"}
CXX=${CXX:-g++}
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
"$CXX" -std=c++20 -O1 -I"$ROOT/include" -I"$BUILD/generated" -I"$ROOT/tests/framework" -I"$ROOT/turbo/src" \
  "$ROOT/turbo/src/timing_annex.cpp" "$ROOT/turbo/tests/test_timing_annex.cpp" \
  "$BUILD/libvgpu.a" -lpthread -o "$OUT/test_timing_annex"
"$OUT/test_timing_annex"
