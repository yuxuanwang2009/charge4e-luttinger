#!/bin/bash
# Build syk4e_dlr_fast_v2 (OpenMP). Compiler flags as used for the production runs: no -mtune, GCC's default
# floating-point contraction. The DLR Matsubara-node selection is rounding-sensitive, so other flags can pick
# different nodes (results agree to the solver tolerance, saved states are resampled on load).
# BLAS: set BLAS to your OpenBLAS library; the default is the system OpenMP OpenBLAS if present, else -lopenblas.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${BLAS:-}" ]; then
  if [ -e /usr/lib64/libopenblaso.so.0 ]; then BLAS="/usr/lib64/libopenblaso.so.0 -Wl,-rpath,/usr/lib64"; else BLAS="-lopenblas"; fi
fi
g++ -O3 -march=x86-64-v3 -fopenmp -std=c++17 -Wall -Wno-misleading-indentation \
    -o syk4e_dlr_fast_v2 syk4e_dlr_fast_v2.cpp $BLAS
echo "built $(pwd)/syk4e_dlr_fast_v2"
