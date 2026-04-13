#!/bin/bash
# Benchmark: IREE + custom WMMA dispatch kernels
#
# IMPORTANT: --device_allocator=caching is required to avoid per-inference
# cuMemHostAlloc/cuMemFreeHost overhead (~180ms without it).
# This tells IREE's HAL to reuse buffer allocations across invocations.

set -e
cd "$(dirname "$0")/.."

IREE_BENCH=/home/bourram/iree-install/bin/iree-benchmark-module
REPS=${1:-20}

if [ ! -f vit_cuda.vmfb ]; then
    echo "ERROR: vit_cuda.vmfb not found. Run scripts/build.sh first."
    exit 1
fi

${IREE_BENCH} \
    --module=vit_cuda.vmfb \
    --device=cuda \
    --function=main \
    --input=1x3x224x224xf32=@input/x.npy \
    --device_allocator=caching \
    --benchmark_repetitions=${REPS} \
    --benchmark_min_warmup_time=1.0
