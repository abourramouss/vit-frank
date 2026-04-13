#!/bin/bash
# Benchmark: IREE CPU with external O3 dispatch substitutions
#
# Use --task_topology_group_count=12 to use all 12 A78AE cores.
# Default IREE groups by socket (3 sockets × 4 cores), only uses 4.

set -e
cd "$(dirname "$0")/.."

IREE_BENCH=/home/bourram/iree-install/bin/iree-benchmark-module
REPS=${1:-20}
THREADS=${2:-12}

if [ ! -f vit_cpu.vmfb ]; then
    echo "ERROR: vit_cpu.vmfb not found. Run: bash scripts/build.sh --cpu"
    exit 1
fi

${IREE_BENCH} \
    --module=vit_cpu.vmfb \
    --device=local-task \
    --task_topology_group_count=${THREADS} \
    --function=main \
    --input=1x3x224x224xf32=@input/x.npy \
    --benchmark_repetitions=${REPS} \
    --benchmark_min_warmup_time=1.0
