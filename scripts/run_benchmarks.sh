#!/usr/bin/env bash
set -euo pipefail

mkdir -p results

echo "=== Building CPU and CUDA binaries ==="
make all

rm -f results/convergence.csv results/precision.csv results/benchmarks.csv

echo ""
echo "=== 1. Spatial convergence & Gordon (1965) analytical validation ==="
for N in 65 129 257 513; do
    ./glass2d_cuda --config configs/validation.cfg \
        --nx "$N" --ny "$N" --precision double --kernel shared \
        --no-profile --bench-csv results/convergence.csv
done

# Save centerline profile and 2D heatmap for N=257
./glass2d_cuda --config configs/validation.cfg \
    --nx 257 --ny 257 --precision double --kernel shared --save-field

echo ""
echo "=== 2. FP32 vs FP64 precision study (absolute T vs relative delta_T) ==="
for N in 257 513; do
    for PREC in float double; do
        ./glass2d_cuda --config configs/validation.cfg \
            --nx "$N" --ny "$N" --precision "$PREC" --kernel shared \
            --no-profile --bench-csv results/precision.csv
        ./glass2d_cuda --config configs/validation.cfg \
            --nx "$N" --ny "$N" --precision "$PREC" --kernel shared --relative \
            --no-profile --bench-csv results/precision.csv
    done
done

echo ""
echo "=== 3. Performance & scaling benchmarks (fixed 2000 steps) ==="
STEPS=2000
for N in 129 257 513 1025 2049; do
    for PREC in float double; do
        # CPU single-thread (skip 2049 for 1-thread if too slow? Keep <= 1025 for 1-thread)
        if [ "$N" -le 1025 ]; then
            ./glass2d_cpu --config configs/validation.cfg \
                --nx "$N" --ny "$N" --steps "$STEPS" --precision "$PREC" --threads 1 \
                --no-profile --bench-csv results/benchmarks.csv
        fi

        # CPU OpenMP (all available threads)
        ./glass2d_cpu --config configs/validation.cfg \
            --nx "$N" --ny "$N" --steps "$STEPS" --precision "$PREC" \
            --no-profile --bench-csv results/benchmarks.csv

        # CUDA global memory
        ./glass2d_cuda --config configs/validation.cfg \
            --nx "$N" --ny "$N" --steps "$STEPS" --precision "$PREC" --kernel global \
            --no-profile --bench-csv results/benchmarks.csv

        # CUDA shared memory tiling
        ./glass2d_cuda --config configs/validation.cfg \
            --nx "$N" --ny "$N" --steps "$STEPS" --precision "$PREC" --kernel shared \
            --no-profile --bench-csv results/benchmarks.csv
    done
done

echo ""
echo "=== Benchmarks complete! Results saved in results/ ==="
echo "Run: python3 scripts/validate_and_plot.py"
