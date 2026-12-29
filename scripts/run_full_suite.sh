#!/usr/bin/env bash
# =============================================================================
# Unified, reproducible multi-GPU & CPU benchmark suite for glass-cuda-2d.
#
# Usage:
#   bash scripts/run_full_suite.sh                 # Full CPU + GPU suite (5 repeats)
#   bash scripts/run_full_suite.sh --skip-cpu      # GPU-only (when swapping GPUs on same CPU)
#   REPEATS=3 bash scripts/run_full_suite.sh       # Override repeat count
#
# Automatically detects the active NVIDIA GPU, selects optimal nvcc arch flags
# (with PTX fallback if GPU is newer than local nvcc), archives all raw CSVs,
# binary fields, time series, and system metadata under:
#   data/benchmarks/<GPU_SLUG>/
# =============================================================================
set -euo pipefail

SKIP_CPU=0
for arg in "$@"; do
    case "$arg" in
        --skip-cpu) SKIP_CPU=1 ;;
        -h|--help)
            echo "Usage: $0 [--skip-cpu]"
            echo "Env overrides: REPEATS (default 5), WARMUP (default 20)"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $arg" >&2
            exit 1
            ;;
    esac
done

REPEATS="${REPEATS:-5}"
WARMUP="${WARMUP:-20}"

export PATH="/usr/local/cuda/bin:${PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
START_TS="$(date +%s)"

# -----------------------------------------------------------------------------
# 1. Detect GPU, Compute Capability, and safe NVCC architecture flags
# -----------------------------------------------------------------------------
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '[:space:]')"
GPU_SM="${GPU_CC/./}"
GPU_SLUG="$(echo "$GPU_NAME" | sed 's/[^A-Za-z0-9]/_/g; s/__*/_/g; s/^_//; s/_$//')"

OUT_DIR="data/benchmarks/${GPU_SLUG}"
mkdir -p "$OUT_DIR"

# Determine highest standard numeric compute_XX supported by local nvcc
SUPPORTED_ARCHS="$(nvcc --list-gpu-arch 2>/dev/null | grep -E '^compute_[0-9]+$' || true)"
if echo "$SUPPORTED_ARCHS" | grep -qx "compute_${GPU_SM}"; then
    NVCC_ARCH_FLAGS="-arch=sm_${GPU_SM}"
else
    # Fallback for newer GPUs (e.g., Ada sm_89 / Blackwell) on older CUDA toolkits:
    # compile PTX for the highest supported architecture so driver JITs natively.
    MAX_ARCH="$(echo "$SUPPORTED_ARCHS" | sed 's/compute_//' | sort -n | tail -n1)"
    MAX_ARCH="${MAX_ARCH:-86}"
    NVCC_ARCH_FLAGS="-gencode arch=compute_${MAX_ARCH},code=sm_${MAX_ARCH} -gencode arch=compute_${MAX_ARCH},code=compute_${MAX_ARCH}"
    echo "[INFO] GPU sm_${GPU_SM} not directly listed by local nvcc; using PTX fallback: ${NVCC_ARCH_FLAGS}"
fi

TOTAL_THREADS="$(nproc)"
PHYS_CORES="$(lscpu 2>/dev/null | awk -F: '/^Core\(s\) per socket:/ {gsub(/ /,"",$2); c=$2} /^Socket\(s\):/ {gsub(/ /,"",$2); s=$2} END {if (c && s) print c*s; else print 1}')"
PHYS_CORES="${PHYS_CORES:-1}"

echo "==================================================================="
echo " glass-cuda-2d Unified Reproducible Benchmark Suite"
echo " GPU          : ${GPU_NAME} (CC ${GPU_CC}, slug=${GPU_SLUG})"
echo " NVCC flags   : ${NVCC_ARCH_FLAGS}"
echo " CPU threads  : ${TOTAL_THREADS} logical (${PHYS_CORES} physical cores)"
echo " Protocol     : WARMUP=${WARMUP}, REPEATS=${REPEATS}, SKIP_CPU=${SKIP_CPU}"
echo " Archive dir  : ${OUT_DIR}"
echo "==================================================================="

# -----------------------------------------------------------------------------
# 2. Clean build & record full hardware/software provenance
# -----------------------------------------------------------------------------
if command -v make >/dev/null 2>&1; then
    make clean
    if [ "$SKIP_CPU" -eq 1 ]; then
        make cuda NVCC_ARCH_FLAGS="${NVCC_ARCH_FLAGS}"
    else
        make all NVCC_ARCH_FLAGS="${NVCC_ARCH_FLAGS}"
    fi
else
    rm -f glass2d_cpu glass2d_cuda
    # shellcheck disable=SC2086
    nvcc -O3 -std=c++14 ${NVCC_ARCH_FLAGS} -Xcompiler -Wall src/cuda_solver.cu -o glass2d_cuda
    if [ "$SKIP_CPU" -eq 0 ]; then
        g++ -O3 -std=c++17 -Wall -Wextra -fopenmp src/cpu_solver.cpp -o glass2d_cpu
    fi
fi

{
    echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "hostname=$(hostname 2>/dev/null || echo unknown)"
    echo "os=$(lsb_release -ds 2>/dev/null || grep -m1 PRETTY_NAME /etc/os-release 2>/dev/null | cut -d= -f2- | tr -d '"' || uname -o)"
    echo "kernel=$(uname -r)"
    echo "git_commit=$(git rev-parse --short HEAD 2>/dev/null || cat .bundle_commit 2>/dev/null || echo unknown)"
    echo "git_dirty=$(git status --porcelain 2>/dev/null | wc -l || echo 0)"
    echo "repeats=${REPEATS}"
    echo "warmup=${WARMUP}"
    echo "skip_cpu=${SKIP_CPU}"
    echo "nvcc_arch_flags=${NVCC_ARCH_FLAGS}"
    echo ""
    echo "=== GPU Details ==="
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,clocks.max.memory,clocks.max.sm,power.max_limit,pcie.link.gen.max,pcie.link.width.max --format=csv || true
    echo ""
    echo "=== NVCC Version ==="
    nvcc --version || true
    echo ""
    echo "=== GCC Version ==="
    (g++ --version 2>/dev/null | head -n 2) || true
    echo ""
    echo "=== CPU Details ==="
    (lscpu 2>/dev/null | grep -E 'Model name|Architecture|CPU\(s\):|Thread|Core|Socket|L1d|L2|L3|MHz') || true
} > "${OUT_DIR}/system_info.txt"

rm -f "${OUT_DIR}/convergence.csv" \
      "${OUT_DIR}/precision.csv" \
      "${OUT_DIR}/losses.csv" \
      "${OUT_DIR}/block_sizes.csv" \
      "${OUT_DIR}/benchmarks.csv"
if [ "$SKIP_CPU" -eq 0 ]; then
    rm -f "${OUT_DIR}/cpu_threads.csv"
fi

# -----------------------------------------------------------------------------
# Part 1: Analytical spatial convergence (Gordon 1965) + 257^2 binary field
# -----------------------------------------------------------------------------
echo ""
echo "=== [1/6] Analytical spatial convergence (65^2 -> 513^2, FP64) ==="
for N in 65 129 257 513; do
    ./glass2d_cuda --config configs/validation.cfg \
        --nx "$N" --ny "$N" --precision double --kernel shared --block 32x8 \
        --warmup "$WARMUP" --run-id 1 --tag "convergence" \
        --no-profile --bench-csv "${OUT_DIR}/convergence.csv"
done

# Save 257^2 centerline profile and compact binary 2D field
./glass2d_cuda --config configs/validation.cfg \
    --nx 257 --ny 257 --precision double --kernel shared --block 32x8 \
    --out-dir "${OUT_DIR}" --save-field

# -----------------------------------------------------------------------------
# Part 2: FP32 vs FP64 precision & rounding-drift study (absolute vs relative)
# -----------------------------------------------------------------------------
echo ""
echo "=== [2/6] Precision study: FP32 (abs vs rel) vs FP64 (257^2 -> 4097^2) ==="
PREC_REPEATS=$(( REPEATS < 3 ? REPEATS : 3 ))
for SPEC in "257:0:shared" "513:0:shared" "1025:2000:shared" "2049:2000:shared" "4097:500:global"; do
    IFS=":" read -r N ST KERN <<< "$SPEC"
    STEP_ARGS=()
    if [ "$ST" -gt 0 ]; then
        STEP_ARGS=(--steps "$ST")
    fi
    for PREC in float double; do
        for MODE in abs rel; do
            REL_ARGS=()
            if [ "$MODE" = "rel" ]; then
                REL_ARGS=(--relative)
            fi
            for R in $(seq 1 "$PREC_REPEATS"); do
                ./glass2d_cuda --config configs/validation.cfg \
                    --nx "$N" --ny "$N" "${STEP_ARGS[@]}" \
                    --precision "$PREC" --kernel "$KERN" --block 32x8 \
                    "${REL_ARGS[@]}" --warmup "$WARMUP" --run-id "$R" --tag "precision_${N}" \
                    --no-profile --bench-csv "${OUT_DIR}/precision.csv" > /dev/null
            done
        done
    done
    echo "  Completed precision sweep for ${N}x${N} (${KERN}, ${PREC_REPEATS} repeats)"
done

# -----------------------------------------------------------------------------
# Part 3: Nonlinear air-cooled glass (convection + T^4 radiation) vs lossless
# -----------------------------------------------------------------------------
echo ""
echo "=== [3/6] Nonlinear surface losses (glass_losses.cfg) vs lossless reference ==="
# Untimed physics traces: time series + final centerline profiles for plotting
./glass2d_cuda --config configs/glass_losses.cfg \
    --precision double --kernel global --block 32x8 \
    --out-dir "${OUT_DIR}" \
    --save-timeseries "${OUT_DIR}/timeseries_losses.csv" > /dev/null
mv "${OUT_DIR}/profile_cuda_global_double.csv" "${OUT_DIR}/profile_losses_double.csv"

./glass2d_cuda --config configs/glass_losses.cfg \
    --h-conv 0 --emissivity 0 \
    --precision double --kernel global --block 32x8 \
    --out-dir "${OUT_DIR}" \
    --save-timeseries "${OUT_DIR}/timeseries_lossless.csv" > /dev/null
mv "${OUT_DIR}/profile_cuda_global_double.csv" "${OUT_DIR}/profile_lossless_double.csv"

# Timed benchmark comparison on glass_losses.cfg (REPEATS runs each)
for R in $(seq 1 "$REPEATS"); do
    for KERN in global shared; do
        ./glass2d_cuda --config configs/glass_losses.cfg \
            --precision double --kernel "$KERN" --block 32x8 \
            --warmup "$WARMUP" --run-id "$R" --tag "losses" \
            --no-profile --bench-csv "${OUT_DIR}/losses.csv" > /dev/null
        ./glass2d_cuda --config configs/glass_losses.cfg \
            --precision float --relative --kernel "$KERN" --block 32x8 \
            --warmup "$WARMUP" --run-id "$R" --tag "losses" \
            --no-profile --bench-csv "${OUT_DIR}/losses.csv" > /dev/null
        ./glass2d_cuda --config configs/glass_losses.cfg \
            --precision float --kernel "$KERN" --block 32x8 \
            --warmup "$WARMUP" --run-id "$R" --tag "losses" \
            --no-profile --bench-csv "${OUT_DIR}/losses.csv" > /dev/null
    done

    if [ "$SKIP_CPU" -eq 0 ]; then
        for TH in 1 "$PHYS_CORES" "$TOTAL_THREADS"; do
            ./glass2d_cpu --config configs/glass_losses.cfg \
                --precision double --threads "$TH" \
                --warmup "$WARMUP" --run-id "$R" --tag "losses" \
                --no-profile --bench-csv "${OUT_DIR}/losses.csv" > /dev/null
            ./glass2d_cpu --config configs/glass_losses.cfg \
                --precision float --relative --threads "$TH" \
                --warmup "$WARMUP" --run-id "$R" --tag "losses" \
                --no-profile --bench-csv "${OUT_DIR}/losses.csv" > /dev/null
        done
    fi
done
echo "  Completed nonlinear losses benchmark (${REPEATS} repeats)"

# -----------------------------------------------------------------------------
# Part 4: CPU OpenMP thread-scaling sweep (ensuring a fairly tuned CPU baseline)
# -----------------------------------------------------------------------------
if [ "$SKIP_CPU" -eq 0 ]; then
    echo ""
    echo "=== [4/6] CPU OpenMP thread scaling sweep ==="
    TH_REPEATS=$(( REPEATS < 3 ? REPEATS : 3 ))
    for SPEC in "257:2000" "1025:2000" "4097:250"; do
        IFS=":" read -r N ST <<< "$SPEC"
        for TH in 1 2 4 8 16 32; do
            if [ "$TH" -gt "$TOTAL_THREADS" ]; then continue; fi
            if [ "$N" -eq 4097 ] && [ "$TH" -lt 4 ]; then continue; fi
            for PREC in float double; do
                for R in $(seq 1 "$TH_REPEATS"); do
                    ./glass2d_cpu --config configs/validation.cfg \
                        --nx "$N" --ny "$N" --steps "$ST" \
                        --precision "$PREC" --threads "$TH" \
                        --warmup 10 --run-id "$R" --tag "cpu_threads" \
                        --no-profile --bench-csv "${OUT_DIR}/cpu_threads.csv" > /dev/null
                done
            done
        done
        echo "  Completed OpenMP thread sweep for ${N}x${N} (${ST} steps, ${TH_REPEATS} repeats)"
    done
else
    echo ""
    echo "=== [4/6] Skipping CPU OpenMP thread scaling (--skip-cpu) ==="
fi

# -----------------------------------------------------------------------------
# Part 5: CUDA block-size sensitivity (16x16, 32x4, 32x8, 32x16)
# -----------------------------------------------------------------------------
echo ""
echo "=== [5/6] CUDA block-size sensitivity (16x16, 32x4, 32x8, 32x16) ==="
for SPEC in "1025:2000" "4097:500"; do
    IFS=":" read -r N ST <<< "$SPEC"
    for BLK in 16x16 32x4 32x8 32x16; do
        for KERN in global shared; do
            for PREC in float double; do
                for R in $(seq 1 "$REPEATS"); do
                    ./glass2d_cuda --config configs/validation.cfg \
                        --nx "$N" --ny "$N" --steps "$ST" \
                        --precision "$PREC" --kernel "$KERN" --block "$BLK" \
                        --warmup "$WARMUP" --run-id "$R" --tag "block_sweep" \
                        --no-profile --bench-csv "${OUT_DIR}/block_sizes.csv" > /dev/null
                done
            done
        done
    done
    echo "  Completed block-size sweep for ${N}x${N} (${ST} steps, ${REPEATS} repeats)"
done

# -----------------------------------------------------------------------------
# Part 6: Full CPU vs GPU scaling benchmarks (129^2 -> 4097^2, REPEATS runs)
# -----------------------------------------------------------------------------
echo ""
echo "=== [6/6] Full CPU vs GPU scaling benchmarks (129^2 -> 4097^2, ${REPEATS} repeats) ==="
for SPEC in "129:2000" "257:2000" "513:2000" "1025:2000" "2049:2000" "4097:500"; do
    IFS=":" read -r N ST <<< "$SPEC"
    for PREC in float double; do
        for R in $(seq 1 "$REPEATS"); do
            # GPU global & shared (absolute, plus float --relative)
            for KERN in global shared; do
                ./glass2d_cuda --config configs/validation.cfg \
                    --nx "$N" --ny "$N" --steps "$ST" \
                    --precision "$PREC" --kernel "$KERN" --block 32x8 \
                    --warmup "$WARMUP" --run-id "$R" --tag "scaling" \
                    --no-profile --bench-csv "${OUT_DIR}/benchmarks.csv" > /dev/null
                if [ "$PREC" = "float" ]; then
                    ./glass2d_cuda --config configs/validation.cfg \
                        --nx "$N" --ny "$N" --steps "$ST" \
                        --precision float --relative --kernel "$KERN" --block 32x8 \
                        --warmup "$WARMUP" --run-id "$R" --tag "scaling" \
                        --no-profile --bench-csv "${OUT_DIR}/benchmarks.csv" > /dev/null
                fi
            done

            if [ "$SKIP_CPU" -eq 0 ]; then
                # Single-threaded CPU (up to 1025^2)
                if [ "$N" -le 1025 ]; then
                    ./glass2d_cpu --config configs/validation.cfg \
                        --nx "$N" --ny "$N" --steps "$ST" \
                        --precision "$PREC" --threads 1 \
                        --warmup 10 --run-id "$R" --tag "scaling" \
                        --no-profile --bench-csv "${OUT_DIR}/benchmarks.csv" > /dev/null
                fi

                # Multi-threaded CPU: physical cores & all logical threads
                ./glass2d_cpu --config configs/validation.cfg \
                    --nx "$N" --ny "$N" --steps "$ST" \
                    --precision "$PREC" --threads "$PHYS_CORES" \
                    --warmup 10 --run-id "$R" --tag "scaling" \
                    --no-profile --bench-csv "${OUT_DIR}/benchmarks.csv" > /dev/null

                if [ "$TOTAL_THREADS" -ne "$PHYS_CORES" ]; then
                    ./glass2d_cpu --config configs/validation.cfg \
                        --nx "$N" --ny "$N" --steps "$ST" \
                        --precision "$PREC" --threads "$TOTAL_THREADS" \
                        --warmup 10 --run-id "$R" --tag "scaling" \
                        --no-profile --bench-csv "${OUT_DIR}/benchmarks.csv" > /dev/null
                fi
            fi
        done
    done
    echo "  Completed scaling grid ${N}x${N} (${ST} steps, ${REPEATS} repeats)"
done

ELAPSED_S=$(( $(date +%s) - START_TS ))
echo ""
echo "==================================================================="
echo " DONE in ${ELAPSED_S} s! All raw results archived in: ${OUT_DIR}/"
echo " Run summary: python3 scripts/summarize_benchmarks.py"
echo "==================================================================="
