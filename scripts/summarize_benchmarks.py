#!/usr/bin/env python3
"""
Aggregate and summarize archived multi-GPU & CPU benchmark datasets under
data/benchmarks/<GPU_SLUG>/. Reports median, mean, and std across repeats.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

BENCH_ROOT = Path("data/benchmarks")


def load_rows(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def stats(vals):
    arr = np.asarray(vals, dtype=float)
    return float(np.median(arr)), float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def summarize_gpu_dir(gpu_dir: Path):
    print("=" * 88)
    print(f"HARDWARE ARCHIVE: {gpu_dir.name}")
    print("=" * 88)

    # 1. Convergence
    conv = load_rows(gpu_dir / "convergence.csv")
    if conv:
        print("\n[1] Spatial Convergence (Gordon 1965, FP64, t=0.05 s):")
        print(f"  {'Grid':>9} {'Steps':>6} {'L2 [K]':>11} {'Linf [K]':>11} {'L2_rel [%]':>11} {'E_err [%]':>10}")
        dxs, l2s, linfs = [], [], []
        for r in conv:
            nx = int(r["nx"])
            l2 = float(r["l2_abs_K"])
            linf = float(r["linf_abs_K"])
            e_num, e_exp = float(r["energy_J"]), float(r["expected_energy_J"])
            e_err = 100.0 * abs(e_num - e_exp) / e_exp if e_exp > 0 else math.nan
            dxs.append(4000.0 / (nx - 1))
            l2s.append(l2)
            linfs.append(linf)
            print(f"  {nx}x{nx:>4} {int(r['steps']):6d} {l2:11.3e} {linf:11.3e} {100.0*float(r['l2_rel']):11.4f} {e_err:10.5f}")
        s_l2 = np.polyfit(np.log(dxs), np.log(l2s), 1)[0]
        s_linf = np.polyfit(np.log(dxs), np.log(linfs), 1)[0]
        print(f"  --> Empirical convergence orders: L2 = {s_l2:.3f}, Linf = {s_linf:.3f}")

    # 2. Precision study
    prec = load_rows(gpu_dir / "precision.csv")
    if prec:
        print("\n[2] Precision Study (median time over repeats):")
        groups = defaultdict(list)
        for r in prec:
            key = (int(r["nx"]), int(r["steps"]), r["kernel"], r["precision"], r["mode"])
            groups[key].append(r)
        print(f"  {'Grid':>9} {'Steps':>5} {'Prec':>6} {'Mode':>8} {'Med [ms]':>10} {'Std [ms]':>9} {'L2 [K]':>11} {'L2_rel%':>9} {'E_err%':>8}")
        for key in sorted(groups.keys()):
            rows = groups[key]
            med, _, sd = stats([float(r["compute_ms"]) for r in rows])
            r0 = rows[0]
            e_err = 100.0 * abs(float(r0["energy_J"]) - float(r0["expected_energy_J"])) / float(r0["expected_energy_J"])
            nx, st, _, pr, md = key
            print(f"  {nx}x{nx:<4} {st:5d} {pr:>6} {md:>8} {med:10.2f} {sd:9.2f} {float(r0['l2_abs_K']):11.3e} {100*float(r0['l2_rel']):9.5f} {e_err:8.4f}")

    # 3. Nonlinear surface losses
    losses = load_rows(gpu_dir / "losses.csv")
    if losses:
        print("\n[3] Nonlinear Air-Cooled Glass (glass_losses.cfg, 257^2, 8952 steps, median +/- std):")
        groups = defaultdict(list)
        for r in losses:
            key = (r["backend"], r["kernel"], int(r["threads"]), r["precision"], r["mode"])
            groups[key].append(r)
        print(f"  {'Backend':>7} {'Kernel':>7} {'Thr':>4} {'Prec':>6} {'Mode':>8} {'Med [ms]':>10} {'Std [ms]':>8} {'BW [GB/s]':>10} {'T_max [K]':>11}")
        for key in sorted(groups.keys()):
            rows = groups[key]
            med, _, sd = stats([float(r["compute_ms"]) for r in rows])
            bw_med, _, _ = stats([float(r["bw_gbs"]) for r in rows])
            r0 = rows[0]
            be, ke, th, pr, md = key
            print(f"  {be:>7} {ke:>7} {th:4d} {pr:>6} {md:>8} {med:10.2f} {sd:8.2f} {bw_med:10.2f} {float(r0['T_max_K']):11.4f}")

    # 4. CPU OpenMP thread scaling
    cpu_th = load_rows(gpu_dir / "cpu_threads.csv")
    if cpu_th:
        print("\n[4] CPU OpenMP Thread Scaling (median compute_ms / effective GB/s):")
        groups = defaultdict(list)
        for r in cpu_th:
            key = (int(r["nx"]), r["precision"], int(r["threads"]))
            groups[key].append(r)
        print(f"  {'Grid':>9} {'Prec':>6} {'Threads':>7} {'Med [ms]':>10} {'Std [ms]':>9} {'BW [GB/s]':>10}")
        for key in sorted(groups.keys()):
            rows = groups[key]
            med, _, sd = stats([float(r["compute_ms"]) for r in rows])
            bw_med, _, _ = stats([float(r["bw_gbs"]) for r in rows])
            nx, pr, th = key
            print(f"  {nx}x{nx:<4} {pr:>6} {th:7d} {med:10.2f} {sd:9.2f} {bw_med:10.2f}")

    # 5. CUDA block-size sensitivity
    blks = load_rows(gpu_dir / "block_sizes.csv")
    if blks:
        print("\n[5] CUDA Block-Size Sensitivity (median BW [GB/s] +/- std):")
        groups = defaultdict(list)
        for r in blks:
            key = (int(r["nx"]), r["precision"], r["kernel"], r["block"])
            groups[key].append(r)
        print(f"  {'Grid':>9} {'Prec':>6} {'Kernel':>7} {'Block':>6} {'Med [ms]':>10} {'BW [GB/s]':>10} {'BW std':>8}")
        for key in sorted(groups.keys()):
            rows = groups[key]
            t_med, _, _ = stats([float(r["compute_ms"]) for r in rows])
            bw_med, _, bw_sd = stats([float(r["bw_gbs"]) for r in rows])
            nx, pr, ke, bk = key
            print(f"  {nx}x{nx:<4} {pr:>6} {ke:>7} {bk:>6} {t_med:10.2f} {bw_med:10.2f} {bw_sd:8.2f}")

    # 6. Main CPU vs GPU scaling
    bench = load_rows(gpu_dir / "benchmarks.csv")
    if bench:
        print("\n[6] Main Scaling Benchmarks (median over repeats):")
        groups = defaultdict(list)
        for r in bench:
            if r["mode"] == "relative":
                continue  # show primary absolute comparison + note relative matches
            key = (int(r["nx"]), r["precision"], r["backend"], r["kernel"], int(r["threads"]))
            groups[key].append(r)
        print(f"  {'Grid':>9} {'Prec':>6} {'Backend':>7} {'Kernel':>7} {'Thr':>4} {'Med [ms]':>10} {'Std [ms]':>8} {'BW [GB/s]':>10}")
        for key in sorted(groups.keys()):
            rows = groups[key]
            med, _, sd = stats([float(r["compute_ms"]) for r in rows])
            bw_med, _, _ = stats([float(r["bw_gbs"]) for r in rows])
            nx, pr, be, ke, th = key
            print(f"  {nx}x{nx:<4} {pr:>6} {be:>7} {ke:>7} {th:4d} {med:10.2f} {sd:8.2f} {bw_med:10.2f}")


def main():
    if not BENCH_ROOT.exists():
        print("No data/benchmarks/ directory found yet. Run: bash scripts/run_full_suite.sh")
        return
    dirs = sorted(p for p in BENCH_ROOT.iterdir() if p.is_dir())
    if not dirs:
        print("No GPU archives found in data/benchmarks/.")
        return
    for d in dirs:
        summarize_gpu_dir(d)


if __name__ == "__main__":
    main()
