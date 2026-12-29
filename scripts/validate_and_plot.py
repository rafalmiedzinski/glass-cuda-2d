#!/usr/bin/env python3
"""
Post-processing and publication-ready figure generator for glass-cuda-2d.
Reads CSV files produced by scripts/run_benchmarks.sh in results/.
"""

import csv
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

RESULTS = Path("results")


def read_csv_dicts(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_validation_profile():
    # Prefer CUDA profile, fall back to CPU profile
    candidates = [
        RESULTS / "profile_cuda_shared_double.csv",
        RESULTS / "profile_cuda_global_double.csv",
        RESULTS / "profile_cpu_double.csv",
    ]
    prof_path = next((p for p in candidates if p.exists()), None)
    if prof_path is None:
        print("[SKIP] No centerline profile CSV found.")
        return

    data = np.genfromtxt(prof_path, delimiter=",", names=True)
    x_mm = data["x_m"] * 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(x_mm, data["dT_gordon_K"], "k-", lw=2.0, label="Analytical (Gordon et al., 1965)")
    ax1.plot(x_mm[::4], data["dT_num_K"][::4], "ro", ms=3.5, alpha=0.85, label="Numerical FTCS (CUDA)")
    ax1.set_xlabel("Position x [mm]")
    ax1.set_ylabel("Temperature rise ΔT [K]")
    ax1.set_title("Centerline Temperature Profile (y = 0)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.semilogy(x_mm, np.maximum(data["abs_err_K"], 1e-12), "b-", lw=1.4)
    ax2.set_xlabel("Position x [mm]")
    ax2.set_ylabel("Absolute error |ΔT_num − ΔT_ref| [K]")
    ax2.set_title("Pointwise Absolute Error")
    ax2.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    out = RESULTS / "fig1_validation_profile.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def load_field_bin_or_csv(path: Path):
    if path.suffix == ".bin":
        import struct
        with path.open("rb") as f:
            nx, ny, _time_s = struct.unpack("<iid", f.read(16))
            return np.fromfile(f, dtype=np.float64, count=nx * ny).reshape((ny, nx))
    return np.loadtxt(path, delimiter=",")


def plot_heatmap():
    candidates = [
        RESULTS / "field_cuda_shared_double.bin",
        RESULTS / "field_cuda_global_double.bin",
        RESULTS / "field_cpu_double.bin",
        RESULTS / "field_cuda_shared_double.csv",
        RESULTS / "field_cuda_global_double.csv",
        RESULTS / "field_cpu_double.csv",
    ]
    field_path = next((p for p in candidates if p.exists()), None)
    if field_path is None:
        print("[SKIP] No 2D field (.bin or .csv) found (run with --save-field).")
        return

    T = load_field_bin_or_csv(field_path)
    dT = T - T[0, 0]
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(dT, origin="lower", extent=[-2.0, 2.0, -2.0, 2.0], cmap="inferno")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Temperature rise ΔT [K]")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title("2D Glass Temperature Distribution")
    fig.tight_layout()
    out = RESULTS / "fig1b_heatmap_2d.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_convergence():
    rows = read_csv_dicts(RESULTS / "convergence.csv")
    if not rows:
        print("[SKIP] results/convergence.csv not found.")
        return

    Lx_mm = 4.0
    dx_um = np.array([Lx_mm * 1e3 / (int(r["nx"]) - 1) for r in rows])
    l2 = np.array([float(r["l2_abs_K"]) for r in rows])
    linf = np.array([float(r["linf_abs_K"]) for r in rows])

    # Estimate empirical convergence order from finest grids
    slope_l2 = np.polyfit(np.log(dx_um), np.log(l2), 1)[0]
    slope_linf = np.polyfit(np.log(dx_um), np.log(linf), 1)[0]

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    ax.loglog(dx_um, l2, "o-", lw=1.8, label=f"L2 error (slope = {slope_l2:.2f})")
    ax.loglog(dx_um, linf, "s-", lw=1.8, label=f"L∞ error (slope = {slope_linf:.2f})")

    # Reference O(dx^2) line
    ref = l2[-1] * (dx_um / dx_um[-1]) ** 2
    ax.loglog(dx_um, ref, "k--", alpha=0.6, label="Reference O(Δx²)")

    ax.set_xlabel("Grid spacing Δx [µm]")
    ax.set_ylabel("Error vs Gordon (1965) [K]")
    ax.set_title("Spatial Convergence of 2D FTCS Solver")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = RESULTS / "fig2_convergence.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out} (L2 order={slope_l2:.2f}, Linf order={slope_linf:.2f})")


def plot_benchmarks():
    rows = read_csv_dicts(RESULTS / "benchmarks.csv")
    if not rows:
        print("[SKIP] results/benchmarks.csv not found.")
        return

    def get_series(backend, kernel, precision):
        pts = [
            (int(r["nx"]), float(r["compute_ms"]), float(r["bw_gbs"]))
            for r in rows
            if r["backend"] == backend and r["kernel"] == kernel and r["precision"] == precision
        ]
        pts.sort(key=lambda x: x[0])
        return pts

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))

    for prec, ls in [("float", "-"), ("double", "--")]:
        cpu_omp = dict((n, ms) for n, ms, _ in get_series("cpu", "omp", prec))
        for kern, marker in [("global", "o"), ("shared", "s")]:
            gpu_pts = get_series("cuda", kern, prec)
            if not gpu_pts:
                continue
            ns = [n for n, _, _ in gpu_pts]
            bws = [bw for _, _, bw in gpu_pts]
            ax2.plot(ns, bws, marker=marker, ls=ls, lw=1.6, label=f"CUDA {kern} ({prec})")

            speedup_ns = [n for n, ms, _ in gpu_pts if n in cpu_omp and ms > 0]
            speedups = [cpu_omp[n] / ms for n, ms, _ in gpu_pts if n in cpu_omp and ms > 0]
            if speedup_ns:
                ax1.plot(speedup_ns, speedups, marker=marker, ls=ls, lw=1.6,
                         label=f"CUDA {kern} / CPU-OMP ({prec})")

    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Grid size N (N × N)")
    ax1.set_ylabel("Speedup vs OpenMP CPU [×]")
    ax1.set_title("GPU Speedup over Multi-Threaded CPU")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("Grid size N (N × N)")
    ax2.set_ylabel("Effective memory bandwidth [GB/s]")
    ax2.set_title("CUDA Effective Stencil Bandwidth")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = RESULTS / "fig3_speedup_bandwidth.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def print_precision_table():
    rows = read_csv_dicts(RESULTS / "precision.csv")
    if not rows:
        return
    print("\n=== Precision Comparison (FP32 vs FP64, absolute T vs relative ΔT) ===")
    print(f"{'Grid':>8} {'Prec':>7} {'Mode':>9} {'Time [ms]':>10} {'L2 [K]':>11} {'Linf [K]':>11} {'E_err [%]':>10}")
    for r in rows:
        e_num = float(r["energy_J"])
        e_exp = float(r["expected_energy_J"])
        e_err = 100.0 * abs(e_num - e_exp) / e_exp if e_exp > 0 else math.nan
        print(
            f"{r['nx']+'x'+r['ny']:>8} {r['precision']:>7} {r['mode']:>9} "
            f"{float(r['compute_ms']):10.3f} {float(r['l2_abs_K']):11.3e} "
            f"{float(r['linf_abs_K']):11.3e} {e_err:10.4f}"
        )


if __name__ == "__main__":
    plot_validation_profile()
    plot_heatmap()
    plot_convergence()
    plot_benchmarks()
    print_precision_table()
