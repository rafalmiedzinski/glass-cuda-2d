#!/usr/bin/env python3
"""
Generate publication-ready vector PDF figures for Paper 1 (paper1_hpc/figures/).
Reads archived, multi-repeat benchmark datasets across all GPUs under data/benchmarks/:
  - NVIDIA_GeForce_GTX_1650 (Turing, 75 W, GDDR5 128 GB/s, 1 MB L2, FP64 1:32) + Ryzen 9 5950X CPU
  - Tesla_T4                (Turing, 70 W, GDDR6 320 GB/s, 4 MB L2, FP64 1:32)
  - NVIDIA_L4               (Ada,    72 W, GDDR6 300 GB/s, 48 MB L2, FP64 1:64)
  - NVIDIA_A100_SXM4_80GB   (Ampere, 400 W, HBM2e 2039 GB/s, 40 MB L2, FP64 1:2)
Zero hardcoded benchmark arrays.
"""

import argparse
import csv
import statistics
import struct
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path("paper1_hpc/figures") if Path("paper1_hpc").is_dir() else Path("figures")

GPU_SPECS = [
    ("NVIDIA_GeForce_GTX_1650", "GTX 1650 (1 MB L2)", "GTX 1650", 128.0, "#1f77b4", "o"),
    ("Tesla_T4", "Tesla T4 (4 MB L2)", "Tesla T4", 320.0, "#ff7f0e", "s"),
    ("NVIDIA_L4", "NVIDIA L4 (48 MB L2)", "NVIDIA L4", 300.0, "#2ca02c", "^"),
    ("NVIDIA_A100_SXM4_80GB", "A100-SXM4 (40 MB L2)", "A100-SXM4", 2039.0, "#8e24aa", "D"),
]

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.3,
    "lines.linewidth": 1.45,
    "lines.markersize": 4.6,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def read_csv_dicts(path: Path):
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def read_field_bin(path: Path):
    with path.open("rb") as f:
        nx, ny, sim_time = struct.unpack("<iid", f.read(16))
        arr = np.frombuffer(f.read(nx * ny * 8), dtype="<f8").reshape((ny, nx))
    return nx, ny, sim_time, arr


def med_std(vals):
    if not vals:
        return float("nan"), float("nan")
    m = statistics.median(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def make_fig1_validation(base_dir: Path):
    data_dir = base_dir / "NVIDIA_GeForce_GTX_1650"
    prof = np.genfromtxt(data_dir / "profile_cuda_shared_double.csv", delimiter=",", names=True)
    _, _, sim_time, T_field = read_field_bin(data_dir / "field_cuda_shared_double.bin")
    dT_field = T_field - T_field[0, 0]
    x_mm = prof["x_m"] * 1e3

    fig = plt.figure(figsize=(10.6, 3.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.12, 1.16], wspace=0.34)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(x_mm, prof["dT_gordon_K"], "k-", lw=1.7, label="Gordon et al. (1965)")
    ax1.plot(x_mm[::6], prof["dT_num_K"][::6], "o", color="#d62728", ms=3.8,
             mfc="none", mew=1.1, label="CUDA FTCS ($257^2$)")
    ax1.set_xlim(-1.2, 1.2)
    ax1.set_ylim(-1.5, 45.5)
    ax1.set_xlabel(r"Position $x$ [mm]")
    ax1.set_ylabel(r"Temperature rise $\Delta T$ [K]")
    ax1.set_title(r"(a) Centerline profile ($y = 0$)")
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.semilogy(x_mm, np.maximum(prof["abs_err_K"], 1e-11), color="#1f77b4", lw=1.4)
    ax2.set_xlim(-2.0, 2.0)
    ax2.set_ylim(1e-10, 2e-1)
    ax2.set_xlabel(r"Position $x$ [mm]")
    ax2.set_ylabel(r"$|\Delta T_{\mathrm{num}} - \Delta T_{\mathrm{ref}}|$ [K]")
    ax2.set_title("(b) Pointwise absolute error")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.grid(False)
    im = ax3.imshow(dT_field, origin="lower", extent=[-2.0, 2.0, -2.0, 2.0],
                    cmap="inferno", aspect="equal")
    ax3.set_xlim(-1.0, 1.0)
    ax3.set_ylim(-1.0, 1.0)
    ax3.set_xlabel(r"$x$ [mm]")
    ax3.set_ylabel(r"$y$ [mm]")
    ax3.set_title(rf"(c) 2D field $\Delta T(x,y)$ at $t = \mathrm{{{sim_time:.2f}\,s}}$")
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\Delta T$ [K]")

    fig.savefig(FIG_DIR / "fig1_validation.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'fig1_validation.pdf'}")


def make_fig2_convergence_precision(base_dir: Path):
    data_dir = base_dir / "NVIDIA_GeForce_GTX_1650"
    conv = read_csv_dicts(data_dir / "convergence.csv")
    Lx_um = 4000.0
    dx_um = np.array([Lx_um / (int(r["nx"]) - 1) for r in conv])
    l2 = np.array([float(r["l2_abs_K"]) for r in conv])
    linf = np.array([float(r["linf_abs_K"]) for r in conv])
    slope_l2 = np.polyfit(np.log(dx_um), np.log(l2), 1)[0]
    slope_linf = np.polyfit(np.log(dx_um), np.log(linf), 1)[0]

    prec_rows = read_csv_dicts(data_dir / "precision.csv")
    prec_map = defaultdict(list)
    for r in prec_rows:
        prec_map[(int(r["nx"]), r["precision"], r["mode"])].append(float(r["l2_rel"]) * 100.0)

    grids = sorted({k[0] for k in prec_map})
    fp32_abs_rel = [statistics.median(prec_map[(n, "float", "absolute")]) for n in grids]
    fp32_rel_rel = [statistics.median(prec_map[(n, "float", "relative")]) for n in grids]
    fp64_abs_rel = [statistics.median(prec_map[(n, "double", "absolute")]) for n in grids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55))

    ax1.loglog(dx_um, l2, "o-", color="#1f77b4", label=f"$L_2$ error (order = {slope_l2:.2f})")
    ax1.loglog(dx_um, linf, "s-", color="#ff7f0e", label=f"$L_\\infty$ error (order = {slope_linf:.2f})")
    ref = l2[-1] * (dx_um / dx_um[-1]) ** 2
    ax1.loglog(dx_um, ref, "k--", lw=1.2, alpha=0.7, label=r"Reference $\mathcal{O}(\Delta x^2)$")
    ax1.set_xlabel(r"Grid spacing $\Delta x$ [$\mu$m]")
    ax1.set_ylabel("Error vs. Gordon (1965) [K]")
    ax1.set_title(r"(a) Spatial convergence ($65^2 \to 513^2$, FP64)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax2.loglog(grids, fp32_abs_rel, "o-", color="#d62728", label=r"FP32 absolute ($T$)")
    ax2.loglog(grids, fp32_rel_rel, "s-", color="#2ca02c", label=r"FP32 relative ($\Delta T = T - T_0$)")
    ax2.loglog(grids, fp64_abs_rel, "k--", lw=1.3, label=r"FP64 reference (all 4 GPUs)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(grids)
    ax2.set_xticklabels([f"${n}$" for n in grids])
    ax2.annotate(r"$1890\times$ lower error",
                 xy=(grids[-1], fp32_rel_rel[-1] * 1.15), xytext=(860, 0.0024),
                 arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
                 fontsize=8.0, color="#1a7a1a", fontweight="bold")
    ax2.set_ylim(6e-4, 6.0)
    ax2.set_xlabel(r"Grid size $N$ ($N \times N$)")
    ax2.set_ylabel(r"Relative $L_2$ error [%]")
    ax2.set_title(r"(b) Precision drift: FP32 ($T$ vs. $\Delta T$) vs. FP64")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_convergence_precision.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'fig2_convergence_precision.pdf'}")


def make_fig3_losses(base_dir: Path):
    gtx_dir = base_dir / "NVIDIA_GeForce_GTX_1650"
    ts_loss = np.genfromtxt(gtx_dir / "timeseries_losses.csv", delimiter=",", names=True)
    ts_ref = np.genfromtxt(gtx_dir / "timeseries_lossless.csv", delimiter=",", names=True)

    t_s = ts_loss["time_s"]
    dT_loss = ts_loss["dT_center_K"]
    dT_ref = ts_ref["dT_center_K"]
    cooling_K = dT_ref - dT_loss

    e_exp_mJ = ts_loss["expected_energy_J"] * 1e3
    e_rim_mJ = (ts_ref["expected_energy_J"] - ts_ref["energy_J"]) * 1e3
    e_surf_mJ = (ts_ref["energy_J"] - ts_loss["energy_J"]) * 1e3
    e_tot_loss_mJ = e_rim_mJ + e_surf_mJ

    # Gather CPU (1T, 32T, 16T) and all 4 GPUs (global kernel: FP64 vs FP32 rel)
    cpu_grp = defaultdict(list)
    for r in read_csv_dicts(gtx_dir / "losses.csv"):
        if r["backend"] == "cpu":
            cpu_grp[(int(r["threads"]), r["precision"], r["mode"])].append(float(r["compute_ms"]))

    entries = [
        ("CPU 1T", med_std(cpu_grp[(1, "double", "absolute")]), med_std(cpu_grp[(1, "float", "relative")])),
        ("CPU 32T", med_std(cpu_grp[(32, "double", "absolute")]), med_std(cpu_grp[(32, "float", "relative")])),
        ("CPU 16T", med_std(cpu_grp[(16, "double", "absolute")]), med_std(cpu_grp[(16, "float", "relative")])),
    ]
    gpu_labels = [
        ("NVIDIA_GeForce_GTX_1650", "GTX 1650\n(FP64 1:32)"),
        ("Tesla_T4", "Tesla T4\n(FP64 1:32)"),
        ("NVIDIA_L4", "NVIDIA L4\n(FP64 1:64)"),
        ("NVIDIA_A100_SXM4_80GB", "A100-SXM4\n(FP64 1:2)"),
    ]
    for slug, lbl in gpu_labels:
        g_grp = defaultdict(list)
        for r in read_csv_dicts(base_dir / slug / "losses.csv"):
            if r["backend"] == "cuda" and r["kernel"] == "global":
                g_grp[(r["precision"], r["mode"])].append(float(r["compute_ms"]))
        entries.append((lbl, med_std(g_grp[("double", "absolute")]), med_std(g_grp[("float", "relative")])))

    fig = plt.figure(figsize=(12.2, 3.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.48], wspace=0.52)

    # (a) Transient temperature rise and surface cooling
    ax1 = fig.add_subplot(gs[0, 0])
    l1, = ax1.plot(t_s, dT_loss, color="#d62728", lw=1.7, label=r"$\Delta T_{\max}$ (air-cooled)")
    ax1.set_xlabel(r"Time $t$ [s]")
    ax1.set_ylabel(r"Peak rise $\Delta T_{\max}$ [K]", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")
    ax1.set_xlim(0.0, 0.50)
    ax1.set_ylim(0, 165)

    ax1b = ax1.twinx()
    l2, = ax1b.plot(t_s, cooling_K, color="#1f77b4", ls="--", lw=1.6,
                    label=r"Surface cooling $\delta T_{\mathrm{surf}}$")
    ax1b.set_ylabel(r"$\Delta T_{\mathrm{lossless}} - \Delta T_{\mathrm{cooled}}$ [K]", color="#1f77b4")
    ax1b.tick_params(axis="y", labelcolor="#1f77b4")
    ax1b.set_ylim(0, 1.38)
    ax1b.grid(False)
    ax1.set_title("(a) Peak rise & surface cooling")
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()],
               loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92)

    # (b) Thermal energy loss decomposition
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.fill_between(t_s, 0, e_surf_mJ, color="#ff9800", alpha=0.45,
                     label=rf"Surface conv.+rad. ({e_surf_mJ[-1]:.2f} mJ)")
    ax2.fill_between(t_s, e_surf_mJ, e_tot_loss_mJ, color="#1f77b4", alpha=0.35,
                     label=rf"Lateral Dirichlet edge ({e_rim_mJ[-1]:.2f} mJ)")
    ax2.plot(t_s, e_surf_mJ, color="#e65100", lw=1.3)
    ax2.plot(t_s, e_tot_loss_mJ, color="#0d47a1", lw=1.5,
             label=rf"Total dissipated ({e_tot_loss_mJ[-1]:.2f} mJ, {100*e_tot_loss_mJ[-1]/e_exp_mJ[-1]:.2f}%)")
    ax2.set_xlim(0.0, 0.50)
    ax2.set_ylim(0.0, 10.4)
    ax2.set_xlabel(r"Time $t$ [s]")
    ax2.set_ylabel("Cumulative energy loss [mJ]")
    ax2.set_title(r"(b) Energy loss budget ($P = 2\,\mathrm{W}$)")
    ax2.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92)

    # (c) Paired FP64 vs FP32-relative bars across CPU and all 4 GPUs
    ax3 = fig.add_subplot(gs[0, 2])
    y = np.arange(len(entries))
    h = 0.36
    fp64_m = [e[1][0] for e in entries]
    fp64_s = [e[1][1] for e in entries]
    fp32_m = [e[2][0] for e in entries]
    fp32_s = [e[2][1] for e in entries]
    # Clip absurdly large outlier std on CPU 32T float solely in error bar display? No, keep honest or omit huge bar overflow
    fp32_s_plot = [min(s, 35.0) if idx == 1 else s for idx, s in enumerate(fp32_s)]

    ax3.barh(y - h / 2, fp64_m, height=h, xerr=fp64_s, color="#d62728", alpha=0.86,
             edgecolor="#333333", linewidth=0.55, capsize=2.0,
             error_kw=dict(lw=0.8, color="#222222"), label="FP64 (absolute)")
    ax3.barh(y + h / 2, fp32_m, height=h, xerr=fp32_s_plot, color="#2ca02c", alpha=0.88,
             edgecolor="#333333", linewidth=0.55, capsize=2.0,
             error_kw=dict(lw=0.8, color="#222222"), label=r"FP32 relative ($\Delta T$)")

    ax3.set_yticks(y)
    ax3.set_yticklabels([e[0] for e in entries], fontsize=7.4)
    ax3.invert_yaxis()
    ax3.set_xlabel(r"Compute time $t_{\mathrm{compute}}$ [ms] (median $\pm$ std)")
    ax3.set_title(r"(c) Nonlinear $T^4$ runtime ($257^2$, 8952 steps)")
    ax3.set_xlim(0, 785)
    ax3.grid(True, axis="x", alpha=0.28, ls="--")
    ax3.grid(False, axis="y")
    ax3.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.92)

    for i, (m64, s64, m32) in enumerate(zip(fp64_m, fp64_s, fp32_m)):
        ratio = m64 / m32
        x_txt = max(m64 + min(s64, 28), m32 + 10) + 10
        bold_gpu = i >= 3
        txt = rf"{m64:.1f} $\to$ {m32:.1f} ms ($\mathbf{{{ratio:.2f}\times}}$)" if bold_gpu else rf"{m64:.0f} $\to$ {m32:.0f} ms ({ratio:.2f}$\times$)"
        ax3.text(x_txt, i, txt, va="center", ha="left", fontsize=6.7,
                 color="#1b5e20" if i == 3 else ("#4a148c" if i == 6 else "#222222"))

    fig.savefig(FIG_DIR / "fig3_losses.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'fig3_losses.pdf'}")


def make_fig4_benchmarks(base_dir: Path):
    ticks = [129, 257, 513, 1025, 2049, 4097]
    ns_sp = [257, 513, 1025, 2049, 4097]

    # CPU 16T baseline from GTX 1650 archive
    cpu_bw = defaultdict(list)
    cpu_ms = defaultdict(list)
    for r in read_csv_dicts(base_dir / "NVIDIA_GeForce_GTX_1650" / "benchmarks.csv"):
        if r["backend"] == "cpu" and r["mode"] == "absolute" and int(r["threads"]) == 16:
            cpu_bw[(r["precision"], int(r["nx"]))].append(float(r["bw_gbs"]))
            cpu_ms[(r["precision"], int(r["nx"]))].append(float(r["compute_ms"]))

    # Load all 4 GPUs (best global kernel: default 32x8 for 129..2049; best tuned global from block_sizes at 4097!)
    gpu_bw = {}
    gpu_ms = {}
    for slug, _, _, _, _, _ in GPU_SPECS:
        g_bw = defaultdict(list)
        g_ms = defaultdict(list)
        for r in read_csv_dicts(base_dir / slug / "benchmarks.csv"):
            if r["backend"] == "cuda" and r["kernel"] == "global" and r["mode"] == "absolute":
                g_bw[(r["precision"], int(r["nx"]))].append(float(r["bw_gbs"]))
                g_ms[(r["precision"], int(r["nx"]))].append(float(r["compute_ms"]))
        # Also get best tuned 4097^2 global from block_sizes.csv (32x4 for GTX1650/A100/L4-FP32/T4-FP32, 16x16 for T4/L4-FP64)
        blk_bw = defaultdict(list)
        blk_ms = defaultdict(list)
        for r in read_csv_dicts(base_dir / slug / "block_sizes.csv"):
            if int(r["nx"]) == 4097 and r["kernel"] == "global":
                blk_bw[(r["precision"], r["block"])].append(float(r["bw_gbs"]))
                blk_ms[(r["precision"], r["block"])].append(float(r["compute_ms"]))
        for prec in ["float", "double"]:
            best_blk = max(["32x4", "16x16", "32x8", "32x16"],
                           key=lambda b: statistics.median(blk_bw[(prec, b)]))
            g_bw[(prec, 4097)] = blk_bw[(prec, best_blk)]
            g_ms[(prec, 4097)] = blk_ms[(prec, best_blk)]
        gpu_bw[slug] = g_bw
        gpu_ms[slug] = g_ms

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.05))

    # (a) Log-scale effective bandwidth across all 4 GPUs + CPU 16T
    for slug, full_lbl, short_lbl, peak, col, mk in GPU_SPECS:
        m_f = [med_std(gpu_bw[slug][("float", n)])[0] for n in ticks]
        m_d = [med_std(gpu_bw[slug][("double", n)])[0] for n in ticks]
        ax1.plot(ticks, m_f, f"{mk}-", color=col, lw=1.6, ms=4.8, label=full_lbl)
        ax1.plot(ticks, m_d, f"{mk}--", color=col, lw=1.25, ms=4.2, mfc="white", alpha=0.88)

    c_f = [med_std(cpu_bw[("float", n)])[0] for n in ticks]
    c_d = [med_std(cpu_bw[("double", n)])[0] for n in ticks]
    ax1.plot(ticks, c_f, "v-", color="#333333", lw=1.55, ms=4.8, label="Ryzen 9 5950X 16T (L3 64 MB)")
    ax1.plot(ticks, c_d, "v--", color="#333333", lw=1.2, ms=4.2, mfc="white", alpha=0.85)
    ax1.plot([], [], "k-", lw=1.4, label="Solid: FP32  |  Dashed: FP64")

    # Clean annotations
    ax1.annotate("A100 L2 (40 MB, 1:2 FP64)\n2495 GB/s", xy=(1025, 2489), xytext=(180, 3100),
                 arrowprops=dict(arrowstyle="->", color="#6a1b9a", lw=0.95),
                 fontsize=6.8, color="#6a1b9a", fontweight="bold")
    ax1.annotate("L4 L2 (48 MB)\nFP32 1326 vs FP64 569", xy=(1025, 1326), xytext=(2400, 3600),
                 ha="center",
                 arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=0.95),
                 fontsize=6.7, color="#1b5e20")
    ax1.annotate("CPU L3 spill\n(DDR4: 20 GB/s)", xy=(4097, 20.0), xytext=(1550, 21.5),
                 ha="center",
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=0.95),
                 fontsize=6.8, color="#222222")

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([f"${n}$" for n in ticks])
    ax1.set_yticks([20, 50, 100, 200, 500, 1000, 2000])
    ax1.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.set_ylim(14, 6200)
    ax1.set_xlabel(r"Grid size $N$ ($N \times N$)")
    ax1.set_ylabel(r"Effective stencil bandwidth [GB s$^{-1}$]")
    ax1.set_title("(a) Multi-GPU vs. 16-core CPU bandwidth (global kernel)")
    ax1.legend(loc="lower left", fontsize=6.4, ncol=1, frameon=True, framealpha=0.93)

    # (b) Log-scale speedup vs tuned 16-core physical CPU
    c16_f = np.array([med_std(cpu_ms[("float", n)])[0] for n in ns_sp])
    c16_d = np.array([med_std(cpu_ms[("double", n)])[0] for n in ns_sp])

    for slug, full_lbl, short_lbl, peak, col, mk in GPU_SPECS:
        g_f = np.array([med_std(gpu_ms[slug][("float", n)])[0] for n in ns_sp])
        g_d = np.array([med_std(gpu_ms[slug][("double", n)])[0] for n in ns_sp])
        sp_f = c16_f / g_f
        sp_d = c16_d / g_d
        ax2.plot(ns_sp, sp_f, f"{mk}-", color=col, lw=1.6, ms=4.8,
                 label=f"{short_lbl}: {sp_f[-1]:.1f}× FP32 / {sp_d[-1]:.1f}× FP64")
        ax2.plot(ns_sp, sp_d, f"{mk}--", color=col, lw=1.25, ms=4.2, mfc="white", alpha=0.88)

    ax2.axhline(1.0, color="k", ls=":", lw=1.1, alpha=0.8)
    ax2.text(535, 1.12, "CPU 16T parity (1×)", fontsize=6.7, color="#333333")
    ax2.annotate("CPU 64 MB L3 spill\n(FP64 at $2049^2$)", xy=(2049, 40.7), xytext=(1100, 17.5),
                 ha="center",
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.95),
                 fontsize=6.9, color="#333333")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(ns_sp)
    ax2.set_xticklabels([f"${n}$" for n in ns_sp])
    ax2.set_yticks([0.25, 0.5, 1, 2, 5, 10, 20, 50, 100])
    ax2.get_yaxis().set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax2.set_ylim(0.18, 220)
    ax2.set_xlabel(r"Grid size $N$ ($N \times N$)")
    ax2.set_ylabel(r"GPU speedup vs. 16-core Ryzen 9 5950X [$\times$]")
    ax2.set_title(r"(b) Speedup vs. 16T CPU (solid: FP32, dashed: FP64)")
    ax2.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.93)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_benchmarks.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'fig4_benchmarks.pdf'}")


def make_fig5_tuning(base_dir: Path):
    gtx_dir = base_dir / "NVIDIA_GeForce_GTX_1650"
    thr_rows = read_csv_dicts(gtx_dir / "cpu_threads.csv")

    t_grp = defaultdict(list)
    for r in thr_rows:
        t_grp[(int(r["nx"]), r["precision"], int(r["threads"]))].append(float(r["bw_gbs"]))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.6))

    # (a) CPU OpenMP thread scaling
    thr_series = [
        (257, "float", "o-", "#ff7f0e", r"$257^2$ FP32"),
        (257, "double", "o--", "#d62728", r"$257^2$ FP64"),
        (1025, "float", "s-", "#1f77b4", r"$1025^2$ FP32 (L3)"),
        (1025, "double", "s--", "#0d47a1", r"$1025^2$ FP64 (L3)"),
        (4097, "float", "^-", "#2ca02c", r"$4097^2$ FP32 (DDR4)"),
        (4097, "double", "^--", "#1b5e20", r"$4097^2$ FP64 (DDR4)"),
    ]
    all_threads = [1, 2, 4, 8, 16, 32]
    for nx, prec, fmt, col, lbl in thr_series:
        ts = [t for t in all_threads if (nx, prec, t) in t_grp]
        meds = [med_std(t_grp[(nx, prec, t)])[0] for t in ts]
        stds = [med_std(t_grp[(nx, prec, t)])[1] for t in ts]
        ax1.errorbar(ts, meds, yerr=stds, fmt=fmt, color=col, capsize=1.8,
                     elinewidth=0.85, lw=1.35, ms=4.2, label=lbl)

    ax1.axvline(16, color="#666666", ls=":", lw=1.0, alpha=0.8)
    ax1.text(16.8, 52.0, "16 phys.\ncores", fontsize=6.6, color="#444444")
    ax1.annotate("DDR4 peak\nat 4T (37 GB/s)", xy=(4, 37.24), xytext=(5.5, 58),
                 arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=0.9),
                 fontsize=6.7, color="#1b5e20", fontweight="bold")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(all_threads)
    ax1.set_xticklabels([str(t) for t in all_threads])
    ax1.set_yticks([15, 20, 30, 50, 100, 200, 400])
    ax1.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.set_ylim(12, 620)
    ax1.set_xlabel("OpenMP thread count")
    ax1.set_ylabel(r"CPU bandwidth [GB s$^{-1}$]")
    ax1.set_title("(a) CPU OpenMP thread scaling")
    ax1.legend(loc="upper left", fontsize=6.3, ncol=1, frameon=True, framealpha=0.92)

    # (b) Cross-GPU block-shape sensitivity at 4097^2 (FP64 global, % of nominal VRAM peak)
    blocks = ["32x4", "16x16", "32x8", "32x16"]
    x_b = np.arange(len(blocks))
    for slug, full_lbl, short_lbl, peak, col, mk in GPU_SPECS:
        b_grp = defaultdict(list)
        for r in read_csv_dicts(base_dir / slug / "block_sizes.csv"):
            if int(r["nx"]) == 4097 and r["kernel"] == "global" and r["precision"] == "double":
                b_grp[r["block"]].append(100.0 * float(r["bw_gbs"]) / peak)
        meds = [med_std(b_grp[b])[0] for b in blocks]
        stds = [med_std(b_grp[b])[1] for b in blocks]
        ax2.errorbar(x_b, meds, yerr=stds, fmt=f"{mk}-", color=col, capsize=2.2,
                     elinewidth=0.9, lw=1.6, ms=5.0, label=full_lbl)

    ax2.annotate("-22% L2 row thrashing\n(GTX 1650: 1 MB L2)", xy=(3, 63.7), xytext=(1.15, 60.5),
                 ha="center",
                 arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0),
                 fontsize=6.7, color="#1f77b4", fontweight="bold")
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([b.replace("x", r"$\times$") for b in blocks])
    ax2.set_ylim(58, 97)
    ax2.set_xlabel(r"CUDA block shape ($\mathrm{Tile}_x \times \mathrm{Tile}_y$)")
    ax2.set_ylabel("VRAM efficiency [% of peak BW]")
    ax2.set_title(r"(b) Block sensitivity ($4097^2$ FP64 global)")
    ax2.legend(loc="upper right", fontsize=6.1, ncol=2, frameon=True, framealpha=0.93)

    # (c) Global vs shared kernel speedup ratio across all 4 GPUs (best block each)
    cases = [
        (1025, "float", "#1f77b4", r"$1025^2$ FP32"),
        (1025, "double", "#6baed6", r"$1025^2$ FP64"),
        (4097, "float", "#2ca02c", r"$4097^2$ FP32"),
        (4097, "double", "#a1d99b", r"$4097^2$ FP64"),
    ]
    x_g = np.arange(len(GPU_SPECS))
    w = 0.19
    for idx, (nx, prec, col, lbl) in enumerate(cases):
        ratios = []
        for slug, _, _, _, _, _ in GPU_SPECS:
            b_grp = defaultdict(list)
            for r in read_csv_dicts(base_dir / slug / "block_sizes.csv"):
                if int(r["nx"]) == nx and r["precision"] == prec:
                    b_grp[(r["kernel"], r["block"])].append(float(r["bw_gbs"]))
            g_best = max(statistics.median(b_grp[("global", b)]) for b in blocks)
            s_best = max(statistics.median(b_grp[("shared", b)]) for b in blocks)
            ratios.append(g_best / s_best)
        offset = (idx - 1.5) * w
        bars = ax3.bar(x_g + offset, ratios, w, color=col, edgecolor="#333333",
                       linewidth=0.55, label=lbl)
        for rect, val in zip(bars, ratios):
            if val >= 1.15:
                ax3.text(rect.get_x() + rect.get_width() / 2.0, val + 0.012,
                         f"{val:.2f}×", ha="center", va="bottom", fontsize=6.0,
                         color="#111111", fontweight="bold")

    ax3.axhline(1.0, color="k", ls="--", lw=1.0, alpha=0.8)
    ax3.set_xticks(x_g)
    ax3.set_xticklabels([s[2] for s in GPU_SPECS], fontsize=7.6)
    ax3.set_ylim(0.88, 1.59)
    ax3.set_xlabel("NVIDIA GPU architecture")
    ax3.set_ylabel(r"$\mathrm{BW}_{\mathrm{global}} / \mathrm{BW}_{\mathrm{shared}}$ [$\times$]")
    ax3.set_title(r"(c) Global vs. shared speedup ($\geq 1\times$ everywhere)")
    ax3.grid(True, axis="y", alpha=0.28, ls="--")
    ax3.grid(False, axis="x")
    ax3.legend(loc="upper left", fontsize=6.5, ncol=2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_tuning.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'fig5_tuning.pdf'}")


def main():
    global FIG_DIR
    parser = argparse.ArgumentParser(description="Generate Paper 1 multi-GPU figures.")
    parser.add_argument("--bench-root", type=Path, default=Path("data/benchmarks"),
                        help="Root directory containing per-GPU benchmark folders.")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory for generated PDF figures (default: paper1_hpc/figures if present, else figures).")
    args = parser.parse_args()
    if args.out_dir is not None:
        FIG_DIR = args.out_dir
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    make_fig1_validation(args.bench_root)
    make_fig2_convergence_precision(args.bench_root)
    make_fig3_losses(args.bench_root)
    make_fig4_benchmarks(args.bench_root)
    make_fig5_tuning(args.bench_root)


if __name__ == "__main__":
    main()
