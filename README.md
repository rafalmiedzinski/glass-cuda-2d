# glass-cuda-2d

[![DOI](https://zenodo.org/badge/github/1516351674.svg)](https://doi.org/10.5281/zenodo.25747780)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Open-source, analytically validated **CUDA C++** and **OpenMP C++** finite-difference solver for 2D transient heat conduction in a thin isotropic optical glass plate irradiated by a continuous-wave (CW) Gaussian laser beam, including convective and nonlinear Stefan–Boltzmann ($T^4$) surface losses.

This repository accompanies our manuscript submitted to *Computer Physics Communications*:

> R. Miedziński and I. Fuks-Janczarek, *"Demystifying Consumer GPUs for Scientific Computing: Analytically Validated 2D CUDA Thermal Modeling of Laser-Heated Glass"* (2026).

It builds directly upon our earlier multi-threaded CPU 3D Z-scan thermal simulator ([Z-lambda](https://github.com/rafalmiedzinski/Z-lambda), *SoftwareX* 24, 101535, 2023).

## Physical Model and Analytical Verification

The temperature field $T(x, y, t)$ in a thin glass plate of lateral dimensions $L_x \times L_y$ and thickness $d \ll L_x, L_y$ obeys:

$$\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + \frac{q(x, y)}{\rho c_w} - \frac{2h}{\rho c_w d}(T - T_{\text{amb}}) - \frac{2\varepsilon\sigma}{\rho c_w d}(T^4 - T_{\text{amb}}^4),$$

with thermal diffusivity $\alpha = \lambda / (\rho c_w)$ and CW $\mathrm{TEM}_{00}$ Gaussian volumetric heat source:

$$q(x, y) = \frac{2 P_{\text{abs}}}{\pi w_0^2 d} \exp\!\left(-\frac{2(x^2 + y^2)}{w_0^2}\right), \qquad P_{\text{abs}} = \beta_{\text{th}}(1 - R)\left(1 - e^{-\alpha_{\text{opt}} d}\right) P.$$

In the lossless limit ($h = 0$, $\varepsilon = 0$), the solver validates itself directly against the exact analytical thermal-lens solution of Gordon et al. (*J. Appl. Phys.* 36, 3, 1965) via built-in double-precision exponential-integral $E_1(u)$ evaluation and trapezoidal thermal energy conservation:

$$\Delta T_{\text{ref}}(r, t) = \frac{P_{\text{abs}}}{4\pi \lambda d}\left[E_1\!\left(\frac{2r^2}{w_0^2(1 + 2t/t_c)}\right) - E_1\!\left(\frac{2r^2}{w_0^2}\right)\right], \qquad t_c = \frac{w_0^2}{4\alpha}.$$

## Key Features

- **Pedagogical, zero-dependency C++17/CUDA architecture:** Three concise source files (`src/params.hpp`, `src/cpu_solver.cpp`, `src/cuda_solver.cu`) using only the C++17 standard library, OpenMP, and the CUDA Runtime API.
- **Two CUDA stencil kernels & configurable block geometry:** Coalesced global-memory 5-point stencil (`--kernel global`) and templated 2D `__shared__` halo tiling (`--kernel shared`) across `--block 16x16|32x4|32x8|32x16`, using zero-copy device-pointer ping-pong (`std::swap`) and host-side CFL verification.
- **Floating-point precision study (`FP32` vs. `FP64`):** Templated solvers (`--precision float|double`) plus relative-temperature mode (`--relative`, solving for $\theta = T - T_0$) that eliminates `FP32` rounding drift ($1890\times$ lower $L_2$ error at $4097^2$) and overcomes $1{:}32$/$1{:}64$ consumer-GPU `FP64` throttling on nonlinear $T^4$ cooling.
- **Compact binary 2D field output (`.bin`):** 16-byte header (`int32_t nx`, `int32_t ny`, `double time_s`) followed by the contiguous `nx * ny` IEEE-754 `double` temperature array in Kelvin.
- **Archived multi-GPU benchmark datasets:** Complete, hardware-tagged, multi-repeat benchmark archives from four NVIDIA GPUs (**GeForce GTX 1650**, **Tesla T4**, **NVIDIA L4**, **A100-SXM4-80GB**) and a 16-core/32-thread **AMD Ryzen 9 5950X** CPU.

## Repository Structure

```text
glass-cuda-2d/
├── src/
│   ├── params.hpp                   # Parameters, CLI/config parser, CFL check, Gordon E1, binary I/O
│   ├── cpu_solver.cpp               # Templated OpenMP CPU reference solver (FP32/FP64)
│   └── cuda_solver.cu               # Templated CUDA solver (global & shared kernels, block shapes)
├── configs/
│   ├── validation.cfg               # Lossless conduction (h=0, eps=0) for Gordon (1965) validation
│   └── glass_losses.cfg             # Air-cooled glass plate (h=25 W/m^2K, eps=0.95, P=2 W, t=0.5 s)
├── scripts/
│   ├── run_full_suite.sh            # Unified reproducible 6-stage benchmark & validation driver
│   ├── run_benchmarks.sh            # Lightweight local benchmark helper
│   ├── summarize_benchmarks.py      # Statistical summary (median, mean ± std) across archives
│   ├── generate_paper1_figures.py   # Reproduces all 5 publication vector PDF figures from data/
│   ├── validate_and_plot.py         # Quick diagnostic plotting for local runs in results/
│   └── cloud_gpu_benchmark.ipynb    # Self-contained Google Colab notebook for cloud GPUs
├── data/
│   └── benchmarks/
│       ├── NVIDIA_GeForce_GTX_1650/ # Turing TU117 (75 W, GDDR5, 1 MB L2) + Ryzen 9 5950X CPU
│       ├── Tesla_T4/                # Turing TU104 (70 W, GDDR6, 4 MB L2)
│       ├── NVIDIA_L4/               # Ada AD104 (72 W, GDDR6, 48 MB L2)
│       └── NVIDIA_A100_SXM4_80GB/   # Ampere GA100 (400 W, HBM2e, 40 MB L2, 1:2 FP64)
├── results/                         # Default scratch directory for local runs
├── Makefile
└── LICENSE
```

## Quick Start (Linux + NVIDIA GPU)

### 1. Prerequisites

```bash
sudo apt update
sudo apt install build-essential nvidia-cuda-toolkit python3-numpy python3-matplotlib
```

### 2. Build

The default CUDA target architecture is `sm_75` (Turing). Override `ARCH` for your GPU (or let `scripts/run_full_suite.sh` auto-detect it):

```bash
make all                  # builds glass2d_cpu and glass2d_cuda (sm_75)
make all ARCH=sm_80       # Ampere (e.g., A100)
make all ARCH=sm_89       # Ada Lovelace (e.g., L4, RTX 40xx)
```

### 3. Single Validation & Nonlinear Loss Runs

```bash
# Analytical Gordon (1965) validation (FP64, 257x257)
./glass2d_cpu  --config configs/validation.cfg --precision double --threads 16
./glass2d_cuda --config configs/validation.cfg --precision double --kernel global --block 32x4 --save-field

# Air-cooled glass plate with convective + T^4 radiative losses (relative FP32 vs FP64)
./glass2d_cuda --config configs/glass_losses.cfg --precision float --relative --kernel global --block 32x4
./glass2d_cuda --config configs/glass_losses.cfg --precision double --kernel global --block 32x4
```

### 4. Reproducing the Full Benchmark Suite

Run the complete, hardware-tagged 6-stage benchmark suite (analytical convergence, `FP32`/`FP64` drift, nonlinear $T^4$ cooling, OpenMP CPU thread scaling, CUDA block-size sweep, and full $129^2 \to 4097^2$ scaling with 20 warm-up steps and 5 sequential repeats):

```bash
chmod +x scripts/run_full_suite.sh
./scripts/run_full_suite.sh            # CPU + GPU
./scripts/run_full_suite.sh --skip-cpu # GPU-only (e.g., cloud instances)
```

On Google Colab (T4, L4, A100), open and run `scripts/cloud_gpu_benchmark.ipynb` directly.

### 5. Reproducing All Manuscript Figures from Archived Data

```bash
python3 scripts/summarize_benchmarks.py --bench-root data/benchmarks
python3 scripts/generate_paper1_figures.py --bench-root data/benchmarks --out-dir figures
```

This generates `fig1_validation.pdf` through `fig5_tuning.pdf` directly from the archived raw CSV and binary `.bin` files in `data/benchmarks/`.

## Summary of Archived Benchmark Results

| Device | Arch (L2) | Peak BW | $257^2$ $T^4$ Losses (`FP64` $\to$ `FP32 rel`) | $4097^2$ Sust. BW (`FP32` / `FP64`) | Speedup vs. 16T CPU (`FP32` / `FP64` / Cross) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ryzen 9 5950X (16T)** | Zen 3 (64 MB L3) | ~37 GB/s DDR4 | 88.9 $\to$ 60.9 ms (1.46$\times$) | 23.0 / 19.8 GB/s | 1.0$\times$ / 1.0$\times$ / 1.0$\times$ |
| **GeForce GTX 1650 (75 W)** | Turing (1 MB L2) | 128 GB/s | 264.6 $\to$ 32.4 ms (8.17$\times$) | 102.9 / 106.1 GB/s | 4.5$\times$ / 5.4$\times$ / 10.4$\times$ |
| **Tesla T4 (70 W)** | Turing (4 MB L2) | 320 GB/s | 105.6 $\to$ 26.7 ms (3.96$\times$) | 231.2 / 219.6 GB/s | 10.0$\times$ / 11.1$\times$ / 23.4$\times$ |
| **NVIDIA L4 (72 W)** | Ada (48 MB L2) | 300 GB/s | 65.9 $\to$ 25.8 ms (2.56$\times$) | 251.3 / 246.2 GB/s | 10.9$\times$ / 12.4$\times$ / 25.4$\times$ |
| **A100-SXM4-80GB (400 W)** | Ampere (40 MB L2) | 2039 GB/s | 30.6 $\to$ 28.6 ms (1.07$\times$) | 1463.1 / 1594.5 GB/s | 63.5$\times$ / 80.5$\times$ / 147.8$\times$ |

## Citation

If you use this software or archived multi-GPU benchmark dataset in your research, please cite the Zenodo archive (`v1.0.0`) and our preceding *Z-lambda* software paper:

```bibtex
@software{miedzinski2026glasscuda2d,
  author    = {Rafa{\l} Miedzi{\'n}ski and Izabela Fuks-Janczarek},
  title     = {glass-cuda-2d: Analytically Validated 2D CUDA C++ and OpenMP Thermal Solver for Laser-Heated Glass (v1.0.0)},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.0},
  doi       = {10.5281/zenodo.25747780},
  url       = {https://doi.org/10.5281/zenodo.25747780}
}

@article{MIEDZINSKI2023101535,
  title   = {Z-lambda: A terminal-based software for simulation of heat transfer during Z-scan experiments in transparent solids},
  author  = {Rafa{\l} Miedzi{\'n}ski and Izabela Fuks-Janczarek},
  journal = {SoftwareX},
  volume  = {24},
  pages   = {101535},
  year    = {2023},
  doi     = {10.1016/j.softx.2023.101535}
}
```

*(BibTeX entry for the accompanying Computer Physics Communications manuscript will be added upon publication.)*

## License

Released under the [MIT License](LICENSE).
