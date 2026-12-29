#include "params.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace glass2d;

template <typename Real>
void step_cpu(
    const Real* __restrict__ src,
    Real* __restrict__ dst,
    const Real* __restrict__ src_q,
    int nx, int ny,
    Real fox, Real foy,
    Real c_conv, Real c_rad,
    Real T0_r, Real Tamb_r, Real Tamb4,
    bool has_losses, bool rel, bool is_neumann) {

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 1; j < ny - 1; ++j) {
        const size_t row = static_cast<size_t>(j) * nx;
        for (int i = 1; i < nx - 1; ++i) {
            const size_t idx = row + i;
            const Real tc = src[idx];
            Real val = tc
                + fox * (src[idx - 1] - Real(2) * tc + src[idx + 1])
                + foy * (src[idx - nx] - Real(2) * tc + src[idx + nx])
                + src_q[idx];

            if (has_losses) {
                const Real T_abs = rel ? (T0_r + tc) : tc;
                const Real T2 = T_abs * T_abs;
                const Real T4 = T2 * T2;
                val -= c_conv * (T_abs - Tamb_r) + c_rad * (T4 - Tamb4);
            }
            dst[idx] = val;
        }
    }

    if (is_neumann) {
        for (int i = 0; i < nx; ++i) {
            dst[i] = dst[nx + i];
            dst[static_cast<size_t>(ny - 1) * nx + i] =
                dst[static_cast<size_t>(ny - 2) * nx + i];
        }
        for (int j = 0; j < ny; ++j) {
            const size_t row = static_cast<size_t>(j) * nx;
            dst[row] = dst[row + 1];
            dst[row + nx - 1] = dst[row + nx - 2];
        }
    }
}

template <typename Real>
void run_cpu_simulation(const SimParams& p, const RunOptions& opt) {
    const int nx = p.nx;
    const int ny = p.ny;
    const size_t ntotal = static_cast<size_t>(nx) * ny;

    const Real init_val = opt.relative_temp ? Real(0) : static_cast<Real>(p.T0);
    std::vector<Real> T_curr(ntotal, init_val);
    std::vector<Real> T_next(ntotal, init_val);
    const std::vector<Real> S = build_source_step<Real>(p);

    const Real fox = static_cast<Real>(p.alpha() * p.dt / (p.dx() * p.dx()));
    const Real foy = static_cast<Real>(p.alpha() * p.dt / (p.dy() * p.dy()));
    const Real rho_cp_d = static_cast<Real>(p.density * p.specific_heat * p.thickness);
    const Real c_conv = static_cast<Real>((2.0 * p.h_conv * p.dt) / rho_cp_d);
    const Real c_rad = static_cast<Real>((2.0 * SIGMA_SB * p.emissivity * p.dt) / rho_cp_d);
    const Real T0_r = static_cast<Real>(p.T0);
    const Real Tamb_r = static_cast<Real>(p.T_amb);
    const Real Tamb4 = Tamb_r * Tamb_r * Tamb_r * Tamb_r;
    const bool has_losses = (p.h_conv != 0.0 || p.emissivity != 0.0);
    const bool is_neumann = (p.bc_type == BCType::Neumann);
    const bool rel = opt.relative_temp;

    int active_threads = 1;
#ifdef _OPENMP
    if (opt.threads > 0) {
        omp_set_num_threads(opt.threads);
    }
    active_threads = omp_get_max_threads();
#endif

    // Optional untimed warm-up to wake OpenMP thread pool and CPU boost clocks
    if (opt.warmup_steps > 0) {
        for (int w = 0; w < opt.warmup_steps; ++w) {
            step_cpu(T_curr.data(), T_next.data(), S.data(), nx, ny,
                     fox, foy, c_conv, c_rad, T0_r, Tamb_r, Tamb4,
                     has_losses, rel, is_neumann);
            std::swap(T_curr, T_next);
        }
        std::fill(T_curr.begin(), T_curr.end(), init_val);
        std::fill(T_next.begin(), T_next.end(), init_val);
    }

    std::ofstream ts_out;
    const bool record_ts = !opt.timeseries_csv.empty();
    int ts_stride = 1;
    if (record_ts) {
        ts_out.open(opt.timeseries_csv);
        if (!ts_out.is_open()) {
            throw std::runtime_error("Cannot open timeseries CSV: " + opt.timeseries_csv);
        }
        ts_out << "step,time_s,T_center_K,dT_center_K,T_max_K,energy_J,expected_energy_J\n";
        ts_stride = std::max(1, p.steps / 100);
        append_timeseries_row(ts_out, 0, p, T_curr, opt.relative_temp);
    }

    const auto t_start = std::chrono::steady_clock::now();

    for (int step = 0; step < p.steps; ++step) {
        step_cpu(T_curr.data(), T_next.data(), S.data(), nx, ny,
                 fox, foy, c_conv, c_rad, T0_r, Tamb_r, Tamb4,
                 has_losses, rel, is_neumann);
        std::swap(T_curr, T_next);

        if (record_ts && ((step + 1) % ts_stride == 0 || step + 1 == p.steps)) {
            append_timeseries_row(ts_out, step + 1, p, T_curr, opt.relative_temp);
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();

    const Diagnostics diag = compute_diagnostics(p, T_curr, opt.relative_temp);
    const std::string kernel_label = (active_threads > 1) ? "omp" : "serial";

    print_summary("cpu", kernel_label, opt.precision, opt.relative_temp,
                  p, elapsed_ms, elapsed_ms, sizeof(Real), diag);

    if (opt.save_profile) {
        const std::string prof_path =
            opt.out_dir + "/profile_cpu_" + opt.precision + ".csv";
        save_profile_x(prof_path, p, T_curr, opt.relative_temp);
    }
    if (opt.save_field) {
        const std::string field_path =
            opt.out_dir + "/field_cpu_" + opt.precision + ".bin";
        save_field_bin(field_path, p, T_curr, opt.relative_temp);
    }
    if (!opt.bench_csv.empty()) {
        append_benchmark_csv(opt.bench_csv, "cpu", "CPU", kernel_label, "na",
                             opt.precision, opt.relative_temp, active_threads,
                             opt.run_id, opt.tag, p,
                             elapsed_ms, elapsed_ms, sizeof(Real), diag);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        RunOptions opt = parse_cli(argc, argv);
        SimParams p;
        load_config(opt.config_path, p);
        apply_overrides(opt, p);

        if (opt.precision == "float") {
            run_cpu_simulation<float>(p, opt);
        } else if (opt.precision == "double") {
            run_cpu_simulation<double>(p, opt);
        } else {
            throw std::runtime_error("Unsupported precision: " + opt.precision);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << "\n";
        return 1;
    }
}
