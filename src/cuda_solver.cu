#include "params.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::ostringstream oss__;                                         \
            oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__          \
                  << " (" << #call << "): " << cudaGetErrorString(err__);     \
            throw std::runtime_error(oss__.str());                            \
        }                                                                     \
    } while (0)

namespace {

using namespace glass2d;

template <typename Real>
__global__ void heat_step_global(
    const Real* __restrict__ T_curr,
    Real* __restrict__ T_next,
    const Real* __restrict__ S,
    int nx, int ny,
    Real fox, Real foy,
    Real c_conv, Real c_rad,
    Real T0, Real T_amb, Real Tamb4,
    bool has_losses, bool relative_temp) {

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i <= 0 || i >= nx - 1 || j <= 0 || j >= ny - 1) return;

    const size_t idx = static_cast<size_t>(j) * nx + i;
    const Real tc = T_curr[idx];

    Real val = tc
        + fox * (T_curr[idx - 1] - Real(2) * tc + T_curr[idx + 1])
        + foy * (T_curr[idx - nx] - Real(2) * tc + T_curr[idx + nx])
        + S[idx];

    if (has_losses) {
        const Real T_abs = relative_temp ? (T0 + tc) : tc;
        const Real T2 = T_abs * T_abs;
        const Real T4 = T2 * T2;
        val -= c_conv * (T_abs - T_amb) + c_rad * (T4 - Tamb4);
    }

    T_next[idx] = val;
}

template <typename Real, int TileX, int TileY>
__global__ void heat_step_shared(
    const Real* __restrict__ T_curr,
    Real* __restrict__ T_next,
    const Real* __restrict__ S,
    int nx, int ny,
    Real fox, Real foy,
    Real c_conv, Real c_rad,
    Real T0, Real T_amb, Real Tamb4,
    bool has_losses, bool relative_temp) {

    __shared__ Real tile[TileY + 2][TileX + 2];

    const int i = blockIdx.x * TileX + threadIdx.x;
    const int j = blockIdx.y * TileY + threadIdx.y;
    const int tx = threadIdx.x + 1;
    const int ty = threadIdx.y + 1;

    if (i < nx && j < ny) {
        const size_t idx = static_cast<size_t>(j) * nx + i;
        tile[ty][tx] = T_curr[idx];

        if (threadIdx.x == 0 && i > 0) {
            tile[ty][0] = T_curr[idx - 1];
        }
        if (threadIdx.x == TileX - 1 && i + 1 < nx) {
            tile[ty][tx + 1] = T_curr[idx + 1];
        }
        if (threadIdx.y == 0 && j > 0) {
            tile[0][tx] = T_curr[idx - nx];
        }
        if (threadIdx.y == TileY - 1 && j + 1 < ny) {
            tile[ty + 1][tx] = T_curr[idx + nx];
        }
    }

    __syncthreads();

    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        const size_t idx = static_cast<size_t>(j) * nx + i;
        const Real tc = tile[ty][tx];

        Real val = tc
            + fox * (tile[ty][tx - 1] - Real(2) * tc + tile[ty][tx + 1])
            + foy * (tile[ty - 1][tx] - Real(2) * tc + tile[ty + 1][tx])
            + S[idx];

        if (has_losses) {
            const Real T_abs = relative_temp ? (T0 + tc) : tc;
            const Real T2 = T_abs * T_abs;
            const Real T4 = T2 * T2;
            val -= c_conv * (T_abs - T_amb) + c_rad * (T4 - Tamb4);
        }

        T_next[idx] = val;
    }
}

template <typename Real>
__global__ void apply_neumann_bc(Real* __restrict__ T, int nx, int ny) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nx) {
        T[tid] = T[nx + tid];
        T[static_cast<size_t>(ny - 1) * nx + tid] =
            T[static_cast<size_t>(ny - 2) * nx + tid];
    }
    if (tid < ny) {
        const size_t row = static_cast<size_t>(tid) * nx;
        T[row] = T[row + 1];
        T[row + nx - 1] = T[row + nx - 2];
    }
}

std::string query_and_print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::cout << "  GPU Device    : " << prop.name
              << " (SM " << prop.major << "." << prop.minor
              << ", VRAM " << (prop.totalGlobalMem / (1024 * 1024)) << " MiB)\n";
    return std::string(prop.name);
}

template <typename Real, int TileX, int TileY>
void run_cuda_simulation_block(const SimParams& p, const RunOptions& opt) {
    const int nx = p.nx;
    const int ny = p.ny;
    const size_t ntotal = static_cast<size_t>(nx) * ny;
    const size_t bytes = ntotal * sizeof(Real);

    const Real init_val = opt.relative_temp ? Real(0) : static_cast<Real>(p.T0);
    std::vector<Real> h_T(ntotal, init_val);
    const std::vector<Real> h_S = build_source_step<Real>(p);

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
    const bool use_shared = (opt.kernel == "shared");

    if (opt.kernel != "global" && opt.kernel != "shared") {
        throw std::runtime_error("Unsupported CUDA kernel: " + opt.kernel);
    }

    Real* d_T_curr = nullptr;
    Real* d_T_next = nullptr;
    Real* d_S = nullptr;

    CUDA_CHECK(cudaMalloc(&d_T_curr, bytes));
    CUDA_CHECK(cudaMalloc(&d_T_next, bytes));
    CUDA_CHECK(cudaMalloc(&d_S, bytes));

    const dim3 block(TileX, TileY);
    const dim3 grid((nx + TileX - 1) / TileX, (ny + TileY - 1) / TileY);
    const int bc_n = std::max(nx, ny);
    const int bc_threads = 256;
    const int bc_blocks = (bc_n + bc_threads - 1) / bc_threads;

    auto launch_one_step = [&]() {
        if (use_shared) {
            heat_step_shared<Real, TileX, TileY><<<grid, block>>>(
                d_T_curr, d_T_next, d_S, nx, ny,
                fox, foy, c_conv, c_rad, T0_r, Tamb_r, Tamb4,
                has_losses, opt.relative_temp);
        } else {
            heat_step_global<Real><<<grid, block>>>(
                d_T_curr, d_T_next, d_S, nx, ny,
                fox, foy, c_conv, c_rad, T0_r, Tamb_r, Tamb4,
                has_losses, opt.relative_temp);
        }
        if (is_neumann) {
            apply_neumann_bc<Real><<<bc_blocks, bc_threads>>>(d_T_next, nx, ny);
        }
        std::swap(d_T_curr, d_T_next);
    };

    // Optional untimed warm-up to bring GPU boost clocks to steady state before timing
    if (opt.warmup_steps > 0) {
        CUDA_CHECK(cudaMemcpy(d_T_curr, h_T.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_T_next, h_T.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), bytes, cudaMemcpyHostToDevice));
        for (int w = 0; w < opt.warmup_steps; ++w) {
            launch_one_step();
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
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
        append_timeseries_row(ts_out, 0, p, h_T, opt.relative_temp);
    }

    const auto wall_start = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMemcpy(d_T_curr, h_T.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_T_next, h_T.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int step = 0; step < p.steps; ++step) {
        launch_one_step();

        if (record_ts && ((step + 1) % ts_stride == 0 || step + 1 == p.steps)) {
            CUDA_CHECK(cudaMemcpy(h_T.data(), d_T_curr, bytes, cudaMemcpyDeviceToHost));
            append_timeseries_row(ts_out, step + 1, p, h_T, opt.relative_temp);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));

    CUDA_CHECK(cudaMemcpy(h_T.data(), d_T_curr, bytes, cudaMemcpyDeviceToHost));

    const auto wall_end = std::chrono::steady_clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_T_curr));
    CUDA_CHECK(cudaFree(d_T_next));
    CUDA_CHECK(cudaFree(d_S));

    const Diagnostics diag = compute_diagnostics(p, h_T, opt.relative_temp);

    print_summary("cuda", opt.kernel + ":" + opt.block_str, opt.precision, opt.relative_temp,
                  p, static_cast<double>(kernel_ms), total_ms, sizeof(Real), diag);
    const std::string gpu_name = query_and_print_device_info();

    if (opt.save_profile) {
        const std::string prof_path =
            opt.out_dir + "/profile_cuda_" + opt.kernel + "_" + opt.precision + ".csv";
        save_profile_x(prof_path, p, h_T, opt.relative_temp);
    }
    if (opt.save_field) {
        const std::string field_path =
            opt.out_dir + "/field_cuda_" + opt.kernel + "_" + opt.precision + ".bin";
        save_field_bin(field_path, p, h_T, opt.relative_temp);
    }
    if (!opt.bench_csv.empty()) {
        append_benchmark_csv(opt.bench_csv, "cuda", gpu_name, opt.kernel, opt.block_str,
                             opt.precision, opt.relative_temp, 0,
                             opt.run_id, opt.tag, p,
                             static_cast<double>(kernel_ms), total_ms, sizeof(Real), diag);
    }
}

template <typename Real>
void run_cuda_simulation(const SimParams& p, const RunOptions& opt) {
    if (opt.block_str == "32x8") {
        run_cuda_simulation_block<Real, 32, 8>(p, opt);
    } else if (opt.block_str == "16x16") {
        run_cuda_simulation_block<Real, 16, 16>(p, opt);
    } else if (opt.block_str == "32x4") {
        run_cuda_simulation_block<Real, 32, 4>(p, opt);
    } else if (opt.block_str == "32x16") {
        run_cuda_simulation_block<Real, 32, 16>(p, opt);
    } else {
        throw std::runtime_error(
            "Unsupported CUDA block size '" + opt.block_str +
            "' (supported: 16x16, 32x4, 32x8, 32x16)");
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
            run_cuda_simulation<float>(p, opt);
        } else if (opt.precision == "double") {
            run_cuda_simulation<double>(p, opt);
        } else {
            throw std::runtime_error("Unsupported precision: " + opt.precision);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << "\n";
        return 1;
    }
}
