#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace glass2d {

constexpr double PI = 3.14159265358979323846;
constexpr double SIGMA_SB = 5.670374419e-8; // Stefan-Boltzmann constant [W/(m^2*K^4)]

enum class BCType {
    Dirichlet = 0, // Fixed edge temperature T = T0
    Neumann = 1    // Adiabatic (insulated) edges dT/dn = 0
};

struct SimParams {
    // Grid
    int nx = 257;
    int ny = 257;

    // Plate geometry [m]
    double Lx = 4.0e-3;
    double Ly = 4.0e-3;
    double thickness = 0.5e-3;

    // Glass properties (Z-lambda defaults)
    double density = 2200.0;             // [kg/m^3]
    double specific_heat = 780.0;        // [J/(kg*K)]
    double thermal_conductivity = 1.50;  // [W/(m*K)]

    // CW Gaussian laser & optical properties
    double laser_power = 1.0;            // [W]
    double beam_waist = 2.0e-4;          // w0 [m]
    double reflectance = 0.04;           // R [-]
    double absorption_coeff = 350.0;     // alpha_opt [1/m]
    double beta_thermal = 1.0;           // thermal conversion efficiency [-]

    // Initial / ambient temperature [K]
    double T0 = 293.15;
    double T_amb = 293.15;

    // Surface losses on top and bottom faces of thin plate
    double h_conv = 0.0;                 // [W/(m^2*K)]
    double emissivity = 0.0;             // [-]

    // Boundary condition along plate perimeter
    BCType bc_type = BCType::Dirichlet;

    // Time integration
    double sim_time = 0.05;              // [s]
    double cfl = 0.8;                    // fraction of dt_max in (0, 1)
    double dt = 0.0;                     // if > 0, overrides cfl * dt_max
    int steps = 0;                       // if > 0, overrides sim_time / dt

    // Derived quantities
    double alpha() const {
        return thermal_conductivity / (density * specific_heat);
    }
    double dx() const { return Lx / static_cast<double>(nx - 1); }
    double dy() const { return Ly / static_cast<double>(ny - 1); }

    double P_abs() const {
        return beta_thermal * (1.0 - reflectance) *
               (1.0 - std::exp(-absorption_coeff * thickness)) * laser_power;
    }

    double tc_gordon() const {
        return (beam_waist * beam_waist) / (4.0 * alpha());
    }

    double dt_max() const {
        const double inv_dx2 = 1.0 / (dx() * dx());
        const double inv_dy2 = 1.0 / (dy() * dy());
        const double rho_cp_d = density * specific_heat * thickness;
        const double T_ref = T0 + 200.0; // conservative linearization reference
        const double rate =
            2.0 * alpha() * (inv_dx2 + inv_dy2) +
            (2.0 * h_conv) / rho_cp_d +
            (8.0 * SIGMA_SB * emissivity * T_ref * T_ref * T_ref) / rho_cp_d;
        return 1.0 / rate;
    }

    void resolve_time_stepping() {
        const double max_dt = dt_max();
        if (dt <= 0.0) {
            dt = cfl * max_dt;
        } else if (dt > max_dt) {
            std::cerr << "[WARNING] Requested dt = " << dt
                      << " exceeds stability limit dt_max = " << max_dt << "\n";
        }

        if (steps <= 0) {
            steps = std::max(1, static_cast<int>(std::ceil(sim_time / dt)));
            dt = sim_time / static_cast<double>(steps); // exact hit of sim_time
        } else {
            sim_time = dt * static_cast<double>(steps);
        }
    }
};

struct RunOptions {
    std::string config_path = "configs/validation.cfg";
    std::string precision = "double"; // "float" or "double"
    std::string kernel = "global";    // "global" or "shared" (CUDA)
    std::string block_str = "32x8";   // CUDA block shape: 16x16, 32x4, 32x8, 32x16
    std::string out_dir = "results";
    std::string bench_csv = "";
    std::string timeseries_csv = "";
    std::string tag = "";             // Optional label/config tag in benchmark CSV
    int threads = 0;                  // 0 = OpenMP default
    int warmup_steps = 0;             // Untimed warm-up iterations before reset & timing
    int run_id = 1;                   // Repetition index recorded in benchmark CSV
    int override_nx = 0;
    int override_ny = 0;
    int override_steps = 0;
    double override_sim_time = -1.0;
    double override_h_conv = -1.0;
    double override_emissivity = -1.0;
    bool relative_temp = false;       // solve in delta_T = T - T0 instead of absolute T
    bool save_field = false;
    bool save_profile = true;
};

inline std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

inline void load_config(const std::string& path, SimParams& p) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open config file: " + path);
    }
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        auto hash_pos = line.find('#');
        if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);
        line = trim(line);
        if (line.empty()) continue;

        auto eq = line.find('=');
        if (eq == std::string::npos) {
            throw std::runtime_error("Malformed line " + std::to_string(line_no) + " in " + path);
        }
        std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));

        if (key == "nx") p.nx = std::stoi(val);
        else if (key == "ny") p.ny = std::stoi(val);
        else if (key == "Lx") p.Lx = std::stod(val);
        else if (key == "Ly") p.Ly = std::stod(val);
        else if (key == "thickness") p.thickness = std::stod(val);
        else if (key == "density") p.density = std::stod(val);
        else if (key == "specific_heat") p.specific_heat = std::stod(val);
        else if (key == "thermal_conductivity") p.thermal_conductivity = std::stod(val);
        else if (key == "laser_power") p.laser_power = std::stod(val);
        else if (key == "beam_waist") p.beam_waist = std::stod(val);
        else if (key == "reflectance") p.reflectance = std::stod(val);
        else if (key == "absorption_coeff") p.absorption_coeff = std::stod(val);
        else if (key == "beta_thermal") p.beta_thermal = std::stod(val);
        else if (key == "T0") p.T0 = std::stod(val);
        else if (key == "T_amb") p.T_amb = std::stod(val);
        else if (key == "h_conv") p.h_conv = std::stod(val);
        else if (key == "emissivity") p.emissivity = std::stod(val);
        else if (key == "sim_time") p.sim_time = std::stod(val);
        else if (key == "cfl") p.cfl = std::stod(val);
        else if (key == "dt") p.dt = std::stod(val);
        else if (key == "steps") p.steps = std::stoi(val);
        else if (key == "bc_type") {
            if (val == "dirichlet") p.bc_type = BCType::Dirichlet;
            else if (val == "neumann") p.bc_type = BCType::Neumann;
            else throw std::runtime_error("Unknown bc_type: " + val);
        } else {
            std::cerr << "[WARNING] Unknown config key '" << key << "' at line " << line_no << "\n";
        }
    }
}

inline void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --config <path>          Config file (default: configs/validation.cfg)\n"
        << "  --precision float|double Floating-point precision (default: double)\n"
        << "  --kernel global|shared   CUDA kernel variant (default: global)\n"
        << "  --block <BXxBY>          CUDA block shape: 16x16, 32x4, 32x8, 32x16 (default: 32x8)\n"
        << "  --threads <N>            CPU OpenMP threads (default: auto)\n"
        << "  --warmup <N>             Untimed warm-up steps before reset & timing (default: 0)\n"
        << "  --run-id <R>             Repetition index recorded in benchmark CSV (default: 1)\n"
        << "  --tag <label>            Optional benchmark tag recorded in CSV\n"
        << "  --nx <N> --ny <N>        Override grid dimensions\n"
        << "  --steps <N>              Override fixed number of time steps\n"
        << "  --sim-time <s_val>       Override simulation time [s]\n"
        << "  --h-conv <val>           Override convective coefficient [W/(m^2*K)]\n"
        << "  --emissivity <val>       Override surface emissivity [-]\n"
        << "  --relative               Solve in delta_T = T - T0 (improves FP32 accuracy)\n"
        << "  --out-dir <dir>          Output directory (default: results)\n"
        << "  --bench-csv <file>       Append benchmark summary row to CSV\n"
        << "  --save-timeseries <file> Write scalar time-series CSV (disables timing purity)\n"
        << "  --save-field             Write full 2D final temperature field in compact .bin format\n"
        << "  --no-profile             Skip writing centerline profile CSV\n"
        << "  --help                   Show this help\n";
}

inline RunOptions parse_cli(int argc, char** argv) {
    RunOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + name);
            return argv[++i];
        };

        if (arg == "--config") opt.config_path = need_val(arg);
        else if (arg == "--precision") opt.precision = need_val(arg);
        else if (arg == "--kernel") opt.kernel = need_val(arg);
        else if (arg == "--block") opt.block_str = need_val(arg);
        else if (arg == "--threads") opt.threads = std::stoi(need_val(arg));
        else if (arg == "--warmup") opt.warmup_steps = std::stoi(need_val(arg));
        else if (arg == "--run-id") opt.run_id = std::stoi(need_val(arg));
        else if (arg == "--tag") opt.tag = need_val(arg);
        else if (arg == "--nx") opt.override_nx = std::stoi(need_val(arg));
        else if (arg == "--ny") opt.override_ny = std::stoi(need_val(arg));
        else if (arg == "--steps") opt.override_steps = std::stoi(need_val(arg));
        else if (arg == "--sim-time") opt.override_sim_time = std::stod(need_val(arg));
        else if (arg == "--h-conv") opt.override_h_conv = std::stod(need_val(arg));
        else if (arg == "--emissivity") opt.override_emissivity = std::stod(need_val(arg));
        else if (arg == "--out-dir") opt.out_dir = need_val(arg);
        else if (arg == "--bench-csv") opt.bench_csv = need_val(arg);
        else if (arg == "--save-timeseries") opt.timeseries_csv = need_val(arg);
        else if (arg == "--relative") opt.relative_temp = true;
        else if (arg == "--save-field") opt.save_field = true;
        else if (arg == "--no-profile") opt.save_profile = false;
        else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }
    return opt;
}

inline void apply_overrides(const RunOptions& opt, SimParams& p) {
    if (opt.override_nx > 0) p.nx = opt.override_nx;
    if (opt.override_ny > 0) p.ny = opt.override_ny;
    if (opt.override_steps > 0) p.steps = opt.override_steps;
    if (opt.override_sim_time > 0.0) p.sim_time = opt.override_sim_time;
    if (opt.override_h_conv >= 0.0) p.h_conv = opt.override_h_conv;
    if (opt.override_emissivity >= 0.0) p.emissivity = opt.override_emissivity;
    p.resolve_time_stepping();
}

// Exponential integral E1(u) = int_u^inf (e^-s / s) ds for u > 0
// Double-precision accuracy (~1e-14) via power series (u <= 1) and Lentz continued fraction (u > 1).
inline double expint_E1(double u) {
    if (u <= 0.0) return std::numeric_limits<double>::infinity();
    if (u > 700.0) return 0.0;

    if (u <= 1.0) {
        constexpr double EULER_GAMMA = 0.57721566490153286060651209;
        double sum = -EULER_GAMMA - std::log(u);
        double term = 1.0;
        for (int k = 1; k <= 60; ++k) {
            term *= -u / static_cast<double>(k);
            double delta = -term / static_cast<double>(k);
            sum += delta;
            if (std::abs(delta) < 1e-16 * std::abs(sum)) break;
        }
        return sum;
    }

    // Modified Lentz's method for continued fraction:
    // E1(u) = exp(-u) * (1 / (u + 1 - 1^2 / (u + 3 - 2^2 / (u + 5 - ...))))
    constexpr double TINY = 1e-30;
    constexpr double EPS = 1e-15;
    double b = u + 1.0;
    double c = 1.0 / TINY;
    double d = 1.0 / b;
    double h = d;
    for (int k = 1; k <= 100; ++k) {
        double a = -static_cast<double>(k) * static_cast<double>(k);
        b += 2.0;
        d = a * d + b;
        if (std::abs(d) < TINY) d = TINY;
        c = b + a / c;
        if (std::abs(c) < TINY) c = TINY;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < EPS) break;
    }
    return h * std::exp(-u);
}

// Analytical temperature rise Delta_T(r, t) for an infinite 2D plate heated by a CW Gaussian beam
// without surface losses (Gordon et al., J. Appl. Phys. 36, 3 (1965)).
inline double gordon_analytical_dT(const SimParams& p, double x, double y, double t) {
    if (t <= 0.0) return 0.0;
    const double coeff = p.P_abs() / (4.0 * PI * p.thermal_conductivity * p.thickness);
    const double tc = p.tc_gordon();
    const double factor = 1.0 + 2.0 * t / tc;
    const double r2 = x * x + y * y;
    const double w0_2 = p.beam_waist * p.beam_waist;

    if (r2 < 1e-30) {
        return coeff * std::log(factor);
    }
    const double u1 = (2.0 * r2) / w0_2;
    const double u2 = u1 / factor;
    return coeff * (expint_E1(u2) - expint_E1(u1));
}

// Precompute source increment S_{i,j} = dt * q(x_i, y_j) / (rho * c_w) [K per step]
template <typename Real>
inline std::vector<Real> build_source_step(const SimParams& p) {
    std::vector<Real> S(static_cast<size_t>(p.nx) * p.ny);
    const double dx = p.dx();
    const double dy = p.dy();
    const double x0 = -0.5 * p.Lx;
    const double y0 = -0.5 * p.Ly;
    const double w0_2 = p.beam_waist * p.beam_waist;
    const double q0 = (2.0 * p.P_abs()) / (PI * w0_2 * p.thickness);
    const double scale = p.dt / (p.density * p.specific_heat);

    for (int j = 0; j < p.ny; ++j) {
        const double y = y0 + j * dy;
        for (int i = 0; i < p.nx; ++i) {
            const double x = x0 + i * dx;
            const double r2 = x * x + y * y;
            const double q = q0 * std::exp(-2.0 * r2 / w0_2);
            S[static_cast<size_t>(j) * p.nx + i] = static_cast<Real>(q * scale);
        }
    }
    return S;
}

struct Diagnostics {
    double T_max = 0.0;
    double T_center = 0.0;
    double dT_center_analytical = 0.0;
    double energy_J = 0.0;
    double expected_energy_J = 0.0;
    double l2_abs_K = -1.0;
    double linf_abs_K = -1.0;
    double l2_rel = -1.0;
    bool analytical_valid = false;
};

template <typename Real>
inline Diagnostics compute_diagnostics(
    const SimParams& p,
    const std::vector<Real>& field,
    bool relative_temp) {

    Diagnostics diag;
    const double dx = p.dx();
    const double dy = p.dy();
    const double x0 = -0.5 * p.Lx;
    const double y0 = -0.5 * p.Ly;
    const double cell_heat_cap = p.density * p.specific_heat * p.thickness * dx * dy;

    diag.T_max = -1e300;
    diag.expected_energy_J = p.P_abs() * p.sim_time;
    diag.analytical_valid = (p.h_conv == 0.0 && p.emissivity == 0.0);

    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    double max_err = 0.0;
    double total_energy = 0.0;

    for (int j = 0; j < p.ny; ++j) {
        const double y = y0 + j * dy;
        const double wy = (j == 0 || j == p.ny - 1) ? 0.5 : 1.0;
        for (int i = 0; i < p.nx; ++i) {
            const double x = x0 + i * dx;
            const double wx = (i == 0 || i == p.nx - 1) ? 0.5 : 1.0;
            const double val = static_cast<double>(field[static_cast<size_t>(j) * p.nx + i]);
            const double T = relative_temp ? (p.T0 + val) : val;
            const double dT = T - p.T0;

            if (T > diag.T_max) diag.T_max = T;
            total_energy += wx * wy * dT * cell_heat_cap;

            if (diag.analytical_valid) {
                const double ref_dT = gordon_analytical_dT(p, x, y, p.sim_time);
                const double err = std::abs(dT - ref_dT);
                sum_sq_err += err * err;
                sum_sq_ref += ref_dT * ref_dT;
                if (err > max_err) max_err = err;
            }
        }
    }

    const int ci = p.nx / 2;
    const int cj = p.ny / 2;
    const double cval = static_cast<double>(field[static_cast<size_t>(cj) * p.nx + ci]);
    diag.T_center = relative_temp ? (p.T0 + cval) : cval;
    diag.energy_J = total_energy;

    if (diag.analytical_valid) {
        diag.dT_center_analytical = gordon_analytical_dT(p, 0.0, 0.0, p.sim_time);
        const double npts = static_cast<double>(p.nx) * static_cast<double>(p.ny);
        diag.l2_abs_K = std::sqrt(sum_sq_err / npts);
        diag.linf_abs_K = max_err;
        diag.l2_rel = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
    }

    return diag;
}

template <typename Real>
inline void save_profile_x(
    const std::string& path,
    const SimParams& p,
    const std::vector<Real>& field,
    bool relative_temp) {

    std::ofstream out(path);
    if (!out.is_open()) {
        std::cerr << "[WARNING] Could not write profile to " << path << "\n";
        return;
    }
    const int cj = p.ny / 2;
    const double dx = p.dx();
    const double x0 = -0.5 * p.Lx;
    const double y = -0.5 * p.Ly + cj * p.dy();

    out << "x_m,T_num_K,dT_num_K,dT_gordon_K,abs_err_K\n";
    out << std::setprecision(12);
    for (int i = 0; i < p.nx; ++i) {
        const double x = x0 + i * dx;
        const double val = static_cast<double>(field[static_cast<size_t>(cj) * p.nx + i]);
        const double T = relative_temp ? (p.T0 + val) : val;
        const double dT = T - p.T0;
        const double dT_ref = gordon_analytical_dT(p, x, y, p.sim_time);
        out << x << "," << T << "," << dT << "," << dT_ref << "," << std::abs(dT - dT_ref) << "\n";
    }
}

// Save 2D temperature field in compact binary format:
// 16-byte header: int32_t nx, int32_t ny, double time_s
// followed immediately by contiguous row-major double[nx * ny] in Kelvin.
template <typename Real>
inline void save_field_bin(
    const std::string& path,
    const SimParams& p,
    const std::vector<Real>& field,
    bool relative_temp) {

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        std::cerr << "[WARNING] Could not write binary 2D field to " << path << "\n";
        return;
    }
    const int32_t nx32 = static_cast<int32_t>(p.nx);
    const int32_t ny32 = static_cast<int32_t>(p.ny);
    const double t_end = p.sim_time;
    out.write(reinterpret_cast<const char*>(&nx32), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&ny32), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&t_end), sizeof(double));

    std::vector<double> buf(static_cast<size_t>(p.nx) * p.ny);
    for (size_t k = 0; k < buf.size(); ++k) {
        const double val = static_cast<double>(field[k]);
        buf[k] = relative_temp ? (p.T0 + val) : val;
    }
    out.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size() * sizeof(double)));
}

template <typename Real>
inline void append_timeseries_row(
    std::ofstream& out,
    int step,
    const SimParams& p,
    const std::vector<Real>& field,
    bool relative_temp) {

    const double dx = p.dx();
    const double dy = p.dy();
    const double cell_heat_cap = p.density * p.specific_heat * p.thickness * dx * dy;
    double T_max = -1e300;
    double total_energy = 0.0;

    for (int j = 0; j < p.ny; ++j) {
        const double wy = (j == 0 || j == p.ny - 1) ? 0.5 : 1.0;
        for (int i = 0; i < p.nx; ++i) {
            const double wx = (i == 0 || i == p.nx - 1) ? 0.5 : 1.0;
            const double val = static_cast<double>(field[static_cast<size_t>(j) * p.nx + i]);
            const double T = relative_temp ? (p.T0 + val) : val;
            if (T > T_max) T_max = T;
            total_energy += wx * wy * (T - p.T0) * cell_heat_cap;
        }
    }
    const int ci = p.nx / 2;
    const int cj = p.ny / 2;
    const double cval = static_cast<double>(field[static_cast<size_t>(cj) * p.nx + ci]);
    const double T_center = relative_temp ? (p.T0 + cval) : cval;
    const double t_now = step * p.dt;
    const double expected_energy = p.P_abs() * t_now;

    out << std::setprecision(10)
        << step << "," << t_now << ","
        << T_center << "," << (T_center - p.T0) << ","
        << T_max << "," << total_energy << "," << expected_energy << "\n";
}

inline void append_benchmark_csv(
    const std::string& path,
    const std::string& backend,
    const std::string& device_name,
    const std::string& kernel,
    const std::string& block_str,
    const std::string& precision,
    bool relative_temp,
    int threads,
    int run_id,
    const std::string& tag,
    const SimParams& p,
    double compute_ms,
    double total_ms,
    size_t real_bytes,
    const Diagnostics& diag) {

    bool write_header = false;
    {
        std::ifstream check(path);
        write_header = !check.good() || check.peek() == std::ifstream::traits_type::eof();
    }

    std::ofstream out(path, std::ios::app);
    if (!out.is_open()) {
        std::cerr << "[WARNING] Could not open benchmark CSV: " << path << "\n";
        return;
    }

    if (write_header) {
        out << "backend,device,kernel,block,precision,mode,threads,run_id,tag,"
               "nx,ny,steps,dt_s,sim_time_s,h_conv,emissivity,"
               "compute_ms,total_ms,gupdates_s,bw_gbs,T_max_K,T_center_K,"
               "dT_gordon_center_K,energy_J,expected_energy_J,l2_abs_K,linf_abs_K,l2_rel\n";
    }

    const double updates = static_cast<double>(p.nx) * p.ny * p.steps;
    const double compute_s = compute_ms * 1e-3;
    const double gupdates_s = (compute_s > 0.0) ? (updates / compute_s) * 1e-9 : 0.0;
    // Idealized minimum traffic per stencil step: read T_curr, read S, write T_next (3 * sizeof(Real))
    const double bw_gbs = (compute_s > 0.0) ? (updates * 3.0 * real_bytes / compute_s) * 1e-9 : 0.0;

    // Sanitize commas from device_name or tag
    auto clean = [](std::string s) {
        std::replace(s.begin(), s.end(), ',', ' ');
        return s;
    };

    out << std::setprecision(10)
        << backend << ","
        << clean(device_name) << ","
        << kernel << ","
        << block_str << ","
        << precision << ","
        << (relative_temp ? "relative" : "absolute") << ","
        << threads << ","
        << run_id << ","
        << clean(tag) << ","
        << p.nx << "," << p.ny << ","
        << p.steps << ","
        << p.dt << "," << p.sim_time << ","
        << p.h_conv << "," << p.emissivity << ","
        << compute_ms << "," << total_ms << ","
        << gupdates_s << "," << bw_gbs << ","
        << diag.T_max << "," << diag.T_center << ","
        << diag.dT_center_analytical << ","
        << diag.energy_J << "," << diag.expected_energy_J << ","
        << diag.l2_abs_K << "," << diag.linf_abs_K << "," << diag.l2_rel << "\n";
}

inline void print_summary(
    const std::string& backend,
    const std::string& kernel,
    const std::string& precision,
    bool relative_temp,
    const SimParams& p,
    double compute_ms,
    double total_ms,
    size_t real_bytes,
    const Diagnostics& diag) {

    const double updates = static_cast<double>(p.nx) * p.ny * p.steps;
    const double compute_s = compute_ms * 1e-3;
    const double gupdates_s = (compute_s > 0.0) ? (updates / compute_s) * 1e-9 : 0.0;
    const double bw_gbs = (compute_s > 0.0) ? (updates * 3.0 * real_bytes / compute_s) * 1e-9 : 0.0;

    std::cout << "=== glass-cuda-2d [" << backend << " / " << kernel
              << " / " << precision << " / " << (relative_temp ? "deltaT" : "absT") << "] ===\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "  Grid          : " << p.nx << " x " << p.ny
              << " (dx = " << p.dx() * 1e6 << " um, dy = " << p.dy() * 1e6 << " um)\n";
    std::cout << "  Time          : " << p.steps << " steps, dt = " << std::scientific << p.dt
              << " s (dt_max = " << p.dt_max() << " s), t_end = " << std::fixed << p.sim_time << " s\n";
    std::cout << "  Laser P_abs   : " << std::setprecision(4) << p.P_abs() * 1e3 << " mW"
              << " (w0 = " << p.beam_waist * 1e6 << " um, t_c = " << p.tc_gordon() * 1e3 << " ms)\n";
    std::cout << "  Timing        : compute = " << std::setprecision(3) << compute_ms
              << " ms, total = " << total_ms << " ms\n";
    std::cout << "  Throughput    : " << std::setprecision(3) << gupdates_s
              << " GUpdates/s, eff. BW = " << bw_gbs << " GB/s\n";
    std::cout << "  Temperature   : T_max = " << std::setprecision(6) << diag.T_max
              << " K, dT_center = " << (diag.T_center - p.T0) << " K\n";
    std::cout << "  Energy        : E_num = " << std::setprecision(6) << diag.energy_J * 1e3
              << " mJ (P_abs * t = " << diag.expected_energy_J * 1e3 << " mJ)\n";
    if (diag.analytical_valid) {
        std::cout << "  Gordon (1965) : dT_ref(0) = " << diag.dT_center_analytical << " K"
                  << ", L2_abs = " << std::scientific << std::setprecision(3) << diag.l2_abs_K << " K"
                  << ", Linf = " << diag.linf_abs_K << " K"
                  << ", L2_rel = " << diag.l2_rel * 100.0 << " %\n";
    }
}

} // namespace glass2d
