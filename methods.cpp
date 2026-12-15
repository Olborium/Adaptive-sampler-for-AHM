#include "methods.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

double TEMP = 1.0, SIZE = 12.5, DX = 12.5 / 256.0, DT = DX / 16.0, G2 = 1.0;
int N_x = 256;

namespace {

bool finite(cd z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }

// One tridiagonal factorization, reused for the two periodic corner terms.
// This is the O(N_x) Woodbury construction used in the supplied HMC example.
std::vector<double> cyclic_solve(const std::vector<double>& diagonal,
                                 double offdiag, const std::vector<double>& rhs) {
    const int n = static_cast<int>(diagonal.size());
    std::vector<double> pivots(diagonal), multipliers(n, 0.0);
    const double scale = *std::max_element(diagonal.begin(), diagonal.end());
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon() * scale;
    for (int j = 0; j < n; ++j) {
        if (j > 0) {
            multipliers[j] = offdiag / pivots[j - 1];
            pivots[j] -= multipliers[j] * offdiag;
        }
        if (!(pivots[j] > tolerance))
            throw std::runtime_error("Singular Gauss-projection tridiagonal system.");
    }
    auto solve = [&](std::vector<double> x) {
        for (int j = 1; j < n; ++j) x[j] -= multipliers[j] * x[j - 1];
        x[n - 1] /= pivots[n - 1];
        for (int j = n - 2; j >= 0; --j)
            x[j] = (x[j] - offdiag * x[j + 1]) / pivots[j];
        return x;
    };
    std::vector<double> r0(n, 0.0), rn(n, 0.0);
    r0[0] = offdiag;
    rn[n - 1] = offdiag;
    auto y = solve(rhs);
    const auto z0 = solve(r0), zn = solve(rn);
    const double m00 = 1.0 + z0[n - 1], m01 = zn[n - 1];
    const double m10 = z0[0], m11 = 1.0 + zn[0];
    const double determinant = m00 * m11 - m01 * m10;
    if (!std::isfinite(determinant) ||
        std::abs(determinant) < 64.0 * std::numeric_limits<double>::epsilon())
        throw std::runtime_error("Singular periodic Gauss-projection correction.");
    const double eta0 = (m11 * y[n - 1] - m01 * y[0]) / determinant;
    const double etan = (m00 * y[0] - m10 * y[n - 1]) / determinant;
    for (int j = 0; j < n; ++j) y[j] -= eta0 * z0[j] + etan * zn[j];
    return y;
}

// Hamiltonian force and drift equations.
void kick(BasicObjects& s, const std::vector<cd>& U, double h) {
    for (int j = 0; j < N_x; ++j) {
        const int jm = (j + N_x - 1) % N_x, jp = (j + 1) % N_x;
        s.vars_A[1][j] -= 2.0 * h *
            std::imag(s.vars_p[0][j] * std::conj(s.vars_p[0][jp]) * U[j]);
        s.vars_p[1][j] += h * (
            std::conj(U[j]) * s.vars_p[0][jp] / DX
            + U[jm] * s.vars_p[0][jm] / DX - 2.0 * s.vars_p[0][j] / DX
            - s.vars_p[0][j] * (std::norm(s.vars_p[0][j]) - 1.0) * DX / 2.0);
    }
}

void drift(BasicObjects& s, std::vector<cd>& U, double h) {
    for (int j = 0; j < N_x; ++j) {
        const double phase = h * G2 * s.vars_A[1][j];
        U[j] *= std::polar(1.0, phase);
        // Keep the continuous lift, including negative composition stages.
        s.vars_A[0][j] += phase / DX;
        s.vars_p[0][j] += h * s.vars_p[1][j] / DX;
    }
}

} // namespace

BasicObjects::BasicObjects()
    : vars_p(2, std::vector<cd>(N_x, cd(0.0))),
      vars_A(2, std::vector<double>(N_x, 0.0)) {
    if (N_x < 4) throw std::invalid_argument("N_x must be at least 4.");
}

void BasicObjects::require_finite() const {
    for (int j = 0; j < N_x; ++j) {
        if (!finite(vars_p[0][j]) || !finite(vars_p[1][j]) ||
            !std::isfinite(vars_A[0][j]) || !std::isfinite(vars_A[1][j]))
            throw std::runtime_error("Non-finite field; reduce DT or check parameters.");
    }
}

InitialState::InitialState(std::uint64_t seed) : rng(seed) {}
Evolve::Evolve(std::uint64_t seed) : InitialState(seed) {}

void InitialState::prepare_winding_vacuum(int winding) {
    // phi(x) = exp(2 pi i n x/L), A = 2 pi n/L: D_x phi = 0.
    // Keep A continuous, so a winding-one state is distinguished from n = 0.
    for (int j = 0; j < N_x; ++j) {
        vars_p[0][j] = std::polar(1.0, TWO_PI * winding * j / N_x);
        vars_p[1][j] = 0.0;
        vars_A[0][j] = TWO_PI * winding / SIZE;
        vars_A[1][j] = 0.0;
    }
}

double Evolve::e_kin() const {
    double result = 0.0;
    for (int j = 0; j < N_x; ++j)
        result += (G2 * vars_A[1][j] * vars_A[1][j] / 2.0
                   + std::norm(vars_p[1][j])) / DX;
    return result;
}

double Evolve::e_grad() const {
    double result = 0.0;
    for (int j = 0; j < N_x; ++j)
        result += std::norm(vars_p[0][(j + 1) % N_x]
            - std::polar(1.0, DX * vars_A[0][j]) * vars_p[0][j]) / DX;
    return result;
}

double Evolve::e_pot() const {
    double result = 0.0;
    for (const cd& phi : vars_p[0]) {
        const double difference = std::norm(phi) - 1.0;
        result += DX * difference * difference / 4.0;
    }
    return result;
}

double Evolve::energy() const { return e_kin() + e_grad() + e_pot(); }

double Evolve::cs() const {
    long double total = 0.0L;
    for (double value : vars_A[0]) total += value;
    return static_cast<double>(DX * total / TWO_PI);
}

std::vector<double> Evolve::gauss_values() const {
    std::vector<double> result(N_x);
    for (int j = 0; j < N_x; ++j)
        result[j] = (vars_A[1][j] - vars_A[1][(j + N_x - 1) % N_x]) / DX
            - 2.0 * std::imag(vars_p[1][j] * std::conj(vars_p[0][j]));
    return result;
}

double Evolve::gauss_max() const {
    double result = 0.0;
    for (double g : gauss_values()) result = std::max(result, std::abs(g));
    return result;
}

void Evolve::project_gauss() {
    require_finite();
    bool nonzero_phi = false;
    for (cd phi : vars_p[0]) nonzero_phi = nonzero_phi || std::norm(phi) > 0.0;
    if (!nonzero_phi) {
        double mean = 0.0;
        for (double e : vars_A[1]) mean += e / N_x;
        std::fill(vars_A[1].begin(), vars_A[1].end(), mean);
        return;
    }
    const auto residual = gauss_values();
    const double initial = gauss_max();
    const double c = 1.0 / (DX * DX * G2);
    std::vector<double> diagonal(N_x);
    for (int j = 0; j < N_x; ++j)
        diagonal[j] = 2.0 * std::norm(vars_p[0][j]) + 2.0 * c;
    const auto lambda = cyclic_solve(diagonal, -c, residual);
    for (int j = 0; j < N_x; ++j) {
        vars_p[1][j] += cd(0.0, lambda[j]) * vars_p[0][j];
        vars_A[1][j] += (lambda[(j + 1) % N_x] - lambda[j]) / (DX * G2);
    }
    require_finite();
    if (gauss_max() > 1e-9 * std::max(1.0, initial))
        throw std::runtime_error("Gauss projection did not converge to numerical precision.");
}

void Evolve::refresh_momenta(std::mt19937_64& generator) {
    std::normal_distribution<double> scalar(0.0, std::sqrt(TEMP * DX / 2.0));
    std::normal_distribution<double> electric(0.0, std::sqrt(TEMP * DX / G2));
    for (int j = 0; j < N_x; ++j) {
        // Explicit order makes seed replay independent of argument evaluation order.
        const double re = scalar(generator), im = scalar(generator);
        vars_p[1][j] = cd(re, im);
        vars_A[1][j] = electric(generator);
    }
    project_gauss();
}
void Evolve::refresh_momenta() { refresh_momenta(rng); }

void Evolve::evolve_steps(int steps, int direction) {
    if (steps < 0 || (direction != 1 && direction != -1))
        throw std::invalid_argument("Invalid signed MD step count.");
    std::vector<cd> U(N_x);
    for (int j = 0; j < N_x; ++j) U[j] = std::polar(1.0, DX * vars_A[0][j]);

    // Symmetric fourth-order PQ splitting: three leapfrog steps.
    // The palindromic composition permits reversal of the HMC proposal.
    const double w = 1.0 / (2.0 - std::cbrt(2.0));
    const double stages[3] = {w, 1.0 - 2.0 * w, w};
    for (int step = 0; step < steps; ++step) {
        for (double factor : stages) {
            const double h = direction * DT * factor;
            kick(*this, U, h / 2.0);
            drift(*this, U, h);
            kick(*this, U, h / 2.0);
        }
    }
    require_finite();
}

GDResult gradient_descent(const BasicObjects& state, const GDSettings& settings) {
    if (!std::isfinite(settings.dt) || settings.dt <= 0.0 ||
        !std::isfinite(settings.rho_minimum) || settings.rho_minimum <= 0.0 ||
        settings.rho_minimum >= 1.0 || settings.max_steps <= 0)
        throw std::invalid_argument("GD needs dt > 0, 0 < rho threshold < 1, max_steps > 0.");
    state.require_finite();
    std::vector<cd> phi = state.vars_p[0], U(N_x), next_phi(N_x), next_U(N_x);
    long double continuous_cs = 0.0L;
    for (int j = 0; j < N_x; ++j) {
        U[j] = std::polar(1.0, DX * state.vars_A[0][j]);
        continuous_cs += state.vars_A[0][j];
    }
    continuous_cs *= DX / TWO_PI;
    for (int step = 1; step <= settings.max_steps; ++step) {
        // Simultaneous compact-link updates with the post-update modulus stop.
        long double link_phase_increment = 0.0L;
        for (int j = 0; j < N_x; ++j) {
            const int jm = (j + N_x - 1) % N_x, jp = (j + 1) % N_x;
            const cd force = std::conj(U[j]) * phi[jp] / DX
                + U[jm] * phi[jm] / DX - 2.0 * phi[j] / DX
                - phi[j] * (std::norm(phi[j]) - 1.0) * DX / 2.0;
            const cd gauge_force = std::conj(phi[j]) * (phi[jp] * std::conj(U[j]) - phi[j]);
            next_phi[j] = phi[j] + settings.dt * force;
            const double angle = 2.0 * DX * settings.dt * std::imag(gauge_force);
            next_U[j] = U[j] * std::polar(1.0, angle);
            // Bookkeeping only: never feed this lift back into the GD fields.
            link_phase_increment += angle;
        }
        continuous_cs += link_phase_increment / TWO_PI;
        phi.swap(next_phi);
        U.swap(next_U);
        GDResult result;
        result.steps = step;
        result.rho_minimum = std::numeric_limits<double>::infinity();
        for (int j = 0; j < N_x; ++j) {
            if (!finite(phi[j]) || !finite(U[j]))
                throw std::runtime_error("Non-finite GD field; no sector label was assigned.");
            result.rho_minimum = std::min(result.rho_minimum, std::abs(phi[j]));
        }
        if (result.rho_minimum > settings.rho_minimum) {
            // Read the gauge-covariant sector only at the existing stopping point.
            long double relative_phase = 0.0L;
            for (int j = 0; j < N_x; ++j) {
                // Compare neighbouring scalars in the same gauge frame.
                relative_phase += std::arg(std::conj(phi[j]) * std::conj(U[j])
                    * phi[(j + 1) % N_x]);
            }
            const long double sector = continuous_cs + relative_phase / TWO_PI;
            if (!std::isfinite(static_cast<double>(sector))
                || sector < std::numeric_limits<int>::min()
                || sector > std::numeric_limits<int>::max())
                throw std::runtime_error("Invalid lifted GD winding; no sector label was assigned.");
            const auto integer = std::llround(sector);
            result.integer_residual = static_cast<double>(sector - integer);
            if (std::abs(result.integer_residual) > 1e-6)
                throw std::runtime_error("GD winding lift is not integral; no sector label was assigned.");
            result.sector = static_cast<int>(integer);
            result.continuous_cs = static_cast<double>(continuous_cs);
            result.covariant_phase_sum = static_cast<double>(relative_phase);
            return result;
        }
    }
    // A guard against hanging on a saddle, not an alternative stopping rule:
    // hitting the cap aborts the run rather than fabricating or dropping an event.
    throw std::runtime_error("GD step cap reached; no sector label was assigned.");
}

BasicObjects displaced_coordinates(const BasicObjects& state, double epsilon) {
    if (!std::isfinite(epsilon) || epsilon < 0.0)
        throw std::invalid_argument("Displacement must be finite and non-negative.");
    BasicObjects copy = state;
    for (int j = 0; j < N_x; ++j) {
        copy.vars_p[0][j] += epsilon * state.vars_p[1][j] / DX;
        copy.vars_A[0][j] += epsilon * G2 * state.vars_A[1][j] / DX;
        // GD ignores momenta. These are coordinate probes, not finite-time
        // phase-space solutions; no reprojection of the displaced fields.
    }
    copy.require_finite();
    return copy;
}
