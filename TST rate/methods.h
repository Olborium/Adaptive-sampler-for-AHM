#ifndef EUCLIDEAN_TST_METHODS_H
#define EUCLIDEAN_TST_METHODS_H

#include <complex>
#include <cstdint>
#include <random>
#include <vector>

// AHM parameters and canonical field ordering.
extern double TEMP, SIZE, DX, DT, G2;
extern int N_x;
using cd = std::complex<double>;
constexpr double TWO_PI = 6.283185307179586476925286766559;

class BasicObjects {
public:
    std::vector<std::vector<cd>> vars_p;       // [0] phi, [1] pi
    std::vector<std::vector<double>> vars_A;   // [0] continuous A, [1] E
    BasicObjects();
    void require_finite() const;
};

class InitialState : public BasicObjects {
public:
    std::mt19937_64 rng;
    explicit InitialState(std::uint64_t seed);
    void random_coordinates(double amplitude_noise = 0.05,
                            double phase_noise = 0.05);
};

class Evolve : public InitialState {
public:
    explicit Evolve(std::uint64_t seed);
    double e_kin() const;
    double e_grad() const;
    double e_pot() const;
    double energy() const;
    double cs() const;
    std::vector<double> gauss_values() const;
    double gauss_max() const;
    void project_gauss();
    void refresh_momenta(std::mt19937_64& generator);
    void refresh_momenta();
    // Signed direction supports a direct reversibility test.
    void evolve_steps(int steps, int direction = 1);
};

struct GDSettings {
    double dt = 0.01;
    double rho_minimum = 0.3;
    int max_steps = 100000;
};

// The only sector label returned is the gauge-covariant integer.
struct GDResult {
    int sector = 0;
    int steps = 0;
    double rho_minimum = 0.0;
    double continuous_cs = 0.0;
    double covariant_phase_sum = 0.0;
    double integer_residual = 0.0;
};

GDResult gradient_descent(const BasicObjects& state, const GDSettings& settings);
BasicObjects displaced_coordinates(const BasicObjects& state, double epsilon);

#endif
