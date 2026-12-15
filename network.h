#ifndef ADAPTIVE_TST_NETWORK_H
#define ADAPTIVE_TST_NETWORK_H
#include <complex>
#include <stdexcept>
#include <array>
#include <string>
#include <vector>

// Frozen inference only: no Python, no gradients, no stochastic layers.
class CrossingNetwork {
  public:
    // Explicit fixed-spacing volume transfer; weights/header on disk unchanged.
    explicit CrossingNetwork(const std::string &path, int target_sites=0, double target_length=0);
    int sites() const {
        return nx_;
    }
    double length() const {
        return length_;
    }
    double logit(const std::vector<double> &coordinates) const;
    // Adapter for AHM states with vars_p[0] = phi and vars_A[0] = real A.
    // Supply the physical box length explicitly; no simulation globals required.
    template <class State> double logit(const State &state, double box_length) const {
        if (box_length != length_ || state.vars_p.empty() || state.vars_A.empty() ||
            state.vars_p[0].size() != static_cast<size_t>(nx_) ||
            state.vars_A[0].size() != static_cast<size_t>(nx_))
            throw std::runtime_error("Network/physics geometry mismatch");
        std::vector<double> x(3 * nx_);
        for (int j = 0; j < nx_; ++j) {
            x[3 * j] = state.vars_p[0][j].real();
            x[3 * j + 1] = state.vars_p[0][j].imag();
            x[3 * j + 2] = state.vars_A[0][j];
        }
        return logit(x);
    }
    static double sigmoid(double x);
    static double softplus(double x);

  private:
    struct Block {
        std::array<double, 384> mix;
        std::array<double, 1024> gate1;
        std::array<double, 16> bias1;
        std::array<double, 128> gate2;
        std::array<double, 8> bias2;
    };
    int nx_;
    double length_, rms_;
    std::array<std::complex<double>, 8> embedding_{};
    std::array<Block, 9> blocks_;
    std::array<double, 2080> head1_;
    std::array<double, 16> head1_bias_, head2_;
    double head2_bias_;
};
#endif
