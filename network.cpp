#include "network.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {
using cd = std::complex<double>;
using Features = std::array<cd, 8>;
using Gram = std::array<double, 64>;
Gram gram(const Features &z) {
    Gram q;
    int k = 0;
    for (cd x : z)
        q[k++] = std::norm(x);
    for (int c = 0; c < 8; ++c)
        for (int d = c + 1; d < 8; ++d) {
            cd v = std::conj(z[c]) * z[d];
            q[k++] = v.real();
            q[k++] = v.imag();
        }
    return q;
}
template <class Array> void read_array(std::ifstream &in, Array &a) {
    for (double &x : a) {
        in >> x;
        if (!in || !std::isfinite(x))
            throw std::runtime_error("Invalid model weight");
    }
}
} // namespace
CrossingNetwork::CrossingNetwork(const std::string &path, int target_sites, double target_length) {
    std::ifstream f(path);
    std::string magic;
    size_t count;
    f >> magic >> nx_ >> length_ >> rms_;
    f >> count;
    if (!f || (magic != "AHM_NN_V1" && magic != "AHM_NN_EMBED_V1") || count != size_t(16169) || nx_ < 4 ||
        !std::isfinite(length_) || !std::isfinite(rms_) || length_ <= 0 || rms_ <= 0)
        throw std::runtime_error("Invalid network header");
    for (int j = 0; j < 8; ++j) {
        double re, im;
        f >> re >> im;
        if (!f || !std::isfinite(re) || !std::isfinite(im))
            throw std::runtime_error("Invalid embedding weight");
        embedding_[j] = cd(re, im);
    }
    for (auto &b : blocks_) {
        read_array(f, b.mix);
        read_array(f, b.gate1);
        read_array(f, b.bias1);
        read_array(f, b.gate2);
        read_array(f, b.bias2);
    }
    read_array(f, head1_);
    read_array(f, head1_bias_);
    read_array(f, head2_);
    f >> head2_bias_;
    if (!f || !std::isfinite(head2_bias_))
        throw std::runtime_error("Truncated model");
    double extra;
    if (f >> extra)
        throw std::runtime_error("Extra model weights");
    if (target_sites || target_length) {
        if (target_sites < 256 || !std::isfinite(target_length) || target_length <= 0 ||
            std::abs(target_length/target_sites-length_/nx_)>1e-14)
            throw std::runtime_error("Volume transfer requires unchanged spacing and >=256 sites");
        nx_=target_sites; length_=target_length;
    }
}
double CrossingNetwork::sigmoid(double x) {
    if (x >= 0)
        return 1 / (1 + std::exp(-x));
    double e = std::exp(x);
    return e / (1 + e);
}
double CrossingNetwork::softplus(double x) {
    return std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
}
double CrossingNetwork::logit(const std::vector<double> &x) const {
    if (x.size() != size_t(3 * nx_))
        throw std::runtime_error("Network coordinate shape mismatch");
    const double a = length_ / nx_;
    std::vector<Features> h(nx_), next(nx_);
    std::vector<double> prefix(2 * nx_ + 1, 0.0);
    for (size_t j = 0; j + 1 < prefix.size(); ++j)
        prefix[j + 1] = prefix[j] + a * x[3 * (j % nx_) + 2];
    for (int j = 0; j < nx_; ++j) {
        cd p(x[3 * j] / rms_, x[3 * j + 1] / rms_);
        for (int c = 0; c < 8; ++c)
            h[j][c] = p * embedding_[c];
    }
    for (int layer = 0; layer < 9; ++layer) {
        const int r = layer==8 ? nx_ : 1 << layer;
        const auto &b = blocks_[layer];
        for (int j = 0; j < nx_; ++j) {
            const int jp = (j + r) % nx_, jm = (j - r % nx_ + nx_) % nx_;
            const cd plus = std::polar(1.0, -(prefix[j + r] - prefix[j]));
            const cd minus = std::polar(1.0, prefix[jm + r] - prefix[jm]);
            Features z{};
            for (int o = 0; o < 8; ++o)
                for (int branch = 0; branch < 3; ++branch)
                    for (int c = 0; c < 8; ++c) {
                        int k = ((o * 3 + branch) * 8 + c) * 2;
                        cd w(b.mix[k], b.mix[k + 1]);
                        cd v = branch == 0   ? h[j][c]
                               : branch == 1 ? plus * h[jp][c]
                                             : minus * h[jm][c];
                        z[o] += w * v;
                    }
            const auto q = gram(z);
            std::array<double, 16> g;
            for (int o = 0; o < 16; ++o) {
                double v = b.bias1[o];
                for (int i = 0; i < 64; ++i)
                    v += b.gate1[o * 64 + i] * q[i];
                g[o] = v * sigmoid(v);
            }
            for (int o = 0; o < 8; ++o) {
                double v = b.bias2[o];
                for (int i = 0; i < 16; ++i)
                    v += b.gate2[o * 16 + i] * g[i];
                next[j][o] = h[j][o] + (2 * sigmoid(v) / 3) * z[o];
            }
        }
        h.swap(next);
    }
    std::array<double, 130> pooled{};
    for (int c = 0; c < 64; ++c)
        pooled[64 + c] = -std::numeric_limits<double>::infinity();
    for (const auto &row : h) {
        auto q = gram(row);
        for (int c = 0; c < 64; ++c) {
            pooled[c] += q[c] / nx_;
            pooled[64 + c] = std::max(pooled[64 + c], q[c]);
        }
    }
    pooled[128] = std::cos(prefix[nx_]);
    pooled[129] = std::sin(prefix[nx_]);
    double answer = head2_bias_;
    for (int o = 0; o < 16; ++o) {
        double v = head1_bias_[o];
        for (int i = 0; i < 130; ++i)
            v += head1_[o * 130 + i] * pooled[i];
        answer += head2_[o] * v * sigmoid(v);
    }
    if (!std::isfinite(answer))
        throw std::runtime_error("Nonfinite NN output");
    return answer;
}
