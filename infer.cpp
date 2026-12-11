#include "network.h"
#include <fstream>
#include <iomanip>
#include <iostream>
int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::runtime_error("Usage: infer MODEL COORDINATES_F64");
        CrossingNetwork model(argv[1]);
        std::ifstream f(argv[2], std::ios::binary);
        if (!f)
            throw std::runtime_error("Cannot read coordinates");
        std::vector<double> x(3 * model.sites());
        std::cout << std::setprecision(17);
        while (f.read(reinterpret_cast<char *>(x.data()), x.size() * sizeof(double)))
            std::cout << model.logit(x) << '\n';
        if (f.gcount() != 0)
            throw std::runtime_error("Partial coordinate record");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
