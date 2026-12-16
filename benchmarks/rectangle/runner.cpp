// Time the native inverse on an existing solution. All buffers belong to NumPy.
#include "sctoolbox/rinvmap.hpp"
#include "sctoolbox/rmap.hpp"

#include <chrono>
#include <complex>
#include <cstdio>
#include <ctime>
#include <exception>
#include <stdexcept>

using Complex = std::complex<double>;
using Clock = std::chrono::steady_clock;

extern "C" int rectangle_query(
    int n, const Complex* w, const double* beta, const Complex* z, const Complex* c,
    double length, int order, const double* q, int count, const Complex* points,
    Complex* output, int* failed, double* times, bool inverse) {
    try {
        const Eigen::VectorXcd vertices = Eigen::Map<const Eigen::VectorXcd>(w, n);
        const Eigen::VectorXd exponents = Eigen::Map<const Eigen::VectorXd>(beta, n);
        const Eigen::VectorXcd prevertices = Eigen::Map<const Eigen::VectorXcd>(z, n);
        const Eigen::MatrixXd qdat = Eigen::Map<const Eigen::MatrixXd>(q, order, 2 * (n + 1));
        const Eigen::VectorXcd queries = Eigen::Map<const Eigen::VectorXcd>(points, count);
        Eigen::Map<Eigen::VectorXcd> result(output, count);
        if (!inverse) {
            result = sctoolbox::rmap(queries, vertices, exponents, prevertices, *c, length, qdat);
            return 0;
        }

        const auto cpu_start = std::clock();
        const auto start = Clock::now();
        const auto native = sctoolbox::rinvmap(queries, vertices, exponents, prevertices, *c, length, qdat);
        const auto end = Clock::now();
        const auto cpu_end = std::clock();
        times[0] = std::chrono::duration<double>(end - start).count();
        times[1] = double(cpu_end - cpu_start) / CLOCKS_PER_SEC;

        result = native.zp;
        for (int index : native.flag) {
            if (index < 0 || index >= count) throw std::out_of_range("Invalid native failure index");
            failed[index] = 1;
        }
        return static_cast<int>(native.flag.size());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Native rectangle query failed: %s\n", e.what());
        return -1;
    }
}
