// bench.cpp - fill-in / time comparison of LU with and without RCM. Every solve is validated:
//   (1) normwise backward error against the original A,
//   (2) relative difference to the solution of Eigen's SparseLU.
// Usage: bench [--out results/results.csv] [--reps 3] [--quick]
#include <Eigen/Sparse>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "csr.hpp"
#include "generators.hpp"
#include "lu.hpp"
#include "rcm.hpp"

namespace {

constexpr double kMaxBackwardError = 1e-10;  // a stable LU gives ~1e-16
constexpr double kMaxEigenDiff = 1e-6;       // allows for conditioning of the test matrices
constexpr int kSolveReps = 15;

using Clock = std::chrono::steady_clock;

// Median wall time of f() in ms over `reps` runs; stops after one run if that run took > 1 s.
template <class F>
double medianMs(F f, int reps) {
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        f();
        t.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        if (t.back() > 1000.0) break;
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// Independent reference solution from Eigen's SparseLU (supernodal, COLAMD ordering).
struct Reference {
    std::vector<double> x;
    double factorMs, solveMs;
};

Reference solveWithEigen(const CSR& A, const std::vector<double>& b, int reps) {
    using RowMajorMat = Eigen::SparseMatrix<double, Eigen::RowMajor>;
    const Eigen::SparseMatrix<double> M =  // wraps our CSR arrays, then converts to column-major
        Eigen::Map<const RowMajorMat>(A.n, A.n, A.nnz(), A.rowptr.data(), A.colind.data(), A.val.data());
    const Eigen::Map<const Eigen::VectorXd> rhs(b.data(), A.n);
    Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
    Reference ref;
    ref.factorMs = medianMs([&] { lu.compute(M); }, reps);  // ordering + symbolic + numeric
    if (lu.info() != Eigen::Success) throw std::runtime_error("Eigen SparseLU failed");
    Eigen::VectorXd x;
    ref.solveMs = medianMs([&] { x = lu.solve(rhs); }, kSolveReps);
    ref.x.assign(x.data(), x.data() + A.n);
    return ref;
}

struct Row {
    std::string name, ordering;
    int n, nnzA, bandwidth, nnzL, nnzU;
    double fill, orderMs, factorMs, solveMs, backwardErr, eigenDiff, eigenFactorMs, eigenSolveMs;
    bool pass;
};

// Order (optionally), factorize and solve A x = b with our code; time each phase; validate.
Row measure(const std::string& name, const CSR& A, const std::vector<double>& b, bool useRcm,
            const Reference& ref, int reps) {
    std::vector<int> p(A.n);
    std::iota(p.begin(), p.end(), 0);
    CSR B = A;
    double orderMs = 0.0;
    if (useRcm)
        orderMs = medianMs([&] { p = reverseCuthillMcKee(A); B = A.permuteSymmetric(p); }, reps);

    SparseLU lu;
    const double factorMs = medianMs([&] { lu = factorize(B); }, reps);
    const OrderedLU solver{p, std::move(lu)};
    std::vector<double> x;
    const double solveMs = medianMs([&] { x = solver.solve(b); }, kSolveReps);

    double num = 0.0, den = 0.0;  // ||x - x_eigen||_2 / ||x_eigen||_2
    for (int i = 0; i < A.n; ++i) {
        num += (x[i] - ref.x[i]) * (x[i] - ref.x[i]);
        den += ref.x[i] * ref.x[i];
    }
    Row r;
    r.name = name;
    r.ordering = useRcm ? "rcm" : "none";
    r.n = A.n;
    r.nnzA = A.nnz();
    r.bandwidth = B.bandwidth();
    r.nnzL = solver.lu.nnzL();
    r.nnzU = solver.lu.nnzU();
    r.fill = static_cast<double>(r.nnzL + r.nnzU) / r.nnzA;
    r.orderMs = orderMs;
    r.factorMs = factorMs;
    r.solveMs = solveMs;
    r.backwardErr = backwardError(A, x, b);
    r.eigenDiff = std::sqrt(num / den);
    r.eigenFactorMs = ref.factorMs;
    r.eigenSolveMs = ref.solveMs;
    r.pass = r.backwardErr < kMaxBackwardError && r.eigenDiff < kMaxEigenDiff;
    return r;
}

struct Case {
    std::string name;
    std::vector<int> sizes;  // generator parameter: n for ladder/random, m (n = m*m) for grids
    std::function<CSR(int)> make;
};

}  // namespace

int main(int argc, char** argv) {
    std::string outPath = "results/results.csv";
    int reps = 3;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--out") && i + 1 < argc) outPath = argv[++i];
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::stoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--quick")) quick = true;
        else { std::fprintf(stderr, "usage: %s [--out file.csv] [--reps N] [--quick]\n", argv[0]); return 2; }
    }

    const std::vector<int> ladderSizes = {1000, 2000, 4000, 8000, 16000, 32000, 64000};
    const std::vector<Case> cases = {
        {"ladder-natural", ladderSizes, [](int n) { return resistorLadder(n, 1); }},
        {"ladder-shuffled", ladderSizes, [](int n) { return shuffled(resistorLadder(n, 1), 2); }},
        {"grid-natural", {16, 24, 32, 48, 64, 96, 128}, [](int m) { return resistorGrid(m, 1); }},
        {"grid-shuffled", {16, 24, 32, 48, 64, 96}, [](int m) { return shuffled(resistorGrid(m, 1), 2); }},
        {"random", {250, 500, 1000, 2000, 4000, 8000}, [](int n) { return randomSparse(n, 3, 1); }},
    };

    std::filesystem::path out(outPath);
    if (out.has_parent_path()) std::filesystem::create_directories(out.parent_path());
    std::ofstream csv(out);
    csv << "case,n,nnz_A,ordering,bandwidth,nnz_L,nnz_U,fill_factor,order_ms,factor_ms,solve_ms,"
           "backward_err,eigen_rel_diff,eigen_factor_ms,eigen_solve_ms\n";

    std::printf("%-16s %7s %5s %9s %11s %7s %9s %9s %9s %9s %9s %s\n", "case", "n", "ord", "bandwidth",
                "nnz(L+U)", "fill", "order_ms", "factor_ms", "solve_ms", "backerr", "eig_diff", "");
    bool allPass = true;
    for (const Case& c : cases) {
        const size_t count = quick ? std::min<size_t>(4, c.sizes.size()) : c.sizes.size();
        for (size_t s = 0; s < count; ++s) {
            const CSR A = c.make(c.sizes[s]);
            const std::vector<double> b = randomVector(A.n, 7);
            const Reference ref = solveWithEigen(A, b, reps);
            for (bool useRcm : {false, true}) {
                const Row r = measure(c.name, A, b, useRcm, ref, reps);
                allPass &= r.pass;
                char line[512];
                std::snprintf(line, sizeof line, "%s,%d,%d,%s,%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.3e,%.3e,%.6g,%.6g\n",
                              r.name.c_str(), r.n, r.nnzA, r.ordering.c_str(), r.bandwidth, r.nnzL, r.nnzU,
                              r.fill, r.orderMs, r.factorMs, r.solveMs, r.backwardErr, r.eigenDiff,
                              r.eigenFactorMs, r.eigenSolveMs);
                csv << line;
                csv.flush();
                std::printf("%-16s %7d %5s %9d %11d %7.2f %9.3f %9.3f %9.4f %9.1e %9.1e %s\n", r.name.c_str(), r.n,
                            r.ordering.c_str(), r.bandwidth, r.nnzL + r.nnzU, r.fill, r.orderMs, r.factorMs,
                            r.solveMs, r.backwardErr, r.eigenDiff, r.pass ? "ok" : "FAIL");
                std::fflush(stdout);
            }
        }
    }
    std::printf("\n%s  (wrote %s)\n", allPass ? "all solves validated" : "VALIDATION FAILED", outPath.c_str());
    return allPass ? 0 : 1;
}
