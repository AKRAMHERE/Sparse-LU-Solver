#include "generators.hpp"

#include <algorithm>
#include <numeric>
#include <random>

namespace {

// Stamp a conductance g between nodes a and b into the triplet list.
void stamp(std::vector<Triplet>& t, int a, int b, double g) {
    t.push_back({a, a, g});
    t.push_back({b, b, g});
    t.push_back({a, b, -g});
    t.push_back({b, a, -g});
}

}  // namespace

CSR resistorLadder(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> series(0.5, 2.0), shunt(5.0, 20.0);  // resistances
    std::vector<Triplet> t;
    for (int i = 0; i < n; ++i) {
        t.push_back({i, i, 1.0 / shunt(rng)});                     // rung to ground
        if (i + 1 < n) stamp(t, i, i + 1, 1.0 / series(rng));      // rail resistor to next node
    }
    return CSR::fromTriplets(n, std::move(t));
}

CSR resistorGrid(int m, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> res(0.5, 2.0);
    std::vector<Triplet> t;
    for (int r = 0; r < m; ++r)
        for (int c = 0; c < m; ++c) {
            const int i = r * m + c;
            t.push_back({i, i, 0.05});                                       // leak to ground
            if (c + 1 < m) stamp(t, i, i + 1, 1.0 / res(rng));               // east neighbour
            if (r + 1 < m) stamp(t, i, i + m, 1.0 / res(rng));               // south neighbour
        }
    return CSR::fromTriplets(m * m, std::move(t));
}

CSR randomSparse(int n, int offDiagPerRow, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> col(0, n - 1);
    std::uniform_real_distribution<double> val(-1.0, 1.0);
    std::vector<Triplet> t;
    for (int i = 0; i < n; ++i) {
        t.push_back({i, i, 1.5});
        for (int k = 0; k < offDiagPerRow; ++k) {
            const int j = col(rng);
            if (j != i) t.push_back({i, j, val(rng)});
        }
    }
    return CSR::fromTriplets(n, std::move(t));
}

CSR shuffled(const CSR& A, unsigned seed) {
    std::vector<int> p(A.n);
    std::iota(p.begin(), p.end(), 0);
    std::shuffle(p.begin(), p.end(), std::mt19937(seed));
    return A.permuteSymmetric(p);
}

std::vector<double> randomVector(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> v(n);
    for (double& e : v) e = u(rng);
    return v;
}
