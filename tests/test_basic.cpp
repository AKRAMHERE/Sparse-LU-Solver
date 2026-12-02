// Small correctness tests for the pieces the benchmark matrices do not stress.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>

#include "csr.hpp"
#include "generators.hpp"
#include "lu.hpp"
#include "rcm.hpp"

static int failures = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL line %d: %s\n", __LINE__, #cond);        \
            ++failures;                                                \
        }                                                              \
    } while (0)

int main() {
    // 1. Zero diagonal: the factorization must swap rows to succeed.
    const CSR A = CSR::fromTriplets(3, {{0, 1, 2.0}, {1, 0, 3.0}, {1, 2, 1.0}, {2, 0, 1.0}, {2, 2, 4.0}});
    const std::vector<double> xTrue = {1.0, 2.0, 3.0};
    const SparseLU lu = factorize(A);
    const std::vector<double> x = lu.solve(A.multiply(xTrue));
    for (int i = 0; i < 3; ++i) CHECK(std::abs(x[i] - xTrue[i]) < 1e-12);
    CHECK(lu.pinv[0] != 0);  // row 0 starts with a zero, so it cannot be the first pivot

    // 2. Structurally fine but numerically singular matrix must be reported.
    bool threw = false;
    try { factorize(CSR::fromTriplets(2, {{0, 0, 1.0}, {0, 1, 1.0}, {1, 0, 1.0}, {1, 1, 1.0}})); }
    catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);

    // 3. CSR transpose and symmetric permutation round-trip.
    const CSR R = randomSparse(50, 3, 5);
    const CSR RTT = R.transpose().transpose();
    CHECK(RTT.rowptr == R.rowptr && RTT.colind == R.colind && RTT.val == R.val);

    // 4. RCM returns a valid permutation and recovers the tridiagonal band of a shuffled ladder.
    const CSR S = shuffled(resistorLadder(500, 1), 9);
    const std::vector<int> p = reverseCuthillMcKee(S);
    std::vector<int> sorted = p;
    std::sort(sorted.begin(), sorted.end());
    std::vector<int> identity(500);
    std::iota(identity.begin(), identity.end(), 0);
    CHECK(sorted == identity);
    CHECK(S.bandwidth() > 10);
    CHECK(S.permuteSymmetric(p).bandwidth() == 1);

    // 5. End to end with RCM on the unsymmetric random matrix (pivoting + reordering together).
    const std::vector<double> b = randomVector(R.n, 3);
    const std::vector<int> q = reverseCuthillMcKee(R);
    const OrderedLU solver{q, factorize(R.permuteSymmetric(q))};
    CHECK(backwardError(R, solver.solve(b), b) < 1e-12);

    std::printf(failures ? "%d check(s) failed\n" : "all tests passed\n", failures);
    return failures ? 1 : 0;
}
