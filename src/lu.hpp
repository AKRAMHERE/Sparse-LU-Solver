// lu.hpp - sparse LU factorization with partial pivoting, P A = L U.
// Left-looking Gilbert-Peierls algorithm: one column at a time, cost proportional to the flops.
#pragma once
#include <vector>

#include "csr.hpp"

struct SparseLU {
    int n = 0;
    // L: strictly lower part by column (unit diagonal implied). Row indices are in pivot order.
    std::vector<int> Lp, Li;
    std::vector<double> Lx;
    // U: upper part by column, diagonal included as the LAST entry of each column.
    std::vector<int> Up, Ui;
    std::vector<double> Ux;
    std::vector<int> pinv;  // pinv[i] = row of P A that original row i was moved to

    int nnzL() const { return static_cast<int>(Li.size()); }
    int nnzU() const { return static_cast<int>(Ui.size()); }
    std::vector<double> solve(const std::vector<double>& b) const;  // x = A^-1 b
};

// Throws std::runtime_error if A is numerically singular.
SparseLU factorize(const CSR& A);

// LU of the symmetrically permuted matrix B = A(p,p), with p[new] = old.
// solve() maps b into the permuted space, solves, and maps the answer back.
struct OrderedLU {
    std::vector<int> p;
    SparseLU lu;
    std::vector<double> solve(const std::vector<double>& b) const;
};
