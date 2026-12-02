#include "lu.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

SparseLU factorize(const CSR& A) {
    const int n = A.n;
    const CSR At = A.transpose();  // row k of A^T is column k of A: gives cheap column access
    SparseLU f;
    f.n = n;
    f.Lp = {0};
    f.Up = {0};
    f.pinv.assign(n, -1);  // -1: this row has not been chosen as a pivot yet

    std::vector<double> x(n, 0.0);      // dense work column; kept all-zero between steps
    std::vector<int> mark(n, -1);       // mark[i] == k  <=>  row i already visited at step k
    std::vector<int> pos(n);            // DFS cursor into the L column being explored from row i
    std::vector<int> stack, post;       // DFS stack, and rows in DFS finishing order

    // First entry of the L column owned by row i (empty range if i is not a pivot row yet).
    auto childBegin = [&](int i) { return f.pinv[i] >= 0 ? f.Lp[f.pinv[i]] : 0; };
    auto childEnd = [&](int i) { return f.pinv[i] >= 0 ? f.Lp[f.pinv[i] + 1] : 0; };

    for (int k = 0; k < n; ++k) {
        const int colBegin = At.rowptr[k], colEnd = At.rowptr[k + 1];

        // 1. Symbolic: which rows of column k become nonzero? Run a DFS from every nonzero row of
        //    A(:,k) through the graph "row j -> rows in L column of j". Cost ~ number of flops.
        post.clear();
        for (int p = colBegin; p < colEnd; ++p) {
            const int s = At.colind[p];
            if (mark[s] == k) continue;
            mark[s] = k;
            pos[s] = childBegin(s);
            stack.push_back(s);
            while (!stack.empty()) {
                const int j = stack.back();
                bool descended = false;
                while (pos[j] < childEnd(j)) {
                    const int i = f.Li[pos[j]++];
                    if (mark[i] != k) {
                        mark[i] = k;
                        pos[i] = childBegin(i);
                        stack.push_back(i);
                        descended = true;
                        break;
                    }
                }
                if (!descended) {  // all children finished
                    stack.pop_back();
                    post.push_back(j);
                }
            }
        }
        // Reverse finishing order is a topological order: a row comes before every row it updates.

        // 2. Numeric: sparse triangular solve L x = A(:,k) in that order.
        for (int p = colBegin; p < colEnd; ++p) x[At.colind[p]] = At.val[p];
        for (auto it = post.rbegin(); it != post.rend(); ++it) {
            const int j = *it;
            if (f.pinv[j] < 0) continue;  // not a pivot row yet: it eliminates nothing
            for (int q = childBegin(j); q < childEnd(j); ++q) x[f.Li[q]] -= f.Lx[q] * x[j];
        }

        // 3. Partial pivoting: largest |x_i| among rows that are not pivots yet.
        int piv = -1;
        double big = 0.0;
        for (int i : post)
            if (f.pinv[i] < 0 && std::abs(x[i]) > big) {
                big = std::abs(x[i]);
                piv = i;
            }
        if (piv < 0) throw std::runtime_error("numerically singular matrix at column " + std::to_string(k));
        const double d = x[piv];

        // 4. Emit U(:,k) from rows that are already pivots, L(:,k) = remaining rows / pivot; clear x.
        for (int i : post) {
            if (f.pinv[i] >= 0) {
                f.Ui.push_back(f.pinv[i]);
                f.Ux.push_back(x[i]);
            } else if (i != piv) {
                f.Li.push_back(i);  // original row index for now; renumbered after the loop
                f.Lx.push_back(x[i] / d);
            }
            x[i] = 0.0;
        }
        f.Ui.push_back(k);  // diagonal entry of U goes last in its column
        f.Ux.push_back(d);
        f.pinv[piv] = k;
        f.Lp.push_back(static_cast<int>(f.Li.size()));
        f.Up.push_back(static_cast<int>(f.Ui.size()));
    }

    for (int& i : f.Li) i = f.pinv[i];  // express L's rows in pivot order so L is lower triangular
    return f;
}

std::vector<double> SparseLU::solve(const std::vector<double>& b) const {
    std::vector<double> y(n);
    for (int i = 0; i < n; ++i) y[pinv[i]] = b[i];  // y = P b
    for (int j = 0; j < n; ++j)                     // forward: L y = P b, column oriented
        for (int q = Lp[j]; q < Lp[j + 1]; ++q) y[Li[q]] -= Lx[q] * y[j];
    for (int j = n - 1; j >= 0; --j) {              // backward: U x = y, column oriented
        y[j] /= Ux[Up[j + 1] - 1];                  // diagonal is the last entry of column j
        for (int q = Up[j]; q < Up[j + 1] - 1; ++q) y[Ui[q]] -= Ux[q] * y[j];
    }
    return y;
}

std::vector<double> OrderedLU::solve(const std::vector<double>& b) const {
    const int n = lu.n;
    std::vector<double> pb(n), x(n);
    for (int i = 0; i < n; ++i) pb[i] = b[p[i]];
    const std::vector<double> y = lu.solve(pb);
    for (int i = 0; i < n; ++i) x[p[i]] = y[i];
    return x;
}
