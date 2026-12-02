#include "csr.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

CSR CSR::fromTriplets(int n, std::vector<Triplet> t) {
    // Sort by (row, col) so duplicates are adjacent and every row comes out column-sorted.
    std::sort(t.begin(), t.end(), [](const Triplet& a, const Triplet& b) {
        return a.row != b.row ? a.row < b.row : a.col < b.col;
    });
    CSR A;
    A.n = n;
    A.rowptr.assign(n + 1, 0);
    for (size_t k = 0; k < t.size(); ++k) {
        if (k > 0 && t[k].row == t[k - 1].row && t[k].col == t[k - 1].col) {
            A.val.back() += t[k].val;  // duplicate entry: accumulate
        } else {
            A.colind.push_back(t[k].col);
            A.val.push_back(t[k].val);
            ++A.rowptr[t[k].row + 1];  // count entries per row ...
        }
    }
    for (int i = 0; i < n; ++i) A.rowptr[i + 1] += A.rowptr[i];  // ... then prefix-sum into offsets
    return A;
}

std::vector<double> CSR::multiply(const std::vector<double>& x) const {
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int q = rowptr[i]; q < rowptr[i + 1]; ++q) y[i] += val[q] * x[colind[q]];
    return y;
}

CSR CSR::transpose() const {
    CSR T;
    T.n = n;
    T.rowptr.assign(n + 1, 0);
    T.colind.resize(nnz());
    T.val.resize(nnz());
    for (int c : colind) ++T.rowptr[c + 1];                       // entries per column of A
    for (int i = 0; i < n; ++i) T.rowptr[i + 1] += T.rowptr[i];   // -> row offsets of A^T
    std::vector<int> next(T.rowptr.begin(), T.rowptr.end() - 1);  // next free slot in each row of A^T
    for (int i = 0; i < n; ++i) {                                 // rows visited in increasing order,
        for (int q = rowptr[i]; q < rowptr[i + 1]; ++q) {         // so A^T rows come out column-sorted
            const int dst = next[colind[q]]++;
            T.colind[dst] = i;
            T.val[dst] = val[q];
        }
    }
    return T;
}

CSR CSR::permuteSymmetric(const std::vector<int>& p) const {
    std::vector<int> inv(n);  // inv[old] = new
    for (int i = 0; i < n; ++i) inv[p[i]] = i;
    CSR B;
    B.n = n;
    B.rowptr.assign(n + 1, 0);
    B.colind.reserve(nnz());
    B.val.reserve(nnz());
    std::vector<std::pair<int, double>> row;
    for (int i = 0; i < n; ++i) {  // new row i is old row p[i] with relabelled, re-sorted columns
        row.clear();
        for (int q = rowptr[p[i]]; q < rowptr[p[i] + 1]; ++q) row.emplace_back(inv[colind[q]], val[q]);
        std::sort(row.begin(), row.end());
        for (const auto& [c, v] : row) {
            B.colind.push_back(c);
            B.val.push_back(v);
        }
        B.rowptr[i + 1] = static_cast<int>(B.colind.size());
    }
    return B;
}

int CSR::bandwidth() const {
    int bw = 0;
    for (int i = 0; i < n; ++i)
        for (int q = rowptr[i]; q < rowptr[i + 1]; ++q) bw = std::max(bw, std::abs(i - colind[q]));
    return bw;
}

double CSR::normInf() const {
    double best = 0.0;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int q = rowptr[i]; q < rowptr[i + 1]; ++q) s += std::abs(val[q]);
        best = std::max(best, s);
    }
    return best;
}

double backwardError(const CSR& A, const std::vector<double>& x, const std::vector<double>& b) {
    const std::vector<double> Ax = A.multiply(x);
    double r = 0.0, xn = 0.0, bn = 0.0;
    for (int i = 0; i < A.n; ++i) {
        r = std::max(r, std::abs(b[i] - Ax[i]));
        xn = std::max(xn, std::abs(x[i]));
        bn = std::max(bn, std::abs(b[i]));
    }
    return r / (A.normInf() * xn + bn);
}
