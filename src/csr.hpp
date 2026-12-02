// csr.hpp - square sparse matrix in compressed sparse row (CSR) format.
#pragma once
#include <vector>

struct Triplet {
    int row, col;
    double val;
};

class CSR {
public:
    int n = 0;                // the matrix is n x n
    std::vector<int> rowptr;  // entries of row i live at positions rowptr[i] .. rowptr[i+1]-1 (size n+1)
    std::vector<int> colind;  // column of every stored entry, sorted within each row
    std::vector<double> val;  // value of every stored entry

    static CSR fromTriplets(int n, std::vector<Triplet> t);  // duplicate (row, col) pairs are summed
    int nnz() const { return rowptr.empty() ? 0 : rowptr[n]; }

    std::vector<double> multiply(const std::vector<double>& x) const;  // y = A x
    CSR transpose() const;                                             // CSR of A^T, i.e. CSC of A
    CSR permuteSymmetric(const std::vector<int>& p) const;             // B(i,j) = A(p[i], p[j])
    int bandwidth() const;                                             // max |i - j| over stored entries
    double normInf() const;                                            // max absolute row sum
};

// Normwise backward error ||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf).
// Roughly 1e-16 for a backward-stable solve, whatever the conditioning of A.
double backwardError(const CSR& A, const std::vector<double>& x, const std::vector<double>& b);
