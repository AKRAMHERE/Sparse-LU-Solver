// rcm.hpp - reverse Cuthill-McKee ordering (bandwidth / profile reduction).
#pragma once
#include <vector>

#include "csr.hpp"

// Returns p with p[new] = old, to be used as A.permuteSymmetric(p).
// Works on the pattern of A + A^T; handles disconnected graphs.
std::vector<int> reverseCuthillMcKee(const CSR& A);
