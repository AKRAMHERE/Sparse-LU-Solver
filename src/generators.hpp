// generators.hpp - reproducible test matrices (all take a seed).
#pragma once
#include <vector>

#include "csr.hpp"

// Nodal conductance matrix of an n-node series/shunt resistor ladder: tridiagonal, SPD.
CSR resistorLadder(int n, unsigned seed);

// Nodal conductance matrix of an m x m resistor mesh with a resistor to ground at every node:
// 5-point stencil, n = m*m, SPD.
CSR resistorGrid(int m, unsigned seed);

// n x n unsymmetric random matrix: constant diagonal 1.5 plus offDiagPerRow random entries in
// [-1, 1] per row. Not diagonally dominant, so partial pivoting does real work.
CSR randomSparse(int n, int offDiagPerRow, unsigned seed);

// Randomly relabel the unknowns (what a mesh or netlist numbered in arbitrary order looks like).
CSR shuffled(const CSR& A, unsigned seed);

std::vector<double> randomVector(int n, unsigned seed);  // uniform in [-1, 1]
