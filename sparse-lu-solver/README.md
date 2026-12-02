# sparse-lu-solver

A from-scratch C++17 sparse direct solver: a CSR matrix class, left-looking sparse LU with partial pivoting
(Gilbert-Peierls), and a reverse Cuthill-McKee (RCM) fill-reducing ordering. A benchmark measures fill-in,
factorization time and solve time with and without RCM on resistor-network and random matrices of
increasing size, and **every solve is validated** against the residual and against Eigen's `SparseLU`.

The solver library has no dependencies. Eigen is used only by the benchmark, as the reference solver.

## Problem

Solve `A x = b` for a large sparse `A`. LU factorization of a sparse matrix creates new nonzeros ("fill-in")
that cost memory and time, and the amount depends heavily on how the unknowns are numbered. This project
asks: how much does a cheap, simple ordering (RCM) reduce fill-in and runtime, and on which matrices?

Test matrices (all generated with fixed seeds, see `src/generators.cpp`):

| case | matrix | sizes n |
|---|---|---|
| `ladder-natural` | nodal conductance matrix of a series/shunt resistor ladder (tridiagonal, SPD) | 1,000 - 64,000 |
| `ladder-shuffled` | same matrix, unknowns relabelled randomly | 1,000 - 64,000 |
| `grid-natural` | m x m resistor mesh with a leak to ground at each node (5-point stencil, SPD), row-major numbering | 256 - 16,384 |
| `grid-shuffled` | same matrix, unknowns relabelled randomly | 256 - 9,216 |
| `random` | unsymmetric, diagonal 1.5 plus 3 random entries in [-1, 1] per row (pivoting is active) | 250 - 8,000 |

The "natural" ladder and grid are already well ordered, so they show what RCM does when there is nothing to
fix. The "shuffled" variants model meshes or netlists numbered in arbitrary order.

## Method

**CSR** (`src/csr.*`): `rowptr / colind / val`. Built from triplets (sorted, duplicates summed). Provides
`multiply`, `transpose` (CSR of A^T is CSC of A), `permuteSymmetric` (B(i,j) = A(p[i], p[j])), `bandwidth`.

**Sparse LU with partial pivoting** (`src/lu.cpp`), `P A = L U`, left-looking Gilbert-Peierls, one column at a time:

1. *Symbolic:* a depth-first search from the nonzero rows of column k of A through the graph of the L columns
   already computed finds which entries of the column will be nonzero, in topological order.
2. *Numeric:* a sparse triangular solve `L x = A(:,k)` over exactly those entries, using a dense work vector.
3. *Pivot:* choose the largest `|x_i|` among rows not yet used as pivots (row interchange, plain partial pivoting).
4. *Store:* rows already pivotal go to `U(:,k)`, the rest divided by the pivot go to `L(:,k)`.

Cost is proportional to the floating-point operations, not to n. `solve` applies `P`, then column-oriented
forward and backward substitution.

**Reverse Cuthill-McKee** (`src/rcm.cpp`): graph of the pattern of `A + A^T`; start each connected component from
a pseudo-peripheral node (George-Liu heuristic); breadth-first search visiting neighbours by increasing degree;
reverse the order. It is applied symmetrically, `B = A(p,p)`, so the diagonal stays on the diagonal.
`OrderedLU::solve` maps `b` into the permuted space and `x` back.

**Metrics** (`src/bench.cpp`). *Fill factor* = `(nnz(L) + nnz(U)) / nnz(A)` with `L` strictly lower and `U`
including its diagonal; 1.00 means no fill at all (the tridiagonal ladder factors with exactly nnz(A) nonzeros). Times are medians of up
to 5 runs (a run longer than 1 s is measured once). RCM ordering time is reported separately from factorization time.

**Validation of every solve**, with right-hand side `b` random in [-1, 1]:
- normwise backward error `||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf)` must be below 1e-10,
- `||x - x_eigen||_2 / ||x_eigen||_2` against `Eigen::SparseLU` must be below 1e-6.

The benchmark exits non-zero if any solve fails either check. `tests/test_basic.cpp` additionally covers
row swaps (zero diagonal), singular detection, transpose round trip, and that RCM returns a valid permutation and
restores bandwidth 1 on a shuffled ladder.

## Build and run

```bash
# Debian/Ubuntu: sudo apt install cmake g++ libeigen3-dev      macOS: brew install cmake eigen
cmake -S . -B build                  # defaults to a Release build
cmake --build build -j
ctest --test-dir build               # unit tests

./build/bench --reps 5               # full sweep, ~2.5 min on the machine below; writes results/results.csv
./build/bench --quick --out /tmp/quick.csv   # first four sizes of each case, a few seconds

pip install matplotlib pandas
python3 scripts/plot_results.py      # reads results/results.csv, writes docs/*.png and results/summary.md
```

The `bench` options are `--out FILE`, `--reps N` and `--quick`. Output columns:
`case,n,nnz_A,ordering,bandwidth,nnz_L,nnz_U,fill_factor,order_ms,factor_ms,solve_ms,backward_err,eigen_rel_diff,eigen_factor_ms,eigen_solve_ms`.

## Results

Measured on an Intel Xeon @ 2.10 GHz (2 vCPUs of a shared cloud VM, 7 GB RAM), g++ 13.3.0 `-O3`, Eigen 3.4.0,
single thread. **All 66 solves passed validation: maximum backward error 2.1e-15, maximum relative difference to
Eigen 8.1e-15.** Raw data: [`results/results.csv`](results/results.csv).

### Fill-in

![fill-in vs n](docs/fill_in.png)

### Factorization time

![factorization time vs n](docs/factor_time.png)

The dashed orange line adds the RCM ordering time to the factorization time. Eigen's line is `SparseLU::compute()`,
which includes its own COLAMD ordering and symbolic analysis, so it is a reference rather than a like-for-like comparison.

### Solve time (one right-hand side)

![solve time vs n](docs/solve_time.png)

### Largest size of each case

| case | n | ordering | bandwidth | nnz(L)+nnz(U) | fill factor | RCM ms | factor ms | solve ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| ladder-natural | 64000 | rcm | 1 | 191,998 | 1.00 | 10.41 | 3.50 | 1.052 |
| ladder-natural | 64000 | none | 1 | 191,998 | 1.00 | 0.00 | 4.11 | 0.971 |
| ladder-shuffled | 64000 | rcm | 1 | 191,998 | 1.00 | 35.97 | 3.35 | 1.108 |
| ladder-shuffled | 64000 | none | 63744 | 319,944 | 1.67 | 0.00 | 16.37 | 1.080 |
| grid-natural | 16384 | rcm | 128 | 2,828,672 | 34.75 | 3.10 | 310.25 | 5.688 |
| grid-natural | 16384 | none | 128 | 4,178,174 | 51.32 | 0.00 | 679.14 | 9.141 |
| grid-shuffled | 9216 | rcm | 96 | 1,197,856 | 26.21 | 2.59 | 98.70 | 1.152 |
| grid-shuffled | 9216 | none | 9154 | 13,062,824 | 285.86 | 0.00 | 47377.30 | 22.266 |
| random | 8000 | rcm | 4331 | 13,250,227 | 414.13 | 4.28 | 25721.70 | 21.615 |
| random | 8000 | none | 7963 | 13,835,227 | 432.42 | 0.00 | 34314.50 | 22.950 |

### What the measurements show

- **Shuffled 2D grid (n = 9,216): RCM matters most.** Bandwidth 9,154 -> 96, fill factor 285.86 -> 26.21 (10.9x less), factorization 47,377 ms -> 98.7 ms (480x faster, ordering adds 2.59 ms), solve 22.27 ms -> 1.15 ms.
- **Natural 2D grid (n = 16,384):** the bandwidth is the same (128) but RCM still cuts fill factor from 51.32 to 34.75 (1.48x) and factorization from 679 ms to 310 ms (2.19x). Fill grows with n in both cases, as expected for banded LU on a 2D mesh.
- **Natural ladder (n = 64,000): no benefit.** Fill factor is 1.00 with and without RCM (nnz(L)+nnz(U) = 191,998 = 3n-2, the tridiagonal minimum), and the RCM ordering (10.41 ms) costs more than the factorization itself (4.11 ms).
- **Shuffled ladder (n = 64,000):** fill factor 1.67 -> 1.00 and factorization 16.37 ms -> 3.35 ms (4.9x), but the ordering takes 36.0 ms, more than the 13.0 ms it saves. RCM only pays off here if its result is reused across at least 3 factorizations of the same pattern.
- **Random sparse (n = 8,000): almost no benefit.** RCM reduces the bandwidth (7,963 -> 4,331) but fill factor only goes 432.4 -> 414.1 and factorization 34.3 s -> 25.7 s (1.33x). Fill is already huge (432 times nnz(A), about 22% of the n^2 entries of a dense matrix), and bandwidth is a poor proxy for fill on such graphs.
- **Against Eigen's `SparseLU` (COLAMD):** slower on the larger grid and random matrices (factorization with RCM 4.0x Eigen at natural-grid n = 16,384, 2.9x at shuffled-grid n = 9,216, 6.4x at random n = 8,000), but faster on the ladder (presumably because Eigen's ordering and symbolic analysis dominate there; not investigated) (3.50 ms vs 20.85 ms at n = 64,000; our time excludes ordering).
- **Solve times** differ little except on the shuffled grid. One unexplained detail: at small shuffled-ladder sizes the solve is faster without RCM (n = 1,000: 0.0059 ms vs 0.0131 ms) despite 1.66x more nonzeros. I did not investigate; a plausible but untested cause is the serial dependency chain of banded substitution.

## Limitations

- **Pivoting:** plain partial pivoting by row with a fixed column order. No threshold pivoting that prefers the
  diagonal, no unsymmetric column ordering such as COLAMD, and singularity is only detected as an exactly zero pivot.
- **Ordering:** RCM is a bandwidth/profile heuristic. It is not a fill-minimizing ordering (minimum degree and nested
  dissection do much better on 2D grids) and it gains almost nothing on expander-like graphs such as the random matrices.
- **Speed:** simple one-column-at-a-time code with no supernodes, no BLAS-3 kernels and no threading. Eigen's
  supernodal `SparseLU` with COLAMD was faster on the grid and random matrices (see the table above), so this
  is a readable reference implementation, not a performance competitor.
- **Test set:** five matrix families, one random seed each, sizes limited by runtime on this machine (the largest
  unordered shuffled grid already needs 47 s). The "shuffled" cases are synthetic scrambles of well-ordered matrices.
- **Timing noise:** a shared 2-vCPU VM; medians of at most 5 runs, and runs over 1 s are measured once. Fill counts
  are deterministic, timings are not. Treat differences of a few tens of percent in the sub-millisecond range as noise.
- **Types:** 32-bit indices (about 2 billion nonzeros at most), `double` only, square matrices only.
- **Validation tolerance:** the Eigen comparison threshold (1e-6) is loose because it depends on conditioning; the
  measured differences were far below it.

## Project layout

```
src/csr.{hpp,cpp}         CSR matrix, transpose, symmetric permutation, backward error
src/lu.{hpp,cpp}          factorize() (Gilbert-Peierls), SparseLU::solve, OrderedLU::solve
src/rcm.{hpp,cpp}         reverseCuthillMcKee()
src/generators.{hpp,cpp}  ladder, grid, random sparse, shuffled relabelling
src/bench.cpp             benchmark and validation driver, writes the CSV
tests/test_basic.cpp      unit tests (CTest)
scripts/plot_results.py   CSV -> plots and summary table
results/  docs/           measured CSV and summary, generated plots
```
