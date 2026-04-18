# RV-Sparse Coding Challenge

## Overview

Implementation of `sparse_multiply` for the RV-Sparse coding challenge.

The function:
1. Scans a row-major dense matrix **A** and identifies non-zero elements.
2. Extracts them into **Compressed Sparse Row (CSR)** format using caller-provided buffers.
3. Computes the sparse matrix-vector product **y = A × x** using the CSR data.
4. Performs **zero dynamic memory allocation** — all buffers are pre-allocated by the caller.

## CSR Format

The implementation uses three arrays to represent the sparse matrix:

- `values[]` — non-zero values, stored left-to-right, top-to-bottom
- `col_indices[]` — the column index of each non-zero value
- `row_ptr[]` — `row_ptr[i]` is the index into `values`/`col_indices` where row `i` begins; `row_ptr[rows]` equals the total number of non-zeros (nnz)

## Algorithm

**Pass 1 — CSR extraction:** Iterate over each row of the dense matrix. For every non-zero element, append its value and column index to `values[]` and `col_indices[]`. Record the starting offset of each row in `row_ptr[]`.

**Pass 2 — SpMV:** For each row `i`, accumulate `values[k] * x[col_indices[k]]` for all `k` in `[row_ptr[i], row_ptr[i+1])`. Write the result to `y[i]`.

## Build & Test

```bash
gcc -lm -o run challenge.c
./run
```

Expected output:
```
Matrix : 100 x 100  (density 10%)
NNZ    : ~1000
Max err: 0.00e+00
Result : PASS
```

The test harness generates a random sparse matrix, runs both the CSR-based sparse multiply and a dense reference multiply, and verifies that results match within 1e-9.

## Author

Khushi Nigam  
khushi.nigamwork@gmail.com
