/*
 * RV-Sparse Coding Challenge: challenge.c
 *
 * Implement sparse_multiply:
 *   1. Scan row-major matrix A, extract non-zeros into CSR format
 *      (using caller-provided buffers).
 *   2. Compute y = A * x using the CSR data.
 *   3. Zero dynamic memory allocation.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

/*
 * sparse_multiply
 *
 * Scans row-major dense matrix A (rows x cols), extracts non-zero elements
 * into CSR format using the caller-provided buffers (values, col_indices,
 * row_ptr), then computes y = A * x.
 *
 * Parameters:
 *   rows        - number of rows in A
 *   cols        - number of columns in A
 *   A           - dense matrix in row-major order (rows * cols)
 *   x           - input vector (length cols)
 *   y           - output vector (length rows), written by this function
 *   values      - buffer for CSR non-zero values  (capacity >= nnz)
 *   col_indices - buffer for CSR column indices    (capacity >= nnz)
 *   row_ptr     - buffer for CSR row pointers      (capacity >= rows + 1)
 *
 * Returns:
 *   The number of non-zero elements (nnz) extracted.
 */
int sparse_multiply(int rows, int cols,
                    const double *A, const double *x, double *y,
                    double *values, int *col_indices, int *row_ptr)
{
    int nnz = 0;

    /* ── Pass 1: Scan A row by row, build CSR arrays ────────────── */
    for (int i = 0; i < rows; i++) {
        row_ptr[i] = nnz;                       /* start of row i   */
        for (int j = 0; j < cols; j++) {
            double val = A[i * cols + j];
            if (val != 0.0) {
                values[nnz]      = val;
                col_indices[nnz] = j;
                nnz++;
            }
        }
    }
    row_ptr[rows] = nnz;                         /* sentinel         */

    /* ── Pass 2: SpMV  y = A * x  using CSR ─────────────────────── */
    for (int i = 0; i < rows; i++) {
        double sum = 0.0;
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
            sum += values[k] * x[col_indices[k]];
        }
        y[i] = sum;
    }

    return nnz;
}

/* ───────────────────────────── Test Harness ────────────────────────────── */

/* Dense matrix-vector multiply (reference) */
static void dense_multiply(int rows, int cols,
                           const double *A, const double *x, double *y)
{
    for (int i = 0; i < rows; i++) {
        double sum = 0.0;
        for (int j = 0; j < cols; j++)
            sum += A[i * cols + j] * x[j];
        y[i] = sum;
    }
}

/* Generate a random sparse matrix with approximately the given density */
static void generate_sparse_matrix(double *A, int rows, int cols,
                                   double density)
{
    for (int i = 0; i < rows * cols; i++)
        A[i] = ((double)rand() / RAND_MAX < density)
                   ? ((double)rand() / RAND_MAX) * 20.0 - 10.0
                   : 0.0;
}

int main(void)
{
    srand((unsigned)time(NULL));

    const int    rows    = 100;
    const int    cols    = 100;
    const double density = 0.1;          /* ~10 % non-zero */
    const int    max_nnz = rows * cols;  /* upper bound    */

    /* ---- caller pre-allocates everything ---- */
    double *A           = malloc(rows * cols * sizeof *A);
    double *x           = malloc(cols       * sizeof *x);
    double *y_sparse    = malloc(rows       * sizeof *y_sparse);
    double *y_dense     = malloc(rows       * sizeof *y_dense);
    double *values      = malloc(max_nnz    * sizeof *values);
    int    *col_indices = malloc(max_nnz    * sizeof *col_indices);
    int    *row_ptr     = malloc((rows + 1) * sizeof *row_ptr);

    if (!A || !x || !y_sparse || !y_dense ||
        !values || !col_indices || !row_ptr) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    /* ---- populate A and x ---- */
    generate_sparse_matrix(A, rows, cols, density);
    for (int j = 0; j < cols; j++)
        x[j] = (double)rand() / RAND_MAX * 10.0 - 5.0;

    /* ---- run both implementations ---- */
    int nnz = sparse_multiply(rows, cols, A, x, y_sparse,
                              values, col_indices, row_ptr);
    dense_multiply(rows, cols, A, x, y_dense);

    /* ---- verify ---- */
    double max_err = 0.0;
    for (int i = 0; i < rows; i++) {
        double err = fabs(y_sparse[i] - y_dense[i]);
        if (err > max_err) max_err = err;
    }

    printf("Matrix : %d x %d  (density %.0f%%)\n", rows, cols, density*100);
    printf("NNZ    : %d\n", nnz);
    printf("Max err: %.2e\n", max_err);
    printf("Result : %s\n", max_err < 1e-9 ? "PASS" : "FAIL");

    /* ---- clean up ---- */
    free(A); free(x); free(y_sparse); free(y_dense);
    free(values); free(col_indices); free(row_ptr);

    return max_err < 1e-9 ? 0 : 1;
}