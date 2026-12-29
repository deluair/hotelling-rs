//! Dense, tridiagonal, least-squares, eigensolver, ODE, and nonlinear
//! optimization linear algebra routines implemented purely in Rust `std`.
//!
//! Numerical safeguards include scaled partial pivoting in LU decomposition,
//! Householder QR for overdetermined least squares (avoiding condition-number
//! squaring in LSMC regressions), Thomas elimination and PSOR/Brennan-Schwartz
//! for PDE free boundaries, symmetric Jacobi eigensolving, RK4/RK45 ODE
//! integration, and damped Newton-Raphson / BFGS / Nelder-Mead solvers.

use crate::error::{HotellingError, Result};

/// 4-way unrolled inner product encouraging AVX2 / NEON auto-vectorization
/// while reducing rounding drift via pairwise lane summation.
#[inline]
pub(crate) fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    let limit = n & !3;
    while i < limit {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut tail = 0.0_f64;
    while i < n {
        tail += a[i] * b[i];
        i += 1;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

/// 4-way unrolled squared Euclidean norm $\sum_i a_i^2$.
#[inline]
pub(crate) fn sum_sq_unrolled4(a: &[f64]) -> f64 {
    let n = a.len();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    let limit = n & !3;
    while i < limit {
        let a0 = a[i];
        let a1 = a[i + 1];
        let a2 = a[i + 2];
        let a3 = a[i + 3];
        s0 += a0 * a0;
        s1 += a1 * a1;
        s2 += a2 * a2;
        s3 += a3 * a3;
        i += 4;
    }
    let mut tail = 0.0_f64;
    while i < n {
        let ai = a[i];
        tail += ai * ai;
        i += 1;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

/// 4-way unrolled AXPY update `y[i] += scale * x[i]`.
#[inline]
pub(crate) fn axpy_unrolled4(y: &mut [f64], scale: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    let mut i = 0usize;
    let limit = n & !3;
    while i < limit {
        y[i] += scale * x[i];
        y[i + 1] += scale * x[i + 1];
        y[i + 2] += scale * x[i + 2];
        y[i + 3] += scale * x[i + 3];
        i += 4;
    }
    while i < n {
        y[i] += scale * x[i];
        i += 1;
    }
}

/// 4-way unrolled infinity norm $\max_i |a_i|$ with IEEE `NaN` propagation.
#[inline]
pub(crate) fn norm_inf_unrolled4(a: &[f64]) -> f64 {
    let n = a.len();
    let mut m0 = 0.0_f64;
    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    // Accumulating non-negative |a[i]| yields NaN iff any entry is NaN
    // (non-negative sums never form Inf - Inf), preserving branchless unrolling.
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut i = 0usize;
    let limit = n & !3;
    while i < limit {
        let v0 = a[i].abs();
        let v1 = a[i + 1].abs();
        let v2 = a[i + 2].abs();
        let v3 = a[i + 3].abs();
        m0 = m0.max(v0);
        m1 = m1.max(v1);
        m2 = m2.max(v2);
        m3 = m3.max(v3);
        s0 += v0;
        s1 += v1;
        s2 += v2;
        s3 += v3;
        i += 4;
    }
    let mut m = (m0.max(m1)).max(m2.max(m3));
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        let v = a[i].abs();
        m = m.max(v);
        s += v;
        i += 1;
    }
    if s.is_nan() {
        f64::NAN
    } else {
        m
    }
}

/// Row-major dense real matrix $A \in \mathbb{R}^{m \times n}$.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    /// Number of rows $m$.
    rows: usize,
    /// Number of columns $n$.
    cols: usize,
    /// Contiguous row-major storage of length `rows * cols`.
    data: Vec<f64>,
}

impl Matrix {
    /// Allocate an $m \times n$ matrix initialized to zeros.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Construct an $n \times n$ identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Construct a matrix from row-major storage, validating `data.len() == rows * cols`.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows.saturating_mul(cols);
        if data.len() != expected {
            return Err(HotellingError::InvalidDimension {
                expected: format!("{rows}x{cols} ({expected} elements)"),
                actual: format!("{} elements", data.len()),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows $m$.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns $n$.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Borrow underlying row-major slice.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutably borrow underlying row-major slice.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Checked element read $A_{ij}$.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(HotellingError::InvalidDimension {
                expected: format!("indices < ({}, {})", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Checked element write $A_{ij} \leftarrow v$.
    pub fn set(&mut self, row: usize, col: usize, val: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(HotellingError::InvalidDimension {
                expected: format!("indices < ({}, {})", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        self.data[row * self.cols + col] = val;
        Ok(())
    }

    /// Compute the transpose $A^\top \in \mathbb{R}^{n \times m}$ with cache tiling
    /// for larger matrices.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        let rows = self.rows;
        let cols = self.cols;
        if rows.saturating_mul(cols) < 1024 {
            for i in 0..rows {
                let src_row = &self.data[i * cols..(i + 1) * cols];
                for (j, &val) in src_row.iter().enumerate() {
                    out.data[j * rows + i] = val;
                }
            }
            return out;
        }
        const TILE: usize = 32;
        let mut ii = 0usize;
        while ii < rows {
            let i_end = (ii + TILE).min(rows);
            let mut jj = 0usize;
            while jj < cols {
                let j_end = (jj + TILE).min(cols);
                for i in ii..i_end {
                    let src_off = i * cols;
                    for j in jj..j_end {
                        out.data[j * rows + i] = self.data[src_off + j];
                    }
                }
                jj += TILE;
            }
            ii += TILE;
        }
        out
    }

    /// Infinity norm $\|A\|_\infty = \max_i \sum_j |A_{ij}|$ (propagates `NaN`).
    pub fn norm_inf(&self) -> f64 {
        let mut max_row = 0.0_f64;
        for i in 0..self.rows {
            let mut sum = 0.0_f64;
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            for &v in row {
                sum += v.abs();
            }
            if sum.is_nan() {
                return f64::NAN;
            }
            if sum > max_row {
                max_row = sum;
            }
        }
        max_row
    }

    /// Matrix-vector product $y = A x$ writing into caller-provided `out`.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.cols || out.len() != self.rows {
            return Err(HotellingError::InvalidDimension {
                expected: format!("x len {}, out len {}", self.cols, self.rows),
                actual: format!("x len {}, out len {}", x.len(), out.len()),
            });
        }
        for (i, y_i) in out.iter_mut().enumerate() {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            *y_i = dot_unrolled4(row, x);
        }
        Ok(())
    }

    /// Matrix-vector product $y = A x$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(HotellingError::InvalidDimension {
                expected: format!("vector of length {}", self.cols),
                actual: format!("vector of length {}", x.len()),
            });
        }
        let mut out = vec![0.0; self.rows];
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    /// Matrix-matrix product $C = A B$ using a cache-blocked 4x4 register-tiled
    /// micro-kernel for medium/large matrices and 4-way unrolled AXPY for small ones.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(HotellingError::InvalidDimension {
                expected: format!("rhs rows = {}", self.cols),
                actual: format!("rhs rows = {}", rhs.rows),
            });
        }
        let m = self.rows;
        let k_dim = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(m, n);
        if m == 0 || k_dim == 0 || n == 0 {
            return Ok(out);
        }

        // Small matrices: avoid blocking loop overhead while keeping stride-1 writes
        if m < 8 || n < 8 || k_dim < 8 {
            for i in 0..m {
                let a_row = &self.data[i * k_dim..(i + 1) * k_dim];
                let c_row = &mut out.data[i * n..(i + 1) * n];
                for (k, &a_ik) in a_row.iter().enumerate() {
                    if a_ik == 0.0 {
                        continue;
                    }
                    let b_row = &rhs.data[k * n..(k + 1) * n];
                    axpy_unrolled4(c_row, a_ik, b_row);
                }
            }
            return Ok(out);
        }

        // Cache-blocked (KC=64, NC=64) 4x4 register-tiled kernel: preserves exact
        // k = 0..k_dim summation order while keeping B panels resident in L1d.
        const KC: usize = 64;
        const NC: usize = 64;
        let a_data = &self.data;
        let b_data = &rhs.data;
        let c_data = &mut out.data;

        let mut kb = 0usize;
        while kb < k_dim {
            let k_end = (kb + KC).min(k_dim);
            let mut jb = 0usize;
            while jb < n {
                let j_end = (jb + NC).min(n);
                let mut i = 0usize;
                let i_lim = m & !3;
                while i < i_lim {
                    let a0 = i * k_dim;
                    let a1 = a0 + k_dim;
                    let a2 = a1 + k_dim;
                    let a3 = a2 + k_dim;
                    let c0 = i * n;
                    let c1 = c0 + n;
                    let c2 = c1 + n;
                    let c3 = c2 + n;

                    let mut j = jb;
                    let j_lim = jb + ((j_end - jb) & !3);
                    while j < j_lim {
                        let mut s00 = 0.0_f64;
                        let mut s01 = 0.0_f64;
                        let mut s02 = 0.0_f64;
                        let mut s03 = 0.0_f64;
                        let mut s10 = 0.0_f64;
                        let mut s11 = 0.0_f64;
                        let mut s12 = 0.0_f64;
                        let mut s13 = 0.0_f64;
                        let mut s20 = 0.0_f64;
                        let mut s21 = 0.0_f64;
                        let mut s22 = 0.0_f64;
                        let mut s23 = 0.0_f64;
                        let mut s30 = 0.0_f64;
                        let mut s31 = 0.0_f64;
                        let mut s32 = 0.0_f64;
                        let mut s33 = 0.0_f64;

                        for k in kb..k_end {
                            let b_off = k * n + j;
                            let b0 = b_data[b_off];
                            let b1 = b_data[b_off + 1];
                            let b2 = b_data[b_off + 2];
                            let b3 = b_data[b_off + 3];

                            let x0 = a_data[a0 + k];
                            s00 += x0 * b0;
                            s01 += x0 * b1;
                            s02 += x0 * b2;
                            s03 += x0 * b3;

                            let x1 = a_data[a1 + k];
                            s10 += x1 * b0;
                            s11 += x1 * b1;
                            s12 += x1 * b2;
                            s13 += x1 * b3;

                            let x2 = a_data[a2 + k];
                            s20 += x2 * b0;
                            s21 += x2 * b1;
                            s22 += x2 * b2;
                            s23 += x2 * b3;

                            let x3 = a_data[a3 + k];
                            s30 += x3 * b0;
                            s31 += x3 * b1;
                            s32 += x3 * b2;
                            s33 += x3 * b3;
                        }

                        c_data[c0 + j] += s00;
                        c_data[c0 + j + 1] += s01;
                        c_data[c0 + j + 2] += s02;
                        c_data[c0 + j + 3] += s03;
                        c_data[c1 + j] += s10;
                        c_data[c1 + j + 1] += s11;
                        c_data[c1 + j + 2] += s12;
                        c_data[c1 + j + 3] += s13;
                        c_data[c2 + j] += s20;
                        c_data[c2 + j + 1] += s21;
                        c_data[c2 + j + 2] += s22;
                        c_data[c2 + j + 3] += s23;
                        c_data[c3 + j] += s30;
                        c_data[c3 + j + 1] += s31;
                        c_data[c3 + j + 2] += s32;
                        c_data[c3 + j + 3] += s33;
                        j += 4;
                    }

                    // Column tail within tile
                    while j < j_end {
                        let mut s0 = 0.0_f64;
                        let mut s1 = 0.0_f64;
                        let mut s2 = 0.0_f64;
                        let mut s3 = 0.0_f64;
                        for k in kb..k_end {
                            let bj = b_data[k * n + j];
                            s0 += a_data[a0 + k] * bj;
                            s1 += a_data[a1 + k] * bj;
                            s2 += a_data[a2 + k] * bj;
                            s3 += a_data[a3 + k] * bj;
                        }
                        c_data[c0 + j] += s0;
                        c_data[c1 + j] += s1;
                        c_data[c2 + j] += s2;
                        c_data[c3 + j] += s3;
                        j += 1;
                    }
                    i += 4;
                }

                // Row tail
                while i < m {
                    let a_off = i * k_dim;
                    let c_slice = &mut c_data[i * n + jb..i * n + j_end];
                    for k in kb..k_end {
                        let a_ik = a_data[a_off + k];
                        if a_ik == 0.0 {
                            continue;
                        }
                        let b_slice = &b_data[k * n + jb..k * n + j_end];
                        axpy_unrolled4(c_slice, a_ik, b_slice);
                    }
                    i += 1;
                }
                jb += NC;
            }
            kb += KC;
        }
        Ok(out)
    }
}

/// Tridiagonal matrix $T \in \mathbb{R}^{n \times n}$ stored as three diagonals.
#[derive(Debug, Clone, PartialEq)]
pub struct TridiagonalMatrix {
    /// Sub-diagonal $a_1, \dots, a_{n-1}$ (length $n$; `lower[0]` unused/zero).
    pub lower: Vec<f64>,
    /// Main diagonal $b_0, \dots, b_{n-1}$ (length $n$).
    pub diag: Vec<f64>,
    /// Super-diagonal $c_0, \dots, c_{n-2}$ (length $n$; `upper[n-1]` unused/zero).
    pub upper: Vec<f64>,
}

impl TridiagonalMatrix {
    /// Construct a validated tridiagonal matrix of size $n \times n$.
    pub fn new(lower: Vec<f64>, diag: Vec<f64>, upper: Vec<f64>) -> Result<Self> {
        let n = diag.len();
        if n == 0 || lower.len() != n || upper.len() != n {
            return Err(HotellingError::InvalidDimension {
                expected: format!("three non-empty diagonals of equal length ({n})"),
                actual: format!(
                    "lower={}, diag={}, upper={}",
                    lower.len(),
                    diag.len(),
                    upper.len()
                ),
            });
        }
        Ok(Self { lower, diag, upper })
    }

    /// Matrix dimension $n$.
    pub fn len(&self) -> usize {
        self.diag.len()
    }

    /// Returns `true` if the matrix has dimension 0.
    pub fn is_empty(&self) -> bool {
        self.diag.is_empty()
    }

    /// Compute tridiagonal matrix-vector product $y = T x$ in $O(n)$ into `out`.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.len();
        if x.len() != n || out.len() != n {
            return Err(HotellingError::InvalidDimension {
                expected: format!("vectors of length {n}"),
                actual: format!("x len {}, out len {}", x.len(), out.len()),
            });
        }
        if n == 1 {
            out[0] = self.diag[0] * x[0];
            return Ok(());
        }
        out[0] = self.diag[0] * x[0] + self.upper[0] * x[1];
        for i in 1..(n - 1) {
            out[i] = self.lower[i] * x[i - 1] + self.diag[i] * x[i] + self.upper[i] * x[i + 1];
        }
        out[n - 1] = self.lower[n - 1] * x[n - 2] + self.diag[n - 1] * x[n - 1];
        Ok(())
    }

    /// Compute tridiagonal matrix-vector product $y = T x$ in $O(n)$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let n = self.len();
        if x.len() != n {
            return Err(HotellingError::InvalidDimension {
                expected: format!("vector of length {n}"),
                actual: format!("vector of length {}", x.len()),
            });
        }
        let mut y = vec![0.0; n];
        self.matvec_into(x, &mut y)?;
        Ok(y)
    }
}

/// Direction of a single-connected exercise region for Brennan-Schwartz direct
/// tridiagonal LCP elimination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExerciseRegionSide {
    /// Exercise occurs on the upper tail $x \ge x^*$ (call-like entry/reactivation option).
    UpperTail,
    /// Exercise occurs on the lower tail $x \le x^*$ (put-like abandonment/mothballing option).
    LowerTail,
}

/// Configuration for Projected Successive Over-Relaxation (PSOR) on a tridiagonal LCP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsorConfig {
    /// Over-relaxation factor $\omega \in (0, 2)$ (typically $1.2$–$1.6$).
    pub omega: f64,
    /// Infinity-norm stopping tolerance on iterate increments.
    pub tol: f64,
    /// Maximum number of PSOR sweeps.
    pub max_iter: usize,
}

impl Default for PsorConfig {
    fn default() -> Self {
        Self {
            omega: 1.4,
            tol: 1e-12,
            max_iter: 10_000,
        }
    }
}

/// Configuration for damped Newton-Raphson nonlinear system solver $F(x) = 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonConfig {
    /// Infinity-norm tolerance on $\|F(x)\|_\infty$.
    pub tol_f: f64,
    /// Infinity-norm tolerance on step size $\|\Delta x\|_\infty$.
    pub tol_x: f64,
    /// Maximum Newton iterations.
    pub max_iter: usize,
    /// Maximum Armijo backtracking halvings per Newton step.
    pub max_backtrack: usize,
    /// Relative finite-difference step when computing numerical Jacobians.
    pub fd_eps: f64,
}

impl Default for NewtonConfig {
    fn default() -> Self {
        Self {
            tol_f: 1e-12,
            tol_x: 1e-12,
            max_iter: 100,
            max_backtrack: 25,
            fd_eps: 1e-7,
        }
    }
}

/// Output of a damped Newton-Raphson nonlinear system solve.
#[derive(Debug, Clone, PartialEq)]
pub struct NewtonResult {
    /// Converged root vector $x^* \in \mathbb{R}^n$.
    pub x: Vec<f64>,
    /// Residual vector $F(x^*)$.
    pub residual: Vec<f64>,
    /// Infinity norm $\|F(x^*)\|_\infty$.
    pub residual_norm: f64,
    /// Number of iterations performed.
    pub iterations: usize,
}

/// Configuration for unconstrained continuous optimization (BFGS / Nelder-Mead).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptimizerConfig {
    /// Gradient or simplex diameter tolerance.
    pub tol: f64,
    /// Maximum optimizer iterations.
    pub max_iter: usize,
    /// Relative central finite-difference step for numerical gradients.
    pub grad_eps: f64,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            tol: 1e-10,
            max_iter: 500,
            grad_eps: 1e-6,
        }
    }
}

/// Output of an unconstrained minimization routine.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizationResult {
    /// Minimizer vector $x^* \in \mathbb{R}^p$.
    pub x: Vec<f64>,
    /// Minimum objective value $f(x^*)$.
    pub value: f64,
    /// Gradient infinity norm at $x^*$ (or simplex spread for Nelder-Mead).
    pub grad_norm: f64,
    /// Iterations completed.
    pub iterations: usize,
    /// Number of objective function evaluations.
    pub evaluations: usize,
}

/// Symmetric eigendecomposition $A = Q \operatorname{diag}(\lambda) Q^\top$.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricEigen {
    /// Real eigenvalues sorted in ascending order.
    pub eigenvalues: Vec<f64>,
    /// Orthogonal eigenvector matrix $Q$ (column $j$ corresponds to `eigenvalues[j]`).
    pub eigenvectors: Matrix,
    /// Number of Jacobi sweeps completed.
    pub sweeps: usize,
}

/// Reusable workspace for dense LU factorization with scaled partial pivoting.
#[derive(Debug, Default)]
pub struct LuWorkspace {
    lu: Vec<f64>,
    perm: Vec<usize>,
    row_scale: Vec<f64>,
    y: Vec<f64>,
}

impl LuWorkspace {
    /// Allocate an empty LU workspace.
    pub fn new() -> Self {
        Self::default()
    }
}

fn factorize_lu_ws(n: usize, a_data: &[f64], context: &str, ws: &mut LuWorkspace) -> Result<()> {
    if n == 0 || a_data.len() != n.saturating_mul(n) {
        return Err(HotellingError::InvalidDimension {
            expected: format!("non-empty square {n}x{n} matrix"),
            actual: format!("{} elements", a_data.len()),
        });
    }
    ws.lu.resize(n * n, 0.0);
    ws.lu.copy_from_slice(a_data);
    for &v in &ws.lu {
        if !v.is_finite() {
            return Err(HotellingError::invalid_param(
                context,
                "matrix contains non-finite entries",
            ));
        }
    }
    let rel_piv_tol = 100.0 * (n as f64) * f64::EPSILON;

    // Row infinity-norm scale factors for scaled partial pivoting.
    ws.row_scale.resize(n, 0.0);
    for i in 0..n {
        let row = &ws.lu[i * n..(i + 1) * n];
        let rmax = norm_inf_unrolled4(row);
        if rmax == 0.0 {
            return Err(HotellingError::SingularMatrix {
                context: String::from(context),
                pivot: 0.0,
            });
        }
        ws.row_scale[i] = rmax;
    }

    ws.perm.resize(n, 0);
    for (i, p_i) in ws.perm.iter_mut().enumerate() {
        *p_i = i;
    }

    for k in 0..n {
        let mut pivot_row = k;
        let mut best_scaled = -1.0_f64;
        for i in k..n {
            let val = ws.lu[i * n + k].abs();
            let scaled = if ws.row_scale[i] > 0.0 {
                val / ws.row_scale[i]
            } else {
                val
            };
            if scaled > best_scaled {
                best_scaled = scaled;
                pivot_row = i;
            }
        }

        let pivot_abs = ws.lu[pivot_row * n + k].abs();
        if !pivot_abs.is_finite()
            || !best_scaled.is_finite()
            || best_scaled <= rel_piv_tol
            || pivot_abs <= f64::MIN_POSITIVE
        {
            return Err(HotellingError::SingularMatrix {
                context: String::from(context),
                pivot: pivot_abs,
            });
        }

        if pivot_row != k {
            ws.perm.swap(k, pivot_row);
            ws.row_scale.swap(k, pivot_row);
            let k_base = k * n;
            let p_base = pivot_row * n;
            for j in 0..n {
                ws.lu.swap(k_base + j, p_base + j);
            }
        }

        let pivot = ws.lu[k * n + k];
        if k + 1 < n {
            let inv_pivot = 1.0 / pivot;
            let (top, bot) = ws.lu.split_at_mut((k + 1) * n);
            let piv_row = &top[k * n + (k + 1)..(k + 1) * n];
            for r in 0..(n - k - 1) {
                let row_i = &mut bot[r * n..(r + 1) * n];
                let mult = row_i[k] * inv_pivot;
                row_i[k] = mult;
                if mult != 0.0 {
                    axpy_unrolled4(&mut row_i[(k + 1)..], -mult, piv_row);
                }
            }
        }
    }
    Ok(())
}

fn lu_ws_solve_into(n: usize, ws: &mut LuWorkspace, b: &[f64], x: &mut [f64]) {
    ws.y.resize(n, 0.0);
    for i in 0..n {
        let row = &ws.lu[i * n..i * n + i];
        let sum = b[ws.perm[i]] - dot_unrolled4(row, &ws.y[..i]);
        ws.y[i] = sum;
    }
    for i in (0..n).rev() {
        let row = &ws.lu[i * n + (i + 1)..(i + 1) * n];
        let sum = ws.y[i] - dot_unrolled4(row, &x[(i + 1)..n]);
        x[i] = sum / ws.lu[i * n + i];
    }
}

/// Solve square dense system $A x = b$ via scaled partial-pivoted LU using
/// caller-owned `ws` and output buffer `out` (zero inner-loop allocations).
pub fn solve_lu_into(a: &Matrix, b: &[f64], ws: &mut LuWorkspace, out: &mut [f64]) -> Result<()> {
    let n = a.rows();
    if n != a.cols() || n != b.len() || n != out.len() {
        return Err(HotellingError::InvalidDimension {
            expected: format!("square {n}x{n} matrix and rhs/out len {n}"),
            actual: format!(
                "{}x{} matrix, rhs len {}, out len {}",
                a.rows(),
                a.cols(),
                b.len(),
                out.len()
            ),
        });
    }
    for &v in b {
        if !v.is_finite() {
            return Err(HotellingError::invalid_param(
                "b",
                "rhs contains non-finite entries",
            ));
        }
    }
    factorize_lu_ws(n, a.as_slice(), "linalg::solve_lu", ws)?;
    lu_ws_solve_into(n, ws, b, out);
    if !out.iter().all(|v| v.is_finite()) {
        return Err(HotellingError::SingularMatrix {
            context: String::from("linalg::solve_lu"),
            pivot: 0.0,
        });
    }
    Ok(())
}

/// Solve square dense system $A x = b$ via Gaussian elimination with scaled
/// partial pivoting ($PA = LU$).
pub fn solve_lu(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = a.rows();
    let mut ws = LuWorkspace::new();
    let mut out = vec![0.0; n];
    solve_lu_into(a, b, &mut ws, &mut out)?;
    Ok(out)
}

/// Compute the inverse $A^{-1}$ of a square dense matrix via pivoted LU.
pub fn invert_matrix(a: &Matrix) -> Result<Matrix> {
    if a.rows() != a.cols() || a.rows() == 0 {
        return Err(HotellingError::InvalidDimension {
            expected: String::from("non-empty square matrix"),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    let n = a.rows();
    let mut ws = LuWorkspace::new();
    factorize_lu_ws(n, a.as_slice(), "linalg::invert_matrix", &mut ws)?;
    let mut inv = Matrix::zeros(n, n);
    let mut ej = vec![0.0; n];
    let mut col = vec![0.0; n];
    for j in 0..n {
        ej[j] = 1.0;
        lu_ws_solve_into(n, &mut ws, &ej, &mut col);
        ej[j] = 0.0;
        for i in 0..n {
            inv.data[i * n + j] = col[i];
        }
    }
    Ok(inv)
}

/// Compute lower-triangular Cholesky factor $L$ such that $A = L L^\top$ for
/// symmetric positive definite $A \in \mathbb{R}^{n \times n}$.
pub fn cholesky_lower(a: &Matrix) -> Result<Matrix> {
    let n = a.rows();
    if n == 0 || n != a.cols() {
        return Err(HotellingError::InvalidDimension {
            expected: String::from("non-empty square SPD matrix"),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    for i in 0..n {
        for j in 0..n {
            let a_ij = a.data[i * n + j];
            if !a_ij.is_finite() {
                return Err(HotellingError::NonPositiveDefinite {
                    context: String::from("linalg::cholesky_lower (non-finite entry)"),
                });
            }
            if j > i {
                let a_ji = a.data[j * n + i];
                let scale = 1.0 + a_ij.abs().max(a_ji.abs());
                if (a_ij - a_ji).abs() > 1e-10 * scale {
                    return Err(HotellingError::invalid_param(
                        "a",
                        format!(
                            "cholesky_lower requires symmetric matrix: A[{i},{j}]={a_ij} != A[{j},{i}]={a_ji}"
                        ),
                    ));
                }
            }
        }
    }
    let mut l = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let a_ij = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
            let mut sum = a_ij;
            for k in 0..j {
                sum -= l.data[i * n + k] * l.data[j * n + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return Err(HotellingError::NonPositiveDefinite {
                        context: format!("linalg::cholesky_lower (pivot {i} = {sum:.3e})"),
                    });
                }
                l.data[i * n + j] = sum.sqrt();
            } else {
                l.data[i * n + j] = sum / l.data[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solve symmetric positive definite linear system $A x = b$ via Cholesky
/// factorization $A = L L^\top$.
pub fn solve_cholesky(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = a.rows();
    if n != a.cols() || n != b.len() {
        return Err(HotellingError::InvalidDimension {
            expected: format!("square {n}x{n} SPD matrix and rhs length {n}"),
            actual: format!(
                "{}x{} matrix and rhs length {}",
                a.rows(),
                a.cols(),
                b.len()
            ),
        });
    }
    for &v in b {
        if !v.is_finite() {
            return Err(HotellingError::invalid_param(
                "b",
                "rhs contains non-finite entries",
            ));
        }
    }
    let l = cholesky_lower(a)?;
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l.data[i * n + k] * y[k];
        }
        y[i] = sum / l.data[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l.data[k * n + i] * x[k];
        }
        x[i] = sum / l.data[i * n + i];
    }
    Ok(x)
}

/// Reusable workspace for column-major Householder QR least-squares solves.
#[derive(Debug, Default)]
pub struct QrWorkspace {
    r_col: Vec<f64>,
    v_buf: Vec<f64>,
    rhs_buf: Vec<f64>,
}

impl QrWorkspace {
    /// Allocate an empty QR workspace.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Internal column-major Householder QR solver on an $(m \times p)$ matrix $R$
/// stored column-by-column (`r_col[j * m + i] = R_{ij}`), so every reflection
/// norm, dot product, and AXPY operates on contiguous stride-1 memory.
fn householder_qr_col_major_ws(
    r_col: &mut [f64],
    m: usize,
    p: usize,
    rhs: &mut [f64],
    v_buf: &mut Vec<f64>,
    out_beta: &mut [f64],
    context: &str,
) -> Result<(f64, f64)> {
    let mut min_diag = f64::INFINITY;
    let mut max_diag = 0.0_f64;
    v_buf.resize(m, 0.0);

    for k in 0..p {
        let len = m - k;
        let norm_sq = {
            let col_k = &r_col[k * m + k..(k + 1) * m];
            sum_sq_unrolled4(col_k)
        };
        let norm = norm_sq.sqrt();
        if norm == 0.0 || !norm.is_finite() {
            min_diag = 0.0;
            continue;
        }
        let x0 = r_col[k * m + k];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let u0 = x0 + sign * norm;
        let alpha = -sign * norm;
        let inv_u0 = 1.0 / u0;

        let v = &mut v_buf[..len];
        let v_norm_sq = {
            let col_k = &mut r_col[k * m + k..(k + 1) * m];
            v[0] = 1.0;
            col_k[0] = alpha;
            for i in 1..len {
                let vi = col_k[i] * inv_u0;
                v[i] = vi;
                col_k[i] = 0.0;
            }
            1.0 + sum_sq_unrolled4(&v[1..len])
        };
        let beta = 2.0 / v_norm_sq;

        // Apply reflection to trailing columns j = k+1..p in pairs so `v` stays hot in L1d
        let mut j = k + 1;
        while j + 1 < p {
            let (_, rest) = r_col.split_at_mut(j * m);
            let (col_j_full, col_j1_full) = rest.split_at_mut(m);
            let col_j = &mut col_j_full[k..m];
            let col_j1 = &mut col_j1_full[k..m];
            let mut d0 = 0.0_f64;
            let mut d1 = 0.0_f64;
            let mut d2 = 0.0_f64;
            let mut d3 = 0.0_f64;
            let mut e0 = 0.0_f64;
            let mut e1 = 0.0_f64;
            let mut e2 = 0.0_f64;
            let mut e3 = 0.0_f64;
            let mut i = 0usize;
            let lim = len & !3;
            while i < lim {
                let v0 = v[i];
                let v1 = v[i + 1];
                let v2 = v[i + 2];
                let v3 = v[i + 3];
                d0 += v0 * col_j[i];
                d1 += v1 * col_j[i + 1];
                d2 += v2 * col_j[i + 2];
                d3 += v3 * col_j[i + 3];
                e0 += v0 * col_j1[i];
                e1 += v1 * col_j1[i + 1];
                e2 += v2 * col_j1[i + 2];
                e3 += v3 * col_j1[i + 3];
                i += 4;
            }
            let mut dot0 = (d0 + d1) + (d2 + d3);
            let mut dot1 = (e0 + e1) + (e2 + e3);
            while i < len {
                let vi = v[i];
                dot0 += vi * col_j[i];
                dot1 += vi * col_j1[i];
                i += 1;
            }
            let s0 = -beta * dot0;
            let s1 = -beta * dot1;
            i = 0;
            while i < lim {
                let v0 = v[i];
                let v1 = v[i + 1];
                let v2 = v[i + 2];
                let v3 = v[i + 3];
                col_j[i] += s0 * v0;
                col_j[i + 1] += s0 * v1;
                col_j[i + 2] += s0 * v2;
                col_j[i + 3] += s0 * v3;
                col_j1[i] += s1 * v0;
                col_j1[i + 1] += s1 * v1;
                col_j1[i + 2] += s1 * v2;
                col_j1[i + 3] += s1 * v3;
                i += 4;
            }
            while i < len {
                let vi = v[i];
                col_j[i] += s0 * vi;
                col_j1[i] += s1 * vi;
                i += 1;
            }
            j += 2;
        }
        if j < p {
            let col_j = &mut r_col[j * m + k..(j + 1) * m];
            let dot = dot_unrolled4(v, col_j);
            axpy_unrolled4(col_j, -beta * dot, v);
        }

        // Apply reflection to rhs
        let rhs_tail = &mut rhs[k..m];
        let dot_y = dot_unrolled4(v, rhs_tail);
        axpy_unrolled4(rhs_tail, -beta * dot_y, v);

        let d_abs = alpha.abs();
        if d_abs < min_diag {
            min_diag = d_abs;
        }
        if d_abs > max_diag {
            max_diag = d_abs;
        }
    }

    if max_diag == 0.0 || min_diag == 0.0 {
        return Err(HotellingError::SingularMatrix {
            context: String::from(context),
            pivot: min_diag,
        });
    }

    // Column-oriented back substitution on upper-triangular R[0..p, 0..p]
    for j in (0..p).rev() {
        let diag = r_col[j * m + j];
        if diag.abs() <= 1e-15 * max_diag {
            return Err(HotellingError::SingularMatrix {
                context: String::from(context),
                pivot: diag.abs(),
            });
        }
        let bj = rhs[j] / diag;
        out_beta[j] = bj;
        if j > 0 {
            let col_j = &r_col[j * m..j * m + j];
            axpy_unrolled4(&mut rhs[..j], -bj, col_j);
        }
    }

    Ok((min_diag, max_diag))
}

/// Compute $(X^\top X)^{-1} = R^{-1} R^{-\top}$ directly from the thin Householder
/// QR factor $R \in \mathbb{R}^{p \times p}$ of $X \in \mathbb{R}^{m \times p}$ ($m \ge p$),
/// avoiding formation of $X^\top X$ and preventing condition-number squaring.
pub fn qr_xtx_inv(x: &Matrix) -> Result<Matrix> {
    let m = x.rows();
    let p = x.cols();
    if p == 0 || m < p {
        return Err(HotellingError::InvalidDimension {
            expected: format!("m >= p >= 1 (got cols={p})"),
            actual: format!("{m}x{p}"),
        });
    }
    // Transpose into column-major storage for contiguous SIMD reflections
    let x_slice = x.as_slice();
    let mut r_col = vec![0.0_f64; m * p];
    for i in 0..m {
        let row = &x_slice[i * p..(i + 1) * p];
        for j in 0..p {
            let v = row[j];
            if !v.is_finite() {
                return Err(HotellingError::invalid_param(
                    "x",
                    "design matrix contains non-finite entry",
                ));
            }
            r_col[j * m + i] = v;
        }
    }

    let mut v_buf = vec![0.0_f64; m];
    if !r_col.iter().all(|v| v.is_finite()) {
        return Err(HotellingError::invalid_param(
            "x",
            "design matrix contains non-finite entries",
        ));
    }
    let mut max_diag = 0.0_f64;
    for k in 0..p {
        let len = m - k;
        let norm_sq = sum_sq_unrolled4(&r_col[k * m + k..(k + 1) * m]);
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= f64::MIN_POSITIVE {
            return Err(HotellingError::SingularMatrix {
                context: String::from("linalg::qr_xtx_inv"),
                pivot: 0.0,
            });
        }
        let x0 = r_col[k * m + k];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let u0 = x0 + sign * norm;
        let alpha = -sign * norm;
        let inv_u0 = 1.0 / u0;

        let v = &mut v_buf[..len];
        let v_norm_sq = {
            let col_k = &mut r_col[k * m + k..(k + 1) * m];
            v[0] = 1.0;
            col_k[0] = alpha;
            for i in 1..len {
                let vi = col_k[i] * inv_u0;
                v[i] = vi;
                col_k[i] = 0.0;
            }
            1.0 + sum_sq_unrolled4(&v[1..len])
        };
        let beta = 2.0 / v_norm_sq;
        for j in (k + 1)..p {
            let col_j = &mut r_col[j * m + k..(j + 1) * m];
            let dot = dot_unrolled4(v, col_j);
            axpy_unrolled4(col_j, -beta * dot, v);
        }
        max_diag = max_diag.max(alpha.abs());
    }

    // Invert upper-triangular R[0..p, 0..p] with scale-invariant rank tolerance
    let mut r_inv = vec![0.0; p * p];
    for i in (0..p).rev() {
        let diag = r_col[i * m + i];
        if !diag.is_finite() || diag.abs() <= 1e-13 * max_diag || diag.abs() <= f64::MIN_POSITIVE {
            return Err(HotellingError::SingularMatrix {
                context: String::from("linalg::qr_xtx_inv"),
                pivot: diag.abs(),
            });
        }
        r_inv[i * p + i] = 1.0 / diag;
        for j in (i + 1)..p {
            let mut sum = 0.0_f64;
            for k in (i + 1)..=j {
                sum += r_col[k * m + i] * r_inv[k * p + j];
            }
            r_inv[i * p + j] = -sum / diag;
        }
    }

    // Form (X^T X)^{-1} = R^{-1} (R^{-1})^T
    let mut out = Matrix::zeros(p, p);
    for i in 0..p {
        for j in i..p {
            let sum = dot_unrolled4(
                &r_inv[i * p + j..(i + 1) * p],
                &r_inv[j * p + j..(j + 1) * p],
            );
            out.data[i * p + j] = sum;
            out.data[j * p + i] = sum;
        }
    }
    Ok(out)
}

/// Solve linear least squares $\min_\beta \|X \beta - y\|_2$ on a **column-major**
/// design slice (`x_col[j * m + i] = X_{ij}`) reusing `ws` and writing into `out_beta`.
pub fn solve_qr_ols_col_major_into(
    x_col: &[f64],
    m: usize,
    p: usize,
    y: &[f64],
    ridge_lambda: f64,
    ws: &mut QrWorkspace,
    out_beta: &mut [f64],
) -> Result<()> {
    HotellingError::check_non_negative("ridge_lambda", ridge_lambda)?;
    if p == 0
        || m != y.len()
        || x_col.len() != m.saturating_mul(p)
        || out_beta.len() != p
        || (ridge_lambda == 0.0 && m < p)
    {
        return Err(HotellingError::InvalidDimension {
            expected: format!("column-major {m}x{p}, y len {m}, beta len {p}"),
            actual: format!(
                "x_col len {}, y len {}, beta len {}",
                x_col.len(),
                y.len(),
                out_beta.len()
            ),
        });
    }
    if !x_col.iter().all(|v| v.is_finite()) {
        return Err(HotellingError::invalid_param(
            "x_col",
            "design matrix contains non-finite entries",
        ));
    }
    if !y.iter().all(|v| v.is_finite()) {
        return Err(HotellingError::invalid_param(
            "y",
            "response vector contains non-finite entries",
        ));
    }

    let load_and_solve =
        |lam: f64, ws_ref: &mut QrWorkspace, beta_dst: &mut [f64]| -> Result<(f64, f64)> {
            if lam > 0.0 {
                let m_aug = m + p;
                ws_ref.r_col.resize(m_aug * p, 0.0);
                let sqrt_lam = lam.sqrt();
                for j in 0..p {
                    let dst = &mut ws_ref.r_col[j * m_aug..(j + 1) * m_aug];
                    dst[..m].copy_from_slice(&x_col[j * m..(j + 1) * m]);
                    dst[m..].fill(0.0);
                    dst[m + j] = sqrt_lam;
                }
                ws_ref.rhs_buf.resize(m_aug, 0.0);
                ws_ref.rhs_buf[..m].copy_from_slice(y);
                ws_ref.rhs_buf[m..].fill(0.0);
                householder_qr_col_major_ws(
                    &mut ws_ref.r_col,
                    m_aug,
                    p,
                    &mut ws_ref.rhs_buf,
                    &mut ws_ref.v_buf,
                    beta_dst,
                    "linalg::solve_qr_ols",
                )
            } else {
                ws_ref.r_col.resize(m * p, 0.0);
                ws_ref.r_col.copy_from_slice(x_col);
                ws_ref.rhs_buf.resize(m, 0.0);
                ws_ref.rhs_buf.copy_from_slice(y);
                householder_qr_col_major_ws(
                    &mut ws_ref.r_col,
                    m,
                    p,
                    &mut ws_ref.rhs_buf,
                    &mut ws_ref.v_buf,
                    beta_dst,
                    "linalg::solve_qr_ols",
                )
            }
        };

    if ridge_lambda > 0.0 {
        let _ = load_and_solve(ridge_lambda, ws, out_beta)?;
        return Ok(());
    }

    match load_and_solve(0.0, ws, out_beta) {
        Ok((min_d, max_d)) => {
            if max_d > 0.0 && (min_d / max_d) < 1e-12 {
                let fallback_lam = (1e-12 * max_d).powi(2).max(f64::MIN_POSITIVE);
                let _ = load_and_solve(fallback_lam, ws, out_beta)?;
            }
            Ok(())
        }
        Err(_) => {
            let mut max_col = 1.0_f64;
            for j in 0..p {
                max_col = max_col.max(norm_inf_unrolled4(&x_col[j * m..(j + 1) * m]));
            }
            let fallback_lam = (1e-10 * max_col).powi(2);
            let _ = load_and_solve(fallback_lam, ws, out_beta)?;
            Ok(())
        }
    }
}

/// Solve linear least squares $\min_\beta \|X \beta - y\|_2$ via Householder QR
/// factorization with optional Tikhonov ridge safeguard $\lambda \ge 0$.
pub fn solve_qr_ols(x: &Matrix, y: &[f64], ridge_lambda: f64) -> Result<Vec<f64>> {
    HotellingError::check_non_negative("ridge_lambda", ridge_lambda)?;
    let m = x.rows();
    let p = x.cols();
    if p == 0 || m != y.len() || (ridge_lambda == 0.0 && m < p) {
        return Err(HotellingError::InvalidDimension {
            expected: format!("X rows == y.len() ({}) and rows >= cols ({p})", y.len()),
            actual: format!("X={m}x{p}, y.len()={}", y.len()),
        });
    }
    let x_slice = x.as_slice();
    let mut x_col = vec![0.0_f64; m * p];
    for i in 0..m {
        let row = &x_slice[i * p..(i + 1) * p];
        for j in 0..p {
            x_col[j * m + i] = row[j];
        }
    }
    let mut ws = QrWorkspace::new();
    let mut beta = vec![0.0_f64; p];
    solve_qr_ols_col_major_into(&x_col, m, p, y, ridge_lambda, &mut ws, &mut beta)?;
    Ok(beta)
}

/// Reusable workspace for $O(n)$ Thomas tridiagonal solves.
#[derive(Debug, Default)]
pub struct TridiagonalWorkspace {
    c_prime: Vec<f64>,
    d_prime: Vec<f64>,
}

impl TridiagonalWorkspace {
    /// Allocate an empty tridiagonal solver workspace.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Solve tridiagonal system $T x = d$ in $O(n)$ reusing `ws` and writing into `out`.
pub fn solve_tridiagonal_into(
    t: &TridiagonalMatrix,
    rhs: &[f64],
    ws: &mut TridiagonalWorkspace,
    out: &mut [f64],
) -> Result<()> {
    let n = t.len();
    if n != rhs.len() || n != out.len() {
        return Err(HotellingError::InvalidDimension {
            expected: format!("rhs and out length {n}"),
            actual: format!("rhs len {}, out len {}", rhs.len(), out.len()),
        });
    }
    if !rhs.iter().all(|v| v.is_finite())
        || !t.diag.iter().all(|v| v.is_finite())
        || !t.lower.iter().all(|v| v.is_finite())
        || !t.upper.iter().all(|v| v.is_finite())
    {
        return Err(HotellingError::invalid_param(
            "tridiagonal",
            "matrix or rhs contains non-finite entries",
        ));
    }
    if n == 1 {
        let d0 = t.diag[0];
        if !d0.is_finite() || d0.abs() <= f64::MIN_POSITIVE {
            return Err(HotellingError::SingularMatrix {
                context: String::from("linalg::solve_tridiagonal"),
                pivot: d0.abs(),
            });
        }
        out[0] = rhs[0] / d0;
        return Ok(());
    }

    ws.c_prime.resize(n, 0.0);
    ws.d_prime.resize(n, 0.0);

    let row_scale0 = t.diag[0].abs().max(t.upper[0].abs());
    let mut denom = t.diag[0];
    if !denom.is_finite() || denom.abs() <= 1e-15 * row_scale0 || denom.abs() <= f64::MIN_POSITIVE {
        return Err(HotellingError::SingularMatrix {
            context: String::from("linalg::solve_tridiagonal"),
            pivot: denom.abs(),
        });
    }
    let inv_d0 = 1.0 / denom;
    ws.c_prime[0] = t.upper[0] * inv_d0;
    ws.d_prime[0] = rhs[0] * inv_d0;

    for i in 1..n {
        let li = t.lower[i];
        let row_scale = t.diag[i].abs().max(li.abs()).max(t.upper[i].abs());
        denom = t.diag[i] - li * ws.c_prime[i - 1];
        if !denom.is_finite()
            || denom.abs() <= 1e-15 * row_scale
            || denom.abs() <= f64::MIN_POSITIVE
        {
            return Err(HotellingError::SingularMatrix {
                context: String::from("linalg::solve_tridiagonal"),
                pivot: denom.abs(),
            });
        }
        let inv_d = 1.0 / denom;
        if i + 1 < n {
            ws.c_prime[i] = t.upper[i] * inv_d;
        }
        ws.d_prime[i] = (rhs[i] - li * ws.d_prime[i - 1]) * inv_d;
    }

    out[n - 1] = ws.d_prime[n - 1];
    for i in (0..(n - 1)).rev() {
        out[i] = ws.d_prime[i] - ws.c_prime[i] * out[i + 1];
    }
    Ok(())
}

/// Solve tridiagonal system $T x = d$ in $O(n)$ via the Thomas algorithm.
pub fn solve_tridiagonal(t: &TridiagonalMatrix, rhs: &[f64]) -> Result<Vec<f64>> {
    let mut ws = TridiagonalWorkspace::new();
    let mut x = vec![0.0; t.len()];
    solve_tridiagonal_into(t, rhs, &mut ws, &mut x)?;
    Ok(x)
}

/// Reusable workspace for banded LU Gaussian elimination with partial pivoting.
#[derive(Debug, Default)]
pub struct BandedLuWorkspace {
    row_scale: Vec<f64>,
    b: Vec<f64>,
    u_upper: Vec<f64>,
    win: Vec<f64>,
    row_scales_win: Vec<f64>,
}

impl BandedLuWorkspace {
    /// Allocate an empty banded LU workspace.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Solve an $n \times n$ banded linear system $A x = b$ reusing `ws` and writing into `out`.
pub fn solve_banded_lu_into(
    n: usize,
    kl: usize,
    ku: usize,
    band: &[f64],
    rhs: &[f64],
    ws: &mut BandedLuWorkspace,
    out: &mut [f64],
) -> Result<()> {
    if n == 0 || rhs.len() != n || out.len() != n {
        return Err(HotellingError::InvalidDimension {
            expected: format!("non-empty n ({n}) matching rhs.len() and out.len()"),
            actual: format!("n={n}, rhs.len()={}, out.len()={}", rhs.len(), out.len()),
        });
    }
    let in_stride = kl + ku + 1;
    if band.len() != n * in_stride {
        return Err(HotellingError::InvalidDimension {
            expected: format!("band.len() == {} ({n} * ({kl} + {ku} + 1))", n * in_stride),
            actual: format!("{}", band.len()),
        });
    }

    ws.row_scale.resize(n, 0.0);
    for i in 0..n {
        let row = &band[i * in_stride..(i + 1) * in_stride];
        let mut rmax = 0.0_f64;
        for &v in row {
            if !v.is_finite() {
                return Err(HotellingError::invalid_param(
                    "band",
                    "banded matrix contains non-finite entries",
                ));
            }
            let av = v.abs();
            if av > rmax {
                rmax = av;
            }
        }
        if rmax == 0.0 {
            return Err(HotellingError::SingularMatrix {
                context: String::from("linalg::solve_banded_lu"),
                pivot: 0.0,
            });
        }
        ws.row_scale[i] = rmax;
    }

    ws.b.resize(n, 0.0);
    ws.b.copy_from_slice(rhs);
    for &v in &ws.b {
        if !v.is_finite() {
            return Err(HotellingError::invalid_param(
                "rhs",
                "rhs contains non-finite entries",
            ));
        }
    }

    let active_w = kl + ku + 1;
    ws.u_upper.resize(n * active_w, 0.0);
    ws.win.resize((kl + 1) * active_w, 0.0);
    ws.win.fill(0.0);

    let init_rows = (kl + 1).min(n);
    for i in 0..init_rows {
        let j_end = (i + ku + 1).min(n);
        for j in 0..j_end {
            if j + kl >= i {
                ws.win[i * active_w + j] = band[i * in_stride + (j + kl - i)];
            }
        }
    }

    ws.row_scales_win.resize(init_rows, 0.0);
    ws.row_scales_win
        .copy_from_slice(&ws.row_scale[..init_rows]);

    for k in 0..n {
        let rows_avail = (kl + 1).min(n - k);
        let mut piv_rel = 0usize;
        let mut best_scaled = -1.0_f64;
        for r in 0..rows_avail {
            let val = ws.win[r * active_w].abs();
            let sc = if ws.row_scales_win[r] > 0.0 {
                val / ws.row_scales_win[r]
            } else {
                val
            };
            if sc > best_scaled {
                best_scaled = sc;
                piv_rel = r;
            }
        }

        let piv_abs = ws.win[piv_rel * active_w].abs();
        if !piv_abs.is_finite()
            || !best_scaled.is_finite()
            || best_scaled <= 1e-15
            || piv_abs <= f64::MIN_POSITIVE
        {
            return Err(HotellingError::SingularMatrix {
                context: String::from("linalg::solve_banded_lu"),
                pivot: piv_abs,
            });
        }

        if piv_rel != 0 {
            let p_base = piv_rel * active_w;
            for c in 0..active_w {
                ws.win.swap(c, p_base + c);
            }
            ws.b.swap(k, k + piv_rel);
            ws.row_scales_win.swap(0, piv_rel);
        }

        let piv_val = ws.win[0];
        let cols_avail = active_w.min(n - k);
        ws.u_upper[k * active_w..k * active_w + cols_avail].copy_from_slice(&ws.win[..cols_avail]);

        if rows_avail > 1 {
            let inv_piv = 1.0 / piv_val;
            let (piv_slice, rest_win) = ws.win.split_at_mut(active_w);
            let piv_tail = &piv_slice[1..cols_avail];
            let bk = ws.b[k];
            for r in 1..rows_avail {
                let row_r = &mut rest_win[(r - 1) * active_w..r * active_w];
                let mult = row_r[0] * inv_piv;
                if mult != 0.0 {
                    for c in 0..(cols_avail - 1) {
                        row_r[1 + c] -= mult * piv_tail[c];
                    }
                    ws.b[k + r] -= mult * bk;
                }
            }
        }

        if k + 1 < n {
            for r in 0..(rows_avail - 1) {
                let src_start = (r + 1) * active_w + 1;
                let src_end = (r + 2) * active_w;
                let dst_start = r * active_w;
                ws.win.copy_within(src_start..src_end, dst_start);
                ws.win[dst_start + active_w - 1] = 0.0;
                ws.row_scales_win[r] = ws.row_scales_win[r + 1];
            }
            let new_row = k + kl + 1;
            if new_row < n {
                let slot = kl;
                let dst_base = slot * active_w;
                ws.win[dst_base..dst_base + active_w].fill(0.0);
                let j_start = k + 1;
                let j_end = (new_row + ku + 1).min(n);
                let src_base = new_row * in_stride;
                for j in j_start..j_end {
                    let c_in = j + kl - new_row;
                    let c_win = j - j_start;
                    if c_in < in_stride && c_win < active_w {
                        ws.win[dst_base + c_win] = band[src_base + c_in];
                    }
                }
                ws.row_scales_win[slot] = ws.row_scale[new_row];
            }
        }
    }

    for k in (0..n).rev() {
        let cols_avail = active_w.min(n - k);
        let u_row = &ws.u_upper[k * active_w + 1..k * active_w + cols_avail];
        let x_tail = &out[k + 1..k + cols_avail];
        let sum = ws.b[k] - dot_unrolled4(u_row, x_tail);
        out[k] = sum / ws.u_upper[k * active_w];
    }

    Ok(())
}

/// Solve an $n \times n$ banded linear system $A x = b$ with lower bandwidth `kl`
/// and upper bandwidth `ku` (where $A_{ij} = 0$ for $i - j > kl$ or $j - i > ku$)
/// in $O(n \cdot kl \cdot (kl + ku))$ time using banded Gaussian elimination with
/// partial pivoting (LAPACK `dgbtrf`/`dgbtrs` layout).
///
/// `band` stores entry $A_{ij}$ at `band[i * stride + (j + kl - i)]` where
/// `stride = kl + ku + 1` (so column offset $c = j - i + kl \in [0, kl + ku]$).
pub fn solve_banded_lu(
    n: usize,
    kl: usize,
    ku: usize,
    band: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>> {
    let mut ws = BandedLuWorkspace::new();
    let mut x = vec![0.0_f64; n];
    solve_banded_lu_into(n, kl, ku, band, rhs, &mut ws, &mut x)?;
    Ok(x)
}

/// Solve tridiagonal Linear Complementarity Problem $A v \ge r$, $v \ge g$,
/// $(Av - r)^\top (v - g) = 0$ via Projected Successive Over-Relaxation (PSOR).
///
/// Updates `v` in place and returns the number of sweeps performed.
pub fn solve_tridiagonal_psor(
    a: &TridiagonalMatrix,
    rhs: &[f64],
    payoff: &[f64],
    v: &mut [f64],
    config: &PsorConfig,
) -> Result<usize> {
    let n = a.len();
    if rhs.len() != n || payoff.len() != n || v.len() != n {
        return Err(HotellingError::InvalidDimension {
            expected: format!("all vectors of length {n}"),
            actual: format!("rhs={}, payoff={}, v={}", rhs.len(), payoff.len(), v.len()),
        });
    }
    if !config.omega.is_finite() || config.omega <= 0.0 || config.omega >= 2.0 {
        return Err(HotellingError::invalid_param(
            "config.omega",
            format!("must lie in (0, 2), got {}", config.omega),
        ));
    }
    HotellingError::check_positive("config.tol", config.tol)?;

    for i in 0..n {
        if a.diag[i].abs() <= 1e-15 || !a.diag[i].is_finite() {
            return Err(HotellingError::SingularMatrix {
                context: String::from("linalg::solve_tridiagonal_psor"),
                pivot: a.diag[i].abs(),
            });
        }
        if (i > 0 && !a.lower[i].is_finite())
            || (i + 1 < n && !a.upper[i].is_finite())
            || !rhs[i].is_finite()
            || !payoff[i].is_finite()
            || !v[i].is_finite()
        {
            return Err(HotellingError::invalid_param(
                "psor_inputs",
                format!("non-finite entry at index {i}"),
            ));
        }
        if v[i] < payoff[i] {
            v[i] = payoff[i];
        }
    }

    let omega = config.omega;
    let one_minus_omega = 1.0 - omega;

    let mut max_diff = f64::INFINITY;
    for iter in 1..=config.max_iter {
        max_diff = 0.0;
        for i in 0..n {
            let mut sum = rhs[i];
            if i > 0 {
                sum -= a.lower[i] * v[i - 1];
            }
            if i + 1 < n {
                sum -= a.upper[i] * v[i + 1];
            }
            let gs = sum / a.diag[i];
            let updated = (one_minus_omega * v[i] + omega * gs).max(payoff[i]);
            if !updated.is_finite() {
                return Err(HotellingError::DomainError {
                    message: format!("PSOR diverged to non-finite value at iter {iter}, node {i}"),
                });
            }
            let diff = (updated - v[i]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            v[i] = updated;
        }
        if max_diff <= config.tol {
            return Ok(iter);
        }
    }

    Err(HotellingError::ConvergenceFailure {
        algorithm: String::from("psor"),
        iterations: config.max_iter,
        residual: max_diff,
    })
}

/// Reusable workspace for $O(n)$ Brennan-Schwartz direct tridiagonal LCP elimination.
#[derive(Debug, Default)]
pub struct BrennanSchwartzWorkspace {
    d_mod: Vec<f64>,
    r_mod: Vec<f64>,
}

impl BrennanSchwartzWorkspace {
    /// Allocate an empty Brennan-Schwartz workspace.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Pre-factored $O(n)$ Brennan-Schwartz elimination operator for a constant
/// tridiagonal matrix $A$, amortizing forward LU factorization and validation
/// across all time steps of a parabolic PDE solve.
#[derive(Debug, Clone, PartialEq)]
pub struct BrennanSchwartzFactor {
    n: usize,
    side: ExerciseRegionSide,
    m_fac: Vec<f64>,
    inv_d_mod: Vec<f64>,
    off_back: Vec<f64>,
    r_mod: Vec<f64>,
}

impl BrennanSchwartzFactor {
    /// Validate and pre-factor tridiagonal matrix `a` for the given exercise side.
    pub fn new(a: &TridiagonalMatrix, side: ExerciseRegionSide) -> Result<Self> {
        let n = a.len();
        for i in 0..n {
            if (i > 0 && !a.lower[i].is_finite())
                || (i + 1 < n && !a.upper[i].is_finite())
                || !a.diag[i].is_finite()
            {
                return Err(HotellingError::invalid_param(
                    "brennan_schwartz_inputs",
                    format!("non-finite matrix entry at index {i}"),
                ));
            }
        }
        let mut m_fac = vec![0.0_f64; n];
        let mut inv_d_mod = vec![0.0_f64; n];
        let mut off_back = vec![0.0_f64; n];
        let d_prev;

        if n == 1 {
            let d0 = a.diag[0];
            if d0.abs() <= 1e-15 || !d0.is_finite() {
                return Err(HotellingError::SingularMatrix {
                    context: String::from("linalg::BrennanSchwartzFactor::new"),
                    pivot: d0.abs(),
                });
            }
            inv_d_mod[0] = 1.0 / d0;
            return Ok(Self {
                n,
                side,
                m_fac,
                inv_d_mod,
                off_back,
                r_mod: vec![0.0_f64; 1],
            });
        }

        match side {
            ExerciseRegionSide::UpperTail => {
                d_prev = a.diag[0];
                if d_prev.abs() <= 1e-15 || !d_prev.is_finite() {
                    return Err(HotellingError::SingularMatrix {
                        context: String::from("linalg::BrennanSchwartzFactor::new"),
                        pivot: d_prev.abs(),
                    });
                }
                inv_d_mod[0] = 1.0 / d_prev;
                for i in 1..n {
                    let m = a.lower[i] * inv_d_mod[i - 1];
                    let dm = a.diag[i] - m * a.upper[i - 1];
                    if dm.abs() <= 1e-15 || !dm.is_finite() {
                        return Err(HotellingError::SingularMatrix {
                            context: String::from("linalg::BrennanSchwartzFactor::new"),
                            pivot: dm.abs(),
                        });
                    }
                    m_fac[i] = m;
                    inv_d_mod[i] = 1.0 / dm;
                    off_back[i - 1] = a.upper[i - 1];
                }
            }
            ExerciseRegionSide::LowerTail => {
                d_prev = a.diag[n - 1];
                if d_prev.abs() <= 1e-15 || !d_prev.is_finite() {
                    return Err(HotellingError::SingularMatrix {
                        context: String::from("linalg::BrennanSchwartzFactor::new"),
                        pivot: d_prev.abs(),
                    });
                }
                inv_d_mod[n - 1] = 1.0 / d_prev;
                for i in (0..(n - 1)).rev() {
                    let m = a.upper[i] * inv_d_mod[i + 1];
                    let dm = a.diag[i] - m * a.lower[i + 1];
                    if dm.abs() <= 1e-15 || !dm.is_finite() {
                        return Err(HotellingError::SingularMatrix {
                            context: String::from("linalg::BrennanSchwartzFactor::new"),
                            pivot: dm.abs(),
                        });
                    }
                    m_fac[i] = m;
                    inv_d_mod[i] = 1.0 / dm;
                    off_back[i + 1] = a.lower[i + 1];
                }
            }
        }

        Ok(Self {
            n,
            side,
            m_fac,
            inv_d_mod,
            off_back,
            r_mod: vec![0.0_f64; n],
        })
    }

    /// Solve the pre-factored single-connected tridiagonal LCP into `out` with zero
    /// heap allocations and zero redundant matrix factorization.
    pub fn solve_into(&mut self, rhs: &[f64], payoff: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.n;
        if rhs.len() != n || payoff.len() != n || out.len() != n {
            return Err(HotellingError::InvalidDimension {
                expected: format!("rhs, payoff, and out of length {n}"),
                actual: format!(
                    "rhs={}, payoff={}, out={}",
                    rhs.len(),
                    payoff.len(),
                    out.len()
                ),
            });
        }
        if n == 1 {
            let r0 = rhs[0];
            let p0 = payoff[0];
            if !r0.is_finite() || !p0.is_finite() {
                return Err(HotellingError::invalid_param(
                    "brennan_schwartz_inputs",
                    "non-finite entry at index 0",
                ));
            }
            out[0] = (r0 * self.inv_d_mod[0]).max(p0);
            return Ok(());
        }

        let m_fac = &self.m_fac;
        let inv_d = &self.inv_d_mod;
        let off_back = &self.off_back;
        let r_mod = &mut self.r_mod;

        match self.side {
            ExerciseRegionSide::UpperTail => {
                r_mod[0] = rhs[0];
                let mut prev = rhs[0];
                for i in 1..n {
                    let rm = rhs[i] - m_fac[i] * prev;
                    r_mod[i] = rm;
                    prev = rm;
                }
                let mut v_next = (r_mod[n - 1] * inv_d[n - 1]).max(payoff[n - 1]);
                out[n - 1] = v_next;
                for i in (0..(n - 1)).rev() {
                    let cand = (r_mod[i] - off_back[i] * v_next) * inv_d[i];
                    let vi = cand.max(payoff[i]);
                    out[i] = vi;
                    v_next = vi;
                }
            }
            ExerciseRegionSide::LowerTail => {
                r_mod[n - 1] = rhs[n - 1];
                let mut prev = rhs[n - 1];
                for i in (0..(n - 1)).rev() {
                    let rm = rhs[i] - m_fac[i] * prev;
                    r_mod[i] = rm;
                    prev = rm;
                }
                let mut v_prev = (r_mod[0] * inv_d[0]).max(payoff[0]);
                out[0] = v_prev;
                for i in 1..n {
                    let cand = (r_mod[i] - off_back[i] * v_prev) * inv_d[i];
                    let vi = cand.max(payoff[i]);
                    out[i] = vi;
                    v_prev = vi;
                }
            }
        }
        if !out.iter().all(|v| v.is_finite()) {
            return Err(HotellingError::invalid_param(
                "brennan_schwartz_inputs",
                "non-finite output encountered in pre-factored LCP solve",
            ));
        }
        Ok(())
    }
}

/// Solve single-connected tridiagonal LCP in exact $O(n)$ reusing `ws` and writing into `out`.
pub fn solve_brennan_schwartz_into(
    a: &TridiagonalMatrix,
    rhs: &[f64],
    payoff: &[f64],
    side: ExerciseRegionSide,
    ws: &mut BrennanSchwartzWorkspace,
    out: &mut [f64],
) -> Result<()> {
    let n = a.len();
    if rhs.len() != n || payoff.len() != n || out.len() != n {
        return Err(HotellingError::InvalidDimension {
            expected: format!("rhs, payoff, and out of length {n}"),
            actual: format!(
                "rhs={}, payoff={}, out={}",
                rhs.len(),
                payoff.len(),
                out.len()
            ),
        });
    }
    for i in 0..n {
        if (i > 0 && !a.lower[i].is_finite())
            || (i + 1 < n && !a.upper[i].is_finite())
            || !a.diag[i].is_finite()
            || !rhs[i].is_finite()
            || !payoff[i].is_finite()
        {
            return Err(HotellingError::invalid_param(
                "brennan_schwartz_inputs",
                format!("non-finite entry at index {i}"),
            ));
        }
    }
    if n == 1 {
        let d0 = a.diag[0];
        if d0.abs() <= 1e-15 || !d0.is_finite() {
            return Err(HotellingError::SingularMatrix {
                context: String::from("linalg::solve_brennan_schwartz"),
                pivot: d0.abs(),
            });
        }
        out[0] = (rhs[0] / d0).max(payoff[0]);
        return Ok(());
    }

    ws.d_mod.resize(n, 0.0);
    ws.r_mod.resize(n, 0.0);

    match side {
        ExerciseRegionSide::UpperTail => {
            ws.d_mod[0] = a.diag[0];
            ws.r_mod[0] = rhs[0];
            if ws.d_mod[0].abs() <= 1e-15 || !ws.d_mod[0].is_finite() {
                return Err(HotellingError::SingularMatrix {
                    context: String::from("linalg::solve_brennan_schwartz"),
                    pivot: ws.d_mod[0].abs(),
                });
            }
            for i in 1..n {
                let m = a.lower[i] / ws.d_mod[i - 1];
                let dm = a.diag[i] - m * a.upper[i - 1];
                if dm.abs() <= 1e-15 || !dm.is_finite() {
                    return Err(HotellingError::SingularMatrix {
                        context: String::from("linalg::solve_brennan_schwartz"),
                        pivot: dm.abs(),
                    });
                }
                ws.d_mod[i] = dm;
                ws.r_mod[i] = rhs[i] - m * ws.r_mod[i - 1];
            }
            out[n - 1] = (ws.r_mod[n - 1] / ws.d_mod[n - 1]).max(payoff[n - 1]);
            for i in (0..(n - 1)).rev() {
                let cand = (ws.r_mod[i] - a.upper[i] * out[i + 1]) / ws.d_mod[i];
                out[i] = cand.max(payoff[i]);
            }
        }
        ExerciseRegionSide::LowerTail => {
            ws.d_mod[n - 1] = a.diag[n - 1];
            ws.r_mod[n - 1] = rhs[n - 1];
            if ws.d_mod[n - 1].abs() <= 1e-15 || !ws.d_mod[n - 1].is_finite() {
                return Err(HotellingError::SingularMatrix {
                    context: String::from("linalg::solve_brennan_schwartz"),
                    pivot: ws.d_mod[n - 1].abs(),
                });
            }
            for i in (0..(n - 1)).rev() {
                let m = a.upper[i] / ws.d_mod[i + 1];
                let dm = a.diag[i] - m * a.lower[i + 1];
                if dm.abs() <= 1e-15 || !dm.is_finite() {
                    return Err(HotellingError::SingularMatrix {
                        context: String::from("linalg::solve_brennan_schwartz"),
                        pivot: dm.abs(),
                    });
                }
                ws.d_mod[i] = dm;
                ws.r_mod[i] = rhs[i] - m * ws.r_mod[i + 1];
            }
            out[0] = (ws.r_mod[0] / ws.d_mod[0]).max(payoff[0]);
            for i in 1..n {
                let cand = (ws.r_mod[i] - a.lower[i] * out[i - 1]) / ws.d_mod[i];
                out[i] = cand.max(payoff[i]);
            }
        }
    }
    Ok(())
}

/// Solve single-connected tridiagonal LCP in exact $O(n)$ via the
/// Brennan-Schwartz (1977) direct elimination algorithm.
pub fn solve_brennan_schwartz(
    a: &TridiagonalMatrix,
    rhs: &[f64],
    payoff: &[f64],
    side: ExerciseRegionSide,
) -> Result<Vec<f64>> {
    let mut ws = BrennanSchwartzWorkspace::new();
    let mut v = vec![0.0; a.len()];
    solve_brennan_schwartz_into(a, rhs, payoff, side, &mut ws, &mut v)?;
    Ok(v)
}

/// Compute a central finite-difference Jacobian matrix $J_{ij} \approx \partial F_i / \partial x_j$.
pub fn finite_diff_jacobian<F>(x: &[f64], fd_eps: f64, residual_fn: &F) -> Result<Matrix>
where
    F: Fn(&[f64]) -> Result<Vec<f64>>,
{
    let n = x.len();
    if n == 0 {
        return Err(HotellingError::invalid_param("x", "must be non-empty"));
    }
    let mut jac = Matrix::zeros(n, n);
    let mut xp = x.to_vec();
    let mut xm = x.to_vec();
    for j in 0..n {
        let h = fd_eps * (1.0 + x[j].abs());
        xp[j] = x[j] + h;
        xm[j] = x[j] - h;
        let fp = residual_fn(&xp)?;
        let fm = residual_fn(&xm)?;
        if fp.len() != n || fm.len() != n {
            return Err(HotellingError::InvalidDimension {
                expected: format!("residual length {n}"),
                actual: format!("fp={}, fm={}", fp.len(), fm.len()),
            });
        }
        let inv_2h = 0.5 / h;
        for i in 0..n {
            jac.data[i * n + j] = (fp[i] - fm[i]) * inv_2h;
        }
        xp[j] = x[j];
        xm[j] = x[j];
    }
    Ok(jac)
}

/// Solve nonlinear system $F(x) = 0$ via damped Newton-Raphson with analytic or
/// user-provided Jacobian and Armijo backtracking line search.
pub fn newton_system<F, J>(
    initial: &[f64],
    residual_fn: F,
    jacobian_fn: J,
    config: &NewtonConfig,
) -> Result<NewtonResult>
where
    F: Fn(&[f64]) -> Result<Vec<f64>>,
    J: Fn(&[f64]) -> Result<Matrix>,
{
    if initial.is_empty() {
        return Err(HotellingError::invalid_param(
            "initial",
            "must be non-empty",
        ));
    }
    HotellingError::check_positive("config.tol_f", config.tol_f)?;
    HotellingError::check_positive("config.tol_x", config.tol_x)?;

    let n = initial.len();
    let mut x = initial.to_vec();
    let mut f = residual_fn(&x)?;
    if f.len() != n {
        return Err(HotellingError::InvalidDimension {
            expected: format!("residual length {n}"),
            actual: format!("{}", f.len()),
        });
    }
    if !f.iter().all(|v| v.is_finite()) {
        return Err(HotellingError::DomainError {
            message: String::from("non-finite initial residual in newton_system"),
        });
    }

    let mut res_norm = norm_inf_unrolled4(&f);
    if res_norm <= config.tol_f {
        return Ok(NewtonResult {
            x,
            residual: f,
            residual_norm: res_norm,
            iterations: 0,
        });
    }

    let mut lu_ws = LuWorkspace::new();
    let mut neg_f = vec![0.0; n];
    let mut dx = vec![0.0; n];
    let mut x_next = vec![0.0; n];

    for iter in 1..=config.max_iter {
        let jac = jacobian_fn(&x)?;
        for i in 0..n {
            neg_f[i] = -f[i];
        }
        solve_lu_into(&jac, &neg_f, &mut lu_ws, &mut dx)?;

        let merit0 = 0.5 * sum_sq_unrolled4(&f);
        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut f_next = Vec::new();
        let mut res_next = f64::INFINITY;

        for _ in 0..=config.max_backtrack {
            for i in 0..n {
                x_next[i] = x[i] + step * dx[i];
            }
            if let Ok(cand_f) = residual_fn(&x_next) {
                if cand_f.len() == n && cand_f.iter().all(|v| v.is_finite()) {
                    let merit1 = 0.5 * sum_sq_unrolled4(&cand_f);
                    let cand_inf = norm_inf_unrolled4(&cand_f);
                    if merit1 <= (1.0 - 1e-4 * step) * merit0 || cand_inf < res_norm {
                        res_next = cand_inf;
                        f_next = cand_f;
                        accepted = true;
                        break;
                    }
                }
            }
            step *= 0.5;
        }

        if !accepted {
            return Err(HotellingError::ConvergenceFailure {
                algorithm: String::from("newton_system"),
                iterations: iter,
                residual: res_norm,
            });
        }

        let step_norm = step * norm_inf_unrolled4(&dx);
        x.copy_from_slice(&x_next);
        f = f_next;
        res_norm = res_next;

        if res_norm <= config.tol_f || (step_norm <= config.tol_x && res_norm <= 1e2 * config.tol_f)
        {
            return Ok(NewtonResult {
                x,
                residual: f,
                residual_norm: res_norm,
                iterations: iter,
            });
        }
    }

    Err(HotellingError::ConvergenceFailure {
        algorithm: String::from("newton_system"),
        iterations: config.max_iter,
        residual: res_norm,
    })
}

/// Minimize a smooth objective $f(x)$ via BFGS quasi-Newton with backtracking
/// Armijo line search and central-difference gradients.
pub fn bfgs_minimize<F>(
    initial: &[f64],
    objective: F,
    config: &OptimizerConfig,
) -> Result<OptimizationResult>
where
    F: Fn(&[f64]) -> Result<f64>,
{
    if initial.is_empty() {
        return Err(HotellingError::invalid_param(
            "initial",
            "must be non-empty",
        ));
    }
    HotellingError::check_positive("config.tol", config.tol)?;
    HotellingError::check_positive("config.grad_eps", config.grad_eps)?;

    let n = initial.len();
    let mut evals = 0usize;

    let mut eval_f = |x: &[f64]| -> Result<f64> {
        evals += 1;
        let v = objective(x)?;
        if !v.is_finite() {
            return Err(HotellingError::DomainError {
                message: format!("non-finite objective value {v}"),
            });
        }
        Ok(v)
    };

    let mut xp_buf = vec![0.0; n];
    let mut xm_buf = vec![0.0; n];
    let compute_grad_into = |x: &[f64],
                             out_g: &mut [f64],
                             xp: &mut [f64],
                             xm: &mut [f64],
                             eval_counter: &mut usize|
     -> Result<()> {
        xp.copy_from_slice(x);
        xm.copy_from_slice(x);
        for i in 0..n {
            let h = config.grad_eps * (1.0 + x[i].abs());
            xp[i] = x[i] + h;
            xm[i] = x[i] - h;
            *eval_counter += 2;
            let fp = objective(xp)?;
            let fm = objective(xm)?;
            if !fp.is_finite() || !fm.is_finite() {
                return Err(HotellingError::DomainError {
                    message: String::from("non-finite objective during finite-difference gradient"),
                });
            }
            out_g[i] = (fp - fm) / (2.0 * h);
            xp[i] = x[i];
            xm[i] = x[i];
        }
        Ok(())
    };

    let mut x = initial.to_vec();
    let mut fx = eval_f(&x)?;
    let mut g = vec![0.0; n];
    compute_grad_into(&x, &mut g, &mut xp_buf, &mut xm_buf, &mut evals)?;
    let mut h_inv = Matrix::identity(n);

    let mut g_norm = norm_inf_unrolled4(&g);
    if g_norm <= config.tol {
        return Ok(OptimizationResult {
            x,
            value: fx,
            grad_norm: g_norm,
            iterations: 0,
            evaluations: evals,
        });
    }

    let mut hg = vec![0.0; n];
    let mut p = vec![0.0; n];
    let mut x_next = vec![0.0; n];
    let mut g_next = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut hy = vec![0.0; n];

    let mut completed_iters = 0usize;
    for iter in 1..=config.max_iter {
        completed_iters = iter;
        let mut used_steepest = false;
        h_inv.matvec_into(&g, &mut hg)?;
        for i in 0..n {
            p[i] = -hg[i];
        }
        let mut dir_deriv = dot_unrolled4(&g, &p);

        // Reset inverse Hessian to identity if not a descent direction
        if dir_deriv >= 0.0 || !dir_deriv.is_finite() {
            h_inv.data.fill(0.0);
            for i in 0..n {
                h_inv.data[i * n + i] = 1.0;
                p[i] = -g[i];
            }
            dir_deriv = dot_unrolled4(&g, &p);
            used_steepest = true;
        }

        // Backtracking Armijo line search (with single steepest-descent reset retry)
        let c1 = 1e-4;
        let mut f_next = fx;
        let mut found = false;

        for attempt in 0..2 {
            let mut alpha = 1.0_f64;
            for _ in 0..35 {
                for i in 0..n {
                    x_next[i] = x[i] + alpha * p[i];
                }
                evals += 1;
                if let Ok(cand) = objective(&x_next) {
                    if cand.is_finite() && cand <= fx + c1 * alpha * dir_deriv {
                        f_next = cand;
                        found = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if found || used_steepest || attempt == 1 {
                break;
            }
            // Quasi-Newton step stalled: reset inverse Hessian to identity and retry steepest descent
            h_inv.data.fill(0.0);
            for i in 0..n {
                h_inv.data[i * n + i] = 1.0;
                p[i] = -g[i];
            }
            dir_deriv = dot_unrolled4(&g, &p);
            used_steepest = true;
            if dir_deriv >= 0.0 || !dir_deriv.is_finite() {
                break;
            }
        }

        if !found {
            break;
        }

        compute_grad_into(&x_next, &mut g_next, &mut xp_buf, &mut xm_buf, &mut evals)?;
        for i in 0..n {
            s[i] = x_next[i] - x[i];
            y[i] = g_next[i] - g[i];
        }
        let sy = dot_unrolled4(&s, &y);
        let s_norm = sum_sq_unrolled4(&s).sqrt();
        let y_norm = sum_sq_unrolled4(&y).sqrt();

        if sy > 1e-14 * s_norm * y_norm {
            let rho = 1.0 / sy;
            h_inv.matvec_into(&y, &mut hy)?;
            let yhy = dot_unrolled4(&y, &hy);
            let coef = rho * (1.0 + rho * yhy);
            for i in 0..n {
                let row = &mut h_inv.data[i * n..(i + 1) * n];
                let si = s[i];
                let hyi = hy[i];
                let c_si = coef * si;
                let r_hyi = rho * hyi;
                let r_si = rho * si;
                for j in 0..n {
                    row[j] += c_si * s[j] - (r_hyi * s[j] + r_si * hy[j]);
                }
            }
        }

        x.copy_from_slice(&x_next);
        fx = f_next;
        g.copy_from_slice(&g_next);
        g_norm = norm_inf_unrolled4(&g);

        if g_norm <= config.tol || s_norm <= 1e-14 * (1.0 + norm_inf_unrolled4(&x)) {
            return Ok(OptimizationResult {
                x,
                value: fx,
                grad_norm: g_norm,
                iterations: iter,
                evaluations: evals,
            });
        }
    }

    Ok(OptimizationResult {
        x,
        value: fx,
        grad_norm: g_norm,
        iterations: completed_iters,
        evaluations: evals,
    })
}

/// Minimize an objective $f(x)$ via derivative-free Nelder-Mead simplex search.
pub fn nelder_mead_minimize<F>(
    initial: &[f64],
    initial_step: &[f64],
    objective: F,
    config: &OptimizerConfig,
) -> Result<OptimizationResult>
where
    F: Fn(&[f64]) -> Result<f64>,
{
    let n = initial.len();
    if n == 0 || n != initial_step.len() {
        return Err(HotellingError::InvalidDimension {
            expected: format!("non-empty initial and step of equal length ({n})"),
            actual: format!("initial={n}, step={}", initial_step.len()),
        });
    }
    HotellingError::check_positive("config.tol", config.tol)?;

    let mut evals = 0usize;
    let mut eval_safe = |pt: &[f64]| -> f64 {
        evals += 1;
        match objective(pt) {
            Ok(v) if v.is_finite() => v,
            _ => 1e300,
        }
    };

    // Flat contiguous simplex storage: vertex k sits at simplex[k*n..(k+1)*n]
    let mut simplex = vec![0.0_f64; (n + 1) * n];
    let mut f_vals = vec![0.0_f64; n + 1];
    let mut order: Vec<usize> = (0..=n).collect();

    simplex[..n].copy_from_slice(initial);
    f_vals[0] = eval_safe(initial);
    for i in 0..n {
        let base = (i + 1) * n;
        simplex[base..base + n].copy_from_slice(initial);
        let step = if initial_step[i].abs() > 0.0 {
            initial_step[i]
        } else {
            0.05 * (1.0 + simplex[base + i].abs())
        };
        simplex[base + i] += step;
        f_vals[i + 1] = eval_safe(&simplex[base..base + n]);
    }

    let alpha = 1.0_f64;
    let gamma = 2.0_f64;
    let rho = 0.5_f64;
    let sigma = 0.5_f64;

    let mut centroid = vec![0.0; n];
    let mut trial = vec![0.0; n];
    let mut alt_pt = vec![0.0; n];
    let mut completed = 0usize;

    for iter in 1..=config.max_iter {
        completed = iter;
        order.sort_by(|&a, &b| f_vals[a].total_cmp(&f_vals[b]));

        let best_idx = order[0];
        let sec_worst_idx = order[n - 1];
        let worst_idx = order[n];
        let f_best = f_vals[best_idx];
        let f_worst = f_vals[worst_idx];
        let f_spread = (f_worst - f_best).abs();

        let best_base = best_idx * n;
        let mut x_diam = 0.0_f64;
        for &vk in order.iter().skip(1) {
            let v_base = vk * n;
            for j in 0..n {
                let d = (simplex[v_base + j] - simplex[best_base + j]).abs();
                if d > x_diam {
                    x_diam = d;
                }
            }
        }

        if f_spread <= config.tol && x_diam <= config.tol.sqrt() {
            return Ok(OptimizationResult {
                x: simplex[best_base..best_base + n].to_vec(),
                value: f_best,
                grad_norm: f_spread,
                iterations: iter,
                evaluations: evals,
            });
        }

        centroid.fill(0.0);
        for &vk in order.iter().take(n) {
            let v_base = vk * n;
            for j in 0..n {
                centroid[j] += simplex[v_base + j];
            }
        }
        let inv_n = 1.0 / (n as f64);
        for c in &mut centroid {
            *c *= inv_n;
        }

        let worst_base = worst_idx * n;
        for j in 0..n {
            trial[j] = centroid[j] + alpha * (centroid[j] - simplex[worst_base + j]);
        }
        let f_ref = eval_safe(&trial);

        if f_ref < f_best {
            for j in 0..n {
                alt_pt[j] = centroid[j] + gamma * (trial[j] - centroid[j]);
            }
            let f_exp = eval_safe(&alt_pt);
            if f_exp < f_ref {
                simplex[worst_base..worst_base + n].copy_from_slice(&alt_pt);
                f_vals[worst_idx] = f_exp;
            } else {
                simplex[worst_base..worst_base + n].copy_from_slice(&trial);
                f_vals[worst_idx] = f_ref;
            }
        } else if f_ref < f_vals[sec_worst_idx] {
            simplex[worst_base..worst_base + n].copy_from_slice(&trial);
            f_vals[worst_idx] = f_ref;
        } else {
            if f_ref < f_worst {
                for j in 0..n {
                    alt_pt[j] = centroid[j] + rho * (trial[j] - centroid[j]);
                }
                let f_con = eval_safe(&alt_pt);
                if f_con <= f_ref {
                    simplex[worst_base..worst_base + n].copy_from_slice(&alt_pt);
                    f_vals[worst_idx] = f_con;
                    continue;
                }
            } else {
                for j in 0..n {
                    alt_pt[j] = centroid[j] + rho * (simplex[worst_base + j] - centroid[j]);
                }
                let f_con = eval_safe(&alt_pt);
                if f_con < f_worst {
                    simplex[worst_base..worst_base + n].copy_from_slice(&alt_pt);
                    f_vals[worst_idx] = f_con;
                    continue;
                }
            }

            // Shrink toward best vertex in-place
            for &vk in order.iter().skip(1) {
                let v_base = vk * n;
                for j in 0..n {
                    let b_j = simplex[best_base + j];
                    simplex[v_base + j] = b_j + sigma * (simplex[v_base + j] - b_j);
                }
                f_vals[vk] = eval_safe(&simplex[v_base..v_base + n]);
            }
        }
    }

    order.sort_by(|&a, &b| f_vals[a].total_cmp(&f_vals[b]));
    let best_idx = order[0];
    let worst_idx = order[n];
    let best_base = best_idx * n;
    let spread = (f_vals[worst_idx] - f_vals[best_idx]).abs();
    Ok(OptimizationResult {
        x: simplex[best_base..best_base + n].to_vec(),
        value: f_vals[best_idx],
        grad_norm: spread,
        iterations: completed,
        evaluations: evals,
    })
}

/// Symmetric eigendecomposition via cyclic Jacobi rotations to machine precision.
pub fn jacobi_eigen_symmetric(a: &Matrix, tol: f64, max_sweeps: usize) -> Result<SymmetricEigen> {
    let n = a.rows();
    if n == 0 || n != a.cols() {
        return Err(HotellingError::InvalidDimension {
            expected: String::from("non-empty square symmetric matrix"),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    HotellingError::check_positive("tol", tol)?;
    if max_sweeps == 0 {
        return Err(HotellingError::invalid_param("max_sweeps", "must be >= 1"));
    }
    for i in 0..n {
        for j in 0..n {
            let a_ij = a.data[i * n + j];
            if !a_ij.is_finite() {
                return Err(HotellingError::invalid_param(
                    "a",
                    format!("jacobi_eigen_symmetric received non-finite entry at ({i},{j})"),
                ));
            }
            if j > i {
                let a_ji = a.data[j * n + i];
                let scale = 1.0 + a_ij.abs().max(a_ji.abs());
                if (a_ij - a_ji).abs() > 1e-10 * scale {
                    return Err(HotellingError::invalid_param(
                        "a",
                        format!(
                            "jacobi_eigen_symmetric requires symmetric matrix: A[{i},{j}]={a_ij} != A[{j},{i}]={a_ji}"
                        ),
                    ));
                }
            }
        }
    }

    let mut d = a.as_slice().to_vec();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (d[i * n + j] + d[j * n + i]);
            d[i * n + j] = avg;
            d[j * n + i] = avg;
        }
    }
    let mut v = Matrix::identity(n);
    let mut sweeps_done = 0usize;
    let mut converged = n == 1;
    let mut last_max_off = 0.0_f64;

    for sweep in 1..=max_sweeps {
        sweeps_done = sweep;
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }
                let app = d[p * n + p];
                let aqq = d[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                d[p * n + p] = app - t * apq;
                d[q * n + q] = aqq + t * apq;
                d[p * n + q] = 0.0;
                d[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = d[r * n + p];
                        let arq = d[r * n + q];
                        d[r * n + p] = c * arp - s * arq;
                        d[p * n + r] = d[r * n + p];
                        d[r * n + q] = s * arp + c * arq;
                        d[q * n + r] = d[r * n + q];
                    }
                    let vrp = v.data[r * n + p];
                    let vrq = v.data[r * n + q];
                    v.data[r * n + p] = c * vrp - s * vrq;
                    v.data[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        last_max_off = max_off;
        if max_off <= tol {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(HotellingError::ConvergenceFailure {
            algorithm: String::from("jacobi_eigen_symmetric"),
            iterations: sweeps_done,
            residual: last_max_off,
        });
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (d[i * n + i], i)).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut eigenvalues = Vec::with_capacity(n);
    let mut eigenvectors = Matrix::zeros(n, n);
    for (new_col, &(eval, old_col)) in pairs.iter().enumerate() {
        eigenvalues.push(eval);
        for row in 0..n {
            eigenvectors.data[row * n + new_col] = v.data[row * n + old_col];
        }
    }

    Ok(SymmetricEigen {
        eigenvalues,
        eigenvectors,
        sweeps: sweeps_done,
    })
}

/// Classical 4th-order Runge-Kutta integrator on a uniform grid $t \in [t_0, t_1]$.
pub fn rk4_integrate<F>(
    t0: f64,
    t1: f64,
    y0: &[f64],
    n_steps: usize,
    rhs: F,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)>
where
    F: Fn(f64, &[f64]) -> Result<Vec<f64>>,
{
    HotellingError::check_finite("t0", t0)?;
    HotellingError::check_finite("t1", t1)?;
    if n_steps == 0 || y0.is_empty() {
        return Err(HotellingError::invalid_param(
            "n_steps/y0",
            "n_steps must be >= 1 and y0 must be non-empty",
        ));
    }
    let dim = y0.len();
    let h = (t1 - t0) / (n_steps as f64);
    let mut times = Vec::with_capacity(n_steps + 1);
    let mut states = Vec::with_capacity(n_steps + 1);
    let mut y = y0.to_vec();
    let mut tmp = vec![0.0; dim];

    times.push(t0);
    states.push(y.clone());

    let eval_rhs = |t_val: f64, state: &[f64]| -> Result<Vec<f64>> {
        let deriv = rhs(t_val, state)?;
        if deriv.len() != dim {
            return Err(HotellingError::InvalidDimension {
                expected: format!("rhs output length {dim}"),
                actual: format!("{}", deriv.len()),
            });
        }
        Ok(deriv)
    };

    for step in 0..n_steps {
        let t = t0 + (step as f64) * h;
        let k1 = eval_rhs(t, &y)?;
        for i in 0..dim {
            tmp[i] = y[i] + 0.5 * h * k1[i];
        }
        let k2 = eval_rhs(t + 0.5 * h, &tmp)?;
        for i in 0..dim {
            tmp[i] = y[i] + 0.5 * h * k2[i];
        }
        let k3 = eval_rhs(t + 0.5 * h, &tmp)?;
        for i in 0..dim {
            tmp[i] = y[i] + h * k3[i];
        }
        let k4 = eval_rhs(t + h, &tmp)?;
        for i in 0..dim {
            y[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            if !y[i].is_finite() {
                return Err(HotellingError::DomainError {
                    message: format!("RK4 diverged to non-finite state at step {step}"),
                });
            }
        }
        times.push(t0 + ((step + 1) as f64) * h);
        states.push(y.clone());
    }

    Ok((times, states))
}

/// Adaptive Dormand-Prince RK45 integrator returning the state at $t_1$.
pub fn rk45_integrate_to<F>(
    t0: f64,
    t1: f64,
    y0: &[f64],
    rtol: f64,
    atol: f64,
    max_steps: usize,
    rhs: F,
) -> Result<Vec<f64>>
where
    F: Fn(f64, &[f64]) -> Result<Vec<f64>>,
{
    HotellingError::check_finite("t0", t0)?;
    HotellingError::check_finite("t1", t1)?;
    HotellingError::check_positive("rtol", rtol)?;
    HotellingError::check_positive("atol", atol)?;
    if y0.is_empty() {
        return Err(HotellingError::invalid_param("y0", "must be non-empty"));
    }
    if (t1 - t0).abs() == 0.0 {
        return Ok(y0.to_vec());
    }

    let dim = y0.len();
    let eval_rhs = |t_val: f64, state: &[f64]| -> Result<Vec<f64>> {
        let deriv = rhs(t_val, state)?;
        if deriv.len() != dim {
            return Err(HotellingError::InvalidDimension {
                expected: format!("rhs output length {dim}"),
                actual: format!("{}", deriv.len()),
            });
        }
        Ok(deriv)
    };
    let dir = (t1 - t0).signum();
    let mut t = t0;
    let mut y = y0.to_vec();
    let mut h = ((t1 - t0) / 20.0).abs().max(1e-6) * dir;
    let mut k1 = eval_rhs(t, &y)?;
    let mut tmp = vec![0.0; dim];

    for _ in 0..max_steps {
        let rem = t1 - t;
        if rem.abs() <= 1e-14 * (1.0 + t1.abs()) {
            return Ok(y);
        }
        if h.abs() > rem.abs() {
            h = rem;
        }

        // Dormand-Prince 5(4) tableau
        for i in 0..dim {
            tmp[i] = y[i] + h * (1.0 / 5.0) * k1[i];
        }
        let k2 = eval_rhs(t + h * (1.0 / 5.0), &tmp)?;

        for i in 0..dim {
            tmp[i] = y[i] + h * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i]);
        }
        let k3 = eval_rhs(t + h * (3.0 / 10.0), &tmp)?;

        for i in 0..dim {
            tmp[i] =
                y[i] + h * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i] + (32.0 / 9.0) * k3[i]);
        }
        let k4 = eval_rhs(t + h * (4.0 / 5.0), &tmp)?;

        for i in 0..dim {
            tmp[i] = y[i]
                + h * ((19372.0 / 6561.0) * k1[i] - (25360.0 / 2187.0) * k2[i]
                    + (64448.0 / 6561.0) * k3[i]
                    - (212.0 / 729.0) * k4[i]);
        }
        let k5 = eval_rhs(t + h * (8.0 / 9.0), &tmp)?;

        for i in 0..dim {
            tmp[i] = y[i]
                + h * ((9017.0 / 3168.0) * k1[i] - (355.0 / 33.0) * k2[i]
                    + (46732.0 / 5247.0) * k3[i]
                    + (49.0 / 176.0) * k4[i]
                    - (5103.0 / 18656.0) * k5[i]);
        }
        let k6 = eval_rhs(t + h, &tmp)?;

        let mut y5 = vec![0.0; dim];
        for i in 0..dim {
            y5[i] = y[i]
                + h * ((35.0 / 384.0) * k1[i] + (500.0 / 1113.0) * k3[i] + (125.0 / 192.0) * k4[i]
                    - (2187.0 / 6784.0) * k5[i]
                    + (11.0 / 84.0) * k6[i]);
        }
        let k7 = eval_rhs(t + h, &y5)?;

        let mut err_sq = 0.0_f64;
        for i in 0..dim {
            let err_i = h
                * ((71.0 / 57600.0) * k1[i] - (71.0 / 16695.0) * k3[i] + (71.0 / 1920.0) * k4[i]
                    - (17253.0 / 339200.0) * k5[i]
                    + (22.0 / 525.0) * k6[i]
                    - (1.0 / 40.0) * k7[i]);
            let sc = atol + rtol * y[i].abs().max(y5[i].abs());
            let r = err_i / sc;
            err_sq += r * r;
        }
        let err = (err_sq / (dim as f64)).sqrt();

        if err <= 1.0 {
            t += h;
            y = y5;
            k1 = k7;
            let fac = if err == 0.0 {
                5.0
            } else {
                (0.9 * err.powf(-0.2)).clamp(0.2, 5.0)
            };
            h *= fac;
        } else {
            let fac = (0.9 * err.powf(-0.25)).clamp(0.1, 0.5);
            h *= fac;
            if h.abs() <= 1e-15 * (1.0 + t.abs()) {
                return Err(HotellingError::ConvergenceFailure {
                    algorithm: String::from("rk45"),
                    iterations: max_steps,
                    residual: err,
                });
            }
        }
    }

    Err(HotellingError::ConvergenceFailure {
        algorithm: String::from("rk45"),
        iterations: max_steps,
        residual: (t1 - t).abs(),
    })
}

/// Compressed Sparse Row (CSR) matrix $A \in \mathbb{R}^{m \times n}$ for sparse
/// transition operators and discretization stencils.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    /// Number of rows $m$.
    rows: usize,
    /// Number of columns $n$.
    cols: usize,
    /// Row pointer array of length `rows + 1`.
    row_ptr: Vec<usize>,
    /// Column indices of non-zero entries.
    col_idx: Vec<usize>,
    /// Non-zero scalar values corresponding to `col_idx`.
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Build a CSR matrix from `(row, col, value)` triplets (summing duplicate coordinates).
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(HotellingError::InvalidDimension {
                expected: String::from("positive rows and cols"),
                actual: format!("{rows}x{cols}"),
            });
        }
        let mut sorted: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
        for &(r, c, v) in triplets {
            if r >= rows || c >= cols {
                return Err(HotellingError::InvalidDimension {
                    expected: format!("indices < ({rows}, {cols})"),
                    actual: format!("({r}, {c})"),
                });
            }
            HotellingError::check_finite("triplet.value", v)?;
            if v != 0.0 {
                sorted.push((r, c, v));
            }
        }
        sorted.sort_by_key(|a| (a.0, a.1));

        let mut row_ptr = vec![0usize; rows + 1];
        let mut col_idx: Vec<usize> = Vec::with_capacity(sorted.len());
        let mut values: Vec<f64> = Vec::with_capacity(sorted.len());
        let mut prev_rc: Option<(usize, usize)> = None;

        for (r, c, v) in sorted {
            if prev_rc == Some((r, c)) {
                if let Some(last_v) = values.last_mut() {
                    *last_v += v;
                }
            } else {
                col_idx.push(c);
                values.push(v);
                row_ptr[r + 1] += 1;
                prev_rc = Some((r, c));
            }
        }
        for r in 0..rows {
            row_ptr[r + 1] += row_ptr[r];
        }
        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_idx,
            values,
        })
    }

    /// Convert a dense [`Matrix`] into CSR format, dropping entries with $|A_{ij}| \le \text{drop\_tol}$.
    pub fn from_dense(a: &Matrix, drop_tol: f64) -> Result<Self> {
        HotellingError::check_non_negative("drop_tol", drop_tol)?;
        let mut triplets = Vec::new();
        for i in 0..a.rows() {
            for j in 0..a.cols() {
                let v = a.data[i * a.cols() + j];
                if v.abs() > drop_tol {
                    triplets.push((i, j, v));
                }
            }
        }
        Self::from_triplets(a.rows(), a.cols(), &triplets)
    }

    /// Number of rows $m$.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns $n$.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of stored non-zero entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Sparse matrix-vector product $y = A x$ with Neumaier compensated row accumulation.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(HotellingError::InvalidDimension {
                expected: format!("vector length {}", self.cols),
                actual: format!("vector length {}", x.len()),
            });
        }
        let mut y = vec![0.0; self.rows];
        for (i, y_i) in y.iter_mut().enumerate() {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let mut s = 0.0_f64;
            let mut c = 0.0_f64;
            for idx in start..end {
                let prod = self.values[idx] * x[self.col_idx[idx]];
                let t = s + prod;
                if s.abs() >= prod.abs() {
                    c += (s - t) + prod;
                } else {
                    c += (prod - t) + s;
                }
                s = t;
            }
            *y_i = s + c;
        }
        Ok(y)
    }
}

/// Solution of a linear program $\max_{x \ge 0} c^\top x$ subject to $A x \le b$ ($b \ge 0$).
#[derive(Debug, Clone, PartialEq)]
pub struct LinearProgramResult {
    /// Optimal primal decision vector $x^* \in \mathbb{R}^n_{\ge 0}$.
    pub x: Vec<f64>,
    /// Optimal dual shadow prices (scarcity rents on constraints) $y^* \in \mathbb{R}^m_{\ge 0}$.
    pub dual_shadow_prices: Vec<f64>,
    /// Optimal objective value $c^\top x^*$.
    pub objective: f64,
    /// Number of simplex pivots executed.
    pub pivots: usize,
}

/// Solve standard resource-allocation linear program $\max_{x \ge 0} c^\top x$
/// subject to $A_{\text{ub}} x \le b_{\text{ub}}$ ($b_{\text{ub}} \ge 0$) via the
/// revised simplex algorithm with LU basis factorization and Bland's anti-cycling rule.
pub fn solve_lp_revised_simplex(
    c: &[f64],
    a_ub: &Matrix,
    b_ub: &[f64],
    max_pivots: usize,
) -> Result<LinearProgramResult> {
    let m = a_ub.rows();
    let n = a_ub.cols();
    if m == 0 || n == 0 || c.len() != n || b_ub.len() != m {
        return Err(HotellingError::InvalidDimension {
            expected: format!("A={m}x{n}, c.len()={n}, b.len()={m} (non-empty)"),
            actual: format!("A={m}x{n}, c.len()={}, b.len()={}", c.len(), b_ub.len()),
        });
    }
    for (i, &bi) in b_ub.iter().enumerate() {
        if !bi.is_finite() || bi < 0.0 {
            return Err(HotellingError::invalid_param(
                "b_ub",
                format!("b_ub[{i}] must be finite and >= 0 for slack basis, got {bi}"),
            ));
        }
    }
    for &cj in c {
        HotellingError::check_finite("c", cj)?;
    }
    if !a_ub.as_slice().iter().all(|v| v.is_finite()) {
        return Err(HotellingError::invalid_param(
            "a_ub",
            "constraint matrix contains non-finite entries",
        ));
    }

    let total_vars = n + m;
    let obj_coeff = |var_idx: usize| -> f64 {
        if var_idx < n {
            c[var_idx]
        } else {
            0.0
        }
    };

    // Initial feasible slack basis: variables n..n+m with O(1) membership lookup
    let mut basis: Vec<usize> = (n..total_vars).collect();
    let mut in_basis = vec![false; total_vars];
    for &var in &basis {
        in_basis[var] = true;
    }

    let mut b_data = vec![0.0_f64; m * m];
    let mut bt_data = vec![0.0_f64; m * m];
    let mut c_b = vec![0.0_f64; m];
    let mut x_b = vec![0.0_f64; m];
    let mut y_dual = vec![0.0_f64; m];
    let mut a_enter = vec![0.0_f64; m];
    let mut d = vec![0.0_f64; m];
    let mut lu_b = LuWorkspace::new();
    let mut lu_bt = LuWorkspace::new();

    let tol = 1e-12 * (1.0 + norm_inf_unrolled4(c));
    let feas_tol = 1e-7 * (1.0 + norm_inf_unrolled4(b_ub));

    for piv in 0..=max_pivots {
        b_data.fill(0.0);
        for (k, &var) in basis.iter().enumerate() {
            c_b[k] = obj_coeff(var);
            if var < n {
                for r in 0..m {
                    b_data[r * m + k] = a_ub.data[r * n + var];
                }
            } else {
                b_data[(var - n) * m + k] = 1.0;
            }
        }
        for i in 0..m {
            for j in 0..m {
                bt_data[j * m + i] = b_data[i * m + j];
            }
        }

        // Factorize B once and reuse for both x_b and direction d
        factorize_lu_ws(m, &b_data, "linalg::solve_lp_revised_simplex", &mut lu_b)?;
        lu_ws_solve_into(m, &mut lu_b, b_ub, &mut x_b);
        factorize_lu_ws(m, &bt_data, "linalg::solve_lp_revised_simplex", &mut lu_bt)?;
        lu_ws_solve_into(m, &mut lu_bt, &c_b, &mut y_dual);

        // Bland's rule with zero inner-loop allocations
        let mut entering: Option<usize> = None;
        for (j, &basic) in in_basis.iter().enumerate() {
            if basic {
                continue;
            }
            let y_dot_a = if j < n {
                let mut acc = 0.0_f64;
                for r in 0..m {
                    acc += y_dual[r] * a_ub.data[r * n + j];
                }
                acc
            } else {
                y_dual[j - n]
            };
            let red_cost = obj_coeff(j) - y_dot_a;
            if red_cost > tol {
                entering = Some(j);
                break;
            }
        }

        let Some(enter_var) = entering else {
            let mut x_full = vec![0.0; n];
            for (k, &var) in basis.iter().enumerate() {
                if !x_b[k].is_finite() || x_b[k] < -feas_tol {
                    return Err(HotellingError::DomainError {
                        message: format!(
                            "LP terminal basis lost primal feasibility: x_b[{k}] = {:.3e}",
                            x_b[k]
                        ),
                    });
                }
                if var < n {
                    x_full[var] = x_b[k].max(0.0);
                }
            }
            let obj = dot_unrolled4(&x_full, c);
            let duals: Vec<f64> = y_dual.into_iter().map(|v| v.max(0.0)).collect();
            return Ok(LinearProgramResult {
                x: x_full,
                dual_shadow_prices: duals,
                objective: obj,
                pivots: piv,
            });
        };

        if piv == max_pivots {
            break;
        }

        if enter_var < n {
            for r in 0..m {
                a_enter[r] = a_ub.data[r * n + enter_var];
            }
        } else {
            a_enter.fill(0.0);
            a_enter[enter_var - n] = 1.0;
        }
        lu_ws_solve_into(m, &mut lu_b, &a_enter, &mut d);

        let mut best_ratio = f64::INFINITY;
        let mut leaving_slot: Option<usize> = None;
        for k in 0..m {
            if d[k] > tol {
                let ratio = x_b[k].max(0.0) / d[k];
                let replace = match leaving_slot {
                    None => true,
                    Some(prev_k) => {
                        if ratio < best_ratio - tol {
                            true
                        } else if (ratio - best_ratio).abs() <= tol {
                            basis[k] < basis[prev_k]
                        } else {
                            false
                        }
                    }
                };
                if replace {
                    best_ratio = ratio;
                    leaving_slot = Some(k);
                }
            }
        }

        let Some(slot) = leaving_slot else {
            return Err(HotellingError::DomainError {
                message: String::from("linear program is unbounded"),
            });
        };
        let leaving_var = basis[slot];
        in_basis[leaving_var] = false;
        in_basis[enter_var] = true;
        basis[slot] = enter_var;
    }

    Err(HotellingError::ConvergenceFailure {
        algorithm: String::from("revised_simplex"),
        iterations: max_pivots,
        residual: 1.0,
    })
}
