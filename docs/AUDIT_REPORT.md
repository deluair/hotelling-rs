# Stage 7 Adversarial Numerical, Econometric & Fairness Audit Report

**Repository:** `hotelling-rs` (`crates/hotelling-core`, `crates/hotelling-cli`)  
**Audit Date:** 2026-12-29  
**Scope:** Full line-by-line review of `docs/MATH_SPEC.md`, all 13 `crates/hotelling-core/src/*.rs` modules, `crates/hotelling-cli/src/main.rs`, `benchmarks/bench_python.py`, `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, `benchmarks/compare_parity.py`, and all test suites.

---

## 1. Executive Verdict

- **Verification gate (`scripts/verify.sh`):** **PASS (8/8 checks)** — zero `.github/workflows/`, zero external Cargo dependencies, zero `unwrap()`/`expect()`/`unsafe` in library and CLI `src/`, all files `< 2 MB`, clean `cargo fmt --check`, zero warnings under `cargo clippy -D warnings` and `RUSTDOCFLAGS="-D warnings" cargo doc`, and **68/68** workspace tests passing in both debug and release builds.
- **Cross-language numerical parity (`benchmarks/compare_parity.py`):** **PASS** — `75/75` strict deterministic checks within `1e-9` on both `parity.csv` (`n = 799`, real World Bank Pink Sheet crude oil/gas/coal monthly series; max effective diff `2.49e-12`) and `scale.csv` (`n = 10,000`; max effective diff `1.04e-11`), plus `3/3` stochastic checks passing on both datasets. Pre-generated `benchmarks/stata_results.json` matches Python and Rust with `0` mismatches `> 1e-9` across all deterministic metrics.
- **Defects found and fixed:** **7 library bugs** (numerical accuracy, BVP boundary discontinuity, regime-value blow-up, PDE lower boundary condition, NaN/symmetry/convergence guards, 6x6 Kalman Hessian SEs, LSMC IS/OOS policy consistency), **1 pre-existing broken test parameterization**, and **1 Python benchmark fairness handicap** (SVD vs. Householder QR).

---

## 2. Mathematical & Econometric Verification Summary

Every estimator and solver was audited against `docs/MATH_SPEC.md` and primary references:

| Module | Equations / Statistical Conventions Verified | Status |
|---|---|---|
| `hotelling.rs` | Hotelling (1931) linear & isoelastic analytical formulas, Stiglitz neutrality, backward Pontryagin RK4 BVP, Chebyshev-Lobatto HJB collocation, 100-period PCHIP + Brent VFI | Fixed binding-backstop left-limit discontinuity at `tau = 0` in `solve_hotelling_bvp` |
| `pindyck.rs` | Pindyck (1978) 4D Hermite-Simpson collocation BVP (`R, x, w, lambda_1, lambda_2`), exact transversality `H(T^*) = 0`, 2D Chebyshev HJB | Verified exact |
| `real_options.rs` | Dixit-Pindyck (1994) fundamental quadratic roots (Vieta stabilization), perpetual entry, permanent exit, Dixit (1989) reversible switching, 4-trigger hysteresis with global dominance check | Fixed `evaluate_hysteresis_values` blow-up when `!mothballing_active` and `P <= P_A` |
| `pde.rs` | Moving-boundary Chebyshev steady-state elliptic PDE (`entry` & `abandon`), Crank-Nicolson `200x1000` with Rannacher half-steps, Brennan-Schwartz & PSOR LCPs, 3-regime hysteresis PDE | Fixed lower BC in `solve_hysteresis_pde` when `M / rho < E_A` |
| `lsmc.rs` | Exact 2-factor Schwartz-Smith (2000) risk-neutral transition covariance, exact closed-form European call, antithetic Longstaff-Schwartz with TSQR Householder QR & OOS policy evaluation | Fixed IS/OOS consistency when `0 < total_itm <= n_basis + 2` |
| `salant.rs` | Salant (1976) open-loop Nash equilibrium (2-phase, 3-phase with Phase 0, and binding backstop limit-pricing) + discrete-time Markov-Perfect feedback Nash | Verified exact; fixed erroneous test parameters in `salant_backstop_phase0_exact_split` |
| `calibration.rs` | GBM exact MLE (`N` vs. `N-1` unbiased variance), 1F OU exact Gaussian AR(1) MLE with log-likelihood constants, 2F Schwartz-Smith Joseph-form Kalman MLE, OLS with classical (`N-k`), White HC1 (`N/(N-k)`), Newey-West HAC (Bartlett kernel), one-way cluster (`G/(G-1) * (N-1)/(N-k)`), Jarque-Bera, Ljung-Box Q, Durbin-Watson, LR test, Politis-Romano stationary block bootstrap | Upgraded `estimate_schwartz_smith_kalman` to full `6x6` observed Hessian when `sigma_obs` is freely estimated |
| `numerics.rs` & `linalg.rs` | Neumaier summation, Welford/Chan variance, overflow-safe `log_sum_exp`, Cody `erfc`, Acklam + Halley `norm_inv_cdf`, Genz (2004) `bivariate_norm_cdf`, PCHIP, partial-pivoting LU/banded LU, Cholesky, Householder QR, Thomas/Brennan-Schwartz/PSOR, Jacobi eigensolver, RK4/RK45, revised simplex LP | Fixed `bivariate_norm_cdf` boundary layer + hardened NaN, symmetry, convergence, scale-invariance, and RHS-length guards |

---

## 3. Defects Found & Fixed

### 3.1 Critical Numerical Accuracy: `bivariate_norm_cdf` High-Correlation Boundary Layer (`crates/hotelling-core/src/numerics.rs`)
- **Defect:** For `|rho| >= 0.925`, `bivariate_norm_cdf` integrated `exp(-a^2/(2 u^2) - b/(1+sqrt(1-u^2))) / sqrt(1-u^2)` over `[0, sqrt(1-rho^2)]` using a single unsplit 20-point Gauss-Legendre rule. When `0 < a << sqrt(1-rho^2)` (e.g., `x = 1.0, y = 1.001, rho = 0.926`), the sharp boundary layer near `u ~ a` produced error **`2.637e-05`**, violating the documented `< 1e-14` guarantee by 9 orders of magnitude. Additionally, `(norm_cdf(x) + norm_cdf(y) - 1.0).max(0.0)` lost precision for large opposite-sign tails under negative `rho`.
- **Fix:** Separated the exact closed-form Genz (2004) leading integral `exp(-b/2) * [asr * exp(-z^2) - a * sqrt(pi/2) * erfc(z)]` (with overflow-safe asymptotic `erfcx` branch for `z >= 26` or extreme `|b|`), integrated the smooth cancellation-free remainder via `delta_b.exp_m1() + u^2 / (1 + root)` split at `{0.5*a, 1.5*a, 4.0*a}`, and used cancellation-free `norm_cdf(y) - norm_cdf(-x)` (or `norm_cdf(x) - norm_cdf(-y)`) for `rho < 0, x + y > 0`. Worst error across 240 stress cases vs. `scipy.stats.multivariate_normal.cdf` dropped from **`2.637e-05`** to **`5.662e-15`**.

### 3.2 Mathematical Boundary Discontinuity: `solve_hotelling_bvp` with Binding Backstop (`crates/hotelling-core/src/hotelling.rs`)
- **Defect:** Under physical exhaustion with a binding backstop `p_b < a`, optimal extraction has positive left-limit `q(T^{*-}) = q_b > 0` while `mc + lambda(T^*) = p_b`. At `tau = 0` (`k1` of step 0), `DemandSpec::invert_marginal_flow` returned `0.0` for `target_mc >= p_b`, injecting an `O(h)` jump error (`h * q_b / 6`) that degraded `solve_hotelling_bvp` from 4th-order (`< 1e-12`) to 1st-order (`~1e-3`) and set `extractions[n_steps] = 0` instead of `q_b`.
- **Fix:** Added internal `invert_marginal_flow_inner(..., include_backstop_boundary)` and `optimal_extraction_rate_with_boundary`, enabled inside `solve_hotelling_bvp` when `lam_term > 1e-12`. Restores `< 1e-10` relative parity with `solve_hotelling_analytical` for both `Competitive` and `Monopoly` binding-backstop models.

### 3.3 Regime Value Blow-Up: `evaluate_hysteresis_values` (`crates/hotelling-core/src/real_options.rs`)
- **Defect:** When `!solution.mothballing_active` and `price <= solution.abandon_trigger`, `v_mothballed` evaluated the active continuation formula `B_2 P^{beta_2} + P/delta - C/rho`, which diverges to `+inf` as `P -> 0+` (`beta_2 < 0`), instead of using the actual active value `-E_A`.
- **Fix:** Evaluate `v_active` first (`-abandonment_cost` for `price <= abandon_trigger`), then `v_mothballed = (v_active - reactivation_cost).max(-abandonment_cost)`.

### 3.4 PDE Lower Boundary Condition: `solve_hysteresis_pde` (`crates/hotelling-core/src/pde.rs`)
- **Defect:** `bc_moth_l` was hardcoded to `-params.abandonment_cost`, which violates optimality when `M / rho < E_A` (perpetual mothballing value `-M / rho` strictly dominates permanent abandonment `-E_A` as `P -> 0+`).
- **Fix:** Set `bc_moth_l = (-params.maintenance_cost / params.rho).max(-params.abandonment_cost)` and `bc_act_l = (bc_moth_l - params.mothball_cost).max(-params.abandonment_cost)`.

### 3.5 Silent `NaN`, Symmetry, Convergence & Scale Guards (`crates/hotelling-core/src/linalg.rs`)
- **Defects & Fixes:**
  1. `solve_tridiagonal_psor` and `solve_brennan_schwartz_into`: Added finiteness checks on `a.lower`, `a.upper`, `a.diag`, `rhs`, `payoff`, and `v` (plus per-iteration finiteness guard in PSOR) so `f64::max` cannot silently swallow `NaN`.
  2. `jacobi_eigen_symmetric`: Added finiteness check, matrix symmetry check (`|A_ij - A_ji| <= 1e-10 * (1 + max(|A_ij|, |A_ji|))`), `max_sweeps >= 1` guard, and explicit `Err(ConvergenceFailure)` if `max_off > tol` after `max_sweeps`.
  3. `cholesky_lower`: Added full finiteness and symmetry checks before factorization.
  4. `solve_lp_revised_simplex`: Scaled reduced-cost optimality tolerance by `1 + ||c||_inf` and enforced primal feasibility (`x_b[k] >= -1e-7 * (1 + ||b_ub||_inf)`) before returning `Ok`.
  5. `rk4_integrate` and `rk45_integrate_to`: Validated `rhs` vector length matches `y0.len()`, returning `Err(InvalidDimension)` instead of panicking on a mis-sized closure.
  6. `solve_qr_ols_col_major_into`: Replaced `.max(1e-18)` with `.max(f64::MIN_POSITIVE)` to preserve scale invariance on tiny matrices.

### 3.6 Observed Information Matrix for Free `sigma_obs` (`crates/hotelling-core/src/calibration.rs`)
- **Defect:** When `config.fixed_obs_noise.is_none()`, `sigma_obs` is freely estimated (`k_params = 6.0` in AIC/BIC), yet standard errors were computed from a `5x5` Hessian holding `sigma_obs` fixed.
- **Fix:** Compute the full `6x6` observed Hessian over `(kappa, mu_xi, sigma_chi, sigma_xi, rho_chi_xi, sigma_obs)` whenever `est_obs && sigma_obs > 1e-8`, with clean fallback to the `5x5` conditional Hessian if `sigma_obs` hits the boundary or the `6x6` inverse yields non-finite SEs.

### 3.7 LSMC Low-ITM IS/OOS Policy Consistency (`crates/hotelling-core/src/lsmc.rs` & `benchmarks/bench_python.py`)
- **Defect:** At exercise dates with `0 < total_itm <= n_basis + 2`, in-sample paths exercised whenever `h >= avg_cont`, but `step_models[step_idx]` stayed `None`, preventing OOS paths from exercising at that date.
- **Fix:** Store a constant-only `StepRegression` (`beta = [avg_cont, 0, ..., 0]`) in both Rust and Python when `0 < total_itm <= n_basis + 2`.

### 3.8 Pre-Existing Broken Test Parameters (`crates/hotelling-core/tests/audit_regressions.rs`)
- **Defect:** `salant_backstop_phase0_exact_split` asserted `t_phase0 > 0` for `(s_cartel=500, s_fringe=300, c_cartel=30, c_fringe=10, pb=85)`, for which the exact analytical OLNE has `(c_F - c_C) + (lam_F - lam_C) = +7.659 > 0` (immediate simultaneous extraction, `t_phase0 = 0`).
- **Fix:** Updated the test parameters to `(s_cartel=300, s_fringe=500, c_cartel=45, c_fringe=10, pb=85)`, which has a genuine Phase 0 (`g0 = -6.747 < 0 < g_tf = 12.548`, `t_phase0 = 4.2829 < T_F = 10.4108 < T_C = 17.9397`), and added 5 new Stage-7 regression tests covering every fix above.

---

## 4. Zero-Dependency & Safety Audit

- `crates/hotelling-core/Cargo.toml`: `[dependencies]` is empty (100% pure Rust `std`, including `std::thread::scope`).
- `crates/hotelling-cli/Cargo.toml`: depends solely on `hotelling-core` (zero external CLI/JSON/CSV/RNG crates).
- `#![forbid(unsafe_code)]` enforced in both `crates/hotelling-core/src/lib.rs` and `crates/hotelling-cli/src/main.rs`.
- `scripts/verify.sh` checks `[1/8]`–`[4/8]` confirm zero `.github/workflows/`, zero external deps, zero `unwrap()`/`expect()`/`unsafe` in `crates/*/src/`, and zero files `> 2 MB`.

---

## 5. Benchmark Fairness Audit & Post-Fix Results

### 5.1 Fairness Verification Across Rust, Python, R, and StataNow
- **Datasets:** All four implementations read identical `benchmarks/data/parity.csv` (`n = 799`, World Bank Pink Sheet real monthly crude oil/gas/coal prices) and `benchmarks/data/scale.csv` (`n = 10,000`).
- **Algorithmic equivalence verified:** Same Hotelling 100-period VFI grid (`n_s = 120`, PCHIP + Brent), same Chebyshev collocation orders (`N = 20` 1D HJB, `N = 25` steady-state PDE), same Crank-Nicolson `200x1000` grid with `4` Rannacher half-steps and Brennan-Schwartz direct LCP, same Salant OLNE tolerances, same `50,000` in-sample + `20,000` OOS antithetic 2-factor Schwartz-Smith LSMC with Chebyshev total-degree-3 basis (`p = 10`, ridge `1e-12`), and same empirical MLE/OLS/HAC/cluster/bootstrap estimators.
- **Fairness bug fixed in `benchmarks/bench_python.py`:** Python LSMC previously called `np.linalg.lstsq(X_aug, y_aug, rcond=None)` (LAPACK SVD `dgelsd`), whereas Rust (`lsmc.rs`), R (`lm.fit`), and Stata (`qrsolve`) all used Householder QR. Replacing `lstsq` with `np.linalg.qr(X_aug, mode="reduced")` + `scipy.linalg.solve_triangular` removed the artificial SVD handicap, cutting Python's LSMC runtime from `~910 ms` to `715.99 ms` and total scale benchmark time from `1438.70 ms` to `1230.69 ms`.
- **R & StataNow:** `Rscript` and `stata` binaries are not installed in this container; both `benchmarks/bench_r.R` and `benchmarks/bench_stata.do` were audited line-by-line (identical model parameters, grid sizes, tolerances, QR least squares, and exact DOF formulas), and `benchmarks/stata_results.json` was cross-checked programmatically against `benchmarks/python_results.json` with `0` deterministic discrepancies `> 1e-9`.

### 5.2 Verified Post-Fix Parity & Performance (`compare_parity.py --runs 3 --paths 50000`)

**Parity Verification (Tolerance `1e-9`):**

| Dataset | Observations | Strict Checks | Max Effective Diff | Stochastic Checks | Status |
|---|---:|---:|---:|---:|---|
| `parity.csv` (World Bank Pink Sheet) | 799 | 75 / 75 | `2.49e-12` | 3 / 3 (LSMC IS `z = 0.74`, OOS `z = 0.92`, Boot SE `3.44%`) | **PASS** |
| `scale.csv` | 10,000 | 75 / 75 | `1.04e-11` | 3 / 3 (LSMC IS `z = 0.74`, OOS `z = 0.92`, Boot SE `3.89%`) | **PASS** |

**Scale Benchmark Timings (Median of 3 Warm Runs, `n = 10,000`, `50,000` LSMC + `20,000` OOS Paths, Rust 16 Threads):**

| Benchmark Component | Rust (ms) | Python (ms) | Speedup |
|---|---:|---:|---:|
| Hotelling 100-period VFI + Chebyshev HJB | 19.70 | 437.31 | **22.20x** |
| Crank-Nicolson `200x1000` + Steady-State PDE | 3.61 | 51.27 | **14.18x** |
| 2F Schwartz-Smith LSMC (`50k` IS + `20k` OOS) | 56.14 | 715.99 | **12.75x** |
| Salant (1976) OLNE | 0.017 | 0.393 | **22.94x** |
| Empirical CSV GBM + OU MLE (`n = 10,000`) | 10.55 | 25.58 | **2.43x** |
| **Total Scale Benchmark (Median Warm)** | **90.19** | **1230.69** | **13.65x** |
| **Peak RSS Memory** | **94.20 MiB** | **272.23 MiB** | **2.89x lower** |
| Full Parity Suite (`parity.csv`) | 498.30 | 10,457.68 | **20.99x** |
| Full Parity Suite (`scale.csv`) | 983.06 | 22,907.78 | **23.30x** |
