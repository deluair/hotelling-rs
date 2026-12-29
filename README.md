# `hotelling-rs`

**Exhaustible Resource Dynamics (Hotelling/Pindyck), Dixit–Pindyck Real Options, and OPEC Dominant-Firm Fringe Equilibrium in Pure Base Rust**

`hotelling-rs` is a zero-dependency Rust workspace (`hotelling-core` library and `hotelling` CLI) implementing the canonical continuous-time and discrete-time models of energy and natural resource economics in strict IEEE-754 `f64` arithmetic:

- **Hotelling (1931):** analytical closed-form benchmarks (linear, isoelastic, backstop), Pontryagin backward shooting BVP, 100-period discrete-time Bellman VFI (PCHIP + Brent), and Chebyshev–Lobatto HJB collocation with stock-dependent extraction costs.
- **Pindyck (1978):** joint optimal extraction and reserve exploration via 4D Hermite–Simpson/Pontryagin BVP shooting and 2D tensor-product Chebyshev Bellman VFI, reproducing U-shaped equilibrium price paths.
- **Dixit & Pindyck (1994) / Dixit (1989):** exact analytical GBM real options with Vieta-stabilized fundamental quadratic roots — perpetual investment entry, permanent abandonment, reversible entry/exit hysteresis, and the decoupled 4-trigger entry/mothballing/reactivation/abandonment system.
- **Free-Boundary PDEs:** Crank–Nicolson parabolic LCP solver (`200 × 1000` grid with 4 Rannacher half-steps, Brennan–Schwartz direct tridiagonal elimination, PSOR, and coupled 3-regime hysteresis PDE) plus a Chebyshev moving-boundary steady-state elliptic solver achieving `2.18e-14` relative trigger error.
- **Multi-Factor LSMC:** exact bivariate normal simulation of Schwartz & Smith (2000) short/long commodity dynamics paired with multi-core Longstaff & Schwartz (2001) backward induction using `std::thread::scope`, antithetic variates, Householder QR regression, and split-sample out-of-sample valuation.
- **Salant (1976):** OPEC dominant-firm competitive-fringe dynamic Cournot–Nash extraction equilibrium (open-loop Nash across Phase 0, Phase I, Phase II, and backstop limit-pricing, plus discrete-time Markov-Perfect feedback Nash on a 2D reserve grid).
- **Empirical Calibration & Inference:** GBM exact MLE, 1-factor Ornstein–Uhlenbeck exact Gaussian AR(1) MLE with Marriott–Pope/Kendall bias correction, 2-factor Schwartz–Smith Joseph-form Kalman filter MLE with full observed Hessian SEs, OLS mean-reversion regressions (Classical, White HC1, Newey–West HAC, one-way cluster SEs), Ljung–Box $Q$, Jarque–Bera, Durbin–Watson, likelihood-ratio tests, and Politis–Romano (1994) stationary block bootstrap.

---

## Why Pure Base Rust Matters for Research

Resource economics models hit a structural bottleneck in interpreted environments: their inner loops interleave scalar root-finding (Brent/Newton inside every Bellman state node), tridiagonal LCP projections (Brennan–Schwartz/PSOR at every time step), and sequential backward least-squares regressions over tens of thousands of Monte Carlo paths. When embedded inside maximum-likelihood estimation, block bootstraps, or structural counterfactual grids, interpreter and dispatch overhead dominates runtime.

`hotelling-rs` removes external runtime and toolchain dependencies without sacrificing numerical rigor (enforced locally by [`scripts/verify.sh`](scripts/verify.sh)):

- **Zero external crates:** [`crates/hotelling-core/Cargo.toml`](crates/hotelling-core/Cargo.toml) has an empty `[dependencies]` section; [`crates/hotelling-cli/Cargo.toml`](crates/hotelling-cli/Cargo.toml) depends only on `hotelling-core`. Dense linear algebra (scaled partial-pivoting LU, Cholesky, Householder QR, Thomas/Brennan–Schwartz/PSOR, symmetric Jacobi eigensolver, revised simplex LP), special functions (Cody `erfc`, Acklam + Halley `norm_inv_cdf`, Genz 2004 `bivariate_norm_cdf`), PRNG (`Xoshiro256StarStar` with exact $2^{128}$ `jump()` substreams), CSV/JSON I/O, and CLI argument parsing are written solely in Rust `std`.
- **Archival offline reproducibility:** No BLAS/LAPACK/C compiler linking friction and zero transitive dependency drift across macOS, Linux, and Windows — suitable for self-contained journal replication packages.
- **No unsafe code or library panics:** Both crates enforce `#![forbid(unsafe_code)]`; `crates/hotelling-core/src/` contains zero `unwrap()` or `expect()` calls and propagates structured `Result<T, HotellingError>`.
- **Deterministic multi-core parallelism:** `std::thread::scope` partitions Monte Carlo paths and bootstrap/permutation replicates across worker threads with jumped RNG substreams, producing bit-identical estimates across machines at equal thread counts.

---

## Live Measured Benchmarks

All timings, speedup ratios, memory figures, and parity numbers below are populated **exclusively** from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc: "2026-12-29T17:35:37Z"`).

**Scale Benchmark Workload (`benchmarks/data/scale.csv`, `n = 10,000` observations, `Urea_Calibrated_Daily ($/mt)`):** 1 cold run followed by 3 warm runs (median warm wall time reported) executing all five components end-to-back:
1. 100-period Hotelling VFI (`n_s = 120`, PCHIP + Brent) + Chebyshev–Lobatto HJB collocation (`N = 20`)
2. `200 × 1000` Crank–Nicolson free-boundary PDE (4 Rannacher half-steps, Brennan–Schwartz LCP) + moving-boundary Chebyshev steady-state PDE (`N = 25`)
3. `50,000` in-sample + `20,000` out-of-sample antithetic 2-factor Schwartz–Smith LSMC paths (total-degree-3 Chebyshev basis, `p = 10`, Householder QR)
4. Salant (1976) open-loop Nash equilibrium
5. Empirical CSV GBM + 1-factor OU MLE (`n = 10,000`)

### Table 1 — Same-Host Headline Timings & Thread Scaling (`benchmarks/results.json`)

Every speedup ratio compares two engines measured on the **same fleet host**.

| Host | Engine | Threads | 1T Warm (ms) | Thread Scaling | Cold (ms) | Median Warm (ms) | Warm Runs (ms) | Peak RSS (MB) | Speedup vs. Same-Host Baseline |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `m4` | **Rust** (`rust_m4`) | 10 | 131.437 | 3.04x | 43.955 | **43.231** | `43.392, 43.220, 43.231` | — | **13.52x** |
| `m4` | Python 3.12.13 / NumPy 2.6.0 / SciPy 1.18.1 (`python_m4`) | — | — | — | 582.225 | 584.444 | `584.641, 584.444, 583.112` | 352.50 | 1.00x |
| `m5` | **Rust** (`rust_m5`) | 10 | 113.615 | 2.89x | 60.752 | **39.323** | `40.915, 38.951, 39.323` | — | **26.60x** |
| `m5` | R 4.6.2 (2026-10-29) (`r_m5`) | — | — | — | 1,067.000 | 1,046.000 | `1,051.000, 1,018.000, 1,046.000` | — | 1.00x |
| `mm4` | **Rust** (`rust_mm4`) | 10 | 135.286 | 2.62x | 72.766 | **51.543** | `50.616, 54.740, 51.543` | — | **30.62x** |
| `mm4` | StataNow 19.5 SE (`stata_mm4`) | — | — | — | 1,581 | 1,578 | `1,578, 1,580, 1,578` | — | 1.00x |

### Table 2 — Per-Component Same-Host Breakdown (`benchmarks/results.json`, ms)

| Component | `m4` Rust | `m4` Python | `m4` Speedup | `m5` Rust | `m5` R 4.6.2 | `m5` Speedup | `mm4` Rust | `mm4` StataNow 19.5 | `mm4` Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hotelling 100p VFI + Cheb HJB | 10.299 | 255.681 | **24.83x** | 9.687 | 293.000 | **30.25x** | 10.566 | 726 | **68.71x** |
| PDE (`200 × 1000` CN + SS) | 1.518 | 24.033 | **15.84x** | 1.439 | 39.000 | **27.11x** | 1.560 | 69 | **44.24x** |
| LSMC (`50k` IS + `20k` OOS) | 30.156 | 290.502 | **9.63x** | 27.068 | 705.000 | **26.05x** | 38.112 | 762 | **19.99x** |
| Salant (1976) OLNE | 0.008 | 0.183 | **22.22x** | 0.006 | 0* | — | 0.008 | 0.0* | — |
| Empirical CSV GBM + OU MLE | 1.260 | 14.055 | **11.15x** | 1.173 | 11.000 | **9.38x** | 1.312 | 23 | **17.53x** |
| **Total Median Warm** | **43.231** | **584.444** | **13.52x** | **39.323** | **1,046.000** | **26.60x** | **51.543** | **1,578** | **30.62x** |

*\*Below 1 ms timer resolution in R (`0`) and StataNow (`0.0`).*

### Standalone Entries & Missing-Engine Disclosure (`benchmarks/results.json`)

The following standalone records exist in [`benchmarks/results.json`](benchmarks/results.json) without a same-host comparator in that file (so no cross-host speedup ratio is computed):

- **`rust_ms5` (`ms5`, 18 threads):** 1T warm `106.771 ms` (`3.77x` thread scaling at 18T), cold `30.209 ms`, median warm **`28.290 ms`** (warm runs: `28.290, 28.446, 28.108 ms`; Hotelling `8.441 ms`, PDE `1.282 ms`, LSMC `17.436 ms`, Salant `0.007 ms`, Empirical `1.115 ms`).
- **`python_b2` (`b2`, `primary_host`, Python 3.12.3 / NumPy 2.6.0 / SciPy 1.18.1):** cold `1,380.955 ms`, median warm **`1,671.526 ms`** (warm runs: `1,344.192, 1,671.526, 2,149.353 ms`, peak RSS `272.258 MB`; Hotelling `462.177 ms`, PDE `52.277 ms`, LSMC `1,122.634 ms`, Salant `0.406 ms`, Empirical `29.837 ms`).
- **Missing aggregator entries:** `engines.rust_b2` and `engines.rust_parity` are `null` in [`benchmarks/results.json`](benchmarks/results.json), so no `b2` Rust runtime or `b2` speedup ratio is reported from that file. Separate Stage 7 `compare_parity.py` audit runs on `b2` are documented in [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md).
- **Full `parity.csv` suite (`n = 799`, World Bank Pink Sheet `Tin`):** recorded runtimes in [`benchmarks/results.json`](benchmarks/results.json) are `5,524.938 ms` (`python_m4`, `parity_bench` `571.538 ms`), `11,076.394 ms` (`python_b2`, `parity_bench` `1,817.556 ms`), `20,171 ms` (`r_m5`), and `10,996 ms` (`stata_mm4`, `parity_ms` `11,183 ms`, `parity_bench` `1,556 ms`).

---

## Mathematical Formulation & Implemented Estimators

Complete derivations, boundary conditions, validation guards, and complexity bounds are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Hotelling (1931) Exhaustible Resource Dynamics (`hotelling.rs`)

For finite reserve stock $\dot{S}(t) = -q(t)$ with $S(0) = S_0 > 0$, discount rate $r > 0$, inverse demand $P(q)$ (linear with optional backstop $\bar{P}_B$ or isoelastic), and extraction cost $C(q, S)$ (constant, quadratic flow, inverse-power stock depletion, or cumulative depletion), maximizing discounted social surplus ($W = U$) or monopoly revenue ($W = Pq$) yields the current-value Hamiltonian $\mathcal{H} = W(q) - C(q, S) - \lambda q$ and generalized Hotelling rule:

$$W'(q(t)) - C_q(q(t), S(t)) = \lambda(t), \qquad \dot{\lambda}(t) = r\lambda(t) + C_S(q(t), S(t)).$$

For linear demand $P(q) = a - bq$ and constant marginal cost $c_0 < a$ ($\Delta = a - c_0$, $\kappa_m = 1$ competitive / $2$ monopoly), the exhaustion date $T^*$ solves

$$g(T^*) \equiv T^* - \frac{1 - e^{-r T^*}}{r} = \frac{\kappa_m b S_0}{\Delta}, \qquad \lambda(t) = \Delta e^{-r(T^* - t)}, \qquad \text{PV}^* = \frac{\Delta^2}{2\kappa_m b r}(1 - e^{-r T^*})^2.$$

Implemented solvers: `solve_hotelling_analytical`, `solve_hotelling_bvp` (RK4 shooting with binding-backstop left-limit continuity), `solve_hotelling_vfi` (100-period continuous-action Bellman VFI with PCHIP interpolation + Brent maximization), and `solve_hotelling_chebyshev` (Chebyshev–Lobatto HJB collocation with analytic Jacobian).

### 2. Pindyck (1978) Optimal Extraction & Exploration (`pindyck.rs`)

Proved reserves $R(t)$ and cumulative discoveries $X(t)$ evolve via exploratory effort $w(t) \ge 0$:

$$\dot{X}(t) = f(w, X) = m w^\gamma e^{-\eta X}, \qquad \dot{R}(t) = f(w, X) - q(t).$$

Under competitive extraction with reserve-dependent unit cost $C_1(R)$ ($C_1'(R) < 0$), equilibrium price obeys

$$\dot{P} = r\bigl[P - C_1(R)\bigr] + C_1'(R) f(w, X),$$

generating Pindyck's U-shaped price path when early discovery effects dominate discounting. Implemented solvers: `solve_pindyck_bvp` (4D Hermite–Simpson collocation BVP with exact free-time transversality $\mathcal{H}(T^*) = 0$) and `solve_pindyck_chebyshev` (2D tensor-product Chebyshev Bellman VFI).

### 3. Dixit & Pindyck (1994) Real Options (`real_options.rs`)

For GBM commodity price $dP_t = (\rho - \delta)P_t\,dt + \sigma P_t\,dW_t$ ($\rho > 0$, $\delta > 0$, $\sigma > 0$), perpetual contingent claims satisfy the Euler–Cauchy ODE with fundamental quadratic roots $\beta_1 > 1 > 0 > \beta_2$:

$$\mathcal{Q}(\beta) = \frac{1}{2}\sigma^2 \beta(\beta - 1) + (\rho - \delta)\beta - \rho = 0,$$

evaluated via Vieta stabilization to eliminate cancellation ($|\mathcal{Q}(\beta_k)| < 10^{-16}$). Optimal perpetual investment entry at sunk cost $I$ and operating flow cost $C$ is:

$$P_I^* = \frac{\beta_1}{\beta_1 - 1}\,\delta\left(I + \frac{C}{\rho}\right), \qquad \frac{\partial P_I^*}{\partial \sigma} > 0.$$

Implemented solvers: `solve_perpetual_entry` (with exact comparative statics), `solve_entry_exit` (`Permanent` abandonment and `ReversibleDixit1989` hysteresis), and `solve_hysteresis_four_trigger` solving the decoupled 4-trigger system $0 < P_A^* < P_M^* < P_R^* < P_I^*$ (investment, mothballing, reactivation, permanent abandonment) with an explicit mothballing-dominance check.

### 4. Crank–Nicolson & Steady-State Free-Boundary PDEs (`pde.rs`)

In log-price coordinates $x = \ln P$ and time-to-maturity $\tau = T - t$, the value function solves the parabolic Linear Complementarity Problem (LCP):

$$\frac{\partial V}{\partial \tau} \ge \mathcal{L} V + f(x), \qquad V \ge g(x), \qquad \left(\frac{\partial V}{\partial \tau} - \mathcal{L} V - f(x)\right)(V - g) = 0,$$

with $\mathcal{L} V = \frac{1}{2}\sigma^2 V_{xx} + \mu_x(x) V_x - \rho V$ (supporting both GBM and risk-neutral 1-factor OU drift with Peclet upwinding guard). Implemented solvers: `solve_crank_nicolson_free_boundary` (4 Rannacher half-steps + Crank–Nicolson $\theta = \frac{1}{2}$, `BrennanSchwartz` direct $O(M)$ LCP or `Psor`, sub-grid $\sqrt{e_i}$ free-boundary extraction), `solve_crank_nicolson_richardson`, `solve_steady_state_free_boundary` (Chebyshev moving-domain Newton solver achieving `2.18e-14` relative trigger error), and `solve_hysteresis_pde` (coupled 3-regime active/mothballed/idle policy iteration).

### 5. Schwartz–Smith (2000) Parallel LSMC (`lsmc.rs`)

Spot log-price decomposes into short-term mean-reverting deviation $\chi_t$ and long-term equilibrium level $\xi_t$, $\ln S_t = \chi_t + \xi_t$:

$$d\chi_t = (-\kappa \chi_t - \lambda_\chi)\,dt + \sigma_\chi\,dW_{\chi, t}^{\mathbb{Q}}, \qquad d\xi_t = (\mu_\xi - \lambda_\xi)\,dt + \sigma_\xi\,dW_{\xi, t}^{\mathbb{Q}}, \qquad \operatorname{Corr}(dW_\chi, dW_\xi) = \rho_{\chi\xi}.$$

Paths evolve using the **exact** bivariate normal transition covariance (zero Euler discretization error) in antithetic pairs across `std::thread::scope` workers. Backward induction (`solve_lsmc_schwartz_smith`) fits continuation values on standardized in-the-money states via Householder QR (`PowerTotalDegree`, `LaguerreTotalDegree`, or `ChebyshevTotalDegree` basis) and evaluates frozen coefficients on an independent out-of-sample path set for an unbiased lower bound. An exact closed-form European call anchor (`schwartz_smith_european_call`) validates the simulator.

### 6. Salant (1976) OPEC Dominant-Firm Fringe Equilibrium (`salant.rs`)

A dominant cartel ($S_{C,0}, c_C$) and competitive fringe ($S_{F,0}, c_F$) compete over demand $P(q_C + q_F)$ with discount rate $r > 0$. In the Open-Loop Cournot–Nash Equilibrium (`solve_salant_olne`), scarcity rents obey:

$$P(t) - c_F \le \lambda_F e^{rt}, \qquad P(Q(t)) + q_C(t) P'(Q(t)) - c_C \le \lambda_C e^{rt},$$

with continuous market price across regime boundaries: optional Phase 0 ($q_C = 0$ when $c_C > c_F$), Phase I (simultaneous extraction), Phase II (cartel monopoly after fringe exhaustion at $T_F$), and optional Phase III backstop limit-pricing. For linear demand without backstop and $c_C \le c_F$, fringe exhaustion decouples to $g(T_F) = b S_{F,0} / (a - 2c_F + c_C)$ with $0 < T_F < T_{\text{comp}} < T_C < T_{\text{mon}}$. Time-consistent feedback strategies are solved on a 2D $(S_C, S_F)$ grid via `solve_salant_mpne`.

### 7. Empirical Calibration & Inference (`calibration.rs`)

- **GBM exact MLE (`estimate_gbm_mle`):** unbiased $n - 1$ DOF variance, Itô-adjusted drift SE, exact Gaussian log-likelihood.
- **1F OU exact Gaussian AR(1) MLE (`estimate_ou_mle`):** conditional AR(1) recovery of $(\kappa, \theta, \sigma, t_{1/2})$, Marriott–Pope/Kendall finite-sample bias diagnostic, observed Hessian SEs.
- **2F Schwartz–Smith Kalman MLE (`estimate_schwartz_smith_kalman`):** Joseph-form PSD covariance updates, Nelder–Mead + BFGS optimization, full $6 \times 6$ observed Hessian SEs when `sigma_obs` is freely estimated (with $5 \times 5$ fallback at boundary).
- **Diagnostics & Inference:** OLS with Classical, White HC1, Newey–West HAC (Bartlett kernel), and one-way cluster SEs (`estimate_ols_with_inference`); mean-reversion tests; Ljung–Box $Q$, Jarque–Bera, Durbin–Watson; likelihood-ratio tests; Politis–Romano (1994) stationary block bootstrap and regime-shift permutation tests.

### Module Map (`crates/hotelling-core/src/`)

| Module | Responsibility |
| :--- | :--- |
| `hotelling.rs` | Hotelling (1931) analytical, BVP, 100p VFI, Chebyshev HJB |
| `pindyck.rs` | Pindyck (1978) 4D Pontryagin BVP & 2D Chebyshev VFI |
| `real_options.rs` | Dixit–Pindyck (1994) analytical entry, exit, Dixit (1989), 4-trigger hysteresis |
| `pde.rs` | Crank–Nicolson LCP (`BrennanSchwartz`/`Psor`), Richardson, steady-state & 3-regime PDEs |
| `lsmc.rs` | 2-factor Schwartz–Smith exact simulation & parallel Householder-QR LSMC |
| `salant.rs` | Salant (1976) open-loop Nash (OLNE) & Markov-Perfect feedback Nash (MPNE) |
| `calibration.rs` | GBM/OU/2F Kalman MLE, OLS/HC1/HAC/cluster SEs, bootstrap & permutation tests |
| `linalg.rs` | LU, Cholesky, Householder QR, Thomas/Brennan–Schwartz/PSOR, Jacobi eigen, RK4/RK45, simplex LP |
| `numerics.rs` | Neumaier sum, Welford variance, log-sum-exp, `erfc`, Genz `bivariate_norm_cdf`, PCHIP, Brent |
| `rng.rs` | `Xoshiro256StarStar` + `SplitMix64` seeding + exact $2^{128}$ `jump()` |
| `io.rs` | Zero-dep CSV/Pink Sheet loader and JSON serializer |
| `error.rs` | Structured `HotellingError` and `Result<T>` |

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

This builds `target/release/hotelling` offline using only the Rust standard library.

### CLI Usage

```bash
# Self-contained synthetic energy-economics walkthrough
./target/release/hotelling demo

# Empirical estimation (GBM/OU/2F Kalman MLE, block bootstrap, permutation, real options)
./target/release/hotelling estimate \
  --input crates/hotelling-core/tests/fixtures/wb_pinksheet_exhaustible_slice.csv \
  --commodity Tin \
  --threads 8 \
  --output /tmp/hotelling_estimate.json

# Full parity suite across all solvers on a Pink Sheet or generic price CSV
./target/release/hotelling parity \
  --input benchmarks/data/parity.csv \
  --output /tmp/hotelling_parity.json

# Cold + warm timing benchmark (1 cold + 3 warm runs, 50,000 LSMC + 20,000 OOS paths)
./target/release/hotelling bench \
  --input benchmarks/data/scale.csv \
  --runs 3 \
  --paths 50000 \
  --output /tmp/hotelling_bench.json
```

Additional domain subcommands are available: `hotelling`, `pindyck`, `real-options`, `pde`, `lsmc`, `salant`, `calibrate`, and `benchmark` (run `./target/release/hotelling --help` for flags and `--json` output).

### Rust Library API Example

```rust
use hotelling_core::hotelling::{
    solve_hotelling_analytical, DemandSpec, ExtractionCostSpec, HotellingParams, MarketStructure,
};
use hotelling_core::real_options::{solve_perpetual_entry, GbmOptionParams};
use hotelling_core::salant::{solve_salant_olne, SalantParams};
use hotelling_core::Result;

fn main() -> Result<()> {
    // 1. Hotelling (1931) competitive exhaustible extraction
    let h_params = HotellingParams {
        s0: 100.0,
        r: 0.05,
        demand: DemandSpec::Linear { a: 120.0, b: 2.0, backstop: None },
        cost: ExtractionCostSpec::Constant { c0: 20.0 },
        market: MarketStructure::Competitive,
    };
    let h_sol = solve_hotelling_analytical(&h_params, 101)?;
    println!("Hotelling T* = {:.6}, PV = {:.4}", h_sol.exhaustion_time, h_sol.present_value);

    // 2. Dixit-Pindyck (1994) perpetual investment trigger
    let ro = solve_perpetual_entry(&GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        investment_cost: 100.0,
    })?;
    println!("Entry trigger P* = {:.6} ({:.3}x Marshallian)", ro.entry_trigger, ro.option_multiplier);

    // 3. Salant (1976) OPEC dominant-firm vs. competitive-fringe OLNE
    let sal = solve_salant_olne(
        &SalantParams {
            s_cartel: 400.0,
            s_fringe: 200.0,
            c_cartel: 10.0,
            c_fringe: 10.0,
            r: 0.05,
            demand: DemandSpec::Linear { a: 100.0, b: 1.0, backstop: None },
        },
        101,
    )?;
    println!(
        "Salant T_F = {:.4}, T_C = {:.4}, P(0) = {:.4}",
        sal.t_fringe_exhaustion, sal.t_cartel_exhaustion, sal.initial_price
    );
    Ok(())
}
```

---

## Python, R & Stata Wrappers (Zero Extra Crates)

Researchers can call the compiled pure-Rust `hotelling` binary (`hotelling-cli`) directly from Python, R, or Stata without FFI toolchains, C compilers, or extra Rust crates. Every wrapper auto-discovers the binary (`bin_path` / `HOTELLING_BIN` → `$CARGO_TARGET_DIR` → repo/CWD `target/{release,debug}/` → `PATH`) and marshals data via temporary CSV and JSON.

- **Python ([`wrappers/python/hotelling_py.py`](wrappers/python/hotelling_py.py)):** stdlib + NumPy only; returns frozen dataclasses with `float64` `numpy.ndarray` fields (`python3 wrappers/python/hotelling_py.py --doctest`).
- **R ([`wrappers/r/hotelling.R`](wrappers/r/hotelling.R)):** `data.table::fwrite` + built-in pure-R JSON decoder (no `jsonlite`); returns tidy S3 lists and `data.frame` tables (`$summary`, `$model_fit`, `$mean_reversion`, `$diagnostics`, `$real_options`).
- **Stata ([`wrappers/stata/hotelling.ado`](wrappers/stata/hotelling.ado)):** built-in Stata + Mata JSON parser (zero SSC packages); `estimate` posts `e(b)`, `e(V)`, and scalars to `e()` / `r()`, and theoretical subcommands populate `r()`.

---

## Numerical Parity & Verification

**Parity Target:** `1e-9` across analytical Dixit–Pindyck triggers, Hotelling scarcity rents, Salant equilibria, and steady-state PDE free boundaries.

### Table 3 — Cross-Engine Deterministic Scalar Parity (`benchmarks/results.json`, `scale.csv`)

All four Rust fleet runs (`rust_m5`, `rust_m4`, `rust_mm4`, `rust_ms5`) are **bit-identical** (`0.000e+00` spread) on every deterministic scalar below.

| Metric | Rust (`m5`/`m4`/`mm4`/`ms5`) | Python (`m4`/`b2`) | R 4.6.2 (`m5`) | StataNow 19.5 (`mm4`) | `max_abs_diff` (`\|Rust - Other\|`) | Max Rel Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dixit_pindyck_trigger` | `28.308609288514045` | `28.30860928851405` | `28.30860928851405` | `28.30860928851405` | `3.553e-15` | `1.255e-16` |
| `pde_200x1000_cn_trigger` | `28.31750552377395` | `28.317505523774138` | `28.317505523773722` | `28.317505523774138` | `2.274e-13` | `8.029e-15` |
| `pde_steady_state_rel_err` | `2.1836896818598035e-14` | `2.783576847336232e-13` (`m4`) / `8.973207600745743e-14` (`b2`) | `2.6605874284728638e-14` | `2.206279575120422e-13` | `2.565e-13` | — |
| `hotelling_chebyshev_rent_rel_err` | `1.7597847814679706e-10` | `1.7598250997512436e-10` (`m4`) / `1.7598227958493423e-10` (`b2`) | `1.7598285556040954e-10` | `1.7597893892717733e-10` | `4.377e-15` | — |
| `hotelling_100p_vfi_pv` | `7368.955393718211` | `7368.955393699847` | `7368.955393701127` | `7368.955393715079` | `1.836e-08` | `2.492e-12` |
| `salant_residual_norm` | `2.2737367544323206e-13` | `2.2737367544323206e-13` | `2.2737367544323206e-13` | `2.2737367544323206e-13` | `0.000e+00` | `0.000e+00` |
| `empirical_gbm_sigma` | `0.4413766902621589` | `0.4413766902621599` | `0.44137669026215975` | `0.44137669026215803` | `9.992e-16` | `2.264e-15` |
| `empirical_ou_kappa` | `0.13319139730141133` | `0.13319139730138332` | `0.13319139730076748` | `0.1331913973008224` | `6.438e-13` | `4.834e-12` |

### Full `parity.csv` Suite & Stochastic LSMC Consistency

- **92 deterministic metrics on `parity.csv` (`n = 799`, World Bank Pink Sheet `Tin`)** across `python_b2`, `python_m4`, `r_m5`, and `stata_mm4` in [`benchmarks/results.json`](benchmarks/results.json): `max_abs_diff` across all 92 fields is **`1.523e-08`** on `hotelling.comp_pv_vfi_100p ≈ 7368.96` (`rel = 2.067e-12`), and the largest non-residual relative difference is **`3.465e-12`** on `empirical.mr_r_squared` (`abs_diff = 6.661e-16`). The exact European call anchor (`lsmc.european_call_exact = 7.904185275515448`) matches identically (`max_abs_diff = 0.000e+00`) across all four records.
- **Stage 7 Rust-vs-Python parity audit ([`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)):** `75/75` strict deterministic checks passed within `1e-9` on both `parity.csv` (`max_effective_diff = 2.49e-12`) and `scale.csv` (`max_effective_diff = 1.04e-11`), plus `3/3` stochastic checks on each dataset.
- **Stochastic LSMC (`50,000` IS + `20,000` OOS paths, independent PRNGs) in `benchmarks/results.json`:**
  - `rust_m5`/`rust_m4`/`rust_mm4` (10T): IS `65.515130 ± 0.292701`, OOS `64.916078`
  - `rust_ms5` (18T): IS `65.684209 ± 0.289458`, OOS `63.955340`
  - `python_m4` / `python_b2`: IS `65.233047 ± 0.288502`, OOS `64.276062`
  - `r_m5`: IS `65.073104 ± 0.290974`, OOS `64.147425`
  - `stata_mm4`: IS `64.991986 ± 0.285209`, OOS `64.258163`
  - Every pairwise in-sample difference lies within `z <= 1.70` combined standard errors (widest pair: `rust_ms5` vs. `stata_mm4`, `diff = 0.692224`, `comb_se = 0.406362`, `z = 1.70`).

### Empirical Data Provenance

Empirical validation uses nominal monthly prices from the **World Bank Prospects Group Commodity Markets Outlook ("Pink Sheet")**, extracted from `b1/finobservatory/data/parquet/wb_pinksheet.parquet` (`$REAL_DATA_DIR/wb_energy_commodities_real.csv`, 15,000 rows, `1960-01-01` to `2026-07-01`). A verbatim 186,575-byte exhaustible-commodity test slice (`Tin`, `Zinc`, `Silver`, `Urea`, `TSP`; 3,755 data rows) is committed at [`crates/hotelling-core/tests/fixtures/wb_pinksheet_exhaustible_slice.csv`](crates/hotelling-core/tests/fixtures/wb_pinksheet_exhaustible_slice.csv). `hotelling_core::io::load_pinksheet_series` parses any canonical Pink Sheet CSV (`freq,variant,date,commodity,unit,value`), including crude oil, natural gas, and coal when present. See [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

### Running Local CI & Parity Checks

All CI is 100% local (zero `.github/workflows/` files).

```bash
# Full 8-gate local CI (zero workflows, zero external deps, zero unwrap/expect/unsafe,
# file sizes < 2 MB, fmt, clippy -D warnings, doc -D warnings, debug+release tests, CLI JSON smoke)
bash scripts/verify.sh

# Independent Python oracle parity & benchmark check
python3 benchmarks/compare_parity.py --runs 3 --paths 50000
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. least:** Speedups are largest in nested dynamic optimization and simulation loops — `24.83x`–`68.71x` on Hotelling 100-period VFI + Chebyshev HJB, `15.84x`–`44.24x` on `200 × 1000` Crank–Nicolson + steady-state PDEs, and `9.63x`–`26.05x` on 50k-path LSMC. On 10,000-row empirical CSV GBM + OU MLE, speedups are smaller (`9.38x`–`17.53x`) because file parsing and O(n) moment loops dominate.
- **Single-core vs. multi-core scaling:** Whole-benchmark scaling from 1 thread to 10–18 threads is `2.62x` (`mm4`, 10T), `2.89x` (`m5`, 10T), `3.04x` (`m4`, 10T), and `3.77x` (`ms5`, 18T). Only LSMC, stationary block bootstrap, and regime-shift permutation tests parallelize via `std::thread::scope`; Hotelling VFI, Crank–Nicolson PDE, Salant OLNE, and CSV MLE run single-threaded (~`11`–`12 ms` serial floor), and backward-induction QR steps synchronize at each exercise date. At equal thread counts (`10`), `rust_m4`, `rust_m5`, and `rust_mm4` produce bit-identical LSMC results (`65.51513021723704`); changing to `18` threads (`rust_ms5`) alters the RNG substream partition within Monte Carlo error (`65.68420945374902`).
- **Spot-only 2-factor Schwartz–Smith identifiability:** From a single spot price series (without futures curves), market prices of risk $(\lambda_\chi, \lambda_\xi)$ are unidentified, and the physical-measure Kalman likelihood surface can exhibit flat ridges where local optimizers converge to distinct modes. On `Tin` (`parity.csv`) in `benchmarks/results.json`, R converged to a high-$\kappa$ mode (`kappa = 8.381559`, `sigma_xi = 0.282168`, `rho = -0.894851`, `LL = 1251.140993`), whereas Python and Stata converged to a slow-reversion mode (`kappa = 0.043671` / `0.043670`, `sigma_xi = 0.000868` / `0.000335`, `rho = 0.993008` / `0.994910`, `LL = 1203.794686` / `1203.794703`). Evaluated at identical parameters, Kalman log-likelihoods and innovation diagnostics agree across engines to `< 1e-12` ([`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md)).
- **Finite-grid PDE discretization:** The `200 × 1000` Crank–Nicolson trigger (`28.31750552377395`) carries $O(\Delta x^2 + \Delta\tau^2)$ discretization error (`3.14e-4` relative to the analytical perpetual trigger `28.308609288514045`). Use `solve_steady_state_free_boundary` (`2.18e-14` relative error) or `solve_crank_nicolson_richardson` when high-precision perpetual triggers are needed.
- **Aggregator gaps:** `benchmarks/results.json` records `engines.rust_b2: null` and `engines.rust_parity: null`; `rust_m4`, `rust_m5`, `rust_mm4`, and `rust_ms5` contain complete Rust scale benchmark records.

---

## Companion Documentation

- [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md) — Complete mathematical derivations, boundary conditions, validation guards, and complexity table.
- [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md) — World Bank Pink Sheet source lineage, full 20-commodity inventory, and committed slice specification.
- [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md) — Full 20-series real World Bank Pink Sheet & U.S. Treasury yield curve empirical replication generated by [`examples/real_data_analysis.py`](examples/real_data_analysis.py).
- [`docs/PHD_GUIDE.md`](docs/PHD_GUIDE.md) — PhD econometrics & finance guide paired with [`examples/phd_replication.rs`](examples/phd_replication.rs).
- [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) — Stage 7 adversarial numerical, econometric, and benchmark-fairness audit report (7 library defects fixed, post-fix verification).

---

## Academic References

1. Hotelling, H. (1931). "The Economics of Exhaustible Resources." *Journal of Political Economy*, 39(2), 137–175.
2. Salant, S. W. (1976). "Exhaustible Resources and Industrial Structure: A Nash-Cournot Approach to the World Oil Market." *Journal of Political Economy*, 84(5), 1079–1093.
3. Pindyck, R. S. (1978). "The Optimal Exploration and Production of Nonrenewable Resources." *Journal of Political Economy*, 86(5), 841–861.
4. Dixit, A. K., & Pindyck, R. S. (1994). *Investment under Uncertainty*. Princeton University Press.
5. Dixit, A. K. (1989). "Entry and Exit Decisions under Uncertainty." *Journal of Political Economy*, 97(3), 620–638.
6. Brennan, M. J., & Schwartz, E. S. (1977). "The Valuation of American Put Options." *Journal of Finance*, 32(2), 449–462.
7. Schwartz, E. S. (1997). "The Stochastic Behavior of Commodity Prices: Implications for Valuation and Hedging." *Journal of Finance*, 52(3), 923–973.
8. Schwartz, E. S., & Smith, J. E. (2000). "Short-Term Variations and Long-Term Dynamics in Commodity Prices." *Management Science*, 46(7), 893–911.
9. Longstaff, F. A., & Schwartz, E. S. (2001). "Valuing American Options by Simulation: A Simple Least-Squares Approach." *Review of Financial Studies*, 14(1), 113–147.
10. Politis, D. N., & Romano, J. P. (1994). "The Stationary Bootstrap." *Journal of the American Statistical Association*, 89(428), 1303–1313.

## License

MIT License — see [`LICENSE`](LICENSE).
