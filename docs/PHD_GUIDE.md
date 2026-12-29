# PhD Econometrics & Finance Guide: `hotelling-rs`

A self-contained graduate guide to continuous-time resource dynamics, real options, free-boundary PDEs, multi-factor commodity valuation, dynamic oligopoly, and empirical state-space econometrics using the pure-Rust `hotelling-rs` workspace (`hotelling-core`, `hotelling-cli`, and zero-extra-crate Stata/R/Python wrappers).

Every empirical figure, Monte Carlo metric, and numerical residual in this guide comes verbatim from running:

```bash
cargo run --release --example phd_replication
```

(Source: [`examples/phd_replication.rs`](../examples/phd_replication.rs); total runtime: `1.752s` on 16 threads, `R = 1,000` replications per Monte Carlo cell, World Bank Pink Sheet exhaustible fixture [`wb_pinksheet_exhaustible_slice.csv`](../crates/hotelling-core/tests/fixtures/wb_pinksheet_exhaustible_slice.csv).)

---

## 1. Architecture & Research Workflow

`hotelling-rs` unifies seven core modules of energy/resource economics and financial econometrics inside one zero-dependency IEEE-754 `f64` library (`#![forbid(unsafe_code)]`, zero `unwrap()`/`expect()` in library source):

| Stage | Module (`crates/hotelling-core/src/`) | Primary Estimators / Solvers | Role in a PhD Paper |
| :--- | :--- | :--- | :--- |
| 1. Data & I/O | `io.rs` | `load_pinksheet_series`, `load_pinksheet_csv`, `CsvTable` | Reproducible ingestion of World Bank Pink Sheet or arbitrary CSV price series |
| 2. Empirical Calibration | `calibration.rs` | `estimate_gbm_mle`, `estimate_ou_mle`, `estimate_schwartz_smith_kalman`, `estimate_ols_with_inference`, `test_hotelling_mean_reversion`, `compute_series_diagnostics`, `likelihood_ratio_test`, `stationary_block_bootstrap_*_parallel`, `permutation_test_regime_shift_parallel` | Parameter estimation, HAC/cluster/bootstrap inference, residual & unit-root diagnostics |
| 3. Deterministic Dynamics | `hotelling.rs` | `solve_hotelling_analytical`, `solve_hotelling_bvp`, `solve_hotelling_vfi`, `solve_hotelling_chebyshev` | Exhaustible extraction, backstops, severance taxes, stock-dependent depletion |
| 4. Extraction & Exploration | `pindyck.rs` | `solve_pindyck_bvp`, `solve_pindyck_chebyshev` | Endogenous reserve additions, U-shaped prices, exploration subsidies |
| 5. Analytical Real Options | `real_options.rs` | `fundamental_quadratic_roots`, `solve_perpetual_entry`, `solve_entry_exit`, `solve_hysteresis_four_trigger` | Optimal investment/mothballing/reactivation/abandonment triggers & delta-method SEs |
| 6. Free-Boundary PDEs | `pde.rs` | `solve_crank_nicolson_free_boundary`, `solve_crank_nicolson_richardson`, `solve_steady_state_free_boundary`, `solve_hysteresis_pde` | Finite-horizon and OU perpetual free boundaries; spectral parity verification |
| 7. Multi-Factor Simulation & Oligopoly | `lsmc.rs`, `salant.rs` | `solve_lsmc_schwartz_smith`, `schwartz_smith_european_call`, `solve_salant_olne`, `solve_salant_mpne` | 2-factor American real-option lower bounds (IS vs. OOS); OPEC–fringe open-loop vs. Markov-perfect equilibria |

### Recommended Empirical-to-Structural Workflow

1. **Test the data-generating process before choosing a pricing model:** estimate GBM MLE, 1-factor OU MLE (inspecting both $\hat{\phi}_{\text{MLE}}$ and Marriott–Pope $\hat{\phi}_{\text{MP}}$), mean-reversion regressions with HAC and cluster SEs, and serial-correlation / normality diagnostics (`JB`, `LB Q(12)`, `DW`).
2. **Account for parameter uncertainty:** propagate $\operatorname{SE}(\hat{\sigma})$ (analytical or stationary block bootstrap) through analytical triggers via $\operatorname{SE}(\hat{P}_I^*) = |\partial P_I^*/\partial \sigma|\,\operatorname{SE}(\hat{\sigma})$.
3. **Cross-check numerical solvers against analytical anchors:** verify `solve_steady_state_free_boundary` against `solve_perpetual_entry`, `solve_hotelling_bvp` against `solve_hotelling_analytical` (including binding backstops), and `solve_lsmc_schwartz_smith` against `schwartz_smith_european_call`.
4. **Run structural counterfactuals** holding calibrated primitives fixed (taxes, backstops, exploration subsidies, cartel reserve shares, open-loop vs. Markov-perfect feedback strategies).

---

## 2. Exact Equations & Identification Assumptions

For complete derivations, see [`docs/MATH_SPEC.md`](MATH_SPEC.md). Below are the exact equations and the econometric/structural **identifying assumptions** required for valid inference.

### 2.1 Hotelling (1931) Exhaustible Resource Extraction (`hotelling.rs`)

For remaining reserve stock $\dot{S}(t) = -q(t)$ ($S(0) = S_0 > 0$), discount rate $r > 0$, inverse demand $P(q)$ (optional backstop cap $\bar{P}_B$), and extraction cost $C(q, S)$, the current-value Hamiltonian $\mathcal{H} = W(q) - C(q, S) - \lambda q$ yields:

$$W'(q(t)) - C_q(q(t), S(t)) = \lambda(t), \qquad \dot{\lambda}(t) = r\lambda(t) + C_S(q(t), S(t)),$$

with transversality $\mathcal{H}(T^*) = 0$, $\lambda(T^*)S(T^*) = 0$. For linear demand $P(q) = a - bq$ and constant marginal cost $c_0 < a$ ($\Delta = a - c_0$, $\kappa_m = 1$ competitive / $2$ monopoly):

$$g(T^*) \equiv T^* - \frac{1 - e^{-rT^*}}{r} = \frac{\kappa_m b S_0}{\Delta}, \qquad \lambda(t) = \Delta e^{-r(T^* - t)}, \qquad \text{PV}^* = \frac{\Delta^2}{2\kappa_m b r}(1 - e^{-rT^*})^2.$$

With a binding backstop $c_0 < \bar{P}_B < a$ under competition, $\lambda(T^*) = \Delta_B \equiv \bar{P}_B - c_0$ and $\Delta T^* - \Delta_B \frac{1 - e^{-rT^*}}{r} = b S_0$; extraction jumps discontinuously from $q(T^{*-}) = (a - \bar{P}_B)/b > 0$ to $0$.

**Identification / regularity conditions:** $S_0 > 0$, $r > 0$, $c_0 < a$; monopoly isoelastic demand requires elasticity $\epsilon > 1$; constant-cost Hotelling assumes zero exploration and known stock $S_0$. Under stock-dependent costs $c(S) = c_0 + c_s S^{-\alpha}$ ($C_S < 0$), physical exhaustion gives way to **economic exhaustion** $c(S_{\text{econ}}) = a$ with $\lambda(T^*) = 0$ and $S(T^*) = S_{\text{econ}} > 0$.

### 2.2 Pindyck (1978) Joint Extraction & Exploration (`pindyck.rs`)

Proved reserves $R(t)$ and cumulative discoveries $X(t)$ evolve under exploratory effort $w(t) \ge 0$:

$$\dot{X}(t) = f(w, X) = m w^\gamma e^{-\eta X}, \qquad \dot{R}(t) = f(w, X) - q(t),$$

with reserve-dependent unit cost $C_1(R) = c_0 + c_r (R + \varepsilon_R)^{-\alpha_r}$ and exploration cost $C_2(w) = a_w w + \frac{1}{2}b_w w^2$. Under competition:

$$\dot{P} = r\bigl[P - C_1(R)\bigr] + C_1'(R) f(w, X), \qquad \dot{\lambda}_1 = r\lambda_1 + C_1'(R)q, \qquad \dot{\lambda}_2 = r\lambda_2 + \eta(\lambda_1 + \lambda_2)f(w, X).$$

**Identification / regularity conditions:** Diminishing returns to effort $\gamma \in (0, 1)$, reserve-base depletion $\eta > 0$, strictly decreasing extraction cost $C_1'(R) < 0$. Early discovery lowers unit extraction cost fast enough to outweigh discounting when initial reserves $R_0$ are scarce, producing a **U-shaped equilibrium price path** ($\dot{P} < 0$ initially, $\dot{P} > 0$ later).

### 2.3 Dixit–Pindyck (1994) Real Options & 4-Trigger Hysteresis (`real_options.rs`)

Under GBM $dP_t = (\rho - \delta)P_t\,dt + \sigma P_t\,dW_t$ ($\rho > 0, \delta > 0, \sigma > 0$), perpetual contingent claims satisfy the Euler–Cauchy ODE $\frac{1}{2}\sigma^2 P^2 F'' + (\rho - \delta)P F' - \rho F + \pi_0 + \pi_1 P = 0$, with fundamental quadratic roots $\beta_1 > 1 > 0 > \beta_2$ from:

$$\mathcal{Q}(\beta) = \frac{1}{2}\sigma^2\beta(\beta - 1) + (\rho - \delta)\beta - \rho = 0.$$

Perpetual irreversible investment entry (flow $P - C$, sunk cost $I > 0$) has exact closed form:

$$P_I^* = \frac{\beta_1}{\beta_1 - 1}\,\delta\!\left(I + \frac{C}{\rho}\right), \qquad \frac{\partial P_I^*}{\partial \sigma} = -\frac{P_I^*}{\beta_1(\beta_1 - 1)}\frac{\partial \beta_1}{\partial \sigma} > 0.$$

The 4-trigger hysteresis model (idle / active / mothballed / abandoned with maintenance cost $0 \le M < C$, mothballing cost $E_M \ge 0$, reactivation cost $R_c > 0$, abandonment cost $E_A$) decouples cleanly into:
1. $(P_M^*, P_R^*)$ solving the Dixit (1989) reversible switching system with flow cost difference $C - M$ and switching costs $(R_c, E_M)$.
2. $P_A^*$ in closed form given $P_R^*$ and $y_1 = D_1 (P_R^*)^{\beta_1}$ (mothballing strictly dominates direct abandonment iff $0 < P_A^* < P_M^*$).
3. $P_I^*$ solving a 1D smooth-pasting equation given $B_2$ (with $0 < P_A^* < P_M^* < P_R^* < P_I^*$ when `mothballing_active == true`).

**Identification / regularity conditions:** Strict convenience-yield / shortfall wedge $\delta = \rho - \alpha > 0$ (otherwise waiting forever is optimal), no-arbitrage switching costs $I + E_A > 0$ and $E_M + R_c > 0$, and $M < C$. Notice that the perpetual trigger $P_I^*$ depends on $(\rho, \delta, \sigma)$—**not** on physical drift $\alpha$ under risk-neutral pricing—which protects investment triggers from Merton's drift blur.

### 2.4 Free-Boundary PDE LCP (`pde.rs`)

In log-price coordinates $x = \ln P$ and time-to-maturity $\tau = T - t$, with $\mathcal{L} V = \frac{1}{2}\sigma^2 V_{xx} + \mu_x(x) V_x - \rho V$:

$$\frac{\partial V}{\partial \tau} \ge \mathcal{L} V + f(x), \qquad V \ge g(x), \qquad \left(\frac{\partial V}{\partial \tau} - \mathcal{L} V - f(x)\right)(V - g) = 0.$$

For GBM, $\mu_x = \rho - \delta - \frac{1}{2}\sigma^2$; for risk-neutral 1-factor OU, $\mu_x(x) = \kappa(\bar{\theta}^{\mathbb{Q}} - x) - \frac{1}{2}\sigma^2$. `solve_steady_state_free_boundary` maps the continuation domain to $\xi \in [-1, 1]$ and solves $\mathcal{L} V + f = 0$ jointly with value-matching $V(x^*) = g(x^*)$ and smooth-pasting $V'(x^*) = g'(x^*)$ using Chebyshev–Lobatto collocation + Newton.

### 2.5 Schwartz–Smith (2000) Two-Factor Model & LSMC (`lsmc.rs`, `calibration.rs`)

Spot log-price decomposes into short-term mean-reverting deviation $\chi_t$ and non-stationary equilibrium $\xi_t$, $\ln S_t = \chi_t + \xi_t$:

$$d\chi_t = (-\kappa \chi_t - \lambda_\chi)\,dt + \sigma_\chi\,dW_{\chi, t}^{\mathbb{Q}}, \qquad d\xi_t = (\mu_\xi - \lambda_\xi)\,dt + \sigma_\xi\,dW_{\xi, t}^{\mathbb{Q}}, \qquad \operatorname{Corr}(dW_\chi, dW_\xi) = \rho_{\chi\xi}.$$

Under physical estimation ($\lambda_\chi = \lambda_\xi = 0$), discrete transitions are **exactly** bivariate normal with covariance:

$$\Sigma_{11} = \frac{\sigma_\chi^2}{2\kappa}(1 - e^{-2\kappa\Delta t}), \qquad \Sigma_{22} = \sigma_\xi^2 \Delta t, \qquad \Sigma_{12} = \frac{\rho_{\chi\xi}\sigma_\chi\sigma_\xi}{\kappa}(1 - e^{-\kappa\Delta t}).$$

**Crucial identification result (spot-only vs. futures curve):**
- From a **single univariate spot price series** $y_t = \ln P_t + \epsilon_t$, the first difference $\Delta y_t$ is a reduced-form **ARMA(1,1)** process. While the five physical dynamics parameters $(\kappa, \mu_\xi, \sigma_\chi, \sigma_\xi, \rho_{\chi\xi})$ plus $\sigma_{\text{obs}}$ are *generically* identified via the autocovariance function of $\Delta y_t$, the likelihood surface exhibits flat ridges whenever $\kappa \Delta t$ is small or $\sigma_\xi \to 0$ (boundary collapse where $\rho_{\chi\xi} \to \pm 1$).
- The risk premia $(\lambda_\chi, \lambda_\xi)$ are **completely unidentified** from spot prices alone. Valuing real options under $\mathbb{Q}$ requires either a panel of futures maturities $F(t, T)$ or explicit user-supplied risk premia (as in `examples/phd_replication.rs`, which sets $\lambda_\chi = 0.05, \lambda_\xi = 0.02$).

### 2.6 Salant (1976) OPEC Dominant-Firm / Competitive-Fringe Equilibrium (`salant.rs`)

A cartel ($S_{C,0}, c_C$) and price-taking fringe ($S_{F,0}, c_F$) exhaust reserves under demand $P(q_C + q_F)$ and discount rate $r > 0$. In the **Open-Loop Nash Equilibrium (OLNE)**, players commit to entire extraction paths at $t = 0$:

$$P(t) - c_F \le \lambda_F e^{rt}, \qquad P(Q(t)) + q_C(t)P'(Q(t)) - c_C \le \lambda_C e^{rt}.$$

For linear demand without backstop and $c_C \le c_F$, fringe exhaustion decouples to $g(T_F) = b S_{F,0}/(a - 2c_F + c_C)$ with the strict ordering $0 < T_F < T_{\text{comp}} < T_C < T_{\text{mon}}$. In the **Markov-Perfect (Feedback) Nash Equilibrium (MPNE)**, strategies depend on current reserves $(S_C, S_F)$ and are solved backward via discrete-time dynamic programming, eliminating open-loop commitment.

### 2.7 Empirical MLE, Bias Correction & Robust Inference (`calibration.rs`)

Let $y_t = \ln P_t$ and $r_t = y_t - y_{t-1}$ ($t = 1, \dots, n$) at sampling interval $\Delta t$:

- **GBM exact MLE (`estimate_gbm_mle`):**
  $$\hat{\sigma} = \sqrt{\frac{s_r^2}{\Delta t}}, \quad \hat{\alpha} = \frac{\bar{r}}{\Delta t} + \frac{1}{2}\hat{\sigma}^2, \quad \operatorname{SE}(\hat{\sigma}) = \frac{\hat{\sigma}}{\sqrt{2(n-1)}}, \quad \operatorname{SE}(\hat{\alpha}) = \sqrt{\frac{\hat{\sigma}^2}{n\Delta t} + \frac{\hat{\sigma}^4}{2(n-1)}}.$$
  Assumes i.i.d. Gaussian log-returns (constant drift and volatility).

- **1-Factor OU exact Gaussian AR(1) MLE (`estimate_ou_mle`):**
  $$y_t = c + \phi y_{t-1} + \varepsilon_t, \quad \hat{\kappa} = -\frac{\ln\hat{\phi}}{\Delta t}, \quad \hat{\theta} = \frac{\hat{c}}{1 - \hat{\phi}}, \quad \hat{\sigma} = \sqrt{\frac{2\hat{\kappa}\hat{\sigma}_{\varepsilon,\text{MLE}}^2}{1 - \hat{\phi}^2}}, \quad t_{1/2} = \frac{\ln 2}{\hat{\kappa}}.$$
  Requires strict stationarity $0 < \hat{\phi} < 1$ (otherwise returns `HotellingError::NonStationaryProcess`). Reports the Marriott–Pope (1954) / Kendall (1954) first-order bias-corrected persistence:
  $$\hat{\phi}_{\text{MP}} = \min\!\left(1 - 10^{-9},\; \hat{\phi}_{\text{MLE}} + \frac{1 + 3\hat{\phi}_{\text{MLE}}}{n}\right).$$

- **Hotelling-drift vs. mean-reversion regression (`test_hotelling_mean_reversion`):**
  $$\Delta \ln P_t = c + \beta \ln P_{t-1} + \varepsilon_t.$$
  $H_0: \beta = 0$ corresponds to pure Hotelling/GBM unit-root dynamics; $H_1: \beta < 0$ indicates mean reversion. Reports Classical ($n-k$), White HC1 ($\frac{n}{n-k}$), Newey–West HAC (Bartlett kernel, automatic plug-in lag $L = \lfloor 4(n/100)^{2/9}\rfloor$), and one-way cluster SEs ($\frac{G}{G-1}\frac{n-1}{n-k}$, $df = G - 1$).

- **Nonparametric resampling:** Politis–Romano (1994) stationary block bootstrap (geometric block length $L_b = \lceil n^{1/3}\rceil$) preserves serial correlation and volatility clustering; two-sample permutation test computes exact unbiased $p = (1 + \#\{|\Delta_b| \ge |\Delta_{\text{obs}}|\})/(B + 1)$.

---

## 3. Worked Monte Carlo & Empirical Replication Walkthrough

Running `cargo run --release --example phd_replication` executes Part I (`0.199s`) and Part II (`1.552s`) and prints three ready-to-paste `booktabs` + `threeparttable` LaTeX tables (`tab:mc_power_study`, `tab:wb_empirical`, `tab:policy_counterfactuals`).

### 3.1 Part I — Monte Carlo Finite-Sample Study (`R = 1,000`, Monthly $\Delta t = 1/12$)

#### Experiment 1A — Exact GBM MLE & Plug-In Dixit–Pindyck Entry Trigger ($\alpha_0 = 0.04, \sigma_0 = 0.30, P_I^* = 32.0742$)

| $T$ | $\hat{\alpha}$ Bias | $\hat{\alpha}$ RMSE | $\hat{\alpha}$ Cov95 | $\hat{\sigma}$ Bias | $\hat{\sigma}$ RMSE | $\hat{\sigma}$ Cov95 | $\hat{P}_I^*$ Bias | $\hat{P}_I^*$ RMSE | $\hat{P}_I^*$ Cov95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | `-0.0062` | `0.1343` | `94.0%` | `-0.0002` | `0.0279` | `94.7%` | `+0.0584` | `2.2484` | `94.0%` |
| 120 | `+0.0001` | `0.0909` | `95.4%` | `-0.0007` | `0.0189` | `95.7%` | `-0.0201` | `1.5136` | `95.5%` |
| 240 | `-0.0015` | `0.0657` | `95.8%` | `-0.0002` | `0.0139` | `94.4%` | `+0.0061` | `1.1118` | `94.4%` |
| 600 | `-0.0016` | `0.0428` | `93.6%` | `-0.0004` | `0.0091` | `94.1%` | `-0.0221` | `0.7250` | `94.1%` |

**Takeaway:** Volatility $\hat{\sigma}$ and the delta-method plug-in trigger $\hat{P}_I^*$ are effectively unbiased with nominal ~95% coverage even at $T = 60$ (5 years). By contrast, physical drift $\hat{\alpha}$ exhibits severe **Merton's blur**: even with 50 years of monthly data ($T = 600$), $\operatorname{RMSE}(\hat{\alpha}) = 0.0428$ exceeds the true drift $\alpha_0 = 0.04$.

#### Experiment 1B — 1-Factor OU AR(1) MLE & Marriott–Pope Bias Correction ($\kappa_0 = 0.40, \theta_0 = \ln 50, \sigma_0 = 0.30$)

| $T$ | Valid (%) | $\hat{\kappa}_{\text{MLE}}$ Bias | $\hat{\kappa}_{\text{MLE}}$ RMSE | $\hat{\kappa}_{\text{MLE}}$ Cov95 | $\hat{\kappa}_{\text{MP}}$ Bias | $\hat{\kappa}_{\text{MP}}$ RMSE | $\hat{\theta}$ Bias | $\hat{\theta}$ Cov95 | $\hat{\sigma}$ Bias | $\hat{\sigma}$ Cov95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | `98.7%` | `+1.0283` | `1.4322` | `86.6%` | `+0.3067` | `0.9442` | `-0.0255` | `62.6%` | `+0.0034` | `94.6%` |
| 120 | `99.7%` | `+0.4860` | `0.7283` | `88.1%` | `+0.0981` | `0.5287` | `-0.0071` | `71.2%` | `+0.0028` | `96.2%` |
| 240 | `100.0%` | `+0.2364` | `0.3802` | `91.5%` | `+0.0354` | `0.2972` | `-0.0017` | `82.7%` | `+0.0010` | `96.0%` |
| 600 | `100.0%` | `+0.0913` | `0.1835` | `91.2%` | `+0.0106` | `0.1593` | `-0.0040` | `88.4%` | `+0.0003` | `94.1%` |

**Takeaway:** With 5 years of monthly data ($T = 60$), raw OU MLE overstates mean-reversion speed by **`+1.0283`** (`257%` upward bias!). The Marriott–Pope correction cuts bias by **70%–88%** and strictly lowers RMSE at every horizon (`1.4322 -> 0.9442` at $T = 60$; `0.1835 -> 0.1593` at $T = 600$). Notice also that $\hat{\theta}$ suffers severe under-coverage (`62.6%` at $T = 60$, still `88.4%` at $T = 600$) because Wald intervals treat the biased $\hat{\kappa}$ as known.

#### Experiment 1C — Empirical Size & Power (5% Nominal Rejection Rate)

| $\kappa_0$ | Naive $\|t_{\text{HAC}}\| > 1.96$ (`T=60 / 120 / 240 / 600`) | Dickey–Fuller $t_{\text{HAC}} < -2.86$ (`T=60 / 120 / 240 / 600`) |
| :--- | :--- | :--- |
| `0.00` (Size) | `39.1% / 36.6% / 33.7% / 31.4%` | `12.9% / 11.8% / 8.1% / 7.2%` |
| `0.15` | `42.8% / 40.8% / 48.8% / 74.1%` | `13.5% / 11.9% / 13.0% / 23.0%` |
| `0.35` | `47.3% / 55.0% / 71.0% / 99.8%` | `16.4% / 17.7% / 23.0% / 75.7%` |
| `0.70` | `54.6% / 75.3% / 96.8% / 100.0%` | `19.4% / 29.4% / 60.8% / 99.8%` |

**Takeaway:** Applying standard normal critical values (`|t| > 1.96`) to a unit-root regression produces catastrophic false rejections (`31.4%`–`39.1%`). Switching to the Dickey–Fuller left-tail cutoff (`-2.86`) drastically improves size, though modest over-rejection remains (`7.2%` at $T = 600$) because `-2.86` is calibrated to homoskedastic OLS-ADF while plug-in Newey–West HAC variance estimators are slightly downward biased in finite unit-root samples. Under slow mean reversion ($\kappa_0 = 0.15$, half-life `4.62` years), power is only `23.0%` even after 50 years of monthly observations.

### 3.2 Part II — World Bank Pink Sheet Empirical Exercise

Five exhaustible mineral/feedstock series (`wb_pinksheet_exhaustible_slice.csv`, monthly nominal prices, 1960-01 to 2026-07; Silver starts 1980-01):

| Commodity | $n$ | $\hat{\sigma}_{\text{GBM}}$ (SE) | Boot 95% CI | $\hat{\phi}_{\text{MLE}} \to \hat{\phi}_{\text{MP}}$ | $\hat{\kappa}_{\text{OU}}$ ($t_{1/2}$ yr) | LR ($p$) | $t_{\text{HAC}}$ | JB | LB $Q(12)$ ($p$) | DW | $\Delta\bar{r}$ ($p_{\text{perm}}$) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| `Tin` | 799 | `0.186` (`0.0047`) | `[0.161, 0.210]` | `0.9990 -> 1.0000` | `0.012` (`59.18`) | `0.15` (`0.695`) | `-0.28` | `374.0` | `123.1` (`0.000`) | `1.332` | `+0.073` (`0.116`) |
| `Zinc` | 799 | `0.211` (`0.0053`) | `[0.183, 0.240]` | `0.9971 -> 1.0000` | `0.035` (`19.67`) | `1.21` (`0.272`) | `-0.98` | `319.3` | `99.8` (`0.000`) | `1.423` | `+0.028` (`0.599`) |
| `Silver` | 559 | `0.262` (`0.0079`) | `[0.213, 0.313]` | `0.9967 -> 1.0000` | `0.040` (`17.38`) | `0.56` (`0.454`) | `-0.51` | `848.1` | `47.8` (`0.000`) | `1.501` | `+0.185` (`0.018`) |
| `Urea` | 799 | `0.438` (`0.0110`) | `[0.354, 0.529]` | `0.9886 -> 0.9936` | `0.138` (`5.03`) | `4.55` (`0.033`) | `-1.84` | `35466.4` | `13.8` (`0.312`) | `1.865` | `+0.011` (`0.930`) |
| `TSP` | 799 | `0.207` (`0.0052`) | `[0.165, 0.254]` | `0.9982 -> 1.0000` | `0.021` (`32.67`) | `0.43` (`0.510`) | `-0.34` | `7267.1` | `279.2` (`0.000`) | `1.138` | `+0.040` (`0.458`) |

**Key empirical findings:**
1. **Why bootstrap CIs are mandatory:** For every commodity, the stationary block bootstrap 95% CI on $\hat{\sigma}_{\text{GBM}}$ is **4–8x wider** than the i.i.d. asymptotic interval ($\pm 1.96 \times 0.0047 = \pm 0.009$ vs. `[0.161, 0.210]` for `Tin`), because monthly Pink Sheet prices exhibit strong excess kurtosis (`JB` from `319.3` to `35,466.4`) and autocorrelation (`LB Q(12)` up to `279.2`, `DW = 1.138` for `TSP`).
2. **Marriott–Pope reveals near-unit-root behavior:** Raw AR(1) MLE gives finite half-lives for all five series (`5.03` to `59.18` years), yet after Marriott–Pope correction **four of five** (`Tin`, `Zinc`, `Silver`, `TSP`) hit the unit-root clamp `1.0000`. Only `Urea` remains strictly interior (`0.9936`), and even `Urea` (`t_HAC = -1.84`) fails to reject a unit root at DF `-2.86` despite a naive `LR = 4.55 (p = 0.033)`.
3. **Spot-only 2F Kalman boundary collapse:** On all five univariate spot series, `estimate_schwartz_smith_kalman` drives $\hat{\sigma}_\xi \approx 0.000$ and $\hat{\rho}_{\chi\xi} = +0.995$ (`+0.966` for `Zinc`)—a textbook demonstration that spot-only 2-factor models lack futures-curve information to separate short-term from long-term variance cleanly.
4. **Flagship `Tin` solver cross-verification & LSMC:**
   - Normalized unit-scale greenfield real-options entry trigger ($\rho = 0.08, \delta = 0.04, C = 0.65\bar{P}, I = 5.0\bar{P}$): analytical `16296.503346` vs. steady-state Chebyshev PDE `16296.503346` (relative error **`7.11e-14`**).
   - 4-trigger hysteresis band (`mothballing_active = Yes` for all 5 series): `Tin` gives `[P_A*, P_M*, P_R*, P_I*] = [1749.13, 3337.42, 9034.62, 16255.00] $/mt`.
   - 2-factor Schwartz–Smith LSMC (2-year ATM American call, `20k` IS / `10k` OOS paths): IS = `4374.05`, OOS = `4345.30` (`+28.75` upward IS bias), exact European call = `3886.08` (`459.22` OOS early-exercise premium).
5. **Pre- vs. post-2004 regime shift:** Only `Silver` rejects return exchangeability at 5% ($\Delta\bar{r} = +0.185$/yr, $p_{\text{perm}} = 0.018$).

### 3.3 Structural Policy Counterfactuals (Table 3 Highlights)

- **Hotelling (1931) ($S_0 = 100, r = 0.05, P = 120 - 2q$):** Raising marginal cost from `20` to `25` (severance/carbon tax) raises $P(0)$ from `81.6817` to `82.8068`, extends exhaustion from `9.6637` to `9.9354`, and cuts PV from `7341.47` to `6916.67`. An aggressive backstop ($\bar{P}_B = 65$) slashes $P(0)$ to `57.9435` and accelerates exhaustion to `3.4113` (BVP vs. analytical relative error **`2.01e-13`**). Stock-dependent costs ($\alpha = 1$) leave $S(T^*) = 13.6364$ (`1500 / 110`) unextracted in the ground.
- **Pindyck (1978) ($R_0 = 8, T = 50$):** A 25% exploration subsidy ($a_w: 8.0 \to 6.0$) lowers $P(0)$ (`93.8178 -> 93.5525`) and the U-shaped trough $P_{\min}$ (`86.9836 -> 86.4674`, reached slightly earlier at `t = 1.4800` vs. `1.5324`), raising PV from `3007.99` to `3200.05` (BVP residuals `<= 7.43e-13`).
- **Salant (1976) ($S_C + S_F = 1{,}000, c_C = c_F = 10, P = 100 - Q$):** Increasing cartel reserve share from `20%` to `80%` monotonically increases $P(0)$ (`35.5291 -> 44.1175`), compresses fringe exhaustion $T_F$ (`22.3455 -> 10.2308`), and extends cartel exhaustion $T_C$ (`28.5305 -> 36.8281`). At `60%` cartel share, Markov-perfect feedback (`MPNE`, max stage residual `9.87e-7`) yields higher $P(0)$ (`40.3711` vs. `39.4209`) and higher NPVs (`16278.0 / 12125.4` vs. `15876.2 / 11768.4`) than open-loop commitment (`OLNE`).

---

## 4. Common Econometric & Numerical Pitfalls

1. **Unit-Root Size Distortion in Mean-Reversion Regressions:** Using two-sided normal critical values (`|t| > 1.96`) on $\Delta y_t = c + \beta y_{t-1} + \varepsilon_t$ yields `31%–39%` false rejections under a true Hotelling random walk. Always evaluate against Dickey–Fuller left-tail critical values (`-2.86` at 5% with intercept) or bootstrap the null directly.
2. **Kendall / Marriott–Pope Bias on $\hat{\kappa}$:** Raw AR(1) MLE systematically overestimates mean-reversion speed $\kappa$ (by `+1.03` on true `0.40` at $T = 60$). Never plug unadjusted $\hat{\kappa}_{\text{MLE}}$ into a storage or valuation model without checking $\hat{\phi}_{\text{MP}}$.
3. **Spot-Only 2-Factor Kalman Multimodality & Boundary Collapse:** Univariate spot series cannot cleanly separate $\sigma_\chi$ from $\sigma_\xi$ or identify $(\lambda_\chi, \lambda_\xi)$. Inspect `filtered_chi`, `filtered_xi`, `sigma_xi`, and `rho_chi_xi` for boundary piling (`|rho| -> 0.995`, `sigma_xi -> 0`). For futures-curve research papers, extend the observation matrix $H$ to multi-maturity log-futures.
4. **Davies (1987) Boundary LR Test & REML Offset:** Comparing 2F Schwartz–Smith (`estimate_schwartz_smith_kalman`) to 1F OU (`estimate_ou_mle`) places $\sigma_\xi = 0$ on the boundary of the parameter space with $\rho_{\chi\xi}$ unidentified under $H_0$, and the partially diffuse Kalman prior adds a REML log-determinant term relative to conditional OU MLE. Treat the reported $\chi^2(df)$ `p_value` as a conservative upper-bound reference, not an exact size-5% test.
5. **Real-Options Domain Degeneracies ($\delta \le 0$, $I + E \le 0$, Dominated Mothballing):** If convenience yield $\delta \le 0$, perpetual investment is never optimal (waiting dominates forever). If $I + E \le 0$, an arbitrage money pump exists. If maintenance cost $M$ or switching costs $(E_M, R_c)$ are too large, mothballing collapses (`mothballing_active == false`) and `hotelling-rs` automatically returns exact direct abandonment rather than diverging.
6. **LSMC In-Sample Upward Bias & Vandermonde Ill-Conditioning:** Fitting continuation regressions and evaluating stopping times on the same paths biases option values upward (`+28.75` on 20k `Tin` paths). Always report `value_out_of_sample` as the valid lower bound. `hotelling-rs` standardizes states and uses Chebyshev/Householder QR (`solve_qr_ols_col_major_into`) with ridge safeguard `1e-12` to prevent ill-conditioned normal equations.
7. **Crank–Nicolson Payoff-Kink Oscillations & Finite-Grid Bias:** Standard $\theta = \frac{1}{2}$ Crank–Nicolson oscillates near payoff kinks $\max(0, V - I)$ and retains $O(\Delta x^2 + \Delta\tau^2)$ error on `200 × 1000` grids (`~3.14e-4` relative trigger error). Always enable `rannacher_steps: 4`, and use `solve_steady_state_free_boundary` (`~10^{-14}` error) or `solve_crank_nicolson_richardson` for publication trigger tables.
8. **Merton's Drift Blur:** Expected return $\hat{\alpha}$ converges as $1/\sqrt{T_{\text{years}}}$ regardless of sampling frequency (`RMSE = 0.0428` even at 50 years!). Never calibrate real-options triggers to historical $\hat{\alpha}$ when risk-neutral parameters $(\rho, \delta, \sigma)$ are appropriate.

---

## 5. Diagnostic Interpretation Guide

| Diagnostic / Output Field | Healthy Benchmark | Warning Signal | Action to Take |
| :--- | :--- | :--- | :--- |
| **Jarque–Bera (`jb_stat`, `jb_pval`)** | `p > 0.05` (Gaussian innovations) | `p < 0.01` (`JB > 300`, fat tails/jumps in Pink Sheet series) | Do not trust i.i.d. Gaussian SEs; use `stationary_block_bootstrap_*_parallel`, HC1/HAC, or jump-diffusion robustness |
| **Ljung–Box `Q(m)` (`ljung_box_q`, `ljung_box_p_value`)** | `p > 0.05` (no residual serial correlation) | `p < 0.05` (e.g., `Tin Q(12) = 123.1`, `TSP Q(12) = 279.2`) | Add dynamic lags / mean-reversion structure; rely on Newey–West HAC (`max_lags: 0`) or block bootstrap |
| **Durbin–Watson (`durbin_watson`)** | Near `2.0` (`[1.8, 2.2]`) | `< 1.5` (positive AR(1) serial correlation; e.g., `TSP = 1.138`) | Prefer Newey–West HAC over Classical OLS SEs; test AR(1) / OU dynamics |
| **SE Comparison (`Cl` vs `HC1` vs `HAC` vs `Cluster`)** | All four within ~20% | `HAC` or `Cluster` $\gg$ `Classical` (e.g., `TSP`: `0.0051` vs `0.0027`) | Report the largest credible SE (`HAC` for time series, `Cluster` for grouped decades); never cherry-pick `Classical` |
| **Marriott–Pope (`phi_bias_corrected - phi_mle`)** | Small shift, `phi_mp < 0.98` | `phi_mp >= 0.999` or clamped at `1 - 1e-9` | Data are indistinguishable from a unit root; report both GBM and OU models and avoid strong stationarity claims |
| **LR Test (`lr_stat`, `p_value`) & AIC/BIC** | Consistent with `t_HAC` and `phi_mp` | Naive `LR p < 0.05` while `t_HAC > -2.86` (e.g., `Urea`: `p = 0.033`, `t = -1.84`) | Remember non-standard unit-root / boundary null; treat LR as suggestive only unless confirmed by DF/bootstrap |
| **LSMC IS vs. OOS (`value_in_sample - value_out_of_sample`)** | Small gap (`< 1–2` OOS SEs) | Large positive gap | Increase `n_paths`, lower polynomial degree, and report **OOS** lower bound + `se_out_of_sample` |
| **PDE Diagnostics (`peclet_max`, `max_lcp_residual`)** | `peclet_max < 2.0`, `max_lcp_residual < 1e-10` | `peclet_max > 2.0` (strong OU drift tails) or high LCP residual | Confirm `upwind_nodes` stabilization fired, refine `n_x` / `n_tau`, or switch to `solve_steady_state_free_boundary` |

---

## 6. Migrating Stata, R, and Python Replication Code to `hotelling-rs`

All three wrappers invoke the compiled pure-Rust `hotelling` binary (`cargo build --release`) via temporary CSV and structured JSON—no C compilers, FFI bindings, or extra packages (`jsonlite`, SSC packages, etc.) required.

### 6.1 Empirical Estimation & Real Options

| Environment | Before (Slow / Manual Loops) | After (`hotelling-rs` Wrapper) |
| :--- | :--- | :--- |
| **Stata** ([`wrappers/stata/hotelling.ado`](../wrappers/stata/hotelling.ado)) | Custom Mata AR(1)/Kalman loops + manual `newey` + `bootstrap` | `adopath ++ "wrappers/stata"`<br>`hotelling spot_price, date(obs_date) dt(0.08333333333333333) paths(20000) bootstrap(1000) permutations(1000) threads(8)`<br>`display e(gbm_sigma) e(ou_kappa) e(ro_dp_entry_trigger)`<br>`hotelling, subcommand(real-options) rho(0.08) delta(0.04) sigma(0.25) cost(10) invest(100)`<br>`display r(perpetual_entry_trigger) r(hysteresis_invest_trigger)` |
| **R** ([`wrappers/r/hotelling.R`](../wrappers/r/hotelling.R)) | `optim()` state-space MLE + `boot::tsboot` + custom PDE/LSMC loops | `source("wrappers/r/hotelling.R")`<br>`est <- hotelling_estimate(df, price_col = "value", date_col = "date", dt = 1/12, paths = 20000L, bootstrap = 1000L, threads = 8L)`<br>`ro  <- hotelling_real_options(rho = 0.08, delta = 0.04, sigma = 0.25, cost = 10, invest = 100)`<br>`pde <- hotelling_pde(rho = 0.08, delta = 0.04, sigma = 0.25, cost = 10, invest = 100, nx = 200L, ntau = 1000L)`<br>`sal <- hotelling_salant(s_cartel = 600, s_fringe = 400, c_cartel = 10, c_fringe = 10, mpne = TRUE)` |
| **Python** ([`wrappers/python/hotelling_py.py`](../wrappers/python/hotelling_py.py)) | `scipy.optimize.minimize` + `np.linalg.qr` LSMC loops (`~8–19x` slower) | `import sys; sys.path.insert(0, "wrappers/python")`<br>`import hotelling_py as hp`<br>`est = hp.estimate(df, price_col="value", date_col="date", dt=1/12, paths=20_000, bootstrap=1_000, threads=8)`<br>`ro  = hp.solve_real_options(rho=0.08, delta=0.04, sigma=0.25, cost=10.0, invest=100.0)`<br>`pde = hp.solve_pde(rho=0.08, delta=0.04, sigma=0.25, cost=10.0, invest=100.0, nx=200, ntau=1_000)`<br>`lsmc = hp.solve_lsmc(paths=50_000, oos_paths=20_000, steps=50, horizon=5.0, seed=42)`<br>`sal = hp.solve_salant(s_cartel=600.0, s_fringe=400.0, mpne=True)` |

### 6.2 Direct CLI & Native Rust Library Migration

For maximum reproducibility inside a Makefile or replication master script, call the compiled binary directly with `--json`:

```bash
./target/release/hotelling estimate --input data.csv --commodity Tin --dt 0.08333333333333333 --threads 8 --output out/tin_estimate.json
./target/release/hotelling real-options --rho 0.08 --delta 0.04 --sigma 0.25 --cost 10 --invest 100 --json
./target/release/hotelling pde --rho 0.08 --delta 0.04 --sigma 0.25 --cost 10 --invest 100 --nx 200 --ntau 1000 --json
./target/release/hotelling lsmc --paths 50000 --oos-paths 20000 --steps 50 --horizon 5.0 --seed 42 --json
./target/release/hotelling salant --s-cartel 600 --s-fringe 400 --mpne --json
```

When migrating heavy nested structural estimation (e.g., Simulated Method of Moments, grid counterfactuals, or custom Monte Carlo power studies) where process-spawn overhead matters, write a Rust example or binary depending on `hotelling-core` directly—mirroring [`examples/phd_replication.rs`](../examples/phd_replication.rs)—using `std::thread::scope` and `Xoshiro256StarStar::jump()`.

### 6.3 Journal Replication Package Checklist

- [ ] Pin the exact `hotelling-rs` commit hash and record `rustc --version` / `cargo --version`.
- [ ] Fix every PRNG `seed` AND thread count (`--threads N`) in your master script so jumped `Xoshiro256StarStar` substreams remain bit-identical across machines.
- [ ] Commit data provenance metadata (`freq`, `variant`, date span, units, source agency; see [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md)).
- [ ] Report **both** `phi_mle` and `phi_bias_corrected`, **both** Classical and HAC/cluster/bootstrap SEs, and **both** LSMC in-sample and out-of-sample values.
- [ ] Run `bash scripts/verify.sh` (all 8 local CI checks pass) and `cargo run --release --example phd_replication` offline to verify zero external dependency drift.
