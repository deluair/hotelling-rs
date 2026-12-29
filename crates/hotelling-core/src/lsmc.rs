//! Multi-factor mean-reverting commodity price simulation (Schwartz & Smith 2000)
//! and multi-core Longstaff-Schwartz (2001) Least-Squares Monte Carlo (LSMC)
//! using `std::thread::scope`, antithetic variates, and Householder QR regression.

use std::sync::{Barrier, Mutex};
use std::thread;

use crate::error::{HotellingError, Result};
use crate::linalg::{
    axpy_unrolled4, dot_unrolled4, solve_qr_ols_col_major_into, sum_sq_unrolled4, QrWorkspace,
};
use crate::numerics::{norm_cdf, NeumaierSum, QuadratureRule, WelfordStats};
use crate::rng::Xoshiro256StarStar;

/// Two-factor Schwartz & Smith (2000) commodity model parameters:
/// $\ln S_t = \chi_t + \xi_t$, where $\chi_t$ is zero-mean short-term OU and
/// $\xi_t$ is long-term equilibrium arithmetic Brownian motion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwartzSmithParams {
    /// Short-term mean-reversion speed $\kappa > 0$.
    pub kappa: f64,
    /// Short-term factor volatility $\sigma_\chi \ge 0$.
    pub sigma_chi: f64,
    /// Short-term risk premium $\lambda_\chi$ (risk-neutral drift $-\kappa \chi - \lambda_\chi$).
    pub lambda_chi: f64,
    /// Physical long-term log-price drift $\mu_\xi$.
    pub mu_xi: f64,
    /// Long-term factor volatility $\sigma_\xi \ge 0$.
    pub sigma_xi: f64,
    /// Long-term risk premium $\lambda_\xi$ (risk-neutral drift $\mu_\xi - \lambda_\xi$).
    pub lambda_xi: f64,
    /// Instantaneous factor correlation $\rho_{\chi\xi} \in (-1, 1)$.
    pub rho_chi_xi: f64,
    /// Risk-free discount rate $r > 0$.
    pub r: f64,
    /// Initial short-term deviation $\chi_0$.
    pub chi0: f64,
    /// Initial long-term equilibrium log-price $\xi_0$ (spot $S_0 = e^{\chi_0 + \xi_0}$).
    pub xi0: f64,
}

impl SchwartzSmithParams {
    /// Validate all Schwartz-Smith two-factor model parameters.
    pub fn validate(&self) -> Result<()> {
        HotellingError::check_positive("kappa", self.kappa)?;
        HotellingError::check_non_negative("sigma_chi", self.sigma_chi)?;
        HotellingError::check_finite("lambda_chi", self.lambda_chi)?;
        HotellingError::check_finite("mu_xi", self.mu_xi)?;
        HotellingError::check_non_negative("sigma_xi", self.sigma_xi)?;
        HotellingError::check_finite("lambda_xi", self.lambda_xi)?;
        if !self.rho_chi_xi.is_finite() || self.rho_chi_xi <= -1.0 || self.rho_chi_xi >= 1.0 {
            return Err(HotellingError::invalid_param(
                "rho_chi_xi",
                format!("must lie strictly in (-1, 1), got {}", self.rho_chi_xi),
            ));
        }
        HotellingError::check_positive("r", self.r)?;
        HotellingError::check_finite("chi0", self.chi0)?;
        HotellingError::check_finite("xi0", self.xi0)?;
        Ok(())
    }

    /// Initial spot price $S_0 = \exp(\chi_0 + \xi_0)$.
    pub fn spot0(&self) -> f64 {
        (self.chi0 + self.xi0).exp()
    }
}

/// Regression basis family for LSMC continuation-value approximation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegressionBasis {
    /// 2D standardized monomials $\tilde{\chi}^i \tilde{\xi}^j$ with total degree $i + j \le d$.
    PowerTotalDegree(usize),
    /// 2D Laguerre polynomials up to total degree $d$.
    LaguerreTotalDegree(usize),
    /// 2D Chebyshev polynomials of the first kind up to total degree $d$.
    ChebyshevTotalDegree(usize),
}

impl RegressionBasis {
    fn degree(&self) -> usize {
        match *self {
            Self::PowerTotalDegree(d)
            | Self::LaguerreTotalDegree(d)
            | Self::ChebyshevTotalDegree(d) => d,
        }
    }

    fn n_terms(&self) -> usize {
        let d = self.degree();
        (d + 1) * (d + 2) / 2
    }

    fn eval_1d(&self, deg: usize, x: f64, out: &mut [f64]) {
        out[0] = 1.0;
        if deg == 0 {
            return;
        }
        match *self {
            Self::PowerTotalDegree(_) => {
                for k in 1..=deg {
                    out[k] = out[k - 1] * x;
                }
            }
            Self::LaguerreTotalDegree(_) => {
                out[1] = 1.0 - x;
                for k in 1..deg {
                    let kf = k as f64;
                    out[k + 1] = ((2.0 * kf + 1.0 - x) * out[k] - kf * out[k - 1]) / (kf + 1.0);
                }
            }
            Self::ChebyshevTotalDegree(_) => {
                // Scale standardized normal state by 1/3 so ~99.7% lies in [-1, 1]
                let z = (x / 3.0).clamp(-1.5, 1.5);
                out[1] = z;
                for k in 1..deg {
                    out[k + 1] = 2.0 * z * out[k] - out[k - 1];
                }
            }
        }
    }

    fn fill_row(&self, x1: f64, x2: f64, row: &mut [f64], b1: &mut [f64], b2: &mut [f64]) {
        let d = self.degree();
        self.eval_1d(d, x1, b1);
        self.eval_1d(d, x2, b2);
        let mut idx = 0usize;
        for total in 0..=d {
            for i in (0..=total).rev() {
                let j = total - i;
                row[idx] = b1[i] * b2[j];
                idx += 1;
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn fill_col_major_row(
        &self,
        x1: f64,
        x2: f64,
        col_mat: &mut [f64],
        n_rows: usize,
        row_i: usize,
        b1: &mut [f64],
        b2: &mut [f64],
    ) {
        let d = self.degree();
        self.eval_1d(d, x1, b1);
        self.eval_1d(d, x2, b2);
        let mut col_idx = 0usize;
        for total in 0..=d {
            for i in (0..=total).rev() {
                let j = total - i;
                col_mat[col_idx * n_rows + row_i] = b1[i] * b2[j];
                col_idx += 1;
            }
        }
    }
}

/// Real-option immediate exercise payoff specification for LSMC valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RealOptionPayoffSpec {
    /// American call option on spot price $\max(S_t - K, 0)$.
    AmericanSpotCall {
        /// Exercise strike $K > 0$.
        strike: f64,
    },
    /// Option to invest cost $I$ in a finite-lived project earning continuous flow
    /// $S_u - C$ over operating life $L_{\text{life}}$ valued via exact risk-neutral
    /// futures integration.
    ProjectInvestment {
        /// Operating flow cost $C \ge 0$.
        operating_cost: f64,
        /// Lump-sum investment cost $I > 0$.
        investment_cost: f64,
        /// Operating life $L_{\text{life}} > 0$ in years.
        project_life: f64,
        /// Gauss-Legendre quadrature order for integrating the risk-neutral futures curve.
        quadrature_nodes: usize,
    },
}

impl RealOptionPayoffSpec {
    /// Validate payoff specification.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::AmericanSpotCall { strike } => {
                HotellingError::check_positive("strike", strike)?;
            }
            Self::ProjectInvestment {
                operating_cost,
                investment_cost,
                project_life,
                quadrature_nodes,
            } => {
                HotellingError::check_non_negative("operating_cost", operating_cost)?;
                HotellingError::check_positive("investment_cost", investment_cost)?;
                HotellingError::check_positive("project_life", project_life)?;
                if quadrature_nodes < 2 {
                    return Err(HotellingError::invalid_param(
                        "quadrature_nodes",
                        "must be >= 2",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Configuration for parallel Longstaff-Schwartz Monte Carlo simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LsmcConfig {
    /// Total in-sample simulation paths $M$ (benchmark spec: 50,000; rounded to even when antithetic).
    pub n_paths: usize,
    /// Number of Bermudan exercise dates $K$ over `[0, horizon]`.
    pub n_steps: usize,
    /// Option maturity horizon $T > 0$ in years.
    pub horizon: f64,
    /// Use antithetic variate pairs $(Z, -Z)$ for variance reduction.
    pub antithetic: bool,
    /// Continuation-value regression basis.
    pub basis: RegressionBasis,
    /// Tikhonov ridge regularization safeguard $\lambda_{\text{reg}} \ge 0$ for QR regression.
    pub ridge_lambda: f64,
    /// Deterministic base seed for `Xoshiro256StarStar`.
    pub seed: u64,
    /// Number of worker threads for `std::thread::scope` (`0` = `available_parallelism`).
    pub n_threads: usize,
    /// Optional independent out-of-sample validation path count (`0` disables split-sample pass).
    pub n_oos_paths: usize,
}

impl Default for LsmcConfig {
    fn default() -> Self {
        Self {
            n_paths: 50_000,
            n_steps: 50,
            horizon: 5.0,
            antithetic: true,
            basis: RegressionBasis::ChebyshevTotalDegree(3),
            ridge_lambda: 1e-12,
            seed: 42,
            n_threads: 0,
            n_oos_paths: 20_000,
        }
    }
}

impl LsmcConfig {
    /// Validate LSMC simulation configuration.
    pub fn validate(&self) -> Result<()> {
        if self.n_paths < 100 {
            return Err(HotellingError::invalid_param(
                "n_paths",
                "must be >= 100 for reliable LSMC regressions",
            ));
        }
        if self.n_steps < 2 {
            return Err(HotellingError::invalid_param("n_steps", "must be >= 2"));
        }
        HotellingError::check_positive("horizon", self.horizon)?;
        HotellingError::check_non_negative("ridge_lambda", self.ridge_lambda)?;
        let min_oos = if self.antithetic { 4 } else { 2 };
        if self.n_oos_paths > 0 && self.n_oos_paths < min_oos {
            return Err(HotellingError::invalid_param(
                "n_oos_paths",
                format!(
                    "must be 0 or >= {min_oos} (antithetic={}) to compute finite standard errors",
                    self.antithetic
                ),
            ));
        }
        Ok(())
    }
}

/// Output of a Longstaff-Schwartz Monte Carlo valuation.
#[derive(Debug, Clone, PartialEq)]
pub struct LsmcResult {
    /// In-sample LSMC estimated option value $\hat{V}_0^{\text{IS}}$.
    pub value_in_sample: f64,
    /// Standard error of the in-sample estimate (across antithetic pairs when enabled).
    pub se_in_sample: f64,
    /// Out-of-sample unbiased lower-bound value (if `n_oos_paths > 0`).
    pub value_out_of_sample: Option<f64>,
    /// Standard error of the out-of-sample valuation.
    pub se_out_of_sample: Option<f64>,
    /// Immediate exercise payoff at $t = 0$.
    pub immediate_exercise_value: f64,
    /// Average stopping time $\mathbb{E}[\tau \mid \text{exercised}]$ across paths that exercise.
    pub mean_exercise_time: f64,
    /// Fraction of simulated paths exercised prior to or at maturity.
    pub exercise_fraction: f64,
    /// Effective number of in-sample paths simulated.
    pub n_paths_used: usize,
    /// Number of threads executed under `std::thread::scope`.
    pub n_threads_used: usize,
}

/// Numerically stable evaluation of $(1 - e^{-u}) / u$ for all $u \ge 0$.
#[inline]
pub(crate) fn one_minus_exp_over_x(u: f64) -> f64 {
    if u.abs() < 1e-5 {
        1.0 - 0.5 * u + (u * u) / 6.0 - (u * u * u) / 24.0 + (u * u * u * u) / 120.0
    } else {
        -(-u).exp_m1() / u
    }
}

/// Compute exact log-spot mean and variance $(m_\tau, v_\tau)$ under $\mathbb{Q}$
/// at horizon $\tau \ge 0$ starting from $(\chi_0, \xi_0)$.
fn risk_neutral_log_spot_moments(params: &SchwartzSmithParams, tau: f64) -> (f64, f64) {
    let e_kt = (-params.kappa * tau).exp();
    let phi1 = tau * one_minus_exp_over_x(params.kappa * tau);
    let phi2 = tau * one_minus_exp_over_x(2.0 * params.kappa * tau);

    let mean = e_kt * params.chi0 + params.xi0 + (params.mu_xi - params.lambda_xi) * tau
        - params.lambda_chi * phi1;

    let var = params.sigma_chi * params.sigma_chi * phi2
        + params.sigma_xi * params.sigma_xi * tau
        + 2.0 * params.rho_chi_xi * params.sigma_chi * params.sigma_xi * phi1;
    (mean, var.max(0.0))
}

/// Compute the deterministic risk-neutral futures adjustment $A(\tau)$ such that
/// $F(0, \tau) = \exp(e^{-\kappa \tau}\chi_0 + \xi_0 + A(\tau))$.
fn schwartz_smith_a_term(params: &SchwartzSmithParams, tau: f64) -> f64 {
    let phi1 = tau * one_minus_exp_over_x(params.kappa * tau);
    let phi2 = tau * one_minus_exp_over_x(2.0 * params.kappa * tau);
    let drift = (params.mu_xi - params.lambda_xi) * tau - params.lambda_chi * phi1;
    let var = params.sigma_chi * params.sigma_chi * phi2
        + params.sigma_xi * params.sigma_xi * tau
        + 2.0 * params.rho_chi_xi * params.sigma_chi * params.sigma_xi * phi1;
    drift + 0.5 * var
}

/// Compute the exact risk-neutral futures price $F(0, \tau) = \mathbb{E}_0^{\mathbb{Q}}[S_\tau]$
/// under the Schwartz & Smith (2000) two-factor model.
pub fn schwartz_smith_futures_price(params: &SchwartzSmithParams, tau: f64) -> Result<f64> {
    params.validate()?;
    HotellingError::check_non_negative("tau", tau)?;
    let log_f =
        (-params.kappa * tau).exp() * params.chi0 + params.xi0 + schwartz_smith_a_term(params, tau);
    Ok(log_f.exp())
}

/// Compute the exact analytical European call value $e^{-rT}\mathbb{E}_0^{\mathbb{Q}}[\max(S_T - K, 0)]$
/// under the Schwartz & Smith (2000) two-factor model (Monte Carlo validation anchor).
pub fn schwartz_smith_european_call(
    params: &SchwartzSmithParams,
    strike: f64,
    maturity: f64,
) -> Result<f64> {
    params.validate()?;
    HotellingError::check_positive("strike", strike)?;
    HotellingError::check_positive("maturity", maturity)?;

    let (m_t, v_t) = risk_neutral_log_spot_moments(params, maturity);
    let df = (-params.r * maturity).exp();
    let forward = (m_t + 0.5 * v_t).exp();
    if v_t <= 1e-28 {
        return Ok(df * (forward - strike).max(0.0));
    }
    let std_tot = v_t.sqrt();
    let d1 = ((forward / strike).ln() + 0.5 * v_t) / std_tot;
    let d2 = d1 - std_tot;
    Ok(df * (forward * norm_cdf(d1)? - strike * norm_cdf(d2)?))
}

/// Precomputed evaluator for immediate exercise payoff $h(\chi, \xi) \ge 0$.
enum PrecomputedPayoff {
    SpotCall {
        strike: f64,
    },
    Project {
        /// Precomputed $e^{-\kappa s_q}$ at Gauss-Legendre nodes.
        exp_k_nodes: Vec<f64>,
        /// Precomputed $\frac{L}{2} w_q e^{-r s_q + A(s_q)}$.
        weighted_a: Vec<f64>,
        /// Total discounted operating cost + lump-sum investment cost.
        pv_cost_plus_invest: f64,
    },
}

impl PrecomputedPayoff {
    fn new(params: &SchwartzSmithParams, spec: &RealOptionPayoffSpec) -> Result<Self> {
        match *spec {
            RealOptionPayoffSpec::AmericanSpotCall { strike } => Ok(Self::SpotCall { strike }),
            RealOptionPayoffSpec::ProjectInvestment {
                operating_cost,
                investment_cost,
                project_life,
                quadrature_nodes,
            } => {
                let quad = QuadratureRule::gauss_legendre(quadrature_nodes)?;
                let half = 0.5 * project_life;
                let mut exp_k_nodes = Vec::with_capacity(quadrature_nodes);
                let mut weighted_a = Vec::with_capacity(quadrature_nodes);
                for (&xi_q, &w_q) in quad.nodes.iter().zip(quad.weights.iter()) {
                    let s = half * (1.0 + xi_q);
                    let a_s = schwartz_smith_a_term(params, s);
                    exp_k_nodes.push((-params.kappa * s).exp());
                    weighted_a.push(half * w_q * (-params.r * s + a_s).exp());
                }
                let pv_op_cost =
                    operating_cost * project_life * one_minus_exp_over_x(params.r * project_life);
                Ok(Self::Project {
                    exp_k_nodes,
                    weighted_a,
                    pv_cost_plus_invest: pv_op_cost + investment_cost,
                })
            }
        }
    }

    #[inline]
    fn eval(&self, chi: f64, xi: f64) -> f64 {
        match self {
            Self::SpotCall { strike } => ((chi + xi).exp() - strike).max(0.0),
            Self::Project {
                exp_k_nodes,
                weighted_a,
                pv_cost_plus_invest,
            } => {
                let n = exp_k_nodes.len();
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                let mut i = 0usize;
                let limit = n & !3;
                while i < limit {
                    s0 += weighted_a[i] * (exp_k_nodes[i] * chi).exp();
                    s1 += weighted_a[i + 1] * (exp_k_nodes[i + 1] * chi).exp();
                    s2 += weighted_a[i + 2] * (exp_k_nodes[i + 2] * chi).exp();
                    s3 += weighted_a[i + 3] * (exp_k_nodes[i + 3] * chi).exp();
                    i += 4;
                }
                let mut tail = 0.0_f64;
                while i < n {
                    tail += weighted_a[i] * (exp_k_nodes[i] * chi).exp();
                    i += 1;
                }
                let rev_factor = ((s0 + s1) + (s2 + s3)) + tail;
                let pv_rev = xi.exp() * rev_factor;
                (pv_rev - pv_cost_plus_invest).max(0.0)
            }
        }
    }
}

/// Exact discrete transition parameters for one step $\Delta t$.
#[derive(Clone, Copy)]
struct ExactTransition {
    decay_chi: f64,
    drift_chi: f64,
    drift_xi: f64,
    l11: f64,
    l21: f64,
    l22: f64,
}

impl ExactTransition {
    fn new(params: &SchwartzSmithParams, dt: f64) -> Self {
        let decay_chi = (-params.kappa * dt).exp();
        let phi1 = dt * one_minus_exp_over_x(params.kappa * dt);
        let phi2 = dt * one_minus_exp_over_x(2.0 * params.kappa * dt);

        let drift_chi = -params.lambda_chi * phi1;
        let drift_xi = (params.mu_xi - params.lambda_xi) * dt;

        let s11 = params.sigma_chi * params.sigma_chi * phi2;
        let s22 = params.sigma_xi * params.sigma_xi * dt;
        let s12 = params.rho_chi_xi * params.sigma_chi * params.sigma_xi * phi1;

        let l11 = s11.max(0.0).sqrt();
        let l21 = if l11 > 1e-15 { s12 / l11 } else { 0.0 };
        let l22 = (s22 - l21 * l21).max(0.0).sqrt();

        Self {
            decay_chi,
            drift_chi,
            drift_xi,
            l11,
            l21,
            l22,
        }
    }
}

/// Simulate one shard of `local_paths` in **step-major** layout (`k * local_paths + p`)
/// using L1-resident blocks of 64 paths so both forward writes and backward reads are
/// stride-1 contiguous with zero false sharing across worker threads.
#[allow(clippy::too_many_arguments)]
fn simulate_shard_step_major(
    chi0: f64,
    xi0: f64,
    trans: ExactTransition,
    local_paths: usize,
    n_steps: usize,
    antithetic: bool,
    rng: &mut Xoshiro256StarStar,
    chi_step_major: &mut [f64],
    xi_step_major: &mut [f64],
) {
    const BLOCK: usize = 64;
    let mut c_buf = [0.0_f64; BLOCK];
    let mut x_buf = [0.0_f64; BLOCK];

    if antithetic {
        let mut p_start = 0usize;
        while p_start < local_paths {
            let chunk = (local_paths - p_start).min(BLOCK);
            for slot in c_buf.iter_mut().take(chunk) {
                *slot = chi0;
            }
            for slot in x_buf.iter_mut().take(chunk) {
                *slot = xi0;
            }
            let pairs = chunk / 2;
            for k in 0..n_steps {
                let row_base = k * local_paths + p_start;
                let chi_row = &mut chi_step_major[row_base..row_base + chunk];
                let xi_row = &mut xi_step_major[row_base..row_base + chunk];
                for p in 0..pairs {
                    let (z1, z2) = rng.next_standard_normal_pair();
                    let d_chi = trans.l11 * z1;
                    let d_xi = trans.l21 * z1 + trans.l22 * z2;

                    let ia = 2 * p;
                    let ib = ia + 1;
                    let ca = trans.decay_chi * c_buf[ia] + trans.drift_chi + d_chi;
                    let xa = x_buf[ia] + trans.drift_xi + d_xi;
                    c_buf[ia] = ca;
                    x_buf[ia] = xa;
                    chi_row[ia] = ca;
                    xi_row[ia] = xa;

                    let cb = trans.decay_chi * c_buf[ib] + trans.drift_chi - d_chi;
                    let xb = x_buf[ib] + trans.drift_xi - d_xi;
                    c_buf[ib] = cb;
                    x_buf[ib] = xb;
                    chi_row[ib] = cb;
                    xi_row[ib] = xb;
                }
            }
            p_start += chunk;
        }
    } else {
        let mut p_start = 0usize;
        while p_start < local_paths {
            let chunk = (local_paths - p_start).min(BLOCK);
            for slot in c_buf.iter_mut().take(chunk) {
                *slot = chi0;
            }
            for slot in x_buf.iter_mut().take(chunk) {
                *slot = xi0;
            }
            for k in 0..n_steps {
                let row_base = k * local_paths + p_start;
                let chi_row = &mut chi_step_major[row_base..row_base + chunk];
                let xi_row = &mut xi_step_major[row_base..row_base + chunk];
                for p in 0..chunk {
                    let (z1, z2) = rng.next_standard_normal_pair();
                    let c = trans.decay_chi * c_buf[p] + trans.drift_chi + trans.l11 * z1;
                    let x = x_buf[p] + trans.drift_xi + trans.l21 * z1 + trans.l22 * z2;
                    c_buf[p] = c;
                    x_buf[p] = x;
                    chi_row[p] = c;
                    xi_row[p] = x;
                }
            }
            p_start += chunk;
        }
    }
}

/// Perform orthogonal column-major Householder QR compression on a worker shard
/// `(x_col: m x p, y: m)` yielding upper-triangular `r_out` (`p x p` row-packed
/// upper triangle in column-major layout) and transformed rhs `z_out` (length `p`),
/// preserving exact global least-squares equivalence with TSQR.
fn tsqr_compress_shard(
    x_col: &mut [f64],
    y: &mut [f64],
    m: usize,
    p: usize,
    v_buf: &mut Vec<f64>,
    r_out: &mut [f64],
    z_out: &mut [f64],
) {
    v_buf.resize(m, 0.0);
    for k in 0..p {
        let len = m - k;
        let norm_sq = sum_sq_unrolled4(&x_col[k * m + k..(k + 1) * m]);
        let norm = norm_sq.sqrt();
        if norm == 0.0 || !norm.is_finite() {
            continue;
        }
        let x0 = x_col[k * m + k];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let u0 = x0 + sign * norm;
        let alpha = -sign * norm;
        let inv_u0 = 1.0 / u0;

        let v = &mut v_buf[..len];
        let v_norm_sq = {
            let col_k = &mut x_col[k * m + k..(k + 1) * m];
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
            let col_j = &mut x_col[j * m + k..(j + 1) * m];
            let dot = dot_unrolled4(v, col_j);
            axpy_unrolled4(col_j, -beta * dot, v);
        }

        let y_tail = &mut y[k..m];
        let dot_y = dot_unrolled4(v, y_tail);
        axpy_unrolled4(y_tail, -beta * dot_y, v);
    }

    r_out.fill(0.0);
    for j in 0..p {
        for i in 0..=j {
            r_out[j * p + i] = x_col[j * m + i];
        }
        z_out[j] = y[j];
    }
}

/// Fitted continuation-value model at a single Bermudan exercise date $k$.
struct StepRegression {
    mean_chi: f64,
    inv_std_chi: f64,
    mean_xi: f64,
    inv_std_xi: f64,
    beta: Vec<f64>,
}

/// Per-thread summary published at each backward induction synchronization point.
#[derive(Default)]
struct ShardStepSummary {
    n_itm: usize,
    s_chi: WelfordStats,
    s_xi: WelfordStats,
    cont_sum: f64,
    compressed: bool,
    r_local: Vec<f64>,
    z_local: Vec<f64>,
    /// Used only when `0 < n_itm < p` so exact rows enter the global solve.
    raw_x_col: Vec<f64>,
    raw_y: Vec<f64>,
}

/// Global broadcast decision computed by thread 0 between barriers.
#[derive(Clone)]
struct StepBroadcast {
    use_regression: bool,
    mean_chi: f64,
    inv_std_chi: f64,
    mean_xi: f64,
    inv_std_xi: f64,
    avg_cont: f64,
    beta: Vec<f64>,
    qr_ok: bool,
}

/// Shared coordination buffer for a single persistent `std::thread::scope` LSMC pass.
struct LsmcSharedState {
    summaries: Vec<ShardStepSummary>,
    broadcast: StepBroadcast,
    step_models: Vec<Option<StepRegression>>,
    shard_stats: Vec<WelfordStats>,
    shard_exercised: Vec<usize>,
    shard_stop_time_sum: Vec<f64>,
    error: Option<HotellingError>,
}

/// Evaluate frozen LSMC exercise policy on an independent streaming out-of-sample
/// cohort in parallel with **zero path-matrix allocation**.
#[allow(clippy::too_many_arguments)]
fn evaluate_oos_streaming_parallel(
    params: &SchwartzSmithParams,
    trans: ExactTransition,
    pay_eval: &PrecomputedPayoff,
    basis: RegressionBasis,
    step_models: &[Option<StepRegression>],
    n_oos: usize,
    n_steps: usize,
    dt: f64,
    horizon: f64,
    antithetic: bool,
    seed: u64,
    n_threads: usize,
) -> Result<(f64, f64)> {
    let n_basis = basis.n_terms();
    let deg = basis.degree();
    let unit_paths = if antithetic { 2 } else { 1 };
    let n_units = n_oos / unit_paths;
    let units_per_thread = n_units.div_ceil(n_threads);

    let mut worker_rngs = Vec::with_capacity(n_threads);
    let mut base_rng = Xoshiro256StarStar::from_seed(seed);
    for _ in 0..n_threads {
        worker_rngs.push(base_rng.clone());
        base_rng.jump();
    }

    let mut disc_table = Vec::with_capacity(n_steps + 1);
    for k in 0..=n_steps {
        disc_table.push((-params.r * (k as f64) * dt).exp());
    }
    let disc_end = (-params.r * horizon).exp();
    let mut shard_stats = vec![WelfordStats::new(); n_threads];

    thread::scope(|scope| {
        let mut remaining_units = n_units;
        for (mut rng, out_stat) in worker_rngs.into_iter().zip(shard_stats.iter_mut()) {
            if remaining_units == 0 {
                break;
            }
            let local_units = units_per_thread.min(remaining_units);
            remaining_units -= local_units;

            let chi0 = params.chi0;
            let xi0 = params.xi0;
            let disc_ref = disc_table.as_slice();
            scope.spawn(move || {
                let mut row_buf = vec![0.0_f64; n_basis];
                let mut b1_buf = vec![0.0_f64; deg + 1];
                let mut b2_buf = vec![0.0_f64; deg + 1];
                let mut local_w = WelfordStats::new();

                if antithetic {
                    for _ in 0..local_units {
                        let mut c_a = chi0;
                        let mut x_a = xi0;
                        let mut c_b = chi0;
                        let mut x_b = xi0;
                        let mut pv_a = 0.0_f64;
                        let mut pv_b = 0.0_f64;
                        let mut stop_a = false;
                        let mut stop_b = false;

                        for (k, &disc_k) in disc_ref.iter().enumerate().take(n_steps).skip(1) {
                            let (z1, z2) = rng.next_standard_normal_pair();
                            let d_chi = trans.l11 * z1;
                            let d_xi = trans.l21 * z1 + trans.l22 * z2;

                            c_a = trans.decay_chi * c_a + trans.drift_chi + d_chi;
                            x_a = x_a + trans.drift_xi + d_xi;
                            c_b = trans.decay_chi * c_b + trans.drift_chi - d_chi;
                            x_b = x_b + trans.drift_xi - d_xi;

                            let step_idx = k - 1;
                            if let Some(ref reg) = step_models[step_idx] {
                                if !stop_a {
                                    let ha = pay_eval.eval(c_a, x_a);
                                    if ha > 0.0 {
                                        let ca_s = (c_a - reg.mean_chi) * reg.inv_std_chi;
                                        let xa_s = (x_a - reg.mean_xi) * reg.inv_std_xi;
                                        basis.fill_row(
                                            ca_s,
                                            xa_s,
                                            &mut row_buf,
                                            &mut b1_buf,
                                            &mut b2_buf,
                                        );
                                        if ha >= dot_unrolled4(&row_buf, &reg.beta) {
                                            pv_a = disc_k * ha;
                                            stop_a = true;
                                        }
                                    }
                                }
                                if !stop_b {
                                    let hb = pay_eval.eval(c_b, x_b);
                                    if hb > 0.0 {
                                        let cb_s = (c_b - reg.mean_chi) * reg.inv_std_chi;
                                        let xb_s = (x_b - reg.mean_xi) * reg.inv_std_xi;
                                        basis.fill_row(
                                            cb_s,
                                            xb_s,
                                            &mut row_buf,
                                            &mut b1_buf,
                                            &mut b2_buf,
                                        );
                                        if hb >= dot_unrolled4(&row_buf, &reg.beta) {
                                            pv_b = disc_k * hb;
                                            stop_b = true;
                                        }
                                    }
                                }
                                if stop_a && stop_b {
                                    break;
                                }
                            }
                        }

                        if !stop_a || !stop_b {
                            let (z1, z2) = rng.next_standard_normal_pair();
                            let d_chi = trans.l11 * z1;
                            let d_xi = trans.l21 * z1 + trans.l22 * z2;
                            if !stop_a {
                                c_a = trans.decay_chi * c_a + trans.drift_chi + d_chi;
                                x_a = x_a + trans.drift_xi + d_xi;
                                pv_a = disc_end * pay_eval.eval(c_a, x_a);
                            }
                            if !stop_b {
                                c_b = trans.decay_chi * c_b + trans.drift_chi - d_chi;
                                x_b = x_b + trans.drift_xi - d_xi;
                                pv_b = disc_end * pay_eval.eval(c_b, x_b);
                            }
                        }

                        local_w.push(0.5 * (pv_a + pv_b));
                    }
                } else {
                    for _ in 0..local_units {
                        let mut c = chi0;
                        let mut x = xi0;
                        let mut pv = 0.0_f64;
                        let mut stopped = false;

                        for (k, &disc_k) in disc_ref.iter().enumerate().take(n_steps).skip(1) {
                            let (z1, z2) = rng.next_standard_normal_pair();
                            c = trans.decay_chi * c + trans.drift_chi + trans.l11 * z1;
                            x = x + trans.drift_xi + trans.l21 * z1 + trans.l22 * z2;
                            let step_idx = k - 1;
                            if let Some(ref reg) = step_models[step_idx] {
                                let h = pay_eval.eval(c, x);
                                if h > 0.0 {
                                    let c_s = (c - reg.mean_chi) * reg.inv_std_chi;
                                    let x_s = (x - reg.mean_xi) * reg.inv_std_xi;
                                    basis.fill_row(
                                        c_s,
                                        x_s,
                                        &mut row_buf,
                                        &mut b1_buf,
                                        &mut b2_buf,
                                    );
                                    if h >= dot_unrolled4(&row_buf, &reg.beta) {
                                        pv = disc_k * h;
                                        stopped = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if !stopped {
                            let (z1, z2) = rng.next_standard_normal_pair();
                            c = trans.decay_chi * c + trans.drift_chi + trans.l11 * z1;
                            x = x + trans.drift_xi + trans.l21 * z1 + trans.l22 * z2;
                            pv = disc_end * pay_eval.eval(c, x);
                        }
                        local_w.push(pv);
                    }
                }

                *out_stat = local_w;
            });
        }
    });

    let mut total_stats = WelfordStats::new();
    for st in &shard_stats {
        total_stats.merge(st);
    }
    Ok((total_stats.mean()?, total_stats.standard_error()?))
}

/// Price an American / Bermudan real option under the 2-factor Schwartz & Smith
/// (2000) commodity model via persistent multi-core Longstaff-Schwartz Monte Carlo
/// using step-major cache-blocked shards and exact TSQR Householder QR reduction.
pub fn solve_lsmc_schwartz_smith(
    params: &SchwartzSmithParams,
    payoff: &RealOptionPayoffSpec,
    config: &LsmcConfig,
) -> Result<LsmcResult> {
    params.validate()?;
    payoff.validate()?;
    config.validate()?;

    let n_paths = if config.antithetic && config.n_paths % 2 != 0 {
        config.n_paths + 1
    } else {
        config.n_paths
    };
    let n_steps = config.n_steps;
    let dt = config.horizon / (n_steps as f64);
    let df = (-params.r * dt).exp();

    let n_threads = if config.n_threads == 0 {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    } else {
        config.n_threads
    }
    .min(if config.antithetic {
        n_paths / 2
    } else {
        n_paths
    })
    .max(1);

    let pay_eval = PrecomputedPayoff::new(params, payoff)?;
    let immediate_exercise_value = pay_eval.eval(params.chi0, params.xi0);
    let trans = ExactTransition::new(params, dt);

    let unit_paths = if config.antithetic { 2 } else { 1 };
    let n_units = n_paths / unit_paths;
    let units_per_thread = n_units.div_ceil(n_threads);

    let mut worker_specs: Vec<(usize, usize, Xoshiro256StarStar)> = Vec::with_capacity(n_threads);
    let mut base_rng = Xoshiro256StarStar::from_seed(config.seed);
    let mut rem_units = n_units;
    for tid in 0..n_threads {
        if rem_units == 0 {
            break;
        }
        let u = units_per_thread.min(rem_units);
        rem_units -= u;
        worker_specs.push((tid, u * unit_paths, base_rng.clone()));
        base_rng.jump();
    }
    let active_threads = worker_specs.len();

    let n_basis = config.basis.n_terms();
    let deg = config.basis.degree();

    let shared = Mutex::new(LsmcSharedState {
        summaries: (0..active_threads)
            .map(|_| ShardStepSummary::default())
            .collect(),
        broadcast: StepBroadcast {
            use_regression: false,
            mean_chi: 0.0,
            inv_std_chi: 1.0,
            mean_xi: 0.0,
            inv_std_xi: 1.0,
            avg_cont: 0.0,
            beta: vec![0.0; n_basis],
            qr_ok: false,
        },
        step_models: (0..n_steps).map(|_| None).collect(),
        shard_stats: vec![WelfordStats::new(); active_threads],
        shard_exercised: vec![0usize; active_threads],
        shard_stop_time_sum: vec![0.0_f64; active_threads],
        error: None,
    });
    let barrier = Barrier::new(active_threads);

    // Single persistent thread pool across forward simulation + all backward TSQR steps
    thread::scope(|scope| {
        for (tid, local_paths, mut rng) in worker_specs {
            let pay_ref = &pay_eval;
            let shared_ref = &shared;
            let barrier_ref = &barrier;
            let basis = config.basis;
            let ridge_lambda = config.ridge_lambda;
            let antithetic = config.antithetic;
            let chi0 = params.chi0;
            let xi0 = params.xi0;

            scope.spawn(move || {
                // 1. Thread-owned step-major buffers (zero false sharing, stride-1 reads)
                let mut chi_sm = vec![0.0_f64; n_steps * local_paths];
                let mut xi_sm = vec![0.0_f64; n_steps * local_paths];
                simulate_shard_step_major(
                    chi0,
                    xi0,
                    trans,
                    local_paths,
                    n_steps,
                    antithetic,
                    &mut rng,
                    &mut chi_sm,
                    &mut xi_sm,
                );

                let mut cashflow = vec![0.0_f64; local_paths];
                let mut stop_step = vec![0usize; local_paths];

                // Terminal payoffs at k = n_steps
                let term_base = (n_steps - 1) * local_paths;
                for m in 0..local_paths {
                    let h = pay_ref.eval(chi_sm[term_base + m], xi_sm[term_base + m]);
                    if h > 0.0 {
                        cashflow[m] = h;
                        stop_step[m] = n_steps;
                    }
                }

                // Reusable per-thread workspace (zero allocations across all backward steps)
                let mut itm_idx = Vec::with_capacity(local_paths);
                let mut itm_pay = Vec::with_capacity(local_paths);
                let mut x_col_buf = Vec::with_capacity(local_paths.min(4096) * n_basis);
                let mut x_saved_buf = Vec::with_capacity(local_paths.min(4096) * n_basis);
                let mut beta_local_buf = vec![0.0_f64; n_basis];
                let mut y_buf = Vec::with_capacity(local_paths.min(4096));
                let mut cont_buf = Vec::with_capacity(local_paths.min(4096));
                let mut v_buf = Vec::with_capacity(local_paths.min(4096));
                let mut b1_buf = vec![0.0_f64; deg + 1];
                let mut b2_buf = vec![0.0_f64; deg + 1];
                let mut r_local = vec![0.0_f64; n_basis * n_basis];
                let mut z_local = vec![0.0_f64; n_basis];

                // 2. Parallel backward induction k = n_steps - 1 ..= 1
                for k in (1..n_steps).rev() {
                    let step_idx = k - 1;
                    let row_base = step_idx * local_paths;
                    let chi_row = &chi_sm[row_base..row_base + local_paths];
                    let xi_row = &xi_sm[row_base..row_base + local_paths];

                    itm_idx.clear();
                    itm_pay.clear();
                    let mut s_chi = WelfordStats::new();
                    let mut s_xi = WelfordStats::new();
                    let mut cont_sum = NeumaierSum::new();

                    for m in 0..local_paths {
                        let cf = cashflow[m] * df;
                        cashflow[m] = cf;
                        let c = chi_row[m];
                        let x = xi_row[m];
                        let h = pay_ref.eval(c, x);
                        if h > 0.0 {
                            itm_idx.push(m);
                            itm_pay.push(h);
                            s_chi.push(c);
                            s_xi.push(x);
                            cont_sum.add(cf);
                        }
                    }

                    // Publish local ITM summary & synchronize
                    if let Ok(mut guard) = shared_ref.lock() {
                        let slot = &mut guard.summaries[tid];
                        slot.n_itm = itm_idx.len();
                        slot.s_chi = s_chi;
                        slot.s_xi = s_xi;
                        slot.cont_sum = cont_sum.total();
                        slot.compressed = false;
                    }
                    if active_threads > 1 {
                        barrier_ref.wait();
                    }

                    // Leader merges global moments and decides regression vs. mean continuation
                    if tid == 0 {
                        if let Ok(mut guard) = shared_ref.lock() {
                            let mut total_itm = 0usize;
                            let mut g_chi = WelfordStats::new();
                            let mut g_xi = WelfordStats::new();
                            let mut g_cont = 0.0_f64;
                            for s in &guard.summaries {
                                total_itm += s.n_itm;
                                g_chi.merge(&s.s_chi);
                                g_xi.merge(&s.s_xi);
                                g_cont += s.cont_sum;
                            }
                            if total_itm <= n_basis + 2 {
                                guard.broadcast.use_regression = false;
                                let avg = if total_itm > 0 {
                                    g_cont / (total_itm as f64)
                                } else {
                                    0.0
                                };
                                guard.broadcast.avg_cont = avg;
                                if total_itm > 0 {
                                    // Record constant continuation policy so OOS evaluation matches
                                    // the exact in-sample exercise rule at low-ITM steps.
                                    let mut const_beta = vec![0.0_f64; n_basis];
                                    const_beta[0] = avg;
                                    guard.step_models[step_idx] = Some(StepRegression {
                                        mean_chi: 0.0,
                                        inv_std_chi: 1.0,
                                        mean_xi: 0.0,
                                        inv_std_xi: 1.0,
                                        beta: const_beta,
                                    });
                                }
                            } else {
                                let mean_chi = g_chi.mean().unwrap_or(0.0);
                                let std_chi = g_chi.sample_variance().map(f64::sqrt).unwrap_or(1.0);
                                let inv_std_chi = if std_chi > 1e-12 { 1.0 / std_chi } else { 1.0 };
                                let mean_xi = g_xi.mean().unwrap_or(0.0);
                                let std_xi = g_xi.sample_variance().map(f64::sqrt).unwrap_or(1.0);
                                let inv_std_xi = if std_xi > 1e-12 { 1.0 / std_xi } else { 1.0 };
                                guard.broadcast.use_regression = true;
                                guard.broadcast.mean_chi = mean_chi;
                                guard.broadcast.inv_std_chi = inv_std_chi;
                                guard.broadcast.mean_xi = mean_xi;
                                guard.broadcast.inv_std_xi = inv_std_xi;
                            }
                        }
                    }
                    if active_threads > 1 {
                        barrier_ref.wait();
                    }

                    let (use_reg, mean_chi, inv_std_chi, mean_xi, inv_std_xi, avg_cont) = {
                        match shared_ref.lock() {
                            Ok(guard) => {
                                let b = &guard.broadcast;
                                (
                                    b.use_regression,
                                    b.mean_chi,
                                    b.inv_std_chi,
                                    b.mean_xi,
                                    b.inv_std_xi,
                                    b.avg_cont,
                                )
                            }
                            Err(_) => return,
                        }
                    };

                    if !use_reg {
                        for (&m, &h) in itm_idx.iter().zip(itm_pay.iter()) {
                            if h >= avg_cont {
                                cashflow[m] = h;
                                stop_step[m] = k;
                            }
                        }
                        continue;
                    }

                    // Build local column-major design matrix (reusing flat buffers)
                    let n_itm_local = itm_idx.len();
                    x_col_buf.resize(n_itm_local * n_basis, 0.0);
                    y_buf.resize(n_itm_local, 0.0);
                    for (row_i, &m) in itm_idx.iter().enumerate() {
                        let c_std = (chi_row[m] - mean_chi) * inv_std_chi;
                        let x_std = (xi_row[m] - mean_xi) * inv_std_xi;
                        basis.fill_col_major_row(
                            c_std,
                            x_std,
                            &mut x_col_buf,
                            n_itm_local,
                            row_i,
                            &mut b1_buf,
                            &mut b2_buf,
                        );
                        y_buf[row_i] = cashflow[m];
                    }

                    // Fast-path single-thread solves directly on full column-major matrix
                    if active_threads == 1 {
                        let mut qr_ws = QrWorkspace::new();
                        if let Err(err) = solve_qr_ols_col_major_into(
                            &x_col_buf,
                            n_itm_local,
                            n_basis,
                            &y_buf,
                            ridge_lambda,
                            &mut qr_ws,
                            &mut beta_local_buf,
                        ) {
                            if let Ok(mut guard) = shared_ref.lock() {
                                guard.error = Some(err);
                            }
                            return;
                        }
                        cont_buf.resize(n_itm_local, 0.0);
                        cont_buf.fill(0.0);
                        for (j, &bj) in beta_local_buf.iter().enumerate() {
                            axpy_unrolled4(
                                &mut cont_buf,
                                bj,
                                &x_col_buf[j * n_itm_local..(j + 1) * n_itm_local],
                            );
                        }
                        for (row_i, (&m, &h)) in itm_idx.iter().zip(itm_pay.iter()).enumerate() {
                            if h >= cont_buf[row_i] {
                                cashflow[m] = h;
                                stop_step[m] = k;
                            }
                        }
                        if let Ok(mut guard) = shared_ref.lock() {
                            guard.step_models[step_idx] = Some(StepRegression {
                                mean_chi,
                                inv_std_chi,
                                mean_xi,
                                inv_std_xi,
                                beta: beta_local_buf.clone(),
                            });
                        }
                        continue;
                    }

                    // Multi-thread TSQR reduction: compress local shard before copying to leader
                    if n_itm_local >= n_basis {
                        x_saved_buf.resize(n_itm_local * n_basis, 0.0);
                        x_saved_buf.copy_from_slice(&x_col_buf);
                        tsqr_compress_shard(
                            &mut x_col_buf,
                            &mut y_buf,
                            n_itm_local,
                            n_basis,
                            &mut v_buf,
                            &mut r_local,
                            &mut z_local,
                        );
                        if let Ok(mut guard) = shared_ref.lock() {
                            let slot = &mut guard.summaries[tid];
                            slot.compressed = true;
                            slot.r_local.resize(n_basis * n_basis, 0.0);
                            slot.r_local.copy_from_slice(&r_local);
                            slot.z_local.resize(n_basis, 0.0);
                            slot.z_local.copy_from_slice(&z_local);
                        }
                    } else if n_itm_local > 0 {
                        x_saved_buf.resize(n_itm_local * n_basis, 0.0);
                        x_saved_buf.copy_from_slice(&x_col_buf);
                        if let Ok(mut guard) = shared_ref.lock() {
                            let slot = &mut guard.summaries[tid];
                            slot.compressed = false;
                            slot.raw_x_col.resize(n_itm_local * n_basis, 0.0);
                            slot.raw_x_col.copy_from_slice(&x_col_buf);
                            slot.raw_y.resize(n_itm_local, 0.0);
                            slot.raw_y.copy_from_slice(&y_buf);
                        }
                    }
                    barrier_ref.wait();

                    // Thread 0 stacks small R_t (at most 16*10 = 160 rows!) and solves exact QR
                    if tid == 0 {
                        if let Ok(mut guard) = shared_ref.lock() {
                            let mut total_stack_rows = 0usize;
                            for s in &guard.summaries {
                                if s.compressed {
                                    total_stack_rows += n_basis;
                                } else {
                                    total_stack_rows += s.n_itm;
                                }
                            }
                            let mut stack_x_col = vec![0.0_f64; total_stack_rows * n_basis];
                            let mut stack_y = vec![0.0_f64; total_stack_rows];
                            let mut row_off = 0usize;
                            for s in &guard.summaries {
                                if s.compressed {
                                    for j in 0..n_basis {
                                        let src = &s.r_local[j * n_basis..(j + 1) * n_basis];
                                        let dst = &mut stack_x_col[j * total_stack_rows + row_off
                                            ..j * total_stack_rows + row_off + n_basis];
                                        dst.copy_from_slice(src);
                                    }
                                    stack_y[row_off..row_off + n_basis].copy_from_slice(&s.z_local);
                                    row_off += n_basis;
                                } else if s.n_itm > 0 {
                                    let r_cnt = s.n_itm;
                                    for j in 0..n_basis {
                                        let src = &s.raw_x_col[j * r_cnt..(j + 1) * r_cnt];
                                        let dst = &mut stack_x_col[j * total_stack_rows + row_off
                                            ..j * total_stack_rows + row_off + r_cnt];
                                        dst.copy_from_slice(src);
                                    }
                                    stack_y[row_off..row_off + r_cnt].copy_from_slice(&s.raw_y);
                                    row_off += r_cnt;
                                }
                            }

                            let mut qr_ws = QrWorkspace::new();
                            let mut beta = vec![0.0_f64; n_basis];
                            match solve_qr_ols_col_major_into(
                                &stack_x_col,
                                total_stack_rows,
                                n_basis,
                                &stack_y,
                                ridge_lambda,
                                &mut qr_ws,
                                &mut beta,
                            ) {
                                Ok(()) => {
                                    guard.broadcast.beta.copy_from_slice(&beta);
                                    guard.broadcast.qr_ok = true;
                                    guard.step_models[step_idx] = Some(StepRegression {
                                        mean_chi,
                                        inv_std_chi,
                                        mean_xi,
                                        inv_std_xi,
                                        beta,
                                    });
                                }
                                Err(err) => {
                                    guard.broadcast.qr_ok = false;
                                    guard.error = Some(err);
                                }
                            }
                        }
                    }
                    barrier_ref.wait();

                    let qr_ok = match shared_ref.lock() {
                        Ok(guard) => {
                            if guard.broadcast.qr_ok {
                                beta_local_buf.copy_from_slice(&guard.broadcast.beta);
                                true
                            } else {
                                false
                            }
                        }
                        Err(_) => return,
                    };
                    if !qr_ok {
                        return;
                    }

                    if n_itm_local > 0 {
                        cont_buf.resize(n_itm_local, 0.0);
                        cont_buf.fill(0.0);
                        for (j, &bj) in beta_local_buf.iter().enumerate() {
                            axpy_unrolled4(
                                &mut cont_buf,
                                bj,
                                &x_saved_buf[j * n_itm_local..(j + 1) * n_itm_local],
                            );
                        }
                        for (row_i, (&m, &h)) in itm_idx.iter().zip(itm_pay.iter()).enumerate() {
                            if h >= cont_buf[row_i] {
                                cashflow[m] = h;
                                stop_step[m] = k;
                            }
                        }
                    }
                }

                // 3. Discount from step 1 to t = 0 and compute shard statistics
                let mut local_w = WelfordStats::new();
                if antithetic {
                    let pairs = local_paths / 2;
                    for p in 0..pairs {
                        let v0 = cashflow[2 * p] * df;
                        let v1 = cashflow[2 * p + 1] * df;
                        local_w.push(0.5 * (v0 + v1));
                    }
                } else {
                    for &cf in &cashflow {
                        local_w.push(cf * df);
                    }
                }

                let mut exercised = 0usize;
                let mut time_sum = NeumaierSum::new();
                for &st in &stop_step {
                    if st > 0 {
                        exercised += 1;
                        time_sum.add((st as f64) * dt);
                    }
                }

                if let Ok(mut guard) = shared_ref.lock() {
                    guard.shard_stats[tid] = local_w;
                    guard.shard_exercised[tid] = exercised;
                    guard.shard_stop_time_sum[tid] = time_sum.total();
                }
            });
        }
    });

    let mut guard = shared
        .into_inner()
        .map_err(|_| HotellingError::DomainError {
            message: String::from("LSMC shared state lock poisoned"),
        })?;
    if let Some(err) = guard.error.take() {
        return Err(err);
    }

    let mut global_stats = WelfordStats::new();
    let mut exercised_count = 0usize;
    let mut sum_time = NeumaierSum::new();
    for tid in 0..active_threads {
        global_stats.merge(&guard.shard_stats[tid]);
        exercised_count += guard.shard_exercised[tid];
        sum_time.add(guard.shard_stop_time_sum[tid]);
    }

    let cont_val_is = global_stats.mean()?;
    let se_in_sample = global_stats.standard_error()?;
    let value_in_sample = cont_val_is.max(immediate_exercise_value);
    let exercise_fraction = (exercised_count as f64) / (n_paths as f64);
    let mean_exercise_time = if exercised_count > 0 {
        sum_time.total() / (exercised_count as f64)
    } else {
        config.horizon
    };

    // Out-of-sample split-sample streaming validation (zero path matrix memory, multi-core!)
    let (value_out_of_sample, se_out_of_sample) = if config.n_oos_paths > 0 {
        let n_oos = if config.antithetic && config.n_oos_paths % 2 != 0 {
            config.n_oos_paths + 1
        } else {
            config.n_oos_paths
        };
        let oos_seed = config.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let oos_threads = n_threads
            .min(if config.antithetic { n_oos / 2 } else { n_oos })
            .max(1);
        let (val_oos, se_oos) = evaluate_oos_streaming_parallel(
            params,
            trans,
            &pay_eval,
            config.basis,
            &guard.step_models,
            n_oos,
            n_steps,
            dt,
            config.horizon,
            config.antithetic,
            oos_seed,
            oos_threads,
        )?;
        (Some(val_oos.max(immediate_exercise_value)), Some(se_oos))
    } else {
        (None, None)
    };

    Ok(LsmcResult {
        value_in_sample,
        se_in_sample,
        value_out_of_sample,
        se_out_of_sample,
        immediate_exercise_value,
        mean_exercise_time,
        exercise_fraction,
        n_paths_used: n_paths,
        n_threads_used: active_threads,
    })
}
