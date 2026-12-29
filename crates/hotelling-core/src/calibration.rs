//! Empirical calibration of stochastic commodity price models to real time
//! series (World Bank Pink Sheet): GBM exact MLE, 1-factor Ornstein-Uhlenbeck
//! exact Gaussian AR(1) MLE, 2-factor Schwartz-Smith state-space Kalman filter
//! MLE, and Politis-Romano stationary block bootstrap inference.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::thread;

use crate::error::{HotellingError, Result};
use crate::linalg::{
    bfgs_minimize, dot_unrolled4, invert_matrix, nelder_mead_minimize, qr_xtx_inv, solve_qr_ols,
    Matrix, OptimizerConfig,
};
use crate::lsmc::one_minus_exp_over_x;
use crate::numerics::{
    chi2_cdf, f_cdf, student_t_cdf, student_t_inv_cdf, NeumaierSum, WelfordStats,
};
use crate::rng::Xoshiro256StarStar;

/// Maximum likelihood estimate of a Geometric Brownian Motion price process
/// $dP/P = \alpha\,dt + \sigma\,dW$ with exact Itô convexity and DOF adjustments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GbmEstimate {
    /// Annualized physical drift $\hat{\alpha} = \bar{r}/\Delta t + \frac{1}{2}\hat{\sigma}^2$.
    pub alpha: f64,
    /// Annualized volatility $\hat{\sigma} = \sqrt{s_r^2 / \Delta t}$ (unbiased DOF $n - 1$).
    pub sigma: f64,
    /// Exact asymptotic standard error $\operatorname{SE}(\hat{\alpha})$.
    pub se_alpha: f64,
    /// Exact asymptotic standard error $\operatorname{SE}(\hat{\sigma})$.
    pub se_sigma: f64,
    /// Gaussian log-likelihood evaluated at MLE.
    pub log_likelihood: f64,
    /// Akaike Information Criterion $2k - 2\ell$.
    pub aic: f64,
    /// Bayesian Information Criterion $k \ln n - 2\ell$.
    pub bic: f64,
    /// Number of log-return observations $n$.
    pub n_returns: usize,
    /// Sampling interval $\Delta t$ in years.
    pub dt_years: f64,
}

/// Exact Gaussian AR(1) MLE of the 1-factor Schwartz (1997) Ornstein-Uhlenbeck
/// log-price process $dy_t = \kappa(\theta - y_t)\,dt + \sigma\,dW_t$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OuEstimate {
    /// Mean-reversion speed $\hat{\kappa} > 0$ (annualized).
    pub kappa: f64,
    /// Long-run equilibrium log-price $\hat{\theta}$ (long-run price level $e^{\hat{\theta}}$).
    pub theta: f64,
    /// Instantaneous diffusion volatility $\hat{\sigma} > 0$ (annualized).
    pub sigma: f64,
    /// Implied half-life of price shocks $\ln(2)/\hat{\kappa}$ in years.
    pub half_life_years: f64,
    /// Discrete AR(1) persistence $\hat{\phi} = e^{-\hat{\kappa}\Delta t} \in (0, 1)$.
    pub phi_mle: f64,
    /// Marriott-Pope / Kendall finite-sample bias-corrected persistence $\hat{\phi}_{\text{MP}}$.
    pub phi_bias_corrected: f64,
    /// Observed-Hessian / delta-method standard error of $\hat{\kappa}$.
    pub se_kappa: f64,
    /// Observed-Hessian / delta-method standard error of $\hat{\theta}$.
    pub se_theta: f64,
    /// Observed-Hessian / delta-method standard error of $\hat{\sigma}$.
    pub se_sigma: f64,
    /// Conditional Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of transition observations $n$.
    pub n_returns: usize,
    /// Sampling interval $\Delta t$ in years.
    pub dt_years: f64,
}

/// Configuration for 2-factor Schwartz-Smith (2000) state-space Kalman MLE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchwartzSmithCalibrationConfig {
    /// Sampling interval $\Delta t$ in years (e.g., $1/12$ for monthly Pink Sheet data).
    pub dt_years: f64,
    /// Optional fixed measurement-error standard deviation $\sigma_{\text{obs}} \ge 0$
    /// (`None` estimates $\sigma_{\text{obs}}$ jointly via MLE).
    pub fixed_obs_noise: Option<f64>,
    /// Quasi-Newton / simplex optimizer settings.
    pub optimizer: OptimizerConfig,
}

impl Default for SchwartzSmithCalibrationConfig {
    fn default() -> Self {
        Self {
            dt_years: 1.0 / 12.0,
            fixed_obs_noise: None,
            optimizer: OptimizerConfig::default(),
        }
    }
}

/// State-space Kalman filter MLE of the physical 2-factor Schwartz & Smith (2000)
/// model ($\ln S_t = \chi_t + \xi_t$) from a spot commodity price series.
#[derive(Debug, Clone, PartialEq)]
pub struct SchwartzSmithEstimate {
    /// Short-term mean-reversion speed $\hat{\kappa} > 0$.
    pub kappa: f64,
    /// Long-term equilibrium log-price drift $\hat{\mu}_\xi$.
    pub mu_xi: f64,
    /// Short-term factor volatility $\hat{\sigma}_\chi > 0$.
    pub sigma_chi: f64,
    /// Long-term factor volatility $\hat{\sigma}_\xi > 0$.
    pub sigma_xi: f64,
    /// Factor correlation $\hat{\rho}_{\chi\xi} \in (-1, 1)$.
    pub rho_chi_xi: f64,
    /// Observation measurement noise standard deviation $\hat{\sigma}_{\text{obs}} \ge 0$.
    pub sigma_obs: f64,
    /// Standard error of $\hat{\kappa}$ from numerical observed Hessian.
    pub se_kappa: f64,
    /// Standard error of $\hat{\mu}_\xi$.
    pub se_mu_xi: f64,
    /// Standard error of $\hat{\sigma}_\chi$.
    pub se_sigma_chi: f64,
    /// Standard error of $\hat{\sigma}_\xi$.
    pub se_sigma_xi: f64,
    /// Standard error of $\hat{\rho}_{\chi\xi}$.
    pub se_rho_chi_xi: f64,
    /// Maximized Kalman Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Kalman-filtered short-term deviation series $\hat{\chi}_{t|t}$.
    pub filtered_chi: Vec<f64>,
    /// Kalman-filtered long-term equilibrium log-price series $\hat{\xi}_{t|t}$.
    pub filtered_xi: Vec<f64>,
    /// Standardized one-step prediction innovations $v_t / \sqrt{F_t}$.
    pub standardized_innovations: Vec<f64>,
    /// Number of price observations $n + 1$.
    pub n_obs: usize,
    /// Optimizer iterations executed.
    pub iterations: usize,
}

/// Summary of Politis-Romano (1994) stationary block bootstrap inference.
#[derive(Debug, Clone, PartialEq)]
pub struct BootstrapSummary {
    /// Parameter labels corresponding to entries in `means`, `std_errors`, and CIs.
    pub param_names: Vec<String>,
    /// Bootstrap parameter means.
    pub means: Vec<f64>,
    /// Bootstrap standard errors (DOF $B - 1$).
    pub std_errors: Vec<f64>,
    /// Percentile 2.5% lower confidence limits.
    pub ci_lower_95: Vec<f64>,
    /// Percentile 97.5% upper confidence limits.
    pub ci_upper_95: Vec<f64>,
    /// Number of bootstrap replications $B$.
    pub replications: usize,
    /// Expected geometric block length $L_b = 1/p$.
    pub expected_block_len: f64,
}

fn validate_positive_prices(prices: &[f64]) -> Result<Vec<f64>> {
    let mut log_p = Vec::with_capacity(prices.len());
    for (idx, &p) in prices.iter().enumerate() {
        if !p.is_finite() || p <= 0.0 {
            return Err(HotellingError::invalid_param(
                "prices",
                format!("price at index {idx} must be finite and > 0, got {p}"),
            ));
        }
        log_p.push(p.ln());
    }
    Ok(log_p)
}

/// Estimate GBM parameters $(\hat{\alpha}, \hat{\sigma})$ by exact MLE with
/// Itô convexity correction and exact degrees-of-freedom standard errors.
pub fn estimate_gbm_mle(prices: &[f64], dt_years: f64) -> Result<GbmEstimate> {
    HotellingError::check_positive("dt_years", dt_years)?;
    if prices.len() < 3 {
        return Err(HotellingError::InsufficientObservations {
            required: 3,
            actual: prices.len(),
        });
    }
    let log_p = validate_positive_prices(prices)?;
    let n = log_p.len() - 1;
    let mut stats = WelfordStats::new();
    let mut sum_r = NeumaierSum::new();
    for t in 1..log_p.len() {
        let r_t = log_p[t] - log_p[t - 1];
        stats.push(r_t);
        sum_r.add(r_t);
    }

    let r_bar = sum_r.total() / (n as f64);
    let s_r2 = stats.sample_variance()?;
    let mle_r2 = stats.mle_variance()?;
    if mle_r2 <= 0.0 {
        return Err(HotellingError::DomainError {
            message: String::from("zero log-return variance in GBM estimation"),
        });
    }

    let sigma = (s_r2 / dt_years).sqrt();
    let alpha = r_bar / dt_years + 0.5 * sigma * sigma;
    let nf = n as f64;
    let se_sigma = sigma / (2.0 * (nf - 1.0)).sqrt();
    let se_alpha =
        ((sigma * sigma) / (nf * dt_years) + (sigma.powi(4)) / (2.0 * (nf - 1.0))).sqrt();

    let log_likelihood = -0.5 * nf * ((2.0 * PI * mle_r2).ln() + 1.0);
    let aic = 4.0 - 2.0 * log_likelihood;
    let bic = 2.0 * nf.ln() - 2.0 * log_likelihood;

    Ok(GbmEstimate {
        alpha,
        sigma,
        se_alpha,
        se_sigma,
        log_likelihood,
        aic,
        bic,
        n_returns: n,
        dt_years,
    })
}

/// Conditional Gaussian log-likelihood of 1-factor OU in continuous-time parameters
/// $(\kappa, \theta, \sigma)$.
fn ou_log_likelihood(y: &[f64], dt: f64, kappa: f64, theta: f64, sigma: f64) -> f64 {
    if kappa <= 0.0 || sigma <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let phi = (-kappa * dt).exp();
    let c = theta * (1.0 - phi);
    let var_eps = sigma * sigma * dt * one_minus_exp_over_x(2.0 * kappa * dt);
    if var_eps <= 1e-30 {
        return f64::NEG_INFINITY;
    }
    let n = y.len() - 1;
    let mut sse = NeumaierSum::new();
    for t in 1..y.len() {
        let e = y[t] - c - phi * y[t - 1];
        sse.add(e * e);
    }
    -0.5 * ((n as f64) * (2.0 * PI * var_eps).ln() + sse.total() / var_eps)
}

/// Exact analytical observed Hessian standard errors for 1-factor OU conditional
/// Gaussian AR(1) MLE via the Jacobian chain rule `I(kappa, theta, sigma) = J^T I(phi, c, v) J`.
/// Avoids catastrophic cancellation in finite-difference Hessians when `kappa * dt << 1`.
fn ou_analytical_std_errors(y: &[f64], dt: f64, kappa: f64, theta: f64, sigma: f64) -> [f64; 3] {
    let n = y.len() - 1;
    let nf = n as f64;
    let phi = (-kappa * dt).exp();
    let one_m_phi = -(-kappa * dt).exp_m1();
    let c = theta * one_m_phi;
    let u = 2.0 * kappa * dt;
    let v = sigma * sigma * dt * one_minus_exp_over_x(u);

    if !v.is_finite() || v <= 1e-30 {
        return [f64::NAN, f64::NAN, f64::NAN];
    }

    let mut sum_x = NeumaierSum::new();
    let mut sum_x2 = NeumaierSum::new();
    let mut sum_e = NeumaierSum::new();
    let mut sum_ex = NeumaierSum::new();
    let mut sum_e2 = NeumaierSum::new();
    for t in 1..y.len() {
        let xp = y[t - 1];
        let e = y[t] - c - phi * xp;
        sum_x.add(xp);
        sum_x2.add(xp * xp);
        sum_e.add(e);
        sum_ex.add(e * xp);
        sum_e2.add(e * e);
    }

    let inv_v = 1.0 / v;
    let inv_v2 = inv_v * inv_v;
    let i_pcv = [
        [
            sum_x2.total() * inv_v,
            sum_x.total() * inv_v,
            sum_ex.total() * inv_v2,
        ],
        [sum_x.total() * inv_v, nf * inv_v, sum_e.total() * inv_v2],
        [
            sum_ex.total() * inv_v2,
            sum_e.total() * inv_v2,
            -0.5 * nf * inv_v2 + sum_e2.total() * inv_v2 * inv_v,
        ],
    ];

    let dv_dk = if u.abs() < 1e-4 {
        sigma * sigma * dt * dt * (-1.0 + (2.0 / 3.0) * u - 0.25 * u * u + (1.0 / 15.0) * u * u * u)
    } else {
        let e2 = (-u).exp();
        sigma * sigma * (-(1.0 - e2) / (2.0 * kappa * kappa) + dt * e2 / kappa)
    };
    let jac = [
        [-dt * phi, 0.0, 0.0],
        [theta * dt * phi, one_m_phi, 0.0],
        [dv_dk, 0.0, 2.0 * v / sigma],
    ];

    let mut tmp = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for col in 0..3 {
            tmp[r][col] =
                i_pcv[r][0] * jac[0][col] + i_pcv[r][1] * jac[1][col] + i_pcv[r][2] * jac[2][col];
        }
    }

    let mut info = Matrix::zeros(3, 3);
    for r in 0..3 {
        for col in 0..3 {
            let val = jac[0][r] * tmp[0][col] + jac[1][r] * tmp[1][col] + jac[2][r] * tmp[2][col];
            let _ = info.set(r, col, val);
        }
    }

    if let Ok(cov) = invert_matrix(&info) {
        let v0 = cov.get(0, 0).unwrap_or(-1.0);
        let v1 = cov.get(1, 1).unwrap_or(-1.0);
        let v2 = cov.get(2, 2).unwrap_or(-1.0);
        if v0.is_finite() && v0 > 0.0 && v1.is_finite() && v1 > 0.0 && v2.is_finite() && v2 > 0.0 {
            return [v0.sqrt(), v1.sqrt(), v2.sqrt()];
        }
    }

    let ou_bounds = [
        (0.0, f64::INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
        (0.0, f64::INFINITY),
    ];
    let fallback = observed_hessian_std_errors(&[kappa, theta, sigma], &ou_bounds, |th| {
        ou_log_likelihood(y, dt, th[0], th[1], th[2])
    });
    [fallback[0], fallback[1], fallback[2]]
}

/// Compute domain-safe numerical observed-information standard errors via central
/// second differences of the log-likelihood $\ell(\theta)$, clamping step sizes
/// strictly inside each parameter's open domain `(lo, hi)` so boundary-adjacent
/// estimates never step into `-Inf`.
fn observed_hessian_std_errors<F>(theta: &[f64], bounds: &[(f64, f64)], loglik: F) -> Vec<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let p = theta.len();
    let f0 = loglik(theta);
    if !f0.is_finite() {
        return vec![f64::NAN; p];
    }
    let mut h_step = vec![0.0; p];
    for i in 0..p {
        let mut hi = 1e-4 * (1.0 + theta[i].abs());
        if let Some(&(lo_b, hi_b)) = bounds.get(i) {
            if lo_b.is_finite() {
                let dist = (theta[i] - lo_b).max(0.0);
                if dist > 0.0 {
                    hi = hi.min(0.25 * dist);
                }
            }
            if hi_b.is_finite() {
                let dist = (hi_b - theta[i]).max(0.0);
                if dist > 0.0 {
                    hi = hi.min(0.25 * dist);
                }
            }
        }
        h_step[i] = hi.max(1e-9);
    }
    let mut info = Matrix::zeros(p, p);
    let mut x = theta.to_vec();

    // Pass 1: finalize domain-safe step sizes and diagonal curvatures first
    for i in 0..p {
        let mut hi = h_step[i];
        let mut d2 = f64::NAN;
        for _ in 0..4 {
            x[i] = theta[i] + hi;
            let fp = loglik(&x);
            x[i] = theta[i] - hi;
            let fm = loglik(&x);
            x[i] = theta[i];
            if fp.is_finite() && fm.is_finite() {
                d2 = (fp - 2.0 * f0 + fm) / (hi * hi);
                h_step[i] = hi;
                break;
            }
            hi *= 0.25;
        }
        let _ = info.set(i, i, -d2);
    }

    // Pass 2: cross-partials using finalized domain-safe steps for both coordinates
    for i in 0..p {
        let hi_eff = h_step[i];
        for j in (i + 1)..p {
            let hj = h_step[j];
            x[i] = theta[i] + hi_eff;
            x[j] = theta[j] + hj;
            let fpp = loglik(&x);
            x[j] = theta[j] - hj;
            let fpm = loglik(&x);
            x[i] = theta[i] - hi_eff;
            let fmm = loglik(&x);
            x[j] = theta[j] + hj;
            let fmp = loglik(&x);
            x[i] = theta[i];
            x[j] = theta[j];
            let d2_ij = if fpp.is_finite() && fpm.is_finite() && fmp.is_finite() && fmm.is_finite()
            {
                (fpp - fpm - fmp + fmm) / (4.0 * hi_eff * hj)
            } else {
                0.0
            };
            let _ = info.set(i, j, -d2_ij);
            let _ = info.set(j, i, -d2_ij);
        }
    }

    if let Ok(cov) = invert_matrix(&info) {
        let mut ses = vec![f64::NAN; p];
        let mut all_ok = true;
        for (i, se_i) in ses.iter_mut().enumerate().take(p) {
            let v = cov.get(i, i).unwrap_or(-1.0);
            if v.is_finite() && v > 0.0 {
                *se_i = v.sqrt();
            } else {
                all_ok = false;
            }
        }
        if all_ok {
            return ses;
        }
    }

    // Diagonal curvature fallback if full Hessian is nearly indefinite
    let mut ses = vec![f64::NAN; p];
    for (i, se_i) in ses.iter_mut().enumerate().take(p) {
        let diag = info.get(i, i).unwrap_or(0.0);
        if diag.is_finite() && diag > 1e-14 {
            *se_i = (1.0 / diag).sqrt();
        }
    }
    ses
}

/// Estimate 1-factor Ornstein-Uhlenbeck parameters $(\hat{\kappa}, \hat{\theta}, \hat{\sigma})$
/// via exact conditional Gaussian AR(1) MLE with Marriott-Pope bias diagnostics.
pub fn estimate_ou_mle(prices: &[f64], dt_years: f64) -> Result<OuEstimate> {
    HotellingError::check_positive("dt_years", dt_years)?;
    if prices.len() < 5 {
        return Err(HotellingError::InsufficientObservations {
            required: 5,
            actual: prices.len(),
        });
    }
    let y = validate_positive_prices(prices)?;
    let n = y.len() - 1;
    let nf = n as f64;

    let mut sum_prev = NeumaierSum::new();
    let mut sum_curr = NeumaierSum::new();
    for t in 1..y.len() {
        sum_prev.add(y[t - 1]);
        sum_curr.add(y[t]);
    }
    let mean_prev = sum_prev.total() / nf;
    let mean_curr = sum_curr.total() / nf;

    let mut s_xx = NeumaierSum::new();
    let mut s_xy = NeumaierSum::new();
    for t in 1..y.len() {
        let dx = y[t - 1] - mean_prev;
        let dy = y[t] - mean_curr;
        s_xx.add(dx * dx);
        s_xy.add(dx * dy);
    }
    let denom = s_xx.total();
    if denom <= 1e-30 {
        return Err(HotellingError::DomainError {
            message: String::from("constant log-price series in OU estimation"),
        });
    }

    let phi_mle = s_xy.total() / denom;
    if !phi_mle.is_finite() || phi_mle <= 0.0 || phi_mle >= 1.0 {
        return Err(HotellingError::NonStationaryProcess { phi: phi_mle });
    }
    let c_hat = mean_curr - phi_mle * mean_prev;

    let mut sse = NeumaierSum::new();
    for t in 1..y.len() {
        let resid = y[t] - c_hat - phi_mle * y[t - 1];
        sse.add(resid * resid);
    }
    let sigma_eps_mle2 = sse.total() / nf;
    if sigma_eps_mle2 <= 0.0 {
        return Err(HotellingError::DomainError {
            message: String::from("zero residual variance in OU estimation"),
        });
    }

    let kappa = -phi_mle.ln() / dt_years;
    let theta = c_hat / (1.0 - phi_mle);
    let sigma = (2.0 * kappa * sigma_eps_mle2 / (1.0 - phi_mle * phi_mle)).sqrt();
    let half_life_years = 2.0_f64.ln() / kappa;
    let phi_bias_corrected = (phi_mle + (1.0 + 3.0 * phi_mle) / nf).min(1.0 - 1e-9);

    let log_likelihood = ou_log_likelihood(&y, dt_years, kappa, theta, sigma);
    let aic = 6.0 - 2.0 * log_likelihood;
    let bic = 3.0 * nf.ln() - 2.0 * log_likelihood;

    let ses = ou_analytical_std_errors(&y, dt_years, kappa, theta, sigma);

    Ok(OuEstimate {
        kappa,
        theta,
        sigma,
        half_life_years,
        phi_mle,
        phi_bias_corrected,
        se_kappa: ses[0],
        se_theta: ses[1],
        se_sigma: ses[2],
        log_likelihood,
        aic,
        bic,
        n_returns: n,
        dt_years,
    })
}

/// Output of one Joseph-form 2-factor Schwartz-Smith Kalman filter pass.
struct KalmanPass {
    log_likelihood: f64,
    filtered_chi: Vec<f64>,
    filtered_xi: Vec<f64>,
    std_innovations: Vec<f64>,
}

/// Run the 2-state Joseph-form Kalman filter for $\ln S_t = \chi_t + \xi_t + \epsilon_t$.
#[allow(clippy::too_many_arguments)]
fn run_schwartz_smith_kalman(
    y: &[f64],
    dt: f64,
    kappa: f64,
    mu_xi: f64,
    sigma_chi: f64,
    sigma_xi: f64,
    rho: f64,
    sigma_obs: f64,
    store_series: bool,
) -> Result<KalmanPass> {
    if kappa <= 0.0
        || sigma_chi <= 0.0
        || sigma_xi <= 0.0
        || sigma_obs < 0.0
        || rho <= -0.9999
        || rho >= 0.9999
    {
        return Err(HotellingError::DomainError {
            message: String::from("invalid Schwartz-Smith Kalman parameters"),
        });
    }

    let n_obs = y.len();
    let phi = (-kappa * dt).exp();
    let phi1 = dt * one_minus_exp_over_x(kappa * dt);
    let phi2 = dt * one_minus_exp_over_x(2.0 * kappa * dt);

    let q11 = sigma_chi * sigma_chi * phi2;
    let q22 = sigma_xi * sigma_xi * dt;
    let q12 = rho * sigma_chi * sigma_xi * phi1;
    let r_obs = sigma_obs * sigma_obs;
    let d_xi = mu_xi * dt;

    // Exact partially-diffuse posterior at t = 0 given y_0 = chi_0 + xi_0 + eps_0
    // with stationary chi_0 ~ N(0, sigma_chi^2 / (2 kappa)) and diffuse xi_0:
    let v_chi = (sigma_chi * sigma_chi) / (2.0 * kappa);
    let mut x1 = 0.0_f64;
    let mut x2 = y[0];
    let mut p11 = v_chi;
    let mut p12 = -v_chi;
    let mut p22 = v_chi + r_obs;

    let mut filtered_chi = if store_series {
        Vec::with_capacity(n_obs)
    } else {
        Vec::new()
    };
    let mut filtered_xi = if store_series {
        Vec::with_capacity(n_obs)
    } else {
        Vec::new()
    };
    let mut std_innovations = if store_series {
        Vec::with_capacity(n_obs - 1)
    } else {
        Vec::new()
    };

    if store_series {
        filtered_chi.push(x1);
        filtered_xi.push(x2);
    }

    let log_2pi = (2.0 * PI).ln();
    let phi_sq = phi * phi;
    let mut ll_sum = NeumaierSum::new();

    for &y_t in y.iter().skip(1) {
        // Predict: T = diag(phi, 1), d = [0, mu_xi * dt]
        let x1_pred = phi * x1;
        let x2_pred = x2 + d_xi;

        let p11_pred = phi_sq * p11 + q11;
        let p12_pred = phi * p12 + q12;
        let p22_pred = p22 + q22;

        // Innovation: H = [1, 1]
        let v_t = y_t - (x1_pred + x2_pred);
        let f_t = p11_pred + 2.0 * p12_pred + p22_pred + r_obs;
        if !f_t.is_finite() || f_t <= 1e-18 {
            return Err(HotellingError::NonPositiveDefinite {
                context: String::from("Kalman innovation variance F_t <= 0"),
            });
        }
        let inv_f_t = 1.0 / f_t;

        ll_sum.add(f_t.ln() + (v_t * v_t) * inv_f_t);

        // Kalman gain K = P_pred H^T / F_t
        let k1 = (p11_pred + p12_pred) * inv_f_t;
        let k2 = (p12_pred + p22_pred) * inv_f_t;

        x1 = x1_pred + k1 * v_t;
        x2 = x2_pred + k2 * v_t;

        // Joseph-form covariance update: (I - K H) P_pred (I - K H)^T + K R K^T
        // Let M = I - K H = [[1 - k1, -k1], [-k2, 1 - k2]]
        let m11 = 1.0 - k1;
        let m12 = -k1;
        let m21 = -k2;
        let m22 = 1.0 - k2;

        // A = M * P_pred
        let a11 = m11 * p11_pred + m12 * p12_pred;
        let a12 = m11 * p12_pred + m12 * p22_pred;
        let a21 = m21 * p11_pred + m22 * p12_pred;
        let a22 = m21 * p12_pred + m22 * p22_pred;

        p11 = (a11 * m11 + a12 * m12 + k1 * k1 * r_obs).max(0.0);
        p12 = a11 * m21 + a12 * m22 + k1 * k2 * r_obs;
        p22 = (a21 * m21 + a22 * m22 + k2 * k2 * r_obs).max(0.0);

        if store_series {
            filtered_chi.push(x1);
            filtered_xi.push(x2);
            std_innovations.push(v_t * inv_f_t.sqrt());
        }
    }

    let log_likelihood = -0.5 * (((n_obs - 1) as f64) * log_2pi + ll_sum.total());
    Ok(KalmanPass {
        log_likelihood,
        filtered_chi,
        filtered_xi,
        std_innovations,
    })
}

/// Estimate the physical 2-factor Schwartz & Smith (2000) model via Joseph-form
/// Kalman filter maximum likelihood.
pub fn estimate_schwartz_smith_kalman(
    prices: &[f64],
    config: &SchwartzSmithCalibrationConfig,
) -> Result<SchwartzSmithEstimate> {
    HotellingError::check_positive("config.dt_years", config.dt_years)?;
    if let Some(obs_noise) = config.fixed_obs_noise {
        HotellingError::check_non_negative("config.fixed_obs_noise", obs_noise)?;
    }
    if prices.len() < 24 {
        return Err(HotellingError::InsufficientObservations {
            required: 24,
            actual: prices.len(),
        });
    }

    let y = validate_positive_prices(prices)?;
    let dt = config.dt_years;
    let gbm = estimate_gbm_mle(prices, dt)?;
    let ou_kappa_guess = estimate_ou_mle(prices, dt)
        .map(|o| o.kappa.clamp(0.15, 4.0))
        .unwrap_or(0.8);

    let est_obs = config.fixed_obs_noise.is_none();
    let unpack = |u: &[f64]| -> (f64, f64, f64, f64, f64, f64) {
        let kappa = u[0].clamp(-6.0, 4.0).exp();
        let mu_xi = u[1].clamp(-5.0, 5.0);
        let sigma_chi = u[2].clamp(-8.0, 3.0).exp();
        let sigma_xi = u[3].clamp(-8.0, 3.0).exp();
        let rho = 0.995 * u[4].clamp(-5.0, 5.0).tanh();
        let sigma_obs = match config.fixed_obs_noise {
            Some(fixed) => fixed,
            None => u[5].clamp(-12.0, 2.0).exp(),
        };
        (kappa, mu_xi, sigma_chi, sigma_xi, rho, sigma_obs)
    };

    let neg_ll = |u: &[f64]| -> Result<f64> {
        let (kappa, mu_xi, sigma_chi, sigma_xi, rho, sigma_obs) = unpack(u);
        match run_schwartz_smith_kalman(
            &y, dt, kappa, mu_xi, sigma_chi, sigma_xi, rho, sigma_obs, false,
        ) {
            Ok(pass) if pass.log_likelihood.is_finite() => Ok(-pass.log_likelihood),
            _ => Ok(1e30),
        }
    };

    // Unconstrained initial guess seeded from empirical GBM + OU
    let mu0 = gbm.alpha - 0.5 * gbm.sigma * gbm.sigma;
    let sig_short0 = (0.7 * gbm.sigma).max(0.05);
    let sig_long0 = (0.6 * gbm.sigma).max(0.05);
    let mut init = vec![
        ou_kappa_guess.ln(),
        mu0,
        sig_short0.ln(),
        sig_long0.ln(),
        0.1,
    ];
    let mut step = vec![0.4, 0.05, 0.3, 0.3, 0.4];
    if est_obs {
        init.push((0.02 * gbm.sigma * dt.sqrt()).max(1e-4).ln());
        step.push(0.5);
    }

    let nm_cfg = OptimizerConfig {
        tol: config.optimizer.tol.max(1e-8),
        max_iter: config.optimizer.max_iter.max(400),
        grad_eps: config.optimizer.grad_eps,
    };
    let nm_res = nelder_mead_minimize(&init, &step, neg_ll, &nm_cfg)?;
    let bfgs_res = bfgs_minimize(&nm_res.x, neg_ll, &config.optimizer).unwrap_or(nm_res.clone());

    let best_u = if bfgs_res.value <= nm_res.value {
        &bfgs_res.x
    } else {
        &nm_res.x
    };
    let total_iters = nm_res.iterations + bfgs_res.iterations;

    let (kappa, mu_xi, sigma_chi, sigma_xi, rho_chi_xi, sigma_obs) = unpack(best_u);
    let final_pass = run_schwartz_smith_kalman(
        &y, dt, kappa, mu_xi, sigma_chi, sigma_xi, rho_chi_xi, sigma_obs, true,
    )?;

    let k_params = if est_obs { 6.0 } else { 5.0 };
    let nf = (y.len() - 1) as f64;
    let aic = 2.0 * k_params - 2.0 * final_pass.log_likelihood;
    let bic = k_params * nf.ln() - 2.0 * final_pass.log_likelihood;

    let ss_bounds_5 = [
        (0.0, f64::INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
        (0.0, f64::INFINITY),
        (0.0, f64::INFINITY),
        (-1.0, 1.0),
    ];
    let ses = if est_obs && sigma_obs > 1e-8 {
        // Compute full 6x6 observed information matrix when sigma_obs is freely
        // estimated in the interior so parameter SEs account for measurement-noise
        // estimation uncertainty; fall back to 5x5 conditional Hessian if degenerate.
        let ss_bounds_6 = [
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
            (0.0, f64::INFINITY),
            (0.0, f64::INFINITY),
            (-1.0, 1.0),
            (0.0, f64::INFINITY),
        ];
        let ses6 = observed_hessian_std_errors(
            &[kappa, mu_xi, sigma_chi, sigma_xi, rho_chi_xi, sigma_obs],
            &ss_bounds_6,
            |th| {
                run_schwartz_smith_kalman(&y, dt, th[0], th[1], th[2], th[3], th[4], th[5], false)
                    .map(|p| p.log_likelihood)
                    .unwrap_or(f64::NEG_INFINITY)
            },
        );
        if ses6[..5].iter().all(|v| v.is_finite() && *v > 0.0) {
            ses6[..5].to_vec()
        } else {
            observed_hessian_std_errors(
                &[kappa, mu_xi, sigma_chi, sigma_xi, rho_chi_xi],
                &ss_bounds_5,
                |th| {
                    run_schwartz_smith_kalman(
                        &y, dt, th[0], th[1], th[2], th[3], th[4], sigma_obs, false,
                    )
                    .map(|p| p.log_likelihood)
                    .unwrap_or(f64::NEG_INFINITY)
                },
            )
        }
    } else {
        observed_hessian_std_errors(
            &[kappa, mu_xi, sigma_chi, sigma_xi, rho_chi_xi],
            &ss_bounds_5,
            |th| {
                run_schwartz_smith_kalman(
                    &y, dt, th[0], th[1], th[2], th[3], th[4], sigma_obs, false,
                )
                .map(|p| p.log_likelihood)
                .unwrap_or(f64::NEG_INFINITY)
            },
        )
    };

    Ok(SchwartzSmithEstimate {
        kappa,
        mu_xi,
        sigma_chi,
        sigma_xi,
        rho_chi_xi,
        sigma_obs,
        se_kappa: ses[0],
        se_mu_xi: ses[1],
        se_sigma_chi: ses[2],
        se_sigma_xi: ses[3],
        se_rho_chi_xi: ses[4],
        log_likelihood: final_pass.log_likelihood,
        aic,
        bic,
        filtered_chi: final_pass.filtered_chi,
        filtered_xi: final_pass.filtered_xi,
        standardized_innovations: final_pass.std_innovations,
        n_obs: y.len(),
        iterations: total_iters,
    })
}

/// Linear-interpolated quantile on a sorted slice for $q \in [0, 1]$.
fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Parallel Politis-Romano (1994) stationary block bootstrap for GBM parameters
/// $(\alpha, \sigma)$ using `std::thread::scope` and jumped `Xoshiro256StarStar` substreams.
pub fn stationary_block_bootstrap_gbm_parallel(
    prices: &[f64],
    dt_years: f64,
    replications: usize,
    expected_block_len: f64,
    seed: u64,
    n_threads: usize,
) -> Result<BootstrapSummary> {
    HotellingError::check_positive("dt_years", dt_years)?;
    HotellingError::check_positive("expected_block_len", expected_block_len)?;
    if prices.len() < 10 {
        return Err(HotellingError::InsufficientObservations {
            required: 10,
            actual: prices.len(),
        });
    }
    if replications < 10 {
        return Err(HotellingError::invalid_param(
            "replications",
            "must be >= 10",
        ));
    }

    let log_p = validate_positive_prices(prices)?;
    let n = log_p.len() - 1;
    let mut returns = Vec::with_capacity(n);
    for t in 1..log_p.len() {
        returns.push(log_p[t] - log_p[t - 1]);
    }

    let active_threads = if n_threads == 0 {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    } else {
        n_threads
    }
    .min(replications)
    .max(1);

    let p_new_block = (1.0 / expected_block_len).clamp(1e-6, 1.0);
    let mut alphas = vec![0.0_f64; replications];
    let mut sigmas = vec![0.0_f64; replications];
    let mut shard_a_stats = vec![WelfordStats::new(); active_threads];
    let mut shard_s_stats = vec![WelfordStats::new(); active_threads];

    let reps_per_thread = replications.div_ceil(active_threads);
    let mut base_rng = Xoshiro256StarStar::from_seed(seed);
    let mut rngs = Vec::with_capacity(active_threads);
    for _ in 0..active_threads {
        rngs.push(base_rng.clone());
        base_rng.jump();
    }

    let ret_slice = returns.as_slice();
    thread::scope(|scope| {
        let mut a_rem = alphas.as_mut_slice();
        let mut s_rem = sigmas.as_mut_slice();
        for ((mut rng, sa_out), ss_out) in rngs
            .into_iter()
            .zip(shard_a_stats.iter_mut())
            .zip(shard_s_stats.iter_mut())
        {
            if a_rem.is_empty() {
                break;
            }
            let take = reps_per_thread.min(a_rem.len());
            let (a_chunk, a_rest) = a_rem.split_at_mut(take);
            let (s_chunk, s_rest) = s_rem.split_at_mut(take);
            a_rem = a_rest;
            s_rem = s_rest;

            scope.spawn(move || {
                let mut a_w = WelfordStats::new();
                let mut s_w = WelfordStats::new();
                for (a_slot, s_slot) in a_chunk.iter_mut().zip(s_chunk.iter_mut()) {
                    let mut idx = rng.next_usize(n).unwrap_or(0);
                    let mut r_stats = WelfordStats::new();
                    for step in 0..n {
                        if step > 0 {
                            if rng.next_f64() < p_new_block {
                                idx = rng.next_usize(n).unwrap_or(0);
                            } else {
                                idx += 1;
                                if idx == n {
                                    idx = 0;
                                }
                            }
                        }
                        r_stats.push(ret_slice[idx]);
                    }
                    let r_bar = r_stats.mean().unwrap_or(0.0);
                    let s2 = r_stats.sample_variance().unwrap_or(0.0);
                    let sig = (s2 / dt_years).sqrt();
                    let alp = r_bar / dt_years + 0.5 * sig * sig;
                    *a_slot = alp;
                    *s_slot = sig;
                    a_w.push(alp);
                    s_w.push(sig);
                }
                *sa_out = a_w;
                *ss_out = s_w;
            });
        }
    });

    let mut alpha_stats = WelfordStats::new();
    let mut sigma_stats = WelfordStats::new();
    for (sa, ss) in shard_a_stats.iter().zip(shard_s_stats.iter()) {
        alpha_stats.merge(sa);
        sigma_stats.merge(ss);
    }

    alphas.sort_by(|a, b| a.total_cmp(b));
    sigmas.sort_by(|a, b| a.total_cmp(b));

    Ok(BootstrapSummary {
        param_names: vec![String::from("alpha"), String::from("sigma")],
        means: vec![alpha_stats.mean()?, sigma_stats.mean()?],
        std_errors: vec![
            alpha_stats.sample_variance()?.sqrt(),
            sigma_stats.sample_variance()?.sqrt(),
        ],
        ci_lower_95: vec![
            sorted_quantile(&alphas, 0.025),
            sorted_quantile(&sigmas, 0.025),
        ],
        ci_upper_95: vec![
            sorted_quantile(&alphas, 0.975),
            sorted_quantile(&sigmas, 0.975),
        ],
        replications,
        expected_block_len,
    })
}

/// Compute Politis-Romano (1994) stationary block bootstrap confidence intervals
/// for GBM parameters $(\alpha, \sigma)$ from monthly/daily commodity prices.
pub fn stationary_block_bootstrap_gbm(
    prices: &[f64],
    dt_years: f64,
    replications: usize,
    expected_block_len: f64,
    seed: u64,
) -> Result<BootstrapSummary> {
    stationary_block_bootstrap_gbm_parallel(
        prices,
        dt_years,
        replications,
        expected_block_len,
        seed,
        1,
    )
}

/// Parallel Politis-Romano (1994) stationary block bootstrap for 1-factor OU
/// parameters $(\kappa, \theta, \sigma)$ using flat reusable worker buffers.
pub fn stationary_block_bootstrap_ou_parallel(
    prices: &[f64],
    dt_years: f64,
    replications: usize,
    expected_block_len: f64,
    seed: u64,
    n_threads: usize,
) -> Result<BootstrapSummary> {
    HotellingError::check_positive("dt_years", dt_years)?;
    HotellingError::check_positive("expected_block_len", expected_block_len)?;
    if prices.len() < 12 {
        return Err(HotellingError::InsufficientObservations {
            required: 12,
            actual: prices.len(),
        });
    }
    if replications < 10 {
        return Err(HotellingError::invalid_param(
            "replications",
            "must be >= 10",
        ));
    }

    let y = validate_positive_prices(prices)?;
    let base_ou = estimate_ou_mle(prices, dt_years)?;
    let n = y.len() - 1;
    let nf = n as f64;
    let p_new_block = (1.0 / expected_block_len).clamp(1e-6, 1.0);

    let active_threads = if n_threads == 0 {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    } else {
        n_threads
    }
    .min(replications)
    .max(1);

    let mut kappas = vec![0.0_f64; replications];
    let mut thetas = vec![0.0_f64; replications];
    let mut sigmas = vec![0.0_f64; replications];
    let mut shard_k = vec![WelfordStats::new(); active_threads];
    let mut shard_th = vec![WelfordStats::new(); active_threads];
    let mut shard_s = vec![WelfordStats::new(); active_threads];

    let reps_per_thread = replications.div_ceil(active_threads);
    let mut base_rng = Xoshiro256StarStar::from_seed(seed);
    let mut rngs = Vec::with_capacity(active_threads);
    for _ in 0..active_threads {
        rngs.push(base_rng.clone());
        base_rng.jump();
    }

    let y_slice = y.as_slice();
    let base_phi = base_ou.phi_mle;
    thread::scope(|scope| {
        let mut k_rem = kappas.as_mut_slice();
        let mut th_rem = thetas.as_mut_slice();
        let mut s_rem = sigmas.as_mut_slice();
        for (((mut rng, sk_out), sth_out), ss_out) in rngs
            .into_iter()
            .zip(shard_k.iter_mut())
            .zip(shard_th.iter_mut())
            .zip(shard_s.iter_mut())
        {
            if k_rem.is_empty() {
                break;
            }
            let take = reps_per_thread.min(k_rem.len());
            let (k_chunk, k_rest) = k_rem.split_at_mut(take);
            let (th_chunk, th_rest) = th_rem.split_at_mut(take);
            let (s_chunk, s_rest) = s_rem.split_at_mut(take);
            k_rem = k_rest;
            th_rem = th_rest;
            s_rem = s_rest;

            scope.spawn(move || {
                // Flat reusable buffers (zero allocations across replications)
                let mut prev_buf = vec![0.0_f64; n];
                let mut curr_buf = vec![0.0_f64; n];
                let mut k_w = WelfordStats::new();
                let mut th_w = WelfordStats::new();
                let mut s_w = WelfordStats::new();

                for r in 0..k_chunk.len() {
                    let mut idx = rng.next_usize(n).unwrap_or(0);
                    let mut sum_prev = NeumaierSum::new();
                    let mut sum_curr = NeumaierSum::new();
                    for step in 0..n {
                        if step > 0 {
                            if rng.next_f64() < p_new_block {
                                idx = rng.next_usize(n).unwrap_or(0);
                            } else {
                                idx += 1;
                                if idx == n {
                                    idx = 0;
                                }
                            }
                        }
                        let yp = y_slice[idx];
                        let yc = y_slice[idx + 1];
                        prev_buf[step] = yp;
                        curr_buf[step] = yc;
                        sum_prev.add(yp);
                        sum_curr.add(yc);
                    }

                    let m_prev = sum_prev.total() / nf;
                    let m_curr = sum_curr.total() / nf;
                    let mut s_xx = NeumaierSum::new();
                    let mut s_xy = NeumaierSum::new();
                    for step in 0..n {
                        let dx = prev_buf[step] - m_prev;
                        let dy = curr_buf[step] - m_curr;
                        s_xx.add(dx * dx);
                        s_xy.add(dx * dy);
                    }
                    let denom = s_xx.total();
                    let phi = if denom > 1e-24 {
                        (s_xy.total() / denom).clamp(1e-6, 1.0 - 1e-6)
                    } else {
                        base_phi
                    };
                    let c_hat = m_curr - phi * m_prev;
                    let mut sse = NeumaierSum::new();
                    for step in 0..n {
                        let e = curr_buf[step] - c_hat - phi * prev_buf[step];
                        sse.add(e * e);
                    }
                    let sig_eps2 = (sse.total() / nf).max(1e-24);
                    let kap = -phi.ln() / dt_years;
                    let th = c_hat / (1.0 - phi);
                    let sig = (2.0 * kap * sig_eps2 / (1.0 - phi * phi)).sqrt();

                    k_chunk[r] = kap;
                    th_chunk[r] = th;
                    s_chunk[r] = sig;
                    k_w.push(kap);
                    th_w.push(th);
                    s_w.push(sig);
                }

                *sk_out = k_w;
                *sth_out = th_w;
                *ss_out = s_w;
            });
        }
    });

    let mut k_stats = WelfordStats::new();
    let mut th_stats = WelfordStats::new();
    let mut s_stats = WelfordStats::new();
    for ((sk, sth), ss) in shard_k.iter().zip(shard_th.iter()).zip(shard_s.iter()) {
        k_stats.merge(sk);
        th_stats.merge(sth);
        s_stats.merge(ss);
    }

    kappas.sort_by(|a, b| a.total_cmp(b));
    thetas.sort_by(|a, b| a.total_cmp(b));
    sigmas.sort_by(|a, b| a.total_cmp(b));

    Ok(BootstrapSummary {
        param_names: vec![
            String::from("kappa"),
            String::from("theta"),
            String::from("sigma"),
        ],
        means: vec![k_stats.mean()?, th_stats.mean()?, s_stats.mean()?],
        std_errors: vec![
            k_stats.sample_variance()?.sqrt(),
            th_stats.sample_variance()?.sqrt(),
            s_stats.sample_variance()?.sqrt(),
        ],
        ci_lower_95: vec![
            sorted_quantile(&kappas, 0.025),
            sorted_quantile(&thetas, 0.025),
            sorted_quantile(&sigmas, 0.025),
        ],
        ci_upper_95: vec![
            sorted_quantile(&kappas, 0.975),
            sorted_quantile(&thetas, 0.975),
            sorted_quantile(&sigmas, 0.975),
        ],
        replications,
        expected_block_len,
    })
}

/// Compute Politis-Romano (1994) stationary block bootstrap confidence intervals
/// for 1-factor Ornstein-Uhlenbeck parameters $(\kappa, \theta, \sigma)$ by
/// resampling transition pairs $(y_{t-1}, y_t)$ in circular geometric blocks.
pub fn stationary_block_bootstrap_ou(
    prices: &[f64],
    dt_years: f64,
    replications: usize,
    expected_block_len: f64,
    seed: u64,
) -> Result<BootstrapSummary> {
    stationary_block_bootstrap_ou_parallel(
        prices,
        dt_years,
        replications,
        expected_block_len,
        seed,
        1,
    )
}

/// Covariance / standard-error specification for linear econometric regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OlsCovarianceKind {
    /// Classical homoskedastic covariance $s^2 (X^\top X)^{-1}$ with exact DOF $n - k$.
    Classical,
    /// MacKinnon-White HC1 heteroskedasticity-robust sandwich $\frac{n}{n-k} (X^\top X)^{-1} \Omega_0 (X^\top X)^{-1}$.
    WhiteHc1,
    /// Newey-West (1987) Bartlett-kernel HAC sandwich (`max_lags == 0` selects plug-in $\lfloor 4(n/100)^{2/9}\rfloor$).
    NeweyWestHac {
        /// Maximum autocorrelation lag $L$ (`0` = automatic plug-in rule).
        max_lags: usize,
    },
    /// Cameron-Gelbach-Miller one-way cluster-robust sandwich with small-sample $\frac{G}{G-1}\frac{n-1}{n-k}$ correction.
    ClusterOneWay,
}

/// Full linear regression point estimation, sandwich/cluster inference, and
/// goodness-of-fit diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct OlsInferenceResult {
    /// Point estimates $\hat{\beta} \in \mathbb{R}^k$ computed via Householder QR.
    pub coefficients: Vec<f64>,
    /// Parameter standard errors under the requested covariance estimator.
    pub std_errors: Vec<f64>,
    /// Parameter $t$-statistics $t_j = \hat{\beta}_j / \operatorname{SE}(\hat{\beta}_j)$.
    pub t_stats: Vec<f64>,
    /// Two-sided Student-$t$ $p$-values with `df_inference` degrees of freedom.
    pub p_values: Vec<f64>,
    /// Lower 95% confidence interval bounds.
    pub ci_lower_95: Vec<f64>,
    /// Upper 95% confidence interval bounds.
    pub ci_upper_95: Vec<f64>,
    /// Parameter covariance matrix $\hat{V}(\hat{\beta}) \in \mathbb{R}^{k \times k}$.
    pub vcov: Matrix,
    /// Fitted residuals $\hat{u} = y - X \hat{\beta}$.
    pub residuals: Vec<f64>,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Degrees-of-freedom adjusted $\bar{R}^2$.
    pub adj_r_squared: f64,
    /// Unbiased residual variance $s^2 = \text{SSR} / (n - k)$.
    pub sigma2_hat: f64,
    /// Overall slope $F$-statistic (when $k \ge 2$ with leading intercept; `0.0` if $k == 1$).
    pub f_stat: f64,
    /// $p$-value of `f_stat` under $F(k - 1, \text{df\_inference})$.
    pub f_p_value: f64,
    /// Sample size $n$.
    pub n_obs: usize,
    /// Residual degrees of freedom $n - k$.
    pub df_resid: usize,
    /// Inference degrees of freedom ($n - k$, or $G - 1$ for cluster-robust SEs).
    pub df_inference: usize,
}

/// Estimate linear model $y = X \beta + u$ via Householder QR with exact
/// classical, White HC1, Newey-West HAC, or one-way cluster-robust standard errors.
pub fn estimate_ols_with_inference(
    x: &Matrix,
    y: &[f64],
    cov_kind: OlsCovarianceKind,
    clusters: Option<&[i64]>,
) -> Result<OlsInferenceResult> {
    let n = x.rows();
    let k = x.cols();
    if k == 0 || n != y.len() {
        return Err(HotellingError::InvalidDimension {
            expected: format!("X rows == y.len() ({}) and cols >= 1", y.len()),
            actual: format!("X={n}x{k}, y.len()={}", y.len()),
        });
    }
    if n <= k {
        return Err(HotellingError::InsufficientObservations {
            required: k + 1,
            actual: n,
        });
    }

    let beta = solve_qr_ols(x, y, 0.0)?;
    let xtx_inv = qr_xtx_inv(x)?;
    let fitted = x.matvec(&beta)?;

    let mut residuals = Vec::with_capacity(n);
    let mut ssr_acc = NeumaierSum::new();
    let mut y_mean_acc = NeumaierSum::new();
    for i in 0..n {
        let u = y[i] - fitted[i];
        residuals.push(u);
        ssr_acc.add(u * u);
        y_mean_acc.add(y[i]);
    }
    let ssr = ssr_acc.total().max(0.0);
    let df_resid = n - k;
    let nf = n as f64;
    let df_rf = df_resid as f64;
    let sigma2_hat = ssr / df_rf;

    let y_mean = y_mean_acc.total() / nf;
    let mut tss_acc = NeumaierSum::new();
    for &yi in y {
        let d = yi - y_mean;
        tss_acc.add(d * d);
    }
    let tss = tss_acc.total();
    let r_squared = if tss > 1e-30 {
        (1.0 - ssr / tss).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let adj_r_squared = if n > k && k >= 1 {
        1.0 - ((nf - 1.0) / df_rf) * (1.0 - r_squared)
    } else {
        r_squared
    };

    let x_slice = x.as_slice();
    let (vcov, df_inference) = match cov_kind {
        OlsCovarianceKind::Classical => {
            let mut v = Matrix::zeros(k, k);
            for i in 0..k {
                for j in 0..k {
                    v.set(i, j, sigma2_hat * xtx_inv.get(i, j)?)?;
                }
            }
            (v, df_resid)
        }
        OlsCovarianceKind::WhiteHc1 => {
            let scale = nf / df_rf;
            let mut meat = Matrix::zeros(k, k);
            let m_data = meat.as_mut_slice();
            for obs in 0..n {
                let u2 = residuals[obs] * residuals[obs];
                let row = &x_slice[obs * k..(obs + 1) * k];
                for a in 0..k {
                    let u2_xa = u2 * row[a];
                    for b in a..k {
                        m_data[a * k + b] += u2_xa * row[b];
                    }
                }
            }
            for a in 0..k {
                for b in (a + 1)..k {
                    m_data[b * k + a] = m_data[a * k + b];
                }
            }
            let tmp = xtx_inv.matmul(&meat)?;
            let mut v = tmp.matmul(&xtx_inv)?;
            for elem in v.as_mut_slice() {
                *elem *= scale;
            }
            (v, df_resid)
        }
        OlsCovarianceKind::NeweyWestHac { max_lags } => {
            let lags = if max_lags == 0 {
                ((4.0 * (nf / 100.0).powf(2.0 / 9.0)).floor() as usize)
                    .clamp(1, n.saturating_sub(2).max(1))
            } else {
                max_lags.min(n - 1)
            };
            let scale = nf / df_rf;
            let mut meat = Matrix::zeros(k, k);
            let m_data = meat.as_mut_slice();
            for obs in 0..n {
                let u2 = residuals[obs] * residuals[obs];
                let row = &x_slice[obs * k..(obs + 1) * k];
                for a in 0..k {
                    let u2_xa = u2 * row[a];
                    for b in 0..k {
                        m_data[a * k + b] += u2_xa * row[b];
                    }
                }
            }
            for l in 1..=lags {
                let w = 1.0 - (l as f64) / ((lags + 1) as f64);
                for t in l..n {
                    let prod_u = w * residuals[t] * residuals[t - l];
                    let rt = &x_slice[t * k..(t + 1) * k];
                    let rl = &x_slice[(t - l) * k..(t - l + 1) * k];
                    for a in 0..k {
                        let p_rta = prod_u * rt[a];
                        let p_rla = prod_u * rl[a];
                        for b in 0..k {
                            m_data[a * k + b] += p_rta * rl[b] + p_rla * rt[b];
                        }
                    }
                }
            }
            let tmp = xtx_inv.matmul(&meat)?;
            let mut v = tmp.matmul(&xtx_inv)?;
            for elem in v.as_mut_slice() {
                *elem *= scale;
            }
            (v, df_resid)
        }
        OlsCovarianceKind::ClusterOneWay => {
            let cl = clusters.ok_or_else(|| {
                HotellingError::invalid_param(
                    "clusters",
                    "ClusterOneWay covariance requires a cluster ID slice",
                )
            })?;
            if cl.len() != n {
                return Err(HotellingError::InvalidDimension {
                    expected: format!("cluster slice length {n}"),
                    actual: format!("length {}", cl.len()),
                });
            }
            let mut group_scores: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
            for obs in 0..n {
                let entry = group_scores.entry(cl[obs]).or_insert_with(|| vec![0.0; k]);
                let u = residuals[obs];
                let row = &x_slice[obs * k..(obs + 1) * k];
                for j in 0..k {
                    entry[j] += u * row[j];
                }
            }
            let g = group_scores.len();
            if g < 2 {
                return Err(HotellingError::invalid_param(
                    "clusters",
                    format!("ClusterOneWay requires at least 2 distinct clusters, got {g}"),
                ));
            }
            let gf = g as f64;
            let scale = (gf / (gf - 1.0)) * ((nf - 1.0) / df_rf);
            let mut meat = Matrix::zeros(k, k);
            let m_data = meat.as_mut_slice();
            for sg in group_scores.values() {
                for a in 0..k {
                    let sga = sg[a];
                    for b in a..k {
                        m_data[a * k + b] += sga * sg[b];
                    }
                }
            }
            for a in 0..k {
                for b in (a + 1)..k {
                    m_data[b * k + a] = m_data[a * k + b];
                }
            }
            let tmp = xtx_inv.matmul(&meat)?;
            let mut v = tmp.matmul(&xtx_inv)?;
            for elem in v.as_mut_slice() {
                *elem *= scale;
            }
            (v, g - 1)
        }
    };

    let df_inf_f = df_inference as f64;
    let t_crit = student_t_inv_cdf(0.975, df_inf_f)?;

    let mut std_errors = Vec::with_capacity(k);
    let mut t_stats = Vec::with_capacity(k);
    let mut p_values = Vec::with_capacity(k);
    let mut ci_lower_95 = Vec::with_capacity(k);
    let mut ci_upper_95 = Vec::with_capacity(k);

    for (j, &beta_j) in beta.iter().enumerate().take(k) {
        let var_j = vcov.get(j, j)?.max(0.0);
        let se_j = var_j.sqrt();
        let t_j = if se_j > 1e-30 {
            beta_j / se_j
        } else if beta_j == 0.0 {
            0.0
        } else {
            f64::INFINITY * beta_j.signum()
        };
        let p_j = if t_j.is_finite() {
            (2.0 * (1.0 - student_t_cdf(t_j.abs(), df_inf_f)?)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        std_errors.push(se_j);
        t_stats.push(t_j);
        p_values.push(p_j);
        ci_lower_95.push(beta_j - t_crit * se_j);
        ci_upper_95.push(beta_j + t_crit * se_j);
    }

    // Joint Wald / F-statistic on slope coefficients beta[1..k] == 0 when k >= 2
    let (f_stat, f_p_value) = if k >= 2 {
        let q = k - 1;
        let mut v_sub = Matrix::zeros(q, q);
        let mut b_sub = Vec::with_capacity(q);
        for a in 0..q {
            b_sub.push(beta[a + 1]);
            for b in 0..q {
                v_sub.set(a, b, vcov.get(a + 1, b + 1)?)?;
            }
        }
        match invert_matrix(&v_sub) {
            Ok(v_sub_inv) => {
                let vb = v_sub_inv.matvec(&b_sub)?;
                let wald: f64 = b_sub.iter().zip(vb.iter()).map(|(&u, &w)| u * w).sum();
                let f_val = (wald / (q as f64)).max(0.0);
                let fp = (1.0 - f_cdf(f_val, q as f64, df_inf_f)?).clamp(0.0, 1.0);
                (f_val, fp)
            }
            Err(_) => (0.0, 1.0),
        }
    } else {
        (0.0, 1.0)
    };

    Ok(OlsInferenceResult {
        coefficients: beta,
        std_errors,
        t_stats,
        p_values,
        ci_lower_95,
        ci_upper_95,
        vcov,
        residuals,
        r_squared,
        adj_r_squared,
        sigma2_hat,
        f_stat,
        f_p_value,
        n_obs: n,
        df_resid,
        df_inference,
    })
}

/// Econometric test of Hotelling log-price drift vs. Ornstein-Uhlenbeck mean reversion
/// ($\Delta \ln P_t = c + \beta \ln P_{t-1} + \varepsilon_t$) across classical, HC1,
/// Newey-West HAC, and optional cluster-robust standard errors.
#[derive(Debug, Clone, PartialEq)]
pub struct MeanReversionTestResult {
    /// Intercept estimate $\hat{c}$.
    pub intercept: f64,
    /// Mean-reversion slope $\hat{\beta}$ ($\beta < 0$ indicates mean reversion; $\beta = 0$ pure Hotelling/GBM drift).
    pub slope_beta: f64,
    /// Classical OLS standard error on $\hat{\beta}$.
    pub se_classical: f64,
    /// White HC1 robust standard error on $\hat{\beta}$.
    pub se_hc1: f64,
    /// Newey-West HAC standard error on $\hat{\beta}$.
    pub se_newey_west: f64,
    /// Optional cluster-robust standard error on $\hat{\beta}$ (e.g. clustered by year/decade).
    pub se_cluster: Option<f64>,
    /// Newey-West HAC $t$-statistic for $H_0: \beta = 0$.
    pub t_stat_hac: f64,
    /// Two-sided HAC $p$-value (note: under exact unit-root null, Dickey-Fuller 5% critical value is approx -2.86).
    pub p_value_hac: f64,
    /// Regression $R^2$.
    pub r_squared: f64,
    /// Number of return observations $n$.
    pub n_returns: usize,
}

/// Run the commodity mean-reversion vs. Hotelling-drift regression test
/// $\Delta \ln P_t = c + \beta \ln P_{t-1} + \varepsilon_t$ with analytic, HC1,
/// Newey-West HAC, and optional cluster-robust standard errors.
pub fn test_hotelling_mean_reversion(
    prices: &[f64],
    hac_lags: usize,
    clusters: Option<&[i64]>,
) -> Result<MeanReversionTestResult> {
    if prices.len() < 10 {
        return Err(HotellingError::InsufficientObservations {
            required: 10,
            actual: prices.len(),
        });
    }
    let log_p = validate_positive_prices(prices)?;
    let n = log_p.len() - 1;
    let mut x_data = Vec::with_capacity(2 * n);
    let mut dy = Vec::with_capacity(n);
    for t in 1..log_p.len() {
        x_data.push(1.0);
        x_data.push(log_p[t - 1]);
        dy.push(log_p[t] - log_p[t - 1]);
    }
    let x = Matrix::from_vec(n, 2, x_data)?;

    let res_cl = estimate_ols_with_inference(&x, &dy, OlsCovarianceKind::Classical, None)?;
    let res_hc1 = estimate_ols_with_inference(&x, &dy, OlsCovarianceKind::WhiteHc1, None)?;
    let res_hac = estimate_ols_with_inference(
        &x,
        &dy,
        OlsCovarianceKind::NeweyWestHac { max_lags: hac_lags },
        None,
    )?;
    let se_cluster = match clusters {
        Some(cl) => {
            let cl_slice = if cl.len() == prices.len() {
                &cl[1..]
            } else {
                cl
            };
            Some(
                estimate_ols_with_inference(
                    &x,
                    &dy,
                    OlsCovarianceKind::ClusterOneWay,
                    Some(cl_slice),
                )?
                .std_errors[1],
            )
        }
        None => None,
    };

    Ok(MeanReversionTestResult {
        intercept: res_hac.coefficients[0],
        slope_beta: res_hac.coefficients[1],
        se_classical: res_cl.std_errors[1],
        se_hc1: res_hc1.std_errors[1],
        se_newey_west: res_hac.std_errors[1],
        se_cluster,
        t_stat_hac: res_hac.t_stats[1],
        p_value_hac: res_hac.p_values[1],
        r_squared: res_hac.r_squared,
        n_returns: n,
    })
}

/// Residual and innovation diagnostic statistics (normality and serial correlation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeriesDiagnostics {
    /// Sample mean.
    pub mean: f64,
    /// Unbiased sample standard deviation (DOF $n - 1$).
    pub std_dev: f64,
    /// Sample skewness.
    pub skewness: f64,
    /// Sample excess kurtosis ($\text{Kurt} - 3$).
    pub excess_kurtosis: f64,
    /// Jarque-Bera normality statistic $\frac{n}{6}(S^2 + K_{\text{exc}}^2 / 4)$.
    pub jarque_bera_stat: f64,
    /// Asymptotic $\chi^2(2)$ $p$-value for Jarque-Bera.
    pub jarque_bera_p_value: f64,
    /// Ljung-Box portmanteau statistic $Q(m)$ up to `lags`.
    pub ljung_box_q: f64,
    /// Asymptotic $\chi^2(m)$ $p$-value for Ljung-Box.
    pub ljung_box_p_value: f64,
    /// Number of autocorrelation lags $m$ tested in Ljung-Box.
    pub lags: usize,
    /// Durbin-Watson first-order serial correlation statistic.
    pub durbin_watson: f64,
}

/// Compute Jarque-Bera normality, Ljung-Box $Q(m)$ portmanteau autocorrelation,
/// and Durbin-Watson diagnostics on an empirical residual or innovation series.
pub fn compute_series_diagnostics(series: &[f64], lags: usize) -> Result<SeriesDiagnostics> {
    let n = series.len();
    if n < 8 {
        return Err(HotellingError::InsufficientObservations {
            required: 8,
            actual: n,
        });
    }
    if lags == 0 || lags >= n - 1 {
        return Err(HotellingError::invalid_param(
            "lags",
            format!("must lie in 1..{}, got {lags}", n - 1),
        ));
    }

    let mut w = WelfordStats::new();
    for &v in series {
        HotellingError::check_finite("series", v)?;
        w.push(v);
    }
    let mean = w.mean()?;
    let std_dev = w.sample_variance()?.sqrt();
    let mle_var = w.mle_variance()?;
    if mle_var <= 1e-30 {
        return Err(HotellingError::DomainError {
            message: String::from("zero variance in compute_series_diagnostics"),
        });
    }

    let nf = n as f64;
    let mut m3_acc = NeumaierSum::new();
    let mut m4_acc = NeumaierSum::new();
    let mut s_e2 = NeumaierSum::new();
    let mut dw_num = NeumaierSum::new();

    for (t, &v) in series.iter().enumerate() {
        let d = v - mean;
        let d2 = d * d;
        m3_acc.add(d2 * d);
        m4_acc.add(d2 * d2);
        s_e2.add(v * v);
        if t > 0 {
            let diff = v - series[t - 1];
            dw_num.add(diff * diff);
        }
    }

    let m3 = m3_acc.total() / nf;
    let m4 = m4_acc.total() / nf;
    let skewness = m3 / mle_var.powf(1.5);
    let excess_kurtosis = m4 / (mle_var * mle_var) - 3.0;

    let jarque_bera_stat =
        (nf / 6.0) * (skewness * skewness + 0.25 * excess_kurtosis * excess_kurtosis);
    let jarque_bera_p_value = (1.0 - chi2_cdf(jarque_bera_stat, 2.0)?).clamp(0.0, 1.0);

    let denom_ac = nf * mle_var;
    let centered: Vec<f64> = series.iter().map(|&v| v - mean).collect();
    let mut q_sum = NeumaierSum::new();
    for l in 1..=lags {
        let rho_l = dot_unrolled4(&centered[l..n], &centered[..n - l]) / denom_ac;
        q_sum.add((rho_l * rho_l) / ((n - l) as f64));
    }
    let ljung_box_q = nf * (nf + 2.0) * q_sum.total();
    let ljung_box_p_value = (1.0 - chi2_cdf(ljung_box_q, lags as f64)?).clamp(0.0, 1.0);

    let raw_ss = s_e2.total();
    let durbin_watson = if raw_ss > 1e-30 {
        dw_num.total() / raw_ss
    } else {
        2.0
    };

    Ok(SeriesDiagnostics {
        mean,
        std_dev,
        skewness,
        excess_kurtosis,
        jarque_bera_stat,
        jarque_bera_p_value,
        ljung_box_q,
        ljung_box_p_value,
        lags,
        durbin_watson,
    })
}

/// Likelihood-ratio test comparing nested stochastic price specifications
/// (e.g., GBM vs. 1-factor OU, or 1-factor OU vs. 2-factor Schwartz-Smith).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LikelihoodRatioTest {
    /// Restricted log-likelihood $\ell_R$.
    pub ll_restricted: f64,
    /// Unrestricted log-likelihood $\ell_U$.
    pub ll_unrestricted: f64,
    /// Likelihood-ratio statistic $\text{LR} = \max(0, 2(\ell_U - \ell_R))$.
    pub lr_stat: f64,
    /// Parameter degrees-of-freedom difference $df = k_U - k_R$.
    pub df: usize,
    /// Asymptotic $\chi^2(df)$ $p$-value.
    pub p_value: f64,
}

/// Compute a nested Likelihood-Ratio test and asymptotic $\chi^2(df)$ $p$-value.
///
/// # Econometric Note (Boundary & Diffuse-Initialization Caveats)
/// When comparing the 2-factor Schwartz-Smith state-space model against the nested
/// 1-factor OU conditional MLE:
/// 1. The partially-diffuse Kalman filter on $\xi_0$ yields a restricted/marginal
///    (REML) log-likelihood that differs from the conditional OU MLE by a diffuse-prior
///    log-determinant term $-\frac{1}{2}\ln\bigl(1 + n \frac{1-\phi}{1+\phi}\bigr)$
///    as $\sigma_\xi \to 0$.
/// 2. Testing $\sigma_\xi = 0$ places the null on the boundary of the parameter space
///    with $\rho_{\chi\xi}$ unidentified under $H_0$ (Davies 1987); the reported
///    $\chi^2(df)$ $p$-value serves as a conservative upper-bound reference.
pub fn likelihood_ratio_test(
    ll_restricted: f64,
    ll_unrestricted: f64,
    df: usize,
) -> Result<LikelihoodRatioTest> {
    HotellingError::check_finite("ll_restricted", ll_restricted)?;
    HotellingError::check_finite("ll_unrestricted", ll_unrestricted)?;
    if df == 0 {
        return Err(HotellingError::invalid_param("df", "must be >= 1"));
    }
    let lr_stat = (2.0 * (ll_unrestricted - ll_restricted)).max(0.0);
    let p_value = (1.0 - chi2_cdf(lr_stat, df as f64)?).clamp(0.0, 1.0);
    Ok(LikelihoodRatioTest {
        ll_restricted,
        ll_unrestricted,
        lr_stat,
        df,
        p_value,
    })
}

/// Two-regime randomization / permutation test result comparing commodity return
/// distributions across structural market regimes (e.g. pre- vs. post-OPEC shock).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PermutationTestResult {
    /// Sample mean of regime A.
    pub mean_a: f64,
    /// Sample mean of regime B.
    pub mean_b: f64,
    /// Observed difference $\bar{x}_B - \bar{x}_A$.
    pub observed_diff: f64,
    /// Permutation standard error under the exchangeability null.
    pub permutation_se: f64,
    /// Exact unbiased two-sided permutation $p$-value $(1 + \#\{|\Delta_b| \ge |\Delta_{\text{obs}}|\}) / (B + 1)$.
    pub p_value_permutation: f64,
    /// Welch two-sample unequal-variance $t$-statistic.
    pub welch_t_stat: f64,
    /// Welch-Satterthwaite parametric two-sided $p$-value.
    pub p_value_welch: f64,
    /// Number of Monte Carlo permutations $B$.
    pub n_permutations: usize,
}

/// Parallel two-sample Monte Carlo permutation test (paired with Welch-Satterthwaite
/// $t$-inference) using `std::thread::scope` and jumped `Xoshiro256StarStar` substreams.
pub fn permutation_test_regime_shift_parallel(
    regime_a: &[f64],
    regime_b: &[f64],
    n_permutations: usize,
    seed: u64,
    n_threads: usize,
) -> Result<PermutationTestResult> {
    if regime_a.len() < 3 || regime_b.len() < 3 {
        return Err(HotellingError::InsufficientObservations {
            required: 3,
            actual: regime_a.len().min(regime_b.len()),
        });
    }
    if n_permutations < 50 {
        return Err(HotellingError::invalid_param(
            "n_permutations",
            "must be >= 50",
        ));
    }

    let mut wa = WelfordStats::new();
    let mut wb = WelfordStats::new();
    let mut pooled = Vec::with_capacity(regime_a.len() + regime_b.len());

    for &v in regime_a {
        HotellingError::check_finite("regime_a", v)?;
        wa.push(v);
        pooled.push(v);
    }
    for &v in regime_b {
        HotellingError::check_finite("regime_b", v)?;
        wb.push(v);
        pooled.push(v);
    }

    let na = regime_a.len();
    let nb = regime_b.len();
    let naf = na as f64;
    let nbf = nb as f64;

    let mean_a = wa.mean()?;
    let mean_b = wb.mean()?;
    let observed_diff = mean_b - mean_a;

    let va_n = wa.sample_variance()? / naf;
    let vb_n = wb.sample_variance()? / nbf;
    let welch_se = (va_n + vb_n).sqrt();
    let (welch_t_stat, p_value_welch) = if welch_se > 1e-30 {
        let t_val = observed_diff / welch_se;
        let df_num = (va_n + vb_n) * (va_n + vb_n);
        let df_den = (va_n * va_n) / (naf - 1.0) + (vb_n * vb_n) / (nbf - 1.0);
        let welch_df = (df_num / df_den.max(1e-30)).max(1.0);
        let pv = (2.0 * (1.0 - student_t_cdf(t_val.abs(), welch_df)?)).clamp(0.0, 1.0);
        (t_val, pv)
    } else {
        (0.0, 1.0)
    };

    let active_threads = if n_threads == 0 {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    } else {
        n_threads
    }
    .min(n_permutations)
    .max(1);

    let abs_obs = observed_diff.abs() - 1e-15 * (1.0 + observed_diff.abs());
    let perms_per_thread = n_permutations.div_ceil(active_threads);
    let mut base_rng = Xoshiro256StarStar::from_seed(seed);
    let mut rngs = Vec::with_capacity(active_threads);
    for _ in 0..active_threads {
        rngs.push(base_rng.clone());
        base_rng.jump();
    }

    let mut shard_stats = vec![WelfordStats::new(); active_threads];
    let mut shard_extreme = vec![0usize; active_threads];
    let base_pooled = pooled.as_slice();

    thread::scope(|scope| {
        let mut rem = n_permutations;
        for ((mut rng, out_stat), out_ext) in rngs
            .into_iter()
            .zip(shard_stats.iter_mut())
            .zip(shard_extreme.iter_mut())
        {
            if rem == 0 {
                break;
            }
            let local_perms = perms_per_thread.min(rem);
            rem -= local_perms;

            scope.spawn(move || {
                let mut local_pool = base_pooled.to_vec();
                let mut w_local = WelfordStats::new();
                let mut ext_local = 0usize;
                for _ in 0..local_perms {
                    if rng.shuffle(&mut local_pool).is_err() {
                        break;
                    }
                    let mut sum_a = NeumaierSum::new();
                    for &v in &local_pool[..na] {
                        sum_a.add(v);
                    }
                    let mut sum_b = NeumaierSum::new();
                    for &v in &local_pool[na..] {
                        sum_b.add(v);
                    }
                    let diff_b = (sum_b.total() / nbf) - (sum_a.total() / naf);
                    w_local.push(diff_b);
                    if diff_b.abs() >= abs_obs {
                        ext_local += 1;
                    }
                }
                *out_stat = w_local;
                *out_ext = ext_local;
            });
        }
    });

    let mut perm_stats = WelfordStats::new();
    let mut extreme_count = 0usize;
    for (st, &ex) in shard_stats.iter().zip(shard_extreme.iter()) {
        perm_stats.merge(st);
        extreme_count += ex;
    }

    let p_value_permutation = ((1 + extreme_count) as f64) / ((n_permutations + 1) as f64);
    let permutation_se = perm_stats.sample_variance()?.sqrt();

    Ok(PermutationTestResult {
        mean_a,
        mean_b,
        observed_diff,
        permutation_se,
        p_value_permutation,
        welch_t_stat,
        p_value_welch,
        n_permutations,
    })
}

/// Run an exact two-sample Monte Carlo permutation test (paired with Welch-Satterthwaite
/// $t$-inference) for a structural shift between two commodity return regimes.
pub fn permutation_test_regime_shift(
    regime_a: &[f64],
    regime_b: &[f64],
    n_permutations: usize,
    seed: u64,
) -> Result<PermutationTestResult> {
    permutation_test_regime_shift_parallel(regime_a, regime_b, n_permutations, seed, 1)
}
