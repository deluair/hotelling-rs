//! Crank-Nicolson free-boundary PDE solvers (Brennan-Schwartz direct LCP, PSOR,
//! coupled 3-regime hysteresis PDE) and Chebyshev moving-boundary steady-state
//! PDE solver for exact $10^{-9}$ trigger parity.

use crate::error::{HotellingError, Result};
use crate::linalg::{
    dot_unrolled4, solve_lu_into, solve_tridiagonal_psor, BrennanSchwartzFactor,
    ExerciseRegionSide, LuWorkspace, Matrix, PsorConfig, TridiagonalMatrix,
};
use crate::numerics::{brent_root, ChebyshevBasis, ChebyshevNodeKind, QuadratureRule};
use crate::real_options::{fundamental_quadratic_roots, HysteresisParams};

/// One-factor stochastic price process in log-price $x = \ln P$ for PDE valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PdeProcess {
    /// Risk-adjusted geometric Brownian motion $dP = (\rho - \delta) P\,dt + \sigma P\,dW$.
    Gbm {
        /// Discount rate $\rho > 0$.
        rho: f64,
        /// Convenience yield $\delta > 0$.
        delta: f64,
        /// Price volatility $\sigma > 0$.
        sigma: f64,
    },
    /// Risk-neutral Schwartz (1997) 1-factor mean-reverting Ornstein-Uhlenbeck process
    /// $dx = \bigl[\kappa(\bar{\theta}^{\mathbb{Q}} - x) - \frac{1}{2}\sigma^2\bigr]\,dt + \sigma\,dW^{\mathbb{Q}}$.
    SchwartzOu {
        /// Risk-free / discount rate $\rho > 0$.
        rho: f64,
        /// Mean-reversion speed $\kappa > 0$.
        kappa: f64,
        /// Risk-neutral long-run mean log-price $\bar{\theta}^{\mathbb{Q}}$.
        theta_rn: f64,
        /// Diffusion volatility $\sigma > 0$.
        sigma: f64,
    },
}

impl PdeProcess {
    /// Validate underlying process parameters.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Gbm { rho, delta, sigma } => {
                HotellingError::check_positive("process.rho", rho)?;
                HotellingError::check_positive("process.delta", delta)?;
                HotellingError::check_positive("process.sigma", sigma)?;
            }
            Self::SchwartzOu {
                rho,
                kappa,
                theta_rn,
                sigma,
            } => {
                HotellingError::check_positive("process.rho", rho)?;
                HotellingError::check_positive("process.kappa", kappa)?;
                HotellingError::check_finite("process.theta_rn", theta_rn)?;
                HotellingError::check_positive("process.sigma", sigma)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn rho(&self) -> f64 {
        match *self {
            Self::Gbm { rho, .. } | Self::SchwartzOu { rho, .. } => rho,
        }
    }

    #[inline]
    fn sigma(&self) -> f64 {
        match *self {
            Self::Gbm { sigma, .. } | Self::SchwartzOu { sigma, .. } => sigma,
        }
    }

    #[inline]
    fn drift_x(&self, x: f64) -> f64 {
        match *self {
            Self::Gbm { rho, delta, sigma } => rho - delta - 0.5 * sigma * sigma,
            Self::SchwartzOu {
                kappa,
                theta_rn,
                sigma,
                ..
            } => kappa * (theta_rn - x) - 0.5 * sigma * sigma,
        }
    }

    /// Exact perpetual operating project present value $V_{\text{act}}(x)$ earning
    /// continuous flow $e^{X_s} - C$ under this risk-neutral process.
    fn perpetual_active_value(&self, x: f64, operating_cost: f64, quad: &QuadratureRule) -> f64 {
        match *self {
            Self::Gbm { rho, delta, .. } => x.exp() / delta - operating_cost / rho,
            Self::SchwartzOu {
                rho,
                kappa,
                theta_rn,
                sigma,
            } => {
                // Substitute u = w^4 in (0, 1] (du = 4 w^3 dw, s = -(4 ln w)/rho)
                // to eliminate the u^(kappa/rho - 1) endpoint singularity at u = 0,
                // yielding < 1e-14 Gauss-Legendre accuracy for all kappa, rho > 0.
                let s2_over_2k = (sigma * sigma) / (2.0 * kappa);
                let rev_pv = 4.0
                    * quad
                        .integrate_on(0.0, 1.0, |w| {
                            if w <= 1e-75 {
                                return 0.0;
                            }
                            let s = -4.0 * w.ln() / rho;
                            let ek = (-kappa * s).exp();
                            let one_m_ek = 1.0 - ek;
                            let log_ef = ek * x + one_m_ek * theta_rn - s2_over_2k * one_m_ek
                                + 0.5 * s2_over_2k * (1.0 - ek * ek);
                            (w * w * w) * log_ef.exp()
                        })
                        .unwrap_or(0.0)
                    / rho;
                rev_pv - operating_cost / rho
            }
        }
    }

    /// Exact spatial derivative $d V_{\text{act}} / dx$ at log-price $x$.
    fn perpetual_active_value_dx(&self, x: f64, quad: &QuadratureRule) -> f64 {
        match *self {
            Self::Gbm { delta, .. } => x.exp() / delta,
            Self::SchwartzOu {
                rho,
                kappa,
                theta_rn,
                sigma,
            } => {
                let s2_over_2k = (sigma * sigma) / (2.0 * kappa);
                4.0 * quad
                    .integrate_on(0.0, 1.0, |w| {
                        if w <= 1e-75 {
                            return 0.0;
                        }
                        let s = -4.0 * w.ln() / rho;
                        let ek = (-kappa * s).exp();
                        let one_m_ek = 1.0 - ek;
                        let log_ef = ek * x + one_m_ek * theta_rn - s2_over_2k * one_m_ek
                            + 0.5 * s2_over_2k * (1.0 - ek * ek);
                        (w * w * w) * ek * log_ef.exp()
                    })
                    .unwrap_or(0.0)
                    / rho
            }
        }
    }
}

/// Linear complementarity problem (LCP) solver applied at each Crank-Nicolson step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LcpMethod {
    /// Exact $O(N_x)$ Brennan-Schwartz (1977) direct tridiagonal elimination for
    /// single-connected exercise regions.
    BrennanSchwartz,
    /// Projected Successive Over-Relaxation (PSOR) for general obstacles.
    Psor(PsorConfig),
}

/// Single-option real-options payoff specification on the PDE grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PdeOptionSpec {
    /// Option to invest irreversibly at cost $I$ into a perpetual project earning $P - C$.
    PerpetualFlowEntry {
        /// Active operating flow cost $C \ge 0$.
        operating_cost: f64,
        /// Lump-sum investment cost $I > 0$.
        investment_cost: f64,
    },
    /// Option to permanently abandon an active perpetual project (flow $P - C$) at exit cost $E$.
    PerpetualFlowAbandon {
        /// Active operating flow cost $C > 0$.
        operating_cost: f64,
        /// Lump-sum exit cost $E$ (negative for salvage).
        exit_cost: f64,
    },
    /// American-style call option on spot price $\max(P - K, 0)$ (validation benchmark).
    AmericanSpotCall {
        /// Exercise strike $K > 0$.
        strike: f64,
    },
}

impl PdeOptionSpec {
    /// Validate option payoff parameters.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::PerpetualFlowEntry {
                operating_cost,
                investment_cost,
            } => {
                HotellingError::check_non_negative("operating_cost", operating_cost)?;
                HotellingError::check_positive("investment_cost", investment_cost)?;
            }
            Self::PerpetualFlowAbandon {
                operating_cost,
                exit_cost,
            } => {
                HotellingError::check_positive("operating_cost", operating_cost)?;
                HotellingError::check_finite("exit_cost", exit_cost)?;
            }
            Self::AmericanSpotCall { strike } => {
                HotellingError::check_positive("strike", strike)?;
            }
        }
        Ok(())
    }
}

/// Grid and time-stepping configuration for Crank-Nicolson free-boundary PDEs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PdeGridConfig {
    /// Lower log-price boundary $x_{\min} = \ln P_{\min}$.
    pub x_min: f64,
    /// Upper log-price boundary $x_{\max} = \ln P_{\max}$.
    pub x_max: f64,
    /// Number of spatial intervals $N_x$ (benchmark spec: 200).
    pub n_x: usize,
    /// Option maturity horizon $T > 0$ in years.
    pub horizon: f64,
    /// Number of time steps $N_\tau$ (benchmark spec: 1000).
    pub n_tau: usize,
    /// Time-stepping weight $\theta \in [0.5, 1.0]$ (`0.5` = Crank-Nicolson, `1.0` = implicit Euler).
    pub theta: f64,
    /// Number of initial Rannacher fully-implicit half-steps to damp payoff kink oscillations.
    pub rannacher_steps: usize,
    /// LCP solver at each time step.
    pub lcp_method: LcpMethod,
}

impl Default for PdeGridConfig {
    fn default() -> Self {
        Self {
            x_min: -3.0,
            x_max: 6.0,
            n_x: 200,
            horizon: 50.0,
            n_tau: 1_000,
            theta: 0.5,
            rannacher_steps: 4,
            lcp_method: LcpMethod::BrennanSchwartz,
        }
    }
}

impl PdeGridConfig {
    /// Validate PDE grid and time-stepping configuration.
    pub fn validate(&self) -> Result<()> {
        HotellingError::check_finite("x_min", self.x_min)?;
        HotellingError::check_finite("x_max", self.x_max)?;
        if self.x_max <= self.x_min {
            return Err(HotellingError::invalid_param(
                "x_max",
                "must strictly exceed x_min",
            ));
        }
        if self.n_x < 10 {
            return Err(HotellingError::invalid_param("n_x", "must be >= 10"));
        }
        HotellingError::check_positive("horizon", self.horizon)?;
        if self.n_tau < 2 {
            return Err(HotellingError::invalid_param("n_tau", "must be >= 2"));
        }
        if !self.theta.is_finite() || !(0.5..=1.0).contains(&self.theta) {
            return Err(HotellingError::invalid_param(
                "theta",
                format!("must lie in [0.5, 1.0], got {}", self.theta),
            ));
        }
        Ok(())
    }
}

/// Output of a Crank-Nicolson free-boundary PDE solve.
#[derive(Debug, Clone, PartialEq)]
pub struct PdeSolution {
    /// Spatial log-price nodes $x_0, \dots, x_{N_x}$.
    pub x_grid: Vec<f64>,
    /// Physical price nodes $P_i = e^{x_i}$.
    pub price_grid: Vec<f64>,
    /// Option value vector $V(x_i, T)$ at maturity-to-go $T$.
    pub values: Vec<f64>,
    /// Immediate exercise obstacle $g(x_i)$.
    pub payoff: Vec<f64>,
    /// Sub-grid interpolated free-boundary trigger price $P^*(T)$ at $\tau = T$.
    pub free_boundary_price: f64,
    /// Time evolution of the free boundary $P^*(\tau_n)$ across steps.
    pub free_boundary_path: Vec<f64>,
    /// Time-to-maturity coordinates $\tau_n$ corresponding to `free_boundary_path`.
    pub boundary_times: Vec<f64>,
    /// Maximum LCP complementarity residual observed across all time steps.
    pub max_lcp_residual: f64,
    /// Maximum spatial mesh Peclet number $\max_i |\mu_x(x_i)| \Delta x / \sigma^2$.
    pub peclet_max: f64,
    /// Count of spatial nodes stabilized via upwind/exponential fitting.
    pub upwind_nodes: usize,
}

/// Configuration for spectral Chebyshev moving-boundary steady-state PDE solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteadyStatePdeConfig {
    /// Far-field truncation boundary in log-price ($x_{\min}$ for entry, $x_{\max}$ for abandonment).
    pub far_field_x: f64,
    /// Number of Chebyshev-Lobatto collocation nodes $N \ge 8$.
    pub n_nodes: usize,
    /// Newton residual tolerance (target $< 10^{-12}$ for $< 10^{-9}$ trigger parity).
    pub tol: f64,
    /// Maximum Newton iterations.
    pub max_iter: usize,
}

impl Default for SteadyStatePdeConfig {
    fn default() -> Self {
        Self {
            far_field_x: -6.0,
            n_nodes: 32,
            tol: 1e-12,
            max_iter: 100,
        }
    }
}

/// Output of the Chebyshev moving-boundary steady-state elliptic free-boundary PDE solver.
#[derive(Debug, Clone, PartialEq)]
pub struct SteadyStatePdeSolution {
    /// Physical log-price collocation nodes mapped to the continuation domain.
    pub x_nodes: Vec<f64>,
    /// Physical price collocation nodes $e^{x_i}$.
    pub price_nodes: Vec<f64>,
    /// Converged stationary value function at collocation nodes.
    pub values: Vec<f64>,
    /// High-precision stationary free-boundary trigger price $P^*$.
    pub free_boundary_price: f64,
    /// Infinity norm of PDE + value-matching + smooth-pasting residuals.
    pub residual_norm: f64,
    /// Newton iterations required.
    pub iterations: usize,
}

/// Output of the coupled 3-regime (Idle, Active, Mothballed) Crank-Nicolson hysteresis PDE.
#[derive(Debug, Clone, PartialEq)]
pub struct HysteresisPdeSolution {
    /// Spatial log-price nodes $x_0, \dots, x_{N_x}$.
    pub x_grid: Vec<f64>,
    /// Physical price nodes $P_i = e^{x_i}$.
    pub price_grid: Vec<f64>,
    /// Idle value vector $V_0(x_i, T)$.
    pub v_idle: Vec<f64>,
    /// Active value vector $V_1(x_i, T)$.
    pub v_active: Vec<f64>,
    /// Mothballed value vector $V_M(x_i, T)$.
    pub v_mothballed: Vec<f64>,
    /// Extracted investment trigger $P_I^*(T)$.
    pub invest_trigger: f64,
    /// Extracted reactivation trigger $P_R^*(T)$.
    pub reactivate_trigger: f64,
    /// Extracted mothballing trigger $P_M^*(T)$.
    pub mothball_trigger: f64,
    /// Extracted abandonment trigger $P_A^*(T)$.
    pub abandon_trigger: f64,
    /// Maximum policy-iteration sweeps per time step.
    pub max_outer_iters: usize,
}

/// Spatial finite-difference operator coefficients on interior nodes $i = 1, \dots, N_x - 1$.
struct SpatialOperator {
    lower: Vec<f64>,
    diag: Vec<f64>,
    upper: Vec<f64>,
    peclet_max: f64,
    upwind_nodes: usize,
}

fn build_spatial_operator(process: &PdeProcess, x_grid: &[f64], dx: f64) -> SpatialOperator {
    let m = x_grid.len() - 2;
    let sig2 = process.sigma() * process.sigma();
    let rho = process.rho();
    let inv_dx = 1.0 / dx;
    let inv_dx2 = inv_dx * inv_dx;

    let mut lower = vec![0.0; m];
    let mut diag = vec![0.0; m];
    let mut upper = vec![0.0; m];
    let mut peclet_max = 0.0_f64;
    let mut upwind_nodes = 0usize;

    for idx in 0..m {
        let x_i = x_grid[idx + 1];
        let mu = process.drift_x(x_i);
        let pe = (mu.abs() * dx) / sig2;
        if pe > peclet_max {
            peclet_max = pe;
        }
        let eff_diff = if pe > 1.0 {
            upwind_nodes += 1;
            // Exponentially fitted Scharfetter-Gummel / Il'in factor: pe * coth(pe) >= 1
            let gamma = if pe > 30.0 { pe } else { pe / pe.tanh() };
            0.5 * sig2 * gamma
        } else {
            0.5 * sig2
        };

        let l_i = eff_diff * inv_dx2 - 0.5 * mu * inv_dx;
        let u_i = eff_diff * inv_dx2 + 0.5 * mu * inv_dx;
        lower[idx] = l_i;
        upper[idx] = u_i;
        diag[idx] = -(l_i + u_i) - rho;
    }

    SpatialOperator {
        lower,
        diag,
        upper,
        peclet_max,
        upwind_nodes,
    }
}

/// Build implicit LHS matrix $A = I - \theta \Delta \tau L$ and explicit RHS
/// matrix $B = I + (1 - \theta) \Delta \tau L$ for interior nodes.
fn build_theta_matrices(
    op: &SpatialOperator,
    dt: f64,
    theta: f64,
) -> Result<(TridiagonalMatrix, TridiagonalMatrix)> {
    let m = op.diag.len();
    let mut a_lo = vec![0.0; m];
    let mut a_di = vec![0.0; m];
    let mut a_up = vec![0.0; m];
    let mut b_lo = vec![0.0; m];
    let mut b_di = vec![0.0; m];
    let mut b_up = vec![0.0; m];

    let c_imp = theta * dt;
    let c_exp = (1.0 - theta) * dt;

    for i in 0..m {
        a_lo[i] = if i > 0 { -c_imp * op.lower[i] } else { 0.0 };
        a_di[i] = 1.0 - c_imp * op.diag[i];
        a_up[i] = if i + 1 < m { -c_imp * op.upper[i] } else { 0.0 };

        b_lo[i] = if i > 0 { c_exp * op.lower[i] } else { 0.0 };
        b_di[i] = 1.0 + c_exp * op.diag[i];
        b_up[i] = if i + 1 < m { c_exp * op.upper[i] } else { 0.0 };
    }

    Ok((
        TridiagonalMatrix::new(a_lo, a_di, a_up)?,
        TridiagonalMatrix::new(b_lo, b_di, b_up)?,
    ))
}

/// Extract sub-grid free-boundary price $P^* = e^{\hat{x}^*}$ via second-order
/// discrete-LCP obstacle-defect elimination ($\hat{\theta} = \frac{1}{2} + \frac{e_i}{e_{\text{adj}} - 2 e_i}$),
/// eliminating the first-order grid-phase sawtooth across free-boundary node crossings.
fn extract_free_boundary(
    x_grid: &[f64],
    values: &[f64],
    payoff: &[f64],
    side: ExerciseRegionSide,
) -> f64 {
    let n = x_grid.len();
    let dx = x_grid[1] - x_grid[0];
    let tol = 1e-13;

    match side {
        ExerciseRegionSide::UpperTail => {
            // Find largest index i where V[i] > g[i] + tol and V[i+1] <= g[i+1] + tol
            for i in (1..(n - 1)).rev() {
                let e_i = values[i] - payoff[i];
                let e_next = values[i + 1] - payoff[i + 1];
                let scale = 1.0 + payoff[i].abs();
                if e_i > tol * scale && e_next <= tol * (1.0 + payoff[i + 1].abs()) {
                    let e_prev = (values[i - 1] - payoff[i - 1]).max(0.0);
                    let denom = e_prev - 2.0 * e_i;
                    let frac = if denom > 1e-13 * (1.0 + e_prev) {
                        (0.5 + e_i / denom).clamp(0.0, 2.0)
                    } else {
                        let s_i = e_i.sqrt();
                        let s_prev = e_prev.sqrt();
                        if s_prev > s_i + 1e-15 {
                            (s_i / (s_prev - s_i)).clamp(0.0, 1.5)
                        } else {
                            0.5
                        }
                    };
                    return (x_grid[i] + frac * dx).exp();
                }
            }
            // If exercise covers whole grid or nowhere
            if values[1] <= payoff[1] + tol {
                x_grid[0].exp()
            } else {
                x_grid[n - 1].exp()
            }
        }
        ExerciseRegionSide::LowerTail => {
            // Find smallest index i where V[i] > g[i] + tol and V[i-1] <= g[i-1] + tol
            for i in 1..(n - 1) {
                let e_i = values[i] - payoff[i];
                let e_prev = values[i - 1] - payoff[i - 1];
                let scale = 1.0 + payoff[i].abs();
                if e_i > tol * scale && e_prev <= tol * (1.0 + payoff[i - 1].abs()) {
                    let e_next = (values[i + 1] - payoff[i + 1]).max(0.0);
                    let denom = e_next - 2.0 * e_i;
                    let frac = if denom > 1e-13 * (1.0 + e_next) {
                        (0.5 + e_i / denom).clamp(0.0, 2.0)
                    } else {
                        let s_i = e_i.sqrt();
                        let s_next = e_next.sqrt();
                        if s_next > s_i + 1e-15 {
                            (s_i / (s_next - s_i)).clamp(0.0, 1.5)
                        } else {
                            0.5
                        }
                    };
                    return (x_grid[i] - frac * dx).exp();
                }
            }
            if values[n - 2] <= payoff[n - 2] + tol {
                x_grid[n - 1].exp()
            } else {
                x_grid[0].exp()
            }
        }
    }
}

/// Compute LCP complementarity residual $\max_i |\min((Av - r)_i, v_i - g_i)|$ with zero allocation.
#[inline]
fn lcp_residual(a: &TridiagonalMatrix, rhs: &[f64], payoff: &[f64], v: &[f64]) -> f64 {
    let n = v.len();
    let mut max_res = 0.0_f64;
    for i in 0..n {
        let mut av_i = a.diag[i] * v[i];
        if i > 0 {
            av_i += a.lower[i] * v[i - 1];
        }
        if i + 1 < n {
            av_i += a.upper[i] * v[i + 1];
        }
        let slack_a = av_i - rhs[i];
        let slack_g = v[i] - payoff[i];
        let comp = slack_a.min(slack_g).abs();
        if comp > max_res {
            max_res = comp;
        }
    }
    max_res
}

/// Solve a 1D parabolic free-boundary real-option PDE via Crank-Nicolson with
/// Rannacher smoothing and Brennan-Schwartz or PSOR LCP projection.
pub fn solve_crank_nicolson_free_boundary(
    process: &PdeProcess,
    option: &PdeOptionSpec,
    grid: &PdeGridConfig,
) -> Result<PdeSolution> {
    process.validate()?;
    option.validate()?;
    grid.validate()?;

    let nx = grid.n_x;
    let m = nx - 1;
    let dx = (grid.x_max - grid.x_min) / (nx as f64);
    let mut x_grid = Vec::with_capacity(nx + 1);
    let mut price_grid = Vec::with_capacity(nx + 1);
    for i in 0..=nx {
        let x = grid.x_min + (i as f64) * dx;
        x_grid.push(x);
        price_grid.push(x.exp());
    }

    let quad = if matches!(process, PdeProcess::SchwartzOu { .. }) {
        QuadratureRule::gauss_legendre(32)?
    } else {
        QuadratureRule {
            nodes: Vec::new(),
            weights: Vec::new(),
        }
    };

    let mut payoff = vec![0.0; nx + 1];
    let mut flow_int = vec![0.0; m];
    let mut v = vec![0.0; nx + 1];
    let (side, bc_left, bc_right) = match *option {
        PdeOptionSpec::PerpetualFlowEntry {
            operating_cost,
            investment_cost,
        } => {
            for i in 0..=nx {
                let v_act = process.perpetual_active_value(x_grid[i], operating_cost, &quad);
                payoff[i] = (v_act - investment_cost).max(0.0);
                v[i] = payoff[i];
            }
            (ExerciseRegionSide::UpperTail, 0.0, payoff[nx])
        }
        PdeOptionSpec::PerpetualFlowAbandon {
            operating_cost,
            exit_cost,
        } => {
            for i in 0..=nx {
                payoff[i] = -exit_cost;
                let v_act = process.perpetual_active_value(x_grid[i], operating_cost, &quad);
                v[i] = v_act.max(-exit_cost);
            }
            for idx in 0..m {
                flow_int[idx] = price_grid[idx + 1] - operating_cost;
            }
            let right_val = process
                .perpetual_active_value(x_grid[nx], operating_cost, &quad)
                .max(-exit_cost);
            (ExerciseRegionSide::LowerTail, -exit_cost, right_val)
        }
        PdeOptionSpec::AmericanSpotCall { strike } => {
            for i in 0..=nx {
                payoff[i] = (price_grid[i] - strike).max(0.0);
                v[i] = payoff[i];
            }
            (ExerciseRegionSide::UpperTail, 0.0, payoff[nx])
        }
    };

    let op = build_spatial_operator(process, &x_grid, dx);
    let dt_full = grid.horizon / (grid.n_tau as f64);

    // Build step schedule: Rannacher fully-implicit half-steps, then theta-scheme full steps
    let rann_full_equiv = (grid.rannacher_steps / 2).min(grid.n_tau);
    let n_rann_half = rann_full_equiv * 2;
    let n_cn_steps = grid.n_tau - rann_full_equiv;

    let (a_rann, b_rann) = build_theta_matrices(&op, 0.5 * dt_full, 1.0)?;
    let (a_cn, b_cn) = build_theta_matrices(&op, dt_full, grid.theta)?;

    let mut boundary_times = Vec::with_capacity(n_rann_half + n_cn_steps);
    let mut free_boundary_path = Vec::with_capacity(n_rann_half + n_cn_steps);
    let mut max_lcp_residual = 0.0_f64;
    let mut tau = 0.0_f64;

    // Pre-factor Brennan-Schwartz operators once per constant phase matrix
    let mut bs_rann = if matches!(grid.lcp_method, LcpMethod::BrennanSchwartz) {
        Some(BrennanSchwartzFactor::new(&a_rann, side)?)
    } else {
        None
    };
    let mut bs_cn = if matches!(grid.lcp_method, LcpMethod::BrennanSchwartz) {
        Some(BrennanSchwartzFactor::new(&a_cn, side)?)
    } else {
        None
    };

    // Reusable step workspace (zero heap allocations across all time steps)
    let mut rhs_buf = vec![0.0_f64; m];
    let mut v_next_buf = vec![0.0_f64; m];
    let pay_int = &payoff[1..nx];
    let has_flow = matches!(option, PdeOptionSpec::PerpetualFlowAbandon { .. });

    let mut step_once = |a_mat: &TridiagonalMatrix,
                         b_mat: &TridiagonalMatrix,
                         mut bs_fac: Option<&mut BrennanSchwartzFactor>,
                         dt_step: f64,
                         v_state: &mut [f64]|
     -> Result<()> {
        let v_int = &v_state[1..nx];
        b_mat.matvec_into(v_int, &mut rhs_buf)?;
        if has_flow {
            for idx in 0..m {
                rhs_buf[idx] += dt_step * flow_int[idx];
            }
        }
        rhs_buf[0] += dt_step * op.lower[0] * bc_left;
        rhs_buf[m - 1] += dt_step * op.upper[m - 1] * bc_right;

        match grid.lcp_method {
            LcpMethod::BrennanSchwartz => {
                if let Some(fac) = bs_fac.as_deref_mut() {
                    fac.solve_into(&rhs_buf, pay_int, &mut v_next_buf)?;
                }
            }
            LcpMethod::Psor(psor_cfg) => {
                v_next_buf.copy_from_slice(v_int);
                let _ =
                    solve_tridiagonal_psor(a_mat, &rhs_buf, pay_int, &mut v_next_buf, &psor_cfg)?;
            }
        }

        let res = lcp_residual(a_mat, &rhs_buf, pay_int, &v_next_buf);
        if res > max_lcp_residual {
            max_lcp_residual = res;
        }
        v_state[0] = bc_left;
        v_state[1..nx].copy_from_slice(&v_next_buf);
        v_state[nx] = bc_right;
        Ok(())
    };

    for _ in 0..n_rann_half {
        step_once(&a_rann, &b_rann, bs_rann.as_mut(), 0.5 * dt_full, &mut v)?;
        tau += 0.5 * dt_full;
        boundary_times.push(tau);
        free_boundary_path.push(extract_free_boundary(&x_grid, &v, &payoff, side));
    }

    for _ in 0..n_cn_steps {
        step_once(&a_cn, &b_cn, bs_cn.as_mut(), dt_full, &mut v)?;
        tau += dt_full;
        boundary_times.push(tau);
        free_boundary_path.push(extract_free_boundary(&x_grid, &v, &payoff, side));
    }

    let free_boundary_price = free_boundary_path
        .last()
        .copied()
        .unwrap_or_else(|| extract_free_boundary(&x_grid, &v, &payoff, side));

    Ok(PdeSolution {
        x_grid,
        price_grid,
        values: v,
        payoff,
        free_boundary_price,
        free_boundary_path,
        boundary_times,
        max_lcp_residual,
        peclet_max: op.peclet_max,
        upwind_nodes: op.upwind_nodes,
    })
}

/// Output of $2\times$ mesh-refinement Crank-Nicolson Richardson extrapolation
/// canceling leading $O(\Delta x^2 + \Delta \tau^2)$ truncation error.
#[derive(Debug, Clone, PartialEq)]
pub struct RichardsonPdeResult {
    /// Coarse-grid ($N_x \times N_\tau$) Crank-Nicolson solution.
    pub coarse: PdeSolution,
    /// Fine-grid ($2 N_x \times 2 N_\tau$) Crank-Nicolson solution.
    pub fine: PdeSolution,
    /// Richardson-extrapolated values $\frac{4 V_{h/2} - V_h}{3}$ on the coarse spatial grid.
    pub extrapolated_values: Vec<f64>,
    /// Richardson-extrapolated free-boundary trigger price $\frac{4 P_{h/2}^* - P_h^*}{3}$.
    pub extrapolated_free_boundary: f64,
}

/// Solve a free-boundary Crank-Nicolson PDE on `coarse_grid` and a $2\times$-refined
/// fine grid $(2 N_x, 2 N_\tau)$ and combine via second-order Richardson extrapolation.
pub fn solve_crank_nicolson_richardson(
    process: &PdeProcess,
    option: &PdeOptionSpec,
    coarse_grid: &PdeGridConfig,
) -> Result<RichardsonPdeResult> {
    let coarse = solve_crank_nicolson_free_boundary(process, option, coarse_grid)?;
    let fine_cfg = PdeGridConfig {
        n_x: coarse_grid.n_x * 2,
        n_tau: coarse_grid.n_tau * 2,
        ..*coarse_grid
    };
    let fine = solve_crank_nicolson_free_boundary(process, option, &fine_cfg)?;

    let mut extrapolated_values = Vec::with_capacity(coarse.values.len());
    for i in 0..coarse.values.len() {
        let vh = coarse.values[i];
        let vh2 = fine.values[2 * i];
        extrapolated_values.push((4.0 * vh2 - vh) / 3.0);
    }
    let extrapolated_free_boundary =
        (4.0 * fine.free_boundary_price - coarse.free_boundary_price) / 3.0;

    Ok(RichardsonPdeResult {
        coarse,
        fine,
        extrapolated_values,
        extrapolated_free_boundary,
    })
}

/// Solve the stationary elliptic free-boundary PDE $\mathcal{L} V + f = 0$ jointly
/// with value-matching and smooth-pasting via Chebyshev moving-domain collocation
/// (achieving $< 10^{-12}$ parity on GBM and spectral accuracy on 1-factor OU).
pub fn solve_steady_state_free_boundary(
    process: &PdeProcess,
    option: &PdeOptionSpec,
    config: &SteadyStatePdeConfig,
) -> Result<SteadyStatePdeSolution> {
    process.validate()?;
    option.validate()?;
    HotellingError::check_finite("config.far_field_x", config.far_field_x)?;
    HotellingError::check_positive("config.tol", config.tol)?;
    if config.n_nodes < 8 {
        return Err(HotellingError::invalid_param(
            "config.n_nodes",
            "must be >= 8",
        ));
    }

    let n = config.n_nodes;
    let ref_basis = ChebyshevBasis::new(-1.0, 1.0, n, ChebyshevNodeKind::Lobatto)?;
    let d1 = ref_basis.diff_matrix()?;
    let d2 = d1.matmul(&d1)?;
    let quad = if matches!(process, PdeProcess::SchwartzOu { .. }) {
        QuadratureRule::gauss_legendre(32)?
    } else {
        QuadratureRule {
            nodes: Vec::new(),
            weights: Vec::new(),
        }
    };

    let sig2 = process.sigma() * process.sigma();
    let rho = process.rho();

    // Exact GBM roots for radiation (exact far-field Robin) boundary condition
    let gbm_roots = match *process {
        PdeProcess::Gbm { rho, delta, sigma } => {
            Some(fundamental_quadratic_roots(rho, delta, sigma)?)
        }
        PdeProcess::SchwartzOu { .. } => None,
    };

    let is_lower_tail = matches!(option, PdeOptionSpec::PerpetualFlowAbandon { .. });

    let d1_slice = d1.as_slice();
    let d2_slice = d2.as_slice();
    let mut lu_ws = LuWorkspace::new();
    let mut mat_buf = Matrix::zeros(n, n);
    let mut rhs_buf = vec![0.0_f64; n];
    let mut v_buf = vec![0.0_f64; n];
    let mut x_nodes_buf = vec![0.0_f64; n];

    // For a candidate free boundary x_star, solve the linear N x N spectral elliptic
    // problem reusing flat workspace buffers and return smooth-pasting residual.
    let mut solve_for_xstar = |x_star: f64| -> Result<f64> {
        let (x_lo, x_hi) = if is_lower_tail {
            if config.far_field_x <= x_star + 1e-6 {
                return Err(HotellingError::DomainError {
                    message: String::from("abandonment far_field_x must exceed free boundary x*"),
                });
            }
            (x_star, config.far_field_x)
        } else {
            if x_star <= config.far_field_x + 1e-6 {
                return Err(HotellingError::DomainError {
                    message: String::from("entry free boundary x* must exceed far_field_x"),
                });
            }
            (config.far_field_x, x_star)
        };

        let len = x_hi - x_lo;
        let s = 2.0 / len;
        let s2 = s * s;

        for (i, &xi) in ref_basis.xi_nodes.iter().enumerate() {
            x_nodes_buf[i] = x_lo + 0.5 * (1.0 + xi) * len;
        }

        let mat_data = mat_buf.as_mut_slice();
        mat_data.fill(0.0);
        rhs_buf.fill(0.0);

        let c_d2 = 0.5 * sig2 * s2;
        for i in 1..(n - 1) {
            let x_i = x_nodes_buf[i];
            let c_d1 = process.drift_x(x_i) * s;
            let r_off = i * n;
            for j in 0..n {
                mat_data[r_off + j] = c_d2 * d2_slice[r_off + j] + c_d1 * d1_slice[r_off + j];
            }
            mat_data[r_off + i] -= rho;
            rhs_buf[i] = match *option {
                PdeOptionSpec::PerpetualFlowAbandon { operating_cost, .. } => {
                    -(x_i.exp() - operating_cost)
                }
                _ => 0.0,
            };
        }

        match *option {
            PdeOptionSpec::PerpetualFlowEntry {
                operating_cost,
                investment_cost,
            } => {
                if let Some(roots) = gbm_roots {
                    for j in 0..n {
                        mat_data[j] = s * d1_slice[j];
                    }
                    mat_data[0] -= roots.beta1;
                } else {
                    mat_data[0] = 1.0;
                }
                mat_data[(n - 1) * n + (n - 1)] = 1.0;
                rhs_buf[n - 1] =
                    process.perpetual_active_value(x_star, operating_cost, &quad) - investment_cost;

                solve_lu_into(&mat_buf, &rhs_buf, &mut lu_ws, &mut v_buf)?;
                let dv_bdy = s * dot_unrolled4(&d1_slice[(n - 1) * n..n * n], &v_buf);
                let dg_bdy = process.perpetual_active_value_dx(x_star, &quad);
                Ok(dv_bdy - dg_bdy)
            }
            PdeOptionSpec::AmericanSpotCall { strike } => {
                if let Some(roots) = gbm_roots {
                    for j in 0..n {
                        mat_data[j] = s * d1_slice[j];
                    }
                    mat_data[0] -= roots.beta1;
                } else {
                    mat_data[0] = 1.0;
                }
                mat_data[(n - 1) * n + (n - 1)] = 1.0;
                rhs_buf[n - 1] = x_star.exp() - strike;

                solve_lu_into(&mat_buf, &rhs_buf, &mut lu_ws, &mut v_buf)?;
                let dv_bdy = s * dot_unrolled4(&d1_slice[(n - 1) * n..n * n], &v_buf);
                Ok(dv_bdy - x_star.exp())
            }
            PdeOptionSpec::PerpetualFlowAbandon {
                operating_cost,
                exit_cost,
            } => {
                mat_data[0] = 1.0;
                rhs_buf[0] = -exit_cost;

                let v_act_hi = process.perpetual_active_value(x_hi, operating_cost, &quad);
                if let Some(roots) = gbm_roots {
                    let dv_act_hi = process.perpetual_active_value_dx(x_hi, &quad);
                    let r_last = (n - 1) * n;
                    for j in 0..n {
                        mat_data[r_last + j] = s * d1_slice[r_last + j];
                    }
                    mat_data[r_last + (n - 1)] -= roots.beta2;
                    rhs_buf[n - 1] = dv_act_hi - roots.beta2 * v_act_hi;
                } else {
                    mat_data[(n - 1) * n + (n - 1)] = 1.0;
                    rhs_buf[n - 1] = v_act_hi;
                }

                solve_lu_into(&mat_buf, &rhs_buf, &mut lu_ws, &mut v_buf)?;
                let dv_bdy = s * dot_unrolled4(&d1_slice[..n], &v_buf);
                Ok(dv_bdy)
            }
        }
    };

    // Determine exact bracket for x*
    let (x_lo_br, x_hi_br) = match *option {
        PdeOptionSpec::PerpetualFlowEntry {
            operating_cost,
            investment_cost,
        } => {
            let g_eval =
                |x: f64| process.perpetual_active_value(x, operating_cost, &quad) - investment_cost;
            let mut xl = config.far_field_x + 0.05;
            let mut xh = xl + 2.0;
            while g_eval(xh) <= 0.0 && xh < 40.0 {
                xh += 2.0;
            }
            let x_marsh = if g_eval(xl) < 0.0 && g_eval(xh) > 0.0 {
                brent_root(xl, xh, 1e-10, 80, g_eval)?
            } else {
                xl
            };
            xl = (x_marsh + 1e-4).max(config.far_field_x + 0.1);
            xh = xl + 0.5;
            let sp_lo = solve_for_xstar(xl)?;
            let mut sp_hi = solve_for_xstar(xh)?;
            for _ in 0..40 {
                if sp_lo * sp_hi <= 0.0 {
                    break;
                }
                xh += 1.0;
                sp_hi = solve_for_xstar(xh)?;
            }
            (xl, xh)
        }
        PdeOptionSpec::AmericanSpotCall { strike } => {
            let xl = (strike.ln() + 1e-4).max(config.far_field_x + 0.1);
            let mut xh = xl + 0.5;
            let sp_lo = solve_for_xstar(xl)?;
            let mut sp_hi = solve_for_xstar(xh)?;
            for _ in 0..40 {
                if sp_lo * sp_hi <= 0.0 {
                    break;
                }
                xh += 1.0;
                sp_hi = solve_for_xstar(xh)?;
            }
            (xl, xh)
        }
        PdeOptionSpec::PerpetualFlowAbandon {
            operating_cost,
            exit_cost,
        } => {
            if operating_cost / rho <= exit_cost {
                return Err(HotellingError::invalid_param(
                    "exit_cost",
                    "abandonment is never optimal when operating_cost / rho <= exit_cost",
                ));
            }
            let g_eval =
                |x: f64| process.perpetual_active_value(x, operating_cost, &quad) + exit_cost;
            let mut xh = config.far_field_x - 0.1;
            let mut xl = xh - 2.0;
            while g_eval(xl) >= 0.0 && xl > -40.0 {
                xl -= 2.0;
            }
            let x_marsh = if g_eval(xl) < 0.0 && g_eval(xh) > 0.0 {
                brent_root(xl, xh, 1e-10, 80, g_eval)?
            } else {
                xh
            };
            xh = (x_marsh - 1e-4).min(config.far_field_x - 0.1);
            xl = xh - 0.5;
            let sp_hi = solve_for_xstar(xh)?;
            let mut sp_lo = solve_for_xstar(xl)?;
            for _ in 0..40 {
                if sp_lo * sp_hi <= 0.0 {
                    break;
                }
                xl -= 1.0;
                sp_lo = solve_for_xstar(xl)?;
            }
            (xl, xh)
        }
    };

    let mut eval_count = 0usize;
    let x_star = {
        let mut a = x_lo_br;
        let mut b = x_hi_br;
        let mut fa = solve_for_xstar(a)?;
        let mut fb = solve_for_xstar(b)?;
        if fa * fb > 0.0 {
            return Err(HotellingError::DomainError {
                message: format!(
                    "steady-state free boundary not bracketed on [{a:.4}, {b:.4}] (fa={fa:.3e}, fb={fb:.3e})"
                ),
            });
        }
        let mut c = a;
        let mut fc = fa;
        let mut converged = false;
        for iter in 1..=config.max_iter {
            eval_count = iter;
            if fa.abs() < fb.abs() {
                std::mem::swap(&mut a, &mut b);
                std::mem::swap(&mut fa, &mut fb);
            }
            if fb.abs() <= config.tol || (b - a).abs() <= 1e-14 * (1.0 + b.abs()) {
                converged = true;
                break;
            }
            let cand = if (fb - fc).abs() > 1e-15 {
                b - fb * (b - c) / (fb - fc)
            } else {
                0.5 * (a + b)
            };
            let lo_int = a.min(b);
            let hi_int = a.max(b);
            let next_x = if cand > lo_int + 1e-12 * (hi_int - lo_int)
                && cand < hi_int - 1e-12 * (hi_int - lo_int)
            {
                cand
            } else {
                0.5 * (a + b)
            };
            let f_next = solve_for_xstar(next_x)?;
            c = b;
            fc = fb;
            if fa * f_next <= 0.0 {
                b = next_x;
                fb = f_next;
            } else {
                a = next_x;
                fa = f_next;
            }
        }
        if !converged && fb.abs() > config.tol && (b - a).abs() > 1e-14 * (1.0 + b.abs()) {
            return Err(HotellingError::ConvergenceFailure {
                algorithm: String::from("steady_state_free_boundary"),
                iterations: eval_count,
                residual: fb.abs(),
            });
        }
        b
    };

    let sp_res = solve_for_xstar(x_star)?;
    let price_nodes: Vec<f64> = x_nodes_buf.iter().map(|&x| x.exp()).collect();

    Ok(SteadyStatePdeSolution {
        x_nodes: x_nodes_buf,
        price_nodes,
        values: v_buf,
        free_boundary_price: x_star.exp(),
        residual_norm: sp_res.abs(),
        iterations: eval_count,
    })
}

/// Solve the coupled 3-regime (Idle, Active, Mothballed) finite-horizon
/// hysteresis free-boundary PDE via Crank-Nicolson and regime policy iteration.
pub fn solve_hysteresis_pde(
    params: &HysteresisParams,
    grid: &PdeGridConfig,
) -> Result<HysteresisPdeSolution> {
    params.validate()?;
    grid.validate()?;

    let process = PdeProcess::Gbm {
        rho: params.rho,
        delta: params.delta,
        sigma: params.sigma,
    };

    let nx = grid.n_x;
    let m = nx - 1;
    let dx = (grid.x_max - grid.x_min) / (nx as f64);
    let mut x_grid = Vec::with_capacity(nx + 1);
    let mut price_grid = Vec::with_capacity(nx + 1);
    for i in 0..=nx {
        let x = grid.x_min + (i as f64) * dx;
        x_grid.push(x);
        price_grid.push(x.exp());
    }

    let op = build_spatial_operator(&process, &x_grid, dx);
    let dt_full = grid.horizon / (grid.n_tau as f64);
    let rann_full_equiv = (grid.rannacher_steps / 2).min(grid.n_tau);
    let n_rann_half = rann_full_equiv * 2;
    let n_cn_steps = grid.n_tau - rann_full_equiv;

    let (a_rann, b_rann) = build_theta_matrices(&op, 0.5 * dt_full, 1.0)?;
    let (a_cn, b_cn) = build_theta_matrices(&op, dt_full, grid.theta)?;

    // Terminal / initial values at tau = 0 (perpetual cashflow baseline without future switches)
    let mut v_idle = vec![0.0; nx + 1];
    let mut v_active = vec![0.0; nx + 1];
    let mut v_moth = vec![0.0; nx + 1];
    for i in 0..=nx {
        let p = price_grid[i];
        let v_act_perp = p / params.delta - params.operating_cost / params.rho;
        let v_m_perp = -params.maintenance_cost / params.rho;
        v_moth[i] = v_m_perp.max(-params.abandonment_cost);
        v_active[i] = v_act_perp
            .max(v_moth[i] - params.mothball_cost)
            .max(-params.abandonment_cost);
        v_moth[i] = v_moth[i].max(v_active[i] - params.reactivation_cost);
        v_idle[i] = (v_active[i] - params.investment_cost).max(0.0);
    }

    let mut flow_act = vec![0.0; m];
    let flow_moth = vec![-params.maintenance_cost; m];
    for idx in 0..m {
        flow_act[idx] = price_grid[idx + 1] - params.operating_cost;
    }

    let bc_idle_l = 0.0;
    let bc_moth_l = (-params.maintenance_cost / params.rho).max(-params.abandonment_cost);
    let bc_act_l = (bc_moth_l - params.mothball_cost).max(-params.abandonment_cost);

    let bc_act_r = price_grid[nx] / params.delta - params.operating_cost / params.rho;
    let bc_moth_r = bc_act_r - params.reactivation_cost;
    let bc_idle_r = (bc_act_r - params.investment_cost).max(0.0);

    let psor_cfg = PsorConfig {
        omega: 1.4,
        tol: 1e-11,
        max_iter: 4_000,
    };

    let mut max_outer_iters = 0usize;

    // Preallocated flat workspace (zero allocations inside time steps or policy loops)
    let mut r0 = vec![0.0_f64; m];
    let mut r1 = vec![0.0_f64; m];
    let mut rm = vec![0.0_f64; m];
    let mut v1_cur = vec![0.0_f64; m];
    let mut vm_cur = vec![0.0_f64; m];
    let mut v1_new = vec![0.0_f64; m];
    let mut vm_new = vec![0.0_f64; m];
    let mut v0_new = vec![0.0_f64; m];
    let mut obs0 = vec![0.0_f64; m];
    let mut obs1 = vec![0.0_f64; m];
    let mut obsm = vec![0.0_f64; m];
    // Pre-factor Brennan-Schwartz operators once per phase and regime side
    let mut bs_rann_lo = BrennanSchwartzFactor::new(&a_rann, ExerciseRegionSide::LowerTail)?;
    let mut bs_rann_hi = BrennanSchwartzFactor::new(&a_rann, ExerciseRegionSide::UpperTail)?;
    let mut bs_cn_lo = BrennanSchwartzFactor::new(&a_cn, ExerciseRegionSide::LowerTail)?;
    let mut bs_cn_hi = BrennanSchwartzFactor::new(&a_cn, ExerciseRegionSide::UpperTail)?;

    let mut step_coupled = |a_mat: &TridiagonalMatrix,
                            b_mat: &TridiagonalMatrix,
                            bs_lo: &mut BrennanSchwartzFactor,
                            bs_hi: &mut BrennanSchwartzFactor,
                            dt_step: f64,
                            v0: &mut [f64],
                            v1: &mut [f64],
                            vm: &mut [f64]|
     -> Result<()> {
        b_mat.matvec_into(&v0[1..nx], &mut r0)?;
        r0[0] += dt_step * op.lower[0] * bc_idle_l;
        r0[m - 1] += dt_step * op.upper[m - 1] * bc_idle_r;

        b_mat.matvec_into(&v1[1..nx], &mut r1)?;
        for idx in 0..m {
            r1[idx] += dt_step * flow_act[idx];
        }
        r1[0] += dt_step * op.lower[0] * bc_act_l;
        r1[m - 1] += dt_step * op.upper[m - 1] * bc_act_r;

        b_mat.matvec_into(&vm[1..nx], &mut rm)?;
        for idx in 0..m {
            rm[idx] += dt_step * flow_moth[idx];
        }
        rm[0] += dt_step * op.lower[0] * bc_moth_l;
        rm[m - 1] += dt_step * op.upper[m - 1] * bc_moth_r;

        v1_cur.copy_from_slice(&v1[1..nx]);
        vm_cur.copy_from_slice(&vm[1..nx]);

        let mut outer = 0usize;
        for iter in 1..=30 {
            outer = iter;
            for idx in 0..m {
                obs1[idx] = (vm_cur[idx] - params.mothball_cost).max(-params.abandonment_cost);
            }
            bs_lo.solve_into(&r1, &obs1, &mut v1_new)?;

            for idx in 0..m {
                obsm[idx] = (v1_new[idx] - params.reactivation_cost).max(-params.abandonment_cost);
            }
            vm_new.copy_from_slice(&vm_cur);
            let _ = solve_tridiagonal_psor(a_mat, &rm, &obsm, &mut vm_new, &psor_cfg)?;

            let mut diff = 0.0_f64;
            for idx in 0..m {
                if !v1_new[idx].is_finite() || !vm_new[idx].is_finite() {
                    return Err(HotellingError::ConvergenceFailure {
                        algorithm: String::from("hysteresis_pde_policy_iteration"),
                        iterations: iter,
                        residual: f64::NAN,
                    });
                }
                diff = diff
                    .max((v1_new[idx] - v1_cur[idx]).abs())
                    .max((vm_new[idx] - vm_cur[idx]).abs());
            }
            std::mem::swap(&mut v1_cur, &mut v1_new);
            std::mem::swap(&mut vm_cur, &mut vm_new);
            if diff <= 1e-10 {
                break;
            }
        }
        if outer > max_outer_iters {
            max_outer_iters = outer;
        }

        for idx in 0..m {
            obs0[idx] = (v1_cur[idx] - params.investment_cost).max(0.0);
        }
        bs_hi.solve_into(&r0, &obs0, &mut v0_new)?;

        v0[0] = bc_idle_l;
        v0[1..nx].copy_from_slice(&v0_new);
        v0[nx] = bc_idle_r;

        v1[0] = bc_act_l;
        v1[1..nx].copy_from_slice(&v1_cur);
        v1[nx] = bc_act_r;

        vm[0] = bc_moth_l;
        vm[1..nx].copy_from_slice(&vm_cur);
        vm[nx] = bc_moth_r;
        Ok(())
    };

    for _ in 0..n_rann_half {
        step_coupled(
            &a_rann,
            &b_rann,
            &mut bs_rann_lo,
            &mut bs_rann_hi,
            0.5 * dt_full,
            &mut v_idle,
            &mut v_active,
            &mut v_moth,
        )?;
    }
    for _ in 0..n_cn_steps {
        step_coupled(
            &a_cn,
            &b_cn,
            &mut bs_cn_lo,
            &mut bs_cn_hi,
            dt_full,
            &mut v_idle,
            &mut v_active,
            &mut v_moth,
        )?;
    }

    let obs_invest: Vec<f64> = v_active
        .iter()
        .map(|&v| (v - params.investment_cost).max(0.0))
        .collect();
    let obs_reactivate: Vec<f64> = v_active
        .iter()
        .map(|&v| v - params.reactivation_cost)
        .collect();
    let obs_mothball: Vec<f64> = v_moth
        .iter()
        .map(|&v| (v - params.mothball_cost).max(-params.abandonment_cost))
        .collect();
    let obs_abandon = vec![-params.abandonment_cost; nx + 1];

    let invest_trigger =
        extract_free_boundary(&x_grid, &v_idle, &obs_invest, ExerciseRegionSide::UpperTail);
    let reactivate_trigger = extract_free_boundary(
        &x_grid,
        &v_moth,
        &obs_reactivate,
        ExerciseRegionSide::UpperTail,
    );
    let mothball_trigger = extract_free_boundary(
        &x_grid,
        &v_active,
        &obs_mothball,
        ExerciseRegionSide::LowerTail,
    );
    let abandon_trigger = extract_free_boundary(
        &x_grid,
        &v_moth,
        &obs_abandon,
        ExerciseRegionSide::LowerTail,
    );

    Ok(HysteresisPdeSolution {
        x_grid,
        price_grid,
        v_idle,
        v_active,
        v_mothballed: v_moth,
        invest_trigger,
        reactivate_trigger,
        mothball_trigger,
        abandon_trigger,
        max_outer_iters,
    })
}
