//! Pindyck (1978, JPE) joint optimal extraction and reserve exploration with
//! reserve-dependent extraction costs and exploration depletion.
//!
//! Supports both the 4-state Pontryagin two-point boundary-value problem
//! $(R, X, \lambda_1, \lambda_2)$ and 2D tensor-product Chebyshev Bellman VFI.

use std::f64::consts::PI;

use crate::error::{HotellingError, Result};
use crate::hotelling::{DemandSpec, MarketStructure};
use crate::linalg::{
    norm_inf_unrolled4, solve_banded_lu_into, sum_sq_unrolled4, BandedLuWorkspace,
};
use crate::numerics::{
    brent_maximize, clenshaw_deriv_xi, clenshaw_eval, ChebyshevBasis, ChebyshevNodeKind,
    NeumaierSum,
};

/// Model parameters for Pindyck (1978) optimal extraction and exploration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PindyckParams {
    /// Initial proved reserves $R_0 > 0$.
    pub r0: f64,
    /// Initial cumulative discoveries $X_0 \ge 0$.
    pub x0: f64,
    /// Continuous-time discount rate $r > 0$.
    pub r: f64,
    /// Market inverse demand specification.
    pub demand: DemandSpec,
    /// Industry market structure (competitive or monopoly).
    pub market: MarketStructure,
    /// Base extraction unit cost floor $c_0 \ge 0$ in $C_1(R) = c_0 + c_r (R + \varepsilon_R)^{-\alpha_r}$.
    pub c0: f64,
    /// Reserve-depletion extraction cost scale $c_r > 0$.
    pub c_r: f64,
    /// Reserve-depletion cost exponent $\alpha_r > 0$ (Pindyck 1978 baseline: $1.0$).
    pub alpha_r: f64,
    /// Small regularization offset $\varepsilon_R \ge 0$ preventing division by zero at $R = 0$.
    pub eps_r: f64,
    /// Discovery production scale $m > 0$ in $f(w, X) = m w^\gamma e^{-\eta X}$.
    pub discovery_scale: f64,
    /// Exploratory effort elasticity $\gamma \in (0, 1)$.
    pub discovery_gamma: f64,
    /// Cumulative-discovery depletion rate $\eta > 0$.
    pub discovery_eta: f64,
    /// Linear exploration cost coefficient $a_w > 0$ in $C_2(w) = a_w w + \frac{1}{2} b_w w^2$.
    pub explore_cost_linear: f64,
    /// Quadratic exploration cost coefficient $b_w \ge 0$.
    pub explore_cost_quad: f64,
}

impl PindyckParams {
    /// Validate all Pindyck (1978) model parameters.
    pub fn validate(&self) -> Result<()> {
        HotellingError::check_positive("r0", self.r0)?;
        HotellingError::check_non_negative("x0", self.x0)?;
        HotellingError::check_positive("r", self.r)?;
        self.demand.validate(self.market)?;
        HotellingError::check_non_negative("c0", self.c0)?;
        HotellingError::check_positive("c_r", self.c_r)?;
        HotellingError::check_positive("alpha_r", self.alpha_r)?;
        HotellingError::check_non_negative("eps_r", self.eps_r)?;
        HotellingError::check_positive("discovery_scale", self.discovery_scale)?;
        if !self.discovery_gamma.is_finite()
            || self.discovery_gamma <= 0.0
            || self.discovery_gamma >= 1.0
        {
            return Err(HotellingError::invalid_param(
                "discovery_gamma",
                format!("must lie in (0, 1), got {}", self.discovery_gamma),
            ));
        }
        HotellingError::check_positive("discovery_eta", self.discovery_eta)?;
        HotellingError::check_positive("explore_cost_linear", self.explore_cost_linear)?;
        HotellingError::check_non_negative("explore_cost_quad", self.explore_cost_quad)?;
        Ok(())
    }

    /// Reserve-dependent unit extraction cost $C_1(R) = c_0 + c_r (R + \varepsilon_R)^{-\alpha_r}$.
    #[inline]
    pub fn unit_extraction_cost(&self, r_stock: f64) -> f64 {
        let base = (r_stock.max(0.0) + self.eps_r).max(1e-8);
        self.c0 + self.c_r * base.powf(-self.alpha_r)
    }

    /// Derivative $C_1'(R) = -\alpha_r c_r (R + \varepsilon_R)^{-\alpha_r - 1} < 0$.
    #[inline]
    pub fn d_unit_extraction_cost(&self, r_stock: f64) -> f64 {
        let base = (r_stock.max(0.0) + self.eps_r).max(1e-8);
        -self.alpha_r * self.c_r * base.powf(-self.alpha_r - 1.0)
    }

    /// Discovery production function $f(w, X) = m w^\gamma e^{-\eta X}$.
    #[inline]
    pub fn discovery_rate(&self, w: f64, x: f64) -> f64 {
        if w <= 0.0 {
            return 0.0;
        }
        self.discovery_scale * w.powf(self.discovery_gamma) * (-self.discovery_eta * x).exp()
    }

    /// Exploration cost $C_2(w) = a_w w + \frac{1}{2} b_w w^2$.
    #[inline]
    pub fn exploration_cost(&self, w: f64) -> f64 {
        let wp = w.max(0.0);
        self.explore_cost_linear * wp + 0.5 * self.explore_cost_quad * wp * wp
    }

    /// Solve static exploration FOC $a_w + b_w w = \mu m \gamma w^{\gamma - 1} e^{-\eta X}$
    /// for $w^* \ge 0$.
    pub fn optimal_exploration(&self, x: f64, mu: f64) -> f64 {
        if mu <= 0.0 {
            return 0.0;
        }
        let coeff =
            mu * self.discovery_scale * self.discovery_gamma * (-self.discovery_eta * x).exp();
        if coeff <= 0.0 || !coeff.is_finite() {
            return 0.0;
        }
        let g = self.discovery_gamma;
        if self.explore_cost_quad == 0.0 {
            return (coeff / self.explore_cost_linear).powf(1.0 / (1.0 - g));
        }
        // Solve a_w * w^{1-g} + b_w * w^{2-g} - coeff = 0 via safeguarded Newton-Raphson
        let w_lin = (coeff / self.explore_cost_linear).powf(1.0 / (1.0 - g));
        let w_quad = (coeff / self.explore_cost_quad).powf(1.0 / (2.0 - g));
        let mut w = w_lin.min(w_quad).max(1e-300);
        let p1 = 1.0 - g;
        let p2 = 2.0 - g;
        for _ in 0..32 {
            let wp1 = w.powf(p1);
            let wp2 = w * wp1;
            let f = self.explore_cost_linear * wp1 + self.explore_cost_quad * wp2 - coeff;
            if f.abs() <= 1e-14 * (1.0 + coeff) {
                break;
            }
            let fp = (self.explore_cost_linear * p1 * wp1 + self.explore_cost_quad * p2 * wp2) / w;
            let raw_next = w - f / fp;
            let w_next = if raw_next.is_finite() {
                raw_next.max(0.1 * w)
            } else {
                0.5 * w
            };
            if (w_next - w).abs() <= 1e-14 * (1.0 + w) {
                w = w_next;
                break;
            }
            w = w_next;
        }
        w
    }

    /// Solve static extraction FOC $W'(q) = C_1(R) + \lambda_1$.
    #[inline]
    pub fn optimal_extraction(&self, r_stock: f64, lambda1: f64) -> f64 {
        if r_stock <= 1e-10 {
            return 0.0;
        }
        let mc = self.unit_extraction_cost(r_stock) + lambda1;
        self.demand.invert_marginal_flow(self.market, mc)
    }
}

/// Configuration for the 4D Pontryagin BVP shooting solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PindyckBvpConfig {
    /// Planning horizon $T > 0$.
    pub horizon: f64,
    /// Number of RK4 integration steps.
    pub n_steps: usize,
    /// Terminal transversality residual tolerance.
    pub tol: f64,
    /// Maximum damped Newton shooting iterations.
    pub max_iter: usize,
}

impl Default for PindyckBvpConfig {
    fn default() -> Self {
        Self {
            horizon: 60.0,
            n_steps: 600,
            tol: 1e-10,
            max_iter: 100,
        }
    }
}

/// Optimal extraction, exploration, reserve, and price trajectories for Pindyck (1978).
#[derive(Debug, Clone, PartialEq)]
pub struct PindyckTrajectory {
    /// Time grid $t_0, \dots, t_{N}$.
    pub times: Vec<f64>,
    /// Proved reserves $R(t_k)$.
    pub reserves: Vec<f64>,
    /// Cumulative discoveries $X(t_k)$.
    pub cumulative_discoveries: Vec<f64>,
    /// Optimal extraction rate $q(t_k)$.
    pub extraction: Vec<f64>,
    /// Optimal exploratory effort $w(t_k)$.
    pub exploration_effort: Vec<f64>,
    /// Instantaneous reserve discovery rate $f(w(t_k), X(t_k))$.
    pub discovery_rate: Vec<f64>,
    /// Market price $P(t_k)$.
    pub prices: Vec<f64>,
    /// Reserve-dependent unit extraction cost $C_1(R(t_k))$.
    pub unit_extraction_cost: Vec<f64>,
    /// Reserve co-state (in-situ shadow price) $\lambda_1(t_k)$.
    pub lambda_reserves: Vec<f64>,
    /// Cumulative-discovery co-state $\lambda_2(t_k) \le 0$.
    pub lambda_discoveries: Vec<f64>,
    /// Net marginal value of a newly discovered unit $\mu(t_k) = \lambda_1(t_k) + \lambda_2(t_k)$.
    pub net_discovery_rent: Vec<f64>,
    /// Present discounted welfare (competitive) or profit (monopoly).
    pub present_value: f64,
    /// Time at which price reaches its interior minimum (characterizing U-shaped Pindyck prices).
    pub price_min_time: f64,
    /// `true` if price initially declines before rising (classic Pindyck U-shaped path).
    pub is_u_shaped_price: bool,
    /// Infinity norm of terminal BVP transversality residuals.
    pub bvp_residual_norm: f64,
    /// Newton shooting iterations performed.
    pub iterations: usize,
}

/// Configuration for 2D tensor-product Chebyshev Bellman VFI on $(R, X)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PindyckChebyshevConfig {
    /// Minimum reserve grid bound $R_{\min} > 0$.
    pub r_min: f64,
    /// Maximum reserve grid bound $R_{\max} > R_{\min}$.
    pub r_max: f64,
    /// Maximum cumulative discovery bound $X_{\max} > 0$.
    pub x_max: f64,
    /// Number of Chebyshev nodes in the $R$ dimension ($N_R \ge 4$).
    pub n_r: usize,
    /// Number of Chebyshev nodes in the $X$ dimension ($N_X \ge 4$).
    pub n_x: usize,
    /// Discrete time step $\Delta t > 0$.
    pub dt: f64,
    /// Value-function convergence tolerance.
    pub tol: f64,
    /// Maximum Bellman VFI iterations.
    pub max_iter: usize,
}

/// Output of 2D tensor-product Chebyshev Bellman VFI for Pindyck (1978).
#[derive(Debug, Clone, PartialEq)]
pub struct PindyckChebyshevSolution {
    /// Chebyshev nodes in reserve dimension $R$.
    pub r_nodes: Vec<f64>,
    /// Chebyshev nodes in cumulative discovery dimension $X$.
    pub x_nodes: Vec<f64>,
    /// Flattened $N_R \times N_X$ Chebyshev coefficient matrix $C$.
    pub coefficients: Vec<f64>,
    /// Flattened $N_R \times N_X$ nodal value function $V(R_i, X_j)$.
    pub value_grid: Vec<f64>,
    /// Flattened $N_R \times N_X$ optimal extraction policy $q^*(R_i, X_j)$.
    pub extraction_policy: Vec<f64>,
    /// Flattened $N_R \times N_X$ optimal exploratory effort policy $w^*(R_i, X_j)$.
    pub exploration_policy: Vec<f64>,
    /// Final infinity-norm Bellman residual.
    pub max_residual: f64,
    /// Iterations completed.
    pub iterations: usize,
}

impl PindyckChebyshevSolution {
    /// Evaluate the 2D Chebyshev value surface $\hat{V}(R, X)$ at any interior state $(R, X)$.
    pub fn evaluate_value(&self, r_val: f64, x_val: f64) -> Result<f64> {
        HotellingError::check_finite("r_val", r_val)?;
        HotellingError::check_finite("x_val", x_val)?;
        let n_r = self.r_nodes.len();
        let n_x = self.x_nodes.len();
        if n_r < 2 || n_x < 2 || self.coefficients.len() != n_r * n_x {
            return Err(HotellingError::InvalidDimension {
                expected: format!("{n_r}x{n_x} coefficient tensor"),
                actual: format!("{} coefficients", self.coefficients.len()),
            });
        }
        let basis_r = ChebyshevBasis::new(
            self.r_nodes[0],
            self.r_nodes[n_r - 1],
            n_r,
            ChebyshevNodeKind::Lobatto,
        )?;
        let basis_x = ChebyshevBasis::new(
            self.x_nodes[0],
            self.x_nodes[n_x - 1],
            n_x,
            ChebyshevNodeKind::Lobatto,
        )?;
        Ok(eval_chebyshev_2d(
            &self.coefficients,
            n_r,
            n_x,
            basis_r.to_xi(r_val),
            basis_x.to_xi(x_val),
        ))
    }

    /// Evaluate the marginal shadow values $(\partial \hat{V}/\partial R, \partial \hat{V}/\partial X)$
    /// of proved reserves and cumulative discoveries at $(R, X)$.
    pub fn evaluate_shadow_rents(&self, r_val: f64, x_val: f64) -> Result<(f64, f64)> {
        HotellingError::check_finite("r_val", r_val)?;
        HotellingError::check_finite("x_val", x_val)?;
        let n_r = self.r_nodes.len();
        let n_x = self.x_nodes.len();
        if n_r < 2 || n_x < 2 || self.coefficients.len() != n_r * n_x {
            return Err(HotellingError::InvalidDimension {
                expected: format!("{n_r}x{n_x} coefficient tensor"),
                actual: format!("{} coefficients", self.coefficients.len()),
            });
        }
        let basis_r = ChebyshevBasis::new(
            self.r_nodes[0],
            self.r_nodes[n_r - 1],
            n_r,
            ChebyshevNodeKind::Lobatto,
        )?;
        let basis_x = ChebyshevBasis::new(
            self.x_nodes[0],
            self.x_nodes[n_x - 1],
            n_x,
            ChebyshevNodeKind::Lobatto,
        )?;
        Ok(eval_chebyshev_2d_grad(
            &self.coefficients,
            &basis_r,
            &basis_x,
            r_val,
            x_val,
        ))
    }
}

/// Evaluate the 4-state Pindyck Pontryagin ODE RHS $F(z) = (\dot{R}, \dot{X}, \dot{\lambda}_1, \dot{\lambda}_2)$.
#[inline]
fn pindyck_rhs(params: &PindyckParams, z: &[f64; 4]) -> [f64; 4] {
    let r_safe = z[0].max(1e-7);
    let x_safe = z[1].max(0.0);
    let lam1 = z[2];
    let lam2 = z[3];
    let q = params.optimal_extraction(r_safe, lam1);
    let mu = lam1 + lam2;
    let w = params.optimal_exploration(x_safe, mu);
    let disc_rate = params.discovery_rate(w, x_safe);

    [
        disc_rate - q,
        disc_rate,
        params.r * lam1 + params.d_unit_extraction_cost(r_safe) * q,
        params.r * lam2 + params.discovery_eta * mu * disc_rate,
    ]
}

/// Evaluate central-difference $4 \times 4$ Jacobian of the Pindyck ODE RHS $F(z)$.
fn pindyck_rhs_jacobian(params: &PindyckParams, z: &[f64; 4]) -> [[f64; 4]; 4] {
    let mut jac = [[0.0_f64; 4]; 4];
    for col in 0..4 {
        let h = 1e-6 * (1.0 + z[col].abs());
        let mut zp = *z;
        let mut zm = *z;
        zp[col] += h;
        zm[col] -= h;
        let fp = pindyck_rhs(params, &zp);
        let fm = pindyck_rhs(params, &zm);
        let inv_2h = 0.5 / h;
        for row in 0..4 {
            jac[row][col] = (fp[row] - fm[row]) * inv_2h;
        }
    }
    jac
}

/// Instantaneous net welfare / profit flow at state $z = (R, X, \lambda_1, \lambda_2)$.
#[inline]
fn pindyck_flow(params: &PindyckParams, z: &[f64; 4]) -> f64 {
    let r_safe = z[0].max(1e-7);
    let x_safe = z[1].max(0.0);
    let q = params.optimal_extraction(r_safe, z[2]);
    let w = params.optimal_exploration(x_safe, z[2] + z[3]);
    params.demand.gross_flow(params.market, q)
        - params.unit_extraction_cost(r_safe) * q
        - params.exploration_cost(w)
}

/// Construct a smooth endpoint-clustered time grid on `[0, horizon]` with `n_steps + 1` nodes.
/// Blending linear spacing with cosine clustering resolves both the initial exploration surge
/// near $t = 0$ and the terminal turnpike boundary layer near $t = T$ without increasing $N$.
fn build_graded_time_grid(horizon: f64, n_steps: usize) -> Vec<f64> {
    let mut times = Vec::with_capacity(n_steps + 1);
    for k in 0..=n_steps {
        let s = (k as f64) / (n_steps as f64);
        let mapped = 0.2 * s + 0.8 * 0.5 * (1.0 - (PI * s).cos());
        times.push(horizon * mapped);
    }
    times[0] = 0.0;
    times[n_steps] = horizon;
    times
}

/// Globally stable Forward-Backward Sweep (FBS) damping co-states $(\lambda_1, \lambda_2)$
/// with exact exponential backward integration on arbitrary strictly increasing time grid `times`.
fn forward_backward_sweep_seed(params: &PindyckParams, times: &[f64]) -> Vec<[f64; 4]> {
    let m = times.len();
    let n_steps = m - 1;
    let horizon = times[n_steps];

    let choke = params.demand.effective_choke_price();
    let c_init = params.unit_extraction_cost(params.r0);
    let margin = if choke.is_finite() {
        (choke - c_init).max(1.0)
    } else {
        c_init.max(10.0)
    };

    let mut r_path = vec![params.r0; m];
    let mut x_path = vec![params.x0; m];
    let mut q_path = vec![0.0; m];
    let mut w_path = vec![0.0; m];
    let mut l1_path = vec![0.0; m];
    let mut l2_path = vec![0.0; m];
    let mut l1_back = vec![0.0; m];
    let mut l2_back = vec![0.0; m];

    for k in 0..m {
        let frac = 1.0 - times[k] / horizon.max(1e-12);
        l1_path[k] = 0.5 * margin * frac;
        l2_path[k] = -0.25 * margin * frac;
    }

    let mut omega = 0.25_f64;
    let mut prev_diff = f64::INFINITY;

    for _sweep in 0..800 {
        r_path[0] = params.r0;
        x_path[0] = params.x0;
        for k in 0..n_steps {
            let h = times[k + 1] - times[k];
            let rk = r_path[k];
            let xk = x_path[k];
            let l1_0 = l1_path[k];
            let l1_1 = l1_path[k + 1];
            let l1_m = 0.5 * (l1_0 + l1_1);
            let mu_0 = l1_0 + l2_path[k];
            let mu_1 = l1_1 + l2_path[k + 1];
            let mu_m = 0.5 * (mu_0 + mu_1);

            let eval_rx = |rv: f64, xv: f64, l1v: f64, muv: f64| -> (f64, f64) {
                let rs = rv.max(1e-7);
                let xs = xv.max(0.0);
                let qv = params.optimal_extraction(rs, l1v);
                let wv = params.optimal_exploration(xs, muv);
                let fv = params.discovery_rate(wv, xs);
                (fv - qv, fv)
            };

            let (k1_r, k1_x) = eval_rx(rk, xk, l1_0, mu_0);
            let (k2_r, k2_x) = eval_rx(rk + 0.5 * h * k1_r, xk + 0.5 * h * k1_x, l1_m, mu_m);
            let (k3_r, k3_x) = eval_rx(rk + 0.5 * h * k2_r, xk + 0.5 * h * k2_x, l1_m, mu_m);
            let (k4_r, k4_x) = eval_rx(rk + h * k3_r, xk + h * k3_x, l1_1, mu_1);

            r_path[k + 1] = (rk + (h / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)).max(1e-6);
            x_path[k + 1] = (xk + (h / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)).max(0.0);
        }

        for k in 0..m {
            q_path[k] = params.optimal_extraction(r_path[k], l1_path[k]);
            w_path[k] = params.optimal_exploration(x_path[k], l1_path[k] + l2_path[k]);
        }

        l1_back[n_steps] = 0.0;
        l2_back[n_steps] = 0.0;
        for k in (0..n_steps).rev() {
            let h = times[k + 1] - times[k];
            let exp_rh = (-params.r * h).exp();
            let phi_r = (1.0 - exp_rh) / params.r;
            let src1 = -0.5
                * (params.d_unit_extraction_cost(r_path[k + 1]) * q_path[k + 1]
                    + params.d_unit_extraction_cost(r_path[k]) * q_path[k]);
            l1_back[k] = exp_rh * l1_back[k + 1] + phi_r * src1;

            let f1 = params.discovery_rate(w_path[k + 1], x_path[k + 1]);
            let f0 = params.discovery_rate(w_path[k], x_path[k]);
            let f_avg = 0.5 * (f0 + f1);
            let a_bar = params.r + params.discovery_eta * f_avg;
            let exp_ah = (-a_bar * h).exp();
            let phi_a = if a_bar > 1e-12 {
                (1.0 - exp_ah) / a_bar
            } else {
                h
            };
            let l1_avg = 0.5 * (l1_back[k] + l1_back[k + 1]);
            l2_back[k] = exp_ah * l2_back[k + 1] - phi_a * params.discovery_eta * f_avg * l1_avg;
        }

        let mut max_rel_diff = 0.0_f64;
        for k in 0..m {
            let d1 = (l1_back[k] - l1_path[k]).abs() / (1.0 + l1_path[k].abs());
            let d2 = (l2_back[k] - l2_path[k]).abs() / (1.0 + l2_path[k].abs());
            max_rel_diff = max_rel_diff.max(d1).max(d2);
        }
        if max_rel_diff > 1.02 * prev_diff {
            omega = (omega * 0.65).max(0.02);
        } else if max_rel_diff < 0.95 * prev_diff {
            omega = (omega * 1.05).min(0.45);
        }
        prev_diff = max_rel_diff;

        for k in 0..m {
            l1_path[k] = (1.0 - omega) * l1_path[k] + omega * l1_back[k];
            l2_path[k] = (1.0 - omega) * l2_path[k] + omega * l2_back[k];
        }
        if max_rel_diff < 1e-8 {
            break;
        }
    }

    (0..m)
        .map(|k| [r_path[k], x_path[k], l1_path[k], l2_path[k]])
        .collect()
}

/// Evaluate the 4th-order Hermite-Simpson (Lobatto IIIA) collocation residual
/// into caller-provided `res` using rolling node states (zero heap allocations).
fn eval_hermite_simpson_residual_into(
    params: &PindyckParams,
    u: &[f64],
    times: &[f64],
    res: &mut [f64],
) -> Result<()> {
    let n_steps = times.len() - 1;
    let z0 = [u[0], u[1], u[2], u[3]];
    if !z0[0].is_finite() || z0[0] <= 1e-7 {
        return Err(HotellingError::DomainError {
            message: String::from("non-positive or non-finite reserve node in Pindyck BVP"),
        });
    }
    let mut fk = pindyck_rhs(params, &z0);

    res[0] = u[0] - params.r0;
    res[1] = u[1] - params.x0;

    for k in 0..n_steps {
        let base_k = 4 * k;
        let base_k1 = base_k + 4;
        let zk1 = [u[base_k1], u[base_k1 + 1], u[base_k1 + 2], u[base_k1 + 3]];
        if !zk1[0].is_finite() || zk1[0] <= 1e-7 {
            return Err(HotellingError::DomainError {
                message: String::from("non-positive or non-finite reserve node in Pindyck BVP"),
            });
        }
        let fk1 = pindyck_rhs(params, &zk1);
        let h = times[k + 1] - times[k];
        let h_over_8 = 0.125 * h;
        let h_over_6 = h / 6.0;
        let zm = [
            0.5 * (u[base_k] + u[base_k1]) + h_over_8 * (fk[0] - fk1[0]),
            0.5 * (u[base_k + 1] + u[base_k1 + 1]) + h_over_8 * (fk[1] - fk1[1]),
            0.5 * (u[base_k + 2] + u[base_k1 + 2]) + h_over_8 * (fk[2] - fk1[2]),
            0.5 * (u[base_k + 3] + u[base_k1 + 3]) + h_over_8 * (fk[3] - fk1[3]),
        ];
        let fm = pindyck_rhs(params, &zm);
        let row_base = 2 + 4 * k;
        for c in 0..4 {
            res[row_base + c] =
                u[base_k1 + c] - u[base_k + c] - h_over_6 * (fk[c] + 4.0 * fm[c] + fk1[c]);
        }
        fk = fk1;
    }

    res[4 * n_steps + 2] = u[4 * n_steps + 2];
    res[4 * n_steps + 3] = u[4 * n_steps + 3];
    Ok(())
}

/// Assemble the exact banded Jacobian (`kl = 5, ku = 5`, $O(N)$ storage & time)
/// into caller-provided `band` using rolling node evaluations (zero heap allocations).
fn eval_hermite_simpson_banded_jacobian_into(
    params: &PindyckParams,
    u: &[f64],
    times: &[f64],
    band: &mut [f64],
) {
    let n_steps = times.len() - 1;
    let kl = 5usize;
    let ku = 5usize;
    let stride = kl + ku + 1;
    band.fill(0.0);

    let set_band = |buf: &mut [f64], row: usize, col: usize, val: f64| {
        buf[row * stride + (col + kl - row)] = val;
    };

    let z0 = [u[0], u[1], u[2], u[3]];
    let mut fk = pindyck_rhs(params, &z0);
    let mut jk = pindyck_rhs_jacobian(params, &z0);

    set_band(band, 0, 0, 1.0);
    set_band(band, 1, 1, 1.0);

    for k in 0..n_steps {
        let h = times[k + 1] - times[k];
        let h_over_8 = 0.125 * h;
        let h_over_6 = h / 6.0;
        let two_h_over_3 = (2.0 / 3.0) * h;

        let col_k = 4 * k;
        let col_k1 = col_k + 4;
        let zk1 = [u[col_k1], u[col_k1 + 1], u[col_k1 + 2], u[col_k1 + 3]];
        let fk1 = pindyck_rhs(params, &zk1);
        let jk1 = pindyck_rhs_jacobian(params, &zk1);

        let zm = [
            0.5 * (u[col_k] + u[col_k1]) + h_over_8 * (fk[0] - fk1[0]),
            0.5 * (u[col_k + 1] + u[col_k1 + 1]) + h_over_8 * (fk[1] - fk1[1]),
            0.5 * (u[col_k + 2] + u[col_k1 + 2]) + h_over_8 * (fk[2] - fk1[2]),
            0.5 * (u[col_k + 3] + u[col_k1 + 3]) + h_over_8 * (fk[3] - fk1[3]),
        ];
        let jm = pindyck_rhs_jacobian(params, &zm);
        let row_base = 2 + 4 * k;

        for r in 0..4 {
            for c in 0..4 {
                let jm_jk = jm[r][0] * jk[0][c]
                    + jm[r][1] * jk[1][c]
                    + jm[r][2] * jk[2][c]
                    + jm[r][3] * jk[3][c];
                let jm_jk1 = jm[r][0] * jk1[0][c]
                    + jm[r][1] * jk1[1][c]
                    + jm[r][2] * jk1[2][c]
                    + jm[r][3] * jk1[3][c];
                let eye = if r == c { 1.0 } else { 0.0 };
                let a_rc =
                    -eye - h_over_6 * jk[r][c] - two_h_over_3 * (0.5 * jm[r][c] + h_over_8 * jm_jk);
                let b_rc = eye
                    - h_over_6 * jk1[r][c]
                    - two_h_over_3 * (0.5 * jm[r][c] - h_over_8 * jm_jk1);
                set_band(band, row_base + r, col_k + c, a_rc);
                set_band(band, row_base + r, col_k1 + c, b_rc);
            }
        }
        fk = fk1;
        jk = jk1;
    }

    set_band(band, 4 * n_steps + 2, 4 * n_steps + 2, 1.0);
    set_band(band, 4 * n_steps + 3, 4 * n_steps + 3, 1.0);
}

/// Solve the 4th-order Hermite-Simpson collocation system via banded Newton-Raphson
/// reusing flat buffers across all iterations (zero inner-loop allocations).
fn solve_hermite_simpson_newton(
    params: &PindyckParams,
    u_init: &[f64],
    times: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, f64, usize)> {
    let n_vars = 4 * times.len();
    let stride = 11usize; // kl=5, ku=5
    let mut u = u_init.to_vec();
    let mut res = vec![0.0_f64; n_vars];
    let mut res_next = vec![0.0_f64; n_vars];
    let mut neg_res = vec![0.0_f64; n_vars];
    let mut du = vec![0.0_f64; n_vars];
    let mut u_next = vec![0.0_f64; n_vars];
    let mut band_jac = vec![0.0_f64; n_vars * stride];
    let mut band_ws = BandedLuWorkspace::new();

    eval_hermite_simpson_residual_into(params, &u, times, &mut res)?;
    if !res.iter().all(|v| v.is_finite()) {
        return Err(HotellingError::DomainError {
            message: String::from("non-finite initial residual in pindyck_bvp_collocation"),
        });
    }
    let mut res_norm = norm_inf_unrolled4(&res);
    let mut iterations = 0usize;

    if res_norm <= tol {
        return Ok((u, res_norm, 0));
    }

    for iter in 1..=max_iter {
        iterations = iter;
        eval_hermite_simpson_banded_jacobian_into(params, &u, times, &mut band_jac);
        for i in 0..n_vars {
            neg_res[i] = -res[i];
        }
        solve_banded_lu_into(n_vars, 5, 5, &band_jac, &neg_res, &mut band_ws, &mut du)?;

        let merit0 = 0.5 * sum_sq_unrolled4(&res);
        let mut step = 1.0_f64;
        let mut accepted = false;
        let mut norm_next = f64::INFINITY;

        for _ in 0..30 {
            for i in 0..n_vars {
                u_next[i] = u[i] + step * du[i];
            }
            if eval_hermite_simpson_residual_into(params, &u_next, times, &mut res_next).is_ok()
                && res_next.iter().all(|v| v.is_finite())
            {
                let merit1 = 0.5 * sum_sq_unrolled4(&res_next);
                let cn = norm_inf_unrolled4(&res_next);
                if merit1 <= (1.0 - 1e-4 * step) * merit0 || cn < res_norm {
                    norm_next = cn;
                    accepted = true;
                    break;
                }
            }
            step *= 0.5;
        }

        if !accepted {
            return Err(HotellingError::ConvergenceFailure {
                algorithm: String::from("pindyck_bvp_collocation"),
                iterations,
                residual: res_norm,
            });
        }

        let step_norm = step * norm_inf_unrolled4(&du);
        u.copy_from_slice(&u_next);
        std::mem::swap(&mut res, &mut res_next);
        res_norm = norm_next;

        if res_norm <= tol || (step_norm <= tol && res_norm <= 1e2 * tol) {
            return Ok((u, res_norm, iterations));
        }
    }

    Err(HotellingError::ConvergenceFailure {
        algorithm: String::from("pindyck_bvp_collocation"),
        iterations,
        residual: res_norm,
    })
}

/// Resample a collocation state vector from `n_old + 1` nodes onto `n_new + 1` nodes
/// via linear interpolation along the normalized index coordinate $s \in [0, 1]$.
fn resample_collocation_vec(u_old: &[f64], n_old: usize, n_new: usize) -> Vec<f64> {
    if n_old == n_new {
        return u_old.to_vec();
    }
    let mut out = Vec::with_capacity(4 * (n_new + 1));
    for k in 0..=n_new {
        let pos = ((k as f64) / (n_new as f64)) * (n_old as f64);
        let i = (pos.floor() as usize).min(n_old - 1);
        let frac = (pos - (i as f64)).clamp(0.0, 1.0);
        for c in 0..4 {
            let v0 = u_old[4 * i + c];
            let v1 = u_old[4 * (i + 1) + c];
            out.push((1.0 - frac) * v0 + frac * v1);
        }
    }
    out
}

/// Solve Pindyck (1978) joint extraction and exploration via the A-stable
/// 4th-order Hermite-Simpson (Lobatto IIIA) two-point boundary-value collocation
/// solver with $O(N)$ banded Newton-Raphson on an endpoint-clustered time mesh
/// and adaptive horizon continuation.
pub fn solve_pindyck_bvp(
    params: &PindyckParams,
    config: &PindyckBvpConfig,
) -> Result<PindyckTrajectory> {
    params.validate()?;
    HotellingError::check_positive("config.horizon", config.horizon)?;
    HotellingError::check_positive("config.tol", config.tol)?;
    if config.n_steps < 10 {
        return Err(HotellingError::invalid_param(
            "config.n_steps",
            "must be >= 10",
        ));
    }

    let n_steps = config.n_steps;
    let m = n_steps + 1;

    // Seed with A-stable Forward-Backward Sweep on an initial moderate horizon
    let h_seed_cap = (1.0 / params.r).clamp(8.0, 20.0);
    let mut cur_h = config.horizon.min(h_seed_cap);
    let mut cur_steps = if cur_h < config.horizon {
        ((n_steps as f64 * (cur_h / config.horizon)).ceil() as usize).clamp(120, n_steps)
    } else {
        n_steps
    };
    let mut cur_times = build_graded_time_grid(cur_h, cur_steps);

    let fbs_path = forward_backward_sweep_seed(params, &cur_times);
    let mut u_seed = Vec::with_capacity(4 * (cur_steps + 1));
    for st in &fbs_path {
        u_seed.extend_from_slice(st);
    }

    let stage_tol = if cur_h < config.horizon {
        config.tol.max(1e-9)
    } else {
        config.tol
    };
    let (mut u, mut res_norm, mut total_iters) =
        solve_hermite_simpson_newton(params, &u_seed, &cur_times, stage_tol, config.max_iter)?;

    // Adaptive horizon continuation in banded Hermite-Simpson collocation up to config.horizon
    let mut growth = 1.6_f64;
    let mut cont_stages = 0usize;
    while cur_h < config.horizon - 1e-12 {
        cont_stages += 1;
        if cont_stages > 40 {
            return Err(HotellingError::ConvergenceFailure {
                algorithm: String::from("pindyck_bvp_collocation"),
                iterations: total_iters,
                residual: res_norm,
            });
        }
        let next_h = (cur_h * growth).min(config.horizon);
        let is_final = (next_h - config.horizon).abs() <= 1e-12;
        let next_steps = if is_final {
            n_steps
        } else {
            ((n_steps as f64 * (next_h / config.horizon)).ceil() as usize).clamp(160, n_steps)
        };
        let next_times = build_graded_time_grid(next_h, next_steps);
        let u_guess = resample_collocation_vec(&u, cur_steps, next_steps);
        let tol_here = if is_final {
            config.tol
        } else {
            config.tol.max(1e-9)
        };

        match solve_hermite_simpson_newton(params, &u_guess, &next_times, tol_here, config.max_iter)
        {
            Ok((u_sol, rn, it)) => {
                u = u_sol;
                res_norm = rn;
                total_iters += it;
                cur_h = next_h;
                cur_steps = next_steps;
                cur_times = next_times;
                growth = (growth * 1.15).min(2.0);
            }
            Err(_) => {
                growth = 1.0 + 0.5 * (growth - 1.0);
                if growth < 1.02 {
                    return Err(HotellingError::ConvergenceFailure {
                        algorithm: String::from("pindyck_bvp_collocation"),
                        iterations: total_iters,
                        residual: res_norm,
                    });
                }
            }
        }
    }
    let iterations = total_iters;
    let times = cur_times;

    let mut reserves = Vec::with_capacity(m);
    let mut cumulative_discoveries = Vec::with_capacity(m);
    let mut extraction = Vec::with_capacity(m);
    let mut exploration_effort = Vec::with_capacity(m);
    let mut discovery_rate = Vec::with_capacity(m);
    let mut prices = Vec::with_capacity(m);
    let mut unit_extraction_cost = Vec::with_capacity(m);
    let mut lambda_reserves = Vec::with_capacity(m);
    let mut lambda_discoveries = Vec::with_capacity(m);
    let mut net_discovery_rent = Vec::with_capacity(m);

    for k in 0..m {
        let r_s = u[4 * k].max(0.0);
        let x_c = u[4 * k + 1].max(0.0);
        let l1 = u[4 * k + 2];
        let l2 = u[4 * k + 3];
        let mu = l1 + l2;
        let q = params.optimal_extraction(r_s, l1);
        let w = params.optimal_exploration(x_c, mu);
        let f_disc = params.discovery_rate(w, x_c);
        let p = params.demand.price(q);
        let c1 = params.unit_extraction_cost(r_s);

        reserves.push(r_s);
        cumulative_discoveries.push(x_c);
        extraction.push(q);
        exploration_effort.push(w);
        discovery_rate.push(f_disc);
        prices.push(p);
        unit_extraction_cost.push(c1);
        lambda_reserves.push(l1);
        lambda_discoveries.push(l2);
        net_discovery_rent.push(mu);
    }

    // 4th-order Simpson quadrature for discounted present value using exact Hermite midpoints
    let mut pv_acc = NeumaierSum::new();
    for k in 0..n_steps {
        let t0 = times[k];
        let t1 = times[k + 1];
        let h = t1 - t0;
        let tm = 0.5 * (t0 + t1);
        let h_over_8 = 0.125 * h;
        let h_over_6 = h / 6.0;
        let z0 = [u[4 * k], u[4 * k + 1], u[4 * k + 2], u[4 * k + 3]];
        let z1 = [
            u[4 * (k + 1)],
            u[4 * (k + 1) + 1],
            u[4 * (k + 1) + 2],
            u[4 * (k + 1) + 3],
        ];
        let f0 = pindyck_rhs(params, &z0);
        let f1 = pindyck_rhs(params, &z1);
        let mut zm = [0.0_f64; 4];
        for c in 0..4 {
            zm[c] = 0.5 * (z0[c] + z1[c]) + h_over_8 * (f0[c] - f1[c]);
        }
        let g0 = (-params.r * t0).exp() * pindyck_flow(params, &z0);
        let gm = (-params.r * tm).exp() * pindyck_flow(params, &zm);
        let g1 = (-params.r * t1).exp() * pindyck_flow(params, &z1);
        pv_acc.add(h_over_6 * (g0 + 4.0 * gm + g1));
    }
    let present_value = pv_acc.total();

    // Locate minimum price along trajectory to detect Pindyck U-shaped path
    let mut min_idx = 0usize;
    let mut min_price = f64::INFINITY;
    for (idx, &p) in prices.iter().enumerate() {
        if p < min_price {
            min_price = p;
            min_idx = idx;
        }
    }
    let price_min_time = times[min_idx];
    let last_price = prices.last().copied().unwrap_or(min_price);
    let is_u_shaped_price = min_idx > 0
        && min_idx + 1 < m
        && min_price < prices[0] - 1e-6 * (1.0 + prices[0].abs())
        && min_price < last_price - 1e-6 * (1.0 + last_price.abs());

    Ok(PindyckTrajectory {
        times,
        reserves,
        cumulative_discoveries,
        extraction,
        exploration_effort,
        discovery_rate,
        prices,
        unit_extraction_cost,
        lambda_reserves,
        lambda_discoveries,
        net_discovery_rent,
        present_value,
        price_min_time,
        is_u_shaped_price,
        bvp_residual_norm: res_norm,
        iterations,
    })
}

/// Evaluate 2D Chebyshev expansion $\sum_{i,j} C_{ij} T_i(\xi_R) T_j(\xi_X)$ in $O(N_R N_X)$
/// using stack storage for $N_R \le 64$ (zero heap allocations in inner optimization loops).
#[inline]
fn eval_chebyshev_2d(coeffs: &[f64], n_r: usize, n_x: usize, xi_r: f64, xi_x: f64) -> f64 {
    if n_r <= 64 {
        let mut stack_buf = [0.0_f64; 64];
        for (i, slot) in stack_buf.iter_mut().enumerate().take(n_r) {
            *slot = clenshaw_eval(&coeffs[i * n_x..(i + 1) * n_x], xi_x);
        }
        clenshaw_eval(&stack_buf[..n_r], xi_r)
    } else {
        let mut row_vals = vec![0.0; n_r];
        for (i, slot) in row_vals.iter_mut().enumerate().take(n_r) {
            *slot = clenshaw_eval(&coeffs[i * n_x..(i + 1) * n_x], xi_x);
        }
        clenshaw_eval(&row_vals, xi_r)
    }
}

/// Evaluate $(\partial \hat{V}/\partial R, \partial \hat{V}/\partial X)$ of the 2D Chebyshev surface.
fn eval_chebyshev_2d_grad(
    coeffs: &[f64],
    basis_r: &ChebyshevBasis,
    basis_x: &ChebyshevBasis,
    r_val: f64,
    x_val: f64,
) -> (f64, f64) {
    let n_r = basis_r.n_nodes;
    let n_x = basis_x.n_nodes;
    let xi_r = basis_r.to_xi(r_val);
    let xi_x = basis_x.to_xi(x_val);

    let mut row_vals = vec![0.0; n_r];
    let mut row_dx = vec![0.0; n_r];
    for i in 0..n_r {
        let slice = &coeffs[i * n_x..(i + 1) * n_x];
        row_vals[i] = clenshaw_eval(slice, xi_x);
        row_dx[i] = clenshaw_deriv_xi(slice, xi_x);
    }
    let dv_dr = clenshaw_deriv_xi(&row_vals, xi_r) * (2.0 / (basis_r.upper - basis_r.lower));
    let dv_dx = clenshaw_eval(&row_dx, xi_r) * (2.0 / (basis_x.upper - basis_x.lower));
    (dv_dr, dv_dx)
}

/// Fit 2D Chebyshev coefficient matrix $C$ ($N_R \times N_X$) via separable Kronecker
/// DCT-I passes reusing caller-owned scratch buffers (zero inner allocations).
fn fit_chebyshev_2d_into(
    values: &[f64],
    basis_r: &ChebyshevBasis,
    basis_x: &ChebyshevBasis,
    tmp: &mut [f64],
    col_in: &mut [f64],
    col_out: &mut [f64],
    coeffs: &mut [f64],
) -> Result<()> {
    let n_r = basis_r.n_nodes;
    let n_x = basis_x.n_nodes;

    for i in 0..n_r {
        basis_x.fit_coefficients_into(
            &values[i * n_x..(i + 1) * n_x],
            &mut tmp[i * n_x..(i + 1) * n_x],
        )?;
    }

    for j in 0..n_x {
        for i in 0..n_r {
            col_in[i] = tmp[i * n_x + j];
        }
        basis_r.fit_coefficients_into(col_in, col_out)?;
        for i in 0..n_r {
            coeffs[i * n_x + j] = col_out[i];
        }
    }
    Ok(())
}

/// Solve Pindyck (1978) via 2D tensor-product Chebyshev Bellman Value Function
/// Iteration exploiting Kronecker-factored coefficient updates.
pub fn solve_pindyck_chebyshev(
    params: &PindyckParams,
    config: &PindyckChebyshevConfig,
) -> Result<PindyckChebyshevSolution> {
    params.validate()?;
    HotellingError::check_positive("config.r_min", config.r_min)?;
    HotellingError::check_positive("config.r_max", config.r_max)?;
    HotellingError::check_positive("config.x_max", config.x_max)?;
    HotellingError::check_positive("config.dt", config.dt)?;
    HotellingError::check_positive("config.tol", config.tol)?;
    if config.r_max <= config.r_min {
        return Err(HotellingError::invalid_param(
            "config.r_max",
            "must exceed config.r_min",
        ));
    }
    if config.n_r < 4 || config.n_x < 4 {
        return Err(HotellingError::invalid_param(
            "config.n_r/n_x",
            "Chebyshev grid sizes must be >= 4 in each dimension",
        ));
    }

    let basis_r = ChebyshevBasis::new(
        config.r_min,
        config.r_max,
        config.n_r,
        ChebyshevNodeKind::Lobatto,
    )?;
    let basis_x = ChebyshevBasis::new(0.0, config.x_max, config.n_x, ChebyshevNodeKind::Lobatto)?;

    let n_r = config.n_r;
    let n_x = config.n_x;
    let dt = config.dt;
    let beta = (-params.r * dt).exp();

    let q_sat = match params.demand {
        DemandSpec::Linear { a, b, .. } => a / b,
        DemandSpec::Isoelastic { .. } => config.r_max / dt,
    };

    // Upper bound on exploratory effort from static choke margin
    let choke = params.demand.effective_choke_price();
    let mu_cap = if choke.is_finite() {
        choke
    } else {
        params.unit_extraction_cost(config.r_min) * 5.0
    };
    let w_cap = params.optimal_exploration(0.0, mu_cap).max(1.0) * 1.5;

    let mut value_grid = vec![0.0; n_r * n_x];
    let mut extraction_policy = vec![0.0; n_r * n_x];
    let mut exploration_policy = vec![0.0; n_r * n_x];

    // Initialize value grid with static one-period myopic surplus
    for i in 0..n_r {
        let r_i = basis_r.x_nodes[i];
        let q0 = params
            .optimal_extraction(r_i, 0.0)
            .min((r_i - config.r_min).max(0.0) / dt);
        let flow0 = (params.demand.gross_flow(params.market, q0)
            - params.unit_extraction_cost(r_i) * q0)
            .max(0.0);
        for j in 0..n_x {
            value_grid[i * n_x + j] = flow0 * dt;
        }
    }

    let grid_len = n_r * n_x;
    let mut coeffs = vec![0.0_f64; grid_len];
    let mut coeffs_howard = vec![0.0_f64; grid_len];
    let mut v_bell = vec![0.0_f64; grid_len];
    let mut v_howard = vec![0.0_f64; grid_len];
    let mut v_h_next = vec![0.0_f64; grid_len];
    let mut flow_dt_pol = vec![0.0_f64; grid_len];
    let mut xi_r_pol = vec![0.0_f64; grid_len];
    let mut xi_x_pol = vec![0.0_f64; grid_len];
    let mut fit_tmp = vec![0.0_f64; grid_len];
    let mut fit_col_in = vec![0.0_f64; n_r];
    let mut fit_col_out = vec![0.0_f64; n_r];

    fit_chebyshev_2d_into(
        &value_grid,
        &basis_r,
        &basis_x,
        &mut fit_tmp,
        &mut fit_col_in,
        &mut fit_col_out,
        &mut coeffs,
    )?;
    let mut max_residual = f64::INFINITY;
    let mut iterations = 0usize;

    for iter in 1..=config.max_iter {
        iterations = iter;
        for i in 0..n_r {
            let r_i = basis_r.x_nodes[i];
            let c1 = params.unit_extraction_cost(r_i);
            for j in 0..n_x {
                let x_j = basis_x.x_nodes[j];
                let idx = i * n_x + j;

                let eval_bellman_qw = |q: f64, w: f64| -> f64 {
                    let disc = params.discovery_rate(w, x_j);
                    let r_new = (r_i + (disc - q) * dt).clamp(config.r_min, config.r_max);
                    let x_new = (x_j + disc * dt).clamp(0.0, config.x_max);
                    let flow = params.demand.gross_flow(params.market, q)
                        - c1 * q
                        - params.exploration_cost(w);
                    let cont = eval_chebyshev_2d(
                        &coeffs,
                        n_r,
                        n_x,
                        basis_r.to_xi(r_new),
                        basis_x.to_xi(x_new),
                    );
                    flow * dt + beta * cont
                };

                let disc_cap_x = ((config.x_max - x_j).max(0.0)) / dt;
                let disc_cap_r = q_sat + ((config.r_max - r_i).max(0.0)) / dt;
                let disc_max = disc_cap_x.min(disc_cap_r);
                let scale_x = params.discovery_scale * (-params.discovery_eta * x_j).exp();
                let w_hi = if disc_max <= 1e-14 || scale_x <= 1e-15 {
                    0.0
                } else {
                    (disc_max / scale_x)
                        .powf(1.0 / params.discovery_gamma)
                        .min(w_cap)
                };

                let best_q_for_w = |w: f64| -> Result<(f64, f64)> {
                    let disc = params.discovery_rate(w, x_j);
                    let q_lo = (disc - (config.r_max - r_i).max(0.0) / dt).max(0.0);
                    let q_hi = (disc + (r_i - config.r_min).max(0.0) / dt).min(q_sat);
                    if q_hi <= q_lo + 1e-13 {
                        let q_fixed = q_lo.min(q_hi).max(0.0);
                        Ok((q_fixed, eval_bellman_qw(q_fixed, w)))
                    } else {
                        brent_maximize(q_lo, q_hi, 1e-9, 36, |q| eval_bellman_qw(q, w))
                    }
                };

                let (q_star, w_star, best_val) = if w_hi <= 1e-13 {
                    let (q_opt, v_opt) = best_q_for_w(0.0)?;
                    (q_opt, 0.0, v_opt)
                } else {
                    let (w_opt, _) = brent_maximize(0.0, w_hi, 1e-8, 36, |w| {
                        best_q_for_w(w).map_or(f64::NEG_INFINITY, |(_, val)| val)
                    })?;
                    let (q_opt, v_opt) = best_q_for_w(w_opt)?;
                    (q_opt, w_opt, v_opt)
                };

                let disc_star = params.discovery_rate(w_star, x_j);
                let r_next = (r_i + (disc_star - q_star) * dt).clamp(config.r_min, config.r_max);
                let x_next = (x_j + disc_star * dt).clamp(0.0, config.x_max);
                let flow_star = params.demand.gross_flow(params.market, q_star)
                    - c1 * q_star
                    - params.exploration_cost(w_star);

                v_bell[idx] = best_val;
                extraction_policy[idx] = q_star;
                exploration_policy[idx] = w_star;
                flow_dt_pol[idx] = flow_star * dt;
                xi_r_pol[idx] = basis_r.to_xi(r_next);
                xi_x_pol[idx] = basis_x.to_xi(x_next);
            }
        }

        let mut diff = 0.0_f64;
        for idx in 0..grid_len {
            let d = (v_bell[idx] - value_grid[idx]).abs();
            if d > diff {
                diff = d;
            }
        }
        max_residual = diff;

        if max_residual <= config.tol {
            std::mem::swap(&mut value_grid, &mut v_bell);
            fit_chebyshev_2d_into(
                &value_grid,
                &basis_r,
                &basis_x,
                &mut fit_tmp,
                &mut fit_col_in,
                &mut fit_col_out,
                &mut coeffs,
            )?;
            break;
        }

        // Howard policy-evaluation acceleration reusing flat buffers
        v_howard.copy_from_slice(&v_bell);
        fit_chebyshev_2d_into(
            &v_howard,
            &basis_r,
            &basis_x,
            &mut fit_tmp,
            &mut fit_col_in,
            &mut fit_col_out,
            &mut coeffs_howard,
        )?;
        let mut prev_h_step = max_residual;
        let mut howard_stable = true;

        for _ in 0..20 {
            let mut h_diff = 0.0_f64;
            for idx in 0..grid_len {
                let cont =
                    eval_chebyshev_2d(&coeffs_howard, n_r, n_x, xi_r_pol[idx], xi_x_pol[idx]);
                let val = flow_dt_pol[idx] + beta * cont;
                if !val.is_finite() {
                    howard_stable = false;
                    break;
                }
                let d = (val - v_howard[idx]).abs();
                if d > h_diff {
                    h_diff = d;
                }
                v_h_next[idx] = val;
            }
            if !howard_stable || h_diff > 2.0 * prev_h_step + 1e-8 {
                howard_stable = false;
                break;
            }
            std::mem::swap(&mut v_howard, &mut v_h_next);
            fit_chebyshev_2d_into(
                &v_howard,
                &basis_r,
                &basis_x,
                &mut fit_tmp,
                &mut fit_col_in,
                &mut fit_col_out,
                &mut coeffs_howard,
            )?;
            prev_h_step = h_diff;
            if h_diff <= 0.1 * config.tol {
                break;
            }
        }

        if howard_stable {
            std::mem::swap(&mut value_grid, &mut v_howard);
            std::mem::swap(&mut coeffs, &mut coeffs_howard);
        } else {
            std::mem::swap(&mut value_grid, &mut v_bell);
            fit_chebyshev_2d_into(
                &value_grid,
                &basis_r,
                &basis_x,
                &mut fit_tmp,
                &mut fit_col_in,
                &mut fit_col_out,
                &mut coeffs,
            )?;
        }
    }

    if !max_residual.is_finite() || max_residual > config.tol {
        return Err(HotellingError::ConvergenceFailure {
            algorithm: String::from("pindyck_chebyshev_vfi"),
            iterations,
            residual: max_residual,
        });
    }

    Ok(PindyckChebyshevSolution {
        r_nodes: basis_r.x_nodes,
        x_nodes: basis_x.x_nodes,
        coefficients: coeffs,
        value_grid,
        extraction_policy,
        exploration_policy,
        max_residual,
        iterations,
    })
}
