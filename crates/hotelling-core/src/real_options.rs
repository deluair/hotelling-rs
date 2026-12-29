//! Dixit-Pindyck (1994) exact analytical closed-form GBM real options:
//! perpetual investment entry, permanent & reversible entry/exit hysteresis
//! (Dixit 1989), and the full 4-trigger entry/mothballing/reactivation/abandonment
//! hysteresis system (Dixit-Pindyck Ch. 7.2).

use crate::error::{HotellingError, Result};
use crate::linalg::{finite_diff_jacobian, newton_system, NewtonConfig};
use crate::numerics::brent_root;

/// Roots of the Dixit-Pindyck fundamental quadratic
/// $\mathcal{Q}(\beta) = \frac{1}{2}\sigma^2 \beta(\beta - 1) + (\rho - \delta)\beta - \rho = 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FundamentalRoots {
    /// Positive root $\beta_1 > 1$.
    pub beta1: f64,
    /// Negative root $\beta_2 < 0$.
    pub beta2: f64,
    /// Verification residual $|\mathcal{Q}(\beta_1)|$.
    pub residual1: f64,
    /// Verification residual $|\mathcal{Q}(\beta_2)|$.
    pub residual2: f64,
}

/// Core GBM real-option parameters for a perpetual project earning flow $P - C$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GbmOptionParams {
    /// Required expected return / discount rate $\rho > 0$.
    pub rho: f64,
    /// Convenience yield / rate-of-return shortfall $\delta = \rho - \alpha > 0$.
    pub delta: f64,
    /// Commodity price volatility $\sigma > 0$.
    pub sigma: f64,
    /// Active operating flow cost $C \ge 0$.
    pub operating_cost: f64,
    /// Irreversible lump-sum investment cost $I > 0$.
    pub investment_cost: f64,
}

impl GbmOptionParams {
    /// Validate GBM real-option parameters.
    pub fn validate(&self) -> Result<()> {
        HotellingError::check_positive("rho", self.rho)?;
        HotellingError::check_positive("delta", self.delta)?;
        HotellingError::check_positive("sigma", self.sigma)?;
        HotellingError::check_non_negative("operating_cost", self.operating_cost)?;
        HotellingError::check_positive("investment_cost", self.investment_cost)?;
        Ok(())
    }
}

/// Exact analytical solution for perpetual optimal investment entry (Dixit-Pindyck Ch. 5–6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntryOptionResult {
    /// Fundamental quadratic roots $(\beta_1, \beta_2)$.
    pub roots: FundamentalRoots,
    /// Optimal investment trigger $P_I^* = \frac{\beta_1}{\beta_1 - 1} \delta (I + C/\rho)$.
    pub entry_trigger: f64,
    /// Marshallian zero-NPV threshold $P_{\text{Marsh}} = \delta (I + C/\rho)$.
    pub marshallian_trigger: f64,
    /// Option wedge multiplier $\frac{\beta_1}{\beta_1 - 1} > 1$.
    pub option_multiplier: f64,
    /// Value-of-waiting coefficient $A_1$ in $F(P) = A_1 P^{\beta_1}$ for $P < P_I^*$.
    pub option_coeff_a1: f64,
    /// Exact comparative-static sensitivity $\partial P_I^* / \partial \sigma > 0$.
    pub d_trigger_d_sigma: f64,
}

/// Abandonment reversibility mode for two-trigger entry/exit problems.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbandonmentMode {
    /// Abandonment terminates the project permanently ($V_{\text{ab}} = 0$).
    Permanent,
    /// Exit returns the firm to the idle state $V_0(P)$ with option to re-enter (Dixit 1989).
    ReversibleDixit1989,
}

/// Parameters for a two-trigger entry and exit/abandonment real option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntryExitParams {
    /// Underlying GBM and investment parameters.
    pub gbm: GbmOptionParams,
    /// Exit/abandonment lump-sum cost $E$ (negative for net salvage value; requires $I + E > 0$).
    pub exit_cost: f64,
    /// Permanent vs. reversible exit structure.
    pub mode: AbandonmentMode,
}

impl EntryExitParams {
    /// Validate two-trigger entry/exit parameters.
    pub fn validate(&self) -> Result<()> {
        self.gbm.validate()?;
        HotellingError::check_finite("exit_cost", self.exit_cost)?;
        if self.gbm.investment_cost + self.exit_cost <= 0.0 {
            return Err(HotellingError::invalid_param(
                "exit_cost",
                "investment_cost + exit_cost must be strictly positive to prevent arbitrage loops",
            ));
        }
        Ok(())
    }
}

/// Solution of the two-trigger entry and abandonment/exit real-option system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntryExitResult {
    /// Fundamental quadratic roots $(\beta_1, \beta_2)$.
    pub roots: FundamentalRoots,
    /// Optimal entry trigger $P_H^*$ (or $P_I^*$).
    pub entry_trigger: f64,
    /// Optimal exit/abandonment trigger $P_L^*$ (or $P_A^*$; `0.0` if abandonment is never optimal).
    pub exit_trigger: f64,
    /// Idle option coefficient $A_1$.
    pub coeff_a1: f64,
    /// Active exit-option coefficient $B_2$.
    pub coeff_b2: f64,
    /// Value-matching / smooth-pasting residual infinity norm.
    pub residual_norm: f64,
    /// Newton iterations required.
    pub iterations: usize,
}

/// Full Dixit-Pindyck (1994, Ch. 7.2) 4-trigger hysteresis specification:
/// investment entry, mothballing, reactivation, and permanent abandonment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HysteresisParams {
    /// Required expected return / discount rate $\rho > 0$.
    pub rho: f64,
    /// Convenience yield / rate-of-return shortfall $\delta > 0$.
    pub delta: f64,
    /// Commodity price volatility $\sigma > 0$.
    pub sigma: f64,
    /// Active operating flow cost $C > 0$.
    pub operating_cost: f64,
    /// Mothballed maintenance flow cost $M \in [0, C)$.
    pub maintenance_cost: f64,
    /// Initial lump-sum investment cost $I > 0$.
    pub investment_cost: f64,
    /// Lump-sum cost to mothball an active facility $E_M \ge 0$.
    pub mothball_cost: f64,
    /// Lump-sum cost to reactivate a mothballed facility $R_c > 0$ ($R_c < I$).
    pub reactivation_cost: f64,
    /// Lump-sum permanent abandonment cost $E_A$ (negative for net salvage).
    pub abandonment_cost: f64,
}

impl HysteresisParams {
    /// Validate 4-trigger hysteresis parameters.
    pub fn validate(&self) -> Result<()> {
        HotellingError::check_positive("rho", self.rho)?;
        HotellingError::check_positive("delta", self.delta)?;
        HotellingError::check_positive("sigma", self.sigma)?;
        HotellingError::check_positive("operating_cost", self.operating_cost)?;
        HotellingError::check_non_negative("maintenance_cost", self.maintenance_cost)?;
        if self.maintenance_cost >= self.operating_cost {
            return Err(HotellingError::invalid_param(
                "maintenance_cost",
                "mothballed maintenance cost M must be strictly less than operating cost C",
            ));
        }
        HotellingError::check_positive("investment_cost", self.investment_cost)?;
        HotellingError::check_non_negative("mothball_cost", self.mothball_cost)?;
        HotellingError::check_positive("reactivation_cost", self.reactivation_cost)?;
        HotellingError::check_finite("abandonment_cost", self.abandonment_cost)?;
        if self.investment_cost + self.abandonment_cost <= 0.0 {
            return Err(HotellingError::invalid_param(
                "abandonment_cost",
                "investment_cost + abandonment_cost must be > 0 (no arbitrage)",
            ));
        }
        if self.mothball_cost + self.reactivation_cost <= 0.0 {
            return Err(HotellingError::invalid_param(
                "reactivation_cost",
                "mothball_cost + reactivation_cost must be > 0",
            ));
        }
        Ok(())
    }
}

/// Solution of the Dixit-Pindyck (1994, Ch. 7.2) 4-trigger hysteresis system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HysteresisResult {
    /// Fundamental quadratic roots $(\beta_1, \beta_2)$.
    pub roots: FundamentalRoots,
    /// Permanent abandonment trigger $P_A^*$.
    pub abandon_trigger: f64,
    /// Mothballing trigger $P_M^*$ (equals `abandon_trigger` if mothballing is dominated).
    pub mothball_trigger: f64,
    /// Reactivation trigger $P_R^*$.
    pub reactivate_trigger: f64,
    /// Initial investment trigger $P_I^*$.
    pub invest_trigger: f64,
    /// `true` if mothballing strictly dominates direct abandonment ($P_A^* < P_M^*$).
    pub mothballing_active: bool,
    /// Idle value coefficient $A_1$.
    pub coeff_a1: f64,
    /// Active value coefficient $B_2$.
    pub coeff_b2: f64,
    /// Mothballed positive-root coefficient $D_1$.
    pub coeff_d1: f64,
    /// Mothballed negative-root coefficient $D_2$.
    pub coeff_d2: f64,
    /// Infinity norm of value-matching and smooth-pasting residuals.
    pub residual_norm: f64,
    /// Newton iterations required.
    pub iterations: usize,
}

/// Value of an asset across all three hysteresis regimes at a given price $P$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HysteresisRegimeValues {
    /// Spot price $P$.
    pub price: f64,
    /// Idle (undeveloped) project value $V_0(P)$.
    pub v_idle: f64,
    /// Active operating project value $V_1(P)$.
    pub v_active: f64,
    /// Mothballed project value $V_M(P)$.
    pub v_mothballed: f64,
}

/// Compute the roots $(\beta_1 > 1, \beta_2 < 0)$ of the Dixit-Pindyck
/// fundamental quadratic using the cancellation-safe Vieta formulation.
pub fn fundamental_quadratic_roots(rho: f64, delta: f64, sigma: f64) -> Result<FundamentalRoots> {
    HotellingError::check_positive("rho", rho)?;
    HotellingError::check_positive("delta", delta)?;
    HotellingError::check_positive("sigma", sigma)?;

    let sig2 = sigma * sigma;
    let b_q = 0.5 - (rho - delta) / sig2;
    let disc = (b_q * b_q + 2.0 * rho / sig2).sqrt();
    let (beta1, beta2) = if b_q >= 0.0 {
        let b1 = b_q + disc;
        let b2 = -2.0 * rho / (sig2 * b1);
        (b1, b2)
    } else {
        let b2 = b_q - disc;
        let b1 = -2.0 * rho / (sig2 * b2);
        (b1, b2)
    };

    let eval_q = |b: f64| 0.5 * sig2 * b * (b - 1.0) + (rho - delta) * b - rho;
    Ok(FundamentalRoots {
        beta1,
        beta2,
        residual1: eval_q(beta1).abs(),
        residual2: eval_q(beta2).abs(),
    })
}

/// Solve the exact analytical perpetual investment entry problem (Dixit-Pindyck Ch. 5–6).
pub fn solve_perpetual_entry(params: &GbmOptionParams) -> Result<EntryOptionResult> {
    params.validate()?;
    let roots = fundamental_quadratic_roots(params.rho, params.delta, params.sigma)?;
    let b1 = roots.beta1;
    let marshallian_trigger =
        params.delta * (params.investment_cost + params.operating_cost / params.rho);
    let option_multiplier = b1 / (b1 - 1.0);
    let entry_trigger = option_multiplier * marshallian_trigger;
    let option_coeff_a1 = entry_trigger.powf(1.0 - b1) / (b1 * params.delta);

    let sig2 = params.sigma * params.sigma;
    let d_beta1_d_sigma =
        -(params.sigma * b1 * (b1 - 1.0)) / (sig2 * (b1 - 0.5) + (params.rho - params.delta));
    let d_trigger_d_sigma = -(entry_trigger / (b1 * (b1 - 1.0))) * d_beta1_d_sigma;

    Ok(EntryOptionResult {
        roots,
        entry_trigger,
        marshallian_trigger,
        option_multiplier,
        option_coeff_a1,
        d_trigger_d_sigma,
    })
}

/// Evaluate the perpetual investment waiting option $F(P)$ at spot price $P > 0$.
pub fn evaluate_entry_option(
    params: &GbmOptionParams,
    solution: &EntryOptionResult,
    price: f64,
) -> Result<f64> {
    params.validate()?;
    HotellingError::check_positive("price", price)?;
    if price < solution.entry_trigger {
        Ok(solution.option_coeff_a1 * price.powf(solution.roots.beta1))
    } else {
        Ok(price / params.delta - params.operating_cost / params.rho - params.investment_cost)
    }
}

/// Solve the 1D investment entry equation given active exit-option coefficient $B_2 \ge 0$:
/// $(1 - \beta_2/\beta_1) B_2 P_I^{\beta_2} + (1 - 1/\beta_1) P_I / \delta - (I + C/\rho) = 0$.
fn solve_entry_given_b2(
    rho: f64,
    delta: f64,
    operating_cost: f64,
    investment_cost: f64,
    roots: FundamentalRoots,
    b2: f64,
    lower_price_bound: f64,
) -> Result<(f64, f64, usize)> {
    let b1 = roots.beta1;
    let b2_root = roots.beta2;
    let p_no_ab = (b1 / (b1 - 1.0)) * delta * (investment_cost + operating_cost / rho);
    if b2 <= 0.0 {
        let a1 = p_no_ab.powf(1.0 - b1) / (b1 * delta);
        return Ok((p_no_ab, a1, 0));
    }

    let c1 = (1.0 - b2_root / b1) * b2;
    let c2 = (1.0 - 1.0 / b1) / delta;
    let rhs = investment_cost + operating_cost / rho;
    let f = |p: f64| c1 * p.powf(b2_root) + c2 * p - rhs;
    let fp = |p: f64| c1 * b2_root * p.powf(b2_root - 1.0) + c2;

    // Exact unique minimizer of f(P) on (0, inf): f'(P_min) = 0
    // c1 * (-b2_root) * P_min^{b2_root - 1} = c2 => P_min = (c1 * (-b2_root) / c2)^{1 / (1 - b2_root)}
    let p_min = ((c1 * (-b2_root)) / c2).powf(1.0 / (1.0 - b2_root));
    let lo = p_min.max(lower_price_bound * (1.0 + 1e-12));
    let mut hi = p_no_ab;
    while f(hi) < 0.0 {
        hi *= 2.0;
    }

    // Check if immediate entry at lower_price_bound already has f >= 0
    let mut polish_iters = 0usize;
    let p_root = if f(lo) >= 0.0 {
        lo
    } else {
        let mut p = brent_root(lo, hi, 1e-13, 120, f)?;
        polish_iters = 1;
        // Polish with up to 4 Newton steps in P for full 1e-15 accuracy
        for _ in 0..4 {
            let fv = f(p);
            let fpv = fp(p);
            if fv.abs() <= 1e-15 * (1.0 + rhs) || fpv.abs() <= 1e-15 {
                break;
            }
            p = (p - fv / fpv).clamp(lo, hi);
            polish_iters += 1;
        }
        p
    };

    let a1 =
        (p_root.powf(1.0 - b1) / b1) * (b2_root * b2 * p_root.powf(b2_root - 1.0) + 1.0 / delta);
    Ok((p_root, a1, polish_iters))
}

/// Solve the well-scaled Dixit (1989) reversible switching $2 \times 2$ system
/// for $(P_L^*, P_H^*)$ with flow cost difference $C_{\text{eff}} > 0$,
/// activation cost $I_{\text{eff}} > 0$, and deactivation cost $E_{\text{eff}}$
/// (requires $C_{\text{eff}} / \rho > E_{\text{eff}}$ and $I_{\text{eff}} + E_{\text{eff}} > 0$).
///
/// Returns `(p_low, p_high, x1_at_ph, x2_at_pl, iterations)`.
fn solve_dixit1989_core(
    rho: f64,
    delta: f64,
    roots: FundamentalRoots,
    c_eff: f64,
    i_eff: f64,
    e_eff: f64,
) -> Result<(f64, f64, f64, f64, usize)> {
    let b1 = roots.beta1;
    let b2 = roots.beta2;
    let b12 = b1 - b2;

    let eval_system = |u: &[f64]| -> Result<Vec<f64>> {
        let u_h = u[0];
        let u_l = u[1];
        if u_l >= u_h - 1e-12 {
            return Err(HotellingError::DomainError {
                message: String::from("hysteresis triggers crossed (P_L >= P_H)"),
            });
        }
        let p_h = u_h.exp();
        let p_l = u_l.exp();
        let z = (u_l - u_h).exp(); // in (0, 1)
        let denom = 1.0 - z.powf(b12);
        if denom <= 1e-15 {
            return Err(HotellingError::DomainError {
                message: String::from("degenerate trigger ratio z -> 1"),
            });
        }
        let x1 = p_h * (1.0 - z.powf(1.0 - b2)) / (delta * b1 * denom);
        let x2 = -p_l * (1.0 - z.powf(b1 - 1.0)) / (delta * b2 * denom);
        let g1 = -x1 + x2 * z.powf(-b2) + p_h / delta - c_eff / rho - i_eff;
        let g2 = -x1 * z.powf(b1) + x2 + p_l / delta - c_eff / rho + e_eff;
        Ok(vec![g1, g2])
    };

    // High-quality analytical starting guesses from permanent entry & permanent exit bounds
    let p_h_init = (b1 / (b1 - 1.0)) * delta * (i_eff + c_eff / rho);
    let p_l_init = ((b2 / (b2 - 1.0)) * delta * (c_eff / rho - e_eff)).min(0.8 * p_h_init);
    let init = [p_h_init.ln(), p_l_init.max(1e-12).ln()];

    let scale = 1.0 + (c_eff / rho).abs() + i_eff.abs() + e_eff.abs();
    let ncfg = NewtonConfig {
        tol_f: 1e-13_f64.max(2e-15 * scale),
        tol_x: 1e-13,
        max_iter: 100,
        max_backtrack: 25,
        fd_eps: 1e-7,
    };

    let nr = newton_system(
        &init,
        eval_system,
        |u| finite_diff_jacobian(u, ncfg.fd_eps, &eval_system),
        &ncfg,
    )?;

    let p_h = nr.x[0].exp();
    let p_l = nr.x[1].exp();
    let z = (nr.x[1] - nr.x[0]).exp();
    let denom = 1.0 - z.powf(b12);
    let x1 = p_h * (1.0 - z.powf(1.0 - b2)) / (delta * b1 * denom);
    let x2 = -p_l * (1.0 - z.powf(b1 - 1.0)) / (delta * b2 * denom);
    Ok((p_l, p_h, x1, x2, nr.iterations))
}

/// Solve the two-trigger entry and exit/abandonment system (permanent or Dixit 1989 reversible).
pub fn solve_entry_exit(params: &EntryExitParams) -> Result<EntryExitResult> {
    params.validate()?;
    let gbm = &params.gbm;
    let roots = fundamental_quadratic_roots(gbm.rho, gbm.delta, gbm.sigma)?;
    let b1 = roots.beta1;
    let b2 = roots.beta2;

    // Check whether exit/abandonment is ever economically optimal (requires C/rho > E)
    if gbm.operating_cost / gbm.rho <= params.exit_cost {
        let entry = solve_perpetual_entry(gbm)?;
        return Ok(EntryExitResult {
            roots,
            entry_trigger: entry.entry_trigger,
            exit_trigger: 0.0,
            coeff_a1: entry.option_coeff_a1,
            coeff_b2: 0.0,
            residual_norm: 0.0,
            iterations: 0,
        });
    }

    match params.mode {
        AbandonmentMode::Permanent => {
            let p_a =
                (b2 / (b2 - 1.0)) * gbm.delta * (gbm.operating_cost / gbm.rho - params.exit_cost);
            let coeff_b2 = -p_a.powf(1.0 - b2) / (b2 * gbm.delta);
            let (p_i, coeff_a1, iters) = solve_entry_given_b2(
                gbm.rho,
                gbm.delta,
                gbm.operating_cost,
                gbm.investment_cost,
                roots,
                coeff_b2,
                p_a,
            )?;

            // Verify all four value-matching & smooth-pasting conditions directly
            let vm_a = coeff_b2 * p_a.powf(b2) + p_a / gbm.delta - gbm.operating_cost / gbm.rho
                + params.exit_cost;
            let sp_a = b2 * coeff_b2 * p_a.powf(b2 - 1.0) + 1.0 / gbm.delta;
            let vm_i = -coeff_a1 * p_i.powf(b1) + coeff_b2 * p_i.powf(b2) + p_i / gbm.delta
                - gbm.operating_cost / gbm.rho
                - gbm.investment_cost;
            let sp_i = -b1 * coeff_a1 * p_i.powf(b1 - 1.0)
                + b2 * coeff_b2 * p_i.powf(b2 - 1.0)
                + 1.0 / gbm.delta;
            let residual_norm = vm_a.abs().max(sp_a.abs()).max(vm_i.abs()).max(sp_i.abs());

            Ok(EntryExitResult {
                roots,
                entry_trigger: p_i,
                exit_trigger: p_a,
                coeff_a1,
                coeff_b2,
                residual_norm,
                iterations: iters,
            })
        }
        AbandonmentMode::ReversibleDixit1989 => {
            let (p_l, p_h, x1, x2, iters) = solve_dixit1989_core(
                gbm.rho,
                gbm.delta,
                roots,
                gbm.operating_cost,
                gbm.investment_cost,
                params.exit_cost,
            )?;
            let coeff_a1 = x1 * p_h.powf(-b1);
            let coeff_b2 = x2 * p_l.powf(-b2);

            let vm_h = -coeff_a1 * p_h.powf(b1) + coeff_b2 * p_h.powf(b2) + p_h / gbm.delta
                - gbm.operating_cost / gbm.rho
                - gbm.investment_cost;
            let sp_h = -b1 * coeff_a1 * p_h.powf(b1 - 1.0)
                + b2 * coeff_b2 * p_h.powf(b2 - 1.0)
                + 1.0 / gbm.delta;
            let vm_l = -coeff_a1 * p_l.powf(b1) + coeff_b2 * p_l.powf(b2) + p_l / gbm.delta
                - gbm.operating_cost / gbm.rho
                + params.exit_cost;
            let sp_l = -b1 * coeff_a1 * p_l.powf(b1 - 1.0)
                + b2 * coeff_b2 * p_l.powf(b2 - 1.0)
                + 1.0 / gbm.delta;
            let residual_norm = vm_h.abs().max(sp_h.abs()).max(vm_l.abs()).max(sp_l.abs());

            Ok(EntryExitResult {
                roots,
                entry_trigger: p_h,
                exit_trigger: p_l,
                coeff_a1,
                coeff_b2,
                residual_norm,
                iterations: iters,
            })
        }
    }
}

/// Solve the full 4-trigger Dixit-Pindyck (1994, Ch. 7.2) investment, mothballing,
/// reactivation, and abandonment hysteresis system.
pub fn solve_hysteresis_four_trigger(params: &HysteresisParams) -> Result<HysteresisResult> {
    params.validate()?;
    let roots = fundamental_quadratic_roots(params.rho, params.delta, params.sigma)?;
    let b1 = roots.beta1;
    let b2 = roots.beta2;

    let direct_fallback = || -> Result<HysteresisResult> {
        let ee = solve_entry_exit(&EntryExitParams {
            gbm: GbmOptionParams {
                rho: params.rho,
                delta: params.delta,
                sigma: params.sigma,
                operating_cost: params.operating_cost,
                investment_cost: params.investment_cost,
            },
            exit_cost: params.abandonment_cost,
            mode: AbandonmentMode::Permanent,
        })?;
        Ok(HysteresisResult {
            roots,
            abandon_trigger: ee.exit_trigger,
            mothball_trigger: ee.exit_trigger,
            reactivate_trigger: ee.entry_trigger,
            invest_trigger: ee.entry_trigger,
            mothballing_active: false,
            coeff_a1: ee.coeff_a1,
            coeff_b2: ee.coeff_b2,
            coeff_d1: 0.0,
            coeff_d2: 0.0,
            residual_norm: ee.residual_norm,
            iterations: ee.iterations,
        })
    };

    let c_diff = params.operating_cost - params.maintenance_cost;
    // If saving (C - M)/rho cannot cover mothballing lump-sum cost E_M, mothballing is never optimal.
    if c_diff / params.rho <= params.mothball_cost {
        return direct_fallback();
    }

    // Step 1: Decoupled 2x2 Dixit-1989 subsystem for (P_M, P_R)
    let (p_m, p_r, y1, y_delta, iters_mr) = solve_dixit1989_core(
        params.rho,
        params.delta,
        roots,
        c_diff,
        params.reactivation_cost,
        params.mothball_cost,
    )?;

    // Step 2: Exact closed-form abandonment trigger P_A from H_1 = 0
    let (p_a, coeff_d1, coeff_d2) =
        if params.maintenance_cost / params.rho > params.abandonment_cost {
            let ratio = (params.maintenance_cost / params.rho - params.abandonment_cost)
                / (y1 * (1.0 - b1 / b2));
            if ratio <= 0.0 {
                return direct_fallback();
            }
            let p_a_cand = p_r * ratio.powf(1.0 / b1);
            if p_a_cand >= p_m {
                // Mothballing region collapses; firm abandons directly from Active.
                return direct_fallback();
            }
            let d1 = y1 * p_r.powf(-b1);
            let d2 = -(b1 / b2) * d1 * p_a_cand.powf(b1 - b2);
            (p_a_cand, d1, d2)
        } else {
            // Abandoning a mothballed plant is never optimal (P_A = 0, D_2 = 0)
            let d1 = y1 * p_r.powf(-b1);
            (0.0, d1, 0.0)
        };

    // Step 3: Recover B_2 and verify global dominance over direct permanent abandonment.
    // Because V_1(P) - V_1^direct(P) = (B_2 - B_2^direct) P^{beta_2}, mothballing strictly
    // dominates direct abandonment (and satisfies the variational inequality V_1(P) > -E_A
    // everywhere on [P_M*, inf)) iff B_2 > B_2^direct.
    let coeff_b2 = coeff_d2 + y_delta * p_m.powf(-b2);
    if params.operating_cost / params.rho > params.abandonment_cost {
        let p_a_direct = (b2 / (b2 - 1.0))
            * params.delta
            * (params.operating_cost / params.rho - params.abandonment_cost);
        let b2_direct = -p_a_direct.powf(1.0 - b2) / (b2 * params.delta);
        if coeff_b2 <= b2_direct + 1e-12 * b2_direct.abs() {
            return direct_fallback();
        }
    }
    let (p_i, coeff_a1, iters_i) = solve_entry_given_b2(
        params.rho,
        params.delta,
        params.operating_cost,
        params.investment_cost,
        roots,
        coeff_b2,
        p_m,
    )?;

    // Step 4: Verify all 8 value-matching & smooth-pasting residuals
    let mut res_max = 0.0_f64;
    if p_a > 0.0 {
        let vm_a = coeff_d1 * p_a.powf(b1) + coeff_d2 * p_a.powf(b2)
            - params.maintenance_cost / params.rho
            + params.abandonment_cost;
        let sp_a = b1 * coeff_d1 * p_a.powf(b1 - 1.0) + b2 * coeff_d2 * p_a.powf(b2 - 1.0);
        res_max = res_max.max(vm_a.abs()).max(sp_a.abs());
    }
    let vm_m = (coeff_b2 - coeff_d2) * p_m.powf(b2) - coeff_d1 * p_m.powf(b1) + p_m / params.delta
        - c_diff / params.rho
        + params.mothball_cost;
    let sp_m = b2 * (coeff_b2 - coeff_d2) * p_m.powf(b2 - 1.0) - b1 * coeff_d1 * p_m.powf(b1 - 1.0)
        + 1.0 / params.delta;
    let vm_r = coeff_d1 * p_r.powf(b1) - (coeff_b2 - coeff_d2) * p_r.powf(b2) - p_r / params.delta
        + c_diff / params.rho
        + params.reactivation_cost;
    let sp_r = b1 * coeff_d1 * p_r.powf(b1 - 1.0)
        - b2 * (coeff_b2 - coeff_d2) * p_r.powf(b2 - 1.0)
        - 1.0 / params.delta;
    let vm_i = -coeff_a1 * p_i.powf(b1) + coeff_b2 * p_i.powf(b2) + p_i / params.delta
        - params.operating_cost / params.rho
        - params.investment_cost;
    let sp_i = -b1 * coeff_a1 * p_i.powf(b1 - 1.0)
        + b2 * coeff_b2 * p_i.powf(b2 - 1.0)
        + 1.0 / params.delta;

    res_max = res_max
        .max(vm_m.abs())
        .max(sp_m.abs())
        .max(vm_r.abs())
        .max(sp_r.abs())
        .max(vm_i.abs())
        .max(sp_i.abs());

    Ok(HysteresisResult {
        roots,
        abandon_trigger: p_a,
        mothball_trigger: p_m,
        reactivate_trigger: p_r,
        invest_trigger: p_i,
        mothballing_active: true,
        coeff_a1,
        coeff_b2,
        coeff_d1,
        coeff_d2,
        residual_norm: res_max,
        iterations: iters_mr + iters_i,
    })
}

/// Evaluate $(V_0(P), V_1(P), V_M(P))$ across all regimes from a solved 4-trigger hysteresis system.
pub fn evaluate_hysteresis_values(
    params: &HysteresisParams,
    solution: &HysteresisResult,
    price: f64,
) -> Result<HysteresisRegimeValues> {
    params.validate()?;
    HotellingError::check_positive("price", price)?;
    let b1 = solution.roots.beta1;
    let b2 = solution.roots.beta2;

    let (v_active, v_mothballed) = if !solution.mothballing_active {
        // Dominated mothballed state: active regime falls back to direct abandonment
        // at abandon_trigger, and any mothballed plant switches immediately to the
        // better of (active - reactivation_cost) or permanent abandonment.
        let v_act = if price > solution.abandon_trigger {
            solution.coeff_b2 * price.powf(b2) + price / params.delta
                - params.operating_cost / params.rho
        } else {
            -params.abandonment_cost
        };
        let v_moth = (v_act - params.reactivation_cost).max(-params.abandonment_cost);
        (v_act, v_moth)
    } else {
        let v_moth = if price <= solution.abandon_trigger {
            -params.abandonment_cost
        } else if price < solution.reactivate_trigger {
            solution.coeff_d1 * price.powf(b1) + solution.coeff_d2 * price.powf(b2)
                - params.maintenance_cost / params.rho
        } else {
            let v_act_cont = solution.coeff_b2 * price.powf(b2) + price / params.delta
                - params.operating_cost / params.rho;
            v_act_cont - params.reactivation_cost
        };
        let v_act = if price > solution.mothball_trigger {
            solution.coeff_b2 * price.powf(b2) + price / params.delta
                - params.operating_cost / params.rho
        } else {
            v_moth - params.mothball_cost
        };
        (v_act, v_moth)
    };

    let v_idle = if price < solution.invest_trigger {
        solution.coeff_a1 * price.powf(b1)
    } else {
        v_active - params.investment_cost
    };

    Ok(HysteresisRegimeValues {
        price,
        v_idle,
        v_active,
        v_mothballed,
    })
}
