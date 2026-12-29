//! Salant (1976, JPE) OPEC dominant-firm vs. competitive-fringe dynamic
//! Cournot-Nash extraction equilibrium (open-loop Nash equilibrium and
//! discrete-time Markov-Perfect feedback equilibrium).

use crate::error::{HotellingError, Result};
use crate::hotelling::{
    solve_hotelling_analytical, solve_hotelling_g_equation, DemandSpec, ExtractionCostSpec,
    HotellingParams, MarketStructure,
};
use crate::linalg::{finite_diff_jacobian, newton_system, NewtonConfig};
use crate::numerics::{brent_maximize, brent_root, NeumaierSum, QuadratureRule};

/// Model parameters for the Salant (1976) dominant-firm competitive-fringe market.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SalantParams {
    /// Dominant cartel (OPEC) initial reserves $S_{C,0} > 0$.
    pub s_cartel: f64,
    /// Competitive fringe (non-OPEC) initial reserves $S_{F,0} > 0$.
    pub s_fringe: f64,
    /// Cartel constant unit extraction cost $c_C \ge 0$.
    pub c_cartel: f64,
    /// Fringe constant unit extraction cost $c_F \ge 0$.
    pub c_fringe: f64,
    /// Continuous-time discount rate $r > 0$.
    pub r: f64,
    /// Market inverse demand function $P(q_C + q_F)$.
    pub demand: DemandSpec,
}

impl SalantParams {
    /// Validate Salant (1976) cartel-fringe parameters.
    pub fn validate(&self) -> Result<()> {
        HotellingError::check_positive("s_cartel", self.s_cartel)?;
        HotellingError::check_positive("s_fringe", self.s_fringe)?;
        HotellingError::check_non_negative("c_cartel", self.c_cartel)?;
        HotellingError::check_non_negative("c_fringe", self.c_fringe)?;
        HotellingError::check_positive("r", self.r)?;
        self.demand.validate(MarketStructure::Monopoly)?;
        Ok(())
    }
}

/// Active supply regime along the Salant (1976) equilibrium trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SalantPhase {
    /// Phase 0 (when $c_C > c_F$): only low-cost fringe extracts while cartel waits.
    FringeOnlyPhase0,
    /// Phase I: simultaneous extraction by both cartel and competitive fringe.
    SimultaneousPhase1,
    /// Phase II: fringe is exhausted; cartel acts as sole monopolist.
    CartelMonopolyPhase2,
    /// Phase III (optional with backstop): cartel limit-prices at the backstop ceiling.
    LimitPricingBackstop,
}

/// Solution of the Salant (1976) Open-Loop Cournot-Nash Equilibrium (OLNE),
/// bundled with exact competitive and pure-monopoly reference benchmarks.
#[derive(Debug, Clone, PartialEq)]
pub struct SalantOlneResult {
    /// End of Phase 0 fringe-only interval $T_0 \ge 0$ (`0.0` when $c_C \le c_F$).
    pub t_phase0: f64,
    /// Fringe exhaustion time $T_F > T_0$.
    pub t_fringe_exhaustion: f64,
    /// Cartel exhaustion time $T_C > T_F$.
    pub t_cartel_exhaustion: f64,
    /// Competitive fringe initial scarcity rent $\lambda_F$.
    pub lambda_fringe: f64,
    /// Dominant cartel initial shadow rent $\lambda_C$.
    pub lambda_cartel: f64,
    /// Equilibrium initial market price $P(0)$.
    pub initial_price: f64,
    /// Present discounted profit of the competitive fringe $\Pi_F^{\text{Nash}}$.
    pub fringe_npv: f64,
    /// Present discounted profit of the dominant cartel $\Pi_C^{\text{Nash}}$.
    pub cartel_npv: f64,
    /// Total discounted social welfare (consumer surplus + cartel profit + fringe profit).
    pub total_welfare: f64,
    /// Reference pure-competition initial price $P^{\text{comp}}(0)$ for total stock $S_C + S_F$.
    pub competitive_price0: f64,
    /// Reference pure-competition exhaustion date $T^{\text{comp}}$.
    pub competitive_exhaustion: f64,
    /// Reference pure-monopoly initial price $P^{\text{mon}}(0)$ for total stock $S_C + S_F$.
    pub monopoly_price0: f64,
    /// Reference pure-monopoly exhaustion date $T^{\text{mon}}$.
    pub monopoly_exhaustion: f64,
    /// Sampled time grid on $[0, T_C]$.
    pub times: Vec<f64>,
    /// Equilibrium market price trajectory $P(t_k)$.
    pub prices: Vec<f64>,
    /// Cartel extraction trajectory $q_C(t_k)$.
    pub q_cartel: Vec<f64>,
    /// Fringe extraction trajectory $q_F(t_k)$.
    pub q_fringe: Vec<f64>,
    /// Cartel remaining reserve trajectory $S_C(t_k)$.
    pub s_cartel_path: Vec<f64>,
    /// Fringe remaining reserve trajectory $S_F(t_k)$.
    pub s_fringe_path: Vec<f64>,
    /// Active supply regime at each time point.
    pub phases: Vec<SalantPhase>,
    /// Infinity norm of stock-exhaustion and price-continuity residuals.
    pub residual_norm: f64,
    /// Newton iterations required.
    pub iterations: usize,
}

/// Configuration for the discrete-time Markov-Perfect (Feedback) dynamic
/// Cournot-Nash equilibrium on 2D reserve state space $(S_C, S_F)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SalantMpneConfig {
    /// Number of discrete periods $T$.
    pub horizon_periods: usize,
    /// Period duration $\Delta t > 0$.
    pub dt: f64,
    /// Number of grid nodes in cartel stock $S_C$ ($\ge 5$).
    pub n_cartel_grid: usize,
    /// Number of grid nodes in fringe stock $S_F$ ($\ge 5$).
    pub n_fringe_grid: usize,
    /// Stage-game Nash fixed-point tolerance.
    pub tol: f64,
    /// Maximum stage-game fixed-point iterations per grid state.
    pub max_stage_iter: usize,
}

impl Default for SalantMpneConfig {
    fn default() -> Self {
        Self {
            horizon_periods: 40,
            dt: 1.0,
            n_cartel_grid: 25,
            n_fringe_grid: 25,
            tol: 1e-8,
            max_stage_iter: 200,
        }
    }
}

/// Solution of the discrete-time Markov-Perfect dynamic Cournot-Nash equilibrium.
#[derive(Debug, Clone, PartialEq)]
pub struct SalantMpneResult {
    /// Cartel stock grid.
    pub s_cartel_grid: Vec<f64>,
    /// Fringe stock grid.
    pub s_fringe_grid: Vec<f64>,
    /// Flattened $N_C \times N_F$ initial-period cartel value function $V_{C,0}(S_C, S_F)$.
    pub v_cartel: Vec<f64>,
    /// Flattened $N_C \times N_F$ initial-period fringe value function $V_{F,0}(S_C, S_F)$.
    pub v_fringe: Vec<f64>,
    /// Simulated equilibrium time grid.
    pub times: Vec<f64>,
    /// Simulated feedback-equilibrium prices.
    pub prices: Vec<f64>,
    /// Simulated feedback-equilibrium cartel extraction.
    pub q_cartel: Vec<f64>,
    /// Simulated feedback-equilibrium fringe extraction.
    pub q_fringe: Vec<f64>,
    /// Simulated cartel reserve path.
    pub s_cartel_path: Vec<f64>,
    /// Simulated fringe reserve path.
    pub s_fringe_path: Vec<f64>,
    /// Feedback-equilibrium cartel NPV from $(S_{C,0}, S_{F,0})$.
    pub cartel_npv: f64,
    /// Feedback-equilibrium fringe NPV from $(S_{C,0}, S_{F,0})$.
    pub fringe_npv: f64,
    /// Maximum stage-game Nash best-response residual across all periods and states.
    pub max_stage_residual: f64,
}

/// Compute reference competitive and monopoly benchmarks for combined stock $S_C + S_F$.
fn reference_benchmarks(params: &SalantParams) -> (f64, f64, f64, f64) {
    let s_tot = params.s_cartel + params.s_fringe;
    let c_ref = (params.c_cartel * params.s_cartel + params.c_fringe * params.s_fringe) / s_tot;
    let comp_p = HotellingParams {
        s0: s_tot,
        r: params.r,
        demand: params.demand,
        cost: ExtractionCostSpec::Constant { c0: c_ref },
        market: MarketStructure::Competitive,
    };
    let mon_p = HotellingParams {
        s0: s_tot,
        r: params.r,
        demand: params.demand,
        cost: ExtractionCostSpec::Constant { c0: c_ref },
        market: MarketStructure::Monopoly,
    };
    let (cp0, ct) = match solve_hotelling_analytical(&comp_p, 4) {
        Ok(tr) => (tr.prices[0], tr.exhaustion_time),
        Err(_) => (f64::NAN, f64::NAN),
    };
    let (mp0, mt) = match solve_hotelling_analytical(&mon_p, 4) {
        Ok(tr) => (tr.prices[0], tr.exhaustion_time),
        Err(_) => (f64::NAN, f64::NAN),
    };
    (cp0, ct, mp0, mt)
}

/// Solve linear-demand Salant OLNE without binding backstop ($\bar{P}_B \ge a$ or `None`).
fn solve_salant_linear_no_backstop(
    params: &SalantParams,
    a: f64,
    b: f64,
    n_time_points: usize,
) -> Result<SalantOlneResult> {
    if params.c_cartel >= a || params.c_fringe >= a {
        return Err(HotellingError::invalid_param(
            "c_cartel/c_fringe",
            "both extraction costs must be strictly below choke price a",
        ));
    }
    let r = params.r;
    let delta = a - params.c_cartel;
    let delta_f = a - 2.0 * params.c_fringe + params.c_cartel;
    if delta_f <= 0.0 {
        return Err(HotellingError::invalid_param(
            "c_fringe",
            format!(
                "linear Salant simultaneous phase requires a - 2 c_F + c_C > 0, got {delta_f:.6}"
            ),
        ));
    }

    let exp_int = |t_lo: f64, t_hi: f64| -> f64 { ((r * t_hi).exp() - (r * t_lo).exp()) / r };

    let mut t0 = 0.0_f64;
    let t_f: f64;
    let t_c: f64;
    let lam_f: f64;
    let lam_c: f64;
    let iterations: usize;

    // First solve the standard 2-phase system (T0 = 0):
    // g(T_F) = b * S_F / Delta_F
    let tf_2ph = solve_hotelling_g_equation(r, b * params.s_fringe / delta_f)?;

    // Check cartel stock equation for T_C > T_F:
    // h(T_C) = (Delta/2)(T_C - T_F) - (Delta/(2r))(1 - e^{-r T_C}) + (Delta_F/(2r))(1 - e^{-r T_F})
    //          + (c_F - c_C) T_F - b S_C = 0
    let h_tc = |tc: f64| -> f64 {
        0.5 * delta * (tc - tf_2ph) - (0.5 * delta / r) * (1.0 - (-r * tc).exp())
            + (0.5 * delta_f / r) * (1.0 - (-r * tf_2ph).exp())
            + (params.c_fringe - params.c_cartel) * tf_2ph
            - b * params.s_cartel
    };

    if h_tc(tf_2ph) >= 0.0 {
        return Err(HotellingError::invalid_param(
            "s_cartel/c_fringe",
            "cartel exhausts before high-cost fringe (T_C <= T_F); increase s_cartel or reduce c_fringe - c_cartel",
        ));
    }

    // Solve h(T_C) = 0 on (tf_2ph, inf) by Newton-Raphson
    let mut tc_2ph = tf_2ph + (2.0 * b * params.s_cartel / delta) + 1.0 / r;
    let mut it_2ph = 0usize;
    for iter in 1..=64 {
        it_2ph = iter;
        let fv = h_tc(tc_2ph);
        if fv.abs() <= 1e-14 * (1.0 + b * params.s_cartel) {
            break;
        }
        let fp = 0.5 * delta * (1.0 - (-r * tc_2ph).exp());
        tc_2ph = (tc_2ph - fv / fp).max(tf_2ph + 1e-12);
    }
    let lam_c_2ph = delta * (-r * tc_2ph).exp();
    let lam_f_2ph = 0.5 * (delta_f * (-r * tf_2ph).exp() + lam_c_2ph);

    // Check whether cartel wants to extract at t = 0: (c_F - c_C) + (lam_F - lam_C) >= 0
    if (params.c_fringe - params.c_cartel) + (lam_f_2ph - lam_c_2ph) >= -1e-13 {
        t_f = tf_2ph;
        t_c = tc_2ph;
        lam_f = lam_f_2ph;
        lam_c = lam_c_2ph;
        iterations = it_2ph;
    } else {
        // High-cost cartel (c_C > c_F): Phase 0 fringe-only on [0, T_0], Phase I on [T_0, T_F], Phase II on [T_F, T_C]
        let eval_3ph = |u: &[f64]| -> Result<Vec<f64>> {
            let t0_v = u[0];
            let tf_v = u[1];
            let tc_v = u[2];
            if t0_v <= 0.0 || tf_v <= t0_v || tc_v <= tf_v {
                return Err(HotellingError::DomainError {
                    message: String::from("phase times must satisfy 0 < T0 < TF < TC"),
                });
            }
            let lc = delta * (-r * tc_v).exp();
            let lf = 0.5 * (delta_f * (-r * tf_v).exp() + lc);

            // Eq 1: cartel entry condition (lf - lc) e^{r T0} = c_C - c_F
            let eq1 = (lf - lc) * (r * t0_v).exp() - (params.c_cartel - params.c_fringe);
            // Eq 2: fringe stock exhaustion on [0, T0] + [T0, TF]
            let s_f0 = ((a - params.c_fringe) * t0_v - lf * exp_int(0.0, t0_v)) / b;
            let s_f1 = (delta_f * (tf_v - t0_v) - (2.0 * lf - lc) * exp_int(t0_v, tf_v)) / b;
            let eq2 = s_f0 + s_f1 - params.s_fringe;
            // Eq 3: cartel stock exhaustion on [T0, TF] + [TF, TC]
            let s_c1 = ((params.c_fringe - params.c_cartel) * (tf_v - t0_v)
                + (lf - lc) * exp_int(t0_v, tf_v))
                / b;
            let s_c2 = (delta * (tc_v - tf_v) - lc * exp_int(tf_v, tc_v)) / (2.0 * b);
            let eq3 = s_c1 + s_c2 - params.s_cartel;
            Ok(vec![eq1, eq2, eq3])
        };

        let t0_init = ((params.c_cartel - params.c_fringe) / (lam_f_2ph - lam_c_2ph).max(1e-6))
            .ln()
            .max(1e-3)
            / r;
        let t0_guess = t0_init.min(0.5 * tf_2ph);
        let init = [
            t0_guess,
            tf_2ph.max(t0_guess + 1.0),
            tc_2ph.max(tf_2ph + 1.0),
        ];
        let ncfg = NewtonConfig {
            tol_f: 1e-13,
            tol_x: 1e-13,
            max_iter: 100,
            max_backtrack: 25,
            fd_eps: 1e-7,
        };
        let nr = newton_system(
            &init,
            eval_3ph,
            |u| finite_diff_jacobian(u, ncfg.fd_eps, &eval_3ph),
            &ncfg,
        )?;
        t0 = nr.x[0];
        t_f = nr.x[1];
        t_c = nr.x[2];
        lam_c = delta * (-r * t_c).exp();
        lam_f = 0.5 * (delta_f * (-r * t_f).exp() + lam_c);
        iterations = nr.iterations;
    }

    // Verify exact stock exhaustion and price continuity residuals
    let s_f_used = if t0 > 0.0 {
        ((a - params.c_fringe) * t0 - lam_f * exp_int(0.0, t0)) / b
            + (delta_f * (t_f - t0) - (2.0 * lam_f - lam_c) * exp_int(t0, t_f)) / b
    } else {
        (delta_f * t_f - (2.0 * lam_f - lam_c) * exp_int(0.0, t_f)) / b
    };
    let s_c_used =
        ((params.c_fringe - params.c_cartel) * (t_f - t0) + (lam_f - lam_c) * exp_int(t0, t_f)) / b
            + (delta * (t_c - t_f) - lam_c * exp_int(t_f, t_c)) / (2.0 * b);
    let p_tf_left = params.c_fringe + lam_f * (r * t_f).exp();
    let p_tf_right = 0.5 * (a + params.c_cartel + lam_c * (r * t_f).exp());
    let residual_norm = (s_f_used - params.s_fringe)
        .abs()
        .max((s_c_used - params.s_cartel).abs())
        .max((p_tf_left - p_tf_right).abs());

    // Exact NPVs and total welfare via 16-point Gauss-Legendre per phase
    let quad = QuadratureRule::gauss_legendre(16)?;
    let state_at = |t: f64| -> (f64, f64, f64, SalantPhase) {
        let ert = (r * t).exp();
        if t0 > 0.0 && t < t0 {
            let p = params.c_fringe + lam_f * ert;
            let qf = ((a - p) / b).max(0.0);
            (p, 0.0, qf, SalantPhase::FringeOnlyPhase0)
        } else if t < t_f {
            let p = params.c_fringe + lam_f * ert;
            let qc = (((params.c_fringe - params.c_cartel) + (lam_f - lam_c) * ert) / b).max(0.0);
            let qf = ((delta_f - (2.0 * lam_f - lam_c) * ert) / b).max(0.0);
            (p, qc, qf, SalantPhase::SimultaneousPhase1)
        } else {
            let p = 0.5 * (a + params.c_cartel + lam_c * ert);
            let qc = ((delta - lam_c * ert) / (2.0 * b)).max(0.0);
            (p, qc, 0.0, SalantPhase::CartelMonopolyPhase2)
        }
    };

    let mut intervals = Vec::new();
    if t0 > 0.0 {
        intervals.push((0.0, t0));
    }
    intervals.push((t0, t_f));
    intervals.push((t_f, t_c));

    let mut fringe_npv = 0.0_f64;
    let mut cartel_npv = 0.0_f64;
    let mut total_welfare = 0.0_f64;
    for &(ta, tb) in &intervals {
        fringe_npv += quad.integrate_on(ta, tb, |t| {
            let (p, _, qf, _) = state_at(t);
            (-r * t).exp() * (p - params.c_fringe) * qf
        })?;
        cartel_npv += quad.integrate_on(ta, tb, |t| {
            let (p, qc, _, _) = state_at(t);
            (-r * t).exp() * (p - params.c_cartel) * qc
        })?;
        total_welfare += quad.integrate_on(ta, tb, |t| {
            let (_, qc, qf, _) = state_at(t);
            let q_tot = qc + qf;
            let u = a * q_tot - 0.5 * b * q_tot * q_tot;
            (-r * t).exp() * (u - params.c_cartel * qc - params.c_fringe * qf)
        })?;
    }

    // Build sampled trajectory on [0, T_C]
    let mut times = Vec::with_capacity(n_time_points);
    let mut prices = Vec::with_capacity(n_time_points);
    let mut q_cartel = Vec::with_capacity(n_time_points);
    let mut q_fringe = Vec::with_capacity(n_time_points);
    let mut s_cartel_path = Vec::with_capacity(n_time_points);
    let mut s_fringe_path = Vec::with_capacity(n_time_points);
    let mut phases = Vec::with_capacity(n_time_points);

    for k in 0..n_time_points {
        let t = t_c * (k as f64) / ((n_time_points - 1) as f64);
        let (p, qc, qf, ph) = state_at(t);

        let sf_rem = if t >= t_f {
            0.0
        } else if t0 > 0.0 && t < t0 {
            let s0_rem = ((a - params.c_fringe) * (t0 - t) - lam_f * exp_int(t, t0)) / b;
            let s1_all = (delta_f * (t_f - t0) - (2.0 * lam_f - lam_c) * exp_int(t0, t_f)) / b;
            (s0_rem + s1_all).max(0.0)
        } else {
            ((delta_f * (t_f - t) - (2.0 * lam_f - lam_c) * exp_int(t, t_f)) / b).max(0.0)
        };

        let sc_rem = if t >= t_f {
            ((delta * (t_c - t) - lam_c * exp_int(t, t_c)) / (2.0 * b)).max(0.0)
        } else {
            let t_start = t.max(t0);
            let s1_rem = ((params.c_fringe - params.c_cartel) * (t_f - t_start)
                + (lam_f - lam_c) * exp_int(t_start, t_f))
                / b;
            let s2_all = (delta * (t_c - t_f) - lam_c * exp_int(t_f, t_c)) / (2.0 * b);
            (s1_rem + s2_all).max(0.0)
        };

        times.push(t);
        prices.push(p);
        q_cartel.push(qc);
        q_fringe.push(qf);
        s_cartel_path.push(sc_rem);
        s_fringe_path.push(sf_rem);
        phases.push(ph);
    }

    let (cp0, ct, mp0, mt) = reference_benchmarks(params);
    Ok(SalantOlneResult {
        t_phase0: t0,
        t_fringe_exhaustion: t_f,
        t_cartel_exhaustion: t_c,
        lambda_fringe: lam_f,
        lambda_cartel: lam_c,
        initial_price: prices[0],
        fringe_npv,
        cartel_npv,
        total_welfare,
        competitive_price0: cp0,
        competitive_exhaustion: ct,
        monopoly_price0: mp0,
        monopoly_exhaustion: mt,
        times,
        prices,
        q_cartel,
        q_fringe,
        s_cartel_path,
        s_fringe_path,
        phases,
        residual_norm,
        iterations,
    })
}

/// Solve general Salant OLNE with a binding backstop cap $\bar{P}_B$ (supports both
/// linear demand with $\bar{P}_B < a$ and isoelastic demand $P = A Q^{-1/\epsilon}$).
fn solve_salant_with_backstop(
    params: &SalantParams,
    pb: f64,
    n_time_points: usize,
) -> Result<SalantOlneResult> {
    if params.c_cartel >= pb || params.c_fringe >= pb {
        return Err(HotellingError::invalid_param(
            "c_cartel/c_fringe",
            format!("both costs must be strictly below backstop price {pb}"),
        ));
    }
    let r = params.r;
    let quad = QuadratureRule::gauss_legendre(16)?;

    // Demand quantity Q(P) and elasticity eps(P) = -P / (Q * P'(Q))
    let q_of_p = |p: f64| -> f64 {
        match params.demand {
            DemandSpec::Linear { a, b, .. } => ((a - p) / b).max(0.0),
            DemandSpec::Isoelastic {
                scale, elasticity, ..
            } => (scale / p).powf(elasticity),
        }
    };
    let mr_of_p = |p: f64| -> f64 {
        match params.demand {
            DemandSpec::Linear { a, .. } => 2.0 * p - a,
            DemandSpec::Isoelastic { elasticity, .. } => (1.0 - 1.0 / elasticity) * p,
        }
    };
    let p_from_mon_mr = |mr: f64| -> f64 {
        let raw = match params.demand {
            DemandSpec::Linear { a, .. } => 0.5 * (a + mr),
            DemandSpec::Isoelastic { elasticity, .. } => mr / (1.0 - 1.0 / elasticity),
        };
        raw.min(pb)
    };
    let q_b = q_of_p(pb);
    let mr_at_pb = mr_of_p(pb);

    // Given (lam_f, lam_c, T_F, T_C), evaluate phase quantities at time t:
    // Terminal condition at T_C: P(T_C) = pb => lam_c * e^{r T_C} = pb - c_C (if limit pricing)
    // Wait: during limit pricing on [T_L, T_C], P(t) = pb and q_C = q_b, with
    // lam_c(T_C) = pb - c_C and lam_c(T_L) = mr_at_pb - c_C (when mr_at_pb > c_C).
    // Thus the duration of the limit-pricing phase (when interior monopoly precedes it) is
    // dt_lim = (1/r) ln((pb - c_C) / (mr_at_pb - c_C)).
    let eval_point = |t: f64, tf: f64, lam_f: f64, lam_c: f64| -> (f64, f64, f64, SalantPhase) {
        let ert = (r * t).exp();
        if t < tf {
            let p = (params.c_fringe + lam_f * ert).min(pb);
            let q_tot = q_of_p(p);
            let qc_raw = match params.demand {
                DemandSpec::Linear { b, .. } => (p - params.c_cartel - lam_c * ert) / b,
                DemandSpec::Isoelastic { elasticity, .. } => {
                    elasticity * q_tot * (p - params.c_cartel - lam_c * ert) / p
                }
            };
            let qc = qc_raw.clamp(0.0, q_tot);
            let qf = (q_tot - qc).max(0.0);
            let ph = if qc <= 1e-13 {
                SalantPhase::FringeOnlyPhase0
            } else {
                SalantPhase::SimultaneousPhase1
            };
            (p, qc, qf, ph)
        } else {
            let mr = params.c_cartel + lam_c * ert;
            let p_mon = p_from_mon_mr(mr);
            if p_mon >= pb - 1e-12 {
                (pb, q_b, 0.0, SalantPhase::LimitPricingBackstop)
            } else {
                (p_mon, q_of_p(p_mon), 0.0, SalantPhase::CartelMonopolyPhase2)
            }
        }
    };

    // Solve 2x2 system in (T_F, T_C) with exact continuity:
    // lam_c = (pb - c_C) * e^{-r T_C}
    // At T_F: P(T_F^-) = P(T_F^+) => c_F + lam_f e^{r T_F} = p_from_mon_mr(c_C + lam_c e^{r T_F})
    let lam_pair = |tf: f64, tc: f64| -> (f64, f64) {
        let lc = (pb - params.c_cartel) * (-r * tc).exp();
        let p_tf = p_from_mon_mr(params.c_cartel + lc * (r * tf).exp());
        let lf = (p_tf - params.c_fringe) * (-r * tf).exp();
        (lf, lc)
    };

    // Exact Phase 0 -> Phase I entry time t0 in [0, tf] where q_C(t) transitions from 0 to > 0:
    // g(t) = P(t) - c_C - lam_c * e^{rt} = (c_F - c_C) + (lam_f - lam_c) * e^{rt} = 0.
    let phase0_end = |tf: f64, lf: f64, lc: f64| -> f64 {
        let g0 = (params.c_fringe - params.c_cartel) + (lf - lc);
        let g_tf = (params.c_fringe - params.c_cartel) + (lf - lc) * (r * tf).exp();
        if g0 >= 0.0 && g_tf >= 0.0 {
            0.0
        } else if g0 < 0.0 && g_tf > 0.0 {
            let ratio = (params.c_cartel - params.c_fringe) / (lf - lc);
            if ratio > 1.0 {
                (ratio.ln() / r).clamp(0.0, tf)
            } else {
                0.0
            }
        } else {
            tf
        }
    };

    let eval_2d = |u: &[f64]| -> Result<Vec<f64>> {
        let tf = u[0];
        let tc = u[1];
        if tf <= 1e-6 || tc <= tf + 1e-6 {
            return Err(HotellingError::DomainError {
                message: String::from("require 0 < T_F < T_C"),
            });
        }
        let (lf, lc) = lam_pair(tf, tc);
        let t0 = phase0_end(tf, lf, lc);
        // Split [0, tf] at Phase 0 -> Phase I kink t0 so Gauss-Legendre stays smooth on each piece
        let sf_used = if t0 > 1e-12 && t0 < tf - 1e-12 {
            quad.integrate_on(0.0, t0, |t| eval_point(t, tf, lf, lc).2)?
                + quad.integrate_on(t0, tf, |t| eval_point(t, tf, lf, lc).2)?
        } else {
            quad.integrate_on(0.0, tf, |t| eval_point(t, tf, lf, lc).2)?
        };
        let sc_p1 = if t0 < tf - 1e-12 {
            quad.integrate_on(t0, tf, |t| eval_point(t, tf, lf, lc).1)?
        } else {
            0.0
        };
        // Split [tf, tc] at limit-pricing switch t_lim if it lies inside (tf, tc)
        let t_lim = if mr_at_pb > params.c_cartel {
            let dt_lim = ((pb - params.c_cartel) / (mr_at_pb - params.c_cartel)).ln() / r;
            (tc - dt_lim).clamp(tf, tc)
        } else {
            tf
        };
        let sc_p2 = if t_lim > tf + 1e-12 {
            quad.integrate_on(tf, t_lim, |t| eval_point(t, tf, lf, lc).1)?
        } else {
            0.0
        };
        let sc_p3 = q_b * (tc - t_lim);
        Ok(vec![
            sf_used - params.s_fringe,
            sc_p1 + sc_p2 + sc_p3 - params.s_cartel,
        ])
    };

    let tf_guess = (params.s_fringe / q_b.max(1e-6)).clamp(0.5, 50.0);
    let tc_guess = tf_guess + (params.s_cartel / q_b.max(1e-6)).clamp(1.0, 100.0);
    let ncfg = NewtonConfig {
        tol_f: 1e-11,
        tol_x: 1e-11,
        max_iter: 100,
        max_backtrack: 25,
        fd_eps: 1e-7,
    };
    let nr = newton_system(
        &[tf_guess, tc_guess],
        eval_2d,
        |u| finite_diff_jacobian(u, ncfg.fd_eps, &eval_2d),
        &ncfg,
    )?;

    let t_f = nr.x[0];
    let t_c = nr.x[1];
    let (lam_f, lam_c) = lam_pair(t_f, t_c);
    let t_phase0 = phase0_end(t_f, lam_f, lam_c);
    let t_lim = if mr_at_pb > params.c_cartel {
        let dt_lim = ((pb - params.c_cartel) / (mr_at_pb - params.c_cartel)).ln() / r;
        (t_c - dt_lim).clamp(t_f, t_c)
    } else {
        t_f
    };

    let mut intervals = Vec::new();
    if t_phase0 > 1e-12 && t_phase0 < t_f - 1e-12 {
        intervals.push((0.0, t_phase0));
        intervals.push((t_phase0, t_f));
    } else {
        intervals.push((0.0, t_f));
    }
    if t_lim > t_f + 1e-12 {
        intervals.push((t_f, t_lim));
    }
    if t_c > t_lim + 1e-12 {
        intervals.push((t_lim, t_c));
    }

    let mut fringe_npv = 0.0_f64;
    let mut cartel_npv = 0.0_f64;
    let mut total_welfare = 0.0_f64;
    for &(ta, tb) in &intervals {
        fringe_npv += quad.integrate_on(ta, tb, |t| {
            let (p, _, qf, _) = eval_point(t, t_f, lam_f, lam_c);
            (-r * t).exp() * (p - params.c_fringe) * qf
        })?;
        cartel_npv += quad.integrate_on(ta, tb, |t| {
            let (p, qc, _, _) = eval_point(t, t_f, lam_f, lam_c);
            (-r * t).exp() * (p - params.c_cartel) * qc
        })?;
        total_welfare += quad.integrate_on(ta, tb, |t| {
            let (_, qc, qf, _) = eval_point(t, t_f, lam_f, lam_c);
            let u = params
                .demand
                .gross_flow(MarketStructure::Competitive, qc + qf);
            (-r * t).exp() * (u - params.c_cartel * qc - params.c_fringe * qf)
        })?;
    }

    let mut times = Vec::with_capacity(n_time_points);
    let mut prices = Vec::with_capacity(n_time_points);
    let mut q_cartel = Vec::with_capacity(n_time_points);
    let mut q_fringe = Vec::with_capacity(n_time_points);
    let mut s_cartel_path = Vec::with_capacity(n_time_points);
    let mut s_fringe_path = Vec::with_capacity(n_time_points);
    let mut phases = Vec::with_capacity(n_time_points);

    for k in 0..n_time_points {
        let t = t_c * (k as f64) / ((n_time_points - 1) as f64);
        let (p, qc, qf, ph) = eval_point(t, t_f, lam_f, lam_c);
        let sf_rem = if t >= t_f {
            0.0
        } else if t < t_phase0 && t_phase0 < t_f - 1e-12 {
            (quad.integrate_on(t, t_phase0, |u| eval_point(u, t_f, lam_f, lam_c).2)?
                + quad.integrate_on(t_phase0, t_f, |u| eval_point(u, t_f, lam_f, lam_c).2)?)
            .max(0.0)
        } else {
            quad.integrate_on(t, t_f, |u| eval_point(u, t_f, lam_f, lam_c).2)?
                .max(0.0)
        };
        let sc_rem = if t >= t_c {
            0.0
        } else {
            let mut acc = 0.0;
            if t < t_f {
                let start_p1 = t.max(t_phase0);
                if start_p1 < t_f - 1e-12 {
                    acc +=
                        quad.integrate_on(start_p1, t_f, |u| eval_point(u, t_f, lam_f, lam_c).1)?;
                }
                if t_lim > t_f {
                    acc += quad.integrate_on(t_f, t_lim, |u| eval_point(u, t_f, lam_f, lam_c).1)?;
                }
                acc += q_b * (t_c - t_lim);
            } else if t < t_lim {
                acc += quad.integrate_on(t, t_lim, |u| eval_point(u, t_f, lam_f, lam_c).1)?;
                acc += q_b * (t_c - t_lim);
            } else {
                acc += q_b * (t_c - t);
            }
            acc.max(0.0)
        };

        times.push(t);
        prices.push(p);
        q_cartel.push(qc);
        q_fringe.push(qf);
        s_cartel_path.push(sc_rem);
        s_fringe_path.push(sf_rem);
        phases.push(ph);
    }

    let (cp0, ct, mp0, mt) = reference_benchmarks(params);
    Ok(SalantOlneResult {
        t_phase0,
        t_fringe_exhaustion: t_f,
        t_cartel_exhaustion: t_c,
        lambda_fringe: lam_f,
        lambda_cartel: lam_c,
        initial_price: prices[0],
        fringe_npv,
        cartel_npv,
        total_welfare,
        competitive_price0: cp0,
        competitive_exhaustion: ct,
        monopoly_price0: mp0,
        monopoly_exhaustion: mt,
        times,
        prices,
        q_cartel,
        q_fringe,
        s_cartel_path,
        s_fringe_path,
        phases,
        residual_norm: nr.residual_norm,
        iterations: nr.iterations,
    })
}

/// Solve the Salant (1976) OPEC dominant-firm competitive-fringe Open-Loop
/// Cournot-Nash Equilibrium (OLNE) to high precision ($\le 10^{-12}$).
pub fn solve_salant_olne(params: &SalantParams, n_time_points: usize) -> Result<SalantOlneResult> {
    params.validate()?;
    if n_time_points < 4 {
        return Err(HotellingError::invalid_param(
            "n_time_points",
            "must be >= 4",
        ));
    }

    match params.demand {
        DemandSpec::Linear { a, b, backstop } => match backstop {
            Some(pb) if pb < a => solve_salant_with_backstop(params, pb, n_time_points),
            _ => solve_salant_linear_no_backstop(params, a, b, n_time_points),
        },
        DemandSpec::Isoelastic { backstop, .. } => match backstop {
            Some(pb) => solve_salant_with_backstop(params, pb, n_time_points),
            None => Err(HotellingError::invalid_param(
                "demand.backstop",
                "isoelastic Salant OLNE requires a finite backstop price",
            )),
        },
    }
}

/// Bilinear interpolation on a uniform 2D grid `(x_grid, y_grid)`.
fn bilinear_eval(x_grid: &[f64], y_grid: &[f64], z: &[f64], x: f64, y: f64) -> f64 {
    let nx = x_grid.len();
    let ny = y_grid.len();
    let xc = x.clamp(x_grid[0], x_grid[nx - 1]);
    let yc = y.clamp(y_grid[0], y_grid[ny - 1]);

    let dx = (x_grid[nx - 1] - x_grid[0]) / ((nx - 1) as f64);
    let dy = (y_grid[ny - 1] - y_grid[0]) / ((ny - 1) as f64);

    let fx = if dx > 0.0 {
        ((xc - x_grid[0]) / dx).clamp(0.0, (nx - 1) as f64)
    } else {
        0.0
    };
    let fy = if dy > 0.0 {
        ((yc - y_grid[0]) / dy).clamp(0.0, (ny - 1) as f64)
    } else {
        0.0
    };

    let ix = (fx.floor() as usize).min(nx - 2);
    let iy = (fy.floor() as usize).min(ny - 2);
    let tx = (fx - (ix as f64)).clamp(0.0, 1.0);
    let ty = (fy - (iy as f64)).clamp(0.0, 1.0);

    let z00 = z[ix * ny + iy];
    let z01 = z[ix * ny + (iy + 1)];
    let z10 = z[(ix + 1) * ny + iy];
    let z11 = z[(ix + 1) * ny + (iy + 1)];

    (1.0 - tx) * (1.0 - ty) * z00 + (1.0 - tx) * ty * z01 + tx * (1.0 - ty) * z10 + tx * ty * z11
}

/// Solve the discrete-time Markov-Perfect (Feedback) dynamic Cournot-Nash
/// equilibrium via backward induction over the 2D reserve state space $(S_C, S_F)$.
///
/// The competitive fringe is modeled as an atomistic price-taking sector whose
/// per-unit reserve shadow value $\lambda_{F,t}(S_C, S_F)$ satisfies the
/// Bellman complementarity condition
/// $\lambda_{F,t} = \max(P_t - c_F, \beta \lambda_{F,t+1}(S_C', S_F'))$,
/// while the dominant cartel best-responds strategically to the fringe's
/// supply choice in every state.
pub fn solve_salant_mpne(
    params: &SalantParams,
    config: &SalantMpneConfig,
) -> Result<SalantMpneResult> {
    params.validate()?;
    HotellingError::check_positive("config.dt", config.dt)?;
    HotellingError::check_positive("config.tol", config.tol)?;
    if config.horizon_periods < 2 {
        return Err(HotellingError::invalid_param(
            "config.horizon_periods",
            "must be >= 2",
        ));
    }
    if config.n_cartel_grid < 5 || config.n_fringe_grid < 5 {
        return Err(HotellingError::invalid_param(
            "config.n_cartel_grid/n_fringe_grid",
            "stock grids must have at least 5 nodes in each dimension",
        ));
    }

    let nc = config.n_cartel_grid;
    let nf = config.n_fringe_grid;
    let dt = config.dt;
    let beta = (-params.r * dt).exp();
    let n_t = config.horizon_periods;

    let mut s_c_grid = Vec::with_capacity(nc);
    for i in 0..nc {
        s_c_grid.push(params.s_cartel * (i as f64) / ((nc - 1) as f64));
    }
    let mut s_f_grid = Vec::with_capacity(nf);
    for j in 0..nf {
        s_f_grid.push(params.s_fringe * (j as f64) / ((nf - 1) as f64));
    }

    let q_sat = match params.demand {
        DemandSpec::Linear { a, b, .. } => a / b,
        DemandSpec::Isoelastic { .. } => (params.s_cartel + params.s_fringe) / dt,
    };

    let grid_len = nc * nf;
    let mut v_c = vec![0.0_f64; grid_len];
    let mut v_f = vec![0.0_f64; grid_len];
    let mut lam_f = vec![0.0_f64; grid_len];
    let mut v_c_new = vec![0.0_f64; grid_len];
    let mut v_f_new = vec![0.0_f64; grid_len];
    let mut lam_f_new = vec![0.0_f64; grid_len];
    // Flat contiguous policy history: pol_hist[t * grid_len + i * nf + j]
    let mut pol_c_hist = vec![0.0_f64; n_t * grid_len];
    let mut pol_f_hist = vec![0.0_f64; n_t * grid_len];
    let mut max_stage_residual = 0.0_f64;

    for t in (0..n_t).rev() {
        v_c_new.fill(0.0);
        v_f_new.fill(0.0);
        lam_f_new.fill(0.0);
        let pol_off = t * grid_len;

        for (i, &sc) in s_c_grid.iter().enumerate() {
            let qc_max = (sc / dt).min(q_sat);
            for (j, &sf) in s_f_grid.iter().enumerate() {
                let qf_max = (sf / dt).min(q_sat);
                let idx = i * nf + j;

                if qc_max <= 1e-14 && qf_max <= 1e-14 {
                    continue;
                }

                // Exact price-taking fringe response q_F*(q_C) via monotone Euler root
                let fringe_response = |qc_val: f64| -> f64 {
                    if qf_max <= 1e-14 {
                        return 0.0;
                    }
                    let sc_next = (sc - qc_val * dt).max(0.0);
                    let euler_f = |qf_try: f64| -> f64 {
                        let p = params.demand.price(qc_val + qf_try);
                        let sf_next = (sf - qf_try * dt).max(0.0);
                        let muc =
                            beta * bilinear_eval(&s_c_grid, &s_f_grid, &lam_f, sc_next, sf_next);
                        p - params.c_fringe - muc
                    };
                    let f0 = euler_f(0.0);
                    if f0 <= 0.0 {
                        return 0.0;
                    }
                    let f1 = euler_f(qf_max);
                    if f1 >= 0.0 {
                        return qf_max;
                    }
                    brent_root(0.0, qf_max, config.tol.min(1e-11), 80, euler_f).unwrap_or(0.0)
                };

                // Exact cartel best response q_C*(q_F)
                let cartel_br = |qf_val: f64| -> Result<f64> {
                    if qc_max <= 1e-14 {
                        return Ok(0.0);
                    }
                    let sf_next = (sf - qf_val * dt).max(0.0);
                    let (q_opt, _) = brent_maximize(0.0, qc_max, 1e-11, 80, |q_try| {
                        let p = params.demand.price(q_try + qf_val);
                        let sc_next = (sc - q_try * dt).max(0.0);
                        (p - params.c_cartel) * q_try * dt
                            + beta * bilinear_eval(&s_c_grid, &s_f_grid, &v_c, sc_next, sf_next)
                    })?;
                    Ok(q_opt)
                };

                let (qc, qf) = if qc_max <= 1e-14 {
                    (0.0, fringe_response(0.0))
                } else if qf_max <= 1e-14 {
                    (cartel_br(0.0)?, 0.0)
                } else {
                    let h = |qc_try: f64| -> f64 {
                        let qf_r = fringe_response(qc_try);
                        cartel_br(qf_r).unwrap_or(qc_try) - qc_try
                    };
                    let h0 = h(0.0);
                    let qc_eq = if h0 <= 0.0 {
                        0.0
                    } else {
                        let h1 = h(qc_max);
                        if h1 >= 0.0 {
                            qc_max
                        } else {
                            brent_root(
                                0.0,
                                qc_max,
                                config.tol.min(1e-10),
                                config.max_stage_iter.max(80),
                                h,
                            )?
                        }
                    };
                    let qf_eq = fringe_response(qc_eq);
                    (qc_eq, qf_eq)
                };

                let qc_check = cartel_br(qf)?;
                let qf_check = fringe_response(qc);
                let stage_res = (qc_check - qc).abs().max((qf_check - qf).abs());
                if stage_res > max_stage_residual {
                    max_stage_residual = stage_res;
                }

                let p = params.demand.price(qc + qf);
                let sc_next = (sc - qc * dt).max(0.0);
                let sf_next = (sf - qf * dt).max(0.0);
                v_c_new[idx] = (p - params.c_cartel) * qc * dt
                    + beta * bilinear_eval(&s_c_grid, &s_f_grid, &v_c, sc_next, sf_next);
                v_f_new[idx] = (p - params.c_fringe) * qf * dt
                    + beta * bilinear_eval(&s_c_grid, &s_f_grid, &v_f, sc_next, sf_next);
                let cont_lam_f =
                    beta * bilinear_eval(&s_c_grid, &s_f_grid, &lam_f, sc_next, sf_next);
                lam_f_new[idx] = (p - params.c_fringe).max(cont_lam_f).max(0.0);
                pol_c_hist[pol_off + idx] = qc;
                pol_f_hist[pol_off + idx] = qf;
            }
        }

        std::mem::swap(&mut v_c, &mut v_c_new);
        std::mem::swap(&mut v_f, &mut v_f_new);
        std::mem::swap(&mut lam_f, &mut lam_f_new);
    }

    // Forward-simulate equilibrium trajectory from (S_{C,0}, S_{F,0})
    let mut times = Vec::with_capacity(n_t + 1);
    let mut prices = Vec::with_capacity(n_t + 1);
    let mut q_cartel = Vec::with_capacity(n_t + 1);
    let mut q_fringe = Vec::with_capacity(n_t + 1);
    let mut s_cartel_path = Vec::with_capacity(n_t + 1);
    let mut s_fringe_path = Vec::with_capacity(n_t + 1);

    let mut sc = params.s_cartel;
    let mut sf = params.s_fringe;
    let mut c_npv = NeumaierSum::new();
    let mut f_npv = NeumaierSum::new();

    for t in 0..n_t {
        let pol_off = t * grid_len;
        let qc = bilinear_eval(
            &s_c_grid,
            &s_f_grid,
            &pol_c_hist[pol_off..pol_off + grid_len],
            sc,
            sf,
        )
        .clamp(0.0, sc / dt);
        let qf = bilinear_eval(
            &s_c_grid,
            &s_f_grid,
            &pol_f_hist[pol_off..pol_off + grid_len],
            sc,
            sf,
        )
        .clamp(0.0, sf / dt);
        let p = params.demand.price(qc + qf);
        let t_val = (t as f64) * dt;
        let disc = (-params.r * t_val).exp();
        c_npv.add(disc * (p - params.c_cartel) * qc * dt);
        f_npv.add(disc * (p - params.c_fringe) * qf * dt);

        times.push(t_val);
        prices.push(p);
        q_cartel.push(qc);
        q_fringe.push(qf);
        s_cartel_path.push(sc);
        s_fringe_path.push(sf);

        sc = (sc - qc * dt).max(0.0);
        sf = (sf - qf * dt).max(0.0);
    }

    times.push((n_t as f64) * dt);
    prices.push(params.demand.price(0.0));
    q_cartel.push(0.0);
    q_fringe.push(0.0);
    s_cartel_path.push(sc);
    s_fringe_path.push(sf);

    Ok(SalantMpneResult {
        s_cartel_grid: s_c_grid,
        s_fringe_grid: s_f_grid,
        v_cartel: v_c,
        v_fringe: v_f,
        times,
        prices,
        q_cartel,
        q_fringe,
        s_cartel_path,
        s_fringe_path,
        cartel_npv: c_npv.total(),
        fringe_npv: f_npv.total(),
        max_stage_residual,
    })
}
