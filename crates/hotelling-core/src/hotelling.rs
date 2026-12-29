//! Hotelling (1931) exhaustible resource extraction with constant, convex, and
//! stock-dependent extraction costs via closed-form analysis, Pontryagin BVP,
//! discrete-time Bellman VFI, and Chebyshev collocation.

use crate::error::{HotellingError, Result};
use crate::linalg::{norm_inf_unrolled4, solve_lu_into, LuWorkspace, Matrix};
use crate::numerics::{
    brent_maximize, brent_root, clenshaw_eval, ChebyshevBasis, ChebyshevNodeKind, NeumaierSum,
    PchipSpline,
};

/// Industry market structure for exhaustible resource extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarketStructure {
    /// Price-taking competitive industry (equivalently social planner maximizing surplus).
    Competitive,
    /// Single monopolist maximizing present discounted profit.
    Monopoly,
}

/// Inverse market demand specification $P(q)$ with optional backstop price cap.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DemandSpec {
    /// Linear inverse demand $P(q) = a - b q$ with optional backstop cap $\bar{P}_B$.
    Linear {
        /// Choke price intercept $a > 0$.
        a: f64,
        /// Demand slope $b > 0$.
        b: f64,
        /// Optional backstop technology price $\bar{P}_B \in (0, a)$.
        backstop: Option<f64>,
    },
    /// Isoelastic inverse demand $P(q) = A q^{-1/\epsilon}$ with optional backstop cap.
    Isoelastic {
        /// Scale parameter $A > 0$.
        scale: f64,
        /// Price elasticity of demand $\epsilon > 0$ (must satisfy $\epsilon > 1$ for monopoly).
        elasticity: f64,
        /// Optional backstop technology price $\bar{P}_B > 0$.
        backstop: Option<f64>,
    },
}

impl DemandSpec {
    /// Validate demand parameters for the requested market structure.
    pub fn validate(&self, market: MarketStructure) -> Result<()> {
        match *self {
            Self::Linear { a, b, backstop } => {
                HotellingError::check_positive("demand.a", a)?;
                HotellingError::check_positive("demand.b", b)?;
                if let Some(pb) = backstop {
                    HotellingError::check_positive("demand.backstop", pb)?;
                }
                Ok(())
            }
            Self::Isoelastic {
                scale,
                elasticity,
                backstop,
            } => {
                HotellingError::check_positive("demand.scale", scale)?;
                HotellingError::check_positive("demand.elasticity", elasticity)?;
                if market == MarketStructure::Monopoly && elasticity <= 1.0 {
                    return Err(HotellingError::invalid_param(
                        "demand.elasticity",
                        format!(
                            "monopoly isoelastic demand requires elasticity > 1, got {elasticity}"
                        ),
                    ));
                }
                if let Some(pb) = backstop {
                    HotellingError::check_positive("demand.backstop", pb)?;
                }
                Ok(())
            }
        }
    }

    /// Effective market price $P_{\text{eff}}(q)$ at extraction rate $q \ge 0$.
    pub fn price(&self, q: f64) -> f64 {
        let q_pos = q.max(0.0);
        match *self {
            Self::Linear { a, b, backstop } => {
                let raw = (a - b * q_pos).max(0.0);
                match backstop {
                    Some(pb) => raw.min(pb),
                    None => raw,
                }
            }
            Self::Isoelastic {
                scale,
                elasticity,
                backstop,
            } => {
                if q_pos <= 0.0 {
                    return backstop.unwrap_or(f64::INFINITY);
                }
                let raw = scale * q_pos.powf(-1.0 / elasticity);
                match backstop {
                    Some(pb) => raw.min(pb),
                    None => raw,
                }
            }
        }
    }

    /// Gross flow objective $W(q)$: consumer surplus + revenue $U(q)$ under
    /// competition, or total revenue $P(q) q$ under monopoly.
    pub fn gross_flow(&self, market: MarketStructure, q: f64) -> f64 {
        let q_pos = q.max(0.0);
        if q_pos == 0.0 {
            return 0.0;
        }
        match *self {
            Self::Linear { a, b, backstop } => match market {
                MarketStructure::Competitive => {
                    let q_max = a / b;
                    let q_eff = q_pos.min(q_max);
                    match backstop {
                        Some(pb) if pb < a => {
                            let q_b = (a - pb) / b;
                            if q_eff <= q_b {
                                pb * q_eff
                            } else {
                                pb * q_b + a * (q_eff - q_b) - 0.5 * b * (q_eff * q_eff - q_b * q_b)
                            }
                        }
                        _ => a * q_eff - 0.5 * b * q_eff * q_eff,
                    }
                }
                MarketStructure::Monopoly => self.price(q_pos) * q_pos,
            },
            Self::Isoelastic {
                scale,
                elasticity,
                backstop,
            } => match market {
                MarketStructure::Competitive => {
                    let p_exp = 1.0 - 1.0 / elasticity;
                    match backstop {
                        Some(pb) => {
                            let q_b = (scale / pb).powf(elasticity);
                            if q_pos <= q_b {
                                pb * q_pos
                            } else if p_exp.abs() < 1e-12 {
                                pb * q_b + scale * (q_pos / q_b).ln()
                            } else {
                                pb * q_b + (scale / p_exp) * (q_pos.powf(p_exp) - q_b.powf(p_exp))
                            }
                        }
                        None => {
                            if p_exp.abs() < 1e-12 {
                                scale * q_pos.ln()
                            } else {
                                (scale / p_exp) * q_pos.powf(p_exp)
                            }
                        }
                    }
                }
                MarketStructure::Monopoly => self.price(q_pos) * q_pos,
            },
        }
    }

    /// Effective choke price $\bar{P}_{\text{eff}} = \lim_{q \to 0^+} P_{\text{eff}}(q)$.
    pub fn effective_choke_price(&self) -> f64 {
        match *self {
            Self::Linear { a, backstop, .. } => match backstop {
                Some(pb) => a.min(pb),
                None => a,
            },
            Self::Isoelastic { backstop, .. } => backstop.unwrap_or(f64::INFINITY),
        }
    }

    /// Optimal interior extraction $q \ge 0$ solving $W'(q) = \text{target\_mc}$
    /// for a constant marginal opportunity cost `target_mc` (inclusive of scarcity rent).
    pub fn invert_marginal_flow(&self, market: MarketStructure, target_mc: f64) -> f64 {
        self.invert_marginal_flow_inner(market, target_mc, false)
    }

    /// Variant of [`Self::invert_marginal_flow`] that optionally returns the
    /// positive left-limit extraction $q_b = \lim_{P \to \bar{P}_b^-} D(P)$ when
    /// `target_mc` sits on the binding backstop boundary (needed at $t = T^{*-}$
    /// in backward-time Pontryagin BVP integration).
    pub(crate) fn invert_marginal_flow_inner(
        &self,
        market: MarketStructure,
        target_mc: f64,
        include_backstop_boundary: bool,
    ) -> f64 {
        match *self {
            Self::Linear { a, b, backstop } => {
                let kappa = match market {
                    MarketStructure::Competitive => 1.0,
                    MarketStructure::Monopoly => 2.0,
                };
                match backstop {
                    Some(pb) if pb < a => {
                        let cutoff = if include_backstop_boundary {
                            pb + 1e-13 * (1.0 + pb)
                        } else {
                            pb
                        };
                        if target_mc > cutoff || (!include_backstop_boundary && target_mc >= pb) {
                            return 0.0;
                        }
                        let q_b = (a - pb) / b;
                        match market {
                            MarketStructure::Competitive => ((a - target_mc) / b).max(q_b),
                            MarketStructure::Monopoly => {
                                let mr_at_qb = 2.0 * pb - a;
                                if target_mc >= mr_at_qb {
                                    q_b
                                } else {
                                    ((a - target_mc) / (2.0 * b)).max(q_b)
                                }
                            }
                        }
                    }
                    _ => ((a - target_mc) / (kappa * b)).max(0.0),
                }
            }
            Self::Isoelastic {
                scale,
                elasticity,
                backstop,
            } => {
                if target_mc <= 0.0 {
                    return 1e6;
                }
                if let Some(pb) = backstop {
                    let cutoff = if include_backstop_boundary {
                        pb + 1e-13 * (1.0 + pb)
                    } else {
                        pb
                    };
                    if target_mc > cutoff || (!include_backstop_boundary && target_mc >= pb) {
                        return 0.0;
                    }
                    let q_b = (scale / pb).powf(elasticity);
                    let factor = match market {
                        MarketStructure::Competitive => 1.0,
                        MarketStructure::Monopoly => 1.0 - 1.0 / elasticity,
                    };
                    let mr_at_qb = factor * pb;
                    if target_mc >= mr_at_qb {
                        return q_b;
                    }
                    return ((factor * scale) / target_mc).powf(elasticity).max(q_b);
                }
                let factor = match market {
                    MarketStructure::Competitive => 1.0,
                    MarketStructure::Monopoly => 1.0 - 1.0 / elasticity,
                };
                ((factor * scale) / target_mc).powf(elasticity)
            }
        }
    }
}

/// Extraction cost function $C(q, S)$ supporting stock-dependent depletion costs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExtractionCostSpec {
    /// Constant unit extraction cost $C(q, S) = c_0 q$.
    Constant {
        /// Unit marginal cost $c_0 \ge 0$.
        c0: f64,
    },
    /// Quadratic convex flow cost $C(q, S) = c_0 q + \frac{1}{2} c_1 q^2$.
    ConvexFlow {
        /// Base unit cost $c_0 \ge 0$.
        c0: f64,
        /// Convex flow cost slope $c_1 \ge 0$.
        c1: f64,
    },
    /// Stock-dependent inverse-power unit cost $c(S) = c_0 + c_s (S + \varepsilon_S)^{-\alpha}$.
    StockInversePower {
        /// Asymptotic floor unit cost $c_0 \ge 0$.
        c0: f64,
        /// Stock-depletion cost multiplier $c_s \ge 0$.
        c_s: f64,
        /// Depletion exponent $\alpha > 0$.
        alpha: f64,
        /// Regularization offset $\varepsilon_S \ge 0$.
        eps_s: f64,
    },
    /// Cumulative-extraction degradation $c(S) = c_0 + c_s (S_0 - S)^\eta$.
    CumulativeDepletion {
        /// Initial unit cost at $S = S_0$, $c_0 \ge 0$.
        c0: f64,
        /// Cost escalation coefficient $c_s \ge 0$.
        c_s: f64,
        /// Escalation exponent $\eta > 0$.
        eta: f64,
    },
}

impl ExtractionCostSpec {
    /// Validate cost specification parameters.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Constant { c0 } => {
                HotellingError::check_non_negative("cost.c0", c0)?;
            }
            Self::ConvexFlow { c0, c1 } => {
                HotellingError::check_non_negative("cost.c0", c0)?;
                HotellingError::check_non_negative("cost.c1", c1)?;
            }
            Self::StockInversePower {
                c0,
                c_s,
                alpha,
                eps_s,
            } => {
                HotellingError::check_non_negative("cost.c0", c0)?;
                HotellingError::check_non_negative("cost.c_s", c_s)?;
                HotellingError::check_positive("cost.alpha", alpha)?;
                HotellingError::check_non_negative("cost.eps_s", eps_s)?;
            }
            Self::CumulativeDepletion { c0, c_s, eta } => {
                HotellingError::check_non_negative("cost.c0", c0)?;
                HotellingError::check_non_negative("cost.c_s", c_s)?;
                HotellingError::check_positive("cost.eta", eta)?;
            }
        }
        Ok(())
    }

    /// Instantaneous extraction cost $C(q, S)$ at extraction rate $q \ge 0$ and stock $S \ge 0$.
    pub fn total_flow_cost(&self, s0: f64, q: f64, s: f64) -> f64 {
        let q_pos = q.max(0.0);
        match *self {
            Self::Constant { c0 } => c0 * q_pos,
            Self::ConvexFlow { c0, c1 } => c0 * q_pos + 0.5 * c1 * q_pos * q_pos,
            Self::StockInversePower {
                c0,
                c_s,
                alpha,
                eps_s,
            } => {
                let denom = (s.max(0.0) + eps_s).max(1e-12);
                (c0 + c_s * denom.powf(-alpha)) * q_pos
            }
            Self::CumulativeDepletion { c0, c_s, eta } => {
                let cum = (s0 - s).max(0.0);
                (c0 + c_s * cum.powf(eta)) * q_pos
            }
        }
    }

    /// Marginal cost with respect to extraction rate $C_q(q, S)$.
    pub fn marginal_cost_q(&self, s0: f64, q: f64, s: f64) -> f64 {
        let q_pos = q.max(0.0);
        match *self {
            Self::Constant { c0 } => c0,
            Self::ConvexFlow { c0, c1 } => c0 + c1 * q_pos,
            Self::StockInversePower {
                c0,
                c_s,
                alpha,
                eps_s,
            } => {
                let denom = (s.max(0.0) + eps_s).max(1e-12);
                c0 + c_s * denom.powf(-alpha)
            }
            Self::CumulativeDepletion { c0, c_s, eta } => {
                let cum = (s0 - s).max(0.0);
                c0 + c_s * cum.powf(eta)
            }
        }
    }

    /// Stock-depletion derivative $C_S(q, S) \le 0$.
    pub fn marginal_cost_s(&self, s0: f64, q: f64, s: f64) -> f64 {
        let q_pos = q.max(0.0);
        match *self {
            Self::Constant { .. } | Self::ConvexFlow { .. } => 0.0,
            Self::StockInversePower {
                c_s, alpha, eps_s, ..
            } => {
                if c_s == 0.0 || q_pos == 0.0 {
                    return 0.0;
                }
                let denom = (s.max(0.0) + eps_s).max(1e-12);
                -alpha * c_s * denom.powf(-alpha - 1.0) * q_pos
            }
            Self::CumulativeDepletion { c_s, eta, .. } => {
                if c_s == 0.0 || q_pos == 0.0 {
                    return 0.0;
                }
                let cum = (s0 - s).max(0.0);
                if cum == 0.0 && eta < 1.0 {
                    0.0
                } else {
                    -eta * c_s * cum.powf(eta - 1.0) * q_pos
                }
            }
        }
    }

    /// Discrete-time period extraction cost over step $\Delta t$ extracting rate $q$
    /// (stock reduction $\Delta S = q \Delta t$), integrating stock-dependent costs
    /// exactly over $[S - \Delta S, S]$.
    pub fn period_cost(&self, s0: f64, q_rate: f64, s: f64, dt: f64) -> f64 {
        let q_pos = q_rate.max(0.0);
        let ds = (q_pos * dt).min(s.max(0.0));
        if ds <= 0.0 {
            return 0.0;
        }
        match *self {
            Self::Constant { c0 } => c0 * ds,
            Self::ConvexFlow { c0, c1 } => {
                let q_eff = ds / dt;
                (c0 * q_eff + 0.5 * c1 * q_eff * q_eff) * dt
            }
            Self::StockInversePower {
                c0,
                c_s,
                alpha,
                eps_s,
            } => {
                if c_s == 0.0 {
                    return c0 * ds;
                }
                let s_hi = s + eps_s;
                let s_lo = (s - ds).max(0.0) + eps_s;
                if s_lo <= 1e-12 {
                    return f64::INFINITY;
                }
                let stock_part = if (alpha - 1.0).abs() < 1e-10 {
                    c_s * (s_hi / s_lo).ln()
                } else {
                    let p = 1.0 - alpha;
                    (c_s / p) * (s_hi.powf(p) - s_lo.powf(p))
                };
                c0 * ds + stock_part
            }
            Self::CumulativeDepletion { c0, c_s, eta } => {
                if c_s == 0.0 {
                    return c0 * ds;
                }
                let u_lo = (s0 - s).max(0.0);
                let u_hi = (s0 - (s - ds)).max(u_lo);
                let p = eta + 1.0;
                c0 * ds + (c_s / p) * (u_hi.powf(p) - u_lo.powf(p))
            }
        }
    }

    /// Economic exhaustion stock $S_{\text{econ}} \in [0, S_0]$ where $C_q(0, S_{\text{econ}}) = \bar{P}$,
    /// or `0.0` if physical exhaustion occurs first.
    pub fn economic_exhaustion_stock(&self, s0: f64, choke_price: f64) -> f64 {
        if !choke_price.is_finite() {
            return 0.0;
        }
        match *self {
            Self::Constant { c0 } | Self::ConvexFlow { c0, .. } => {
                if c0 >= choke_price {
                    s0
                } else {
                    0.0
                }
            }
            Self::StockInversePower {
                c0,
                c_s,
                alpha,
                eps_s,
            } => {
                if c0 >= choke_price {
                    return s0;
                }
                if c_s == 0.0 {
                    return 0.0;
                }
                let c_zero = if eps_s > 0.0 {
                    c0 + c_s * eps_s.powf(-alpha)
                } else {
                    f64::INFINITY
                };
                if c_zero <= choke_price {
                    0.0
                } else {
                    let s_econ = (c_s / (choke_price - c0)).powf(1.0 / alpha) - eps_s;
                    s_econ.clamp(0.0, s0)
                }
            }
            Self::CumulativeDepletion { c0, c_s, eta } => {
                if c0 >= choke_price {
                    return s0;
                }
                if c_s == 0.0 {
                    return 0.0;
                }
                let c_zero = c0 + c_s * s0.powf(eta);
                if c_zero <= choke_price {
                    0.0
                } else {
                    let max_cum = ((choke_price - c0) / c_s).powf(1.0 / eta);
                    (s0 - max_cum).clamp(0.0, s0)
                }
            }
        }
    }
}

/// Complete specification of a Hotelling (1931) exhaustible resource problem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotellingParams {
    /// Initial resource stock $S_0 > 0$.
    pub s0: f64,
    /// Continuous-time discount rate $r > 0$.
    pub r: f64,
    /// Inverse demand function.
    pub demand: DemandSpec,
    /// Extraction cost specification.
    pub cost: ExtractionCostSpec,
    /// Industry market structure (competitive or monopoly).
    pub market: MarketStructure,
}

impl HotellingParams {
    /// Validate all Hotelling model parameters.
    pub fn validate(&self) -> Result<()> {
        HotellingError::check_positive("s0", self.s0)?;
        HotellingError::check_positive("r", self.r)?;
        self.demand.validate(self.market)?;
        self.cost.validate()?;
        Ok(())
    }

    /// Optimal extraction rate $q^*(S, \lambda)$ maximizing $W(q) - C(q, S) - \lambda q$.
    pub(crate) fn optimal_extraction_rate(&self, s: f64, lambda: f64) -> f64 {
        self.optimal_extraction_rate_with_boundary(s, lambda, false)
    }

    /// Optimal extraction rate with optional left-limit continuity at a binding
    /// backstop boundary ($t \to T^{*-}$).
    pub(crate) fn optimal_extraction_rate_with_boundary(
        &self,
        s: f64,
        lambda: f64,
        include_backstop_boundary: bool,
    ) -> f64 {
        match self.cost {
            ExtractionCostSpec::ConvexFlow { c0, c1 } if c1 > 0.0 => match self.demand {
                DemandSpec::Linear { a, b, backstop } => {
                    let kappa = match self.market {
                        MarketStructure::Competitive => 1.0,
                        MarketStructure::Monopoly => 2.0,
                    };
                    if let Some(pb) = backstop {
                        if pb < a {
                            let q_b = (a - pb) / b;
                            // Check if optimum lies on flat backstop segment q <= q_b
                            let q_flat = ((pb - c0 - lambda) / c1).max(0.0);
                            if q_flat <= q_b {
                                return q_flat;
                            }
                            let q_int = ((a - c0 - lambda) / (kappa * b + c1)).max(0.0);
                            return q_int.max(q_b);
                        }
                    }
                    ((a - c0 - lambda) / (kappa * b + c1)).max(0.0)
                }
                DemandSpec::Isoelastic { .. } => {
                    // Solve W'(q) - c0 - c1*q = lambda via 1D Brent root
                    let upper = self
                        .demand
                        .invert_marginal_flow(self.market, (c0 + lambda).max(1e-9))
                        .min(1e6);
                    if upper <= 1e-14 {
                        return 0.0;
                    }
                    let f = |q: f64| -> f64 {
                        let p = self.demand.price(q);
                        let mr = match self.market {
                            MarketStructure::Competitive => p,
                            MarketStructure::Monopoly => {
                                if let DemandSpec::Isoelastic {
                                    elasticity,
                                    backstop,
                                    ..
                                } = self.demand
                                {
                                    if backstop.is_some_and(|pb| p >= pb - 1e-12) {
                                        p
                                    } else {
                                        (1.0 - 1.0 / elasticity) * p
                                    }
                                } else {
                                    p
                                }
                            }
                        };
                        mr - c0 - c1 * q - lambda
                    };
                    if f(1e-12) <= 0.0 {
                        0.0
                    } else if f(upper) >= 0.0 {
                        upper
                    } else {
                        brent_root(1e-12, upper, 1e-13, 100, f).unwrap_or(0.0)
                    }
                }
            },
            _ => {
                let unit_mc = self.cost.marginal_cost_q(self.s0, 0.0, s);
                self.demand.invert_marginal_flow_inner(
                    self.market,
                    unit_mc + lambda,
                    include_backstop_boundary,
                )
            }
        }
    }
}

/// Time-path solution of a Hotelling extraction problem.
#[derive(Debug, Clone, PartialEq)]
pub struct HotellingTrajectory {
    /// Time grid $t_0, \dots, t_{N-1}$.
    pub times: Vec<f64>,
    /// Remaining stock trajectory $S(t_k)$.
    pub stocks: Vec<f64>,
    /// Optimal extraction rate trajectory $q(t_k)$.
    pub extractions: Vec<f64>,
    /// Market price trajectory $P(t_k)$.
    pub prices: Vec<f64>,
    /// Marginal extraction cost $C_q(q(t_k), S(t_k))$.
    pub marginal_costs: Vec<f64>,
    /// In-situ scarcity rent (co-state) $\lambda(t_k)$.
    pub scarcity_rents: Vec<f64>,
    /// Present discounted social surplus (competitive) or profit (monopoly).
    pub present_value: f64,
    /// Exhaustion date $T^*$ (`f64::INFINITY` for asymptotic isoelastic paths).
    pub exhaustion_time: f64,
    /// Terminal remaining stock $S(T^*)$ (positive under economic exhaustion).
    pub terminal_stock: f64,
}

/// Configuration for discrete-time Bellman Value Function Iteration (VFI).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotellingVfiConfig {
    /// Number of discrete decision periods $T$ (benchmark spec: 100).
    pub horizon_periods: usize,
    /// Step length $\Delta t > 0$ per period ($\beta = e^{-r \Delta t}$).
    pub dt: f64,
    /// Number of stock grid nodes $N_S \ge 5$.
    pub n_stock_grid: usize,
    /// If `true`, iterate to infinite-horizon fixed point; if `false`, run `horizon_periods` backward steps.
    pub infinite_horizon: bool,
    /// Bellman convergence tolerance (infinite-horizon mode).
    pub tol: f64,
    /// Maximum Bellman iterations (infinite-horizon mode).
    pub max_iter: usize,
    /// Number of Howard policy-evaluation steps per policy improvement (0 disables Howard acceleration).
    pub howard_steps: usize,
}

impl Default for HotellingVfiConfig {
    fn default() -> Self {
        Self {
            horizon_periods: 100,
            dt: 1.0,
            n_stock_grid: 201,
            infinite_horizon: false,
            tol: 1e-10,
            max_iter: 2_000,
            howard_steps: 10,
        }
    }
}

/// Output of discrete-time Bellman Value Function Iteration.
#[derive(Debug, Clone, PartialEq)]
pub struct HotellingVfiSolution {
    /// Stock grid $0 = S_0 < S_1 < \dots < S_{N_S - 1} = S_{\text{init}}$.
    pub stock_grid: Vec<f64>,
    /// Initial-period value function $V_0(S_i)$.
    pub value_function: Vec<f64>,
    /// Initial-period optimal extraction policy $q_0^*(S_i)$.
    pub policy_extraction: Vec<f64>,
    /// Numerical scarcity rent $V_0'(S_i)$.
    pub scarcity_rent: Vec<f64>,
    /// Forward-simulated optimal trajectory starting from $S_0$.
    pub trajectory: HotellingTrajectory,
    /// Bellman iterations executed.
    pub iterations: usize,
    /// Final Bellman residual $\|V^{(k+1)} - V^{(k)}\|_\infty$.
    pub bellman_residual: f64,
}

/// Configuration for Chebyshev collocation of the Hotelling Bellman / HJB equation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotellingChebyshevConfig {
    /// Number of Chebyshev-Lobatto collocation nodes $N \ge 4$.
    pub n_nodes: usize,
    /// Lower stock domain bound $S_{\min} \ge 0$ (set to economic exhaustion stock if positive).
    pub s_min: f64,
    /// Upper stock domain bound $S_{\max} \ge S_0$.
    pub s_max: f64,
    /// Discrete time step $\Delta t$ (used when `continuous_hjb == false`).
    pub dt: f64,
    /// If `true`, solve the continuous-time HJB equation $r V = \max_q \{\pi - q V'\}$;
    /// if `false`, solve the discrete-time Bellman equation.
    pub continuous_hjb: bool,
    /// Collocation residual tolerance.
    pub tol: f64,
    /// Maximum Newton-Kantorovich collocation iterations.
    pub max_iter: usize,
}

/// Output of Chebyshev collocation for the Hotelling value function.
#[derive(Debug, Clone, PartialEq)]
pub struct HotellingChebyshevSolution {
    /// Chebyshev basis on $[S_{\min}, S_{\max}]$.
    pub basis: ChebyshevBasis,
    /// Converged Chebyshev polynomial coefficients $c_0, \dots, c_{N-1}$.
    pub coefficients: Vec<f64>,
    /// Value function at collocation nodes $\hat{V}(S_i)$.
    pub nodal_values: Vec<f64>,
    /// Optimal extraction rate at collocation nodes $q^*(S_i)$.
    pub nodal_extraction: Vec<f64>,
    /// Scarcity rent at collocation nodes $\lambda(S_i) = \hat{V}'(S_i)$.
    pub nodal_scarcity_rent: Vec<f64>,
    /// Infinity norm of collocation residuals $\|R(c^*)\|_\infty$.
    pub max_residual: f64,
    /// Newton-Kantorovich iterations executed.
    pub iterations: usize,
}

/// Solve the strictly increasing convex scalar equation
/// $g(T) = T - \frac{1 - e^{-rT}}{r} = \text{rhs}$ for $T > 0$ via damped Newton-Raphson.
pub(crate) fn solve_hotelling_g_equation(r: f64, rhs: f64) -> Result<f64> {
    HotellingError::check_positive("r", r)?;
    HotellingError::check_non_negative("rhs", rhs)?;
    if rhs == 0.0 {
        return Ok(0.0);
    }
    // Small-rhs asymptotic T ~ sqrt(2 rhs / r); large-rhs asymptotic T ~ rhs + 1/r
    let mut t = if rhs * r < 0.25 {
        (2.0 * rhs / r).sqrt()
    } else {
        rhs + 1.0 / r
    };
    for _ in 0..64 {
        let er = (-r * t).exp();
        let f = t - (1.0 - er) / r - rhs;
        let fp = 1.0 - er;
        if f.abs() <= 1e-15 * (1.0 + rhs) {
            return Ok(t);
        }
        let step = f / fp;
        let t_next = (t - step).max(0.5 * t);
        if (t_next - t).abs() <= 1e-15 * (1.0 + t) {
            return Ok(t_next);
        }
        t = t_next;
    }
    Err(HotellingError::ConvergenceFailure {
        algorithm: String::from("hotelling_g_equation"),
        iterations: 64,
        residual: (t - (1.0 - (-r * t).exp()) / r - rhs).abs(),
    })
}

/// Solve exact closed-form / scalar-Newton Hotelling benchmarks (linear demand
/// with constant MC and optional backstop, or zero-cost isoelastic demand) on a
/// grid of `n_time_points` evaluation times.
pub fn solve_hotelling_analytical(
    params: &HotellingParams,
    n_time_points: usize,
) -> Result<HotellingTrajectory> {
    params.validate()?;
    if n_time_points < 2 {
        return Err(HotellingError::invalid_param(
            "n_time_points",
            "must be >= 2",
        ));
    }

    let c0 = match params.cost {
        ExtractionCostSpec::Constant { c0 } => c0,
        _ => {
            return Err(HotellingError::invalid_param(
                "cost",
                "analytical closed-form solver requires Constant extraction cost; use solve_hotelling_bvp, solve_hotelling_vfi, or solve_hotelling_chebyshev",
            ));
        }
    };

    match params.demand {
        DemandSpec::Linear { a, b, backstop } => {
            let eff_choke = match backstop {
                Some(pb) => a.min(pb),
                None => a,
            };
            if c0 >= eff_choke {
                return Err(HotellingError::invalid_param(
                    "cost.c0",
                    format!("unit cost c0 ({c0}) must be strictly below effective choke price ({eff_choke})"),
                ));
            }

            let delta = a - c0;
            let r = params.r;
            let s0 = params.s0;

            match backstop {
                Some(pb) if pb < a => match params.market {
                    MarketStructure::Competitive => {
                        let delta_b = pb - c0;
                        // Solve delta * T - delta_b * (1 - e^{-rT})/r = b * s0
                        let rhs = b * s0;
                        let mut t_star = (rhs + delta_b / r) / delta;
                        let mut converged = false;
                        let mut last_res = f64::INFINITY;
                        for _ in 0..64 {
                            let er = (-r * t_star).exp();
                            let f = delta * t_star - delta_b * (1.0 - er) / r - rhs;
                            let fp = delta - delta_b * er;
                            last_res = f.abs();
                            if last_res <= 1e-15 * (1.0 + rhs) {
                                converged = true;
                                break;
                            }
                            if !fp.is_finite() || fp <= 0.0 {
                                break;
                            }
                            let next_t = (t_star - f / fp).max(1e-15);
                            if (next_t - t_star).abs() <= 1e-15 * (1.0 + t_star) {
                                t_star = next_t;
                                converged = true;
                                break;
                            }
                            t_star = next_t;
                        }
                        if !converged || !t_star.is_finite() {
                            return Err(HotellingError::ConvergenceFailure {
                                algorithm: String::from("hotelling_analytical_comp_backstop"),
                                iterations: 64,
                                residual: last_res,
                            });
                        }
                        let mut times = Vec::with_capacity(n_time_points);
                        let mut stocks = Vec::with_capacity(n_time_points);
                        let mut extractions = Vec::with_capacity(n_time_points);
                        let mut prices = Vec::with_capacity(n_time_points);
                        let mut marginal_costs = Vec::with_capacity(n_time_points);
                        let mut scarcity_rents = Vec::with_capacity(n_time_points);

                        for k in 0..n_time_points {
                            let t = t_star * (k as f64) / ((n_time_points - 1) as f64);
                            let rem = t_star - t;
                            let er = (-r * rem).exp();
                            let lam = delta_b * er;
                            let q = ((delta - lam) / b).max(0.0);
                            let s = ((delta * rem - delta_b * (1.0 - er) / r) / b).max(0.0);
                            let p = c0 + lam;
                            times.push(t);
                            stocks.push(s);
                            extractions.push(q);
                            prices.push(p);
                            marginal_costs.push(c0);
                            scarcity_rents.push(lam);
                        }
                        let er_t = (-r * t_star).exp();
                        let pv = (delta_b * (1.0 - er_t) * (2.0 * delta - delta_b * (1.0 + er_t)))
                            / (2.0 * b * r);
                        Ok(HotellingTrajectory {
                            times,
                            stocks,
                            extractions,
                            prices,
                            marginal_costs,
                            scarcity_rents,
                            present_value: pv,
                            exhaustion_time: t_star,
                            terminal_stock: 0.0,
                        })
                    }
                    MarketStructure::Monopoly => {
                        let q_b = (a - pb) / b;
                        let delta_b = pb - c0;
                        let mr_at_qb = 2.0 * pb - a;
                        let (t1, t_star, lam_t1) = if mr_at_qb <= c0 {
                            (0.0, s0 / q_b, delta_b)
                        } else {
                            let lam_kink = mr_at_qb - c0;
                            let dt_limit = (delta_b / lam_kink).ln() / r;
                            let s_limit = q_b * dt_limit;
                            if s_limit >= s0 {
                                (0.0, s0 / q_b, delta_b)
                            } else {
                                let s_phase1 = s0 - s_limit;
                                // Solve (delta / (2b)) T1 - (lam_kink / (2br)) (1 - e^{-r T1}) = s_phase1
                                let rhs = 2.0 * b * s_phase1;
                                let mut t1_val = (rhs + lam_kink / r) / delta;
                                let mut converged = false;
                                let mut last_res = f64::INFINITY;
                                for _ in 0..64 {
                                    let er = (-r * t1_val).exp();
                                    let f = delta * t1_val - lam_kink * (1.0 - er) / r - rhs;
                                    let fp = delta - lam_kink * er;
                                    last_res = f.abs();
                                    if last_res <= 1e-15 * (1.0 + rhs) {
                                        converged = true;
                                        break;
                                    }
                                    if !fp.is_finite() || fp <= 0.0 {
                                        break;
                                    }
                                    let next_t = (t1_val - f / fp).max(1e-15);
                                    if (next_t - t1_val).abs() <= 1e-15 * (1.0 + t1_val) {
                                        t1_val = next_t;
                                        converged = true;
                                        break;
                                    }
                                    t1_val = next_t;
                                }
                                if !converged || !t1_val.is_finite() {
                                    return Err(HotellingError::ConvergenceFailure {
                                        algorithm: String::from(
                                            "hotelling_analytical_mon_backstop",
                                        ),
                                        iterations: 64,
                                        residual: last_res,
                                    });
                                }
                                (t1_val, t1_val + dt_limit, lam_kink)
                            }
                        };

                        let mut times = Vec::with_capacity(n_time_points);
                        let mut stocks = Vec::with_capacity(n_time_points);
                        let mut extractions = Vec::with_capacity(n_time_points);
                        let mut prices = Vec::with_capacity(n_time_points);
                        let mut marginal_costs = Vec::with_capacity(n_time_points);
                        let mut scarcity_rents = Vec::with_capacity(n_time_points);

                        for k in 0..n_time_points {
                            let t = t_star * (k as f64) / ((n_time_points - 1) as f64);
                            let (q, p, lam, s) = if t <= t1 && t1 > 0.0 {
                                let rem1 = t1 - t;
                                let er1 = (-r * rem1).exp();
                                let lam_t = lam_t1 * er1;
                                let q_t = (delta - lam_t) / (2.0 * b);
                                let p_t = a - b * q_t;
                                let s_rem_p1 =
                                    (delta * rem1 - lam_t1 * (1.0 - er1) / r) / (2.0 * b);
                                let s_t = (s_rem_p1 + q_b * (t_star - t1)).max(0.0);
                                (q_t, p_t, lam_t, s_t)
                            } else {
                                let lam_t = delta_b * (-r * (t_star - t)).exp();
                                let s_t = (q_b * (t_star - t)).max(0.0);
                                (q_b, pb, lam_t, s_t)
                            };
                            times.push(t);
                            stocks.push(s);
                            extractions.push(q);
                            prices.push(p);
                            marginal_costs.push(c0);
                            scarcity_rents.push(lam);
                        }

                        let pv_p1 = if t1 > 0.0 {
                            let er1 = (-r * t1).exp();
                            ((1.0 - er1) * (delta * delta - lam_t1 * lam_t1 * er1)) / (4.0 * b * r)
                        } else {
                            0.0
                        };
                        let pv_p2 = delta_b * q_b * ((-r * t1).exp() - (-r * t_star).exp()) / r;
                        Ok(HotellingTrajectory {
                            times,
                            stocks,
                            extractions,
                            prices,
                            marginal_costs,
                            scarcity_rents,
                            present_value: pv_p1 + pv_p2,
                            exhaustion_time: t_star,
                            terminal_stock: 0.0,
                        })
                    }
                },
                _ => {
                    let kappa_m = match params.market {
                        MarketStructure::Competitive => 1.0,
                        MarketStructure::Monopoly => 2.0,
                    };
                    let t_star = solve_hotelling_g_equation(r, kappa_m * b * s0 / delta)?;

                    let mut times = Vec::with_capacity(n_time_points);
                    let mut stocks = Vec::with_capacity(n_time_points);
                    let mut extractions = Vec::with_capacity(n_time_points);
                    let mut prices = Vec::with_capacity(n_time_points);
                    let mut marginal_costs = Vec::with_capacity(n_time_points);
                    let mut scarcity_rents = Vec::with_capacity(n_time_points);

                    for k in 0..n_time_points {
                        let t = t_star * (k as f64) / ((n_time_points - 1) as f64);
                        let rem = t_star - t;
                        let er = (-r * rem).exp();
                        let lam = delta * er;
                        let q = (delta / (kappa_m * b)) * (1.0 - er);
                        let s = ((delta / (kappa_m * b)) * (rem - (1.0 - er) / r)).max(0.0);
                        let p = a - b * q;
                        times.push(t);
                        stocks.push(s);
                        extractions.push(q);
                        prices.push(p);
                        marginal_costs.push(c0);
                        scarcity_rents.push(lam);
                    }

                    let one_minus_e = 1.0 - (-r * t_star).exp();
                    let pv = (delta * delta / (2.0 * kappa_m * b * r)) * one_minus_e * one_minus_e;

                    Ok(HotellingTrajectory {
                        times,
                        stocks,
                        extractions,
                        prices,
                        marginal_costs,
                        scarcity_rents,
                        present_value: pv,
                        exhaustion_time: t_star,
                        terminal_stock: 0.0,
                    })
                }
            }
        }
        DemandSpec::Isoelastic {
            scale,
            elasticity,
            backstop,
        } => {
            if backstop.is_some() || c0 != 0.0 {
                return Err(HotellingError::invalid_param(
                    "demand/cost",
                    "closed-form isoelastic benchmark requires c0 == 0 and no backstop; use solve_hotelling_bvp",
                ));
            }
            let r = params.r;
            let s0 = params.s0;
            let decay = r * elasticity;
            let t_disp = 5.0 / decay;
            let q0 = decay * s0;
            let p0 = scale * q0.powf(-1.0 / elasticity);
            let rent_factor = match params.market {
                MarketStructure::Competitive => 1.0,
                MarketStructure::Monopoly => 1.0 - 1.0 / elasticity,
            };

            let mut times = Vec::with_capacity(n_time_points);
            let mut stocks = Vec::with_capacity(n_time_points);
            let mut extractions = Vec::with_capacity(n_time_points);
            let mut prices = Vec::with_capacity(n_time_points);
            let mut marginal_costs = Vec::with_capacity(n_time_points);
            let mut scarcity_rents = Vec::with_capacity(n_time_points);

            for k in 0..n_time_points {
                let t = t_disp * (k as f64) / ((n_time_points - 1) as f64);
                let e_dec = (-decay * t).exp();
                let s = s0 * e_dec;
                let q = q0 * e_dec;
                let p = p0 * (r * t).exp();
                times.push(t);
                stocks.push(s);
                extractions.push(q);
                prices.push(p);
                marginal_costs.push(0.0);
                scarcity_rents.push(rent_factor * p);
            }

            let base_pv = scale * decay.powf(-1.0 / elasticity) * s0.powf(1.0 - 1.0 / elasticity);
            let pv = match params.market {
                MarketStructure::Monopoly => base_pv,
                MarketStructure::Competitive => {
                    if elasticity > 1.0 {
                        base_pv / (1.0 - 1.0 / elasticity)
                    } else {
                        f64::INFINITY
                    }
                }
            };

            Ok(HotellingTrajectory {
                times,
                stocks,
                extractions,
                prices,
                marginal_costs,
                scarcity_rents,
                present_value: pv,
                exhaustion_time: f64::INFINITY,
                terminal_stock: 0.0,
            })
        }
    }
}

/// Solve continuous-time Hotelling extraction with general stock-dependent or
/// convex costs via exponentially stable backward-time Pontryagin integration
/// ($\tau = T^* - t$) from the exact free-terminal transversality boundary.
pub fn solve_hotelling_bvp(
    params: &HotellingParams,
    n_steps: usize,
    tol: f64,
) -> Result<HotellingTrajectory> {
    params.validate()?;
    HotellingError::check_positive("tol", tol)?;
    if n_steps < 10 {
        return Err(HotellingError::invalid_param("n_steps", "must be >= 10"));
    }

    let choke = params.demand.effective_choke_price();
    if !choke.is_finite() {
        return Err(HotellingError::invalid_param(
            "demand",
            "BVP solver requires a finite choke or backstop price",
        ));
    }

    let c_init = params.cost.marginal_cost_q(params.s0, 0.0, params.s0);
    if c_init >= choke {
        return Err(HotellingError::invalid_param(
            "cost",
            format!("initial extraction cost ({c_init}) >= choke price ({choke}); no profitable extraction"),
        ));
    }

    let s_econ = params.cost.economic_exhaustion_stock(params.s0, choke);
    let lam_term = if s_econ > 1e-12 {
        0.0
    } else {
        (choke - params.cost.marginal_cost_q(params.s0, 0.0, 0.0)).max(0.0)
    };

    // Terminal state at tau = 0 (t = T*):
    // - Physical exhaustion (lam_term > 0): exact (S, lambda) = (0, lam_term).
    // - Economic exhaustion (lam_term == 0): saddle equilibrium (S_econ, 0); step onto
    //   the exact backward-stable eigenvector (S_econ + delta_s, k_eig * delta_s).
    let (s_start, lam_start) = if lam_term > 1e-12 {
        (s_econ, lam_term)
    } else {
        let gap = (params.s0 - s_econ).max(1e-9);
        let d_probe = (1e-6 * gap).clamp(1e-9, 1e-6);
        let mc_at_econ = params.cost.marginal_cost_q(params.s0, 0.0, s_econ);
        let mc_above = params
            .cost
            .marginal_cost_q(params.s0, 0.0, s_econ + d_probe);
        let gamma = ((mc_at_econ - mc_above) / d_probe).max(1e-12);
        let q_probe = params
            .optimal_extraction_rate(s_econ + d_probe, 0.0)
            .max(1e-15);
        let beta_q = (gamma * d_probe) / q_probe;
        let rb = params.r * beta_q;
        let k_eig = (2.0 * gamma * gamma) / ((2.0 * gamma + rb) + (rb * (4.0 * gamma + rb)).sqrt());
        let delta_s = (tol.sqrt().clamp(1e-7, 1e-5) * gap.min(1.0)).min(0.01 * gap);
        (s_econ + delta_s, k_eig * delta_s)
    };

    // Backward-time autonomous Pontryagin vector field: dS/dtau = +q, dlambda/dtau = -r*lambda - C_S
    // Under physical exhaustion with a binding backstop (lam_term > 0), include the
    // exact left-limit extraction q(T*-) = q_b at tau = 0 so RK4 preserves 4th-order accuracy.
    let use_backstop_limit = lam_term > 1e-12;
    let backward_deriv = |sv: f64, lv: f64| -> (f64, f64) {
        let s_clamped = sv.max(s_econ);
        let l_clamped = lv.max(0.0);
        let q =
            params.optimal_extraction_rate_with_boundary(s_clamped, l_clamped, use_backstop_limit);
        let ds = q;
        let dlam = -params.r * l_clamped - params.cost.marginal_cost_s(params.s0, q, s_clamped);
        (ds, dlam)
    };

    let rk4_back_step = |sv: f64, lv: f64, h: f64| -> (f64, f64) {
        let (ds1, dl1) = backward_deriv(sv, lv);
        let (ds2, dl2) = backward_deriv(sv + 0.5 * h * ds1, lv + 0.5 * h * dl1);
        let (ds3, dl3) = backward_deriv(sv + 0.5 * h * ds2, lv + 0.5 * h * dl2);
        let (ds4, dl4) = backward_deriv(sv + h * ds3, lv + h * dl3);
        (
            sv + (h / 6.0) * (ds1 + 2.0 * ds2 + 2.0 * ds3 + ds4),
            lv + (h / 6.0) * (dl1 + 2.0 * dl2 + 2.0 * dl3 + dl4),
        )
    };

    let q_scale = params.optimal_extraction_rate(params.s0, 0.0).max(1e-6);
    let t_est = (params.s0 / q_scale) * 2.0 + 4.0 / params.r;
    let h_find = (t_est / ((n_steps.max(200) * 2) as f64)).clamp(1e-4, 0.05);
    let max_find_steps = ((t_est.max(50.0) * 20.0 / h_find).ceil() as usize).max(10_000);

    let mut tau = 0.0_f64;
    let mut s_cur = s_start;
    let mut lam_cur = lam_start;
    let mut reached_s0 = false;
    let hit_tol = tol.min(1e-14);

    for _ in 0..max_find_steps {
        let (s_next, lam_next) = rk4_back_step(s_cur, lam_cur, h_find);
        if !s_next.is_finite() || !lam_next.is_finite() {
            return Err(HotellingError::DomainError {
                message: String::from("Hotelling backward BVP encountered non-finite state"),
            });
        }
        if s_next >= params.s0 {
            let mut h_lo = 0.0_f64;
            let mut h_hi = h_find;
            for _ in 0..56 {
                let h_mid = 0.5 * (h_lo + h_hi);
                let (s_m, _) = rk4_back_step(s_cur, lam_cur, h_mid);
                if s_m < params.s0 {
                    h_lo = h_mid;
                } else {
                    h_hi = h_mid;
                }
                if (h_hi - h_lo) <= hit_tol * (1.0 + h_find) {
                    break;
                }
            }
            tau += 0.5 * (h_lo + h_hi);
            reached_s0 = true;
            break;
        }
        tau += h_find;
        s_cur = s_next;
        lam_cur = lam_next.max(0.0);
    }

    if !reached_s0 {
        return Err(HotellingError::ConvergenceFailure {
            algorithm: String::from("hotelling_bvp"),
            iterations: max_find_steps,
            residual: (params.s0 - s_cur).abs(),
        });
    }

    let t_final = tau.max(1e-12);

    // Final uniform-grid backward RK4 pass on [0, t_final] in flat contiguous vectors (zero inner allocs)
    let dt_grid = t_final / (n_steps as f64);
    let mut s_back = vec![0.0_f64; n_steps + 1];
    let mut lam_back = vec![0.0_f64; n_steps + 1];
    s_back[0] = s_start;
    lam_back[0] = lam_start;
    for k in 0..n_steps {
        let (sn, ln) = rk4_back_step(s_back[k], lam_back[k], dt_grid);
        if !sn.is_finite() || !ln.is_finite() {
            return Err(HotellingError::DomainError {
                message: format!("RK4 diverged to non-finite state at step {k}"),
            });
        }
        s_back[k + 1] = sn;
        lam_back[k + 1] = ln;
    }

    let mut times = Vec::with_capacity(n_steps + 1);
    let mut stocks = Vec::with_capacity(n_steps + 1);
    let mut extractions = Vec::with_capacity(n_steps + 1);
    let mut prices = Vec::with_capacity(n_steps + 1);
    let mut marginal_costs = Vec::with_capacity(n_steps + 1);
    let mut scarcity_rents = Vec::with_capacity(n_steps + 1);

    for k in 0..=n_steps {
        let bi = n_steps - k;
        let t_k = (k as f64) * dt_grid;
        let s = s_back[bi].clamp(s_econ, params.s0);
        let lam = lam_back[bi].max(0.0);
        let q = params.optimal_extraction_rate_with_boundary(s, lam, use_backstop_limit);
        times.push(t_k);
        stocks.push(s);
        extractions.push(q);
        prices.push(params.demand.price(q));
        marginal_costs.push(params.cost.marginal_cost_q(params.s0, q, s));
        scarcity_rents.push(lam);
    }

    // 4th-order Hermite-Simpson integration of discounted net flow along [0, t_final]
    let mut pv_acc = NeumaierSum::new();
    for k in 0..n_steps {
        let t0 = times[k];
        let t1 = times[k + 1];
        let h = t1 - t0;
        let tm = 0.5 * (t0 + t1);
        let s0_k = stocks[k];
        let s1_k = stocks[k + 1];
        let l0_k = scarcity_rents[k];
        let l1_k = scarcity_rents[k + 1];
        let q0_k = extractions[k];
        let q1_k = extractions[k + 1];

        let dl0 = params.r * l0_k + params.cost.marginal_cost_s(params.s0, q0_k, s0_k);
        let dl1 = params.r * l1_k + params.cost.marginal_cost_s(params.s0, q1_k, s1_k);

        let sm = (0.5 * (s0_k + s1_k) + 0.125 * h * (-q0_k - (-q1_k))).clamp(s_econ, params.s0);
        let lm = (0.5 * (l0_k + l1_k) + 0.125 * h * (dl0 - dl1)).max(0.0);
        let qm = params.optimal_extraction_rate_with_boundary(sm, lm, use_backstop_limit);

        let f0 = (-params.r * t0).exp()
            * (params.demand.gross_flow(params.market, q0_k)
                - params.cost.total_flow_cost(params.s0, q0_k, s0_k));
        let fm = (-params.r * tm).exp()
            * (params.demand.gross_flow(params.market, qm)
                - params.cost.total_flow_cost(params.s0, qm, sm));
        let f1 = (-params.r * t1).exp()
            * (params.demand.gross_flow(params.market, q1_k)
                - params.cost.total_flow_cost(params.s0, q1_k, s1_k));

        pv_acc.add((h / 6.0) * (f0 + 4.0 * fm + f1));
    }

    let present_value = pv_acc.total();
    let terminal_stock = stocks.last().copied().unwrap_or(s_econ);

    Ok(HotellingTrajectory {
        times,
        stocks,
        extractions,
        prices,
        marginal_costs,
        scarcity_rents,
        present_value,
        exhaustion_time: t_final,
        terminal_stock,
    })
}

/// Solve discrete-time Hotelling extraction via Bellman Value Function Iteration
/// (finite-horizon 100-period or infinite-horizon with Howard acceleration).
pub fn solve_hotelling_vfi(
    params: &HotellingParams,
    config: &HotellingVfiConfig,
) -> Result<HotellingVfiSolution> {
    params.validate()?;
    HotellingError::check_positive("config.dt", config.dt)?;
    HotellingError::check_positive("config.tol", config.tol)?;
    if config.n_stock_grid < 5 {
        return Err(HotellingError::invalid_param(
            "config.n_stock_grid",
            "must be >= 5",
        ));
    }
    if !config.infinite_horizon && config.horizon_periods == 0 {
        return Err(HotellingError::invalid_param(
            "config.horizon_periods",
            "must be >= 1 for finite-horizon VFI",
        ));
    }

    let n_s = config.n_stock_grid;
    let dt = config.dt;
    let beta = (-params.r * dt).exp();

    // Uniform stock grid from 0 to S0
    let mut stock_grid = Vec::with_capacity(n_s);
    for i in 0..n_s {
        stock_grid.push(params.s0 * (i as f64) / ((n_s - 1) as f64));
    }

    let s_econ = params
        .cost
        .economic_exhaustion_stock(params.s0, params.demand.effective_choke_price());

    let period_payoff = |s_curr: f64, q_rate: f64| -> f64 {
        let gross = params.demand.gross_flow(params.market, q_rate) * dt;
        let cost = params.cost.period_cost(params.s0, q_rate, s_curr, dt);
        if !cost.is_finite() {
            return -1e300;
        }
        gross - cost
    };

    // Maximum economically useful extraction rate (demand saturation cap)
    let q_sat = match params.demand {
        DemandSpec::Linear { a, b, .. } => (a / b) * 1.1,
        DemandSpec::Isoelastic { .. } => params.s0 / dt,
    };

    let mut v_curr = vec![0.0_f64; n_s];
    let mut v_next = vec![0.0_f64; n_s];
    let mut v_howard = vec![0.0_f64; n_s];
    let mut policy_extraction = vec![0.0_f64; n_s];
    let mut spline = PchipSpline::new(stock_grid.clone(), v_curr.clone())?;
    // Flat contiguous policy history for finite-horizon mode: t * n_s + i
    let mut policy_history = if !config.infinite_horizon {
        vec![0.0_f64; config.horizon_periods * n_s]
    } else {
        Vec::new()
    };
    let mut iterations = 0usize;
    let mut bellman_residual = 0.0_f64;

    let bellman_step_into =
        |sp: &PchipSpline, cur_v: &[f64], out_v: &mut [f64], out_q: &mut [f64]| -> Result<f64> {
            out_v[0] = 0.0;
            out_q[0] = 0.0;
            let mut diff = 0.0_f64;
            for i in 1..n_s {
                let s_i = stock_grid[i];
                if s_i <= s_econ {
                    out_v[i] = 0.0;
                    out_q[i] = 0.0;
                    continue;
                }
                let q_max = ((s_i - s_econ).max(0.0) / dt).min(q_sat);
                if q_max <= 1e-14 {
                    out_v[i] = beta * sp.eval(s_i);
                    out_q[i] = 0.0;
                    continue;
                }
                let (q_opt, v_opt) = brent_maximize(0.0, q_max, 1e-10, 80, |q| {
                    let s_next = (s_i - q * dt).max(0.0);
                    period_payoff(s_i, q) + beta * sp.eval(s_next)
                })?;
                out_v[i] = v_opt;
                out_q[i] = q_opt;
            }
            for i in 0..n_s {
                let d = (out_v[i] - cur_v[i]).abs();
                if d > diff {
                    diff = d;
                }
            }
            Ok(diff)
        };

    if !config.infinite_horizon {
        for t in (0..config.horizon_periods).rev() {
            spline.update_values(&v_curr)?;
            let pol_slice = &mut policy_history[t * n_s..(t + 1) * n_s];
            bellman_residual = bellman_step_into(&spline, &v_curr, &mut v_next, pol_slice)?;
            std::mem::swap(&mut v_curr, &mut v_next);
            iterations += 1;
        }
        policy_extraction.copy_from_slice(&policy_history[..n_s]);
    } else {
        let stop_tol = config.tol * (1.0 - beta).max(1e-6);
        let mut converged = false;
        for iter in 1..=config.max_iter {
            iterations = iter;
            spline.update_values(&v_curr)?;
            let diff = bellman_step_into(&spline, &v_curr, &mut v_next, &mut policy_extraction)?;
            bellman_residual = diff;
            std::mem::swap(&mut v_curr, &mut v_next);

            if diff <= stop_tol {
                converged = true;
                break;
            }

            if config.howard_steps > 0 {
                for _ in 0..config.howard_steps {
                    spline.update_values(&v_curr)?;
                    v_howard[0] = 0.0;
                    for i in 1..n_s {
                        let s_i = stock_grid[i];
                        let q_i = policy_extraction[i];
                        let s_next = (s_i - q_i * dt).max(0.0);
                        v_howard[i] = period_payoff(s_i, q_i) + beta * spline.eval(s_next);
                    }
                    std::mem::swap(&mut v_curr, &mut v_howard);
                }
            }
        }
        if !converged {
            return Err(HotellingError::ConvergenceFailure {
                algorithm: String::from("hotelling_vfi"),
                iterations,
                residual: bellman_residual,
            });
        }
    }

    spline.update_values(&v_curr)?;
    let scarcity_rent = spline.nodal_derivatives().to_vec();

    // Forward-simulate optimal trajectory from S0 reusing a single policy spline
    let sim_periods = if config.infinite_horizon {
        config.horizon_periods.max(100)
    } else {
        config.horizon_periods
    };

    let mut times = Vec::with_capacity(sim_periods + 1);
    let mut stocks = Vec::with_capacity(sim_periods + 1);
    let mut extractions = Vec::with_capacity(sim_periods + 1);
    let mut prices = Vec::with_capacity(sim_periods + 1);
    let mut marginal_costs = Vec::with_capacity(sim_periods + 1);
    let mut scarcity_rents = Vec::with_capacity(sim_periods + 1);

    let mut pol_spline = PchipSpline::new(stock_grid.clone(), policy_extraction.clone())?;
    let mut s = params.s0;
    let mut pv_sum = NeumaierSum::new();
    let mut exhaustion_time = (sim_periods as f64) * dt;
    let mut exhausted = false;

    for t in 0..sim_periods {
        if !config.infinite_horizon && t < config.horizon_periods {
            pol_spline.update_values(&policy_history[t * n_s..(t + 1) * n_s])?;
        }
        let q = pol_spline.eval(s).clamp(0.0, (s - s_econ).max(0.0) / dt);
        let t_val = (t as f64) * dt;
        let disc = (-params.r * t_val).exp();
        pv_sum.add(disc * period_payoff(s, q));

        let mc = params.cost.marginal_cost_q(params.s0, q, s);
        let p = params.demand.price(q);
        let ds_fd = (params.s0 * 1e-4).min(0.5 * s.max(1e-6));
        let lam = if s > ds_fd {
            let s_hi = (s + ds_fd).min(params.s0);
            let s_lo = (s - ds_fd).max(0.0);
            (spline.eval(s_hi) - spline.eval(s_lo)) / (s_hi - s_lo).max(1e-12)
        } else {
            scarcity_rent[0]
        };

        times.push(t_val);
        stocks.push(s);
        extractions.push(q);
        prices.push(p);
        marginal_costs.push(mc);
        scarcity_rents.push(lam);

        s = (s - q * dt).max(s_econ);
        if !exhausted && (s <= s_econ + 1e-7 * params.s0 || q <= 1e-10) {
            exhaustion_time = t_val + dt;
            exhausted = true;
        }
    }

    // Terminal record
    let t_end = (sim_periods as f64) * dt;
    times.push(t_end);
    stocks.push(s);
    extractions.push(0.0);
    prices.push(params.demand.price(0.0));
    marginal_costs.push(params.cost.marginal_cost_q(params.s0, 0.0, s));
    scarcity_rents.push(0.0);

    let trajectory = HotellingTrajectory {
        times,
        stocks,
        extractions,
        prices,
        marginal_costs,
        scarcity_rents,
        present_value: pv_sum.total(),
        exhaustion_time,
        terminal_stock: s,
    };

    Ok(HotellingVfiSolution {
        stock_grid,
        value_function: v_curr,
        policy_extraction,
        scarcity_rent,
        trajectory,
        iterations,
        bellman_residual,
    })
}

/// Solve continuous-state Hotelling Bellman or HJB equation via Chebyshev
/// spectral collocation with analytical Envelope-Theorem Jacobian.
pub fn solve_hotelling_chebyshev(
    params: &HotellingParams,
    config: &HotellingChebyshevConfig,
) -> Result<HotellingChebyshevSolution> {
    params.validate()?;
    HotellingError::check_non_negative("config.s_min", config.s_min)?;
    HotellingError::check_positive("config.s_max", config.s_max)?;
    HotellingError::check_positive("config.tol", config.tol)?;
    if config.s_max <= config.s_min {
        return Err(HotellingError::invalid_param(
            "config.s_max",
            "must strictly exceed config.s_min",
        ));
    }
    if config.n_nodes < 4 {
        return Err(HotellingError::invalid_param(
            "config.n_nodes",
            "must be >= 4",
        ));
    }
    if !config.continuous_hjb {
        HotellingError::check_positive("config.dt", config.dt)?;
    }

    let n = config.n_nodes;
    let basis = ChebyshevBasis::new(config.s_min, config.s_max, n, ChebyshevNodeKind::Lobatto)?;
    let choke = params.demand.effective_choke_price();
    let s_econ = params.cost.economic_exhaustion_stock(params.s0, choke);

    // Compute exact value at s_min if s_min > s_econ via BVP (or 0 if s_min <= s_econ)
    let v_at_smin = if config.s_min <= s_econ + 1e-12 {
        0.0
    } else {
        let mut sub = *params;
        sub.s0 = config.s_min;
        match solve_hotelling_analytical(&sub, 10) {
            Ok(traj) => traj.present_value,
            Err(_) => solve_hotelling_bvp(&sub, 200, 1e-11)
                .map(|t| t.present_value)
                .unwrap_or(0.0),
        }
    };

    // Initial guess: smooth concave value function matching boundary
    let margin0 = (choke - params.cost.marginal_cost_q(params.s0, 0.0, config.s_max)).max(1.0);
    let mut v_init = Vec::with_capacity(n);
    for &s in &basis.x_nodes {
        let ds = (s - config.s_min).max(0.0);
        let frac = ds / (config.s_max - config.s_min);
        // Concave profile with positive slope < margin0 so interior q > 0
        v_init.push(v_at_smin + 0.4 * margin0 * ds * (1.0 - 0.25 * frac));
    }
    let mut coeffs = basis.fit_coefficients(&v_init)?;

    let mut iterations = 0usize;
    let mut max_residual = f64::INFINITY;

    let mut lu_ws = LuWorkspace::new();
    let mut res_buf = vec![0.0_f64; n];
    let mut r_cand = vec![0.0_f64; n];
    let mut neg_res = vec![0.0_f64; n];
    let mut dc = vec![0.0_f64; n];
    let mut cand = vec![0.0_f64; n];
    let mut jac_buf = Matrix::zeros(n, n);
    let mut v_nodal = vec![0.0_f64; n];
    let mut dv_nodal = vec![0.0_f64; n];
    let mut q_nodal = vec![0.0_f64; n];
    let phi_slice = basis.phi.as_slice();

    if config.continuous_hjb {
        let d_s = basis.diff_matrix()?;
        let d_phi = d_s.matmul(&basis.phi)?;
        let d_phi_slice = d_phi.as_slice();

        let eval_res = |c: &[f64],
                        out_res: &mut [f64],
                        v_buf: &mut [f64],
                        dv_buf: &mut [f64],
                        q_buf: &mut [f64],
                        mut jac_opt: Option<&mut [f64]>|
         -> Result<()> {
            basis.phi.matvec_into(c, v_buf)?;
            d_phi.matvec_into(c, dv_buf)?;

            out_res[0] = v_buf[0] - v_at_smin;
            if let Some(ref mut jd) = jac_opt {
                jd[..n].copy_from_slice(&phi_slice[..n]);
            }

            for i in 1..n {
                let s_i = basis.x_nodes[i];
                let lam_i = dv_buf[i];
                let q_i = if s_i <= s_econ {
                    0.0
                } else {
                    params.optimal_extraction_rate(s_i, lam_i)
                };
                q_buf[i] = q_i;
                let pi_i = params.demand.gross_flow(params.market, q_i)
                    - params.cost.total_flow_cost(params.s0, q_i, s_i);
                out_res[i] = params.r * v_buf[i] - (pi_i - q_i * lam_i);
                if let Some(ref mut jd) = jac_opt {
                    let r_off = i * n;
                    let r_rate = params.r;
                    for j in 0..n {
                        jd[r_off + j] =
                            r_rate * phi_slice[r_off + j] + q_i * d_phi_slice[r_off + j];
                    }
                }
            }
            Ok(())
        };

        for iter in 1..=config.max_iter {
            iterations = iter;
            eval_res(
                &coeffs,
                &mut res_buf,
                &mut v_nodal,
                &mut dv_nodal,
                &mut q_nodal,
                Some(jac_buf.as_mut_slice()),
            )?;
            max_residual = norm_inf_unrolled4(&res_buf);
            if !max_residual.is_finite() {
                return Err(HotellingError::ConvergenceFailure {
                    algorithm: String::from("hotelling_chebyshev_hjb"),
                    iterations,
                    residual: max_residual,
                });
            }
            if max_residual <= config.tol {
                break;
            }
            for i in 0..n {
                neg_res[i] = -res_buf[i];
            }
            solve_lu_into(&jac_buf, &neg_res, &mut lu_ws, &mut dc)?;

            let mut step = 1.0_f64;
            let mut accepted = false;
            for _ in 0..20 {
                for j in 0..n {
                    cand[j] = coeffs[j] + step * dc[j];
                }
                if eval_res(
                    &cand,
                    &mut r_cand,
                    &mut v_nodal,
                    &mut dv_nodal,
                    &mut q_nodal,
                    None,
                )
                .is_ok()
                {
                    let norm_cand = norm_inf_unrolled4(&r_cand);
                    if norm_cand.is_finite()
                        && (norm_cand < max_residual || norm_cand <= config.tol)
                    {
                        coeffs.copy_from_slice(&cand);
                        max_residual = norm_cand;
                        accepted = true;
                        break;
                    }
                }
                step *= 0.5;
            }
            if !accepted {
                for j in 0..n {
                    coeffs[j] += 0.1 * dc[j];
                }
            }
            if max_residual <= config.tol {
                break;
            }
        }

        if !max_residual.is_finite() || max_residual > config.tol {
            return Err(HotellingError::ConvergenceFailure {
                algorithm: String::from("hotelling_chebyshev_hjb"),
                iterations,
                residual: max_residual,
            });
        }

        eval_res(
            &coeffs,
            &mut res_buf,
            &mut v_nodal,
            &mut dv_nodal,
            &mut q_nodal,
            None,
        )?;
        return Ok(HotellingChebyshevSolution {
            basis,
            coefficients: coeffs,
            nodal_values: v_nodal,
            nodal_extraction: q_nodal,
            nodal_scarcity_rent: dv_nodal,
            max_residual,
            iterations,
        });
    }

    // Discrete-time Bellman Chebyshev collocation
    let dt = config.dt;
    let beta = (-params.r * dt).exp();
    let q_sat = match params.demand {
        DemandSpec::Linear { a, b, .. } => (a / b) * 1.1,
        DemandSpec::Isoelastic { .. } => config.s_max / dt,
    };

    let eval_bellman = |c: &[f64],
                        out_res: &mut [f64],
                        v_buf: &mut [f64],
                        q_buf: &mut [f64],
                        mut jac_opt: Option<&mut [f64]>|
     -> Result<()> {
        basis.phi.matvec_into(c, v_buf)?;
        out_res[0] = v_buf[0] - v_at_smin;
        if let Some(ref mut jd) = jac_opt {
            jd[..n].copy_from_slice(&phi_slice[..n]);
        }

        for i in 1..n {
            let s_i = basis.x_nodes[i];
            let q_max = ((s_i - config.s_min).max(0.0) / dt).min(q_sat);
            let (q_opt, bellman_val) = if q_max <= 1e-14 || s_i <= s_econ {
                let xi_same = basis.to_xi(s_i);
                (0.0, beta * clenshaw_eval(c, xi_same))
            } else {
                brent_maximize(0.0, q_max, 1e-11, 80, |q| {
                    let gross = params.demand.gross_flow(params.market, q) * dt;
                    let cost = params.cost.period_cost(params.s0, q, s_i, dt);
                    if !cost.is_finite() {
                        return -1e300;
                    }
                    let s_next = (s_i - q * dt).clamp(config.s_min, config.s_max);
                    gross - cost + beta * clenshaw_eval(c, basis.to_xi(s_next))
                })?
            };
            q_buf[i] = q_opt;
            out_res[i] = v_buf[i] - bellman_val;

            if let Some(ref mut jd) = jac_opt {
                let r_off = i * n;
                let s_next = (s_i - q_opt * dt).clamp(config.s_min, config.s_max);
                let xi_next = basis.to_xi(s_next);
                let mut t_prev = 1.0_f64;
                let mut t_curr = xi_next;
                for j in 0..n {
                    let tj = if j == 0 {
                        t_prev
                    } else if j == 1 {
                        t_curr
                    } else {
                        let tn = 2.0 * xi_next * t_curr - t_prev;
                        t_prev = t_curr;
                        t_curr = tn;
                        tn
                    };
                    jd[r_off + j] = phi_slice[r_off + j] - beta * tj;
                }
            }
        }
        Ok(())
    };

    for iter in 1..=config.max_iter {
        iterations = iter;
        eval_bellman(
            &coeffs,
            &mut res_buf,
            &mut v_nodal,
            &mut q_nodal,
            Some(jac_buf.as_mut_slice()),
        )?;
        max_residual = norm_inf_unrolled4(&res_buf);
        if !max_residual.is_finite() {
            return Err(HotellingError::ConvergenceFailure {
                algorithm: String::from("hotelling_chebyshev_bellman"),
                iterations,
                residual: max_residual,
            });
        }
        if max_residual <= config.tol {
            break;
        }
        for i in 0..n {
            neg_res[i] = -res_buf[i];
        }
        solve_lu_into(&jac_buf, &neg_res, &mut lu_ws, &mut dc)?;

        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..15 {
            for j in 0..n {
                cand[j] = coeffs[j] + step * dc[j];
            }
            if eval_bellman(&cand, &mut r_cand, &mut v_nodal, &mut q_nodal, None).is_ok() {
                let norm_cand = norm_inf_unrolled4(&r_cand);
                if norm_cand.is_finite() && (norm_cand < max_residual || norm_cand <= config.tol) {
                    coeffs.copy_from_slice(&cand);
                    max_residual = norm_cand;
                    accepted = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if !accepted {
            for j in 0..n {
                coeffs[j] += 0.25 * dc[j];
            }
        }
        if max_residual <= config.tol {
            break;
        }
    }

    if !max_residual.is_finite() || max_residual > config.tol {
        return Err(HotellingError::ConvergenceFailure {
            algorithm: String::from("hotelling_chebyshev_bellman"),
            iterations,
            residual: max_residual,
        });
    }

    eval_bellman(&coeffs, &mut res_buf, &mut v_nodal, &mut q_nodal, None)?;
    let d_s = basis.diff_matrix()?;
    let nodal_scarcity_rent = d_s.matvec(&v_nodal)?;

    Ok(HotellingChebyshevSolution {
        basis,
        coefficients: coeffs,
        nodal_values: v_nodal,
        nodal_extraction: q_nodal,
        nodal_scarcity_rent,
        max_residual,
        iterations,
    })
}
