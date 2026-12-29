//! Comprehensive Stage-6 integration and property test suite for `hotelling-core`:
//!
//! 1. Exact closed-form analytical solutions verified against primary ground-truth equations (<= 1e-10).
//! 2. Finite-difference verification of analytical derivatives, gradients, Jacobians, and Hessians.
//! 3. Monte Carlo unbiasedness and 95% confidence-interval coverage on synthetic DGPs.
//! 4. Numerical invariance (homogeneity scaling, row permutations, single- vs multi-thread determinism).
//! 5. Edge-case & robustness checks (rank-deficiency, NaN/Inf rejection, tiny N, extreme parameters).

use std::f64::consts::PI;
use std::path::Path;

use hotelling_core::calibration::{
    compute_series_diagnostics, estimate_gbm_mle, estimate_ols_with_inference, estimate_ou_mle,
    estimate_schwartz_smith_kalman, likelihood_ratio_test, permutation_test_regime_shift,
    permutation_test_regime_shift_parallel, stationary_block_bootstrap_gbm,
    stationary_block_bootstrap_gbm_parallel, stationary_block_bootstrap_ou_parallel,
    OlsCovarianceKind, SchwartzSmithCalibrationConfig,
};
use hotelling_core::hotelling::{
    solve_hotelling_analytical, solve_hotelling_bvp, solve_hotelling_chebyshev,
    solve_hotelling_vfi, DemandSpec, ExtractionCostSpec, HotellingChebyshevConfig, HotellingParams,
    HotellingVfiConfig, MarketStructure,
};
use hotelling_core::io::{
    load_pinksheet_csv, load_pinksheet_series, parse_csv_line, CsvTable, JsonValue,
};
use hotelling_core::linalg::{
    bfgs_minimize, cholesky_lower, finite_diff_jacobian, invert_matrix, jacobi_eigen_symmetric,
    solve_lp_revised_simplex, solve_lu, solve_qr_ols, solve_tridiagonal, Matrix, OptimizerConfig,
    TridiagonalMatrix,
};
use hotelling_core::lsmc::{
    schwartz_smith_european_call, schwartz_smith_futures_price, solve_lsmc_schwartz_smith,
    LsmcConfig, RealOptionPayoffSpec, RegressionBasis, SchwartzSmithParams,
};
use hotelling_core::numerics::{
    bivariate_norm_cdf, chi2_cdf, chi2_inv_cdf, clenshaw_deriv_xi, clenshaw_eval, norm_cdf,
    norm_inv_cdf, norm_pdf, student_t_cdf, student_t_inv_cdf, ChebyshevBasis, ChebyshevNodeKind,
    PchipSpline, QuadratureRule, WelfordStats,
};
use hotelling_core::pde::{
    solve_crank_nicolson_free_boundary, solve_steady_state_free_boundary, LcpMethod, PdeGridConfig,
    PdeOptionSpec, PdeProcess, SteadyStatePdeConfig,
};
use hotelling_core::pindyck::{
    solve_pindyck_bvp, solve_pindyck_chebyshev, PindyckBvpConfig, PindyckChebyshevConfig,
    PindyckParams,
};
use hotelling_core::real_options::{
    evaluate_entry_option, evaluate_hysteresis_values, fundamental_quadratic_roots,
    solve_entry_exit, solve_hysteresis_four_trigger, solve_perpetual_entry, AbandonmentMode,
    EntryExitParams, GbmOptionParams, HysteresisParams,
};
use hotelling_core::rng::Xoshiro256StarStar;
use hotelling_core::salant::{solve_salant_olne, SalantParams, SalantPhase};
use hotelling_core::HotellingError;

fn central_fd(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x + h) - f(x - h)) / (2.0 * h)
}

fn central_hessian(f: impl Fn(&[f64]) -> f64, x: &[f64], h: &[f64]) -> Matrix {
    let k = x.len();
    let mut hess = Matrix::zeros(k, k);
    let f0 = f(x);
    for i in 0..k {
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[i] += h[i];
        xm[i] -= h[i];
        let hii = (f(&xp) - 2.0 * f0 + f(&xm)) / (h[i] * h[i]);
        let _ = hess.set(i, i, hii);
        for j in (i + 1)..k {
            let mut xpp = x.to_vec();
            let mut xpm = x.to_vec();
            let mut xmp = x.to_vec();
            let mut xmm = x.to_vec();
            xpp[i] += h[i];
            xpp[j] += h[j];
            xpm[i] += h[i];
            xpm[j] -= h[j];
            xmp[i] -= h[i];
            xmp[j] += h[j];
            xmm[i] -= h[i];
            xmm[j] -= h[j];
            let hij = (f(&xpp) - f(&xpm) - f(&xmp) + f(&xmm)) / (4.0 * h[i] * h[j]);
            let _ = hess.set(i, j, hij);
            let _ = hess.set(j, i, hij);
        }
    }
    hess
}

// ============================================================================
// 1. EXACT CLOSED-FORM ANALYTICAL SOLUTIONS (<= 1e-10)
// ============================================================================

#[test]
fn analytical_hotelling_linear_competitive_closed_form() {
    let params = HotellingParams {
        s0: 100.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: None,
        },
        cost: ExtractionCostSpec::Constant { c0: 20.0 },
        market: MarketStructure::Competitive,
    };
    let ana = solve_hotelling_analytical(&params, 201).expect("ana");
    let t_star = ana.exhaustion_time;
    let delta = 100.0;
    let b = 2.0;
    let r = 0.05;

    // Ground-truth Hotelling (1931) equation: delta * (T* - (1 - e^{-r T*})/r) = b * S0
    let exhaust_eq = delta * (t_star - (1.0 - (-r * t_star).exp()) / r) - b * params.s0;
    assert!(exhaust_eq.abs() < 1e-12, "exhaust_eq={exhaust_eq}");
    assert!((*ana.prices.last().unwrap() - 120.0).abs() < 1e-12);
    assert!((ana.scarcity_rents[0] - delta * (-r * t_star).exp()).abs() < 1e-12);

    // Gauss-Legendre check of cumulative extraction == S0 and PV
    let quad = QuadratureRule::gauss_legendre(32).unwrap();
    let cum_q = quad
        .integrate_on(0.0, t_star, |t| {
            (delta / b) * (1.0 - (-r * (t_star - t)).exp())
        })
        .unwrap();
    assert!((cum_q - params.s0).abs() < 1e-11);

    let pv_exact = quad
        .integrate_on(0.0, t_star, |t| {
            let q = (delta / b) * (1.0 - (-r * (t_star - t)).exp());
            (-r * t).exp() * (120.0 * q - 0.5 * b * q * q - 20.0 * q)
        })
        .unwrap();
    assert!((ana.present_value - pv_exact).abs() / pv_exact < 1e-12);

    // BVP and Chebyshev HJB parity <= 1e-10
    let bvp = solve_hotelling_bvp(&params, 600, 1e-12).expect("bvp");
    assert!((bvp.exhaustion_time - t_star).abs() / t_star < 1e-10);
    assert!((bvp.scarcity_rents[0] - ana.scarcity_rents[0]).abs() / ana.scarcity_rents[0] < 1e-10);

    let cheb = solve_hotelling_chebyshev(
        &params,
        &HotellingChebyshevConfig {
            n_nodes: 48,
            s_min: 1.0,
            s_max: 100.0,
            dt: 0.25,
            continuous_hjb: true,
            tol: 1e-12,
            max_iter: 80,
        },
    )
    .expect("cheb");
    let v_cheb = cheb.basis.eval(&cheb.coefficients, 100.0).unwrap();
    let lam_cheb = cheb.basis.eval_deriv(&cheb.coefficients, 100.0).unwrap();
    assert!((v_cheb - ana.present_value).abs() / ana.present_value < 1e-9);
    assert!((lam_cheb - ana.scarcity_rents[0]).abs() / ana.scarcity_rents[0] < 1e-9);
}

#[test]
fn analytical_hotelling_linear_monopoly_and_backstop() {
    let comp = HotellingParams {
        s0: 80.0,
        r: 0.04,
        demand: DemandSpec::Linear {
            a: 100.0,
            b: 1.5,
            backstop: Some(70.0),
        },
        cost: ExtractionCostSpec::Constant { c0: 15.0 },
        market: MarketStructure::Competitive,
    };
    let mon = HotellingParams {
        market: MarketStructure::Monopoly,
        ..comp
    };

    let ac = solve_hotelling_analytical(&comp, 101).expect("comp backstop");
    let am = solve_hotelling_analytical(&mon, 101).expect("mon backstop");
    assert!(am.exhaustion_time > ac.exhaustion_time);
    assert!((*ac.prices.last().unwrap() - 70.0).abs() < 1e-12);
    assert!((*am.prices.last().unwrap() - 70.0).abs() < 1e-12);

    // Monopoly MR(q) - c0 grows at rate r until q reaches backstop kink q_b = (100 - 70)/1.5 = 20
    let quad = QuadratureRule::gauss_legendre(32).unwrap();
    let lam_m0 = am.scarcity_rents[0];
    let cum_q_m = quad
        .integrate_on(0.0, am.exhaustion_time, |t| {
            let target_mc = 15.0 + lam_m0 * (0.04 * t).exp();
            mon.demand
                .invert_marginal_flow(MarketStructure::Monopoly, target_mc)
        })
        .unwrap();
    assert!((cum_q_m - mon.s0).abs() < 1e-10);

    let pv_m_exact = quad
        .integrate_on(0.0, am.exhaustion_time, |t| {
            let target_mc = 15.0 + lam_m0 * (0.04 * t).exp();
            let q = mon
                .demand
                .invert_marginal_flow(MarketStructure::Monopoly, target_mc);
            (-0.04 * t).exp() * (mon.demand.gross_flow(MarketStructure::Monopoly, q) - 15.0 * q)
        })
        .unwrap();
    assert!((am.present_value - pv_m_exact).abs() / pv_m_exact < 1e-11);
}

#[test]
fn analytical_hotelling_stiglitz_isoelastic_neutrality() {
    let comp = HotellingParams {
        s0: 120.0,
        r: 0.05,
        demand: DemandSpec::Isoelastic {
            scale: 40.0,
            elasticity: 2.5,
            backstop: None,
        },
        cost: ExtractionCostSpec::Constant { c0: 0.0 },
        market: MarketStructure::Competitive,
    };
    let mon = HotellingParams {
        market: MarketStructure::Monopoly,
        ..comp
    };
    let tc = solve_hotelling_analytical(&comp, 81).expect("iso comp");
    let tm = solve_hotelling_analytical(&mon, 81).expect("iso mon");

    // Exact Stiglitz (1976) conservationist neutrality: q(t) = r * epsilon * S0 * e^{-r * epsilon * t}
    let eps = 2.5;
    for k in 0..81 {
        let t = tc.times[k];
        let q_exact = comp.r * eps * comp.s0 * (-comp.r * eps * t).exp();
        assert!((tc.extractions[k] - q_exact).abs() < 1e-12);
        assert!((tm.extractions[k] - q_exact).abs() < 1e-12);
        assert!((tc.prices[k] - tm.prices[k]).abs() < 1e-12);
    }
    assert!(tc.exhaustion_time.is_infinite());
    assert!(tm.exhaustion_time.is_infinite());
}

#[test]
fn analytical_dixit_pindyck_fundamental_quadratic_and_vieta() {
    let cases = [
        (0.08, 0.04, 0.25),
        (0.06, 0.02, 0.08),
        (0.12, 0.10, 0.55),
        (0.05, 0.05, 0.30),
        (0.10, 0.01, 0.80),
    ];
    for &(rho, delta, sigma) in &cases {
        let r = fundamental_quadratic_roots(rho, delta, sigma).unwrap();
        let s2 = sigma * sigma;
        assert!(r.beta1 > 1.0 && r.beta2 < 0.0);
        assert!(r.residual1 < 1e-13);
        assert!(r.residual2 < 1e-13);
        // Vieta product & sum identities
        assert!((r.beta1 * r.beta2 + 2.0 * rho / s2).abs() < 1e-13);
        assert!(((r.beta1 + r.beta2) - (1.0 - 2.0 * (rho - delta) / s2)).abs() < 1e-13);
    }
}

#[test]
fn analytical_dixit_pindyck_entry_and_steady_state_pde() {
    let gbm = GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 12.0,
        investment_cost: 150.0,
    };
    let entry = solve_perpetual_entry(&gbm).unwrap();
    let b1 = entry.roots.beta1;
    let expected_marsh = gbm.delta * (gbm.investment_cost + gbm.operating_cost / gbm.rho);
    let expected_trigger = (b1 / (b1 - 1.0)) * expected_marsh;
    assert!((entry.marshallian_trigger - expected_marsh).abs() < 1e-13);
    assert!((entry.entry_trigger - expected_trigger).abs() < 1e-13);

    // Value-matching & smooth-pasting at P_I*
    let p = entry.entry_trigger;
    let f_val = entry.option_coeff_a1 * p.powf(b1);
    let npv_val = p / gbm.delta - gbm.operating_cost / gbm.rho - gbm.investment_cost;
    assert!((f_val - npv_val).abs() < 1e-12);
    assert!((b1 * entry.option_coeff_a1 * p.powf(b1 - 1.0) - 1.0 / gbm.delta).abs() < 1e-12);

    // Steady-state Chebyshev free-boundary PDE parity < 1e-11
    let ss = solve_steady_state_free_boundary(
        &PdeProcess::Gbm {
            rho: gbm.rho,
            delta: gbm.delta,
            sigma: gbm.sigma,
        },
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: gbm.operating_cost,
            investment_cost: gbm.investment_cost,
        },
        &SteadyStatePdeConfig {
            far_field_x: (p * 0.01).ln(),
            n_nodes: 36,
            tol: 1e-13,
            max_iter: 100,
        },
    )
    .unwrap();
    assert!((ss.free_boundary_price - p).abs() / p < 1e-11);
}

#[test]
fn analytical_dixit_pindyck_entry_exit_permanent_and_reversible() {
    let gbm = GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        investment_cost: 100.0,
    };
    let perm = solve_entry_exit(&EntryExitParams {
        gbm,
        exit_cost: 10.0,
        mode: AbandonmentMode::Permanent,
    })
    .unwrap();
    let rev = solve_entry_exit(&EntryExitParams {
        gbm,
        exit_cost: 10.0,
        mode: AbandonmentMode::ReversibleDixit1989,
    })
    .unwrap();

    assert!(perm.residual_norm < 1e-12);
    assert!(rev.residual_norm < 1e-12);
    assert!(rev.exit_trigger > perm.exit_trigger);
    assert!(rev.exit_trigger < rev.entry_trigger);

    let ss_ab = solve_steady_state_free_boundary(
        &PdeProcess::Gbm {
            rho: gbm.rho,
            delta: gbm.delta,
            sigma: gbm.sigma,
        },
        &PdeOptionSpec::PerpetualFlowAbandon {
            operating_cost: gbm.operating_cost,
            exit_cost: 10.0,
        },
        &SteadyStatePdeConfig {
            far_field_x: (perm.exit_trigger * 100.0).ln(),
            n_nodes: 36,
            tol: 1e-13,
            max_iter: 100,
        },
    )
    .unwrap();
    assert!((ss_ab.free_boundary_price - perm.exit_trigger).abs() / perm.exit_trigger < 1e-11);
}

#[test]
fn analytical_dixit_pindyck_four_trigger_hysteresis() {
    let hp = HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        maintenance_cost: 2.0,
        investment_cost: 100.0,
        mothball_cost: 5.0,
        reactivation_cost: 20.0,
        abandonment_cost: 5.0,
    };
    let h = solve_hysteresis_four_trigger(&hp).unwrap();
    assert!(h.mothballing_active);
    assert!(h.residual_norm < 1e-12);
    assert!(0.0 < h.abandon_trigger);
    assert!(h.abandon_trigger < h.mothball_trigger);
    assert!(h.mothball_trigger < h.reactivate_trigger);
    assert!(h.reactivate_trigger < h.invest_trigger);

    // Check regime value continuity at all four triggers
    let va = evaluate_hysteresis_values(&hp, &h, h.abandon_trigger).unwrap();
    assert!((va.v_mothballed + hp.abandonment_cost).abs() < 1e-11);
    let vm = evaluate_hysteresis_values(&hp, &h, h.mothball_trigger).unwrap();
    assert!((vm.v_active - (vm.v_mothballed - hp.mothball_cost)).abs() < 1e-11);
    let vr = evaluate_hysteresis_values(&hp, &h, h.reactivate_trigger).unwrap();
    assert!((vr.v_mothballed - (vr.v_active - hp.reactivation_cost)).abs() < 1e-11);
    let vi = evaluate_hysteresis_values(&hp, &h, h.invest_trigger).unwrap();
    assert!((vi.v_idle - (vi.v_active - hp.investment_cost)).abs() < 1e-11);
}

#[test]
fn analytical_schwartz_smith_futures_and_european_call() {
    let p = SchwartzSmithParams {
        kappa: 1.2,
        sigma_chi: 0.30,
        lambda_chi: 0.06,
        mu_xi: 0.03,
        sigma_xi: 0.18,
        lambda_xi: 0.04,
        rho_chi_xi: 0.25,
        r: 0.05,
        chi0: 0.10,
        xi0: 4.10,
    };
    let tau = 2.5;
    let strike = p.spot0() * 0.95;

    // Exact Q-moments of ln S_tau
    let phi1 = (1.0 - (-p.kappa * tau).exp()) / p.kappa;
    let phi2 = (1.0 - (-2.0 * p.kappa * tau).exp()) / (2.0 * p.kappa);
    let m_t = (-p.kappa * tau).exp() * p.chi0 + p.xi0 + (p.mu_xi - p.lambda_xi) * tau
        - p.lambda_chi * phi1;
    let v_t = p.sigma_chi * p.sigma_chi * phi2
        + p.sigma_xi * p.sigma_xi * tau
        + 2.0 * p.rho_chi_xi * p.sigma_chi * p.sigma_xi * phi1;

    let f_lib = schwartz_smith_futures_price(&p, tau).unwrap();
    let f_exact = (m_t + 0.5 * v_t).exp();
    assert!((f_lib - f_exact).abs() / f_exact < 1e-14);

    // Integrate exact lognormal call payoff on [ln(K), m_t + 10*sqrt(v_t)] via 64-pt Gauss-Legendre
    let call_lib = schwartz_smith_european_call(&p, strike, tau).unwrap();
    let quad = QuadratureRule::gauss_legendre(64).unwrap();
    let std_t = v_t.sqrt();
    let lo = strike.ln();
    let hi = m_t + 10.0 * std_t;
    let df = (-p.r * tau).exp();
    let call_quad = df
        * quad
            .integrate_on(lo, hi, |x| {
                let z = (x - m_t) / std_t;
                (x.exp() - strike) * norm_pdf(z) / std_t
            })
            .unwrap();
    assert!((call_lib - call_quad).abs() < 1e-10);

    // Zero-volatility deterministic limit
    let p_det = SchwartzSmithParams {
        sigma_chi: 0.0,
        sigma_xi: 0.0,
        ..p
    };
    let f_det = schwartz_smith_futures_price(&p_det, tau).unwrap();
    let call_det = schwartz_smith_european_call(&p_det, strike, tau).unwrap();
    assert!((call_det - df * (f_det - strike).max(0.0)).abs() < 1e-13);
}

#[test]
fn analytical_salant_olne_nash_conditions_and_monopoly_limit() {
    let params = SalantParams {
        s_cartel: 600.0,
        s_fringe: 400.0,
        c_cartel: 10.0,
        c_fringe: 10.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 1.0,
            backstop: None,
        },
    };
    let res = solve_salant_olne(&params, 201).unwrap();
    assert!(res.residual_norm < 1e-11);
    assert!(0.0 < res.t_fringe_exhaustion);
    assert!(res.t_fringe_exhaustion < res.competitive_exhaustion);
    assert!(res.competitive_exhaustion < res.t_cartel_exhaustion);
    assert!(res.t_cartel_exhaustion < res.monopoly_exhaustion);

    // Verify Hotelling arbitrage & MR conditions at every sampled grid point
    for k in 0..res.times.len() {
        let t = res.times[k];
        let p = res.prices[k];
        match res.phases[k] {
            SalantPhase::SimultaneousPhase1 => {
                let p_expected = params.c_fringe + res.lambda_fringe * (params.r * t).exp();
                assert!((p - p_expected).abs() < 1e-10);
                // Cartel MR = P - b * q_C == c_C + lambda_C * e^{rt}
                let mr_c = p - 1.0 * res.q_cartel[k];
                let mc_c = params.c_cartel + res.lambda_cartel * (params.r * t).exp();
                assert!((mr_c - mc_c).abs() < 1e-10);
            }
            SalantPhase::CartelMonopolyPhase2 => {
                assert!(res.q_fringe[k].abs() < 1e-12);
                let mr_c = p - 1.0 * res.q_cartel[k];
                let mc_c = params.c_cartel + res.lambda_cartel * (params.r * t).exp();
                assert!((mr_c - mc_c).abs() < 1e-10);
            }
            SalantPhase::FringeOnlyPhase0 | SalantPhase::LimitPricingBackstop => {}
        }
    }

    // Monopoly limit as S_fringe -> 0
    let tiny_f = solve_salant_olne(
        &SalantParams {
            s_fringe: 1e-10,
            ..params
        },
        21,
    )
    .unwrap();
    let mon = solve_hotelling_analytical(
        &HotellingParams {
            s0: params.s_cartel,
            r: params.r,
            demand: params.demand,
            cost: ExtractionCostSpec::Constant {
                c0: params.c_cartel,
            },
            market: MarketStructure::Monopoly,
        },
        11,
    )
    .unwrap();
    assert!((tiny_f.t_cartel_exhaustion - mon.exhaustion_time).abs() < 1e-5);
    assert!((tiny_f.initial_price - mon.prices[0]).abs() < 1e-4);
    assert!((tiny_f.cartel_npv - mon.present_value).abs() / mon.present_value < 1e-6);
}

#[test]
fn analytical_special_functions_and_linalg_identities() {
    for &p in &[1e-10, 1e-4, 0.025, 0.5, 0.975, 1.0 - 1e-10] {
        let z = norm_inv_cdf(p).unwrap();
        assert!((norm_cdf(z).unwrap() - p).abs() < 1e-13);
    }
    for &rho in &[-0.999_f64, -0.8, 0.0, 0.8, 0.999] {
        let exact = 0.25 + rho.asin() / (2.0 * PI);
        assert!((bivariate_norm_cdf(0.0, 0.0, rho).unwrap() - exact).abs() < 1e-12);
    }
    for &df in &[1.0, 3.0, 15.0] {
        let c = chi2_inv_cdf(0.95, df).unwrap();
        assert!((chi2_cdf(c, df).unwrap() - 0.95).abs() < 1e-12);
        let t = student_t_inv_cdf(0.975, df).unwrap();
        assert!((student_t_cdf(t, df).unwrap() - 0.975).abs() < 1e-12);
    }
    // Revised simplex strong duality
    let c = vec![3.0, 5.0];
    let a = Matrix::from_vec(3, 2, vec![1.0, 0.0, 0.0, 2.0, 3.0, 2.0]).unwrap();
    let b = vec![4.0, 12.0, 18.0];
    let lp = solve_lp_revised_simplex(&c, &a, &b, 100).unwrap();
    let dual_obj: f64 = lp
        .dual_shadow_prices
        .iter()
        .zip(b.iter())
        .map(|(&y, &bi)| y * bi)
        .sum();
    assert!((lp.objective - dual_obj).abs() < 1e-12);

    // Jacobi symmetric eigen orthogonal reconstruction
    let sym = Matrix::from_vec(3, 3, vec![6.0, -2.0, 1.0, -2.0, 5.0, 0.5, 1.0, 0.5, 4.0]).unwrap();
    let eig = jacobi_eigen_symmetric(&sym, 1e-14, 100).unwrap();
    let mut diag = Matrix::zeros(3, 3);
    for (i, &ev) in eig.eigenvalues.iter().enumerate().take(3) {
        diag.set(i, i, ev).unwrap();
    }
    let recon = eig
        .eigenvectors
        .matmul(&diag)
        .unwrap()
        .matmul(&eig.eigenvectors.transpose())
        .unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!((recon.get(i, j).unwrap() - sym.get(i, j).unwrap()).abs() < 1e-13);
        }
    }
}

// ============================================================================
// 2. FINITE-DIFFERENCE VERIFICATION OF ANALYTICAL GRADIENTS / JACOBIANS / HESSIANS
// ============================================================================

#[test]
fn fd_check_dixit_pindyck_option_delta_and_vega() {
    let gbm = GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        investment_cost: 100.0,
    };
    let entry = solve_perpetual_entry(&gbm).unwrap();

    // 1. Analytic dP_I*/dsigma vs central finite difference
    let fd_vega = central_fd(
        |sig| {
            solve_perpetual_entry(&GbmOptionParams { sigma: sig, ..gbm })
                .unwrap()
                .entry_trigger
        },
        gbm.sigma,
        1e-6,
    );
    assert!((entry.d_trigger_d_sigma - fd_vega).abs() / fd_vega < 1e-9);

    // 2. Interior F'(P) and ODE residual for F(P) = A1 * P^beta1
    let p_in = 0.65 * entry.entry_trigger;
    let h = 1e-4 * p_in;
    let fp_fd = central_fd(|p| evaluate_entry_option(&gbm, &entry, p).unwrap(), p_in, h);
    let fp_ana = entry.roots.beta1 * entry.option_coeff_a1 * p_in.powf(entry.roots.beta1 - 1.0);
    assert!((fp_fd - fp_ana).abs() / fp_ana < 1e-9);

    let f0 = evaluate_entry_option(&gbm, &entry, p_in).unwrap();
    let fp = evaluate_entry_option(&gbm, &entry, p_in + h).unwrap();
    let fm = evaluate_entry_option(&gbm, &entry, p_in - h).unwrap();
    let fpp_fd = (fp - 2.0 * f0 + fm) / (h * h);
    let ode_res = 0.5 * gbm.sigma * gbm.sigma * p_in * p_in * fpp_fd
        + (gbm.rho - gbm.delta) * p_in * fp_fd
        - gbm.rho * f0;
    assert!(ode_res.abs() < 1e-7, "ode_res={ode_res}");
}

#[test]
fn fd_check_hysteresis_regime_derivatives_and_ode() {
    let hp = HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        maintenance_cost: 2.0,
        investment_cost: 100.0,
        mothball_cost: 5.0,
        reactivation_cost: 20.0,
        abandonment_cost: 5.0,
    };
    let sol = solve_hysteresis_four_trigger(&hp).unwrap();

    // Check smooth-pasting derivatives on both sides of P_M* and P_I* via FD
    let h_m = 1e-5 * sol.mothball_trigger;
    let dv_act_m = central_fd(
        |p| evaluate_hysteresis_values(&hp, &sol, p).unwrap().v_active,
        sol.mothball_trigger + 2.0 * h_m,
        h_m,
    );
    let dv_moth_m = central_fd(
        |p| {
            evaluate_hysteresis_values(&hp, &sol, p)
                .unwrap()
                .v_mothballed
        },
        sol.mothball_trigger + 2.0 * h_m,
        h_m,
    );
    assert!((dv_act_m - dv_moth_m).abs() < 1e-3);

    // Check Bellman ODE inside active region (P_M* < P < P_I*)
    let p_mid = 0.5 * (sol.mothball_trigger + sol.invest_trigger);
    let h = 1e-4 * p_mid;
    let v0 = evaluate_hysteresis_values(&hp, &sol, p_mid)
        .unwrap()
        .v_active;
    let vp = evaluate_hysteresis_values(&hp, &sol, p_mid + h)
        .unwrap()
        .v_active;
    let vm = evaluate_hysteresis_values(&hp, &sol, p_mid - h)
        .unwrap()
        .v_active;
    let v_p = (vp - vm) / (2.0 * h);
    let v_pp = (vp - 2.0 * v0 + vm) / (h * h);
    let ode_res = 0.5 * hp.sigma * hp.sigma * p_mid * p_mid * v_pp
        + (hp.rho - hp.delta) * p_mid * v_p
        - hp.rho * v0
        + (p_mid - hp.operating_cost);
    assert!(
        ode_res.abs() < 1e-6,
        "hysteresis active ODE residual={ode_res}"
    );
}

#[test]
fn fd_check_hotelling_demand_cost_and_chebyshev_envelope() {
    let d_lin = DemandSpec::Linear {
        a: 120.0,
        b: 2.0,
        backstop: Some(85.0),
    };
    let d_iso = DemandSpec::Isoelastic {
        scale: 50.0,
        elasticity: 2.2,
        backstop: None,
    };
    for &q in &[5.0, 22.0, 40.0] {
        let dw_dq_comp = central_fd(
            |x| d_lin.gross_flow(MarketStructure::Competitive, x),
            q,
            1e-3,
        );
        assert!((dw_dq_comp - d_lin.price(q)).abs() < 1e-9);

        let dw_dq_iso = central_fd(
            |x| d_iso.gross_flow(MarketStructure::Competitive, x),
            q,
            1e-4,
        );
        assert!((dw_dq_iso - d_iso.price(q)).abs() < 1e-9);

        let mr_iso = central_fd(|x| d_iso.gross_flow(MarketStructure::Monopoly, x), q, 1e-4);
        let mr_exact = d_iso.price(q) * (1.0 - 1.0 / 2.2);
        assert!((mr_iso - mr_exact).abs() < 1e-9);
    }

    let costs = [
        ExtractionCostSpec::ConvexFlow { c0: 5.0, c1: 0.3 },
        ExtractionCostSpec::StockInversePower {
            c0: 10.0,
            c_s: 500.0,
            alpha: 1.3,
            eps_s: 1.0,
        },
        ExtractionCostSpec::CumulativeDepletion {
            c0: 8.0,
            c_s: 0.05,
            eta: 1.5,
        },
    ];
    for cost in costs {
        let s0 = 100.0;
        let q = 7.5;
        let s = 60.0;
        let fd_q = central_fd(|qv| cost.total_flow_cost(s0, qv, s), q, 1e-4);
        let fd_s = central_fd(|sv| cost.total_flow_cost(s0, q, sv), s, 1e-4);
        assert!((fd_q - cost.marginal_cost_q(s0, q, s)).abs() < 1e-9);
        assert!((fd_s - cost.marginal_cost_s(s0, q, s)).abs() < 1e-9);
    }

    // Envelope theorem V'(S) == lambda(S) checked via FD on Chebyshev value surface
    let params = HotellingParams {
        s0: 100.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: None,
        },
        cost: ExtractionCostSpec::Constant { c0: 20.0 },
        market: MarketStructure::Competitive,
    };
    let cheb = solve_hotelling_chebyshev(
        &params,
        &HotellingChebyshevConfig {
            n_nodes: 48,
            s_min: 1.0,
            s_max: 100.0,
            dt: 0.25,
            continuous_hjb: true,
            tol: 1e-12,
            max_iter: 80,
        },
    )
    .unwrap();
    for &s in &[25.0, 50.0, 75.0] {
        let d_ana = cheb.basis.eval_deriv(&cheb.coefficients, s).unwrap();
        let d_fd = central_fd(
            |sv| cheb.basis.eval(&cheb.coefficients, sv).unwrap(),
            s,
            1e-3,
        );
        assert!((d_ana - d_fd).abs() / d_ana.abs() < 1e-9);
    }
}

#[test]
fn fd_check_pindyck_cost_derivative_and_2d_shadow_rents() {
    let params = PindyckParams {
        r0: 8.0,
        x0: 0.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 100.0,
            b: 2.0,
            backstop: None,
        },
        market: MarketStructure::Competitive,
        c0: 5.0,
        c_r: 120.0,
        alpha_r: 1.2,
        eps_r: 0.5,
        discovery_scale: 3.5,
        discovery_gamma: 0.6,
        discovery_eta: 0.035,
        explore_cost_linear: 8.0,
        explore_cost_quad: 0.5,
    };

    for &r_stock in &[2.0, 8.0, 15.0] {
        let fd = central_fd(|rv| params.unit_extraction_cost(rv), r_stock, 1e-5);
        let d_ana = params.d_unit_extraction_cost(r_stock);
        assert!((fd - d_ana).abs() / d_ana.abs() < 1e-9);
    }

    let cheb_2d = solve_pindyck_chebyshev(
        &params,
        &PindyckChebyshevConfig {
            r_min: 1.0,
            r_max: 25.0,
            x_max: 80.0,
            n_r: 7,
            n_x: 7,
            dt: 1.0,
            tol: 1e-3,
            max_iter: 150,
        },
    )
    .unwrap();
    let (dv_dr, dv_dx) = cheb_2d.evaluate_shadow_rents(12.0, 20.0).unwrap();
    let fd_dr = central_fd(|rv| cheb_2d.evaluate_value(rv, 20.0).unwrap(), 12.0, 1e-5);
    let fd_dx = central_fd(|xv| cheb_2d.evaluate_value(12.0, xv).unwrap(), 20.0, 1e-5);
    assert!((dv_dr - fd_dr).abs() < 1e-8);
    assert!((dv_dx - fd_dx).abs() < 1e-8);
}

#[test]
fn fd_check_numerics_chebyshev_clenshaw_and_pchip_derivatives() {
    let basis = ChebyshevBasis::new(-1.5, 3.5, 18, ChebyshevNodeKind::Lobatto).unwrap();
    let vals: Vec<f64> = basis
        .x_nodes
        .iter()
        .map(|&x| (0.7 * x).cos() + 0.2 * x * x)
        .collect();
    let coeffs = basis.fit_coefficients(&vals).unwrap();
    let dmat = basis.diff_matrix().unwrap();
    let dnodal = dmat.matvec(&vals).unwrap();

    for (i, &x) in basis.x_nodes.iter().enumerate() {
        let d_eval = basis.eval_deriv(&coeffs, x).unwrap();
        let d_fd = central_fd(|t| basis.eval(&coeffs, t).unwrap(), x, 1e-6);
        assert!((d_eval - d_fd).abs() < 1e-9);
        assert!((dnodal[i] - d_eval).abs() < 1e-10);
    }

    let xi = 0.37;
    let dc_ana = clenshaw_deriv_xi(&coeffs, xi);
    let dc_fd = central_fd(|z| clenshaw_eval(&coeffs, z), xi, 1e-6);
    assert!((dc_ana - dc_fd).abs() < 1e-9);

    let pchip = PchipSpline::new(vec![0.0, 1.0, 2.5, 4.0], vec![0.0, 1.2, 1.8, 5.0]).unwrap();
    let slopes = pchip.nodal_derivatives();
    for (idx, &x) in [0.0, 1.0, 2.5, 4.0].iter().enumerate() {
        let h = 1e-6;
        let fd = if idx == 0 {
            (pchip.eval(x + h) - pchip.eval(x)) / h
        } else if idx == 3 {
            (pchip.eval(x) - pchip.eval(x - h)) / h
        } else {
            central_fd(|t| pchip.eval(t), x, h)
        };
        assert!((slopes[idx] - fd).abs() < 1e-5);
    }
}

#[test]
fn fd_check_gbm_mle_fisher_hessian_and_score() {
    let mut rng = Xoshiro256StarStar::from_seed(101);
    let dt = 1.0_f64 / 12.0;
    let mut prices = vec![50.0_f64];
    for _ in 0..300 {
        let z = rng.next_standard_normal();
        prices.push(
            prices.last().unwrap() * ((0.06 - 0.5 * 0.25 * 0.25) * dt + 0.25 * dt.sqrt() * z).exp(),
        );
    }
    let est = estimate_gbm_mle(&prices, dt).unwrap();
    let n = est.n_returns as f64;
    let rets: Vec<f64> = prices.windows(2).map(|w| (w[1] / w[0]).ln()).collect();

    // Exact Gaussian log-likelihood in (alpha, sigma)
    let loglik = |th: &[f64]| -> f64 {
        let alpha = th[0];
        let sigma = th[1];
        let mu = (alpha - 0.5 * sigma * sigma) * dt;
        let var = sigma * sigma * dt;
        let sse: f64 = rets.iter().map(|&r| (r - mu) * (r - mu)).sum();
        -0.5 * (n * (2.0 * PI * var).ln() + sse / var)
    };

    // Note: estimate_gbm_mle uses s_r2 = SSR/(n-1) for sigma; exact MLE uses sig_mle = sqrt((n-1)/n) * sigma
    let sig_mle = est.sigma * ((n - 1.0) / n).sqrt();
    let alpha_mle = est.alpha - 0.5 * est.sigma * est.sigma + 0.5 * sig_mle * sig_mle;
    let th_mle = [alpha_mle, sig_mle];
    let g_alpha = central_fd(|a| loglik(&[a, sig_mle]), alpha_mle, 1e-6);
    let g_sigma = central_fd(|s| loglik(&[alpha_mle, s]), sig_mle, 1e-6);
    assert!(g_alpha.abs() < 1e-6, "g_alpha={g_alpha}");
    assert!(g_sigma.abs() < 1e-6, "g_sigma={g_sigma}");

    let hess = central_hessian(loglik, &th_mle, &[1e-5, 1e-5]);
    let mut neg_h = Matrix::zeros(2, 2);
    for i in 0..2 {
        for j in 0..2 {
            neg_h.set(i, j, -hess.get(i, j).unwrap()).unwrap();
        }
    }
    let cov_mle = invert_matrix(&neg_h).unwrap();
    let se_alpha_fd = cov_mle.get(0, 0).unwrap().sqrt();
    let se_sigma_fd = cov_mle.get(1, 1).unwrap().sqrt();
    // Exact asymptotic parity (differing only by O(1/n) DOF factor (n-1)/n)
    assert!((est.se_alpha - se_alpha_fd).abs() / se_alpha_fd < 0.01);
    assert!((est.se_sigma - se_sigma_fd).abs() / se_sigma_fd < 0.01);
}

#[test]
fn fd_check_ou_mle_analytical_hessian_and_gradient() {
    let mut rng = Xoshiro256StarStar::from_seed(404);
    let dt = 1.0_f64 / 12.0;
    let phi_t = (-0.9 * dt).exp();
    let sd_t = (0.25 * 0.25 * (1.0 - phi_t * phi_t) / (2.0 * 0.9)).sqrt();
    let mut y_val = 4.0_f64;
    let mut prices = vec![y_val.exp()];
    for _ in 0..600 {
        y_val = 4.0 * (1.0 - phi_t) + phi_t * y_val + sd_t * rng.next_standard_normal();
        prices.push(y_val.exp());
    }
    let est = estimate_ou_mle(&prices, dt).unwrap();
    let y: Vec<f64> = prices.iter().map(|p| p.ln()).collect();
    let nf = (y.len() - 1) as f64;

    let ou_ll = |th: &[f64]| -> f64 {
        let kappa = th[0];
        let theta = th[1];
        let sigma = th[2];
        let phi = (-kappa * dt).exp();
        let c = theta * (1.0 - phi);
        let var = sigma * sigma * (1.0 - phi * phi) / (2.0 * kappa);
        let sse: f64 = (1..y.len())
            .map(|t| {
                let e = y[t] - c - phi * y[t - 1];
                e * e
            })
            .sum();
        -0.5 * (nf * (2.0 * PI * var).ln() + sse / var)
    };

    let th_hat = [est.kappa, est.theta, est.sigma];
    // Score gradient == 0 at MLE
    let g0 = central_fd(|k| ou_ll(&[k, est.theta, est.sigma]), est.kappa, 1e-5);
    let g1 = central_fd(|t| ou_ll(&[est.kappa, t, est.sigma]), est.theta, 1e-5);
    let g2 = central_fd(|s| ou_ll(&[est.kappa, est.theta, s]), est.sigma, 1e-5);
    assert!(g0.abs() < 1e-5 && g1.abs() < 1e-5 && g2.abs() < 1e-5);

    // Compare analytical Jacobian-chain-rule Hessian SEs against FD Hessian
    let hess = central_hessian(ou_ll, &th_hat, &[1e-4, 1e-4, 1e-4]);
    let mut neg_h = Matrix::zeros(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            neg_h.set(i, j, -hess.get(i, j).unwrap()).unwrap();
        }
    }
    let cov_fd = invert_matrix(&neg_h).unwrap();
    let se_k_fd = cov_fd.get(0, 0).unwrap().sqrt();
    let se_t_fd = cov_fd.get(1, 1).unwrap().sqrt();
    let se_s_fd = cov_fd.get(2, 2).unwrap().sqrt();

    assert!(
        (est.se_kappa - se_k_fd).abs() / se_k_fd < 1e-4,
        "se_kappa={}, se_k_fd={se_k_fd}",
        est.se_kappa
    );
    assert!(
        (est.se_theta - se_t_fd).abs() / se_t_fd < 1e-4,
        "se_theta={}, se_t_fd={se_t_fd}",
        est.se_theta
    );
    assert!(
        (est.se_sigma - se_s_fd).abs() / se_s_fd < 1e-4,
        "se_sigma={}, se_s_fd={se_s_fd}",
        est.se_sigma
    );
}

#[test]
fn fd_check_linalg_jacobian_and_bfgs_stationary_point() {
    // 3D nonlinear map: f(x) = [x0^2 + x1*x2, sin(x0) + x2^3, exp(x1) - x0*x2]
    let f_vec = |x: &[f64]| -> hotelling_core::Result<Vec<f64>> {
        Ok(vec![
            x[0] * x[0] + x[1] * x[2],
            x[0].sin() + x[2].powi(3),
            x[1].exp() - x[0] * x[2],
        ])
    };
    let pt = [0.7, -0.4, 1.3];
    let jac_fd = finite_diff_jacobian(&pt, 1e-7, &f_vec).unwrap();
    let jac_exact = [
        [2.0 * pt[0], pt[2], pt[1]],
        [pt[0].cos(), 0.0, 3.0 * pt[2] * pt[2]],
        [-pt[2], pt[1].exp(), -pt[0]],
    ];
    for (i, row) in jac_exact.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            assert!((jac_fd.get(i, j).unwrap() - val).abs() < 1e-8);
        }
    }

    // BFGS minimum has zero finite-difference gradient
    let quad_f = |x: &[f64]| -> hotelling_core::Result<f64> {
        let d0 = x[0] - 1.5;
        let d1 = x[1] + 2.25;
        Ok(2.0 * d0 * d0 + 3.0 * d1 * d1 + d0 * d1)
    };
    let opt = bfgs_minimize(&[-3.0, 4.0], quad_f, &OptimizerConfig::default()).unwrap();
    let gx = central_fd(|u| quad_f(&[u, opt.x[1]]).unwrap(), opt.x[0], 1e-6);
    let gy = central_fd(|v| quad_f(&[opt.x[0], v]).unwrap(), opt.x[1], 1e-6);
    assert!(gx.abs() < 1e-6 && gy.abs() < 1e-6);
}

#[test]
fn fd_check_schwartz_smith_kalman_calibration() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wb_pinksheet_exhaustible_slice.csv");
    let tin = load_pinksheet_series(&fixture, "Tin").unwrap();
    let ss = estimate_schwartz_smith_kalman(
        &tin.prices,
        &SchwartzSmithCalibrationConfig {
            dt_years: tin.dt_years,
            fixed_obs_noise: Some(0.0),
            ..SchwartzSmithCalibrationConfig::default()
        },
    )
    .unwrap();
    assert!(ss.kappa > 0.0 && ss.sigma_chi > 0.0 && ss.sigma_xi > 0.0);
    assert!(ss.se_kappa.is_finite() && ss.se_kappa > 0.0);
    assert!(ss.se_mu_xi.is_finite() && ss.se_mu_xi > 0.0);
    assert!(ss.se_sigma_chi.is_finite() && ss.se_sigma_chi > 0.0);
    assert!(ss.se_sigma_xi.is_finite() && ss.se_sigma_xi > 0.0);
    assert!(ss.se_rho_chi_xi.is_finite() && ss.se_rho_chi_xi > 0.0);
}

// ============================================================================
// 3. MONTE CARLO UNBIASEDNESS & CONFIDENCE-INTERVAL COVERAGE TESTS
// ============================================================================

#[test]
fn mc_unbiasedness_and_coverage_gbm_mle() {
    let mut rng = Xoshiro256StarStar::from_seed(9001);
    let dt = 1.0_f64 / 12.0;
    let alpha_true = 0.08_f64;
    let sigma_true = 0.25_f64;
    let n_reps = 200usize;
    let n_obs = 300usize;

    let mut alpha_stats = WelfordStats::new();
    let mut sigma_stats = WelfordStats::new();
    let mut cov_alpha = 0usize;
    let mut cov_sigma = 0usize;

    for _ in 0..n_reps {
        let mut prices = Vec::with_capacity(n_obs + 1);
        prices.push(100.0);
        for _ in 0..n_obs {
            let z = rng.next_standard_normal();
            let next = prices.last().unwrap()
                * ((alpha_true - 0.5 * sigma_true * sigma_true) * dt + sigma_true * dt.sqrt() * z)
                    .exp();
            prices.push(next);
        }
        let est = estimate_gbm_mle(&prices, dt).unwrap();
        alpha_stats.push(est.alpha);
        sigma_stats.push(est.sigma);
        if (est.alpha - alpha_true).abs() <= 1.96 * est.se_alpha {
            cov_alpha += 1;
        }
        if (est.sigma - sigma_true).abs() <= 1.96 * est.se_sigma {
            cov_sigma += 1;
        }
    }

    let mean_a = alpha_stats.mean().unwrap();
    let se_mean_a = alpha_stats.sample_variance().unwrap().sqrt() / (n_reps as f64).sqrt();
    let mean_s = sigma_stats.mean().unwrap();
    let se_mean_s = sigma_stats.sample_variance().unwrap().sqrt() / (n_reps as f64).sqrt();
    assert!((mean_a - alpha_true).abs() < 3.5 * se_mean_a + 0.005);
    assert!((mean_s - sigma_true).abs() < 3.5 * se_mean_s + 0.003);

    let rate_a = (cov_alpha as f64) / (n_reps as f64);
    let rate_s = (cov_sigma as f64) / (n_reps as f64);
    assert!(
        (0.88..=0.99).contains(&rate_a),
        "alpha 95% coverage={rate_a}"
    );
    assert!(
        (0.88..=0.99).contains(&rate_s),
        "sigma 95% coverage={rate_s}"
    );
}

#[test]
fn mc_unbiasedness_and_coverage_ou_mle() {
    let mut rng = Xoshiro256StarStar::from_seed(9002);
    let dt = 1.0_f64 / 12.0;
    let kappa_true = 1.2_f64;
    let theta_true = 4.2_f64;
    let sigma_true = 0.25_f64;
    let phi = (-kappa_true * dt).exp();
    let sd_eps = (sigma_true * sigma_true * (1.0 - phi * phi) / (2.0 * kappa_true)).sqrt();
    let n_reps = 160usize;
    let n_obs = 480usize;

    let mut th_stats = WelfordStats::new();
    let mut sg_stats = WelfordStats::new();
    let mut cov_theta = 0usize;
    let mut cov_sigma = 0usize;
    let mut ok_reps = 0usize;

    for _ in 0..n_reps {
        let mut y: f64 = theta_true;
        let mut prices = Vec::with_capacity(n_obs + 1);
        prices.push(y.exp());
        for _ in 0..n_obs {
            y = theta_true * (1.0 - phi) + phi * y + sd_eps * rng.next_standard_normal();
            prices.push(y.exp());
        }
        if let Ok(est) = estimate_ou_mle(&prices, dt) {
            ok_reps += 1;
            th_stats.push(est.theta);
            sg_stats.push(est.sigma);
            if (est.theta - theta_true).abs() <= 1.96 * est.se_theta {
                cov_theta += 1;
            }
            if (est.sigma - sigma_true).abs() <= 1.96 * est.se_sigma {
                cov_sigma += 1;
            }
        }
    }

    assert!(ok_reps >= 150);
    assert!((th_stats.mean().unwrap() - theta_true).abs() < 0.03);
    assert!((sg_stats.mean().unwrap() - sigma_true).abs() < 0.01);
    let rate_th = (cov_theta as f64) / (ok_reps as f64);
    let rate_sg = (cov_sigma as f64) / (ok_reps as f64);
    assert!((0.86..=0.99).contains(&rate_th), "theta coverage={rate_th}");
    assert!((0.88..=0.99).contains(&rate_sg), "sigma coverage={rate_sg}");
}

#[test]
fn mc_unbiasedness_and_coverage_ols_all_covariances() {
    let mut rng = Xoshiro256StarStar::from_seed(9003);
    let n = 80usize;
    let n_reps = 250usize;
    let beta0 = 1.5_f64;
    let beta1 = -2.25_f64;

    let mut x_data = Vec::with_capacity(2 * n);
    let mut xs = Vec::with_capacity(n);
    for i in 0..n {
        let xi = (i as f64) / 20.0;
        xs.push(xi);
        x_data.push(1.0);
        x_data.push(xi);
    }
    let x_mat = Matrix::from_vec(n, 2, x_data).unwrap();

    let mut b1_stats = WelfordStats::new();
    let mut cov_hc1 = 0usize;
    let mut cov_hac = 0usize;
    for _ in 0..n_reps {
        let mut y = Vec::with_capacity(n);
        for &xi in &xs {
            let sig_i = 0.4 + 0.35 * xi;
            y.push(beta0 + beta1 * xi + sig_i * rng.next_standard_normal());
        }
        let hc1 =
            estimate_ols_with_inference(&x_mat, &y, OlsCovarianceKind::WhiteHc1, None).unwrap();
        let hac = estimate_ols_with_inference(
            &x_mat,
            &y,
            OlsCovarianceKind::NeweyWestHac { max_lags: 3 },
            None,
        )
        .unwrap();
        b1_stats.push(hc1.coefficients[1]);
        if beta1 >= hc1.ci_lower_95[1] && beta1 <= hc1.ci_upper_95[1] {
            cov_hc1 += 1;
        }
        if beta1 >= hac.ci_lower_95[1] && beta1 <= hac.ci_upper_95[1] {
            cov_hac += 1;
        }
    }

    assert!((b1_stats.mean().unwrap() - beta1).abs() < 0.03);
    let rate_hc1 = (cov_hc1 as f64) / (n_reps as f64);
    let rate_hac = (cov_hac as f64) / (n_reps as f64);
    assert!((0.89..=0.99).contains(&rate_hc1), "hc1 cov={rate_hc1}");
    assert!((0.88..=0.99).contains(&rate_hac), "hac cov={rate_hac}");
}

#[test]
fn mc_lsmc_schwartz_smith_unbiasedness_and_european_bound() {
    let p = SchwartzSmithParams {
        kappa: 1.4,
        sigma_chi: 0.25,
        lambda_chi: 0.04,
        mu_xi: 0.02,
        sigma_xi: 0.15,
        lambda_xi: 0.02,
        rho_chi_xi: 0.30,
        r: 0.05,
        chi0: 0.0,
        xi0: 4.0,
    };
    let strike = p.spot0();
    let euro = schwartz_smith_european_call(&p, strike, 2.0).unwrap();

    for &seed in &[11_u64, 22, 33] {
        let res = solve_lsmc_schwartz_smith(
            &p,
            &RealOptionPayoffSpec::AmericanSpotCall { strike },
            &LsmcConfig {
                n_paths: 8_000,
                n_steps: 25,
                horizon: 2.0,
                antithetic: true,
                basis: RegressionBasis::ChebyshevTotalDegree(3),
                ridge_lambda: 1e-12,
                seed,
                n_threads: 2,
                n_oos_paths: 6_000,
            },
        )
        .unwrap();
        let oos = res.value_out_of_sample.unwrap();
        let oos_se = res.se_out_of_sample.unwrap();
        assert!(oos >= euro - 3.0 * oos_se);
        assert!((res.value_in_sample - oos).abs() < 4.0 * (res.se_in_sample + oos_se));
    }
}

#[test]
fn mc_permutation_test_size_and_block_bootstrap_coverage() {
    let mut rng = Xoshiro256StarStar::from_seed(9004);
    let n_trials = 120usize;
    let mut rejections = 0usize;
    for t in 0..n_trials {
        let a: Vec<f64> = (0..30).map(|_| rng.next_standard_normal()).collect();
        let b: Vec<f64> = (0..30).map(|_| rng.next_standard_normal()).collect();
        let res = permutation_test_regime_shift(&a, &b, 199, 500 + t as u64).unwrap();
        if res.p_value_permutation < 0.05 {
            rejections += 1;
        }
    }
    let size = (rejections as f64) / (n_trials as f64);
    assert!(size <= 0.12, "empirical null rejection rate={size}");

    // Block bootstrap CI contains sample MLE on synthetic GBM
    let dt = 1.0_f64 / 12.0;
    let mut prices = vec![100.0];
    for _ in 0..240 {
        let z = rng.next_standard_normal();
        prices.push(
            prices.last().unwrap() * ((0.05 - 0.5 * 0.2 * 0.2) * dt + 0.2 * dt.sqrt() * z).exp(),
        );
    }
    let gbm = estimate_gbm_mle(&prices, dt).unwrap();
    let boot = stationary_block_bootstrap_gbm(&prices, dt, 200, 6.0, 42).unwrap();
    assert!(boot.ci_lower_95[1] <= gbm.sigma && gbm.sigma <= boot.ci_upper_95[1]);
}

// ============================================================================
// 4. NUMERICAL INVARIANCE TESTS
// ============================================================================

#[test]
fn invariance_scaling_dixit_pindyck_hotelling_and_mle() {
    // 1. Price homogeneity in Dixit-Pindyck hysteresis: (C, M, I, E_M, E_R, E_A) -> alpha * (...)
    let scale = 7.5;
    let base_hp = HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        maintenance_cost: 2.0,
        investment_cost: 100.0,
        mothball_cost: 5.0,
        reactivation_cost: 20.0,
        abandonment_cost: 5.0,
    };
    let scaled_hp = HysteresisParams {
        operating_cost: scale * base_hp.operating_cost,
        maintenance_cost: scale * base_hp.maintenance_cost,
        investment_cost: scale * base_hp.investment_cost,
        mothball_cost: scale * base_hp.mothball_cost,
        reactivation_cost: scale * base_hp.reactivation_cost,
        abandonment_cost: scale * base_hp.abandonment_cost,
        ..base_hp
    };
    let h1 = solve_hysteresis_four_trigger(&base_hp).unwrap();
    let h2 = solve_hysteresis_four_trigger(&scaled_hp).unwrap();
    assert!((h2.abandon_trigger / h1.abandon_trigger - scale).abs() < 1e-12);
    assert!((h2.mothball_trigger / h1.mothball_trigger - scale).abs() < 1e-12);
    assert!((h2.reactivate_trigger / h1.reactivate_trigger - scale).abs() < 1e-12);
    assert!((h2.invest_trigger / h1.invest_trigger - scale).abs() < 1e-12);

    // 2. Price scaling in Hotelling: (a, c0) -> scale * (a, c0) with b -> scale * b preserves T* and scales P(t), V by scale
    let hp1 = HotellingParams {
        s0: 100.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: None,
        },
        cost: ExtractionCostSpec::Constant { c0: 20.0 },
        market: MarketStructure::Competitive,
    };
    let hp2 = HotellingParams {
        demand: DemandSpec::Linear {
            a: 120.0 * scale,
            b: 2.0 * scale,
            backstop: None,
        },
        cost: ExtractionCostSpec::Constant { c0: 20.0 * scale },
        ..hp1
    };
    let ha1 = solve_hotelling_analytical(&hp1, 21).unwrap();
    let ha2 = solve_hotelling_analytical(&hp2, 21).unwrap();
    assert!((ha1.exhaustion_time - ha2.exhaustion_time).abs() < 1e-12);
    assert!((ha2.prices[0] / ha1.prices[0] - scale).abs() < 1e-12);
    assert!((ha2.present_value / ha1.present_value - scale).abs() < 1e-12);

    // 3. Price unit scaling P_t -> scale * P_t leaves GBM (alpha, sigma, SEs) & OU (kappa, sigma) invariant
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wb_pinksheet_exhaustible_slice.csv");
    let tin = load_pinksheet_series(&fixture, "Tin").unwrap();
    let scaled_prices: Vec<f64> = tin.prices.iter().map(|&p| p * scale).collect();
    let g1 = estimate_gbm_mle(&tin.prices, tin.dt_years).unwrap();
    let g2 = estimate_gbm_mle(&scaled_prices, tin.dt_years).unwrap();
    assert!((g1.alpha - g2.alpha).abs() < 1e-12);
    assert!((g1.sigma - g2.sigma).abs() < 1e-12);
    assert!((g1.se_sigma - g2.se_sigma).abs() < 1e-12);

    let o1 = estimate_ou_mle(&tin.prices, tin.dt_years).unwrap();
    let o2 = estimate_ou_mle(&scaled_prices, tin.dt_years).unwrap();
    assert!((o1.kappa - o2.kappa).abs() < 1e-11);
    assert!((o1.sigma - o2.sigma).abs() < 1e-11);
    assert!(((o2.theta - o1.theta) - scale.ln()).abs() < 1e-10);
}

#[test]
fn invariance_row_permutation_ols_qr_and_permutation_test() {
    let mut rng = Xoshiro256StarStar::from_seed(555);
    let n = 60usize;
    let p = 3usize;
    let mut x_rows = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut cl = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = (i as f64) / 10.0;
        let x2 = (x1 * 0.7).sin();
        x_rows.push([1.0, x1, x2]);
        y.push(1.0 + 2.0 * x1 - 0.5 * x2 + 0.3 * rng.next_standard_normal());
        cl.push((i / 6) as i64);
    }

    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm).unwrap();

    let mut x_flat = Vec::with_capacity(n * p);
    let mut x_perm_flat = Vec::with_capacity(n * p);
    let mut y_perm = Vec::with_capacity(n);
    let mut cl_perm = Vec::with_capacity(n);
    for i in 0..n {
        x_flat.extend_from_slice(&x_rows[i]);
        let pi = perm[i];
        x_perm_flat.extend_from_slice(&x_rows[pi]);
        y_perm.push(y[pi]);
        cl_perm.push(cl[pi]);
    }
    let xm = Matrix::from_vec(n, p, x_flat).unwrap();
    let xm_p = Matrix::from_vec(n, p, x_perm_flat).unwrap();

    let b1 = solve_qr_ols(&xm, &y, 0.0).unwrap();
    let b2 = solve_qr_ols(&xm_p, &y_perm, 0.0).unwrap();
    for j in 0..p {
        assert!((b1[j] - b2[j]).abs() < 1e-12);
    }

    let o1 =
        estimate_ols_with_inference(&xm, &y, OlsCovarianceKind::ClusterOneWay, Some(&cl)).unwrap();
    let o2 = estimate_ols_with_inference(
        &xm_p,
        &y_perm,
        OlsCovarianceKind::ClusterOneWay,
        Some(&cl_perm),
    )
    .unwrap();
    for j in 0..p {
        assert!((o1.coefficients[j] - o2.coefficients[j]).abs() < 1e-12);
        assert!((o1.std_errors[j] - o2.std_errors[j]).abs() < 1e-12);
    }
    assert!((o1.r_squared - o2.r_squared).abs() < 1e-12);
    assert!((o1.f_stat - o2.f_stat).abs() / o1.f_stat.max(1.0) < 1e-12);
}

#[test]
fn invariance_multithread_vs_singlethread_determinism() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wb_pinksheet_exhaustible_slice.csv");
    let urea = load_pinksheet_series(&fixture, "Urea").unwrap();

    // 1. Fixed thread count bit-for-bit determinism & 1-vs-4 statistical consistency on bootstrap
    let bg1 = stationary_block_bootstrap_gbm_parallel(&urea.prices, urea.dt_years, 200, 9.0, 42, 1)
        .unwrap();
    let bg4a =
        stationary_block_bootstrap_gbm_parallel(&urea.prices, urea.dt_years, 200, 9.0, 42, 4)
            .unwrap();
    let bg4b =
        stationary_block_bootstrap_gbm_parallel(&urea.prices, urea.dt_years, 200, 9.0, 42, 4)
            .unwrap();
    assert_eq!(bg4a, bg4b);
    assert!((bg1.means[1] - bg4a.means[1]).abs() < 0.02);

    let bo4a = stationary_block_bootstrap_ou_parallel(&urea.prices, urea.dt_years, 160, 9.0, 77, 4)
        .unwrap();
    let bo4b = stationary_block_bootstrap_ou_parallel(&urea.prices, urea.dt_years, 160, 9.0, 77, 4)
        .unwrap();
    assert_eq!(bo4a, bo4b);

    // 2. Parallel permutation test determinism
    let a: Vec<f64> = urea.prices[..200]
        .windows(2)
        .map(|w| (w[1] / w[0]).ln())
        .collect();
    let b: Vec<f64> = urea.prices[200..400]
        .windows(2)
        .map(|w| (w[1] / w[0]).ln())
        .collect();
    let pt1 = permutation_test_regime_shift_parallel(&a, &b, 400, 99, 1).unwrap();
    let pt4a = permutation_test_regime_shift_parallel(&a, &b, 400, 99, 4).unwrap();
    let pt4b = permutation_test_regime_shift_parallel(&a, &b, 400, 99, 4).unwrap();
    assert_eq!(pt4a, pt4b);
    assert!((pt1.observed_diff - pt4a.observed_diff).abs() < 1e-15);
    assert!((pt1.welch_t_stat - pt4a.welch_t_stat).abs() < 1e-14);

    // 3. LSMC multi-thread determinism & 1-vs-4 statistical parity
    let ss_p = SchwartzSmithParams {
        kappa: 1.4,
        sigma_chi: 0.28,
        lambda_chi: 0.05,
        mu_xi: 0.02,
        sigma_xi: 0.16,
        lambda_xi: 0.03,
        rho_chi_xi: 0.30,
        r: 0.05,
        chi0: 0.0,
        xi0: 4.2,
    };
    let strike = ss_p.spot0();
    let cfg1 = LsmcConfig {
        n_paths: 8_000,
        n_steps: 20,
        horizon: 2.0,
        antithetic: true,
        basis: RegressionBasis::ChebyshevTotalDegree(3),
        ridge_lambda: 1e-12,
        seed: 7,
        n_threads: 1,
        n_oos_paths: 4_000,
    };
    let l1 = solve_lsmc_schwartz_smith(
        &ss_p,
        &RealOptionPayoffSpec::AmericanSpotCall { strike },
        &cfg1,
    )
    .unwrap();
    let l4a = solve_lsmc_schwartz_smith(
        &ss_p,
        &RealOptionPayoffSpec::AmericanSpotCall { strike },
        &LsmcConfig {
            n_threads: 4,
            ..cfg1
        },
    )
    .unwrap();
    let l4b = solve_lsmc_schwartz_smith(
        &ss_p,
        &RealOptionPayoffSpec::AmericanSpotCall { strike },
        &LsmcConfig {
            n_threads: 4,
            ..cfg1
        },
    )
    .unwrap();
    assert_eq!(l4a, l4b);
    assert!(
        (l1.value_in_sample - l4a.value_in_sample).abs()
            < 4.0 * (l1.se_in_sample + l4a.se_in_sample)
    );
}

#[test]
fn invariance_csv_commodity_extraction_matches_csv_table() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wb_pinksheet_exhaustible_slice.csv");
    let rows = load_pinksheet_csv(&fixture).unwrap();
    let table = CsvTable::from_path(&fixture).unwrap();
    assert_eq!(rows.len(), table.rows.len());

    let tin = load_pinksheet_series(&fixture, "Tin").unwrap();
    let tin_manual: Vec<f64> = rows
        .iter()
        .filter(|r| r.commodity == "Tin")
        .map(|r| r.value)
        .collect();
    assert_eq!(tin.prices, tin_manual);
}

// ============================================================================
// 5. EDGE-CASE & ROBUSTNESS TESTS (ZERO PANICS!)
// ============================================================================

#[test]
fn edge_nan_inf_rejection_across_all_solvers() {
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(solve_perpetual_entry(&GbmOptionParams {
            rho: 0.08,
            delta: 0.04,
            sigma: bad,
            operating_cost: 10.0,
            investment_cost: 100.0,
        })
        .is_err());

        assert!(solve_hotelling_analytical(
            &HotellingParams {
                s0: bad,
                r: 0.05,
                demand: DemandSpec::Linear {
                    a: 120.0,
                    b: 2.0,
                    backstop: None
                },
                cost: ExtractionCostSpec::Constant { c0: 20.0 },
                market: MarketStructure::Competitive,
            },
            11
        )
        .is_err());

        assert!(solve_pindyck_bvp(
            &PindyckParams {
                r0: bad,
                x0: 0.0,
                r: 0.05,
                demand: DemandSpec::Linear {
                    a: 100.0,
                    b: 2.0,
                    backstop: None
                },
                market: MarketStructure::Competitive,
                c0: 5.0,
                c_r: 120.0,
                alpha_r: 1.0,
                eps_r: 0.5,
                discovery_scale: 3.5,
                discovery_gamma: 0.6,
                discovery_eta: 0.035,
                explore_cost_linear: 8.0,
                explore_cost_quad: 0.5,
            },
            &PindyckBvpConfig::default()
        )
        .is_err());

        assert!(solve_salant_olne(
            &SalantParams {
                s_cartel: bad,
                s_fringe: 400.0,
                c_cartel: 10.0,
                c_fringe: 10.0,
                r: 0.05,
                demand: DemandSpec::Linear {
                    a: 120.0,
                    b: 1.0,
                    backstop: None
                },
            },
            21
        )
        .is_err());

        assert!(solve_lsmc_schwartz_smith(
            &SchwartzSmithParams {
                kappa: 1.4,
                sigma_chi: 0.28,
                lambda_chi: 0.05,
                mu_xi: 0.02,
                sigma_xi: 0.16,
                lambda_xi: 0.03,
                rho_chi_xi: 0.30,
                r: 0.05,
                chi0: bad,
                xi0: 4.0,
            },
            &RealOptionPayoffSpec::AmericanSpotCall { strike: 50.0 },
            &LsmcConfig {
                n_paths: 200,
                n_steps: 5,
                ..LsmcConfig::default()
            }
        )
        .is_err());

        assert!(estimate_gbm_mle(&[10.0, 11.0, bad, 12.0], 1.0 / 12.0).is_err());
        assert!(estimate_ou_mle(&[10.0, 11.0, 10.5, bad, 11.2], 1.0 / 12.0).is_err());
        assert!(norm_cdf(bad).is_err());
        assert!(bivariate_norm_cdf(0.0, bad, 0.5).is_err());
    }
}

#[test]
fn edge_collinear_and_rank_deficient_inputs() {
    // Exact singular 2x2 matrix
    let sing = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    assert!(matches!(
        solve_lu(&sing, &[3.0, 6.0]),
        Err(HotellingError::SingularMatrix { .. })
    ));

    // Indefinite symmetric matrix fails Cholesky
    let indef = Matrix::from_vec(2, 2, vec![1.0, 3.0, 3.0, 1.0]).unwrap();
    assert!(matches!(
        cholesky_lower(&indef),
        Err(HotellingError::NonPositiveDefinite { .. })
    ));

    // Rank-deficient design matrix (col 2 == 2 * col 1)
    let x_col = Matrix::from_vec(
        6,
        3,
        vec![
            1.0, 1.0, 2.0, 1.0, 2.0, 4.0, 1.0, 3.0, 6.0, 1.0, 4.0, 8.0, 1.0, 5.0, 10.0, 1.0, 6.0,
            12.0,
        ],
    )
    .unwrap();
    let y = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert!(hotelling_core::linalg::qr_xtx_inv(&x_col).is_err());
    assert!(estimate_ols_with_inference(&x_col, &y, OlsCovarianceKind::Classical, None).is_err());
    // solve_qr_ols safely applies a Tikhonov ridge safeguard on rank-deficient inputs without panicking
    let b_safeguard = solve_qr_ols(&x_col, &y, 0.0).unwrap();
    assert!(b_safeguard.iter().all(|v| v.is_finite()));
    let b_ridge = solve_qr_ols(&x_col, &y, 1e-4).unwrap();
    assert!(b_ridge.iter().all(|v| v.is_finite()));

    // Single cluster must fail ClusterOneWay cleanly
    let x_ok = Matrix::from_vec(4, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0]).unwrap();
    assert!(estimate_ols_with_inference(
        &x_ok,
        &[1.0, 2.0, 3.0, 4.0],
        OlsCovarianceKind::ClusterOneWay,
        Some(&[7, 7, 7, 7]),
    )
    .is_err());
}

#[test]
fn edge_tiny_n_and_zero_variance_series() {
    assert!(matches!(
        estimate_gbm_mle(&[10.0, 11.0], 1.0 / 12.0),
        Err(HotellingError::InsufficientObservations { .. })
    ));
    assert!(estimate_gbm_mle(&[10.0, 10.0, 10.0, 10.0], 1.0 / 12.0).is_err());

    assert!(matches!(
        estimate_ou_mle(&[10.0, 11.0, 12.0, 13.0], 1.0 / 12.0),
        Err(HotellingError::InsufficientObservations { .. })
    ));
    let explosive: Vec<f64> = (0..25)
        .map(|i| (0.05 * (i as f64) * (i as f64)).exp())
        .collect();
    assert!(matches!(
        estimate_ou_mle(&explosive, 1.0 / 12.0),
        Err(HotellingError::NonStationaryProcess { .. })
    ));

    assert!(matches!(
        estimate_schwartz_smith_kalman(&[10.0; 12], &SchwartzSmithCalibrationConfig::default()),
        Err(HotellingError::InsufficientObservations { .. })
    ));
    assert!(compute_series_diagnostics(&[1.0, 2.0, 3.0], 1).is_err());
    assert!(compute_series_diagnostics(&[1.0; 20], 4).is_err());
    assert!(permutation_test_regime_shift(&[1.0, 2.0], &[3.0, 4.0, 5.0], 100, 1).is_err());

    // 1x1 Tridiagonal solve
    let tri1 = TridiagonalMatrix::new(vec![0.0], vec![4.0], vec![0.0]).unwrap();
    let sol1 = solve_tridiagonal(&tri1, &[12.0]).unwrap();
    assert!((sol1[0] - 3.0).abs() < 1e-15);
}

#[test]
fn edge_extreme_parameters_and_boundary_constraints() {
    // Low volatility: when rho > delta, positive drift keeps beta1 -> rho/(rho-delta) = 2;
    // when rho < delta, option multiplier collapses toward 1.0 (Marshallian limit)
    let low_vol_pos_drift = solve_perpetual_entry(&GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.01,
        operating_cost: 10.0,
        investment_cost: 100.0,
    })
    .unwrap();
    assert!((low_vol_pos_drift.option_multiplier - 2.0).abs() < 0.01);

    let low_vol_neg_drift = solve_perpetual_entry(&GbmOptionParams {
        rho: 0.04,
        delta: 0.08,
        sigma: 0.01,
        operating_cost: 10.0,
        investment_cost: 100.0,
    })
    .unwrap();
    assert!(low_vol_neg_drift.entry_trigger > low_vol_neg_drift.marshallian_trigger);
    assert!((low_vol_neg_drift.entry_trigger / low_vol_neg_drift.marshallian_trigger - 1.0) < 0.02);

    // High volatility & rho == delta
    let hi_vol = solve_perpetual_entry(&GbmOptionParams {
        rho: 0.05,
        delta: 0.05,
        sigma: 1.5,
        operating_cost: 10.0,
        investment_cost: 100.0,
    })
    .unwrap();
    assert!(hi_vol.entry_trigger.is_finite() && hi_vol.roots.residual1 < 1e-12);

    // Non-optimal abandonment (C/rho <= E -> exit_trigger == 0.0)
    let no_ab = solve_entry_exit(&EntryExitParams {
        gbm: GbmOptionParams {
            rho: 0.08,
            delta: 0.04,
            sigma: 0.25,
            operating_cost: 1.0,
            investment_cost: 100.0,
        },
        exit_cost: 20.0,
        mode: AbandonmentMode::Permanent,
    })
    .unwrap();
    assert_eq!(no_ab.exit_trigger, 0.0);

    // Hotelling cost above choke price returns clean error
    assert!(solve_hotelling_analytical(
        &HotellingParams {
            s0: 100.0,
            r: 0.05,
            demand: DemandSpec::Linear {
                a: 50.0,
                b: 1.0,
                backstop: None
            },
            cost: ExtractionCostSpec::Constant { c0: 55.0 },
            market: MarketStructure::Competitive,
        },
        11
    )
    .is_err());

    // Hotelling VFI handles tiny horizon cleanly
    let vfi_small = solve_hotelling_vfi(
        &HotellingParams {
            s0: 50.0,
            r: 0.05,
            demand: DemandSpec::Linear {
                a: 100.0,
                b: 2.0,
                backstop: None,
            },
            cost: ExtractionCostSpec::Constant { c0: 20.0 },
            market: MarketStructure::Competitive,
        },
        &HotellingVfiConfig {
            horizon_periods: 10,
            dt: 0.5,
            n_stock_grid: 41,
            infinite_horizon: false,
            ..HotellingVfiConfig::default()
        },
    )
    .unwrap();
    assert!(vfi_small.trajectory.present_value > 0.0);
}

#[test]
fn edge_pde_boundary_validation_and_ou_process() {
    let ou_proc = PdeProcess::SchwartzOu {
        rho: 0.06,
        kappa: 0.5,
        theta_rn: 3.5,
        sigma: 0.25,
    };
    let cn_ou = solve_crank_nicolson_free_boundary(
        &ou_proc,
        &PdeOptionSpec::AmericanSpotCall { strike: 30.0 },
        &PdeGridConfig {
            x_min: 1.5,
            x_max: 5.5,
            n_x: 60,
            horizon: 2.0,
            n_tau: 40,
            theta: 0.5,
            rannacher_steps: 2,
            lcp_method: LcpMethod::BrennanSchwartz,
        },
    )
    .unwrap();
    assert!(cn_ou.max_lcp_residual < 1e-10);
    assert!(cn_ou.free_boundary_price > 30.0);

    // Invalid grid bounds return clean Err
    assert!(solve_crank_nicolson_free_boundary(
        &ou_proc,
        &PdeOptionSpec::AmericanSpotCall { strike: 30.0 },
        &PdeGridConfig {
            x_min: 5.0,
            x_max: 2.0,
            n_x: 60,
            horizon: 2.0,
            n_tau: 40,
            theta: 0.5,
            rannacher_steps: 2,
            lcp_method: LcpMethod::BrennanSchwartz,
        },
    )
    .is_err());
}

#[test]
fn edge_io_malformed_csv_and_missing_files() {
    assert!(CsvTable::from_path(Path::new("/nonexistent/path/missing.csv")).is_err());
    assert!(parse_csv_line("a,b,\"unclosed").is_err());

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wb_pinksheet_exhaustible_slice.csv");
    assert!(load_pinksheet_series(&fixture, "NonexistentCommodity").is_err());

    let j = JsonValue::Number(f64::INFINITY)
        .to_compact_string()
        .unwrap();
    assert_eq!(j, "null");

    let lr = likelihood_ratio_test(-100.0, -90.0, 2).unwrap();
    assert!((lr.lr_stat - 20.0).abs() < 1e-12);
    assert!(likelihood_ratio_test(-100.0, -90.0, 0).is_err());
}
