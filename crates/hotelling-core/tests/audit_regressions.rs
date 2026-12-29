//! Stage 7 PhD Reviewer 2 adversarial regression tests verifying every
//! numerical stability, safety, and econometric fix in `hotelling-core`.

use hotelling_core::calibration::{
    estimate_schwartz_smith_kalman, permutation_test_regime_shift_parallel,
    SchwartzSmithCalibrationConfig,
};
use hotelling_core::error::HotellingError;
use hotelling_core::hotelling::{
    solve_hotelling_analytical, solve_hotelling_bvp, DemandSpec, ExtractionCostSpec,
    HotellingParams, MarketStructure,
};
use hotelling_core::linalg::{
    bfgs_minimize, cholesky_lower, jacobi_eigen_symmetric, newton_system, qr_xtx_inv,
    rk45_integrate_to, rk4_integrate, solve_banded_lu, solve_brennan_schwartz,
    solve_lp_revised_simplex, solve_qr_ols, solve_tridiagonal, solve_tridiagonal_psor,
    ExerciseRegionSide, Matrix, NewtonConfig, OptimizerConfig, PsorConfig, TridiagonalMatrix,
};
use hotelling_core::lsmc::{
    solve_lsmc_schwartz_smith, LsmcConfig, RealOptionPayoffSpec, SchwartzSmithParams,
};
use hotelling_core::numerics::{bivariate_norm_cdf, chi2_cdf, student_t_cdf, PchipSpline};
use hotelling_core::pde::{
    solve_hysteresis_pde, solve_steady_state_free_boundary, PdeGridConfig, PdeOptionSpec,
    PdeProcess, SteadyStatePdeConfig,
};
use hotelling_core::real_options::{
    evaluate_hysteresis_values, fundamental_quadratic_roots, solve_entry_exit,
    solve_hysteresis_four_trigger, solve_perpetual_entry, AbandonmentMode, EntryExitParams,
    GbmOptionParams, HysteresisParams,
};
use hotelling_core::rng::Xoshiro256StarStar;
use hotelling_core::salant::{solve_salant_olne, SalantParams, SalantPhase};

#[test]
fn linalg_nan_rejection_and_scale_invariance() {
    // 1. Matrix::norm_inf must propagate NaN instead of silently returning 0.0
    let m_nan = Matrix::from_vec(2, 2, vec![1.0, f64::NAN, 2.0, 3.0]).expect("matrix");
    assert!(m_nan.norm_inf().is_nan());

    // 2. newton_system must reject NaN initial residuals instead of falsely converging
    let err = newton_system(
        &[1.0, 2.0],
        |_| Ok(vec![f64::NAN, 0.0]),
        |_| Ok(Matrix::identity(2)),
        &NewtonConfig::default(),
    );
    assert!(matches!(err, Err(HotellingError::DomainError { .. })));

    // 3. solve_qr_ols must reject NaN in X or y
    let x_ok = Matrix::from_vec(3, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0]).expect("x");
    assert!(matches!(
        solve_qr_ols(&x_ok, &[1.0, f64::NAN, 3.0], 0.0),
        Err(HotellingError::InvalidParameter { .. })
    ));
    let x_nan = Matrix::from_vec(3, 2, vec![1.0, f64::NAN, 1.0, 1.0, 1.0, 2.0]).expect("x_nan");
    assert!(matches!(
        solve_qr_ols(&x_nan, &[1.0, 2.0, 3.0], 0.0),
        Err(HotellingError::InvalidParameter { .. })
    ));

    // 4. solve_lp_revised_simplex must reject NaN in A_ub
    let a_nan = Matrix::from_vec(2, 2, vec![1.0, f64::NAN, 0.0, 1.0]).expect("a_nan");
    assert!(matches!(
        solve_lp_revised_simplex(&[1.0, 1.0], &a_nan, &[2.0, 2.0], 50),
        Err(HotellingError::InvalidParameter { .. })
    ));

    // 5. Scale invariance for tiny well-conditioned matrices (entries O(1e-16))
    let scale = 1e-16_f64;
    let x_tiny =
        Matrix::from_vec(3, 2, vec![scale, 0.0, scale, scale, scale, 2.0 * scale]).expect("x_tiny");
    let xtx_inv = qr_xtx_inv(&x_tiny).expect("tiny well-conditioned QR inverse");
    let xtx_ref = qr_xtx_inv(&x_ok).expect("unit QR inverse");
    for i in 0..2 {
        for j in 0..2 {
            let got = xtx_inv.get(i, j).expect("get") * (scale * scale);
            let want = xtx_ref.get(i, j).expect("ref");
            assert!(
                (got - want).abs() < 1e-11,
                "qr_xtx_inv scale mismatch at ({i},{j}): {got} vs {want}"
            );
        }
    }

    // Banded LU scale invariance (diagonal matrix = scale * I)
    let band_tiny = vec![0.0, scale, 0.0, 0.0, scale, 0.0, 0.0, scale, 0.0];
    let rhs_tiny = vec![scale, 2.0 * scale, 3.0 * scale];
    let sol_band = solve_banded_lu(3, 1, 1, &band_tiny, &rhs_tiny).expect("tiny banded LU");
    assert!((sol_band[0] - 1.0).abs() < 1e-12);
    assert!((sol_band[1] - 2.0).abs() < 1e-12);
    assert!((sol_band[2] - 3.0).abs() < 1e-12);

    // Tridiagonal scale invariance and NaN rejection
    let tri_tiny = TridiagonalMatrix::new(
        vec![0.0, -0.25 * scale, -0.25 * scale],
        vec![scale, scale, scale],
        vec![-0.25 * scale, -0.25 * scale, 0.0],
    )
    .expect("tri_tiny");
    let sol_tri = solve_tridiagonal(&tri_tiny, &rhs_tiny).expect("tiny tridiagonal");
    assert!(sol_tri.iter().all(|v| v.is_finite()));
    assert!(matches!(
        solve_tridiagonal(&tri_tiny, &[scale, f64::NAN, scale]),
        Err(HotellingError::InvalidParameter { .. })
    ));

    // 6. BFGS convergence on Rosenbrock with steepest-descent reset safety
    let res = bfgs_minimize(
        &[-1.2, 1.0],
        |x| Ok((1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)),
        &OptimizerConfig {
            tol: 1e-8,
            max_iter: 400,
            grad_eps: 1e-6,
        },
    )
    .expect("bfgs rosenbrock");
    assert!((res.x[0] - 1.0).abs() < 1e-5);
    assert!((res.x[1] - 1.0).abs() < 1e-5);
}

#[test]
fn numerics_pchip_nan_and_large_dof_distributions() {
    // PCHIP rejects NaN/Inf in x and y
    assert!(PchipSpline::new(vec![0.0, f64::NAN, 2.0], vec![0.0, 1.0, 2.0]).is_err());
    assert!(PchipSpline::new(vec![0.0, 1.0, 2.0], vec![0.0, f64::INFINITY, 2.0]).is_err());
    let mut sp = PchipSpline::new(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 0.0, 1.0, 2.0]).expect("sp");
    assert!(sp.update_values(&[0.0, f64::NAN, 1.0, 2.0]).is_err());

    // Exact 3-way sign on flat endpoint segment (y = [0, 0, 1, 2] => d[0] == 0.0)
    assert_eq!(sp.nodal_derivatives()[0], 0.0);

    // Large-DOF chi2 and Student-t CDF converge cleanly (> 50,000 DOF)
    let p_chi2 = chi2_cdf(60_000.0, 60_000.0).expect("large df chi2");
    assert!((p_chi2 - 0.5).abs() < 5e-3, "chi2(60000, 60000)={p_chi2}");
    let p_t = student_t_cdf(1.959_963_984_540_054, 100_000.0).expect("large df t");
    assert!((p_t - 0.975).abs() < 1e-5, "t_cdf(1.96, 1e5)={p_t}");
}

#[test]
fn real_options_hysteresis_global_dominance_and_arbitrage_guard() {
    // 1. Arbitrage guard: I + E_A <= 0 must be rejected
    let arb = HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        maintenance_cost: 3.0,
        investment_cost: 100.0,
        mothball_cost: 5.0,
        reactivation_cost: 25.0,
        abandonment_cost: -100.0,
    };
    assert!(matches!(
        solve_hysteresis_four_trigger(&arb),
        Err(HotellingError::InvalidParameter { .. })
    ));

    // 2. High mothballing cost with M = 0 (so P_A = 0): direct abandonment strictly dominates!
    let dom_zero_m = HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        maintenance_cost: 0.0,
        investment_cost: 100.0,
        mothball_cost: 110.0,
        reactivation_cost: 10.0,
        abandonment_cost: 5.0,
    };
    let res_dom0 = solve_hysteresis_four_trigger(&dom_zero_m).expect("dominated zero-M fallback");
    assert!(
        !res_dom0.mothballing_active,
        "high E_M with M=0 must fall back to direct abandonment"
    );
    let direct = solve_entry_exit(&EntryExitParams {
        gbm: GbmOptionParams {
            rho: dom_zero_m.rho,
            delta: dom_zero_m.delta,
            sigma: dom_zero_m.sigma,
            operating_cost: dom_zero_m.operating_cost,
            investment_cost: dom_zero_m.investment_cost,
        },
        exit_cost: dom_zero_m.abandonment_cost,
        mode: AbandonmentMode::Permanent,
    })
    .expect("direct permanent exit");
    assert!((res_dom0.abandon_trigger - direct.exit_trigger).abs() < 1e-12);
    assert!((res_dom0.invest_trigger - direct.entry_trigger).abs() < 1e-12);
    assert!((res_dom0.coeff_b2 - direct.coeff_b2).abs() < 1e-12);

    // 3. Benchmark parameters keep mothballing strictly active with V_1(P_M*) > -E_A and B_2 > B_2^direct
    let bench = HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        maintenance_cost: 3.0,
        investment_cost: 100.0,
        mothball_cost: 5.0,
        reactivation_cost: 25.0,
        abandonment_cost: 10.0,
    };
    let res_bench = solve_hysteresis_four_trigger(&bench).expect("bench hysteresis");
    assert!(res_bench.mothballing_active);
    let roots = fundamental_quadratic_roots(bench.rho, bench.delta, bench.sigma).expect("roots");
    let p_a_dir = (roots.beta2 / (roots.beta2 - 1.0))
        * bench.delta
        * (bench.operating_cost / bench.rho - bench.abandonment_cost);
    let b2_dir = -p_a_dir.powf(1.0 - roots.beta2) / (roots.beta2 * bench.delta);
    assert!(res_bench.coeff_b2 > b2_dir);
    let vals_pm =
        evaluate_hysteresis_values(&bench, &res_bench, res_bench.mothball_trigger).expect("vals");
    assert!(vals_pm.v_active > -bench.abandonment_cost);
}

#[test]
fn pde_steady_state_nonconvergence_returns_err() {
    let dp = solve_perpetual_entry(&GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        investment_cost: 100.0,
    })
    .expect("dp");
    let err = solve_steady_state_free_boundary(
        &PdeProcess::Gbm {
            rho: 0.08,
            delta: 0.04,
            sigma: 0.25,
        },
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: 10.0,
            investment_cost: 100.0,
        },
        &SteadyStatePdeConfig {
            far_field_x: (dp.entry_trigger * 0.01).ln(),
            n_nodes: 24,
            tol: 1e-15,
            max_iter: 1,
        },
    );
    assert!(matches!(
        err,
        Err(HotellingError::ConvergenceFailure { .. })
    ));
}

#[test]
fn hotelling_convex_flow_clipping_and_stock_backstop_bvp() {
    // ConvexFlow period_cost must clip extraction rate to q_eff = ds / dt when q * dt > s
    let cost = ExtractionCostSpec::ConvexFlow { c0: 10.0, c1: 2.0 };
    let got = cost.period_cost(100.0, 50.0, 1.0, 0.5);
    // ds = min(50*0.5, 1.0) = 1.0 => q_eff = 2.0 => (10*2 + 0.5*2*4) * 0.5 = 12.0
    assert!((got - 12.0).abs() < 1e-14, "expected 12.0, got {got}");

    // Stock-dependent cost with binding backstop price
    let params = HotellingParams {
        s0: 80.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: Some(75.0),
        },
        cost: ExtractionCostSpec::StockInversePower {
            c0: 10.0,
            c_s: 200.0,
            alpha: 1.0,
            eps_s: 1.0,
        },
        market: MarketStructure::Competitive,
    };
    let traj = solve_hotelling_bvp(&params, 300, 1e-11).expect("stock+backstop bvp");
    assert!(traj.exhaustion_time > 0.0);
    assert!(traj.present_value > 0.0);
    assert!(traj.prices.iter().all(|&p| p <= 75.0 + 1e-6));
}

#[test]
fn lsmc_validates_min_oos_paths() {
    let ss = SchwartzSmithParams {
        kappa: 1.4,
        sigma_chi: 0.28,
        lambda_chi: 0.05,
        mu_xi: 0.02,
        sigma_xi: 0.16,
        lambda_xi: 0.03,
        rho_chi_xi: 0.30,
        r: 0.05,
        chi0: 0.0,
        xi0: 4.20,
    };
    let payoff = RealOptionPayoffSpec::AmericanSpotCall { strike: ss.spot0() };

    let bad_anti = LsmcConfig {
        n_paths: 200,
        n_steps: 10,
        horizon: 1.0,
        antithetic: true,
        n_oos_paths: 2,
        ..LsmcConfig::default()
    };
    assert!(matches!(
        solve_lsmc_schwartz_smith(&ss, &payoff, &bad_anti),
        Err(HotellingError::InvalidParameter { .. })
    ));

    let bad_plain = LsmcConfig {
        n_paths: 200,
        n_steps: 10,
        horizon: 1.0,
        antithetic: false,
        n_oos_paths: 1,
        ..LsmcConfig::default()
    };
    assert!(matches!(
        solve_lsmc_schwartz_smith(&ss, &payoff, &bad_plain),
        Err(HotellingError::InvalidParameter { .. })
    ));
}

#[test]
fn salant_backstop_phase0_exact_split() {
    // High-cost cartel + low-cost fringe + binding backstop => genuine Phase 0 [0, t_phase0]
    // (c_cartel - c_fringe = 35 > lam_F - lam_C at t=0, so cartel waits until t_phase0 ~ 4.283)
    let params = SalantParams {
        s_cartel: 300.0,
        s_fringe: 500.0,
        c_cartel: 45.0,
        c_fringe: 10.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 1.0,
            backstop: Some(85.0),
        },
    };
    let sol = solve_salant_olne(&params, 201).expect("salant backstop phase0");
    assert!(
        sol.residual_norm < 1e-10,
        "salant residual_norm={}",
        sol.residual_norm
    );
    assert!(
        sol.t_phase0 > 4.0 && sol.t_phase0 < sol.t_fringe_exhaustion,
        "expected 4 < t_phase0 < T_F, got t_phase0={}, T_F={}",
        sol.t_phase0,
        sol.t_fringe_exhaustion
    );
    assert_eq!(sol.phases[0], SalantPhase::FringeOnlyPhase0);
    assert_eq!(sol.q_cartel[0], 0.0);
    // Remaining stocks at t = 0 match initial stocks
    assert!((sol.s_fringe_path[0] - params.s_fringe).abs() < 1e-8);
    assert!((sol.s_cartel_path[0] - params.s_cartel).abs() < 1e-8);
}

#[test]
fn calibration_boundary_hessian_se_and_permutation_cancellation() {
    // 1. Permutation test cancellation immunity under huge constant offset (1e9 + delta)
    let offset = 1e9_f64;
    let a = vec![
        offset + 0.1,
        offset + 0.2,
        offset + 0.3,
        offset + 0.4,
        offset + 0.5,
        offset + 0.6,
    ];
    let b = vec![
        offset + 2.1,
        offset + 2.2,
        offset + 2.3,
        offset + 2.4,
        offset + 2.5,
        offset + 2.6,
    ];
    let res = permutation_test_regime_shift_parallel(&a, &b, 200, 123, 2).expect("perm");
    assert!((res.observed_diff - 2.0).abs() < 1e-6);
    assert!(res.permutation_se.is_finite() && res.permutation_se > 0.1);
    assert!(res.p_value_permutation < 0.05);

    // 2. Schwartz-Smith Kalman on a pure 1F OU series (drives sigma_xi toward 0 boundary):
    // domain-safe observed Hessian must not step into negative sigma_xi or |rho| >= 1.
    let mut rng = Xoshiro256StarStar::from_seed(777);
    let dt = 1.0_f64 / 12.0;
    let phi = (-0.8 * dt).exp();
    let sd = (0.20_f64 * 0.20 * (1.0 - phi * phi) / (2.0 * 0.8)).sqrt();
    let mut y = 4.0_f64;
    let mut prices = Vec::with_capacity(240);
    for _ in 0..240 {
        prices.push(y.exp());
        y = 4.0 * (1.0 - phi) + phi * y + sd * rng.next_standard_normal();
    }
    let est = estimate_schwartz_smith_kalman(
        &prices,
        &SchwartzSmithCalibrationConfig {
            dt_years: dt,
            fixed_obs_noise: Some(0.0),
            ..SchwartzSmithCalibrationConfig::default()
        },
    )
    .expect("ss kalman near boundary");
    assert!(est.log_likelihood.is_finite());
    assert!(est.kappa > 0.0 && est.sigma_chi > 0.0 && est.sigma_xi > 0.0);
    assert!(est.rho_chi_xi.abs() < 1.0);
    // At least the well-identified short-term parameters must have finite positive SEs
    assert!(est.se_kappa.is_finite() && est.se_kappa > 0.0);
    assert!(est.se_sigma_chi.is_finite() && est.se_sigma_chi > 0.0);
}

#[test]
fn bivariate_norm_cdf_high_correlation_boundary_layer_accuracy() {
    // High-precision SciPy multivariate_normal.cdf reference values for |rho| >= 0.925
    // in the sharp boundary-layer regime 0 < |x -/+ y| << sqrt(1 - rho^2) and extreme tails.
    let cases = [
        (1.0, 1.001, 0.926, 8.043_502_434_837_848e-1_f64),
        (-2.0, 2.001, -0.95, 6.745_872_654_180_508e-3_f64),
        (1.0, 1.001, 0.99, 8.278_204_479_985_412e-1_f64),
        (6.0, -5.999, -0.95, 6.717_966_727_010_044e-10_f64),
        (-40.0, 40.0, 0.95, 0.0_f64),
    ];
    for &(x, y, rho, expected) in &cases {
        let got = bivariate_norm_cdf(x, y, rho).expect("bivariate_norm_cdf");
        assert!(
            got.is_finite() && (0.0..=1.0).contains(&got),
            "non-finite or out-of-range result for ({x}, {y}, {rho}): {got}"
        );
        let tol = 1e-13 * (1.0 + expected.abs());
        assert!(
            (got - expected).abs() <= tol,
            "bivariate_norm_cdf({x}, {y}, {rho}): got {got:.16e}, expected {expected:.16e}, diff={:.3e}",
            (got - expected).abs()
        );
    }
}

#[test]
fn hotelling_bvp_binding_backstop_matches_analytical_to_1e_10() {
    for market in [MarketStructure::Competitive, MarketStructure::Monopoly] {
        let params = HotellingParams {
            s0: 100.0,
            r: 0.05,
            demand: DemandSpec::Linear {
                a: 120.0,
                b: 1.5,
                backstop: Some(75.0),
            },
            cost: ExtractionCostSpec::Constant { c0: 15.0 },
            market,
        };
        let ana = solve_hotelling_analytical(&params, 201).expect("analytical backstop");
        let bvp = solve_hotelling_bvp(&params, 400, 1e-12).expect("bvp backstop");

        let rel_t = (bvp.exhaustion_time - ana.exhaustion_time).abs() / ana.exhaustion_time;
        let rel_lam = (bvp.scarcity_rents[0] - ana.scarcity_rents[0]).abs() / ana.scarcity_rents[0];
        let rel_pv = (bvp.present_value - ana.present_value).abs() / ana.present_value;
        assert!(
            rel_t < 1e-10 && rel_lam < 1e-10 && rel_pv < 1e-10,
            "market={market:?}: rel_t={rel_t:.3e}, rel_lam={rel_lam:.3e}, rel_pv={rel_pv:.3e}"
        );
        // Terminal left-limit extraction equals q_b = (a - p_b) / b = 30.0
        let q_b = (120.0 - 75.0) / 1.5;
        assert!(
            (bvp.extractions[400] - q_b).abs() < 1e-10,
            "market={market:?}: terminal extraction {} != q_b {q_b}",
            bvp.extractions[400]
        );
    }
}

#[test]
fn hysteresis_dominated_mothball_eval_and_pde_low_maintenance_bc() {
    // 1. Dominated mothballing at price << abandon_trigger must NOT blow up via P^{beta2}
    let dom = HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        maintenance_cost: 0.0,
        investment_cost: 100.0,
        mothball_cost: 110.0,
        reactivation_cost: 10.0,
        abandonment_cost: 5.0,
    };
    let sol = solve_hysteresis_four_trigger(&dom).expect("dominated hysteresis");
    assert!(!sol.mothballing_active);
    let low_p = 0.01 * sol.abandon_trigger;
    let vals = evaluate_hysteresis_values(&dom, &sol, low_p).expect("eval low price");
    assert!((vals.v_active - (-dom.abandonment_cost)).abs() < 1e-12);
    assert!((vals.v_mothballed - (-dom.abandonment_cost)).abs() < 1e-12);

    // 2. Hysteresis PDE lower BC when M / rho < E_A: perpetual mothballing (-M/rho = 0)
    // strictly dominates permanent abandonment (-E_A = -10) as P -> 0+.
    let low_m = HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        maintenance_cost: 0.0,
        investment_cost: 100.0,
        mothball_cost: 2.0,
        reactivation_cost: 15.0,
        abandonment_cost: 10.0,
    };
    let pde_sol = solve_hysteresis_pde(
        &low_m,
        &PdeGridConfig {
            x_min: (0.2_f64).ln(),
            x_max: (80.0_f64).ln(),
            n_x: 60,
            n_tau: 40,
            horizon: 5.0,
            theta: 0.5,
            rannacher_steps: 4,
            ..PdeGridConfig::default()
        },
    )
    .expect("hysteresis pde low M");
    assert!(
        pde_sol.v_mothballed[0].abs() < 1e-12,
        "expected V_M(x_min) == 0.0 > -E_A, got {}",
        pde_sol.v_mothballed[0]
    );
    assert!(
        (pde_sol.v_active[0] - (-low_m.mothball_cost)).abs() < 1e-12,
        "expected V_1(x_min) == -E_M = -2.0, got {}",
        pde_sol.v_active[0]
    );
}

#[test]
fn linalg_stage7_nan_symmetry_convergence_and_rhs_guards() {
    // 1. PSOR and Brennan-Schwartz reject NaN in off-diagonals / rhs / payoff / v
    let tri_ok = TridiagonalMatrix::new(
        vec![0.0, -0.25, -0.25],
        vec![2.0, 2.0, 2.0],
        vec![-0.25, -0.25, 0.0],
    )
    .expect("tri_ok");
    let mut v_nan = vec![0.0, f64::NAN, 0.0];
    assert!(matches!(
        solve_tridiagonal_psor(
            &tri_ok,
            &[1.0, 1.0, 1.0],
            &[0.0, 0.0, 0.0],
            &mut v_nan,
            &PsorConfig::default(),
        ),
        Err(HotellingError::InvalidParameter { .. })
    ));
    assert!(matches!(
        solve_brennan_schwartz(
            &tri_ok,
            &[1.0, f64::NAN, 1.0],
            &[0.0, 0.0, 0.0],
            ExerciseRegionSide::UpperTail,
        ),
        Err(HotellingError::InvalidParameter { .. })
    ));

    // 2. jacobi_eigen_symmetric rejects NaN, asymmetric matrices, and non-convergence
    let m_nan = Matrix::from_vec(2, 2, vec![1.0, f64::NAN, f64::NAN, 1.0]).expect("m_nan");
    assert!(matches!(
        jacobi_eigen_symmetric(&m_nan, 1e-12, 50),
        Err(HotellingError::InvalidParameter { .. })
    ));
    let m_asym = Matrix::from_vec(2, 2, vec![2.0, 1.0, 0.0, 2.0]).expect("m_asym");
    assert!(matches!(
        jacobi_eigen_symmetric(&m_asym, 1e-12, 50),
        Err(HotellingError::InvalidParameter { .. })
    ));
    let m_sym =
        Matrix::from_vec(3, 3, vec![3.0, 1.0, 0.5, 1.0, 2.0, 0.7, 0.5, 0.7, 1.5]).expect("m_sym");
    assert!(matches!(
        jacobi_eigen_symmetric(&m_sym, 1e-15, 1),
        Err(HotellingError::ConvergenceFailure { .. })
    ));

    // 3. cholesky_lower rejects asymmetric matrices
    assert!(matches!(
        cholesky_lower(&m_asym),
        Err(HotellingError::InvalidParameter { .. })
    ));

    // 4. rk4_integrate and rk45_integrate_to reject mis-sized rhs output
    assert!(matches!(
        rk4_integrate(0.0, 1.0, &[1.0, 2.0], 10, |_t, _y| Ok(vec![0.0])),
        Err(HotellingError::InvalidDimension { .. })
    ));
    assert!(matches!(
        rk45_integrate_to(0.0, 1.0, &[1.0, 2.0], 1e-6, 1e-8, 100, |_t, _y| Ok(vec![
            0.0
        ])),
        Err(HotellingError::InvalidDimension { .. })
    ));
}

#[test]
fn schwartz_smith_kalman_free_obs_noise_full_6x6_hessian() {
    // Simulate a 2-factor Schwartz-Smith path with genuine measurement noise (sigma_obs = 0.04)
    let mut rng = Xoshiro256StarStar::from_seed(2026);
    let dt = 1.0_f64 / 12.0;
    let kappa = 1.2_f64;
    let mu_xi = 0.02_f64;
    let sig_c = 0.25_f64;
    let sig_x = 0.14_f64;
    let rho = 0.3_f64;
    let sig_obs = 0.04_f64;
    let e_k = (-kappa * dt).exp();
    let v_cc = sig_c * sig_c * (1.0 - (-2.0 * kappa * dt).exp()) / (2.0 * kappa);
    let v_xx = sig_x * sig_x * dt;
    let v_cx = rho * sig_c * sig_x * (1.0 - e_k) / kappa;
    let l11 = v_cc.sqrt();
    let l21 = v_cx / l11;
    let l22 = (v_xx - l21 * l21).max(0.0).sqrt();

    let mut chi = 0.0_f64;
    let mut xi = 4.1_f64;
    let mut prices = Vec::with_capacity(300);
    for _ in 0..300 {
        let eps = sig_obs * rng.next_standard_normal();
        prices.push((chi + xi + eps).exp());
        let (z1, z2) = rng.next_standard_normal_pair();
        chi = e_k * chi + l11 * z1;
        xi = xi + mu_xi * dt + l21 * z1 + l22 * z2;
    }

    let est = estimate_schwartz_smith_kalman(
        &prices,
        &SchwartzSmithCalibrationConfig {
            dt_years: dt,
            fixed_obs_noise: None,
            ..SchwartzSmithCalibrationConfig::default()
        },
    )
    .expect("free sigma_obs kalman");
    assert!(est.log_likelihood.is_finite());
    assert!(est.sigma_obs >= 0.0 && est.sigma_obs.is_finite());
    assert!(est.se_kappa.is_finite() && est.se_kappa > 0.0);
    assert!(est.se_mu_xi.is_finite() && est.se_mu_xi > 0.0);
}
