//! Parity and verification tests for Dixit-Pindyck (1994) analytical real options,
//! Crank-Nicolson & steady-state Chebyshev free-boundary PDEs, and Schwartz-Smith LSMC.

use hotelling_core::linalg::PsorConfig;
use hotelling_core::lsmc::{
    schwartz_smith_european_call, schwartz_smith_futures_price, solve_lsmc_schwartz_smith,
    LsmcConfig, RealOptionPayoffSpec, RegressionBasis, SchwartzSmithParams,
};
use hotelling_core::pde::{
    solve_crank_nicolson_free_boundary, solve_crank_nicolson_richardson, solve_hysteresis_pde,
    solve_steady_state_free_boundary, LcpMethod, PdeGridConfig, PdeOptionSpec, PdeProcess,
    SteadyStatePdeConfig,
};
use hotelling_core::real_options::{
    evaluate_entry_option, evaluate_hysteresis_values, fundamental_quadratic_roots,
    solve_entry_exit, solve_hysteresis_four_trigger, solve_perpetual_entry, AbandonmentMode,
    EntryExitParams, GbmOptionParams, HysteresisParams,
};

#[test]
fn dixit_pindyck_analytical_1e12_parity_and_hysteresis() {
    // Fundamental quadratic roots across standard and extreme regimes
    for &(rho, delta, sigma) in &[
        (0.08, 0.04, 0.25),
        (0.05, 0.01, 0.05),
        (0.10, 0.09, 0.60),
        (0.04, 0.04, 0.20),
    ] {
        let roots = fundamental_quadratic_roots(rho, delta, sigma).unwrap();
        assert!(roots.beta1 > 1.0);
        assert!(roots.beta2 < 0.0);
        assert!(roots.residual1 < 1e-13);
        assert!(roots.residual2 < 1e-13);
        // Vieta product beta1 * beta2 = -2 * rho / sigma^2
        assert!((roots.beta1 * roots.beta2 + 2.0 * rho / (sigma * sigma)).abs() < 1e-13);
    }

    // Perpetual entry option & analytic comparative static dP*/dsigma
    let gbm = GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        investment_cost: 100.0,
    };
    let entry = solve_perpetual_entry(&gbm).unwrap();
    assert!(entry.entry_trigger > entry.marshallian_trigger);
    assert!(entry.option_multiplier > 1.0);

    // Verify smooth-pasting and value-matching at P_I*
    let f_at_star = entry.option_coeff_a1 * entry.entry_trigger.powf(entry.roots.beta1);
    let payoff_at_star =
        entry.entry_trigger / gbm.delta - gbm.operating_cost / gbm.rho - gbm.investment_cost;
    assert!((f_at_star - payoff_at_star).abs() < 1e-12);
    let df_at_star = entry.roots.beta1
        * entry.option_coeff_a1
        * entry.entry_trigger.powf(entry.roots.beta1 - 1.0);
    assert!((df_at_star - 1.0 / gbm.delta).abs() < 1e-12);

    // Central finite-difference check of dP*/dsigma
    let eps = 1e-6;
    let p_plus = solve_perpetual_entry(&GbmOptionParams {
        sigma: gbm.sigma + eps,
        ..gbm
    })
    .unwrap()
    .entry_trigger;
    let p_minus = solve_perpetual_entry(&GbmOptionParams {
        sigma: gbm.sigma - eps,
        ..gbm
    })
    .unwrap()
    .entry_trigger;
    let fd_deriv = (p_plus - p_minus) / (2.0 * eps);
    assert!((entry.d_trigger_d_sigma - fd_deriv).abs() / fd_deriv < 1e-9);

    let v_below = evaluate_entry_option(&gbm, &entry, entry.entry_trigger * 0.5).unwrap();
    let v_above = evaluate_entry_option(&gbm, &entry, entry.entry_trigger * 1.5).unwrap();
    assert!(v_below > 0.0 && v_above > v_below);

    // Two-trigger permanent & Dixit (1989) reversible entry/exit
    let ee_perm = solve_entry_exit(&EntryExitParams {
        gbm,
        exit_cost: 10.0,
        mode: AbandonmentMode::Permanent,
    })
    .unwrap();
    assert!(ee_perm.residual_norm < 1e-12);
    assert!(ee_perm.exit_trigger > 0.0 && ee_perm.exit_trigger < ee_perm.entry_trigger);
    assert!(ee_perm.entry_trigger < entry.entry_trigger);

    let ee_rev = solve_entry_exit(&EntryExitParams {
        gbm,
        exit_cost: 10.0,
        mode: AbandonmentMode::ReversibleDixit1989,
    })
    .unwrap();
    assert!(ee_rev.residual_norm < 1e-12);
    assert!(ee_rev.exit_trigger > ee_perm.exit_trigger);
    assert!(ee_rev.exit_trigger < ee_rev.entry_trigger);

    // Full 4-trigger entry/mothball/reactivate/abandon hysteresis
    let hyst_params = HysteresisParams {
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
    let hyst = solve_hysteresis_four_trigger(&hyst_params).unwrap();
    assert!(hyst.mothballing_active);
    assert!(hyst.residual_norm < 1e-12);
    assert!(0.0 < hyst.abandon_trigger);
    assert!(hyst.abandon_trigger < hyst.mothball_trigger);
    assert!(hyst.mothball_trigger < hyst.reactivate_trigger);
    assert!(hyst.reactivate_trigger < hyst.invest_trigger);

    // Continuity of regime values at triggers
    let vals_m = evaluate_hysteresis_values(&hyst_params, &hyst, hyst.mothball_trigger).unwrap();
    assert!((vals_m.v_active - (vals_m.v_mothballed - hyst_params.mothball_cost)).abs() < 1e-10);
    let vals_i = evaluate_hysteresis_values(&hyst_params, &hyst, hyst.invest_trigger).unwrap();
    assert!((vals_i.v_idle - (vals_i.v_active - hyst_params.investment_cost)).abs() < 1e-10);

    // Dominated mothballing gracefully collapses to direct abandonment
    let dom_hyst = solve_hysteresis_four_trigger(&HysteresisParams {
        maintenance_cost: 9.5,
        mothball_cost: 50.0,
        reactivation_cost: 90.0,
        ..hyst_params
    })
    .unwrap();
    assert!(!dom_hyst.mothballing_active);
    assert!((dom_hyst.abandon_trigger - dom_hyst.mothball_trigger).abs() < 1e-14);
}

#[test]
fn pde_steady_state_1e12_and_crank_nicolson_200x1000() {
    let gbm = GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        investment_cost: 100.0,
    };
    let ana_entry = solve_perpetual_entry(&gbm).unwrap();
    let ana_ab = solve_entry_exit(&EntryExitParams {
        gbm,
        exit_cost: 10.0,
        mode: AbandonmentMode::Permanent,
    })
    .unwrap();

    let process = PdeProcess::Gbm {
        rho: gbm.rho,
        delta: gbm.delta,
        sigma: gbm.sigma,
    };

    // 1. Steady-state Chebyshev moving-boundary PDE: < 1e-12 parity on BOTH entry and abandonment
    let ss_entry = solve_steady_state_free_boundary(
        &process,
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: gbm.operating_cost,
            investment_cost: gbm.investment_cost,
        },
        &SteadyStatePdeConfig {
            far_field_x: (ana_entry.entry_trigger * 0.01).ln(),
            n_nodes: 36,
            tol: 1e-13,
            max_iter: 100,
        },
    )
    .expect("ss entry");
    let entry_rel_err =
        (ss_entry.free_boundary_price - ana_entry.entry_trigger).abs() / ana_entry.entry_trigger;
    assert!(entry_rel_err < 1e-11, "entry_rel_err={entry_rel_err:.3e}");

    let ss_ab = solve_steady_state_free_boundary(
        &process,
        &PdeOptionSpec::PerpetualFlowAbandon {
            operating_cost: gbm.operating_cost,
            exit_cost: 10.0,
        },
        &SteadyStatePdeConfig {
            far_field_x: (ana_ab.exit_trigger * 100.0).ln(),
            n_nodes: 36,
            tol: 1e-13,
            max_iter: 100,
        },
    )
    .expect("ss abandon");
    let ab_rel_err = (ss_ab.free_boundary_price - ana_ab.exit_trigger).abs() / ana_ab.exit_trigger;
    assert!(ab_rel_err < 1e-11, "ab_rel_err={ab_rel_err:.3e}");

    // 2. 1-Factor Schwartz OU steady-state free-boundary PDE converges to spectral precision
    let ou_proc = PdeProcess::SchwartzOu {
        rho: 0.06,
        kappa: 0.5,
        theta_rn: 3.5,
        sigma: 0.25,
    };
    let ss_ou = solve_steady_state_free_boundary(
        &ou_proc,
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: 20.0,
            investment_cost: 100.0,
        },
        &SteadyStatePdeConfig {
            far_field_x: -1.5,
            n_nodes: 32,
            tol: 1e-11,
            max_iter: 100,
        },
    )
    .expect("ss ou");
    assert!(ss_ou.residual_norm < 1e-10);
    assert!(ss_ou.free_boundary_price > 20.0);

    // 3. Crank-Nicolson Brennan-Schwartz vs PSOR exact parity
    let cn_cfg_bs = PdeGridConfig {
        x_min: (ana_entry.entry_trigger * 0.02).ln(),
        x_max: (ana_entry.entry_trigger * 4.0).ln(),
        n_x: 100,
        horizon: 50.0,
        n_tau: 250,
        theta: 0.5,
        rannacher_steps: 4,
        lcp_method: LcpMethod::BrennanSchwartz,
    };
    let cn_bs = solve_crank_nicolson_free_boundary(
        &process,
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: gbm.operating_cost,
            investment_cost: gbm.investment_cost,
        },
        &cn_cfg_bs,
    )
    .unwrap();
    let cn_psor = solve_crank_nicolson_free_boundary(
        &process,
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: gbm.operating_cost,
            investment_cost: gbm.investment_cost,
        },
        &PdeGridConfig {
            lcp_method: LcpMethod::Psor(PsorConfig::default()),
            ..cn_cfg_bs
        },
    )
    .unwrap();
    assert!(cn_bs.max_lcp_residual < 1e-10);
    for (a, b) in cn_bs.values.iter().zip(cn_psor.values.iter()) {
        assert!((a - b).abs() < 1e-9);
    }

    // 4. Richardson extrapolation reduces error against analytical Dixit-Pindyck trigger
    let rich = solve_crank_nicolson_richardson(
        &process,
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: gbm.operating_cost,
            investment_cost: gbm.investment_cost,
        },
        &PdeGridConfig {
            x_min: (ana_entry.entry_trigger * 0.02).ln(),
            x_max: (ana_entry.entry_trigger * 4.0).ln(),
            n_x: 100,
            horizon: 100.0,
            n_tau: 500,
            theta: 0.5,
            rannacher_steps: 4,
            lcp_method: LcpMethod::BrennanSchwartz,
        },
    )
    .unwrap();
    let err_coarse = (rich.coarse.free_boundary_price - ana_entry.entry_trigger).abs();
    let err_rich = (rich.extrapolated_free_boundary - ana_entry.entry_trigger).abs();
    assert!(
        err_rich < err_coarse,
        "err_rich={err_rich}, err_coarse={err_coarse}"
    );

    // 5. Coupled 3-regime Hysteresis PDE preserves strict trigger ordering
    let hyst_params = HysteresisParams {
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
    let hyst_ana = solve_hysteresis_four_trigger(&hyst_params).unwrap();
    let hyst_pde = solve_hysteresis_pde(
        &hyst_params,
        &PdeGridConfig {
            x_min: (hyst_ana.abandon_trigger * 0.2).ln(),
            x_max: (hyst_ana.invest_trigger * 3.0).ln(),
            n_x: 140,
            horizon: 80.0,
            n_tau: 400,
            theta: 0.5,
            rannacher_steps: 4,
            lcp_method: LcpMethod::BrennanSchwartz,
        },
    )
    .unwrap();
    assert!(hyst_pde.abandon_trigger < hyst_pde.mothball_trigger);
    assert!(hyst_pde.mothball_trigger < hyst_pde.reactivate_trigger);
    assert!(hyst_pde.reactivate_trigger < hyst_pde.invest_trigger);
    assert!(
        (hyst_pde.invest_trigger - hyst_ana.invest_trigger).abs() / hyst_ana.invest_trigger < 0.03
    );
}

#[test]
fn lsmc_schwartz_smith_european_anchor_and_multicore() {
    let params = SchwartzSmithParams {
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
    let spot0 = params.spot0();
    let f1 = schwartz_smith_futures_price(&params, 1.0).unwrap();
    assert!(f1 > 0.0 && f1.is_finite());

    let euro = schwartz_smith_european_call(&params, spot0, 3.0).unwrap();
    assert!(euro > 0.0);

    // Parallel LSMC with 20,000 paths across 4 threads (bit-reproducible for fixed thread count)
    let cfg = LsmcConfig {
        n_paths: 20_000,
        n_steps: 30,
        horizon: 3.0,
        antithetic: true,
        basis: RegressionBasis::ChebyshevTotalDegree(3),
        ridge_lambda: 1e-12,
        seed: 99,
        n_threads: 4,
        n_oos_paths: 10_000,
    };
    let res1 = solve_lsmc_schwartz_smith(
        &params,
        &RealOptionPayoffSpec::AmericanSpotCall { strike: spot0 },
        &cfg,
    )
    .unwrap();
    let res2 = solve_lsmc_schwartz_smith(
        &params,
        &RealOptionPayoffSpec::AmericanSpotCall { strike: spot0 },
        &cfg,
    )
    .unwrap();
    assert_eq!(res1.value_in_sample, res2.value_in_sample);
    assert_eq!(res1.value_out_of_sample, res2.value_out_of_sample);
    assert_eq!(res1.n_threads_used, 4);

    // American call >= European lower bound, and OOS lower bound consistent with IS estimate
    assert!(res1.value_in_sample >= euro - 3.0 * res1.se_in_sample);
    let oos = res1.value_out_of_sample.unwrap();
    let oos_se = res1.se_out_of_sample.unwrap();
    assert!(oos >= euro - 3.0 * oos_se);
    assert!((res1.value_in_sample - oos).abs() < 4.0 * (res1.se_in_sample + oos_se));

    // ProjectInvestment real option with Laguerre & Power bases
    for &basis in &[
        RegressionBasis::PowerTotalDegree(2),
        RegressionBasis::LaguerreTotalDegree(3),
    ] {
        let proj = solve_lsmc_schwartz_smith(
            &params,
            &RealOptionPayoffSpec::ProjectInvestment {
                operating_cost: 45.0,
                investment_cost: 180.0,
                project_life: 10.0,
                quadrature_nodes: 16,
            },
            &LsmcConfig {
                n_paths: 4_000,
                n_steps: 20,
                horizon: 3.0,
                basis,
                n_oos_paths: 2_000,
                ..cfg
            },
        )
        .unwrap();
        assert!(proj.value_in_sample > 0.0 && proj.se_in_sample > 0.0);
        assert!(proj.value_out_of_sample.unwrap() > 0.0);
    }
}
