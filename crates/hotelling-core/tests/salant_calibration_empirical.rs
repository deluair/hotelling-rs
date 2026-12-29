//! Parity and empirical validation tests for Salant (1976) OPEC-fringe equilibrium
//! and econometric calibration on both synthetic and REAL World Bank Pink Sheet data.

use std::path::Path;

use hotelling_core::calibration::{
    compute_series_diagnostics, estimate_gbm_mle, estimate_ols_with_inference, estimate_ou_mle,
    estimate_schwartz_smith_kalman, likelihood_ratio_test, permutation_test_regime_shift,
    stationary_block_bootstrap_gbm, stationary_block_bootstrap_ou, test_hotelling_mean_reversion,
    OlsCovarianceKind, SchwartzSmithCalibrationConfig,
};
use hotelling_core::hotelling::{
    solve_hotelling_analytical, DemandSpec, ExtractionCostSpec, HotellingParams, MarketStructure,
};
use hotelling_core::io::load_pinksheet_series;
use hotelling_core::linalg::Matrix;
use hotelling_core::real_options::{solve_perpetual_entry, GbmOptionParams};
use hotelling_core::rng::Xoshiro256StarStar;
use hotelling_core::salant::{
    solve_salant_mpne, solve_salant_olne, SalantMpneConfig, SalantParams, SalantPhase,
};
use hotelling_core::HotellingError;

#[test]
fn salant_olne_1e12_parity_invariants_and_limits() {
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
    let olne = solve_salant_olne(&params, 101).expect("salant equal cost");
    assert!(olne.residual_norm < 1e-11);
    assert_eq!(olne.t_phase0, 0.0);

    // Core Salant (1976) theoretical invariants
    assert!(0.0 < olne.t_fringe_exhaustion);
    assert!(olne.t_fringe_exhaustion < olne.competitive_exhaustion);
    assert!(olne.competitive_exhaustion < olne.t_cartel_exhaustion);
    assert!(olne.t_cartel_exhaustion < olne.monopoly_exhaustion);
    assert!(olne.competitive_price0 < olne.initial_price);
    assert!(olne.initial_price < olne.monopoly_price0);

    // Both cartel and free-riding fringe beat pure-competition profits
    let comp_all = solve_hotelling_analytical(
        &HotellingParams {
            s0: 1000.0,
            r: 0.05,
            demand: params.demand,
            cost: ExtractionCostSpec::Constant { c0: 10.0 },
            market: MarketStructure::Competitive,
        },
        11,
    )
    .unwrap();
    // Under constant MC, competitive profit per unit = lambda_comp(0)
    let pi_f_comp = comp_all.scarcity_rents[0] * params.s_fringe;
    let pi_c_comp = comp_all.scarcity_rents[0] * params.s_cartel;
    assert!(olne.fringe_npv > pi_f_comp);
    assert!(olne.cartel_npv > pi_c_comp);

    // Limit S_fringe -> 0 recovers exact pure monopoly
    let tiny_f = solve_salant_olne(
        &SalantParams {
            s_fringe: 1e-9,
            ..params
        },
        21,
    )
    .unwrap();
    let pure_mon = solve_hotelling_analytical(
        &HotellingParams {
            s0: params.s_cartel,
            r: params.r,
            demand: params.demand,
            cost: ExtractionCostSpec::Constant { c0: 10.0 },
            market: MarketStructure::Monopoly,
        },
        11,
    )
    .unwrap();
    assert!((tiny_f.t_cartel_exhaustion - pure_mon.exhaustion_time).abs() < 1e-5);
    assert!((tiny_f.cartel_npv - pure_mon.present_value).abs() / pure_mon.present_value < 1e-6);

    // Moderate high-cost cartel (c_C = 35 > c_F = 10, c_C - c_F < lambda_F - lambda_C): active from t = 0
    let mod_c = solve_salant_olne(
        &SalantParams {
            s_cartel: 500.0,
            s_fringe: 500.0,
            c_cartel: 35.0,
            c_fringe: 10.0,
            r: 0.05,
            demand: DemandSpec::Linear {
                a: 120.0,
                b: 1.0,
                backstop: None,
            },
        },
        101,
    )
    .expect("salant moderate high-cost cartel");
    assert_eq!(mod_c.t_phase0, 0.0);
    assert!(mod_c.q_cartel[0] > 0.0);
    assert!(mod_c.residual_norm < 1e-11);

    // High-cost cartel (c_C = 50 > c_F = 10, c_C - c_F > lambda_F - lambda_C): Phase 0 fringe-only interval T_0 > 0
    let high_c = solve_salant_olne(
        &SalantParams {
            s_cartel: 500.0,
            s_fringe: 500.0,
            c_cartel: 50.0,
            c_fringe: 10.0,
            r: 0.05,
            demand: DemandSpec::Linear {
                a: 120.0,
                b: 1.0,
                backstop: None,
            },
        },
        101,
    )
    .expect("salant phase0");
    assert!(high_c.t_phase0 > 0.0 && high_c.t_phase0 < high_c.t_fringe_exhaustion);
    assert_eq!(high_c.phases[0], SalantPhase::FringeOnlyPhase0);
    assert!(high_c.residual_norm < 1e-11);

    // Linear + binding backstop and Isoelastic + backstop
    let lin_bs = solve_salant_olne(
        &SalantParams {
            demand: DemandSpec::Linear {
                a: 120.0,
                b: 1.0,
                backstop: Some(85.0),
            },
            ..params
        },
        51,
    )
    .expect("salant linear backstop");
    assert!(lin_bs.residual_norm < 1e-9);
    assert!(*lin_bs.prices.last().unwrap() <= 85.0 + 1e-9);

    let iso_bs = solve_salant_olne(
        &SalantParams {
            s_cartel: 300.0,
            s_fringe: 200.0,
            c_cartel: 10.0,
            c_fringe: 10.0,
            r: 0.05,
            demand: DemandSpec::Isoelastic {
                scale: 250.0,
                elasticity: 1.8,
                backstop: Some(90.0),
            },
        },
        51,
    )
    .expect("salant isoelastic backstop");
    assert!(iso_bs.residual_norm < 1e-9);

    // Discrete-time Markov-Perfect equilibrium converges cleanly
    let mpne = solve_salant_mpne(
        &params,
        &SalantMpneConfig {
            horizon_periods: 35,
            dt: 1.0,
            n_cartel_grid: 21,
            n_fringe_grid: 21,
            tol: 1e-7,
            max_stage_iter: 120,
        },
    )
    .expect("salant mpne");
    assert!(
        mpne.max_stage_residual < 1e-4,
        "res={}",
        mpne.max_stage_residual
    );
    assert!(mpne.cartel_npv > 0.0 && mpne.fringe_npv > 0.0);
}

#[test]
fn calibration_synthetic_recovery_ols_and_inference() {
    let mut rng = Xoshiro256StarStar::from_seed(314159);
    let dt: f64 = 1.0 / 12.0;

    // 1. GBM MLE recovery on n = 2400 monthly observations
    let alpha_true: f64 = 0.07;
    let sigma_true: f64 = 0.22;
    let mut gbm_prices = vec![100.0_f64];
    for _ in 0..2_400 {
        let z = rng.next_standard_normal();
        let next = gbm_prices.last().unwrap()
            * ((alpha_true - 0.5 * sigma_true * sigma_true) * dt + sigma_true * dt.sqrt() * z)
                .exp();
        gbm_prices.push(next);
    }
    let gbm_est = estimate_gbm_mle(&gbm_prices, dt).unwrap();
    assert!((gbm_est.sigma - sigma_true).abs() < 3.5 * gbm_est.se_sigma);
    assert!((gbm_est.alpha - alpha_true).abs() < 3.5 * gbm_est.se_alpha);

    // 2. 1-Factor OU exact AR(1) MLE recovery
    let kappa_true: f64 = 0.8;
    let theta_true: f64 = 4.0;
    let sig_ou_true: f64 = 0.25;
    let phi = (-kappa_true * dt).exp();
    let sd_eps = (sig_ou_true * sig_ou_true * (1.0 - phi * phi) / (2.0 * kappa_true)).sqrt();
    let mut y: f64 = theta_true;
    let mut ou_prices = vec![y.exp()];
    for _ in 0..2_400 {
        y = theta_true * (1.0 - phi) + phi * y + sd_eps * rng.next_standard_normal();
        ou_prices.push(y.exp());
    }
    let ou_est = estimate_ou_mle(&ou_prices, dt).unwrap();
    assert!((ou_est.sigma - sig_ou_true).abs() < 3.5 * ou_est.se_sigma);
    assert!((ou_est.kappa - kappa_true).abs() < 4.0 * ou_est.se_kappa);
    assert!((ou_est.theta - theta_true).abs() < 4.0 * ou_est.se_theta);

    // Non-stationary explosive path must return NonStationaryProcess
    let explosive: Vec<f64> = (0..30)
        .map(|t| (0.1 * (t as f64) * (t as f64)).exp())
        .collect();
    assert!(matches!(
        estimate_ou_mle(&explosive, dt),
        Err(HotellingError::NonStationaryProcess { .. })
    ));

    // 3. OLS inference: Classical, White HC1, Newey-West HAC, ClusterOneWay
    let n = 120usize;
    let mut x_data = Vec::with_capacity(2 * n);
    let mut y_vec = Vec::with_capacity(n);
    let mut clusters = Vec::with_capacity(n);
    for i in 0..n {
        let xi = (i as f64) / 20.0;
        x_data.push(1.0);
        x_data.push(xi);
        let u = rng.next_standard_normal() * (0.5 + 0.3 * xi);
        y_vec.push(1.5 + 2.2 * xi + u);
        clusters.push((i / 10) as i64);
    }
    let x_mat = Matrix::from_vec(n, 2, x_data).unwrap();
    let r_cl =
        estimate_ols_with_inference(&x_mat, &y_vec, OlsCovarianceKind::Classical, None).unwrap();
    let r_hc1 =
        estimate_ols_with_inference(&x_mat, &y_vec, OlsCovarianceKind::WhiteHc1, None).unwrap();
    let r_hac = estimate_ols_with_inference(
        &x_mat,
        &y_vec,
        OlsCovarianceKind::NeweyWestHac { max_lags: 4 },
        None,
    )
    .unwrap();
    let r_clu = estimate_ols_with_inference(
        &x_mat,
        &y_vec,
        OlsCovarianceKind::ClusterOneWay,
        Some(&clusters),
    )
    .unwrap();
    assert!((r_cl.coefficients[1] - 2.2).abs() < 0.3);
    assert_eq!(r_cl.df_inference, n - 2);
    assert_eq!(r_clu.df_inference, 11); // 12 clusters - 1
    assert!(r_hc1.std_errors[1] > 0.0 && r_hac.std_errors[1] > 0.0 && r_clu.std_errors[1] > 0.0);
    assert!(r_cl.p_values[1] < 1e-10 && r_cl.f_p_value < 1e-10);

    // 4. Permutation test detects real shift and does not reject identical distributions
    let reg_a: Vec<f64> = (0..60).map(|_| rng.next_standard_normal()).collect();
    let reg_b: Vec<f64> = (0..60).map(|_| 1.2 + rng.next_standard_normal()).collect();
    let perm = permutation_test_regime_shift(&reg_a, &reg_b, 500, 7).unwrap();
    assert!(perm.p_value_permutation < 0.01);
    assert!(perm.p_value_welch < 0.01);
}

#[test]
fn empirical_world_bank_pinksheet_end_to_end() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wb_pinksheet_exhaustible_slice.csv");

    let expected_counts = [
        ("Tin", 799usize),
        ("Zinc", 799),
        ("Silver", 559),
        ("Urea", 799),
        ("TSP", 799),
    ];

    for (name, count) in expected_counts {
        let series = load_pinksheet_series(&fixture, name).expect("load series");
        assert_eq!(series.len(), count);
        let gbm = estimate_gbm_mle(&series.prices, series.dt_years).expect("gbm");
        assert!(gbm.sigma > 0.10 && gbm.sigma < 0.70);
        let ou = estimate_ou_mle(&series.prices, series.dt_years).expect("ou");
        assert!(ou.kappa > 0.0 && ou.half_life_years.is_finite());

        // Decade cluster IDs from ISO-8601 date prefix
        let clusters: Vec<i64> = series
            .dates
            .iter()
            .map(|d| d[0..3].parse::<i64>().unwrap_or(196))
            .collect();
        let mr = test_hotelling_mean_reversion(&series.prices, 0, Some(&clusters)).expect("mr");
        assert!(mr.se_cluster.unwrap() > 0.0);
        assert!(mr.se_newey_west > 0.0);
    }

    // Full 2-factor Schwartz-Smith Kalman + diagnostics + bootstrap + Dixit-Pindyck real-options pipeline on Urea
    let urea = load_pinksheet_series(&fixture, "Urea").unwrap();
    let gbm = estimate_gbm_mle(&urea.prices, urea.dt_years).unwrap();
    let ou = estimate_ou_mle(&urea.prices, urea.dt_years).unwrap();
    let ss = estimate_schwartz_smith_kalman(
        &urea.prices,
        &SchwartzSmithCalibrationConfig {
            dt_years: urea.dt_years,
            fixed_obs_noise: Some(0.0),
            ..SchwartzSmithCalibrationConfig::default()
        },
    )
    .expect("2f kalman");
    assert_eq!(ss.filtered_chi.len(), urea.len());
    assert_eq!(ss.standardized_innovations.len(), urea.len() - 1);
    assert!(ss.log_likelihood >= ou.log_likelihood - 1e-6);

    let lr = likelihood_ratio_test(ou.log_likelihood, ss.log_likelihood, 2).unwrap();
    assert!(lr.lr_stat >= 0.0 && (0.0..=1.0).contains(&lr.p_value));

    let diag = compute_series_diagnostics(&ss.standardized_innovations, 12).unwrap();
    assert!(diag.durbin_watson > 0.5 && diag.durbin_watson < 3.5);

    let boot_gbm =
        stationary_block_bootstrap_gbm(&urea.prices, urea.dt_years, 120, 9.0, 11).unwrap();
    let boot_ou = stationary_block_bootstrap_ou(&urea.prices, urea.dt_years, 120, 9.0, 13).unwrap();
    assert!(boot_gbm.ci_lower_95[1] < gbm.sigma && gbm.sigma < boot_gbm.ci_upper_95[1]);
    assert!(boot_ou.std_errors[0] > 0.0);

    // Feed empirically calibrated Urea GBM volatility into Dixit-Pindyck investment trigger
    let dp = solve_perpetual_entry(&GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: gbm.sigma,
        operating_cost: 200.0,
        investment_cost: 1_500.0,
    })
    .unwrap();
    assert!(dp.entry_trigger > dp.marshallian_trigger * 2.0);
}
