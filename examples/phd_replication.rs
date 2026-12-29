//! Worked PhD Empirical Replication & Monte Carlo Power Study for `hotelling-rs`.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Contents:
//! - Part I: Multi-core Monte Carlo finite-sample simulation (`R = 1,000` reps across
//!   `T in {60, 120, 240, 600}` monthly observations, `dt = 1/12`):
//!   - Experiment 1A: Exact GBM MLE (`alpha`, `sigma`) and plug-in Dixit-Pindyck
//!     perpetual entry trigger (`P_I*`) with exact delta-method SEs (Bias, RMSE,
//!     and 95% CI empirical coverage).
//!   - Experiment 1B: 1-factor Schwartz (1997) OU AR(1) MLE (`kappa`, `theta`, `sigma`)
//!     and Marriott-Pope/Kendall bias-corrected `kappa_MP` (Bias, RMSE, 95% CI
//!     coverage, and stationary-draw rate).
//!   - Experiment 1C: Finite-sample size and power of Hotelling-drift vs.
//!     mean-reversion testing (`test_hotelling_mean_reversion`) comparing naive
//!     two-sided `|t_HAC| > 1.96` against Dickey-Fuller left-tail `t_HAC < -2.86`.
//! - Part II: Worked empirical policy & research exercise on the committed World
//!   Bank Pink Sheet exhaustible-commodity slice (`Tin`, `Zinc`, `Silver`, `Urea`,
//!   `TSP`), including cross-commodity calibration, diagnostics, permutation test,
//!   4-trigger hysteresis, Tin steady-state PDE parity, Tin 2F LSMC valuation,
//!   Hotelling/Pindyck/Salant structural counterfactuals, and 3 publication-ready
//!   `booktabs` + `threeparttable` LaTeX tables.

#![forbid(unsafe_code)]

use std::path::Path;
use std::thread;
use std::time::Instant;

use hotelling_core::calibration::{
    compute_series_diagnostics, estimate_gbm_mle, estimate_ou_mle, estimate_schwartz_smith_kalman,
    likelihood_ratio_test, permutation_test_regime_shift_parallel,
    stationary_block_bootstrap_gbm_parallel, test_hotelling_mean_reversion,
    SchwartzSmithCalibrationConfig,
};
use hotelling_core::hotelling::{
    solve_hotelling_analytical, solve_hotelling_bvp, DemandSpec, ExtractionCostSpec,
    HotellingParams, MarketStructure,
};
use hotelling_core::io::load_pinksheet_series;
use hotelling_core::lsmc::{
    schwartz_smith_european_call, solve_lsmc_schwartz_smith, LsmcConfig, RealOptionPayoffSpec,
    RegressionBasis, SchwartzSmithParams,
};
use hotelling_core::numerics::{NeumaierSum, WelfordStats};
use hotelling_core::pde::{
    solve_steady_state_free_boundary, PdeOptionSpec, PdeProcess, SteadyStatePdeConfig,
};
use hotelling_core::pindyck::{solve_pindyck_bvp, PindyckBvpConfig, PindyckParams};
use hotelling_core::real_options::{
    solve_hysteresis_four_trigger, solve_perpetual_entry, GbmOptionParams, HysteresisParams,
};
use hotelling_core::rng::Xoshiro256StarStar;
use hotelling_core::salant::{
    solve_salant_mpne, solve_salant_olne, SalantMpneConfig, SalantParams,
};
use hotelling_core::{HotellingError, Result};

const DT_MONTHLY: f64 = 1.0 / 12.0;
const MC_REPS: usize = 1_000;
const SAMPLE_SIZES: [usize; 4] = [60, 120, 240, 600];
const POWER_KAPPAS: [f64; 4] = [0.00, 0.15, 0.35, 0.70];
const COMMODITIES: [&str; 5] = ["Tin", "Zinc", "Silver", "Urea", "TSP"];
const Z_95: f64 = 1.959_963_984_540_054;
const DF_CRIT_5PCT: f64 = -2.86;

/// Summary statistics for a single scalar parameter across Monte Carlo replications.
#[derive(Debug, Clone, Copy)]
struct McParamSummary {
    bias: f64,
    rmse: f64,
    coverage_95: f64,
}

/// Summary row for Experiment 1A (GBM MLE + plug-in Dixit-Pindyck trigger).
#[derive(Debug, Clone, Copy)]
struct GbmMcRow {
    t_obs: usize,
    alpha: McParamSummary,
    sigma: McParamSummary,
    trigger: McParamSummary,
}

/// Summary row for Experiment 1B (1F OU AR(1) MLE + Marriott-Pope correction).
#[derive(Debug, Clone, Copy)]
struct OuMcRow {
    t_obs: usize,
    valid_n: usize,
    total_n: usize,
    kappa_mle: McParamSummary,
    kappa_mp_bias: f64,
    kappa_mp_rmse: f64,
    theta: McParamSummary,
    sigma: McParamSummary,
}

/// Summary cell for Experiment 1C (size and power of mean-reversion tests).
#[derive(Debug, Clone, Copy)]
struct PowerCell {
    kappa_true: f64,
    t_obs: usize,
    rej_naive_hac: f64,
    rej_df_5pct: f64,
}

/// Empirical results for one World Bank Pink Sheet commodity series.
#[derive(Debug, Clone)]
struct CommoditySummary {
    name: String,
    unit: String,
    n_obs: usize,
    start_date: String,
    end_date: String,
    mean_price: f64,
    gbm_alpha: f64,
    gbm_sigma: f64,
    gbm_se_sigma: f64,
    boot_ci_sigma: (f64, f64),
    ou_kappa: Option<f64>,
    ou_half_life: Option<f64>,
    ou_phi_mle: Option<f64>,
    ou_phi_mp: Option<f64>,
    ou_lr_stat: Option<f64>,
    ou_lr_pval: Option<f64>,
    ss_kappa: f64,
    ss_sigma_chi: f64,
    ss_sigma_xi: f64,
    ss_rho: f64,
    ss_ll: f64,
    mr_beta: f64,
    mr_se_classical: f64,
    mr_se_hc1: f64,
    mr_se_hac: f64,
    mr_se_cluster: f64,
    mr_t_hac: f64,
    jb_stat: f64,
    jb_pval: f64,
    lb_q12: f64,
    lb_pval: f64,
    dw_stat: f64,
    perm_diff_ann: f64,
    perm_pval: f64,
    ro_entry: f64,
    ro_multiplier: f64,
    hyst_pa: f64,
    hyst_pm: f64,
    hyst_pr: f64,
    hyst_pi: f64,
    mothball_active: bool,
}

/// Output bundle for Stage 2A empirical calibration and flagship Tin verification.
struct EmpiricalRunResult {
    summaries: Vec<CommoditySummary>,
    tin_ro_trigger: f64,
    tin_pde_trigger: f64,
    tin_pde_rel_err: f64,
    tin_lsmc_is: f64,
    tin_lsmc_oos: f64,
    tin_euro_call: f64,
}

/// Output bundle for Stage 2B structural policy counterfactuals.
struct CounterfactualRunResult {
    hotelling_rows: Vec<HotellingCfRow>,
    pindyck_rows: Vec<PindyckCfRow>,
    salant_rows: Vec<SalantCfRow>,
    bvp_bs_rel_err: f64,
    mpne_max_resid: f64,
}

/// Row for Table 3 Panel A (Hotelling counterfactuals).
#[derive(Debug, Clone)]
struct HotellingCfRow {
    label: String,
    solver: String,
    p0: f64,
    t_star: f64,
    s_term: f64,
    pv: f64,
}

/// Row for Table 3 Panel B (Pindyck counterfactuals).
#[derive(Debug, Clone)]
struct PindyckCfRow {
    label: String,
    p0: f64,
    p_min: f64,
    t_pmin: f64,
    is_u_shaped: bool,
    pv: f64,
    residual: f64,
}

/// Row for Table 3 Panel C (Salant OLNE & MPNE counterfactuals).
#[derive(Debug, Clone)]
struct SalantCfRow {
    label: String,
    cartel_share: f64,
    p0: f64,
    t_fringe: f64,
    t_cartel: f64,
    cartel_npv: f64,
    fringe_npv: f64,
}

/// Online accumulator for Monte Carlo Bias, RMSE, and 95% CI coverage.
#[derive(Debug, Clone, Default)]
struct McAccumulator {
    n: usize,
    sum_err: NeumaierSum,
    sum_sq_err: NeumaierSum,
    covered: usize,
}

impl McAccumulator {
    fn push(&mut self, est: f64, se: f64, truth: f64) {
        if !est.is_finite() {
            return;
        }
        let err = est - truth;
        self.n += 1;
        self.sum_err.add(err);
        self.sum_sq_err.add(err * err);
        if se.is_finite() && se >= 0.0 {
            let half = Z_95 * se;
            if truth >= est - half && truth <= est + half {
                self.covered += 1;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        self.n += other.n;
        self.sum_err.add(other.sum_err.total());
        self.sum_sq_err.add(other.sum_sq_err.total());
        self.covered += other.covered;
    }

    fn finalize(&self) -> McParamSummary {
        if self.n == 0 {
            return McParamSummary {
                bias: f64::NAN,
                rmse: f64::NAN,
                coverage_95: f64::NAN,
            };
        }
        let nf = self.n as f64;
        McParamSummary {
            bias: self.sum_err.total() / nf,
            rmse: (self.sum_sq_err.total() / nf).sqrt(),
            coverage_95: (self.covered as f64) / nf,
        }
    }
}

fn default_threads() -> usize {
    thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .clamp(1, 16)
}

fn make_worker_rngs(seed: u64, n_threads: usize) -> Vec<Xoshiro256StarStar> {
    let mut base = Xoshiro256StarStar::from_seed(seed);
    let mut rngs = Vec::with_capacity(n_threads);
    for _ in 0..n_threads {
        rngs.push(base.clone());
        base.jump();
    }
    rngs
}

/// Escape LaTeX special characters inside text cells.
fn latex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '_' => out.push_str("\\_"),
            '%' => out.push_str("\\%"),
            '$' => out.push_str("\\$"),
            '&' => out.push_str("\\&"),
            '#' => out.push_str("\\#"),
            _ => out.push(ch),
        }
    }
    out
}

/// Parse decade identifier (e.g. `198` for `1980s`) from ISO-8601 date string.
fn parse_decade(date: &str) -> Result<i64> {
    let year_str = date.get(..4).ok_or_else(|| {
        HotellingError::invalid_param("date", format!("expected YYYY-MM-DD, got `{date}`"))
    })?;
    let year: i64 = year_str.parse().map_err(|_| {
        HotellingError::invalid_param("date", format!("invalid year prefix in `{date}`"))
    })?;
    Ok(year / 10)
}

/// Experiment 1A: Exact GBM MLE and plug-in Dixit-Pindyck perpetual entry trigger.
fn run_experiment_1a(n_threads: usize) -> Result<(Vec<GbmMcRow>, f64)> {
    let alpha_true = 0.04;
    let sigma_true = 0.30;
    let p0 = 50.0_f64;
    let ro_base = GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: sigma_true,
        operating_cost: 10.0,
        investment_cost: 100.0,
    };
    let trigger_true = solve_perpetual_entry(&ro_base)?.entry_trigger;
    let drift_step = (alpha_true - 0.5 * sigma_true * sigma_true) * DT_MONTHLY;
    let vol_step = sigma_true * DT_MONTHLY.sqrt();
    let log_p0 = p0.ln();

    let mut rows = Vec::with_capacity(SAMPLE_SIZES.len());
    for (s_idx, &t_obs) in SAMPLE_SIZES.iter().enumerate() {
        let active_threads = n_threads.clamp(1, MC_REPS);
        let rngs = make_worker_rngs(1_000_000 + (s_idx as u64) * 97, active_threads);
        let reps_per_thread = MC_REPS.div_ceil(active_threads);
        let mut rem = MC_REPS;
        let mut shards: Vec<(McAccumulator, McAccumulator, McAccumulator)> =
            vec![Default::default(); active_threads];

        thread::scope(|scope| {
            for (mut rng, out) in rngs.into_iter().zip(shards.iter_mut()) {
                let local_reps = reps_per_thread.min(rem);
                if local_reps == 0 {
                    break;
                }
                rem -= local_reps;
                scope.spawn(move || {
                    let mut acc_a = McAccumulator::default();
                    let mut acc_s = McAccumulator::default();
                    let mut acc_p = McAccumulator::default();
                    let mut prices = vec![0.0_f64; t_obs];

                    for _ in 0..local_reps {
                        let mut y = log_p0;
                        prices[0] = p0;
                        for slot in prices.iter_mut().skip(1) {
                            y += drift_step + vol_step * rng.next_standard_normal();
                            *slot = y.exp();
                        }
                        if let Ok(est) = estimate_gbm_mle(&prices, DT_MONTHLY) {
                            acc_a.push(est.alpha, est.se_alpha, alpha_true);
                            acc_s.push(est.sigma, est.se_sigma, sigma_true);
                            let ro_hat = GbmOptionParams {
                                sigma: est.sigma,
                                ..ro_base
                            };
                            if let Ok(ro) = solve_perpetual_entry(&ro_hat) {
                                let se_trigger = ro.d_trigger_d_sigma.abs() * est.se_sigma;
                                acc_p.push(ro.entry_trigger, se_trigger, trigger_true);
                            }
                        }
                    }
                    *out = (acc_a, acc_s, acc_p);
                });
            }
        });

        let mut tot_a = McAccumulator::default();
        let mut tot_s = McAccumulator::default();
        let mut tot_p = McAccumulator::default();
        for (sa, ss, sp) in &shards {
            tot_a.merge(sa);
            tot_s.merge(ss);
            tot_p.merge(sp);
        }

        rows.push(GbmMcRow {
            t_obs,
            alpha: tot_a.finalize(),
            sigma: tot_s.finalize(),
            trigger: tot_p.finalize(),
        });
    }

    Ok((rows, trigger_true))
}

/// Experiment 1B: 1-factor Schwartz (1997) OU AR(1) MLE & Marriott-Pope bias correction.
fn run_experiment_1b(n_threads: usize) -> Vec<OuMcRow> {
    let kappa_true = 0.40;
    let theta_true = 50.0_f64.ln();
    let sigma_true = 0.30;
    let phi_true = (-kappa_true * DT_MONTHLY).exp();
    let intercept_true = theta_true * (1.0 - phi_true);
    let sd_eps =
        (sigma_true * sigma_true * (1.0 - phi_true * phi_true) / (2.0 * kappa_true)).sqrt();
    let sd_init = (sigma_true * sigma_true / (2.0 * kappa_true)).sqrt();

    let mut rows = Vec::with_capacity(SAMPLE_SIZES.len());
    for (s_idx, &t_obs) in SAMPLE_SIZES.iter().enumerate() {
        let active_threads = n_threads.clamp(1, MC_REPS);
        let rngs = make_worker_rngs(2_000_000 + (s_idx as u64) * 101, active_threads);
        let reps_per_thread = MC_REPS.div_ceil(active_threads);
        let mut rem = MC_REPS;
        let mut shards: Vec<(
            usize,
            McAccumulator,
            McAccumulator,
            McAccumulator,
            McAccumulator,
        )> = vec![Default::default(); active_threads];

        thread::scope(|scope| {
            for (mut rng, out) in rngs.into_iter().zip(shards.iter_mut()) {
                let local_reps = reps_per_thread.min(rem);
                if local_reps == 0 {
                    break;
                }
                rem -= local_reps;
                scope.spawn(move || {
                    let mut valid_n = 0usize;
                    let mut acc_k = McAccumulator::default();
                    let mut acc_kmp = McAccumulator::default();
                    let mut acc_th = McAccumulator::default();
                    let mut acc_s = McAccumulator::default();
                    let mut prices = vec![0.0_f64; t_obs];

                    for _ in 0..local_reps {
                        let mut y = theta_true + sd_init * rng.next_standard_normal();
                        prices[0] = y.exp();
                        for slot in prices.iter_mut().skip(1) {
                            y = intercept_true + phi_true * y + sd_eps * rng.next_standard_normal();
                            *slot = y.exp();
                        }
                        if let Ok(est) = estimate_ou_mle(&prices, DT_MONTHLY) {
                            valid_n += 1;
                            acc_k.push(est.kappa, est.se_kappa, kappa_true);
                            acc_th.push(est.theta, est.se_theta, theta_true);
                            acc_s.push(est.sigma, est.se_sigma, sigma_true);
                            let kappa_mp = -est.phi_bias_corrected.ln() / DT_MONTHLY;
                            acc_kmp.push(kappa_mp, f64::NAN, kappa_true);
                        }
                    }
                    *out = (valid_n, acc_k, acc_kmp, acc_th, acc_s);
                });
            }
        });

        let mut valid_tot = 0usize;
        let mut tot_k = McAccumulator::default();
        let mut tot_kmp = McAccumulator::default();
        let mut tot_th = McAccumulator::default();
        let mut tot_s = McAccumulator::default();
        for (vn, sk, skmp, sth, ss) in &shards {
            valid_tot += *vn;
            tot_k.merge(sk);
            tot_kmp.merge(skmp);
            tot_th.merge(sth);
            tot_s.merge(ss);
        }
        let kmp_summary = tot_kmp.finalize();

        rows.push(OuMcRow {
            t_obs,
            valid_n: valid_tot,
            total_n: MC_REPS,
            kappa_mle: tot_k.finalize(),
            kappa_mp_bias: kmp_summary.bias,
            kappa_mp_rmse: kmp_summary.rmse,
            theta: tot_th.finalize(),
            sigma: tot_s.finalize(),
        });
    }

    rows
}

/// Experiment 1C: Size and power of Hotelling-drift vs. mean-reversion testing.
fn run_experiment_1c(n_threads: usize) -> Vec<PowerCell> {
    let alpha_null = 0.04;
    let sigma_true = 0.30;
    let theta_true = 50.0_f64.ln();
    let drift_null = (alpha_null - 0.5 * sigma_true * sigma_true) * DT_MONTHLY;
    let sd_null = sigma_true * DT_MONTHLY.sqrt();

    let mut cells = Vec::with_capacity(POWER_KAPPAS.len() * SAMPLE_SIZES.len());
    for (k_idx, &kappa_true) in POWER_KAPPAS.iter().enumerate() {
        let is_null = kappa_true == 0.0;
        let phi = (-kappa_true * DT_MONTHLY).exp();
        let intercept = theta_true * (1.0 - phi);
        let sd_ou = if is_null {
            sd_null
        } else {
            (sigma_true * sigma_true * (1.0 - phi * phi) / (2.0 * kappa_true)).sqrt()
        };
        let sd_init = if is_null {
            0.0
        } else {
            (sigma_true * sigma_true / (2.0 * kappa_true)).sqrt()
        };

        for (s_idx, &t_obs) in SAMPLE_SIZES.iter().enumerate() {
            let active_threads = n_threads.clamp(1, MC_REPS);
            let seed = 3_000_000 + (k_idx as u64) * 1_009 + (s_idx as u64) * 103;
            let rngs = make_worker_rngs(seed, active_threads);
            let reps_per_thread = MC_REPS.div_ceil(active_threads);
            let mut rem = MC_REPS;
            let mut shards: Vec<(usize, usize, usize)> = vec![(0, 0, 0); active_threads];

            thread::scope(|scope| {
                for (mut rng, out) in rngs.into_iter().zip(shards.iter_mut()) {
                    let local_reps = reps_per_thread.min(rem);
                    if local_reps == 0 {
                        break;
                    }
                    rem -= local_reps;
                    scope.spawn(move || {
                        let mut n_ok = 0usize;
                        let mut rej_naive = 0usize;
                        let mut rej_df = 0usize;
                        let mut prices = vec![0.0_f64; t_obs];

                        for _ in 0..local_reps {
                            let mut y = if is_null {
                                theta_true
                            } else {
                                theta_true + sd_init * rng.next_standard_normal()
                            };
                            prices[0] = y.exp();
                            for slot in prices.iter_mut().skip(1) {
                                let z = rng.next_standard_normal();
                                if is_null {
                                    y += drift_null + sd_null * z;
                                } else {
                                    y = intercept + phi * y + sd_ou * z;
                                }
                                *slot = y.exp();
                            }
                            if let Ok(mr) = test_hotelling_mean_reversion(&prices, 0, None) {
                                n_ok += 1;
                                if mr.t_stat_hac.abs() > Z_95 {
                                    rej_naive += 1;
                                }
                                if mr.t_stat_hac < DF_CRIT_5PCT {
                                    rej_df += 1;
                                }
                            }
                        }
                        *out = (n_ok, rej_naive, rej_df);
                    });
                }
            });

            let mut tot_ok = 0usize;
            let mut tot_naive = 0usize;
            let mut tot_df = 0usize;
            for &(ok, rn, rd) in &shards {
                tot_ok += ok;
                tot_naive += rn;
                tot_df += rd;
            }
            let denom = tot_ok.max(1) as f64;
            cells.push(PowerCell {
                kappa_true,
                t_obs,
                rej_naive_hac: (tot_naive as f64) / denom,
                rej_df_5pct: (tot_df as f64) / denom,
            });
        }
    }

    cells
}

/// Stage 2A: Cross-commodity empirical calibration on World Bank Pink Sheet fixture.
fn run_empirical_calibration(fixture_path: &Path, n_threads: usize) -> Result<EmpiricalRunResult> {
    let mut summaries = Vec::with_capacity(COMMODITIES.len());
    let mut tin_pde_trigger = f64::NAN;
    let mut tin_ro_trigger = f64::NAN;
    let mut tin_pde_rel_err = f64::NAN;
    let mut tin_lsmc_is = f64::NAN;
    let mut tin_lsmc_oos = f64::NAN;
    let mut tin_euro_call = f64::NAN;

    for (idx, &name) in COMMODITIES.iter().enumerate() {
        let series = load_pinksheet_series(fixture_path, name)?;
        let n_obs = series.len();
        let n_ret = n_obs - 1;
        let mut p_stats = WelfordStats::new();
        for &p in &series.prices {
            p_stats.push(p);
        }
        let mean_price = p_stats.mean()?;

        let gbm = estimate_gbm_mle(&series.prices, DT_MONTHLY)?;
        let block_len = ((n_ret as f64).cbrt()).ceil();
        let boot = stationary_block_bootstrap_gbm_parallel(
            &series.prices,
            DT_MONTHLY,
            500,
            block_len,
            4_200_000 + idx as u64,
            n_threads,
        )?;

        let (ou_kappa, ou_half_life, ou_phi_mle, ou_phi_mp, ou_lr_stat, ou_lr_pval) =
            match estimate_ou_mle(&series.prices, DT_MONTHLY) {
                Ok(ou) => {
                    let lr = likelihood_ratio_test(gbm.log_likelihood, ou.log_likelihood, 1)?;
                    (
                        Some(ou.kappa),
                        Some(ou.half_life_years),
                        Some(ou.phi_mle),
                        Some(ou.phi_bias_corrected),
                        Some(lr.lr_stat),
                        Some(lr.p_value),
                    )
                }
                Err(_) => (None, None, None, None, None, None),
            };

        let ss_cfg = SchwartzSmithCalibrationConfig {
            dt_years: DT_MONTHLY,
            ..SchwartzSmithCalibrationConfig::default()
        };
        let ss = estimate_schwartz_smith_kalman(&series.prices, &ss_cfg)?;

        let mut decades = Vec::with_capacity(n_obs);
        for d in &series.dates {
            decades.push(parse_decade(d)?);
        }
        let mr = test_hotelling_mean_reversion(&series.prices, 0, Some(&decades))?;
        let se_cluster = mr.se_cluster.unwrap_or(f64::NAN);

        let mut log_returns = Vec::with_capacity(n_ret);
        let mut pre_2004 = Vec::new();
        let mut post_2004 = Vec::new();
        for t in 1..n_obs {
            let ret = (series.prices[t] / series.prices[t - 1]).ln();
            log_returns.push(ret);
            if series.dates[t].as_str() < "2004-01-01" {
                pre_2004.push(ret);
            } else {
                post_2004.push(ret);
            }
        }
        let diag = compute_series_diagnostics(&log_returns, 12)?;
        let perm = permutation_test_regime_shift_parallel(
            &pre_2004,
            &post_2004,
            2_000,
            5_100_000 + idx as u64,
            n_threads,
        )?;

        // Stylized unit-scale greenfield capacity benchmark normalized by mean price
        let ro_params = GbmOptionParams {
            rho: 0.08,
            delta: 0.04,
            sigma: gbm.sigma,
            operating_cost: 0.65 * mean_price,
            investment_cost: 5.0 * mean_price,
        };
        let ro = solve_perpetual_entry(&ro_params)?;

        let hyst_params = HysteresisParams {
            rho: 0.08,
            delta: 0.04,
            sigma: gbm.sigma,
            operating_cost: 0.65 * mean_price,
            maintenance_cost: 0.15 * mean_price,
            investment_cost: 5.0 * mean_price,
            mothball_cost: 0.40 * mean_price,
            reactivation_cost: 1.20 * mean_price,
            abandonment_cost: 0.50 * mean_price,
        };
        let hyst = solve_hysteresis_four_trigger(&hyst_params)?;

        // Flagship Tin: steady-state Chebyshev PDE parity check + 2F LSMC valuation
        if name == "Tin" {
            let proc = PdeProcess::Gbm {
                rho: ro_params.rho,
                delta: ro_params.delta,
                sigma: ro_params.sigma,
            };
            let opt = PdeOptionSpec::PerpetualFlowEntry {
                operating_cost: ro_params.operating_cost,
                investment_cost: ro_params.investment_cost,
            };
            let pde_cfg = SteadyStatePdeConfig {
                far_field_x: ro.entry_trigger.ln() - 5.0,
                n_nodes: 32,
                tol: 1e-13,
                max_iter: 100,
            };
            let pde_sol = solve_steady_state_free_boundary(&proc, &opt, &pde_cfg)?;
            tin_ro_trigger = ro.entry_trigger;
            tin_pde_trigger = pde_sol.free_boundary_price;
            tin_pde_rel_err = (tin_pde_trigger - tin_ro_trigger).abs() / tin_ro_trigger;

            let chi0 = ss.filtered_chi.last().copied().unwrap_or(0.0);
            let xi0 = ss.filtered_xi.last().copied().unwrap_or(mean_price.ln());
            let lsmc_params = SchwartzSmithParams {
                kappa: ss.kappa,
                sigma_chi: ss.sigma_chi,
                lambda_chi: 0.05,
                mu_xi: ss.mu_xi,
                sigma_xi: ss.sigma_xi,
                lambda_xi: 0.02,
                rho_chi_xi: ss.rho_chi_xi,
                r: 0.05,
                chi0,
                xi0,
            };
            let strike = lsmc_params.spot0();
            let payoff = RealOptionPayoffSpec::AmericanSpotCall { strike };
            let lsmc_cfg = LsmcConfig {
                n_paths: 20_000,
                n_steps: 24,
                horizon: 2.0,
                antithetic: true,
                basis: RegressionBasis::ChebyshevTotalDegree(3),
                ridge_lambda: 1e-12,
                seed: 20_261_229,
                n_threads,
                n_oos_paths: 10_000,
            };
            let lsmc_res = solve_lsmc_schwartz_smith(&lsmc_params, &payoff, &lsmc_cfg)?;
            tin_lsmc_is = lsmc_res.value_in_sample;
            tin_lsmc_oos = lsmc_res.value_out_of_sample.unwrap_or(f64::NAN);
            tin_euro_call = schwartz_smith_european_call(&lsmc_params, strike, 2.0)?;
        }

        summaries.push(CommoditySummary {
            name: series.commodity,
            unit: series.unit,
            n_obs,
            start_date: series.dates.first().cloned().unwrap_or_default(),
            end_date: series.dates.last().cloned().unwrap_or_default(),
            mean_price,
            gbm_alpha: gbm.alpha,
            gbm_sigma: gbm.sigma,
            gbm_se_sigma: gbm.se_sigma,
            boot_ci_sigma: (boot.ci_lower_95[1], boot.ci_upper_95[1]),
            ou_kappa,
            ou_half_life,
            ou_phi_mle,
            ou_phi_mp,
            ou_lr_stat,
            ou_lr_pval,
            ss_kappa: ss.kappa,
            ss_sigma_chi: ss.sigma_chi,
            ss_sigma_xi: ss.sigma_xi,
            ss_rho: ss.rho_chi_xi,
            ss_ll: ss.log_likelihood,
            mr_beta: mr.slope_beta,
            mr_se_classical: mr.se_classical,
            mr_se_hc1: mr.se_hc1,
            mr_se_hac: mr.se_newey_west,
            mr_se_cluster: se_cluster,
            mr_t_hac: mr.t_stat_hac,
            jb_stat: diag.jarque_bera_stat,
            jb_pval: diag.jarque_bera_p_value,
            lb_q12: diag.ljung_box_q,
            lb_pval: diag.ljung_box_p_value,
            dw_stat: diag.durbin_watson,
            perm_diff_ann: perm.observed_diff * 12.0,
            perm_pval: perm.p_value_permutation,
            ro_entry: ro.entry_trigger,
            ro_multiplier: ro.option_multiplier,
            hyst_pa: hyst.abandon_trigger,
            hyst_pm: hyst.mothball_trigger,
            hyst_pr: hyst.reactivate_trigger,
            hyst_pi: hyst.invest_trigger,
            mothball_active: hyst.mothballing_active,
        });
    }

    Ok(EmpiricalRunResult {
        summaries,
        tin_ro_trigger,
        tin_pde_trigger,
        tin_pde_rel_err,
        tin_lsmc_is,
        tin_lsmc_oos,
        tin_euro_call,
    })
}

/// Stage 2B: Hotelling (1931), Pindyck (1978), and Salant (1976) counterfactuals.
fn run_counterfactuals() -> Result<CounterfactualRunResult> {
    // Panel A: Hotelling (1931)
    let h_base = HotellingParams {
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
    let h_tax = HotellingParams {
        cost: ExtractionCostSpec::Constant { c0: 25.0 },
        ..h_base
    };
    let h_bs80 = HotellingParams {
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: Some(80.0),
        },
        ..h_base
    };
    let h_bs65 = HotellingParams {
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: Some(65.0),
        },
        ..h_base
    };
    let h_mon = HotellingParams {
        market: MarketStructure::Monopoly,
        ..h_base
    };
    let h_stock = HotellingParams {
        cost: ExtractionCostSpec::StockInversePower {
            c0: 10.0,
            c_s: 1500.0,
            alpha: 1.0,
            eps_s: 0.0,
        },
        ..h_base
    };

    let s_base = solve_hotelling_analytical(&h_base, 101)?;
    let s_tax = solve_hotelling_analytical(&h_tax, 101)?;
    let s_bs80 = solve_hotelling_analytical(&h_bs80, 101)?;
    let s_bs65_ana = solve_hotelling_analytical(&h_bs65, 101)?;
    let s_bs65_bvp = solve_hotelling_bvp(&h_bs65, 400, 1e-11)?;
    let bvp_bs_rel_err = (s_bs65_bvp.exhaustion_time - s_bs65_ana.exhaustion_time).abs()
        / s_bs65_ana.exhaustion_time;
    let s_mon = solve_hotelling_analytical(&h_mon, 101)?;
    let s_stock = solve_hotelling_bvp(&h_stock, 400, 1e-11)?;

    let hotelling_rows = vec![
        HotellingCfRow {
            label: String::from("Baseline Competitive (c0=20)"),
            solver: String::from("Analytical"),
            p0: s_base.prices[0],
            t_star: s_base.exhaustion_time,
            s_term: s_base.terminal_stock,
            pv: s_base.present_value,
        },
        HotellingCfRow {
            label: String::from("Severance Tax (+25%, c0=25)"),
            solver: String::from("Analytical"),
            p0: s_tax.prices[0],
            t_star: s_tax.exhaustion_time,
            s_term: s_tax.terminal_stock,
            pv: s_tax.present_value,
        },
        HotellingCfRow {
            label: String::from("Backstop Cap (P_B=80)"),
            solver: String::from("Analytical"),
            p0: s_bs80.prices[0],
            t_star: s_bs80.exhaustion_time,
            s_term: s_bs80.terminal_stock,
            pv: s_bs80.present_value,
        },
        HotellingCfRow {
            label: String::from("Aggressive Backstop (P_B=65)"),
            solver: String::from("Ana / BVP"),
            p0: s_bs65_ana.prices[0],
            t_star: s_bs65_ana.exhaustion_time,
            s_term: s_bs65_ana.terminal_stock,
            pv: s_bs65_ana.present_value,
        },
        HotellingCfRow {
            label: String::from("Monopoly Market Power (c0=20)"),
            solver: String::from("Analytical"),
            p0: s_mon.prices[0],
            t_star: s_mon.exhaustion_time,
            s_term: s_mon.terminal_stock,
            pv: s_mon.present_value,
        },
        HotellingCfRow {
            label: String::from("Stock-Dependent Cost (alpha=1)"),
            solver: String::from("Pontryagin BVP"),
            p0: s_stock.prices[0],
            t_star: s_stock.exhaustion_time,
            s_term: s_stock.terminal_stock,
            pv: s_stock.present_value,
        },
    ];

    // Panel B: Pindyck (1978) Exploration Subsidy
    let p_base = PindyckParams {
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
        alpha_r: 1.0,
        eps_r: 0.5,
        discovery_scale: 3.5,
        discovery_gamma: 0.6,
        discovery_eta: 0.035,
        explore_cost_linear: 8.0,
        explore_cost_quad: 0.5,
    };
    let p_sub = PindyckParams {
        explore_cost_linear: 6.0,
        ..p_base
    };
    let bvp_cfg = PindyckBvpConfig {
        horizon: 50.0,
        n_steps: 500,
        tol: 1e-10,
        max_iter: 100,
    };
    let pt_base = solve_pindyck_bvp(&p_base, &bvp_cfg)?;
    let pt_sub = solve_pindyck_bvp(&p_sub, &bvp_cfg)?;
    let p_min_base = pt_base.prices.iter().copied().fold(f64::INFINITY, f64::min);
    let p_min_sub = pt_sub.prices.iter().copied().fold(f64::INFINITY, f64::min);

    let pindyck_rows = vec![
        PindyckCfRow {
            label: String::from("Baseline (a_w=8.0)"),
            p0: pt_base.prices[0],
            p_min: p_min_base,
            t_pmin: pt_base.price_min_time,
            is_u_shaped: pt_base.is_u_shaped_price,
            pv: pt_base.present_value,
            residual: pt_base.bvp_residual_norm,
        },
        PindyckCfRow {
            label: String::from("25% Exploration Subsidy (a_w=6.0)"),
            p0: pt_sub.prices[0],
            p_min: p_min_sub,
            t_pmin: pt_sub.price_min_time,
            is_u_shaped: pt_sub.is_u_shaped_price,
            pv: pt_sub.present_value,
            residual: pt_sub.bvp_residual_norm,
        },
    ];

    // Panel C: Salant (1976) Dominant-Firm / Competitive-Fringe
    let total_stock = 1_000.0;
    let shares = [0.20, 0.40, 0.60, 0.80];
    let mut salant_rows = Vec::with_capacity(shares.len() + 1);
    let mut mpne_max_resid = f64::NAN;
    for &sh in &shares {
        let sp = SalantParams {
            s_cartel: sh * total_stock,
            s_fringe: (1.0 - sh) * total_stock,
            c_cartel: 10.0,
            c_fringe: 10.0,
            r: 0.05,
            demand: DemandSpec::Linear {
                a: 100.0,
                b: 1.0,
                backstop: None,
            },
        };
        let olne = solve_salant_olne(&sp, 101)?;
        salant_rows.push(SalantCfRow {
            label: format!("OLNE (s_C={:.0}%)", sh * 100.0),
            cartel_share: sh,
            p0: olne.initial_price,
            t_fringe: olne.t_fringe_exhaustion,
            t_cartel: olne.t_cartel_exhaustion,
            cartel_npv: olne.cartel_npv,
            fringe_npv: olne.fringe_npv,
        });

        if (sh - 0.60).abs() < 1e-12 {
            let mpne_cfg = SalantMpneConfig {
                horizon_periods: 40,
                dt: 1.0,
                n_cartel_grid: 21,
                n_fringe_grid: 21,
                tol: 1e-8,
                max_stage_iter: 200,
            };
            let mpne = solve_salant_mpne(&sp, &mpne_cfg)?;
            mpne_max_resid = mpne.max_stage_residual;
            let t_f_fb = mpne
                .times
                .iter()
                .zip(mpne.s_fringe_path.iter())
                .find(|(_, &sf)| sf <= 1e-3 * sp.s_fringe)
                .map(|(&t, _)| t)
                .unwrap_or(*mpne.times.last().unwrap_or(&40.0));
            let t_c_fb = mpne
                .times
                .iter()
                .zip(mpne.s_cartel_path.iter())
                .find(|(_, &sc)| sc <= 1e-3 * sp.s_cartel)
                .map(|(&t, _)| t)
                .unwrap_or(*mpne.times.last().unwrap_or(&40.0));
            salant_rows.push(SalantCfRow {
                label: String::from("MPNE Feedback (s_C=60%)"),
                cartel_share: sh,
                p0: mpne.prices[0],
                t_fringe: t_f_fb,
                t_cartel: t_c_fb,
                cartel_npv: mpne.cartel_npv,
                fringe_npv: mpne.fringe_npv,
            });
        }
    }

    Ok(CounterfactualRunResult {
        hotelling_rows,
        pindyck_rows,
        salant_rows,
        bvp_bs_rel_err,
        mpne_max_resid,
    })
}

fn print_latex_table_1(
    gbm_rows: &[GbmMcRow],
    trigger_true: f64,
    ou_rows: &[OuMcRow],
    power_cells: &[PowerCell],
) {
    println!("\n% === BEGIN LATEX TABLE 1 ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Monte Carlo Finite-Sample Performance: Bias, RMSE, 95\\% CI Coverage, Size, and Power ($R = {MC_REPS}$ Replications, Monthly $\\Delta t = 1/12$)}}");
    println!("\\label{{tab:mc_power_study}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{rrrrrrrrrr}}");
    println!("\\toprule");
    println!("\\multicolumn{{10}}{{l}}{{\\textit{{Panel A: Exact GBM MLE and Plug-In Dixit--Pindyck Entry Trigger ($\\alpha_0 = 0.04$, $\\sigma_0 = 0.30$, $P_I^* = {trigger_true:.4}$) }}}} \\\\");
    println!("\\midrule");
    println!("$T$ & \\multicolumn{{3}}{{c}}{{$\\hat{{\\alpha}}$ (Drift)}} & \\multicolumn{{3}}{{c}}{{$\\hat{{\\sigma}}$ (Volatility)}} & \\multicolumn{{3}}{{c}}{{$\\hat{{P}}_I^*$ (Delta-Method SE)}} \\\\");
    println!("\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}\\cmidrule(lr){{8-10}}");
    println!(" & Bias & RMSE & Cov95 & Bias & RMSE & Cov95 & Bias & RMSE & Cov95 \\\\");
    println!("\\midrule");
    for r in gbm_rows {
        println!(
            "{} & {:+.4} & {:.4} & {:.1}\\% & {:+.4} & {:.4} & {:.1}\\% & {:+.4} & {:.4} & {:.1}\\% \\\\",
            r.t_obs,
            r.alpha.bias,
            r.alpha.rmse,
            100.0 * r.alpha.coverage_95,
            r.sigma.bias,
            r.sigma.rmse,
            100.0 * r.sigma.coverage_95,
            r.trigger.bias,
            r.trigger.rmse,
            100.0 * r.trigger.coverage_95
        );
    }
    println!("\\midrule");
    println!("\\multicolumn{{10}}{{l}}{{\\textit{{Panel B: 1-Factor OU AR(1) MLE and Marriott--Pope Correction ($\\kappa_0 = 0.40$, $\\theta_0 = \\ln 50$, $\\sigma_0 = 0.30$) }}}} \\\\");
    println!("\\midrule");
    println!("$T$ & Valid & \\multicolumn{{3}}{{c}}{{$\\hat{{\\kappa}}_{{\\text{{MLE}}}}$}} & \\multicolumn{{2}}{{c}}{{$\\hat{{\\kappa}}_{{\\text{{MP}}}}$}} & \\multicolumn{{3}}{{c}}{{$\\hat{{\\sigma}}$ (OU)}} \\\\");
    println!("\\cmidrule(lr){{3-5}}\\cmidrule(lr){{6-7}}\\cmidrule(lr){{8-10}}");
    println!(" & (\\%) & Bias & RMSE & Cov95 & Bias & RMSE & Bias & RMSE & Cov95 \\\\");
    println!("\\midrule");
    for r in ou_rows {
        let valid_pct = 100.0 * (r.valid_n as f64) / (r.total_n as f64);
        println!(
            "{} & {:.1}\\% & {:+.4} & {:.4} & {:.1}\\% & {:+.4} & {:.4} & {:+.4} & {:.4} & {:.1}\\% \\\\",
            r.t_obs,
            valid_pct,
            r.kappa_mle.bias,
            r.kappa_mle.rmse,
            100.0 * r.kappa_mle.coverage_95,
            r.kappa_mp_bias,
            r.kappa_mp_rmse,
            r.sigma.bias,
            r.sigma.rmse,
            100.0 * r.sigma.coverage_95
        );
    }
    println!("\\midrule");
    println!("\\multicolumn{{10}}{{l}}{{\\textit{{Panel C: Rejection Rates (5\\% Nominal) for $H_0: \\kappa = 0$ (Hotelling Drift) vs.\\ Mean Reversion ($\\Delta y_t = c + \\beta y_{{t-1}} + \\varepsilon_t$)}}}} \\\\");
    println!("\\midrule");
    println!(" & \\multicolumn{{4}}{{c}}{{Naive Two-Sided $|t_{{\\text{{HAC}}}}| > 1.96$}} & & \\multicolumn{{4}}{{c}}{{Dickey--Fuller Left-Tail $t_{{\\text{{HAC}}}} < -2.86$}} \\\\");
    println!("\\cmidrule(lr){{2-5}}\\cmidrule(lr){{7-10}}");
    println!("$\\kappa_0$ & $T=60$ & $T=120$ & $T=240$ & $T=600$ & & $T=60$ & $T=120$ & $T=240$ & $T=600$ \\\\");
    println!("\\midrule");
    for &k_true in &POWER_KAPPAS {
        let mut naive = [0.0_f64; 4];
        let mut df = [0.0_f64; 4];
        for (i, &t_obs) in SAMPLE_SIZES.iter().enumerate() {
            if let Some(cell) = power_cells
                .iter()
                .find(|c| (c.kappa_true - k_true).abs() < 1e-12 && c.t_obs == t_obs)
            {
                naive[i] = 100.0 * cell.rej_naive_hac;
                df[i] = 100.0 * cell.rej_df_5pct;
            }
        }
        let label = if k_true == 0.0 {
            String::from("0.00 (Size)")
        } else {
            format!("{k_true:.2}")
        };
        println!(
            "{} & {:.1}\\% & {:.1}\\% & {:.1}\\% & {:.1}\\% & & {:.1}\\% & {:.1}\\% & {:.1}\\% & {:.1}\\% \\\\",
            label,
            naive[0], naive[1], naive[2], naive[3],
            df[0], df[1], df[2], df[3]
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]");
    println!("\\footnotesize");
    println!("\\item Notes: Generated by \\texttt{{examples/phd\\_replication.rs}} using \\texttt{{Xoshiro256StarStar}} jumped parallel substreams. Panel A uses Dixit--Pindyck parameters $\\rho = 0.08$, $\\delta = 0.04$, $C = 10$, $I = 100$. Panel B conditions on stationary AR(1) draws ($0 < \\hat{{\\phi}} < 1$); $\\hat{{\\kappa}}_{{\\text{{MP}}}} = -\\ln(\\hat{{\\phi}}_{{\\text{{MP}}}})/\\Delta t$. Panel C uses automatic Newey--West HAC lag selection $\\lfloor 4(n/100)^{{2/9}} \\rfloor$.");
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
    println!("% === END LATEX TABLE 1 ===");
}

fn print_latex_table_2(
    summaries: &[CommoditySummary],
    tin_ro: f64,
    tin_pde: f64,
    tin_pde_rel_err: f64,
    tin_lsmc_is: f64,
    tin_lsmc_oos: f64,
    tin_euro_call: f64,
) {
    println!("\n% === BEGIN LATEX TABLE 2 ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Empirical Calibration, Diagnostics, and Stylized Real-Options Hysteresis (World Bank Pink Sheet Exhaustible Slice)}}");
    println!("\\label{{tab:wb_empirical}}");
    println!("\\scriptsize");
    println!("\\begin{{tabular}}{{lrrrrrrrrr}}");
    println!("\\toprule");
    println!("\\multicolumn{{10}}{{l}}{{\\textit{{Panel A: Stochastic Process MLEs and Stationary Block Bootstrap ($B = 500$)}}}} \\\\");
    println!("\\midrule");
    println!("Commodity & $n$ & $\\hat{{\\alpha}}_{{\\text{{GBM}}}}$ & $\\hat{{\\sigma}}_{{\\text{{GBM}}}}$ & Boot 95\\% CI & $\\hat{{\\kappa}}_{{\\text{{OU}}}}$ & $t_{{1/2}}$ (yr) & LR ($p$) & $\\hat{{\\kappa}}_{{\\text{{SS}}}}$ & $\\hat{{\\rho}}_{{\\chi\\xi}}$ \\\\");
    println!("\\midrule");
    for s in summaries {
        let ou_k = s
            .ou_kappa
            .map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| String::from("n/a"));
        let ou_hl = s
            .ou_half_life
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| String::from("n/a"));
        let lr_str = match (s.ou_lr_stat, s.ou_lr_pval) {
            (Some(st), Some(pv)) => format!("{st:.2} ({pv:.3})"),
            _ => String::from("n/a"),
        };
        println!(
            "{} & {} & {:.3} & {:.3} & [{:.3}, {:.3}] & {} & {} & {} & {:.3} & {:.3} \\\\",
            latex_escape(&s.name),
            s.n_obs,
            s.gbm_alpha,
            s.gbm_sigma,
            s.boot_ci_sigma.0,
            s.boot_ci_sigma.1,
            ou_k,
            ou_hl,
            lr_str,
            s.ss_kappa,
            s.ss_rho
        );
    }
    println!("\\midrule");
    println!("\\multicolumn{{10}}{{l}}{{\\textit{{Panel B: Return Diagnostics, Mean-Reversion Inference, and Pre/Post-2004 Regime-Shift Test ($B = 2{{,}}000$)}}}} \\\\");
    println!("\\midrule");
    println!("Commodity & $\\hat{{\\beta}}_{{\\text{{MR}}}}$ & SE$_\\text{{Cl}}$ & SE$_\\text{{HC1}}$ & SE$_\\text{{HAC}}$ & SE$_\\text{{Clust}}$ & $t_{{\\text{{HAC}}}}$ & JB & LB $Q(12)$ & $\\Delta\\bar{{r}}$ ($p_{{\\text{{perm}}}}$) \\\\");
    println!("\\midrule");
    for s in summaries {
        println!(
            "{} & {:.4} & {:.4} & {:.4} & {:.4} & {:.4} & {:.2} & {:.1} & {:.1} & {:+.3} ({:.3}) \\\\",
            latex_escape(&s.name),
            s.mr_beta,
            s.mr_se_classical,
            s.mr_se_hc1,
            s.mr_se_hac,
            s.mr_se_cluster,
            s.mr_t_hac,
            s.jb_stat,
            s.lb_q12,
            s.perm_diff_ann,
            s.perm_pval
        );
    }
    println!("\\midrule");
    println!("\\multicolumn{{10}}{{l}}{{\\textit{{Panel C: Unit-Scale Real-Options Perpetual Entry and 4-Trigger Hysteresis (Normalized to Sample Mean $\\bar{{P}}$)}}}} \\\\");
    println!("\\midrule");
    println!("Commodity & Unit & $\\bar{{P}}$ & $P_I^{{*,\\text{{entry}}}}$ & $M_{{\\text{{opt}}}}$ & $P_A^*$ & $P_M^*$ & $P_R^*$ & $P_I^{{*,\\text{{hyst}}}}$ & Mothball \\\\");
    println!("\\midrule");
    for s in summaries {
        let mb = if s.mothball_active { "Yes" } else { "No" };
        println!(
            "{} & {} & {:.2} & {:.2} & {:.2}x & {:.2} & {:.2} & {:.2} & {:.2} & {} \\\\",
            latex_escape(&s.name),
            latex_escape(&s.unit),
            s.mean_price,
            s.ro_entry,
            s.ro_multiplier,
            s.hyst_pa,
            s.hyst_pm,
            s.hyst_pr,
            s.hyst_pi,
            mb
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]");
    println!("\\footnotesize");
    println!(
        "\\item Notes: Nominal monthly prices from \\texttt{{wb\\_pinksheet\\_exhaustible\\_slice.csv}}. Cluster SEs cluster by decade. Annualized regime-shift difference $\\Delta\\bar{{r}} = 12(\\bar{{r}}_{{\\ge 2004}} - \\bar{{r}}_{{<2004}})$. Real-options benchmark sets $\\rho = 0.08$, $\\delta = 0.04$, $\\sigma = \\hat{{\\sigma}}_{{\\text{{GBM}}}}$, $C = 0.65\\bar{{P}}$, $I = 5.0\\bar{{P}}$, $M = 0.15\\bar{{P}}$, $E_M = 0.40\\bar{{P}}$, $R_c = 1.20\\bar{{P}}$, $E_A = 0.50\\bar{{P}}$. Tin steady-state PDE trigger = {tin_pde:.6} vs.\\ analytical {tin_ro:.6} (rel.\\ err = {tin_pde_rel_err:.2e}). Tin 2F LSMC (2yr ATM call, 20k IS / 10k OOS): IS = {tin_lsmc_is:.2}, OOS = {tin_lsmc_oos:.2}, exact European call = {tin_euro_call:.2}."
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
    println!("% === END LATEX TABLE 2 ===");
}

fn print_latex_table_3(
    hotelling_rows: &[HotellingCfRow],
    pindyck_rows: &[PindyckCfRow],
    salant_rows: &[SalantCfRow],
    bvp_bs_rel_err: f64,
    mpne_max_resid: f64,
) {
    println!("\n% === BEGIN LATEX TABLE 3 ===");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Structural Policy Counterfactuals: Hotelling (1931), Pindyck (1978), and Salant (1976)}}");
    println!("\\label{{tab:policy_counterfactuals}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{llrrrr}}");
    println!("\\toprule");
    println!("\\multicolumn{{6}}{{l}}{{\\textit{{Panel A: Hotelling (1931) Tax, Backstop, Market Power, and Depletion ($S_0 = 100$, $r = 0.05$, $P = 120 - 2q$)}}}} \\\\");
    println!("\\midrule");
    println!("Scenario & Solver & $P(0)$ & $T^*$ & $S(T^*)$ & Present Value \\\\");
    println!("\\midrule");
    for r in hotelling_rows {
        println!(
            "{} & {} & {:.4} & {:.4} & {:.4} & {:.2} \\\\",
            latex_escape(&r.label),
            latex_escape(&r.solver),
            r.p0,
            r.t_star,
            r.s_term,
            r.pv
        );
    }
    println!("\\midrule");
    println!("\\multicolumn{{6}}{{l}}{{\\textit{{Panel B: Pindyck (1978) Exploration Subsidy ($R_0 = 8$, $T = 50$, 4D Pontryagin BVP)}}}} \\\\");
    println!("\\midrule");
    println!(
        "Scenario & U-Shaped? & $P(0)$ & $P_{{\\min}}$ & $t(P_{{\\min}})$ & Present Value \\\\"
    );
    println!("\\midrule");
    for r in pindyck_rows {
        let u_str = if r.is_u_shaped { "Yes" } else { "No" };
        println!(
            "{} & {} & {:.4} & {:.4} & {:.4} & {:.2} \\\\",
            latex_escape(&r.label),
            u_str,
            r.p0,
            r.p_min,
            r.t_pmin,
            r.pv
        );
    }
    println!("\\midrule");
    println!("\\multicolumn{{6}}{{l}}{{\\textit{{Panel C: Salant (1976) Cartel--Fringe Equilibrium ($S_C + S_F = 1{{,}}000$, $c_C = c_F = 10$, $P = 100 - Q$)}}}} \\\\");
    println!("\\midrule");
    println!(
        "Regime / Share & $S_C/(S_C+S_F)$ & $P(0)$ & $T_F$ & $T_C$ & Cartel / Fringe NPV \\\\"
    );
    println!("\\midrule");
    for r in salant_rows {
        println!(
            "{} & {:.0}\\% & {:.4} & {:.4} & {:.4} & {:.1} / {:.1} \\\\",
            latex_escape(&r.label),
            100.0 * r.cartel_share,
            r.p0,
            r.t_fringe,
            r.t_cartel,
            r.cartel_npv,
            r.fringe_npv
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}[flushleft]");
    println!("\\footnotesize");
    println!(
        "\\item Notes: Panel A verifies Pontryagin BVP vs.\\ analytical exhaustion parity at $\\bar{{P}}_B = 65$ (rel.\\ err = {bvp_bs_rel_err:.2e}). Panel B BVP transversality residual norms are $\\le 10^{{-10}}$. Panel C compares Open-Loop Nash (OLNE) against discrete-time Markov-Perfect feedback Nash (MPNE; max stage residual = {mpne_max_resid:.2e}, $T = 40$, $\\Delta t = 1$, $21 \\times 21$ grid)."
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
    println!("% === END LATEX TABLE 3 ===");
}

fn main() -> Result<()> {
    let total_start = Instant::now();
    let n_threads = default_threads();
    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wb_pinksheet_exhaustible_slice.csv");

    println!("=========================================================================");
    println!("hotelling-rs | Worked PhD Empirical Replication & Monte Carlo Power Study");
    println!(
        "Threads: {n_threads} | MC Reps: {MC_REPS} | Fixture: {}",
        fixture_path.display()
    );
    println!("=========================================================================");

    // Part I: Monte Carlo
    let t1 = Instant::now();
    let (gbm_rows, trigger_true) = run_experiment_1a(n_threads)?;
    let ou_rows = run_experiment_1b(n_threads);
    let power_cells = run_experiment_1c(n_threads);
    let mc_secs = t1.elapsed().as_secs_f64();

    println!("\n[Part I] Monte Carlo completed in {mc_secs:.3}s");
    println!("  Exp 1A (GBM MLE + Dixit-Pindyck P_I* = {trigger_true:.6}):");
    for r in &gbm_rows {
        println!(
            "    T={:3} | alpha bias={:+.4} rmse={:.4} cov={:.1}% | sigma bias={:+.4} rmse={:.4} cov={:.1}% | P_I* bias={:+.4} rmse={:.4} cov={:.1}%",
            r.t_obs,
            r.alpha.bias,
            r.alpha.rmse,
            100.0 * r.alpha.coverage_95,
            r.sigma.bias,
            r.sigma.rmse,
            100.0 * r.sigma.coverage_95,
            r.trigger.bias,
            r.trigger.rmse,
            100.0 * r.trigger.coverage_95
        );
    }

    println!("  Exp 1B (1F OU AR(1) MLE + Marriott-Pope, kappa_0 = 0.40):");
    for r in &ou_rows {
        println!(
            "    T={:3} (valid={:4}/{:4}) | kappa_MLE bias={:+.4} rmse={:.4} cov={:.1}% | kappa_MP bias={:+.4} rmse={:.4} | theta bias={:+.4} cov={:.1}% | sigma bias={:+.4} cov={:.1}%",
            r.t_obs,
            r.valid_n,
            r.total_n,
            r.kappa_mle.bias,
            r.kappa_mle.rmse,
            100.0 * r.kappa_mle.coverage_95,
            r.kappa_mp_bias,
            r.kappa_mp_rmse,
            r.theta.bias,
            100.0 * r.theta.coverage_95,
            r.sigma.bias,
            100.0 * r.sigma.coverage_95
        );
    }

    println!("  Exp 1C (Size & Power, 5% Nominal: Naive |t_HAC|>1.96 vs DF t_HAC<-2.86):");
    for &k_true in &POWER_KAPPAS {
        let mut s_naive = Vec::new();
        let mut s_df = Vec::new();
        for &t_obs in &SAMPLE_SIZES {
            if let Some(c) = power_cells
                .iter()
                .find(|c| (c.kappa_true - k_true).abs() < 1e-12 && c.t_obs == t_obs)
            {
                s_naive.push(format!("T={t_obs}:{:5.1}%", 100.0 * c.rej_naive_hac));
                s_df.push(format!("T={t_obs}:{:5.1}%", 100.0 * c.rej_df_5pct));
            }
        }
        println!(
            "    kappa={k_true:.2} | Naive [{}] | DF-2.86 [{}]",
            s_naive.join(" "),
            s_df.join(" ")
        );
    }

    // Part II: Empirical Calibration & Counterfactuals
    let t2 = Instant::now();
    let EmpiricalRunResult {
        summaries,
        tin_ro_trigger: tin_ro,
        tin_pde_trigger: tin_pde,
        tin_pde_rel_err,
        tin_lsmc_is,
        tin_lsmc_oos,
        tin_euro_call,
    } = run_empirical_calibration(&fixture_path, n_threads)?;
    let CounterfactualRunResult {
        hotelling_rows,
        pindyck_rows,
        salant_rows,
        bvp_bs_rel_err,
        mpne_max_resid,
    } = run_counterfactuals()?;
    let emp_secs = t2.elapsed().as_secs_f64();

    println!("\n[Part II] Empirical calibration & counterfactuals completed in {emp_secs:.3}s");
    for s in &summaries {
        let phi_diag = match (s.ou_phi_mle, s.ou_phi_mp) {
            (Some(pm), Some(pmp)) => format!("phi={pm:.4}->MP:{pmp:.4}"),
            _ => String::from("phi=n/a"),
        };
        println!(
            "  {:6} ({}..{}, n={:3}, mean={:8.2} {}): alpha={:+.4}, sigma={:.4} (se={:.4}, boot [{:.4}, {:.4}]), OU({phi_diag}), SS(k={:.3}, s_c={:.3}, s_x={:.3}, rho={:+.3}, LL={:.2}), MR(b={:+.4}, t_HAC={:.2}), DW={:.3}, JB={:.1}(p={:.3}), LB12={:.1}(p={:.3}), perm_p={:.3}, hyst=[{:.2}, {:.2}, {:.2}, {:.2}]",
            s.name,
            s.start_date,
            s.end_date,
            s.n_obs,
            s.mean_price,
            s.unit,
            s.gbm_alpha,
            s.gbm_sigma,
            s.gbm_se_sigma,
            s.boot_ci_sigma.0,
            s.boot_ci_sigma.1,
            s.ss_kappa,
            s.ss_sigma_chi,
            s.ss_sigma_xi,
            s.ss_rho,
            s.ss_ll,
            s.mr_beta,
            s.mr_t_hac,
            s.dw_stat,
            s.jb_stat,
            s.jb_pval,
            s.lb_q12,
            s.lb_pval,
            s.perm_pval,
            s.hyst_pa,
            s.hyst_pm,
            s.hyst_pr,
            s.hyst_pi
        );
    }
    println!(
        "  Tin verification: analytical P_I*={tin_ro:.6}, steady-state PDE={tin_pde:.6} (rel_err={tin_pde_rel_err:.2e})"
    );
    println!(
        "  Tin 2F LSMC (2yr ATM call): IS={tin_lsmc_is:.4}, OOS={tin_lsmc_oos:.4}, exact Euro={tin_euro_call:.4}"
    );
    println!("  Hotelling BVP vs Analytical backstop P_B=65 rel_err={bvp_bs_rel_err:.2e}");
    for r in &pindyck_rows {
        println!(
            "  Pindyck {:34}: P(0)={:.4}, P_min={:.4} at t={:.4}, U-shaped={}, PV={:.2}, resid={:.2e}",
            r.label, r.p0, r.p_min, r.t_pmin, r.is_u_shaped, r.pv, r.residual
        );
    }
    println!("  Salant MPNE max stage residual={mpne_max_resid:.2e}");
    for r in &salant_rows {
        println!(
            "  Salant {:24}: P(0)={:.4}, T_F={:.4}, T_C={:.4}, NPV_C={:.2}, NPV_F={:.2}",
            r.label, r.p0, r.t_fringe, r.t_cartel, r.cartel_npv, r.fringe_npv
        );
    }

    // Publication-ready LaTeX tables
    print_latex_table_1(&gbm_rows, trigger_true, &ou_rows, &power_cells);
    print_latex_table_2(
        &summaries,
        tin_ro,
        tin_pde,
        tin_pde_rel_err,
        tin_lsmc_is,
        tin_lsmc_oos,
        tin_euro_call,
    );
    print_latex_table_3(
        &hotelling_rows,
        &pindyck_rows,
        &salant_rows,
        bvp_bs_rel_err,
        mpne_max_resid,
    );

    println!(
        "\nTotal runtime: {:.3}s",
        total_start.elapsed().as_secs_f64()
    );
    Ok(())
}
