//! Zero-dependency production command-line interface for `hotelling-core`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use hotelling_core::calibration::{
    compute_series_diagnostics, estimate_gbm_mle, estimate_ou_mle, estimate_schwartz_smith_kalman,
    likelihood_ratio_test, permutation_test_regime_shift_parallel,
    stationary_block_bootstrap_gbm_parallel, stationary_block_bootstrap_ou_parallel,
    test_hotelling_mean_reversion, SchwartzSmithCalibrationConfig,
};
use hotelling_core::hotelling::{
    solve_hotelling_analytical, solve_hotelling_bvp, solve_hotelling_chebyshev,
    solve_hotelling_vfi, DemandSpec, ExtractionCostSpec, HotellingChebyshevConfig, HotellingParams,
    HotellingVfiConfig, MarketStructure,
};
use hotelling_core::io::{
    list_pinksheet_commodities, load_pinksheet_series, load_pinksheet_series_auto, CommoditySeries,
    CsvTable, JsonValue,
};
use hotelling_core::lsmc::{
    schwartz_smith_european_call, solve_lsmc_schwartz_smith, LsmcConfig, RealOptionPayoffSpec,
    RegressionBasis, SchwartzSmithParams,
};
use hotelling_core::pde::{
    solve_crank_nicolson_free_boundary, solve_steady_state_free_boundary, LcpMethod, PdeGridConfig,
    PdeOptionSpec, PdeProcess, SteadyStatePdeConfig,
};
use hotelling_core::pindyck::{solve_pindyck_bvp, PindyckBvpConfig, PindyckParams};
use hotelling_core::real_options::{
    solve_entry_exit, solve_hysteresis_four_trigger, solve_perpetual_entry, AbandonmentMode,
    EntryExitParams, GbmOptionParams, HysteresisParams,
};
use hotelling_core::rng::Xoshiro256StarStar;
use hotelling_core::salant::{
    solve_salant_mpne, solve_salant_olne, SalantMpneConfig, SalantParams,
};
use hotelling_core::{HotellingError, Result};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!(
        "hotelling {VERSION} — Exhaustible Resource Dynamics, Real Options & OPEC Oligopoly (Pure Base Rust)

USAGE:
    hotelling <SUBCOMMAND> [OPTIONS]

PRODUCTION SUBCOMMANDS:
    estimate       Estimate GBM/OU/Schwartz-Smith, bootstrap, permutation & real options on CSV
                   Options: --input <csv> [--output <json>] [--threads N] [--commodity <name>]
                            [--paths N] [--bootstrap N] [--permutations N] [--dt <years>]
    parity         Run full exact parity suite across all solvers + input CSV, emit JSON
                   Options: --input <csv> [--output <json>] [--threads N] [--commodity <name>]
    bench          Run cold + warm end-to-end timing benchmark, report median ms + estimates
                   Options: --input <csv> [--runs 3] [--threads N] [--output <json>]
                            [--paths 50000] [--commodity <name>]
    demo           Run self-contained synthetic energy-economics walkthrough

DOMAIN SUBCOMMANDS:
    hotelling      Hotelling (1931) exhaustible extraction (analytical, BVP, VFI, Chebyshev)
    pindyck        Pindyck (1978) joint extraction & exploration (4D Pontryagin BVP)
    real-options   Dixit-Pindyck (1994) analytical GBM triggers (entry & 4-trigger hysteresis)
    pde            Crank-Nicolson & steady-state Chebyshev free-boundary PDE solver
    lsmc           2-factor Schwartz-Smith parallel Longstaff-Schwartz Monte Carlo
    salant         Salant (1976) OPEC dominant-firm competitive-fringe Nash equilibrium
    calibrate      Calibrate GBM / OU / Schwartz-Smith to World Bank Pink Sheet CSV
    benchmark      Run legacy single-pass parity & scale benchmark suite

GLOBAL OPTIONS:
    -h, --help     Print this help message
    -V, --version  Print version information
    --json         Emit structured JSON output"
    );
}

struct CliFlags {
    flags: BTreeMap<String, String>,
    switches: Vec<String>,
}

impl CliFlags {
    fn parse(raw: &[String]) -> Result<Self> {
        let mut flags = BTreeMap::new();
        let mut switches = Vec::new();
        let mut idx = 0usize;
        while idx < raw.len() {
            let tok = &raw[idx];
            if let Some(stripped) = tok.strip_prefix("--") {
                if let Some((k, v)) = stripped.split_once('=') {
                    flags.insert(k.to_string(), v.to_string());
                    idx += 1;
                } else if idx + 1 < raw.len() && !raw[idx + 1].starts_with("--") {
                    flags.insert(stripped.to_string(), raw[idx + 1].clone());
                    idx += 2;
                } else {
                    switches.push(stripped.to_string());
                    idx += 1;
                }
            } else if tok == "-i" && idx + 1 < raw.len() {
                flags.insert(String::from("input"), raw[idx + 1].clone());
                idx += 2;
            } else if tok == "-o" && idx + 1 < raw.len() {
                flags.insert(String::from("output"), raw[idx + 1].clone());
                idx += 2;
            } else if tok == "-h" {
                switches.push(String::from("help"));
                idx += 1;
            } else if tok == "-V" {
                switches.push(String::from("version"));
                idx += 1;
            } else {
                return Err(HotellingError::invalid_param(
                    "cli_arg",
                    format!("unexpected positional argument `{tok}`"),
                ));
            }
        }
        Ok(Self { flags, switches })
    }

    fn has_switch(&self, name: &str) -> bool {
        self.switches.iter().any(|s| s == name) || self.flags.contains_key(name)
    }

    fn get_f64(&self, key: &str, default: f64) -> Result<f64> {
        match self.flags.get(key) {
            Some(v) => v.parse::<f64>().map_err(|_| {
                HotellingError::invalid_param(key, format!("expected f64, got `{v}`"))
            }),
            None => Ok(default),
        }
    }

    fn get_opt_f64(&self, key: &str) -> Result<Option<f64>> {
        match self.flags.get(key) {
            Some(v) => v.parse::<f64>().map(Some).map_err(|_| {
                HotellingError::invalid_param(key, format!("expected f64, got `{v}`"))
            }),
            None => Ok(None),
        }
    }

    fn get_usize(&self, key: &str, default: usize) -> Result<usize> {
        match self.flags.get(key) {
            Some(v) => v.parse::<usize>().map_err(|_| {
                HotellingError::invalid_param(key, format!("expected usize, got `{v}`"))
            }),
            None => Ok(default),
        }
    }

    fn get_u64(&self, key: &str, default: u64) -> Result<u64> {
        match self.flags.get(key) {
            Some(v) => v.parse::<u64>().map_err(|_| {
                HotellingError::invalid_param(key, format!("expected u64, got `{v}`"))
            }),
            None => Ok(default),
        }
    }

    fn get_str(&self, key: &str) -> Option<&str> {
        self.flags.get(key).map(String::as_str)
    }
}

fn resolve_threads(requested: usize) -> usize {
    if requested == 0 {
        thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
    } else {
        requested.max(1)
    }
}

fn emit_output(json_mode: bool, value: &JsonValue, text_fn: impl FnOnce()) -> Result<()> {
    if json_mode {
        println!("{}", value.to_pretty_string(2)?);
    } else {
        text_fn();
    }
    Ok(())
}

fn write_json_output(out_path: Option<&str>, value: &JsonValue, print_stdout: bool) -> Result<()> {
    let rendered = value.to_pretty_string(2)?;
    if let Some(path_str) = out_path {
        let path = Path::new(path_str);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| HotellingError::IoError {
                    context: path_str.to_string(),
                    message: e.to_string(),
                })?;
            }
        }
        let mut content = rendered.clone();
        content.push('\n');
        fs::write(path, content).map_err(|e| HotellingError::IoError {
            context: path_str.to_string(),
            message: e.to_string(),
        })?;
    }
    if print_stdout {
        println!("{rendered}");
    }
    Ok(())
}

fn parse_market(s: Option<&str>) -> Result<MarketStructure> {
    match s.unwrap_or("competitive").to_ascii_lowercase().as_str() {
        "competitive" | "comp" | "planner" => Ok(MarketStructure::Competitive),
        "monopoly" | "mon" => Ok(MarketStructure::Monopoly),
        other => Err(HotellingError::invalid_param(
            "market",
            format!("expected `competitive` or `monopoly`, got `{other}`"),
        )),
    }
}

fn resolve_default_pinksheet_path(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(PathBuf::from(p));
    }
    if let Ok(dir) = env::var("REAL_DATA_DIR") {
        let cand = PathBuf::from(dir).join("wb_energy_commodities_real.csv");
        if cand.exists() {
            return Some(cand);
        }
    }
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../hotelling-core/tests/fixtures/wb_pinksheet_exhaustible_slice.csv");
    if fixture.exists() {
        return Some(fixture);
    }
    None
}

/// Load a commodity price series from either a canonical World Bank Pink Sheet CSV
/// (`freq,variant,date,commodity,unit,value`) or a generic price CSV with one of
/// `value`, `price`, `spot`, `close`, or `y`.
fn load_input_series(
    path: &Path,
    commodity_opt: Option<&str>,
    dt_override: Option<f64>,
) -> Result<CommoditySeries> {
    if let Ok(mut series) = load_pinksheet_series_auto(path, commodity_opt) {
        if let Some(dt) = dt_override {
            HotellingError::check_positive("dt", dt)?;
            series.dt_years = dt;
        }
        return Ok(series);
    }

    let table = CsvTable::from_path(path)?;
    let price_col = ["value", "price", "spot", "close", "y"]
        .iter()
        .find(|&&name| table.col_index(name).is_some())
        .copied()
        .ok_or_else(|| {
            HotellingError::invalid_param(
                "input",
                "CSV must use Pink Sheet schema or contain a `value`/`price`/`spot`/`close`/`y` column",
            )
        })?;
    let raw_prices = table.f64_column(price_col)?;
    let dates = if table.col_index("date").is_some() {
        table.string_column("date")?
    } else {
        (0..raw_prices.len()).map(|i| i.to_string()).collect()
    };
    let mut prices = Vec::with_capacity(raw_prices.len());
    let mut kept_dates = Vec::with_capacity(raw_prices.len());
    for (p, d) in raw_prices.into_iter().zip(dates) {
        if p.is_finite() && p > 0.0 {
            prices.push(p);
            kept_dates.push(d);
        }
    }
    if prices.is_empty() {
        return Err(HotellingError::EmptySeries {
            name: path.display().to_string(),
        });
    }
    let dt_years = match dt_override {
        Some(dt) => HotellingError::check_positive("dt", dt)?,
        None => 1.0 / 12.0,
    };
    Ok(CommoditySeries {
        commodity: commodity_opt.unwrap_or(price_col).to_string(),
        unit: String::from("price_units"),
        freq: String::from("custom"),
        variant: String::from("input"),
        dates: kept_dates,
        prices,
        dt_years,
    })
}

fn decade_clusters_from_dates(dates: &[String]) -> Option<Vec<i64>> {
    let mut out = Vec::with_capacity(dates.len());
    for d in dates {
        if d.len() >= 4 {
            if let Ok(year) = d[0..4].parse::<i64>() {
                out.push(year / 10);
                continue;
            }
        }
        return None;
    }
    let mut distinct = out.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() >= 2 {
        Some(out)
    } else {
        None
    }
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn opt_num(v: Option<f64>) -> JsonValue {
    v.map_or(JsonValue::Null, JsonValue::Number)
}

fn cmd_estimate(opts: &CliFlags) -> Result<()> {
    let t0 = Instant::now();
    let input_path = resolve_default_pinksheet_path(opts.get_str("input").or_else(|| opts.get_str("csv")))
        .ok_or_else(|| {
            HotellingError::invalid_param(
                "input",
                "provide `--input <csv>` or set `$REAL_DATA_DIR` containing `wb_energy_commodities_real.csv`",
            )
        })?;
    let threads = resolve_threads(opts.get_usize("threads", 0)?);
    let lsmc_paths = opts.get_usize("paths", 20_000)?;
    let boot_reps = opts.get_usize("bootstrap", 1_000)?;
    let perm_reps = opts.get_usize("permutations", 1_000)?;
    let dt_override = opts.get_opt_f64("dt")?;

    let series = load_input_series(&input_path, opts.get_str("commodity"), dt_override)?;
    let clusters = decade_clusters_from_dates(&series.dates);

    let gbm = estimate_gbm_mle(&series.prices, series.dt_years)?;
    let ou_res = estimate_ou_mle(&series.prices, series.dt_years).ok();
    let ss = estimate_schwartz_smith_kalman(
        &series.prices,
        &SchwartzSmithCalibrationConfig {
            dt_years: series.dt_years,
            fixed_obs_noise: Some(0.0),
            ..SchwartzSmithCalibrationConfig::default()
        },
    )?;
    let mr = test_hotelling_mean_reversion(&series.prices, 0, clusters.as_deref())?;
    let diag = compute_series_diagnostics(&ss.standardized_innovations, 12)?;
    let lr_ou_vs_ss = match ou_res {
        Some(ref ou) => Some(likelihood_ratio_test(
            ou.log_likelihood,
            ss.log_likelihood,
            2,
        )?),
        None => None,
    };

    let boot_gbm = stationary_block_bootstrap_gbm_parallel(
        &series.prices,
        series.dt_years,
        boot_reps,
        9.0,
        2026,
        threads,
    )?;
    let boot_ou = if ou_res.is_some() {
        stationary_block_bootstrap_ou_parallel(
            &series.prices,
            series.dt_years,
            boot_reps,
            9.0,
            2027,
            threads,
        )
        .ok()
    } else {
        None
    };

    let mut log_rets = Vec::with_capacity(series.prices.len().saturating_sub(1));
    for w in series.prices.windows(2) {
        log_rets.push((w[1] / w[0]).ln());
    }
    let split = log_rets.len() / 2;
    let perm = if split >= 3 && log_rets.len() - split >= 3 {
        Some(permutation_test_regime_shift_parallel(
            &log_rets[..split],
            &log_rets[split..],
            perm_reps,
            2028,
            threads,
        )?)
    } else {
        None
    };

    let p_last = *series.prices.last().unwrap_or(&100.0);
    let dp_trigger = solve_perpetual_entry(&GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: gbm.sigma,
        operating_cost: 0.5 * p_last,
        investment_cost: 5.0 * p_last,
    })?;

    let ss_opt_params = SchwartzSmithParams {
        kappa: ss.kappa,
        sigma_chi: ss.sigma_chi,
        lambda_chi: 0.0,
        mu_xi: ss.mu_xi,
        sigma_xi: ss.sigma_xi,
        lambda_xi: 0.0,
        rho_chi_xi: ss.rho_chi_xi.clamp(-0.99, 0.99),
        r: 0.05,
        chi0: *ss.filtered_chi.last().unwrap_or(&0.0),
        xi0: *ss.filtered_xi.last().unwrap_or(&p_last.ln()),
    };
    let lsmc = solve_lsmc_schwartz_smith(
        &ss_opt_params,
        &RealOptionPayoffSpec::AmericanSpotCall {
            strike: ss_opt_params.spot0(),
        },
        &LsmcConfig {
            n_paths: lsmc_paths,
            n_steps: 40,
            horizon: 3.0,
            antithetic: true,
            basis: RegressionBasis::ChebyshevTotalDegree(3),
            ridge_lambda: 1e-12,
            seed: 42,
            n_threads: threads,
            n_oos_paths: (lsmc_paths / 2).max(1000),
        },
    )?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut ou_fields = vec![(
        String::from("stationary"),
        JsonValue::Bool(ou_res.is_some()),
    )];
    if let Some(ref ou) = ou_res {
        ou_fields.push((String::from("kappa"), JsonValue::Number(ou.kappa)));
        ou_fields.push((String::from("theta"), JsonValue::Number(ou.theta)));
        ou_fields.push((String::from("sigma"), JsonValue::Number(ou.sigma)));
        ou_fields.push((
            String::from("half_life_years"),
            JsonValue::Number(ou.half_life_years),
        ));
        ou_fields.push((String::from("phi_mle"), JsonValue::Number(ou.phi_mle)));
        ou_fields.push((
            String::from("phi_bias_corrected"),
            JsonValue::Number(ou.phi_bias_corrected),
        ));
        ou_fields.push((String::from("se_kappa"), JsonValue::Number(ou.se_kappa)));
        ou_fields.push((String::from("se_theta"), JsonValue::Number(ou.se_theta)));
        ou_fields.push((String::from("se_sigma"), JsonValue::Number(ou.se_sigma)));
        ou_fields.push((
            String::from("log_likelihood"),
            JsonValue::Number(ou.log_likelihood),
        ));
        ou_fields.push((String::from("aic"), JsonValue::Number(ou.aic)));
        ou_fields.push((String::from("bic"), JsonValue::Number(ou.bic)));
    }

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("estimate")),
        ),
        (
            String::from("input"),
            JsonValue::String(input_path.display().to_string()),
        ),
        (
            String::from("commodity"),
            JsonValue::String(series.commodity.clone()),
        ),
        (String::from("unit"), JsonValue::String(series.unit.clone())),
        (
            String::from("n_observations"),
            JsonValue::Number(series.len() as f64),
        ),
        (
            String::from("date_start"),
            JsonValue::String(series.dates.first().cloned().unwrap_or_default()),
        ),
        (
            String::from("date_end"),
            JsonValue::String(series.dates.last().cloned().unwrap_or_default()),
        ),
        (
            String::from("n_threads_used"),
            JsonValue::Number(lsmc.n_threads_used as f64),
        ),
        (
            String::from("gbm"),
            JsonValue::Object(vec![
                (String::from("alpha"), JsonValue::Number(gbm.alpha)),
                (String::from("sigma"), JsonValue::Number(gbm.sigma)),
                (String::from("se_alpha"), JsonValue::Number(gbm.se_alpha)),
                (String::from("se_sigma"), JsonValue::Number(gbm.se_sigma)),
                (
                    String::from("bootstrap_se_alpha"),
                    JsonValue::Number(boot_gbm.std_errors[0]),
                ),
                (
                    String::from("bootstrap_se_sigma"),
                    JsonValue::Number(boot_gbm.std_errors[1]),
                ),
                (
                    String::from("ci95_sigma_lo"),
                    JsonValue::Number(boot_gbm.ci_lower_95[1]),
                ),
                (
                    String::from("ci95_sigma_hi"),
                    JsonValue::Number(boot_gbm.ci_upper_95[1]),
                ),
                (
                    String::from("log_likelihood"),
                    JsonValue::Number(gbm.log_likelihood),
                ),
                (String::from("aic"), JsonValue::Number(gbm.aic)),
                (String::from("bic"), JsonValue::Number(gbm.bic)),
            ]),
        ),
        (String::from("ou"), JsonValue::Object(ou_fields)),
        (
            String::from("ou_bootstrap_se_kappa"),
            opt_num(boot_ou.as_ref().map(|b| b.std_errors[0])),
        ),
        (
            String::from("schwartz_smith"),
            JsonValue::Object(vec![
                (String::from("kappa"), JsonValue::Number(ss.kappa)),
                (String::from("mu_xi"), JsonValue::Number(ss.mu_xi)),
                (String::from("sigma_chi"), JsonValue::Number(ss.sigma_chi)),
                (String::from("sigma_xi"), JsonValue::Number(ss.sigma_xi)),
                (String::from("rho_chi_xi"), JsonValue::Number(ss.rho_chi_xi)),
                (String::from("se_kappa"), JsonValue::Number(ss.se_kappa)),
                (String::from("se_mu_xi"), JsonValue::Number(ss.se_mu_xi)),
                (
                    String::from("se_sigma_chi"),
                    JsonValue::Number(ss.se_sigma_chi),
                ),
                (
                    String::from("se_sigma_xi"),
                    JsonValue::Number(ss.se_sigma_xi),
                ),
                (
                    String::from("se_rho_chi_xi"),
                    JsonValue::Number(ss.se_rho_chi_xi),
                ),
                (
                    String::from("log_likelihood"),
                    JsonValue::Number(ss.log_likelihood),
                ),
                (String::from("aic"), JsonValue::Number(ss.aic)),
                (String::from("bic"), JsonValue::Number(ss.bic)),
            ]),
        ),
        (
            String::from("mean_reversion_test"),
            JsonValue::Object(vec![
                (String::from("intercept"), JsonValue::Number(mr.intercept)),
                (String::from("slope_beta"), JsonValue::Number(mr.slope_beta)),
                (
                    String::from("se_classical"),
                    JsonValue::Number(mr.se_classical),
                ),
                (String::from("se_hc1"), JsonValue::Number(mr.se_hc1)),
                (
                    String::from("se_newey_west"),
                    JsonValue::Number(mr.se_newey_west),
                ),
                (String::from("se_cluster"), opt_num(mr.se_cluster)),
                (String::from("t_stat_hac"), JsonValue::Number(mr.t_stat_hac)),
                (
                    String::from("p_value_hac"),
                    JsonValue::Number(mr.p_value_hac),
                ),
                (String::from("r_squared"), JsonValue::Number(mr.r_squared)),
            ]),
        ),
        (
            String::from("diagnostics"),
            JsonValue::Object(vec![
                (
                    String::from("jarque_bera_stat"),
                    JsonValue::Number(diag.jarque_bera_stat),
                ),
                (
                    String::from("jarque_bera_p_value"),
                    JsonValue::Number(diag.jarque_bera_p_value),
                ),
                (
                    String::from("ljung_box_q12"),
                    JsonValue::Number(diag.ljung_box_q),
                ),
                (
                    String::from("ljung_box_p_value"),
                    JsonValue::Number(diag.ljung_box_p_value),
                ),
                (
                    String::from("durbin_watson"),
                    JsonValue::Number(diag.durbin_watson),
                ),
                (
                    String::from("lr_ou_vs_ss_stat"),
                    opt_num(lr_ou_vs_ss.as_ref().map(|x| x.lr_stat)),
                ),
                (
                    String::from("lr_ou_vs_ss_p_value"),
                    opt_num(lr_ou_vs_ss.as_ref().map(|x| x.p_value)),
                ),
                (
                    String::from("regime_perm_diff"),
                    opt_num(perm.as_ref().map(|p| p.observed_diff)),
                ),
                (
                    String::from("regime_perm_p_value"),
                    opt_num(perm.as_ref().map(|p| p.p_value_permutation)),
                ),
            ]),
        ),
        (
            String::from("calibrated_real_options"),
            JsonValue::Object(vec![
                (String::from("spot_last"), JsonValue::Number(p_last)),
                (
                    String::from("dp_entry_trigger"),
                    JsonValue::Number(dp_trigger.entry_trigger),
                ),
                (
                    String::from("dp_marshallian_trigger"),
                    JsonValue::Number(dp_trigger.marshallian_trigger),
                ),
                (
                    String::from("dp_option_multiplier"),
                    JsonValue::Number(dp_trigger.option_multiplier),
                ),
                (
                    String::from("lsmc_american_call_is"),
                    JsonValue::Number(lsmc.value_in_sample),
                ),
                (
                    String::from("lsmc_se_is"),
                    JsonValue::Number(lsmc.se_in_sample),
                ),
                (
                    String::from("lsmc_american_call_oos"),
                    opt_num(lsmc.value_out_of_sample),
                ),
                (String::from("lsmc_se_oos"), opt_num(lsmc.se_out_of_sample)),
                (
                    String::from("lsmc_paths"),
                    JsonValue::Number(lsmc.n_paths_used as f64),
                ),
            ]),
        ),
        (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
    ]);

    write_json_output(opts.get_str("output"), &obj, true)
}

fn cmd_parity(opts: &CliFlags) -> Result<()> {
    let t0 = Instant::now();
    let threads = resolve_threads(opts.get_usize("threads", 0)?);
    let input_path = resolve_default_pinksheet_path(opts.get_str("input").or_else(|| opts.get_str("csv")))
        .ok_or_else(|| {
            HotellingError::invalid_param(
                "input",
                "provide `--input <csv>` or set `$REAL_DATA_DIR` containing `wb_energy_commodities_real.csv`",
            )
        })?;
    let dt_override = opts.get_opt_f64("dt")?;

    // 1. Hotelling (1931) analytical, BVP, Chebyshev HJB, and 100-period VFI
    let h_comp = HotellingParams {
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
    let h_mon = HotellingParams {
        market: MarketStructure::Monopoly,
        ..h_comp
    };
    let h_ana_c = solve_hotelling_analytical(&h_comp, 101)?;
    let h_ana_m = solve_hotelling_analytical(&h_mon, 101)?;
    let h_bvp_c = solve_hotelling_bvp(&h_comp, 500, 1e-12)?;
    let h_cheb_c = solve_hotelling_chebyshev(
        &h_comp,
        &HotellingChebyshevConfig {
            n_nodes: 48,
            s_min: 1.0,
            s_max: 100.0,
            dt: 0.25,
            continuous_hjb: true,
            tol: 1e-12,
            max_iter: 80,
        },
    )?;
    let h_vfi_c = solve_hotelling_vfi(
        &h_comp,
        &HotellingVfiConfig {
            horizon_periods: 100,
            dt: 0.15,
            n_stock_grid: 201,
            infinite_horizon: false,
            ..HotellingVfiConfig::default()
        },
    )?;
    let cheb_v_s0 = h_cheb_c.basis.eval(&h_cheb_c.coefficients, 100.0)?;
    let cheb_rent_s0 = h_cheb_c.basis.eval_deriv(&h_cheb_c.coefficients, 100.0)?;

    // 2. Pindyck (1978) 4D Hermite-Simpson BVP
    let p_params = PindyckParams {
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
    let p_traj = solve_pindyck_bvp(
        &p_params,
        &PindyckBvpConfig {
            horizon: 50.0,
            n_steps: 500,
            tol: 1e-10,
            max_iter: 100,
        },
    )?;

    // 3. Dixit-Pindyck (1994) analytical triggers
    let gbm_opt = GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        investment_cost: 100.0,
    };
    let dp_entry = solve_perpetual_entry(&gbm_opt)?;
    let dp_perm = solve_entry_exit(&EntryExitParams {
        gbm: gbm_opt,
        exit_cost: 10.0,
        mode: AbandonmentMode::Permanent,
    })?;
    let dp_rev = solve_entry_exit(&EntryExitParams {
        gbm: gbm_opt,
        exit_cost: 10.0,
        mode: AbandonmentMode::ReversibleDixit1989,
    })?;
    let dp_hyst = solve_hysteresis_four_trigger(&HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        maintenance_cost: 2.0,
        investment_cost: 100.0,
        mothball_cost: 5.0,
        reactivation_cost: 20.0,
        abandonment_cost: 5.0,
    })?;

    // 4. Free-boundary PDEs: Steady-state Chebyshev (entry + abandon) & CN 200x1000
    let pde_proc = PdeProcess::Gbm {
        rho: gbm_opt.rho,
        delta: gbm_opt.delta,
        sigma: gbm_opt.sigma,
    };
    let ss_entry = solve_steady_state_free_boundary(
        &pde_proc,
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: gbm_opt.operating_cost,
            investment_cost: gbm_opt.investment_cost,
        },
        &SteadyStatePdeConfig {
            far_field_x: (dp_entry.entry_trigger * 0.01).ln(),
            n_nodes: 36,
            tol: 1e-13,
            max_iter: 100,
        },
    )?;
    let ss_ab = solve_steady_state_free_boundary(
        &pde_proc,
        &PdeOptionSpec::PerpetualFlowAbandon {
            operating_cost: gbm_opt.operating_cost,
            exit_cost: 10.0,
        },
        &SteadyStatePdeConfig {
            far_field_x: (dp_perm.exit_trigger * 100.0).ln(),
            n_nodes: 36,
            tol: 1e-13,
            max_iter: 100,
        },
    )?;
    let cn_entry = solve_crank_nicolson_free_boundary(
        &pde_proc,
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: gbm_opt.operating_cost,
            investment_cost: gbm_opt.investment_cost,
        },
        &PdeGridConfig {
            x_min: (dp_entry.entry_trigger * 0.02).ln(),
            x_max: (dp_entry.entry_trigger * 4.0).ln(),
            n_x: 200,
            horizon: 100.0,
            n_tau: 1_000,
            theta: 0.5,
            rannacher_steps: 4,
            lcp_method: LcpMethod::BrennanSchwartz,
        },
    )?;

    // 5. 2-Factor Schwartz-Smith LSMC vs exact European call lower bound
    let ss_mc_params = SchwartzSmithParams {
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
    let strike = ss_mc_params.spot0();
    let euro_exact = schwartz_smith_european_call(&ss_mc_params, strike, 3.0)?;
    let lsmc_paths = opts.get_usize("paths", 50_000)?;
    let lsmc = solve_lsmc_schwartz_smith(
        &ss_mc_params,
        &RealOptionPayoffSpec::AmericanSpotCall { strike },
        &LsmcConfig {
            n_paths: lsmc_paths,
            n_steps: 50,
            horizon: 3.0,
            antithetic: true,
            basis: RegressionBasis::ChebyshevTotalDegree(3),
            ridge_lambda: 1e-12,
            seed: 42,
            n_threads: threads,
            n_oos_paths: (lsmc_paths * 2 / 5).max(2_000),
        },
    )?;

    // 6. Salant (1976) OPEC dominant-firm competitive-fringe OLNE
    let salant = solve_salant_olne(
        &SalantParams {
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
        },
        101,
    )?;

    // 7. Empirical World Bank Pink Sheet parity on --input
    let series = load_input_series(&input_path, opts.get_str("commodity"), dt_override)?;
    let clusters = decade_clusters_from_dates(&series.dates);
    let gbm_emp = estimate_gbm_mle(&series.prices, series.dt_years)?;
    let ou_emp = estimate_ou_mle(&series.prices, series.dt_years).ok();
    let ss_emp = estimate_schwartz_smith_kalman(
        &series.prices,
        &SchwartzSmithCalibrationConfig {
            dt_years: series.dt_years,
            fixed_obs_noise: Some(0.0),
            ..SchwartzSmithCalibrationConfig::default()
        },
    )?;
    let mr_emp = test_hotelling_mean_reversion(&series.prices, 0, clusters.as_deref())?;
    let diag_emp = compute_series_diagnostics(&ss_emp.standardized_innovations, 12)?;
    let lr_emp = match ou_emp {
        Some(ref ou) => Some(likelihood_ratio_test(
            ou.log_likelihood,
            ss_emp.log_likelihood,
            2,
        )?),
        None => None,
    };
    let boot_emp = stationary_block_bootstrap_gbm_parallel(
        &series.prices,
        series.dt_years,
        500,
        9.0,
        2026,
        threads,
    )?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut ou_obj = vec![(
        String::from("stationary"),
        JsonValue::Bool(ou_emp.is_some()),
    )];
    if let Some(ref ou) = ou_emp {
        ou_obj.push((String::from("kappa"), JsonValue::Number(ou.kappa)));
        ou_obj.push((String::from("theta"), JsonValue::Number(ou.theta)));
        ou_obj.push((String::from("sigma"), JsonValue::Number(ou.sigma)));
        ou_obj.push((String::from("se_kappa"), JsonValue::Number(ou.se_kappa)));
        ou_obj.push((String::from("se_theta"), JsonValue::Number(ou.se_theta)));
        ou_obj.push((String::from("se_sigma"), JsonValue::Number(ou.se_sigma)));
        ou_obj.push((
            String::from("log_likelihood"),
            JsonValue::Number(ou.log_likelihood),
        ));
        ou_obj.push((
            String::from("half_life_years"),
            JsonValue::Number(ou.half_life_years),
        ));
    }

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("parity")),
        ),
        (
            String::from("input"),
            JsonValue::String(input_path.display().to_string()),
        ),
        (
            String::from("commodity"),
            JsonValue::String(series.commodity.clone()),
        ),
        (
            String::from("n_observations"),
            JsonValue::Number(series.len() as f64),
        ),
        (
            String::from("n_threads_used"),
            JsonValue::Number(lsmc.n_threads_used as f64),
        ),
        (
            String::from("hotelling"),
            JsonValue::Object(vec![
                (
                    String::from("comp_t_analytical"),
                    JsonValue::Number(h_ana_c.exhaustion_time),
                ),
                (
                    String::from("comp_t_bvp"),
                    JsonValue::Number(h_bvp_c.exhaustion_time),
                ),
                (
                    String::from("comp_bvp_t_rel_err"),
                    JsonValue::Number(
                        (h_bvp_c.exhaustion_time - h_ana_c.exhaustion_time).abs()
                            / h_ana_c.exhaustion_time,
                    ),
                ),
                (
                    String::from("comp_p0_analytical"),
                    JsonValue::Number(h_ana_c.prices[0]),
                ),
                (
                    String::from("comp_rent0_analytical"),
                    JsonValue::Number(h_ana_c.scarcity_rents[0]),
                ),
                (
                    String::from("comp_rent0_bvp"),
                    JsonValue::Number(h_bvp_c.scarcity_rents[0]),
                ),
                (
                    String::from("comp_rent0_chebyshev"),
                    JsonValue::Number(cheb_rent_s0),
                ),
                (
                    String::from("comp_bvp_rent_rel_err"),
                    JsonValue::Number(
                        (h_bvp_c.scarcity_rents[0] - h_ana_c.scarcity_rents[0]).abs()
                            / h_ana_c.scarcity_rents[0],
                    ),
                ),
                (
                    String::from("comp_cheb_rent_rel_err"),
                    JsonValue::Number(
                        (cheb_rent_s0 - h_ana_c.scarcity_rents[0]).abs()
                            / h_ana_c.scarcity_rents[0],
                    ),
                ),
                (
                    String::from("comp_pv_analytical"),
                    JsonValue::Number(h_ana_c.present_value),
                ),
                (
                    String::from("comp_pv_chebyshev"),
                    JsonValue::Number(cheb_v_s0),
                ),
                (
                    String::from("comp_cheb_pv_rel_err"),
                    JsonValue::Number(
                        (cheb_v_s0 - h_ana_c.present_value).abs() / h_ana_c.present_value,
                    ),
                ),
                (
                    String::from("comp_pv_vfi_100p"),
                    JsonValue::Number(h_vfi_c.trajectory.present_value),
                ),
                (
                    String::from("comp_vfi_pv_rel_err"),
                    JsonValue::Number(
                        (h_vfi_c.trajectory.present_value - h_ana_c.present_value).abs()
                            / h_ana_c.present_value,
                    ),
                ),
                (
                    String::from("mon_t_analytical"),
                    JsonValue::Number(h_ana_m.exhaustion_time),
                ),
                (
                    String::from("mon_p0_analytical"),
                    JsonValue::Number(h_ana_m.prices[0]),
                ),
                (
                    String::from("mon_pv_analytical"),
                    JsonValue::Number(h_ana_m.present_value),
                ),
            ]),
        ),
        (
            String::from("pindyck"),
            JsonValue::Object(vec![
                (
                    String::from("initial_price"),
                    JsonValue::Number(p_traj.prices[0]),
                ),
                (
                    String::from("min_price"),
                    JsonValue::Number(p_traj.prices.iter().copied().fold(f64::INFINITY, f64::min)),
                ),
                (
                    String::from("price_min_time"),
                    JsonValue::Number(p_traj.price_min_time),
                ),
                (
                    String::from("terminal_price"),
                    JsonValue::Number(*p_traj.prices.last().unwrap_or(&0.0)),
                ),
                (
                    String::from("is_u_shaped_price"),
                    JsonValue::Bool(p_traj.is_u_shaped_price),
                ),
                (
                    String::from("cumulative_discoveries"),
                    JsonValue::Number(*p_traj.cumulative_discoveries.last().unwrap_or(&0.0)),
                ),
                (
                    String::from("present_value"),
                    JsonValue::Number(p_traj.present_value),
                ),
                (
                    String::from("bvp_residual_norm"),
                    JsonValue::Number(p_traj.bvp_residual_norm),
                ),
            ]),
        ),
        (
            String::from("real_options"),
            JsonValue::Object(vec![
                (
                    String::from("beta1"),
                    JsonValue::Number(dp_entry.roots.beta1),
                ),
                (
                    String::from("beta2"),
                    JsonValue::Number(dp_entry.roots.beta2),
                ),
                (
                    String::from("root1_residual"),
                    JsonValue::Number(dp_entry.roots.residual1),
                ),
                (
                    String::from("root2_residual"),
                    JsonValue::Number(dp_entry.roots.residual2),
                ),
                (
                    String::from("entry_trigger"),
                    JsonValue::Number(dp_entry.entry_trigger),
                ),
                (
                    String::from("marshallian_trigger"),
                    JsonValue::Number(dp_entry.marshallian_trigger),
                ),
                (
                    String::from("option_multiplier"),
                    JsonValue::Number(dp_entry.option_multiplier),
                ),
                (
                    String::from("d_trigger_d_sigma"),
                    JsonValue::Number(dp_entry.d_trigger_d_sigma),
                ),
                (
                    String::from("perm_entry_trigger"),
                    JsonValue::Number(dp_perm.entry_trigger),
                ),
                (
                    String::from("perm_exit_trigger"),
                    JsonValue::Number(dp_perm.exit_trigger),
                ),
                (
                    String::from("perm_residual_norm"),
                    JsonValue::Number(dp_perm.residual_norm),
                ),
                (
                    String::from("dixit1989_entry_trigger"),
                    JsonValue::Number(dp_rev.entry_trigger),
                ),
                (
                    String::from("dixit1989_exit_trigger"),
                    JsonValue::Number(dp_rev.exit_trigger),
                ),
                (
                    String::from("dixit1989_residual_norm"),
                    JsonValue::Number(dp_rev.residual_norm),
                ),
                (
                    String::from("hyst_abandon_trigger"),
                    JsonValue::Number(dp_hyst.abandon_trigger),
                ),
                (
                    String::from("hyst_mothball_trigger"),
                    JsonValue::Number(dp_hyst.mothball_trigger),
                ),
                (
                    String::from("hyst_reactivate_trigger"),
                    JsonValue::Number(dp_hyst.reactivate_trigger),
                ),
                (
                    String::from("hyst_invest_trigger"),
                    JsonValue::Number(dp_hyst.invest_trigger),
                ),
                (
                    String::from("hyst_residual_norm"),
                    JsonValue::Number(dp_hyst.residual_norm),
                ),
            ]),
        ),
        (
            String::from("pde"),
            JsonValue::Object(vec![
                (
                    String::from("ss_entry_trigger"),
                    JsonValue::Number(ss_entry.free_boundary_price),
                ),
                (
                    String::from("ss_entry_rel_err"),
                    JsonValue::Number(
                        (ss_entry.free_boundary_price - dp_entry.entry_trigger).abs()
                            / dp_entry.entry_trigger,
                    ),
                ),
                (
                    String::from("ss_entry_residual"),
                    JsonValue::Number(ss_entry.residual_norm),
                ),
                (
                    String::from("ss_abandon_trigger"),
                    JsonValue::Number(ss_ab.free_boundary_price),
                ),
                (
                    String::from("ss_abandon_rel_err"),
                    JsonValue::Number(
                        (ss_ab.free_boundary_price - dp_perm.exit_trigger).abs()
                            / dp_perm.exit_trigger,
                    ),
                ),
                (
                    String::from("ss_abandon_residual"),
                    JsonValue::Number(ss_ab.residual_norm),
                ),
                (
                    String::from("cn_200x1000_trigger"),
                    JsonValue::Number(cn_entry.free_boundary_price),
                ),
                (
                    String::from("cn_200x1000_rel_err"),
                    JsonValue::Number(
                        (cn_entry.free_boundary_price - dp_entry.entry_trigger).abs()
                            / dp_entry.entry_trigger,
                    ),
                ),
                (
                    String::from("cn_max_lcp_residual"),
                    JsonValue::Number(cn_entry.max_lcp_residual),
                ),
            ]),
        ),
        (
            String::from("lsmc"),
            JsonValue::Object(vec![
                (String::from("spot0"), JsonValue::Number(strike)),
                (
                    String::from("european_call_exact"),
                    JsonValue::Number(euro_exact),
                ),
                (
                    String::from("american_in_sample"),
                    JsonValue::Number(lsmc.value_in_sample),
                ),
                (
                    String::from("se_in_sample"),
                    JsonValue::Number(lsmc.se_in_sample),
                ),
                (
                    String::from("american_out_of_sample"),
                    opt_num(lsmc.value_out_of_sample),
                ),
                (
                    String::from("se_out_of_sample"),
                    opt_num(lsmc.se_out_of_sample),
                ),
                (
                    String::from("exercise_fraction"),
                    JsonValue::Number(lsmc.exercise_fraction),
                ),
                (
                    String::from("mean_exercise_time"),
                    JsonValue::Number(lsmc.mean_exercise_time),
                ),
                (
                    String::from("n_paths_used"),
                    JsonValue::Number(lsmc.n_paths_used as f64),
                ),
            ]),
        ),
        (
            String::from("salant"),
            JsonValue::Object(vec![
                (String::from("t_phase0"), JsonValue::Number(salant.t_phase0)),
                (
                    String::from("t_fringe_exhaustion"),
                    JsonValue::Number(salant.t_fringe_exhaustion),
                ),
                (
                    String::from("t_cartel_exhaustion"),
                    JsonValue::Number(salant.t_cartel_exhaustion),
                ),
                (
                    String::from("competitive_exhaustion"),
                    JsonValue::Number(salant.competitive_exhaustion),
                ),
                (
                    String::from("monopoly_exhaustion"),
                    JsonValue::Number(salant.monopoly_exhaustion),
                ),
                (
                    String::from("lambda_fringe"),
                    JsonValue::Number(salant.lambda_fringe),
                ),
                (
                    String::from("lambda_cartel"),
                    JsonValue::Number(salant.lambda_cartel),
                ),
                (
                    String::from("initial_price_nash"),
                    JsonValue::Number(salant.initial_price),
                ),
                (
                    String::from("initial_price_comp"),
                    JsonValue::Number(salant.competitive_price0),
                ),
                (
                    String::from("initial_price_mon"),
                    JsonValue::Number(salant.monopoly_price0),
                ),
                (
                    String::from("fringe_npv"),
                    JsonValue::Number(salant.fringe_npv),
                ),
                (
                    String::from("cartel_npv"),
                    JsonValue::Number(salant.cartel_npv),
                ),
                (
                    String::from("total_welfare"),
                    JsonValue::Number(salant.total_welfare),
                ),
                (
                    String::from("residual_norm"),
                    JsonValue::Number(salant.residual_norm),
                ),
            ]),
        ),
        (
            String::from("empirical"),
            JsonValue::Object(vec![
                (String::from("gbm_alpha"), JsonValue::Number(gbm_emp.alpha)),
                (String::from("gbm_sigma"), JsonValue::Number(gbm_emp.sigma)),
                (
                    String::from("gbm_se_alpha"),
                    JsonValue::Number(gbm_emp.se_alpha),
                ),
                (
                    String::from("gbm_se_sigma"),
                    JsonValue::Number(gbm_emp.se_sigma),
                ),
                (
                    String::from("gbm_boot_se_sigma"),
                    JsonValue::Number(boot_emp.std_errors[1]),
                ),
                (
                    String::from("gbm_log_likelihood"),
                    JsonValue::Number(gbm_emp.log_likelihood),
                ),
                (String::from("ou"), JsonValue::Object(ou_obj)),
                (String::from("ss_kappa"), JsonValue::Number(ss_emp.kappa)),
                (String::from("ss_mu_xi"), JsonValue::Number(ss_emp.mu_xi)),
                (
                    String::from("ss_sigma_chi"),
                    JsonValue::Number(ss_emp.sigma_chi),
                ),
                (
                    String::from("ss_sigma_xi"),
                    JsonValue::Number(ss_emp.sigma_xi),
                ),
                (
                    String::from("ss_rho_chi_xi"),
                    JsonValue::Number(ss_emp.rho_chi_xi),
                ),
                (
                    String::from("ss_se_kappa"),
                    JsonValue::Number(ss_emp.se_kappa),
                ),
                (
                    String::from("ss_se_sigma_chi"),
                    JsonValue::Number(ss_emp.se_sigma_chi),
                ),
                (
                    String::from("ss_se_sigma_xi"),
                    JsonValue::Number(ss_emp.se_sigma_xi),
                ),
                (
                    String::from("ss_log_likelihood"),
                    JsonValue::Number(ss_emp.log_likelihood),
                ),
                (
                    String::from("mr_intercept"),
                    JsonValue::Number(mr_emp.intercept),
                ),
                (
                    String::from("mr_slope_beta"),
                    JsonValue::Number(mr_emp.slope_beta),
                ),
                (
                    String::from("mr_se_classical"),
                    JsonValue::Number(mr_emp.se_classical),
                ),
                (String::from("mr_se_hc1"), JsonValue::Number(mr_emp.se_hc1)),
                (
                    String::from("mr_se_newey_west"),
                    JsonValue::Number(mr_emp.se_newey_west),
                ),
                (String::from("mr_se_cluster"), opt_num(mr_emp.se_cluster)),
                (
                    String::from("mr_t_stat_hac"),
                    JsonValue::Number(mr_emp.t_stat_hac),
                ),
                (
                    String::from("mr_p_value_hac"),
                    JsonValue::Number(mr_emp.p_value_hac),
                ),
                (
                    String::from("mr_r_squared"),
                    JsonValue::Number(mr_emp.r_squared),
                ),
                (
                    String::from("lr_ou_vs_ss_stat"),
                    opt_num(lr_emp.as_ref().map(|x| x.lr_stat)),
                ),
                (
                    String::from("lr_ou_vs_ss_p_value"),
                    opt_num(lr_emp.as_ref().map(|x| x.p_value)),
                ),
                (
                    String::from("kalman_ljung_box_q12"),
                    JsonValue::Number(diag_emp.ljung_box_q),
                ),
                (
                    String::from("kalman_jarque_bera"),
                    JsonValue::Number(diag_emp.jarque_bera_stat),
                ),
                (
                    String::from("kalman_durbin_watson"),
                    JsonValue::Number(diag_emp.durbin_watson),
                ),
            ]),
        ),
        (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
    ]);

    write_json_output(opts.get_str("output"), &obj, !opts.has_switch("quiet"))
}

struct BenchPass {
    total_ms: f64,
    hotelling_ms: f64,
    pde_ms: f64,
    lsmc_ms: f64,
    salant_ms: f64,
    empirical_ms: f64,
    hotelling_rent_err: f64,
    hotelling_vfi_pv: f64,
    dp_trigger: f64,
    pde_ss_err: f64,
    pde_cn_trigger: f64,
    lsmc_val: f64,
    lsmc_se: f64,
    lsmc_oos: Option<f64>,
    lsmc_threads: usize,
    salant_res: f64,
    emp_series: String,
    emp_obs: usize,
    emp_sigma: f64,
    emp_ou_kappa: Option<f64>,
}

fn run_single_bench_pass(
    input_path: Option<&Path>,
    commodity_opt: Option<&str>,
    dt_override: Option<f64>,
    lsmc_paths: usize,
    threads: usize,
) -> Result<BenchPass> {
    let total_t0 = Instant::now();

    // 1. 100-period Hotelling VFI + Chebyshev HJB parity
    let t_h = Instant::now();
    let h_params = HotellingParams {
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
    let h_ana = solve_hotelling_analytical(&h_params, 101)?;
    let h_vfi = solve_hotelling_vfi(
        &h_params,
        &HotellingVfiConfig {
            horizon_periods: 100,
            dt: 0.15,
            n_stock_grid: 201,
            infinite_horizon: false,
            ..HotellingVfiConfig::default()
        },
    )?;
    let h_cheb = solve_hotelling_chebyshev(
        &h_params,
        &HotellingChebyshevConfig {
            n_nodes: 36,
            s_min: 2.0,
            s_max: 100.0,
            dt: 0.25,
            continuous_hjb: true,
            tol: 1e-12,
            max_iter: 80,
        },
    )?;
    let h_rent_err =
        (h_cheb.basis.eval_deriv(&h_cheb.coefficients, 100.0)? - h_ana.scarcity_rents[0]).abs()
            / h_ana.scarcity_rents[0];
    let hotelling_ms = t_h.elapsed().as_secs_f64() * 1000.0;

    // 2. Dixit-Pindyck analytical + 200x1000 Crank-Nicolson PDE + steady-state Chebyshev PDE
    let t_p = Instant::now();
    let gbm_opt = GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: 0.25,
        operating_cost: 10.0,
        investment_cost: 100.0,
    };
    let dp_ana = solve_perpetual_entry(&gbm_opt)?;
    let pde_proc = PdeProcess::Gbm {
        rho: gbm_opt.rho,
        delta: gbm_opt.delta,
        sigma: gbm_opt.sigma,
    };
    let pde_spec = PdeOptionSpec::PerpetualFlowEntry {
        operating_cost: gbm_opt.operating_cost,
        investment_cost: gbm_opt.investment_cost,
    };
    let cn_200x1000 = solve_crank_nicolson_free_boundary(
        &pde_proc,
        &pde_spec,
        &PdeGridConfig {
            x_min: (dp_ana.entry_trigger * 0.02).ln(),
            x_max: (dp_ana.entry_trigger * 4.0).ln(),
            n_x: 200,
            horizon: 100.0,
            n_tau: 1_000,
            theta: 0.5,
            rannacher_steps: 4,
            lcp_method: LcpMethod::BrennanSchwartz,
        },
    )?;
    let ss_pde = solve_steady_state_free_boundary(
        &pde_proc,
        &pde_spec,
        &SteadyStatePdeConfig {
            far_field_x: (dp_ana.entry_trigger * 0.01).ln(),
            n_nodes: 36,
            tol: 1e-13,
            max_iter: 100,
        },
    )?;
    let pde_ss_err =
        (ss_pde.free_boundary_price - dp_ana.entry_trigger).abs() / dp_ana.entry_trigger;
    let pde_ms = t_p.elapsed().as_secs_f64() * 1000.0;

    // 3. 50,000-path 2-factor Schwartz-Smith parallel LSMC (with 20,000 streaming OOS paths)
    let t_l = Instant::now();
    let ss_params = SchwartzSmithParams {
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
    let lsmc = solve_lsmc_schwartz_smith(
        &ss_params,
        &RealOptionPayoffSpec::ProjectInvestment {
            operating_cost: 45.0,
            investment_cost: 180.0,
            project_life: 10.0,
            quadrature_nodes: 16,
        },
        &LsmcConfig {
            n_paths: lsmc_paths,
            n_steps: 50,
            horizon: 5.0,
            antithetic: true,
            basis: RegressionBasis::ChebyshevTotalDegree(3),
            ridge_lambda: 1e-12,
            seed: 42,
            n_threads: threads,
            n_oos_paths: 20_000,
        },
    )?;
    let lsmc_ms = t_l.elapsed().as_secs_f64() * 1000.0;

    // 4. Salant OPEC-Fringe OLNE
    let t_s = Instant::now();
    let salant = solve_salant_olne(
        &SalantParams {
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
        },
        101,
    )?;
    let salant_ms = t_s.elapsed().as_secs_f64() * 1000.0;

    // 5. Real empirical World Bank Pink Sheet calibration (if available)
    let t_e = Instant::now();
    let mut emp_sigma = f64::NAN;
    let mut emp_ou_kappa = None;
    let mut emp_obs = 0usize;
    let mut emp_series = String::from("none");
    if let Some(p) = input_path {
        let series = load_input_series(p, commodity_opt, dt_override)?;
        let gbm = estimate_gbm_mle(&series.prices, series.dt_years)?;
        emp_ou_kappa = estimate_ou_mle(&series.prices, series.dt_years)
            .ok()
            .map(|o| o.kappa);
        emp_sigma = gbm.sigma;
        emp_obs = series.len();
        emp_series = format!("{} ({})", series.commodity, series.unit);
    }
    let empirical_ms = t_e.elapsed().as_secs_f64() * 1000.0;
    let total_ms = total_t0.elapsed().as_secs_f64() * 1000.0;

    Ok(BenchPass {
        total_ms,
        hotelling_ms,
        pde_ms,
        lsmc_ms,
        salant_ms,
        empirical_ms,
        hotelling_rent_err: h_rent_err,
        hotelling_vfi_pv: h_vfi.trajectory.present_value,
        dp_trigger: dp_ana.entry_trigger,
        pde_ss_err,
        pde_cn_trigger: cn_200x1000.free_boundary_price,
        lsmc_val: lsmc.value_in_sample,
        lsmc_se: lsmc.se_in_sample,
        lsmc_oos: lsmc.value_out_of_sample,
        lsmc_threads: lsmc.n_threads_used,
        salant_res: salant.residual_norm,
        emp_series,
        emp_obs,
        emp_sigma,
        emp_ou_kappa,
    })
}

fn cmd_bench(opts: &CliFlags) -> Result<()> {
    let runs = opts.get_usize("runs", 3)?.max(1);
    let threads = resolve_threads(opts.get_usize("threads", 0)?);
    let lsmc_paths = opts.get_usize("paths", 50_000)?;
    let dt_override = opts.get_opt_f64("dt")?;
    let input_path =
        resolve_default_pinksheet_path(opts.get_str("input").or_else(|| opts.get_str("csv")));
    let comm = opts.get_str("commodity");

    let cold = run_single_bench_pass(
        input_path.as_deref(),
        comm,
        dt_override,
        lsmc_paths,
        threads,
    )?;

    let mut warm_totals = Vec::with_capacity(runs);
    let mut warm_h = Vec::with_capacity(runs);
    let mut warm_p = Vec::with_capacity(runs);
    let mut warm_l = Vec::with_capacity(runs);
    let mut warm_s = Vec::with_capacity(runs);
    let mut warm_e = Vec::with_capacity(runs);
    let mut ref_pass = cold;
    let cold_ms = ref_pass.total_ms;

    for _ in 0..runs {
        let wp = run_single_bench_pass(
            input_path.as_deref(),
            comm,
            dt_override,
            lsmc_paths,
            threads,
        )?;
        warm_totals.push(wp.total_ms);
        warm_h.push(wp.hotelling_ms);
        warm_p.push(wp.pde_ms);
        warm_l.push(wp.lsmc_ms);
        warm_s.push(wp.salant_ms);
        warm_e.push(wp.empirical_ms);
        ref_pass = wp;
    }

    let median_warm_ms = median_f64(&warm_totals);
    let (threads_1_ms, threads_n_ms) = if threads == 1 {
        (median_warm_ms, median_warm_ms)
    } else {
        let mut t1_totals = Vec::with_capacity(runs);
        for _ in 0..runs {
            let p1 =
                run_single_bench_pass(input_path.as_deref(), comm, dt_override, lsmc_paths, 1)?;
            t1_totals.push(p1.total_ms);
        }
        (median_f64(&t1_totals), median_warm_ms)
    };
    let scaling_speedup = threads_1_ms / threads_n_ms.max(1e-9);

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("bench")),
        ),
        (String::from("runs"), JsonValue::Number(runs as f64)),
        (
            String::from("n_threads_used"),
            JsonValue::Number(ref_pass.lsmc_threads as f64),
        ),
        (
            String::from("lsmc_paths"),
            JsonValue::Number(lsmc_paths as f64),
        ),
        (String::from("cold_elapsed_ms"), JsonValue::Number(cold_ms)),
        (
            String::from("warm_runs_ms"),
            JsonValue::Array(warm_totals.iter().map(|&v| JsonValue::Number(v)).collect()),
        ),
        (
            String::from("median_warm_ms"),
            JsonValue::Number(median_warm_ms),
        ),
        (
            String::from("scale_ms_median"),
            JsonValue::Number(median_warm_ms),
        ),
        (
            String::from("threads_scaling"),
            JsonValue::Object(vec![
                (
                    String::from("threads_1_ms"),
                    JsonValue::Number(threads_1_ms),
                ),
                (
                    String::from("threads_n"),
                    JsonValue::Number(ref_pass.lsmc_threads as f64),
                ),
                (
                    String::from("threads_n_ms"),
                    JsonValue::Number(threads_n_ms),
                ),
                (
                    String::from("speedup_x"),
                    JsonValue::Number(scaling_speedup),
                ),
            ]),
        ),
        (
            String::from("elapsed_ms"),
            JsonValue::Number(median_warm_ms),
        ),
        (
            String::from("hotelling_ms"),
            JsonValue::Number(median_f64(&warm_h)),
        ),
        (
            String::from("pde_ms"),
            JsonValue::Number(median_f64(&warm_p)),
        ),
        (
            String::from("lsmc_ms"),
            JsonValue::Number(median_f64(&warm_l)),
        ),
        (
            String::from("salant_ms"),
            JsonValue::Number(median_f64(&warm_s)),
        ),
        (
            String::from("empirical_ms"),
            JsonValue::Number(median_f64(&warm_e)),
        ),
        (
            String::from("hotelling_chebyshev_rent_rel_err"),
            JsonValue::Number(ref_pass.hotelling_rent_err),
        ),
        (
            String::from("hotelling_100p_vfi_pv"),
            JsonValue::Number(ref_pass.hotelling_vfi_pv),
        ),
        (
            String::from("dixit_pindyck_trigger"),
            JsonValue::Number(ref_pass.dp_trigger),
        ),
        (
            String::from("pde_steady_state_rel_err"),
            JsonValue::Number(ref_pass.pde_ss_err),
        ),
        (
            String::from("pde_200x1000_cn_trigger"),
            JsonValue::Number(ref_pass.pde_cn_trigger),
        ),
        (
            String::from("lsmc_50k_in_sample"),
            JsonValue::Number(ref_pass.lsmc_val),
        ),
        (
            String::from("lsmc_50k_se"),
            JsonValue::Number(ref_pass.lsmc_se),
        ),
        (
            String::from("lsmc_50k_out_of_sample"),
            opt_num(ref_pass.lsmc_oos),
        ),
        (
            String::from("salant_residual_norm"),
            JsonValue::Number(ref_pass.salant_res),
        ),
        (
            String::from("empirical_series"),
            JsonValue::String(ref_pass.emp_series),
        ),
        (
            String::from("empirical_obs"),
            JsonValue::Number(ref_pass.emp_obs as f64),
        ),
        (
            String::from("empirical_gbm_sigma"),
            JsonValue::Number(ref_pass.emp_sigma),
        ),
        (
            String::from("empirical_ou_kappa"),
            opt_num(ref_pass.emp_ou_kappa),
        ),
    ]);

    write_json_output(opts.get_str("output"), &obj, true)
}

fn cmd_demo(opts: &CliFlags, json_mode: bool) -> Result<()> {
    let t0 = Instant::now();
    let threads = resolve_threads(opts.get_usize("threads", 0)?);

    // 1. Deterministic synthetic Schwartz (1997) OU monthly price path (1,200 months = 100 yr)
    let mut rng = Xoshiro256StarStar::from_seed(20_261_229);
    let dt = 1.0 / 12.0;
    let kappa_true = 0.65_f64;
    let theta_true = 4.25_f64; // exp(4.25) ~ $70.11/bbl
    let sigma_true = 0.28_f64;
    let phi = (-kappa_true * dt).exp();
    let sd_eps = (sigma_true * sigma_true * (1.0 - phi * phi) / (2.0 * kappa_true)).sqrt();
    let mut log_p = theta_true;
    let mut syn_prices = Vec::with_capacity(1_201);
    syn_prices.push(log_p.exp());
    for _ in 0..1_200 {
        log_p = theta_true * (1.0 - phi) + phi * log_p + sd_eps * rng.next_standard_normal();
        syn_prices.push(log_p.exp());
    }
    let gbm_syn = estimate_gbm_mle(&syn_prices, dt)?;
    let ou_syn = estimate_ou_mle(&syn_prices, dt)?;

    // 2. Hotelling (1931) competitive vs. monopoly + Chebyshev HJB parity
    let h_comp = HotellingParams {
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
    let h_mon = HotellingParams {
        market: MarketStructure::Monopoly,
        ..h_comp
    };
    let ana_c = solve_hotelling_analytical(&h_comp, 101)?;
    let ana_m = solve_hotelling_analytical(&h_mon, 101)?;
    let cheb_c = solve_hotelling_chebyshev(
        &h_comp,
        &HotellingChebyshevConfig {
            n_nodes: 48,
            s_min: 1.0,
            s_max: 100.0,
            dt: 0.25,
            continuous_hjb: true,
            tol: 1e-12,
            max_iter: 80,
        },
    )?;
    let cheb_rent_err =
        (cheb_c.basis.eval_deriv(&cheb_c.coefficients, 100.0)? - ana_c.scarcity_rents[0]).abs()
            / ana_c.scarcity_rents[0];

    // 3. Pindyck (1978) U-shaped extraction & exploration
    let p_traj = solve_pindyck_bvp(
        &PindyckParams {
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
        },
        &PindyckBvpConfig {
            horizon: 50.0,
            n_steps: 500,
            tol: 1e-10,
            max_iter: 100,
        },
    )?;

    // 4. Dixit-Pindyck (1994) entry, 4-trigger hysteresis & steady-state Chebyshev PDE
    let dp_params = GbmOptionParams {
        rho: 0.08,
        delta: 0.04,
        sigma: gbm_syn.sigma,
        operating_cost: 35.0,
        investment_cost: 400.0,
    };
    let dp = solve_perpetual_entry(&dp_params)?;
    let hyst = solve_hysteresis_four_trigger(&HysteresisParams {
        rho: 0.08,
        delta: 0.04,
        sigma: gbm_syn.sigma,
        operating_cost: 35.0,
        maintenance_cost: 8.0,
        investment_cost: 400.0,
        mothball_cost: 20.0,
        reactivation_cost: 80.0,
        abandonment_cost: 15.0,
    })?;
    let ss_pde = solve_steady_state_free_boundary(
        &PdeProcess::Gbm {
            rho: dp_params.rho,
            delta: dp_params.delta,
            sigma: dp_params.sigma,
        },
        &PdeOptionSpec::PerpetualFlowEntry {
            operating_cost: dp_params.operating_cost,
            investment_cost: dp_params.investment_cost,
        },
        &SteadyStatePdeConfig {
            far_field_x: (dp.entry_trigger * 0.01).ln(),
            n_nodes: 36,
            tol: 1e-13,
            max_iter: 100,
        },
    )?;
    let pde_rel_err = (ss_pde.free_boundary_price - dp.entry_trigger).abs() / dp.entry_trigger;

    // 5. 2-factor Schwartz-Smith parallel LSMC
    let ss_params = SchwartzSmithParams {
        kappa: ou_syn.kappa,
        sigma_chi: 0.24,
        lambda_chi: 0.04,
        mu_xi: 0.02,
        sigma_xi: 0.14,
        lambda_xi: 0.02,
        rho_chi_xi: 0.25,
        r: 0.05,
        chi0: 0.0,
        xi0: ou_syn.theta,
    };
    let lsmc = solve_lsmc_schwartz_smith(
        &ss_params,
        &RealOptionPayoffSpec::AmericanSpotCall {
            strike: ss_params.spot0(),
        },
        &LsmcConfig {
            n_paths: 10_000,
            n_steps: 40,
            horizon: 3.0,
            antithetic: true,
            basis: RegressionBasis::ChebyshevTotalDegree(3),
            ridge_lambda: 1e-12,
            seed: 42,
            n_threads: threads,
            n_oos_paths: 5_000,
        },
    )?;

    // 6. Salant (1976) OPEC-Fringe OLNE
    let salant = solve_salant_olne(
        &SalantParams {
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
        },
        101,
    )?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("demo")),
        ),
        (
            String::from("synthetic_ou_kappa_true"),
            JsonValue::Number(kappa_true),
        ),
        (
            String::from("synthetic_ou_kappa_hat"),
            JsonValue::Number(ou_syn.kappa),
        ),
        (
            String::from("synthetic_ou_sigma_hat"),
            JsonValue::Number(ou_syn.sigma),
        ),
        (
            String::from("synthetic_gbm_sigma_hat"),
            JsonValue::Number(gbm_syn.sigma),
        ),
        (
            String::from("hotelling_comp_t_star"),
            JsonValue::Number(ana_c.exhaustion_time),
        ),
        (
            String::from("hotelling_mon_t_star"),
            JsonValue::Number(ana_m.exhaustion_time),
        ),
        (
            String::from("hotelling_cheb_rent_rel_err"),
            JsonValue::Number(cheb_rent_err),
        ),
        (
            String::from("pindyck_u_shaped"),
            JsonValue::Bool(p_traj.is_u_shaped_price),
        ),
        (
            String::from("pindyck_price_min_time"),
            JsonValue::Number(p_traj.price_min_time),
        ),
        (
            String::from("dixit_pindyck_entry_trigger"),
            JsonValue::Number(dp.entry_trigger),
        ),
        (
            String::from("pde_ss_rel_err"),
            JsonValue::Number(pde_rel_err),
        ),
        (
            String::from("hyst_abandon"),
            JsonValue::Number(hyst.abandon_trigger),
        ),
        (
            String::from("hyst_mothball"),
            JsonValue::Number(hyst.mothball_trigger),
        ),
        (
            String::from("hyst_reactivate"),
            JsonValue::Number(hyst.reactivate_trigger),
        ),
        (
            String::from("hyst_invest"),
            JsonValue::Number(hyst.invest_trigger),
        ),
        (
            String::from("lsmc_american_call_is"),
            JsonValue::Number(lsmc.value_in_sample),
        ),
        (
            String::from("lsmc_american_call_oos"),
            opt_num(lsmc.value_out_of_sample),
        ),
        (
            String::from("salant_t_fringe"),
            JsonValue::Number(salant.t_fringe_exhaustion),
        ),
        (
            String::from("salant_t_cartel"),
            JsonValue::Number(salant.t_cartel_exhaustion),
        ),
        (
            String::from("n_threads_used"),
            JsonValue::Number(lsmc.n_threads_used as f64),
        ),
        (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
    ]);

    emit_output(json_mode, &obj, || {
        let p_min = p_traj.prices.iter().copied().fold(f64::INFINITY, f64::min);
        println!(
            "=== hotelling-rs Synthetic Demo (Pure Base Rust, {} threads) ===",
            lsmc.n_threads_used
        );
        println!("1. Synthetic 1F OU Recovery (1200 mo):  kappa={:.4} (true {:.2}), theta={:.4} (true {:.2}), sigma={:.4} (true {:.2})",
            ou_syn.kappa, kappa_true, ou_syn.theta, theta_true, ou_syn.sigma, sigma_true);
        println!("2. Hotelling (1931) Exhaustion:         T_comp*={:.4} yr, T_mon*={:.4} yr, Cheb rent rel_err={:.3e}",
            ana_c.exhaustion_time, ana_m.exhaustion_time, cheb_rent_err);
        println!("3. Pindyck (1978) Exploration BVP:      U-shaped={}, P(0)={:.2} -> P_min={:.2} (t={:.2}) -> P(T)={:.2}",
            p_traj.is_u_shaped_price, p_traj.prices[0], p_min, p_traj.price_min_time, *p_traj.prices.last().unwrap_or(&0.0));
        println!(
            "4. Dixit-Pindyck & Chebyshev PDE:       P_I*={:.6} (Marsh={:.2}, PDE rel_err={:.3e})",
            dp.entry_trigger, dp.marshallian_trigger, pde_rel_err
        );
        println!("   4-Trigger Hysteresis:                P_A*={:.2} < P_M*={:.2} < P_R*={:.2} < P_I*={:.2}",
            hyst.abandon_trigger, hyst.mothball_trigger, hyst.reactivate_trigger, hyst.invest_trigger);
        println!(
            "5. 2F Schwartz-Smith LSMC (10k/5k OOS): IS={:.4} +/- {:.4}, OOS={:.4} +/- {:.4}",
            lsmc.value_in_sample,
            lsmc.se_in_sample,
            lsmc.value_out_of_sample.unwrap_or(0.0),
            lsmc.se_out_of_sample.unwrap_or(0.0)
        );
        println!("6. Salant (1976) OPEC-Fringe OLNE:      T_F={:.4} < T_comp={:.4} < T_C={:.4} < T_mon={:.4} (res={:.3e})",
            salant.t_fringe_exhaustion, salant.competitive_exhaustion,
            salant.t_cartel_exhaustion, salant.monopoly_exhaustion, salant.residual_norm);
        println!("Elapsed: {:.2} ms", elapsed_ms);
    })
}

fn cmd_hotelling(opts: &CliFlags, json_mode: bool) -> Result<()> {
    let s0 = opts.get_f64("s0", 100.0)?;
    let r = opts.get_f64("r", 0.05)?;
    let a = opts.get_f64("a", 120.0)?;
    let b = opts.get_f64("b", 2.0)?;
    let c0 = opts.get_f64("c0", 20.0)?;
    let backstop = opts.get_opt_f64("backstop")?;
    let periods = opts.get_usize("periods", 100)?;
    let market = parse_market(opts.get_str("market"))?;

    let params = HotellingParams {
        s0,
        r,
        demand: DemandSpec::Linear { a, b, backstop },
        cost: ExtractionCostSpec::Constant { c0 },
        market,
    };

    let ana = solve_hotelling_analytical(&params, 101)?;
    let bvp = solve_hotelling_bvp(&params, 400, 1e-12)?;
    let vfi = solve_hotelling_vfi(
        &params,
        &HotellingVfiConfig {
            horizon_periods: periods,
            dt: (ana.exhaustion_time * 1.25) / (periods as f64),
            n_stock_grid: 201,
            infinite_horizon: false,
            ..HotellingVfiConfig::default()
        },
    )?;
    let cheb = solve_hotelling_chebyshev(
        &params,
        &HotellingChebyshevConfig {
            n_nodes: 48,
            s_min: 1.0_f64.min(0.05 * s0),
            s_max: s0,
            dt: 0.25,
            continuous_hjb: true,
            tol: 1e-12,
            max_iter: 80,
        },
    )?;

    let cheb_v_s0 = cheb.basis.eval(&cheb.coefficients, s0)?;
    let cheb_rent_s0 = cheb.basis.eval_deriv(&cheb.coefficients, s0)?;
    let rent_rel_err =
        (cheb_rent_s0 - ana.scarcity_rents[0]).abs() / ana.scarcity_rents[0].abs().max(1.0);

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("hotelling")),
        ),
        (
            String::from("exhaustion_time_analytical"),
            JsonValue::Number(ana.exhaustion_time),
        ),
        (
            String::from("exhaustion_time_bvp"),
            JsonValue::Number(bvp.exhaustion_time),
        ),
        (
            String::from("initial_price_analytical"),
            JsonValue::Number(ana.prices[0]),
        ),
        (
            String::from("initial_rent_analytical"),
            JsonValue::Number(ana.scarcity_rents[0]),
        ),
        (
            String::from("initial_rent_chebyshev"),
            JsonValue::Number(cheb_rent_s0),
        ),
        (
            String::from("chebyshev_rent_rel_error"),
            JsonValue::Number(rent_rel_err),
        ),
        (
            String::from("present_value_analytical"),
            JsonValue::Number(ana.present_value),
        ),
        (
            String::from("present_value_chebyshev"),
            JsonValue::Number(cheb_v_s0),
        ),
        (
            String::from("present_value_vfi"),
            JsonValue::Number(vfi.trajectory.present_value),
        ),
    ]);

    emit_output(json_mode, &obj, || {
        println!("=== Hotelling (1931) Exhaustible Resource Extraction ===");
        println!(
            "Exhaustion T* (analytical / BVP): {:.9} / {:.9} yr",
            ana.exhaustion_time, bvp.exhaustion_time
        );
        println!("Initial price P(0):               {:.9}", ana.prices[0]);
        println!(
            "Initial scarcity rent lambda(0):  {:.12} (Chebyshev: {:.12}, rel_err={:.3e})",
            ana.scarcity_rents[0], cheb_rent_s0, rent_rel_err
        );
        println!("Present value (analytical):       {:.9}", ana.present_value);
        println!(
            "Present value (Chebyshev / VFI):  {:.9} / {:.9}",
            cheb_v_s0, vfi.trajectory.present_value
        );
    })
}

fn cmd_pindyck(opts: &CliFlags, json_mode: bool) -> Result<()> {
    let r0 = opts.get_f64("r0", 8.0)?;
    let r = opts.get_f64("r", 0.05)?;
    let horizon = opts.get_f64("horizon", 50.0)?;
    let steps = opts.get_usize("steps", 500)?;

    let params = PindyckParams {
        r0,
        x0: 0.0,
        r,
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

    let traj = solve_pindyck_bvp(
        &params,
        &PindyckBvpConfig {
            horizon,
            n_steps: steps,
            tol: 1e-10,
            max_iter: 100,
        },
    )?;

    let p_init = traj.prices[0];
    let p_min = traj.prices.iter().copied().fold(f64::INFINITY, f64::min);
    let p_end = *traj.prices.last().unwrap_or(&p_init);
    let x_end = *traj.cumulative_discoveries.last().unwrap_or(&0.0);

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("pindyck")),
        ),
        (String::from("initial_price"), JsonValue::Number(p_init)),
        (String::from("min_price"), JsonValue::Number(p_min)),
        (
            String::from("price_min_time"),
            JsonValue::Number(traj.price_min_time),
        ),
        (String::from("terminal_price"), JsonValue::Number(p_end)),
        (
            String::from("is_u_shaped_price"),
            JsonValue::Bool(traj.is_u_shaped_price),
        ),
        (
            String::from("cumulative_discoveries"),
            JsonValue::Number(x_end),
        ),
        (
            String::from("present_value"),
            JsonValue::Number(traj.present_value),
        ),
        (
            String::from("bvp_residual_norm"),
            JsonValue::Number(traj.bvp_residual_norm),
        ),
    ]);

    emit_output(json_mode, &obj, || {
        println!("=== Pindyck (1978) Joint Extraction & Exploration ===");
        println!(
            "Initial / min / terminal price: {:.6} / {:.6} (t={:.2}) / {:.6}",
            p_init, p_min, traj.price_min_time, p_end
        );
        println!("U-shaped price trajectory:      {}", traj.is_u_shaped_price);
        println!("Cumulative discoveries X(T):    {:.6}", x_end);
        println!(
            "Present value:                  {:.6} (BVP residual={:.3e})",
            traj.present_value, traj.bvp_residual_norm
        );
    })
}

fn cmd_real_options(opts: &CliFlags, json_mode: bool) -> Result<()> {
    let rho = opts.get_f64("rho", 0.08)?;
    let delta = opts.get_f64("delta", 0.04)?;
    let sigma = opts.get_f64("sigma", 0.25)?;
    let cost = opts.get_f64("cost", 10.0)?;
    let invest = opts.get_f64("invest", 100.0)?;
    let maint = opts.get_f64("maint", 2.0)?;
    let mothball_cost = opts.get_f64("mothball-cost", 5.0)?;
    let reactivate_cost = opts.get_f64("reactivate-cost", 20.0)?;
    let abandon_cost = opts.get_f64("abandon-cost", 5.0)?;

    let entry = solve_perpetual_entry(&GbmOptionParams {
        rho,
        delta,
        sigma,
        operating_cost: cost,
        investment_cost: invest,
    })?;

    let hyst = solve_hysteresis_four_trigger(&HysteresisParams {
        rho,
        delta,
        sigma,
        operating_cost: cost,
        maintenance_cost: maint,
        investment_cost: invest,
        mothball_cost,
        reactivation_cost: reactivate_cost,
        abandonment_cost: abandon_cost,
    })?;

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("real-options")),
        ),
        (String::from("beta1"), JsonValue::Number(entry.roots.beta1)),
        (String::from("beta2"), JsonValue::Number(entry.roots.beta2)),
        (
            String::from("perpetual_entry_trigger"),
            JsonValue::Number(entry.entry_trigger),
        ),
        (
            String::from("marshallian_trigger"),
            JsonValue::Number(entry.marshallian_trigger),
        ),
        (
            String::from("option_multiplier"),
            JsonValue::Number(entry.option_multiplier),
        ),
        (
            String::from("hysteresis_abandon_trigger"),
            JsonValue::Number(hyst.abandon_trigger),
        ),
        (
            String::from("hysteresis_mothball_trigger"),
            JsonValue::Number(hyst.mothball_trigger),
        ),
        (
            String::from("hysteresis_reactivate_trigger"),
            JsonValue::Number(hyst.reactivate_trigger),
        ),
        (
            String::from("hysteresis_invest_trigger"),
            JsonValue::Number(hyst.invest_trigger),
        ),
        (
            String::from("mothballing_active"),
            JsonValue::Bool(hyst.mothballing_active),
        ),
        (
            String::from("hysteresis_residual_norm"),
            JsonValue::Number(hyst.residual_norm),
        ),
    ]);

    emit_output(json_mode, &obj, || {
        println!("=== Dixit-Pindyck (1994) Analytical GBM Real Options ===");
        println!(
            "Fundamental roots: beta1={:.12}, beta2={:.12}",
            entry.roots.beta1, entry.roots.beta2
        );
        println!(
            "Perpetual entry trigger P_I*: {:.12} (Marshallian={:.6}, wedge={:.6}x)",
            entry.entry_trigger, entry.marshallian_trigger, entry.option_multiplier
        );
        println!(
            "4-Trigger Hysteresis (mothballing_active={}):",
            hyst.mothballing_active
        );
        println!(
            "  P_A* = {:.12} < P_M* = {:.12} < P_R* = {:.12} < P_I* = {:.12} (res={:.3e})",
            hyst.abandon_trigger,
            hyst.mothball_trigger,
            hyst.reactivate_trigger,
            hyst.invest_trigger,
            hyst.residual_norm
        );
    })
}

fn cmd_pde(opts: &CliFlags, json_mode: bool) -> Result<()> {
    let rho = opts.get_f64("rho", 0.08)?;
    let delta = opts.get_f64("delta", 0.04)?;
    let sigma = opts.get_f64("sigma", 0.25)?;
    let cost = opts.get_f64("cost", 10.0)?;
    let invest = opts.get_f64("invest", 100.0)?;
    let nx = opts.get_usize("nx", 200)?;
    let ntau = opts.get_usize("ntau", 1000)?;
    let horizon = opts.get_f64("horizon", 100.0)?;

    let ana = solve_perpetual_entry(&GbmOptionParams {
        rho,
        delta,
        sigma,
        operating_cost: cost,
        investment_cost: invest,
    })?;

    let process = PdeProcess::Gbm { rho, delta, sigma };
    let spec = PdeOptionSpec::PerpetualFlowEntry {
        operating_cost: cost,
        investment_cost: invest,
    };

    let cn = solve_crank_nicolson_free_boundary(
        &process,
        &spec,
        &PdeGridConfig {
            x_min: (ana.entry_trigger * 0.02).ln(),
            x_max: (ana.entry_trigger * 4.0).ln(),
            n_x: nx,
            horizon,
            n_tau: ntau,
            theta: 0.5,
            rannacher_steps: 4,
            lcp_method: LcpMethod::BrennanSchwartz,
        },
    )?;

    let ss = solve_steady_state_free_boundary(
        &process,
        &spec,
        &SteadyStatePdeConfig {
            far_field_x: (ana.entry_trigger * 0.01).ln(),
            n_nodes: 36,
            tol: 1e-13,
            max_iter: 100,
        },
    )?;

    let ss_rel_err = (ss.free_boundary_price - ana.entry_trigger).abs() / ana.entry_trigger;
    let cn_rel_err = (cn.free_boundary_price - ana.entry_trigger).abs() / ana.entry_trigger;

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("pde")),
        ),
        (
            String::from("analytical_trigger"),
            JsonValue::Number(ana.entry_trigger),
        ),
        (
            String::from("steady_state_chebyshev_trigger"),
            JsonValue::Number(ss.free_boundary_price),
        ),
        (
            String::from("steady_state_rel_error"),
            JsonValue::Number(ss_rel_err),
        ),
        (
            String::from("crank_nicolson_trigger"),
            JsonValue::Number(cn.free_boundary_price),
        ),
        (
            String::from("crank_nicolson_rel_error"),
            JsonValue::Number(cn_rel_err),
        ),
        (
            String::from("max_lcp_residual"),
            JsonValue::Number(cn.max_lcp_residual),
        ),
    ]);

    emit_output(json_mode, &obj, || {
        println!("=== Crank-Nicolson ({nx}x{ntau}) & Chebyshev Free-Boundary PDE ===");
        println!(
            "Analytical GBM trigger P*:         {:.12}",
            ana.entry_trigger
        );
        println!(
            "Steady-state spectral PDE P*:      {:.12} (rel_err={:.3e})",
            ss.free_boundary_price, ss_rel_err
        );
        println!(
            "Crank-Nicolson ({nx}x{ntau}) PDE P*: {:.12} (rel_err={:.3e}, LCP_res={:.3e})",
            cn.free_boundary_price, cn_rel_err, cn.max_lcp_residual
        );
    })
}

fn cmd_lsmc(opts: &CliFlags, json_mode: bool) -> Result<()> {
    let paths = opts.get_usize("paths", 50_000)?;
    let oos_paths = opts.get_usize("oos-paths", 20_000)?;
    let steps = opts.get_usize("steps", 50)?;
    let horizon = opts.get_f64("horizon", 5.0)?;
    let threads = opts.get_usize("threads", 0)?;
    let seed = opts.get_u64("seed", 42)?;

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
    let strike = params.spot0();

    let euro = schwartz_smith_european_call(&params, strike, horizon)?;
    let t0 = Instant::now();
    let res = solve_lsmc_schwartz_smith(
        &params,
        &RealOptionPayoffSpec::AmericanSpotCall { strike },
        &LsmcConfig {
            n_paths: paths,
            n_steps: steps,
            horizon,
            antithetic: true,
            basis: RegressionBasis::ChebyshevTotalDegree(3),
            ridge_lambda: 1e-12,
            seed,
            n_threads: threads,
            n_oos_paths: oos_paths,
        },
    )?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("lsmc")),
        ),
        (String::from("spot0"), JsonValue::Number(strike)),
        (String::from("european_call_exact"), JsonValue::Number(euro)),
        (
            String::from("american_lsmc_in_sample"),
            JsonValue::Number(res.value_in_sample),
        ),
        (
            String::from("se_in_sample"),
            JsonValue::Number(res.se_in_sample),
        ),
        (
            String::from("american_lsmc_out_of_sample"),
            opt_num(res.value_out_of_sample),
        ),
        (
            String::from("se_out_of_sample"),
            opt_num(res.se_out_of_sample),
        ),
        (
            String::from("exercise_fraction"),
            JsonValue::Number(res.exercise_fraction),
        ),
        (
            String::from("n_paths_used"),
            JsonValue::Number(res.n_paths_used as f64),
        ),
        (
            String::from("n_threads_used"),
            JsonValue::Number(res.n_threads_used as f64),
        ),
        (String::from("elapsed_ms"), JsonValue::Number(elapsed_ms)),
    ]);

    emit_output(json_mode, &obj, || {
        println!(
            "=== 2-Factor Schwartz-Smith Parallel LSMC ({} paths, {} threads) ===",
            res.n_paths_used, res.n_threads_used
        );
        println!("Exact European call lower bound: {:.6}", euro);
        println!(
            "LSMC in-sample American value:   {:.6} (SE={:.6})",
            res.value_in_sample, res.se_in_sample
        );
        if let (Some(voos), Some(seoos)) = (res.value_out_of_sample, res.se_out_of_sample) {
            println!(
                "LSMC out-of-sample value:        {:.6} (SE={:.6})",
                voos, seoos
            );
        }
        println!(
            "Mean exercise time / fraction:   {:.3} yr / {:.2}% ({:.2} ms)",
            res.mean_exercise_time,
            100.0 * res.exercise_fraction,
            elapsed_ms
        );
    })
}

fn cmd_salant(opts: &CliFlags, json_mode: bool) -> Result<()> {
    let s_cartel = opts.get_f64("s-cartel", 600.0)?;
    let s_fringe = opts.get_f64("s-fringe", 400.0)?;
    let c_cartel = opts.get_f64("c-cartel", 10.0)?;
    let c_fringe = opts.get_f64("c-fringe", 10.0)?;
    let r = opts.get_f64("r", 0.05)?;
    let a = opts.get_f64("a", 120.0)?;
    let b = opts.get_f64("b", 1.0)?;

    let params = SalantParams {
        s_cartel,
        s_fringe,
        c_cartel,
        c_fringe,
        r,
        demand: DemandSpec::Linear {
            a,
            b,
            backstop: opts.get_opt_f64("backstop")?,
        },
    };

    let olne = solve_salant_olne(&params, 101)?;
    let mpne_opt = if opts.has_switch("mpne") {
        Some(solve_salant_mpne(&params, &SalantMpneConfig::default())?)
    } else {
        None
    };

    let mut fields = vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("salant")),
        ),
        (
            String::from("t_fringe_exhaustion"),
            JsonValue::Number(olne.t_fringe_exhaustion),
        ),
        (
            String::from("t_cartel_exhaustion"),
            JsonValue::Number(olne.t_cartel_exhaustion),
        ),
        (
            String::from("competitive_exhaustion"),
            JsonValue::Number(olne.competitive_exhaustion),
        ),
        (
            String::from("monopoly_exhaustion"),
            JsonValue::Number(olne.monopoly_exhaustion),
        ),
        (
            String::from("initial_price_nash"),
            JsonValue::Number(olne.initial_price),
        ),
        (
            String::from("initial_price_competitive"),
            JsonValue::Number(olne.competitive_price0),
        ),
        (
            String::from("initial_price_monopoly"),
            JsonValue::Number(olne.monopoly_price0),
        ),
        (
            String::from("cartel_npv_olne"),
            JsonValue::Number(olne.cartel_npv),
        ),
        (
            String::from("fringe_npv_olne"),
            JsonValue::Number(olne.fringe_npv),
        ),
        (
            String::from("residual_norm"),
            JsonValue::Number(olne.residual_norm),
        ),
    ];
    if let Some(ref mp) = mpne_opt {
        fields.push((
            String::from("cartel_npv_mpne"),
            JsonValue::Number(mp.cartel_npv),
        ));
        fields.push((
            String::from("fringe_npv_mpne"),
            JsonValue::Number(mp.fringe_npv),
        ));
    }
    let obj = JsonValue::Object(fields);

    emit_output(json_mode, &obj, || {
        println!("=== Salant (1976) OPEC Dominant-Firm Competitive-Fringe Equilibrium ===");
        println!(
            "Exhaustion dates: T_F={:.6} < T_comp={:.6} < T_C={:.6} < T_mon={:.6}",
            olne.t_fringe_exhaustion,
            olne.competitive_exhaustion,
            olne.t_cartel_exhaustion,
            olne.monopoly_exhaustion
        );
        println!(
            "Initial prices:   P_comp(0)={:.6} < P_Nash(0)={:.6} < P_mon(0)={:.6}",
            olne.competitive_price0, olne.initial_price, olne.monopoly_price0
        );
        println!(
            "OLNE NPVs:        Cartel={:.6}, Fringe={:.6}, Welfare={:.6} (res={:.3e})",
            olne.cartel_npv, olne.fringe_npv, olne.total_welfare, olne.residual_norm
        );
        if let Some(ref mp) = mpne_opt {
            println!(
                "MPNE NPVs:        Cartel={:.6}, Fringe={:.6} (stage_res={:.3e})",
                mp.cartel_npv, mp.fringe_npv, mp.max_stage_residual
            );
        }
    })
}

fn cmd_calibrate(opts: &CliFlags, json_mode: bool) -> Result<()> {
    let csv_path = resolve_default_pinksheet_path(opts.get_str("csv").or_else(|| opts.get_str("input")))
        .ok_or_else(|| {
            HotellingError::invalid_param(
                "csv",
                "provide `--csv <path>` or set `$REAL_DATA_DIR` containing `wb_energy_commodities_real.csv`",
            )
        })?;
    let threads = resolve_threads(opts.get_usize("threads", 0)?);

    if opts.has_switch("list") {
        let items = list_pinksheet_commodities(&csv_path)?;
        let arr: Vec<JsonValue> = items
            .iter()
            .map(|(c, u, n)| {
                JsonValue::Object(vec![
                    (String::from("commodity"), JsonValue::String(c.clone())),
                    (String::from("unit"), JsonValue::String(u.clone())),
                    (String::from("observations"), JsonValue::Number(*n as f64)),
                ])
            })
            .collect();
        return emit_output(json_mode, &JsonValue::Array(arr), || {
            for (c, u, n) in &items {
                println!("{c:<28} {u:<12} ({n} obs)");
            }
        });
    }

    let commodity = opts.get_str("commodity").unwrap_or("Tin");
    let series = load_pinksheet_series(&csv_path, commodity)?;
    let gbm = estimate_gbm_mle(&series.prices, series.dt_years)?;
    let ou = estimate_ou_mle(&series.prices, series.dt_years)?;
    let ss = estimate_schwartz_smith_kalman(
        &series.prices,
        &SchwartzSmithCalibrationConfig {
            dt_years: series.dt_years,
            fixed_obs_noise: Some(0.0),
            ..SchwartzSmithCalibrationConfig::default()
        },
    )?;
    let mr_test = test_hotelling_mean_reversion(&series.prices, 0, None)?;
    let diag = compute_series_diagnostics(&ss.standardized_innovations, 12)?;
    let lr_ou_vs_ss = likelihood_ratio_test(ou.log_likelihood, ss.log_likelihood, 2)?;
    let boot = stationary_block_bootstrap_gbm_parallel(
        &series.prices,
        series.dt_years,
        250,
        9.0,
        2026,
        threads,
    )?;

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("calibrate")),
        ),
        (
            String::from("csv_path"),
            JsonValue::String(csv_path.display().to_string()),
        ),
        (
            String::from("commodity"),
            JsonValue::String(series.commodity.clone()),
        ),
        (String::from("unit"), JsonValue::String(series.unit.clone())),
        (
            String::from("n_observations"),
            JsonValue::Number(series.len() as f64),
        ),
        (String::from("gbm_alpha"), JsonValue::Number(gbm.alpha)),
        (String::from("gbm_sigma"), JsonValue::Number(gbm.sigma)),
        (
            String::from("gbm_se_sigma"),
            JsonValue::Number(gbm.se_sigma),
        ),
        (
            String::from("gbm_bootstrap_se_sigma"),
            JsonValue::Number(boot.std_errors[1]),
        ),
        (String::from("ou_kappa"), JsonValue::Number(ou.kappa)),
        (
            String::from("ou_half_life_years"),
            JsonValue::Number(ou.half_life_years),
        ),
        (String::from("ou_sigma"), JsonValue::Number(ou.sigma)),
        (String::from("ss_kappa"), JsonValue::Number(ss.kappa)),
        (
            String::from("ss_sigma_chi"),
            JsonValue::Number(ss.sigma_chi),
        ),
        (String::from("ss_sigma_xi"), JsonValue::Number(ss.sigma_xi)),
        (String::from("ss_rho"), JsonValue::Number(ss.rho_chi_xi)),
        (
            String::from("mean_reversion_hac_t"),
            JsonValue::Number(mr_test.t_stat_hac),
        ),
        (
            String::from("lr_ou_vs_ss_stat"),
            JsonValue::Number(lr_ou_vs_ss.lr_stat),
        ),
        (
            String::from("lr_ou_vs_ss_pvalue"),
            JsonValue::Number(lr_ou_vs_ss.p_value),
        ),
        (
            String::from("kalman_ljung_box_q12"),
            JsonValue::Number(diag.ljung_box_q),
        ),
        (
            String::from("kalman_jarque_bera"),
            JsonValue::Number(diag.jarque_bera_stat),
        ),
    ]);

    emit_output(json_mode, &obj, || {
        println!(
            "=== Empirical World Bank Pink Sheet Calibration: {} ({}, {} obs, {}..{}) ===",
            series.commodity,
            series.unit,
            series.len(),
            series.dates.first().map_or("", String::as_str),
            series.dates.last().map_or("", String::as_str),
        );
        println!(
            "GBM MLE:            alpha={:.5} (SE={:.5}), sigma={:.5} (SE={:.5}, BootSE={:.5}), LL={:.2}",
            gbm.alpha, gbm.se_alpha, gbm.sigma, gbm.se_sigma, boot.std_errors[1], gbm.log_likelihood
        );
        println!(
            "1F Schwartz OU:     kappa={:.5} (half-life={:.2} yr), theta={:.4}, sigma={:.5}, LL={:.2}",
            ou.kappa, ou.half_life_years, ou.theta, ou.sigma, ou.log_likelihood
        );
        println!(
            "2F Schwartz-Smith:  kappa={:.5}, mu_xi={:.5}, sig_chi={:.5}, sig_xi={:.5}, rho={:.4}, LL={:.2}",
            ss.kappa, ss.mu_xi, ss.sigma_chi, ss.sigma_xi, ss.rho_chi_xi, ss.log_likelihood
        );
        println!(
            "Diagnostics:        HAC MR t={:.3} (p={:.4}), LR(2F vs 1F)={:.2} (p={:.4e}), LB-Q(12)={:.2}, JB={:.2}",
            mr_test.t_stat_hac,
            mr_test.p_value_hac,
            lr_ou_vs_ss.lr_stat,
            lr_ou_vs_ss.p_value,
            diag.ljung_box_q,
            diag.jarque_bera_stat
        );
    })
}

fn cmd_benchmark(opts: &CliFlags, json_mode: bool) -> Result<()> {
    let input_path =
        resolve_default_pinksheet_path(opts.get_str("csv").or_else(|| opts.get_str("input")));
    let lsmc_paths = opts.get_usize("paths", 50_000)?;
    let threads = resolve_threads(opts.get_usize("threads", 0)?);
    let pass = run_single_bench_pass(
        input_path.as_deref(),
        opts.get_str("commodity"),
        opts.get_opt_f64("dt")?,
        lsmc_paths,
        threads,
    )?;

    let obj = JsonValue::Object(vec![
        (
            String::from("subcommand"),
            JsonValue::String(String::from("benchmark")),
        ),
        (
            String::from("hotelling_chebyshev_rent_rel_err"),
            JsonValue::Number(pass.hotelling_rent_err),
        ),
        (
            String::from("hotelling_100p_vfi_pv"),
            JsonValue::Number(pass.hotelling_vfi_pv),
        ),
        (
            String::from("hotelling_ms"),
            JsonValue::Number(pass.hotelling_ms),
        ),
        (
            String::from("dixit_pindyck_trigger"),
            JsonValue::Number(pass.dp_trigger),
        ),
        (
            String::from("pde_steady_state_rel_err"),
            JsonValue::Number(pass.pde_ss_err),
        ),
        (
            String::from("pde_200x1000_cn_trigger"),
            JsonValue::Number(pass.pde_cn_trigger),
        ),
        (String::from("pde_ms"), JsonValue::Number(pass.pde_ms)),
        (
            String::from("lsmc_50k_in_sample"),
            JsonValue::Number(pass.lsmc_val),
        ),
        (String::from("lsmc_50k_se"), JsonValue::Number(pass.lsmc_se)),
        (
            String::from("lsmc_threads"),
            JsonValue::Number(pass.lsmc_threads as f64),
        ),
        (String::from("lsmc_ms"), JsonValue::Number(pass.lsmc_ms)),
        (
            String::from("salant_residual_norm"),
            JsonValue::Number(pass.salant_res),
        ),
        (String::from("salant_ms"), JsonValue::Number(pass.salant_ms)),
        (
            String::from("empirical_series"),
            JsonValue::String(pass.emp_series.clone()),
        ),
        (
            String::from("empirical_obs"),
            JsonValue::Number(pass.emp_obs as f64),
        ),
        (
            String::from("empirical_gbm_sigma"),
            JsonValue::Number(pass.emp_sigma),
        ),
        (
            String::from("total_elapsed_ms"),
            JsonValue::Number(pass.total_ms),
        ),
    ]);

    emit_output(json_mode, &obj, || {
        println!("=== hotelling-rs Parity & Scale Benchmark Suite ===");
        println!(
            "1. Hotelling (100-period VFI + Chebyshev): rent_rel_err={:.3e}, VFI_PV={:.4} ({:.2} ms)",
            pass.hotelling_rent_err, pass.hotelling_vfi_pv, pass.hotelling_ms
        );
        println!(
            "2. Dixit-Pindyck & 200x1000 CN PDE:        P*={:.9}, SS_err={:.3e}, CN_P*={:.6} ({:.2} ms)",
            pass.dp_trigger, pass.pde_ss_err, pass.pde_cn_trigger, pass.pde_ms
        );
        println!(
            "3. 50k-path 2F Schwartz-Smith LSMC:        V0={:.6} +/- {:.6} [{} threads] ({:.2} ms)",
            pass.lsmc_val, pass.lsmc_se, pass.lsmc_threads, pass.lsmc_ms
        );
        println!(
            "4. Salant OPEC-Fringe OLNE:                res={:.3e} ({:.2} ms)",
            pass.salant_res, pass.salant_ms
        );
        if pass.emp_obs > 0 {
            println!(
                "5. World Bank Pink Sheet Empirical:        {} ({} obs), sigma={:.5}",
                pass.emp_series, pass.emp_obs, pass.emp_sigma
            );
        }
        println!("Total suite runtime: {:.2} ms", pass.total_ms);
    })
}

fn dispatch(args: &[String]) -> Result<()> {
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };

    if matches!(cmd, "-h" | "--help" | "help") {
        print_usage();
        return Ok(());
    }
    if matches!(cmd, "-V" | "--version") {
        println!("hotelling {VERSION}");
        return Ok(());
    }

    let opts = CliFlags::parse(&args[1..])?;
    if opts.has_switch("help") {
        print_usage();
        return Ok(());
    }
    let json_mode = opts.has_switch("json");

    match cmd {
        "estimate" => cmd_estimate(&opts),
        "parity" => cmd_parity(&opts),
        "bench" => cmd_bench(&opts),
        "demo" => cmd_demo(&opts, json_mode),
        "hotelling" => cmd_hotelling(&opts, json_mode),
        "pindyck" => cmd_pindyck(&opts, json_mode),
        "real-options" => cmd_real_options(&opts, json_mode),
        "pde" => cmd_pde(&opts, json_mode),
        "lsmc" => cmd_lsmc(&opts, json_mode),
        "salant" => cmd_salant(&opts, json_mode),
        "calibrate" => cmd_calibrate(&opts, json_mode),
        "benchmark" => cmd_benchmark(&opts, json_mode),
        unknown => Err(HotellingError::invalid_param(
            "subcommand",
            format!("unrecognized subcommand `{unknown}`; run `hotelling --help`"),
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
