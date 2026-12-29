#!/usr/bin/env python3
"""Run compiled Rust release CLI and independent Python oracle, verify 1e-9 parity, and report speedups."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Allow importing exact Kalman filter helper for parameter-matched likelihood parity check
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_python

PARITY_TOL = 1e-9


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def locate_or_build_rust_cli() -> Path:
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", repo_root() / "target"))
    candidates = [target_dir / "release" / "hotelling", target_dir / "release" / "hotelling-cli"]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    subprocess.run(
        ["cargo", "build", "--release", "-p", "hotelling-cli"],
        cwd=repo_root(),
        check=True,
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"Rust release binary not found under {target_dir / 'release'}")


def run_cmd_timed_rss(cmd: list[str]) -> tuple[float, float, subprocess.CompletedProcess[str] | None]:
    """Run a subprocess, capturing wall-clock ms and exact child peak RSS MB via os.wait4."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _, status, rusage = os.wait4(proc.pid, 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stdout = proc.stdout.read() if proc.stdout else ""
    stderr = proc.stderr.read() if proc.stderr else ""
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    rss_raw = rusage.ru_maxrss
    rss_mb = float(rss_raw) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss_raw) / 1024.0
    rc = os.waitstatus_to_exitcode(status)
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}\nSTDERR:\n{stderr}")
    return elapsed_ms, rss_mb, subprocess.CompletedProcess(cmd, rc, stdout, stderr)


def run_rust_parity(bin_path: Path, csv_path: Path, paths: int) -> tuple[dict[str, object], float, float]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = Path(tmp.name)
    try:
        wall_ms, rss_mb, _ = run_cmd_timed_rss(
            [str(bin_path), "parity", "--input", str(csv_path), "--paths", str(paths), "--quiet", "--output", str(out_path)]
        )
        data = json.loads(out_path.read_text(encoding="utf-8"))
        return data, wall_ms, rss_mb
    finally:
        out_path.unlink(missing_ok=True)


def run_rust_bench(bin_path: Path, csv_path: Path, runs: int, paths: int) -> tuple[dict[str, object], float, float]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = Path(tmp.name)
    try:
        wall_ms, rss_mb, _ = run_cmd_timed_rss(
            [str(bin_path), "bench", "--input", str(csv_path), "--runs", str(runs), "--paths", str(paths), "--output", str(out_path)]
        )
        data = json.loads(out_path.read_text(encoding="utf-8"))
        return data, wall_ms, rss_mb
    finally:
        out_path.unlink(missing_ok=True)


def compare_scalar(
    name: str, rust_val: float | None, py_val: float | None, tol: float, use_rel_scale: bool = True
) -> dict[str, object]:
    if rust_val is None or py_val is None:
        passed = rust_val is None and py_val is None
        return {
            "metric": name,
            "rust": rust_val,
            "python": py_val,
            "abs_diff": None,
            "rel_diff": None,
            "tol": tol,
            "pass": passed,
        }
    rv = float(rust_val)
    pv = float(py_val)
    abs_diff = abs(rv - pv)
    denom = max(abs(rv), abs(pv), 1e-30)
    rel_diff = abs_diff / denom
    # Strict abs check for O(1) quantities; relative check only when magnitude > 1.0
    eff_diff = rel_diff if (use_rel_scale and denom > 1.0) else abs_diff
    return {
        "metric": name,
        "rust": rv,
        "python": pv,
        "abs_diff": abs_diff,
        "rel_diff": rel_diff,
        "effective_diff": eff_diff,
        "tol": tol,
        "pass": bool(math.isfinite(abs_diff) and eff_diff <= tol),
    }


def compare_parity_pair(
    label: str,
    rust: dict[str, object],
    py: dict[str, object],
    csv_path: Path,
    tol: float,
) -> dict[str, object]:
    strict_checks: list[dict[str, object]] = []
    def add(name: str, rv, pv, *, t: float = tol, rel_scale: bool = True) -> None:
        strict_checks.append(compare_scalar(name, rv, pv, t, use_rel_scale=rel_scale))

    # 1. Hotelling (1931)
    rh, ph = rust["hotelling"], py["hotelling"]
    for key in (
        "comp_t_analytical",
        "comp_t_bvp",
        "comp_p0_analytical",
        "comp_rent0_analytical",
        "comp_rent0_bvp",
        "comp_rent0_chebyshev",
        "comp_pv_analytical",
        "comp_pv_chebyshev",
        "comp_pv_vfi_100p",
        "mon_t_analytical",
        "mon_p0_analytical",
        "mon_pv_analytical",
    ):
        add(f"hotelling.{key}", rh[key], ph[key])

    # 2. Pindyck (1978)
    rp, pp = rust["pindyck"], py["pindyck"]
    for key in (
        "initial_price",
        "min_price",
        "price_min_time",
        "terminal_price",
        "cumulative_discoveries",
        "present_value",
    ):
        add(f"pindyck.{key}", rp[key], pp[key])

    # 3. Dixit-Pindyck (1994)
    rr, pr = rust["real_options"], py["real_options"]
    for key in (
        "beta1",
        "beta2",
        "entry_trigger",
        "marshallian_trigger",
        "option_multiplier",
        "d_trigger_d_sigma",
        "perm_entry_trigger",
        "perm_exit_trigger",
        "dixit1989_entry_trigger",
        "dixit1989_exit_trigger",
        "hyst_abandon_trigger",
        "hyst_mothball_trigger",
        "hyst_reactivate_trigger",
        "hyst_invest_trigger",
    ):
        add(f"real_options.{key}", rr[key], pr[key])

    # 4. Free-boundary PDEs
    rpde, ppde = rust["pde"], py["pde"]
    for key in ("ss_entry_trigger", "ss_abandon_trigger", "cn_200x1000_trigger"):
        add(f"pde.{key}", rpde[key], ppde[key])

    # 5. Schwartz-Smith exact European call
    add("lsmc.european_call_exact", rust["lsmc"]["european_call_exact"], py["lsmc"]["european_call_exact"])

    # 6. Salant (1976) OLNE
    rs, ps = rust["salant"], py["salant"]
    for key in (
        "t_phase0",
        "t_fringe_exhaustion",
        "t_cartel_exhaustion",
        "competitive_exhaustion",
        "monopoly_exhaustion",
        "lambda_fringe",
        "lambda_cartel",
        "initial_price_nash",
        "initial_price_comp",
        "initial_price_mon",
        "fringe_npv",
        "cartel_npv",
        "total_welfare",
    ):
        add(f"salant.{key}", rs[key], ps[key])

    # 7. Empirical calibration (closed-form MLE, OLS/HC1/NW/Cluster, Kalman LL at shared params)
    re, pe = rust["empirical"], py["empirical"]
    for key in (
        "gbm_alpha",
        "gbm_sigma",
        "gbm_se_alpha",
        "gbm_se_sigma",
        "gbm_log_likelihood",
        "mr_intercept",
        "mr_slope_beta",
        "mr_se_classical",
        "mr_se_hc1",
        "mr_se_newey_west",
        "mr_se_cluster",
        "mr_t_stat_hac",
        "mr_p_value_hac",
        "mr_r_squared",
    ):
        add(f"empirical.{key}", re[key], pe[key])

    if re["ou"]["stationary"] and pe["ou"]["stationary"]:
        for key in ("kappa", "theta", "sigma", "se_kappa", "se_theta", "se_sigma", "log_likelihood", "half_life_years"):
            add(f"empirical.ou.{key}", re["ou"][key], pe["ou"][key])

    # Exact Kalman filter LL + innovation diagnostics evaluated at Rust's MLE params
    series = bench_python.load_pinksheet_series(csv_path)
    y = np.log(series["prices"])
    ll_py_at_rust, innov_py_at_rust = bench_python.run_schwartz_smith_kalman(
        y,
        float(series["dt_years"]),
        float(re["ss_kappa"]),
        float(re["ss_mu_xi"]),
        float(re["ss_sigma_chi"]),
        float(re["ss_sigma_xi"]),
        float(re["ss_rho_chi_xi"]),
        0.0,
        store_series=True,
    )
    assert innov_py_at_rust is not None
    diag_py_at_rust = bench_python.compute_diagnostics(innov_py_at_rust, lags=12)
    add("empirical.kalman_ll_at_rust_params", re["ss_log_likelihood"], ll_py_at_rust)
    add("empirical.kalman_ljung_box_q12_at_rust_params", re["kalman_ljung_box_q12"], diag_py_at_rust["ljung_box_q12"])
    add("empirical.kalman_jarque_bera_at_rust_params", re["kalman_jarque_bera"], diag_py_at_rust["jarque_bera"])
    add("empirical.kalman_durbin_watson_at_rust_params", re["kalman_durbin_watson"], diag_py_at_rust["durbin_watson"])

    # Stochastic MC checks (different PRNGs: Xoshiro256** vs PCG64)
    rl, pl = rust["lsmc"], py["lsmc"]
    comb_se_is = math.sqrt(rl["se_in_sample"] ** 2 + pl["se_in_sample"] ** 2)
    diff_is = abs(rl["american_in_sample"] - pl["american_in_sample"])
    comb_se_oos = math.sqrt(rl["se_out_of_sample"] ** 2 + pl["se_out_of_sample"] ** 2)
    diff_oos = abs(rl["american_out_of_sample"] - pl["american_out_of_sample"])
    stochastic_checks = [
        {
            "metric": "lsmc.american_in_sample",
            "rust": rl["american_in_sample"],
            "python": pl["american_in_sample"],
            "abs_diff": diff_is,
            "combined_se": comb_se_is,
            "z_score": diff_is / comb_se_is if comb_se_is > 0 else 0.0,
            "pass": bool(diff_is <= 4.0 * comb_se_is),
        },
        {
            "metric": "lsmc.american_out_of_sample",
            "rust": rl["american_out_of_sample"],
            "python": pl["american_out_of_sample"],
            "abs_diff": diff_oos,
            "combined_se": comb_se_oos,
            "z_score": diff_oos / comb_se_oos if comb_se_oos > 0 else 0.0,
            "pass": bool(diff_oos <= 4.0 * comb_se_oos),
        },
        {
            "metric": "empirical.gbm_boot_se_sigma_info",
            "rust": re["gbm_boot_se_sigma"],
            "python": pe["gbm_boot_se_sigma"],
            "abs_diff": abs(re["gbm_boot_se_sigma"] - pe["gbm_boot_se_sigma"]),
            "rel_diff": abs(re["gbm_boot_se_sigma"] - pe["gbm_boot_se_sigma"]) / max(abs(re["gbm_boot_se_sigma"]), 1e-30),
            "pass": bool(abs(re["gbm_boot_se_sigma"] - pe["gbm_boot_se_sigma"]) / max(abs(re["gbm_boot_se_sigma"]), 1e-30) < 0.25),
        },
    ]

    # Independent optimizer summary (spot-only 2F Schwartz-Smith can have flat ridges)
    opt_ll_diff = abs(re["ss_log_likelihood"] - pe["ss_log_likelihood"])
    optimizer_note = {
        "rust_ss_log_likelihood": re["ss_log_likelihood"],
        "python_ss_log_likelihood": pe["ss_log_likelihood"],
        "abs_diff_ll": opt_ll_diff,
        "rust_ss_sigma_xi": re["ss_sigma_xi"],
        "python_ss_sigma_xi": pe["ss_sigma_xi"],
        "rust_ss_kappa": re["ss_kappa"],
        "python_ss_kappa": pe["ss_kappa"],
    }

    max_abs = max((float(c["abs_diff"]) for c in strict_checks if c["abs_diff"] is not None), default=0.0)
    max_eff = max((float(c["effective_diff"]) for c in strict_checks if c.get("effective_diff") is not None), default=0.0)
    failed_strict = [c for c in strict_checks if not c["pass"]]
    failed_stoch = [c for c in stochastic_checks if not c["pass"]]

    # Boolean / structural invariants
    bool_ok = (
        rust["pindyck"]["is_u_shaped_price"] == py["pindyck"]["is_u_shaped_price"]
        and rust["empirical"]["ou"]["stationary"] == py["empirical"]["ou"]["stationary"]
    )

    return {
        "dataset": label,
        "n_observations": rust["n_observations"],
        "tolerance": tol,
        "strict_checks_total": len(strict_checks),
        "strict_checks_passed": len(strict_checks) - len(failed_strict),
        "max_abs_diff_strict": max_abs,
        "max_effective_diff_strict": max_eff,
        "boolean_invariants_match": bool_ok,
        "stochastic_checks": stochastic_checks,
        "independent_ss_optimizer": optimizer_note,
        "failed_strict": failed_strict,
        "failed_stochastic": failed_stoch,
        "all_strict_checks": strict_checks,
        "pass": bool(len(failed_strict) == 0 and len(failed_stoch) == 0 and bool_ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare hotelling-rs release CLI against Python reference")
    data_dir = repo_root() / "benchmarks" / "data"
    parser.add_argument("--parity-csv", type=Path, default=data_dir / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=data_dir / "scale.csv")
    parser.add_argument("--python-results", type=Path, default=repo_root() / "benchmarks" / "python_results.json")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--paths", type=int, default=50_000)
    parser.add_argument("--tol", type=float, default=PARITY_TOL)
    args = parser.parse_args()

    bin_path = locate_or_build_rust_cli()

    # Run fresh Python benchmark script subprocess to capture isolated Python peak RSS & timings
    py_script = Path(__file__).resolve().parent / "bench_python.py"
    py_wall_ms, py_rss_mb, _ = run_cmd_timed_rss(
        [
            sys.executable,
            str(py_script),
            "--parity-csv",
            str(args.parity_csv),
            "--scale-csv",
            str(args.scale_csv),
            "--output",
            str(args.python_results),
            "--runs",
            str(args.runs),
            "--paths",
            str(args.paths),
        ]
    )
    py_data = json.loads(args.python_results.read_text(encoding="utf-8"))

    # Run Rust release CLI on both parity.csv and scale.csv
    r_parity, r_parity_wall_ms, r_parity_rss_mb = run_rust_parity(bin_path, args.parity_csv, args.paths)
    r_p_bench, _, r_p_bench_rss_mb = run_rust_bench(bin_path, args.parity_csv, 1, args.paths)
    r_s_parity, r_s_parity_wall_ms, r_s_parity_rss_mb = run_rust_parity(bin_path, args.scale_csv, args.paths)
    r_s_bench, r_s_bench_wall_ms, r_s_bench_rss_mb = run_rust_bench(bin_path, args.scale_csv, args.runs, args.paths)

    parity_cmp = compare_parity_pair("parity.csv", r_parity, py_data["parity"], args.parity_csv, args.tol)
    scale_cmp = compare_parity_pair("scale.csv", r_s_parity, py_data["scale_parity"], args.scale_csv, args.tol)

    py_sb = py_data["scale_bench"]
    def speedup(py_ms: float, rust_ms: float) -> float:
        return round(float(py_ms) / max(float(rust_ms), 1e-6), 2)

    report = {
        "rust_binary": str(bin_path),
        "rust_threads": r_s_bench["n_threads_used"],
        "tolerance": args.tol,
        "overall_pass": bool(parity_cmp["pass"] and scale_cmp["pass"]),
        "parity_dataset": {k: v for k, v in parity_cmp.items() if k != "all_strict_checks"},
        "scale_dataset": {k: v for k, v in scale_cmp.items() if k != "all_strict_checks"},
        "benchmarks": {
            "parity_suite_parity_csv": {
                "rust_ms": r_parity["elapsed_ms"],
                "rust_wall_ms": r_parity_wall_ms,
                "python_ms": py_data["parity"]["elapsed_ms"],
                "speedup_x": speedup(py_data["parity"]["elapsed_ms"], r_parity["elapsed_ms"]),
                "rust_peak_rss_mb": r_parity_rss_mb,
            },
            "parity_suite_scale_csv": {
                "rust_ms": r_s_parity["elapsed_ms"],
                "rust_wall_ms": r_s_parity_wall_ms,
                "python_ms": py_data["scale_parity"]["elapsed_ms"],
                "speedup_x": speedup(py_data["scale_parity"]["elapsed_ms"], r_s_parity["elapsed_ms"]),
                "rust_peak_rss_mb": r_s_parity_rss_mb,
            },
            "bench_parity_csv": {
                "rust_median_warm_ms": r_p_bench["median_warm_ms"],
                "python_median_warm_ms": py_data["parity_bench"]["median_warm_ms"],
                "speedup_x": speedup(py_data["parity_bench"]["median_warm_ms"], r_p_bench["median_warm_ms"]),
                "rust_peak_rss_mb": r_p_bench_rss_mb,
            },
            "bench_scale_csv_median_of_3": {
                "rust_cold_ms": r_s_bench["cold_elapsed_ms"],
                "rust_median_warm_ms": r_s_bench["median_warm_ms"],
                "python_cold_ms": py_sb["cold_elapsed_ms"],
                "python_median_warm_ms": py_sb["median_warm_ms"],
                "total_speedup_x": speedup(py_sb["median_warm_ms"], r_s_bench["median_warm_ms"]),
                "rust_peak_rss_mb": r_s_bench_rss_mb,
                "python_peak_rss_mb": py_data["peak_rss_mb"],
                "components": {
                    "hotelling_100p_vfi_and_cheb": {
                        "rust_ms": r_s_bench["hotelling_ms"],
                        "python_ms": py_sb["hotelling_ms"],
                        "speedup_x": speedup(py_sb["hotelling_ms"], r_s_bench["hotelling_ms"]),
                    },
                    "pde_200x1000_cn_and_ss": {
                        "rust_ms": r_s_bench["pde_ms"],
                        "python_ms": py_sb["pde_ms"],
                        "speedup_x": speedup(py_sb["pde_ms"], r_s_bench["pde_ms"]),
                    },
                    "lsmc_50k_2f_plus_20k_oos": {
                        "rust_ms": r_s_bench["lsmc_ms"],
                        "python_ms": py_sb["lsmc_ms"],
                        "speedup_x": speedup(py_sb["lsmc_ms"], r_s_bench["lsmc_ms"]),
                    },
                    "salant_olne": {
                        "rust_ms": r_s_bench["salant_ms"],
                        "python_ms": py_sb["salant_ms"],
                        "speedup_x": speedup(py_sb["salant_ms"], r_s_bench["salant_ms"]),
                    },
                    "empirical_csv_gbm_ou": {
                        "rust_ms": r_s_bench["empirical_ms"],
                        "python_ms": py_sb["empirical_ms"],
                        "speedup_x": speedup(py_sb["empirical_ms"], r_s_bench["empirical_ms"]),
                    },
                },
            },
            "python_subprocess_total_wall_ms": py_wall_ms,
            "python_subprocess_peak_rss_mb": py_rss_mb,
            "rust_scale_bench_wall_ms": r_s_bench_wall_ms,
        },
    }

    print(json.dumps(report, indent=2))
    if not report["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
