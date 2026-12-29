#!/usr/bin/env python3
"""Deterministic benchmark data generator for hotelling-rs.

Generates two CSV datasets in benchmarks/data/ matching the canonical World Bank
Pink Sheet schema accepted by hotelling-cli (`freq,variant,date,commodity,unit,value`):
  (a) parity.csv — exact verbatim empirical monthly `Tin` series (799 rows,
      1960-01-01..2026-07-01) extracted from $REAL_DATA_DIR/wb_energy_commodities_real.csv
      (World Bank Commodity Markets "Pink Sheet", b1/finobservatory/data/parquet/wb_pinksheet.parquet).
  (b) scale.csv  — deterministic (seed=42) 10,000-observation daily commodity series
      calibrated directly via exact Gaussian OU MLE to the empirical World Bank
      Pink Sheet `Urea` (natural-gas feedstock fertilizer) series, giving robust
      mean-reverting dynamics and meaningful Rust vs. Python/R/Stata wall-clock separation.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
PARITY_COMMODITY = "Tin"
SCALE_CALIBRATION_COMMODITY = "Urea"
SCALE_N_OBS = 10_000
SCALE_DT_YEARS = 1.0 / 252.0


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def locate_real_pinksheet() -> Path:
    real_dir = os.environ.get("REAL_DATA_DIR")
    if real_dir:
        for name in ("wb_energy_commodities_real.csv", "wb_energy_commodities.csv"):
            cand = Path(real_dir) / name
            if cand.is_file():
                return cand
    fixture = (
        repo_root()
        / "crates"
        / "hotelling-core"
        / "tests"
        / "fixtures"
        / "wb_pinksheet_exhaustible_slice.csv"
    )
    if fixture.is_file():
        return fixture
    raise FileNotFoundError(
        "Could not locate World Bank Pink Sheet CSV in $REAL_DATA_DIR or tests/fixtures/"
    )


def fit_ou_mle(prices: np.ndarray, dt_years: float) -> dict[str, float]:
    """Exact conditional Gaussian AR(1) MLE for 1-factor log-price OU."""
    y = np.log(np.asarray(prices, dtype=np.float64))
    y_prev = y[:-1]
    y_curr = y[1:]
    m_prev = float(np.mean(y_prev))
    m_curr = float(np.mean(y_curr))
    dx = y_prev - m_prev
    dy = y_curr - m_curr
    phi = float(np.dot(dx, dy) / np.dot(dx, dx))
    if not (0.0 < phi < 1.0):
        raise ValueError(f"Non-stationary OU calibration estimate phi={phi}")
    c_hat = m_curr - phi * m_prev
    resid = y_curr - c_hat - phi * y_prev
    sigma_eps2 = float(np.mean(resid * resid))
    kappa = -np.log(phi) / dt_years
    theta = c_hat / (1.0 - phi)
    sigma = float(np.sqrt(2.0 * kappa * sigma_eps2 / (1.0 - phi * phi)))
    return {
        "kappa": float(kappa),
        "theta": float(theta),
        "sigma": sigma,
        "phi_monthly": phi,
        "half_life_years": float(np.log(2.0) / kappa),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_parity_csv(src_df: pd.DataFrame, out_path: Path) -> dict[str, object]:
    sub = (
        src_df.loc[src_df["commodity"] == PARITY_COMMODITY]
        .copy()
        .sort_values("date", kind="mergesort")
        .reset_index(drop=True)
    )
    if sub.empty:
        raise ValueError(f"Commodity {PARITY_COMMODITY!r} missing from source CSV")
    if sub["date"].duplicated().any():
        raise ValueError(f"Duplicate dates detected for {PARITY_COMMODITY!r}")
    if (sub["value"] <= 0.0).any() or sub["value"].isna().any():
        raise ValueError(f"Non-positive or NaN prices detected for {PARITY_COMMODITY!r}")

    cols = ["freq", "variant", "date", "commodity", "unit", "value"]
    sub = sub[cols]
    sub.to_csv(out_path, index=False, float_format="%.12g")

    return {
        "path": str(out_path),
        "source_type": "real_empirical_verbatim",
        "commodity": PARITY_COMMODITY,
        "unit": str(sub["unit"].iloc[0]),
        "freq": str(sub["freq"].iloc[0]),
        "rows": len(sub),
        "date_start": str(sub["date"].iloc[0]),
        "date_end": str(sub["date"].iloc[-1]),
        "bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
    }


def generate_scale_csv(src_df: pd.DataFrame, out_path: Path) -> dict[str, object]:
    cal_sub = (
        src_df.loc[src_df["commodity"] == SCALE_CALIBRATION_COMMODITY]
        .copy()
        .sort_values("date", kind="mergesort")
        .reset_index(drop=True)
    )
    if cal_sub.empty:
        raise ValueError(
            f"Calibration commodity {SCALE_CALIBRATION_COMMODITY!r} missing from source CSV"
        )
    cal_unit = str(cal_sub["unit"].iloc[0])
    ou_params = fit_ou_mle(cal_sub["value"].to_numpy(dtype=np.float64), 1.0 / 12.0)

    rng = np.random.default_rng(SEED)
    kappa = ou_params["kappa"]
    theta = ou_params["theta"]
    sigma = ou_params["sigma"]

    phi = float(np.exp(-kappa * SCALE_DT_YEARS))
    sd_eps = float(np.sqrt(sigma * sigma * (1.0 - phi * phi) / (2.0 * kappa)))

    # Simulate exact stationary Gaussian OU discretization with fixed seed=42
    innovations = rng.standard_normal(SCALE_N_OBS - 1) * sd_eps
    log_p = np.empty(SCALE_N_OBS, dtype=np.float64)
    log_p[0] = float(np.log(cal_sub["value"].iloc[0]))
    drift_const = theta * (1.0 - phi)
    for t in range(1, SCALE_N_OBS):
        log_p[t] = drift_const + phi * log_p[t - 1] + innovations[t - 1]

    prices = np.exp(log_p)
    dates = pd.bdate_range(start="1986-01-02", periods=SCALE_N_OBS).strftime("%Y-%m-%d")

    scale_commodity = f"{SCALE_CALIBRATION_COMMODITY}_Calibrated_Daily"
    out_df = pd.DataFrame(
        {
            "freq": "daily",
            "variant": "benchmark_calibrated_ou_daily",
            "date": dates,
            "commodity": scale_commodity,
            "unit": cal_unit,
            "value": prices,
        }
    )
    out_df.to_csv(out_path, index=False, float_format="%.10f")

    return {
        "path": str(out_path),
        "source_type": "deterministic_ou_calibrated_to_real_pinksheet",
        "seed": SEED,
        "calibration_commodity": SCALE_CALIBRATION_COMMODITY,
        "calibration_rows": len(cal_sub),
        "calibration_ou_mle": ou_params,
        "commodity": scale_commodity,
        "unit": cal_unit,
        "freq": "daily",
        "dt_years": SCALE_DT_YEARS,
        "rows": len(out_df),
        "date_start": str(dates[0]),
        "date_end": str(dates[-1]),
        "min_price": float(np.min(prices)),
        "max_price": float(np.max(prices)),
        "bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
    }


def main() -> None:
    src_path = locate_real_pinksheet()
    src_df = pd.read_csv(src_path)
    required_cols = {"freq", "variant", "date", "commodity", "unit", "value"}
    missing = required_cols - set(src_df.columns)
    if missing:
        raise ValueError(f"Source CSV {src_path} missing required columns: {sorted(missing)}")

    out_dir = repo_root() / "benchmarks" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    parity_meta = generate_parity_csv(src_df, out_dir / "parity.csv")
    scale_meta = generate_scale_csv(src_df, out_dir / "scale.csv")

    manifest = {
        "seed": SEED,
        "source_csv": str(src_path),
        "source_rows": len(src_df),
        "parity": parity_meta,
        "scale": scale_meta,
    }
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
