"""Zero-extra-crate Python wrapper for the pure-Rust ``hotelling-rs`` engine.

Marshals NumPy arrays, Python sequences, pandas-like Series/DataFrames, or CSV
paths into the compiled ``hotelling`` CLI binary (package ``hotelling-cli``) and
returns structured dataclasses with ``numpy.ndarray`` fields (``dtype=float64``).

Only the Python standard library and ``numpy`` are required.

Examples
--------
Run built-in doctests (requires ``cargo build --release`` or ``HOTELLING_BIN``):

>>> import numpy as np
>>> ro = solve_real_options(rho=0.08, delta=0.04, sigma=0.25, cost=10.0, invest=100.0)
>>> isinstance(ro.hysteresis_triggers, np.ndarray)
True
>>> bool(np.all(np.diff(ro.hysteresis_triggers) > 0.0))
True
>>> round(float(ro.perpetual_entry_trigger), 6)
28.308609

>>> h = solve_hotelling(s0=100.0, r=0.05, a=120.0, b=2.0, c0=20.0)
>>> isinstance(h.present_values, np.ndarray) and h.present_values.shape == (3,)
True
>>> abs(float(h.exhaustion_times[0] - h.exhaustion_times[1])) < 1e-9
True

>>> s = solve_salant(s_cartel=600.0, s_fringe=400.0, c_cartel=10.0, c_fringe=10.0)
>>> bool(np.all(np.diff(s.exhaustion_times) > 0.0))
True

>>> rng = np.random.default_rng(42)
>>> dt = 1.0 / 12.0
>>> log_p = np.empty(120, dtype=np.float64)
>>> log_p[0] = 4.2
>>> for t in range(1, 120):
...     log_p[t] = 4.2 * (1.0 - np.exp(-0.5 * dt)) + np.exp(-0.5 * dt) * log_p[t - 1] + 0.06 * rng.standard_normal()
>>> est = estimate(np.exp(log_p), dt=dt, paths=500, bootstrap=50, permutations=50, threads=2)
>>> est.n_observations
120
>>> isinstance(est.gbm_params, np.ndarray) and est.gbm_params.shape == (2,)
True
>>> bool(est.gbm_params[1] > 0.0 and est.real_options_triggers[2] > est.real_options_triggers[1])
True
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - clear guidance if numpy missing
    raise ImportError(
        "hotelling_py requires NumPy (`pip install numpy`)."
    ) from exc

__all__ = [
    "EstimateResult",
    "HotellingClient",
    "HotellingError",
    "HotellingResult",
    "LsmcResult",
    "PdeResult",
    "PindyckResult",
    "RealOptionsResult",
    "SalantResult",
    "bench",
    "demo",
    "estimate",
    "find_binary",
    "parity",
    "solve_hotelling",
    "solve_lsmc",
    "solve_pde",
    "solve_pindyck",
    "solve_real_options",
    "solve_salant",
]

_PRICE_COL_CANDIDATES = ("value", "price", "spot", "close", "y")
_BINARY_NAMES = ("hotelling", "hotelling-cli")


class HotellingError(RuntimeError):
    """Raised when the Rust ``hotelling`` binary fails or inputs are invalid."""


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _candidate_bin_names() -> tuple[str, ...]:
    if os.name == "nt":
        return tuple(f"{name}.exe" for name in _BINARY_NAMES) + _BINARY_NAMES
    return _BINARY_NAMES


def find_binary(bin_path: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled Rust ``hotelling`` (``hotelling-cli``) executable.

    Search order:
    1. Explicit ``bin_path`` argument.
    2. ``HOTELLING_BIN`` environment variable.
    3. ``$CARGO_TARGET_DIR/{release,debug}/{hotelling,hotelling-cli}``.
    4. Repo-relative and CWD ``target/{release,debug}/{hotelling,hotelling-cli}``.
    5. ``PATH`` lookup for ``hotelling`` and ``hotelling-cli``.
    """
    if bin_path is not None:
        explicit = Path(bin_path).expanduser().resolve()
        if _is_executable(explicit):
            return explicit
        raise FileNotFoundError(f"hotelling binary not found or not executable: {explicit}")

    env_bin = os.environ.get("HOTELLING_BIN")
    if env_bin:
        cand = Path(env_bin).expanduser().resolve()
        if _is_executable(cand):
            return cand
        raise FileNotFoundError(f"HOTELLING_BIN is set but not executable: {cand}")

    names = _candidate_bin_names()
    target_roots: list[Path] = []

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        target_roots.append(Path(cargo_target).expanduser())

    repo_root = Path(__file__).resolve().parents[2]
    target_roots.append(repo_root / "target")
    cwd_target = Path.cwd() / "target"
    if cwd_target != repo_root / "target":
        target_roots.append(cwd_target)

    for root in target_roots:
        for profile in ("release", "debug"):
            for name in names:
                cand = root / profile / name
                if _is_executable(cand):
                    return cand.resolve()

    for name in _BINARY_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate compiled `hotelling` (`hotelling-cli`) binary. "
        "Build it with `cargo build --release` or set the HOTELLING_BIN environment variable."
    )


def _opt_float(value: Any) -> float:
    return float(value) if value is not None else float("nan")


def _extract_prices_and_dates(
    data: Any,
    dates: Sequence[Any] | None = None,
    price_col: str | None = None,
    date_col: str = "date",
) -> tuple[np.ndarray, list[str] | None]:
    """Normalize arrays, sequences, dicts, or DataFrame/Series objects to (prices, dates)."""
    extracted_dates: list[str] | None = None

    if hasattr(data, "columns") and hasattr(data, "__getitem__"):
        cols = [str(c) for c in data.columns]
        chosen_price = price_col
        if chosen_price is None:
            for cand in _PRICE_COL_CANDIDATES:
                if cand in cols:
                    chosen_price = cand
                    break
        if chosen_price is None or chosen_price not in cols:
            raise HotellingError(
                f"Could not find price column (tried {price_col or _PRICE_COL_CANDIDATES}); "
                f"available columns: {cols}"
            )
        prices = np.asarray(data[chosen_price], dtype=np.float64).reshape(-1)
        if dates is None and date_col in cols:
            extracted_dates = [str(d)[:10] for d in data[date_col]]
    elif isinstance(data, Mapping):
        chosen_price = price_col
        if chosen_price is None:
            for cand in _PRICE_COL_CANDIDATES:
                if cand in data:
                    chosen_price = cand
                    break
        if chosen_price is None or chosen_price not in data:
            raise HotellingError(
                f"Mapping must include a price key from {_PRICE_COL_CANDIDATES} or explicit `price_col`."
            )
        prices = np.asarray(data[chosen_price], dtype=np.float64).reshape(-1)
        if dates is None and date_col in data:
            extracted_dates = [str(d)[:10] for d in data[date_col]]
    else:
        raw_vals = data.to_numpy() if hasattr(data, "to_numpy") else data
        prices = np.asarray(raw_vals, dtype=np.float64).reshape(-1)

    if dates is not None:
        extracted_dates = [str(d)[:10] for d in dates]

    if extracted_dates is not None and len(extracted_dates) != len(prices):
        raise HotellingError(
            f"Length mismatch: got {len(prices)} prices and {len(extracted_dates)} dates."
        )

    valid_mask = np.isfinite(prices) & (prices > 0.0)
    clean_prices = prices[valid_mask]
    if clean_prices.size == 0:
        raise HotellingError("Input series has no finite strictly positive prices.")

    clean_dates: list[str] | None = None
    if extracted_dates is not None:
        clean_dates = [d for d, keep in zip(extracted_dates, valid_mask) if keep]

    return clean_prices, clean_dates


@contextlib.contextmanager
def _marshal_csv_input(
    data: str | os.PathLike[str] | Any,
    *,
    dates: Sequence[Any] | None = None,
    price_col: str | None = None,
    date_col: str = "date",
    min_obs: int = 3,
) -> Iterator[Path]:
    """Yield a CSV path directly for existing files or write a temporary CSV for in-memory data."""
    if isinstance(data, (str, os.PathLike)):
        path = Path(data).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {path}")
        yield path
        return

    prices, clean_dates = _extract_prices_and_dates(
        data, dates=dates, price_col=price_col, date_col=date_col
    )
    if prices.size < min_obs:
        raise HotellingError(
            f"Need at least {min_obs} finite positive prices, got {prices.size}."
        )

    with tempfile.TemporaryDirectory(prefix="hotelling_py_") as tmp_dir:
        csv_path = Path(tmp_dir) / "input.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if clean_dates is not None:
                writer.writerow(["date", "value"])
                for d, p in zip(clean_dates, prices):
                    writer.writerow([d, f"{float(p):.17g}"])
            else:
                writer.writerow(["value"])
                for p in prices:
                    writer.writerow([f"{float(p):.17g}"])
        yield csv_path


def _run_cli_json(
    args: Sequence[str],
    *,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Execute the Rust CLI and decode its JSON stdout payload."""
    binary = find_binary(bin_path)
    cmd = [str(binary), *args]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip()
        raise HotellingError(
            f"`{binary.name} {' '.join(args)}` failed (exit {proc.returncode}): {stderr}"
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise HotellingError(
            f"Failed to parse JSON output from `{binary.name}`: {exc}\nstdout={proc.stdout[:400]}"
        ) from exc
    if not isinstance(payload, dict):
        raise HotellingError(f"Expected JSON object from `{binary.name}`, got {type(payload).__name__}.")
    return payload


@dataclass(frozen=True)
class EstimateResult:
    """Empirical GBM, 1F OU, 2F Schwartz-Smith Kalman MLE, diagnostics & real options."""

    commodity: str
    unit: str
    n_observations: int
    date_start: str
    date_end: str
    n_threads_used: int
    elapsed_ms: float
    gbm_params: np.ndarray
    gbm_se: np.ndarray
    gbm_bootstrap_se: np.ndarray
    gbm_ci95_sigma: np.ndarray
    ou_stationary: bool
    ou_params: np.ndarray
    ou_se: np.ndarray
    ou_bootstrap_se_kappa: float
    ss_params: np.ndarray
    ss_se: np.ndarray
    mean_reversion_se: np.ndarray
    real_options_triggers: np.ndarray
    lsmc_values: np.ndarray
    log_likelihoods: np.ndarray
    gbm: dict[str, Any]
    ou: dict[str, Any]
    schwartz_smith: dict[str, Any]
    mean_reversion_test: dict[str, Any]
    diagnostics: dict[str, Any]
    calibrated_real_options: dict[str, Any]
    raw: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return the full raw JSON dictionary from ``hotelling estimate``."""
        return dict(self.raw)


@dataclass(frozen=True)
class HotellingResult:
    """Hotelling (1931) exhaustible extraction benchmark (analytical, BVP, Chebyshev, VFI)."""

    exhaustion_times: np.ndarray
    initial_rents: np.ndarray
    present_values: np.ndarray
    initial_price: float
    chebyshev_rent_rel_error: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class PindyckResult:
    """Pindyck (1978) joint extraction & reserve exploration 4D BVP result."""

    price_summary: np.ndarray
    price_min_time: float
    is_u_shaped_price: bool
    cumulative_discoveries: float
    present_value: float
    bvp_residual_norm: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class RealOptionsResult:
    """Dixit-Pindyck (1994) perpetual entry & 4-trigger hysteresis real options."""

    roots: np.ndarray
    entry_summary: np.ndarray
    hysteresis_triggers: np.ndarray
    perpetual_entry_trigger: float
    marshallian_trigger: float
    option_multiplier: float
    mothballing_active: bool
    hysteresis_residual_norm: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class PdeResult:
    """Crank-Nicolson and steady-state Chebyshev free-boundary PDE triggers."""

    triggers: np.ndarray
    rel_errors: np.ndarray
    max_lcp_residual: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class LsmcResult:
    """2-factor Schwartz-Smith parallel Longstaff-Schwartz Monte Carlo result."""

    values: np.ndarray
    std_errors: np.ndarray
    spot0: float
    exercise_fraction: float
    n_paths_used: int
    n_threads_used: int
    elapsed_ms: float
    raw: dict[str, Any]


@dataclass(frozen=True)
class SalantResult:
    """Salant (1976) OPEC dominant-firm competitive-fringe equilibrium result."""

    exhaustion_times: np.ndarray
    initial_prices: np.ndarray
    npvs_olne: np.ndarray
    npvs_mpne: np.ndarray | None
    residual_norm: float
    raw: dict[str, Any]


def estimate(
    data: str | os.PathLike[str] | Any,
    *,
    dates: Sequence[Any] | None = None,
    price_col: str | None = None,
    date_col: str = "date",
    commodity: str | None = None,
    dt: float | None = None,
    paths: int = 20_000,
    bootstrap: int = 1_000,
    permutations: int = 1_000,
    threads: int | None = None,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> EstimateResult:
    """Run full empirical commodity calibration, inference, and real-option valuation.

    Parameters
    ----------
    data
        Path to a CSV file (World Bank Pink Sheet or generic ``date,value`` CSV),
        1D NumPy array / Python sequence of positive spot prices, dict, or
        pandas-like Series/DataFrame.
    dates
        Optional sequence of ISO-8601 date strings (``YYYY-MM-DD``) aligned with
        ``data``; enables decade-clustered standard errors when >= 2 decades span.
    dt
        Time step in years (e.g., ``1/12`` for monthly, ``1/252`` for daily).
    paths
        Number of antithetic LSMC paths for calibrated American real option.
    bootstrap
        Number of Politis-Romano stationary block bootstrap replicates.
    permutations
        Number of regime-shift permutation replicates.
    threads
        Worker thread count (``None`` lets Rust use all available cores).
    """
    with _marshal_csv_input(
        data, dates=dates, price_col=price_col, date_col=date_col, min_obs=24
    ) as csv_path:
        args = [
            "estimate",
            "--input",
            str(csv_path),
            "--paths",
            str(int(paths)),
            "--bootstrap",
            str(int(bootstrap)),
            "--permutations",
            str(int(permutations)),
        ]
        if commodity is not None:
            args.extend(["--commodity", str(commodity)])
        if dt is not None:
            args.extend(["--dt", f"{float(dt):.17g}"])
        if threads is not None:
            args.extend(["--threads", str(int(threads))])
        raw = _run_cli_json(args, bin_path=bin_path, timeout=timeout)

    gbm = raw["gbm"]
    ou = raw["ou"]
    ss = raw["schwartz_smith"]
    mr = raw["mean_reversion_test"]
    diag = raw["diagnostics"]
    ro = raw["calibrated_real_options"]
    ou_stationary = bool(ou.get("stationary", False))

    return EstimateResult(
        commodity=str(raw["commodity"]),
        unit=str(raw["unit"]),
        n_observations=int(raw["n_observations"]),
        date_start=str(raw["date_start"]),
        date_end=str(raw["date_end"]),
        n_threads_used=int(raw["n_threads_used"]),
        elapsed_ms=float(raw["elapsed_ms"]),
        gbm_params=np.array([gbm["alpha"], gbm["sigma"]], dtype=np.float64),
        gbm_se=np.array([gbm["se_alpha"], gbm["se_sigma"]], dtype=np.float64),
        gbm_bootstrap_se=np.array(
            [gbm["bootstrap_se_alpha"], gbm["bootstrap_se_sigma"]], dtype=np.float64
        ),
        gbm_ci95_sigma=np.array(
            [gbm["ci95_sigma_lo"], gbm["ci95_sigma_hi"]], dtype=np.float64
        ),
        ou_stationary=ou_stationary,
        ou_params=np.array(
            [
                _opt_float(ou.get("kappa")),
                _opt_float(ou.get("theta")),
                _opt_float(ou.get("sigma")),
                _opt_float(ou.get("half_life_years")),
            ],
            dtype=np.float64,
        ),
        ou_se=np.array(
            [
                _opt_float(ou.get("se_kappa")),
                _opt_float(ou.get("se_theta")),
                _opt_float(ou.get("se_sigma")),
            ],
            dtype=np.float64,
        ),
        ou_bootstrap_se_kappa=_opt_float(raw.get("ou_bootstrap_se_kappa")),
        ss_params=np.array(
            [ss["kappa"], ss["mu_xi"], ss["sigma_chi"], ss["sigma_xi"], ss["rho_chi_xi"]],
            dtype=np.float64,
        ),
        ss_se=np.array(
            [
                ss["se_kappa"],
                ss["se_mu_xi"],
                ss["se_sigma_chi"],
                ss["se_sigma_xi"],
                ss["se_rho_chi_xi"],
            ],
            dtype=np.float64,
        ),
        mean_reversion_se=np.array(
            [
                mr["se_classical"],
                mr["se_hc1"],
                mr["se_newey_west"],
                _opt_float(mr.get("se_cluster")),
            ],
            dtype=np.float64,
        ),
        real_options_triggers=np.array(
            [
                ro["spot_last"],
                ro["dp_marshallian_trigger"],
                ro["dp_entry_trigger"],
                ro["dp_option_multiplier"],
            ],
            dtype=np.float64,
        ),
        lsmc_values=np.array(
            [
                ro["lsmc_american_call_is"],
                ro["lsmc_se_is"],
                _opt_float(ro.get("lsmc_american_call_oos")),
                _opt_float(ro.get("lsmc_se_oos")),
            ],
            dtype=np.float64,
        ),
        log_likelihoods=np.array(
            [
                gbm["log_likelihood"],
                _opt_float(ou.get("log_likelihood")),
                ss["log_likelihood"],
            ],
            dtype=np.float64,
        ),
        gbm=gbm,
        ou=ou,
        schwartz_smith=ss,
        mean_reversion_test=mr,
        diagnostics=diag,
        calibrated_real_options=ro,
        raw=raw,
    )


def solve_hotelling(
    s0: float = 100.0,
    r: float = 0.05,
    a: float = 120.0,
    b: float = 2.0,
    c0: float = 20.0,
    *,
    backstop: float | None = None,
    periods: int = 100,
    market: str = "competitive",
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> HotellingResult:
    """Solve Hotelling (1931) exhaustible extraction (analytical, BVP, Chebyshev, VFI)."""
    args = [
        "hotelling",
        "--s0",
        f"{float(s0):.17g}",
        "--r",
        f"{float(r):.17g}",
        "--a",
        f"{float(a):.17g}",
        "--b",
        f"{float(b):.17g}",
        "--c0",
        f"{float(c0):.17g}",
        "--periods",
        str(int(periods)),
        "--market",
        str(market),
        "--json",
    ]
    if backstop is not None:
        args.extend(["--backstop", f"{float(backstop):.17g}"])
    raw = _run_cli_json(args, bin_path=bin_path, timeout=timeout)
    return HotellingResult(
        exhaustion_times=np.array(
            [raw["exhaustion_time_analytical"], raw["exhaustion_time_bvp"]],
            dtype=np.float64,
        ),
        initial_rents=np.array(
            [raw["initial_rent_analytical"], raw["initial_rent_chebyshev"]],
            dtype=np.float64,
        ),
        present_values=np.array(
            [
                raw["present_value_analytical"],
                raw["present_value_chebyshev"],
                raw["present_value_vfi"],
            ],
            dtype=np.float64,
        ),
        initial_price=float(raw["initial_price_analytical"]),
        chebyshev_rent_rel_error=float(raw["chebyshev_rent_rel_error"]),
        raw=raw,
    )


def solve_pindyck(
    r0: float = 8.0,
    r: float = 0.05,
    horizon: float = 50.0,
    steps: int = 500,
    *,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> PindyckResult:
    """Solve Pindyck (1978) joint optimal extraction and reserve exploration 4D BVP."""
    args = [
        "pindyck",
        "--r0",
        f"{float(r0):.17g}",
        "--r",
        f"{float(r):.17g}",
        "--horizon",
        f"{float(horizon):.17g}",
        "--steps",
        str(int(steps)),
        "--json",
    ]
    raw = _run_cli_json(args, bin_path=bin_path, timeout=timeout)
    return PindyckResult(
        price_summary=np.array(
            [raw["initial_price"], raw["min_price"], raw["terminal_price"]],
            dtype=np.float64,
        ),
        price_min_time=float(raw["price_min_time"]),
        is_u_shaped_price=bool(raw["is_u_shaped_price"]),
        cumulative_discoveries=float(raw["cumulative_discoveries"]),
        present_value=float(raw["present_value"]),
        bvp_residual_norm=float(raw["bvp_residual_norm"]),
        raw=raw,
    )


def solve_real_options(
    rho: float = 0.08,
    delta: float = 0.04,
    sigma: float = 0.25,
    cost: float = 10.0,
    invest: float = 100.0,
    *,
    maint: float = 2.0,
    mothball_cost: float = 5.0,
    reactivate_cost: float = 20.0,
    abandon_cost: float = 5.0,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> RealOptionsResult:
    """Solve Dixit-Pindyck (1994) perpetual entry & 4-trigger hysteresis real options."""
    args = [
        "real-options",
        "--rho",
        f"{float(rho):.17g}",
        "--delta",
        f"{float(delta):.17g}",
        "--sigma",
        f"{float(sigma):.17g}",
        "--cost",
        f"{float(cost):.17g}",
        "--invest",
        f"{float(invest):.17g}",
        "--maint",
        f"{float(maint):.17g}",
        "--mothball-cost",
        f"{float(mothball_cost):.17g}",
        "--reactivate-cost",
        f"{float(reactivate_cost):.17g}",
        "--abandon-cost",
        f"{float(abandon_cost):.17g}",
        "--json",
    ]
    raw = _run_cli_json(args, bin_path=bin_path, timeout=timeout)
    return RealOptionsResult(
        roots=np.array([raw["beta1"], raw["beta2"]], dtype=np.float64),
        entry_summary=np.array(
            [
                raw["marshallian_trigger"],
                raw["perpetual_entry_trigger"],
                raw["option_multiplier"],
            ],
            dtype=np.float64,
        ),
        hysteresis_triggers=np.array(
            [
                raw["hysteresis_abandon_trigger"],
                raw["hysteresis_mothball_trigger"],
                raw["hysteresis_reactivate_trigger"],
                raw["hysteresis_invest_trigger"],
            ],
            dtype=np.float64,
        ),
        perpetual_entry_trigger=float(raw["perpetual_entry_trigger"]),
        marshallian_trigger=float(raw["marshallian_trigger"]),
        option_multiplier=float(raw["option_multiplier"]),
        mothballing_active=bool(raw["mothballing_active"]),
        hysteresis_residual_norm=float(raw["hysteresis_residual_norm"]),
        raw=raw,
    )


def solve_pde(
    rho: float = 0.08,
    delta: float = 0.04,
    sigma: float = 0.25,
    cost: float = 10.0,
    invest: float = 100.0,
    *,
    nx: int = 200,
    ntau: int = 1_000,
    horizon: float = 100.0,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> PdeResult:
    """Solve Crank-Nicolson & steady-state Chebyshev free-boundary PDEs."""
    args = [
        "pde",
        "--rho",
        f"{float(rho):.17g}",
        "--delta",
        f"{float(delta):.17g}",
        "--sigma",
        f"{float(sigma):.17g}",
        "--cost",
        f"{float(cost):.17g}",
        "--invest",
        f"{float(invest):.17g}",
        "--nx",
        str(int(nx)),
        "--ntau",
        str(int(ntau)),
        "--horizon",
        f"{float(horizon):.17g}",
        "--json",
    ]
    raw = _run_cli_json(args, bin_path=bin_path, timeout=timeout)
    return PdeResult(
        triggers=np.array(
            [
                raw["analytical_trigger"],
                raw["steady_state_chebyshev_trigger"],
                raw["crank_nicolson_trigger"],
            ],
            dtype=np.float64,
        ),
        rel_errors=np.array(
            [raw["steady_state_rel_error"], raw["crank_nicolson_rel_error"]],
            dtype=np.float64,
        ),
        max_lcp_residual=float(raw["max_lcp_residual"]),
        raw=raw,
    )


def solve_lsmc(
    paths: int = 50_000,
    oos_paths: int = 20_000,
    steps: int = 50,
    horizon: float = 5.0,
    *,
    threads: int | None = None,
    seed: int = 42,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> LsmcResult:
    """Price 2-factor Schwartz-Smith American real options via parallel LSMC."""
    args = [
        "lsmc",
        "--paths",
        str(int(paths)),
        "--oos-paths",
        str(int(oos_paths)),
        "--steps",
        str(int(steps)),
        "--horizon",
        f"{float(horizon):.17g}",
        "--seed",
        str(int(seed)),
        "--json",
    ]
    if threads is not None:
        args.extend(["--threads", str(int(threads))])
    raw = _run_cli_json(args, bin_path=bin_path, timeout=timeout)
    return LsmcResult(
        values=np.array(
            [
                raw["european_call_exact"],
                raw["american_lsmc_in_sample"],
                _opt_float(raw.get("american_lsmc_out_of_sample")),
            ],
            dtype=np.float64,
        ),
        std_errors=np.array(
            [raw["se_in_sample"], _opt_float(raw.get("se_out_of_sample"))],
            dtype=np.float64,
        ),
        spot0=float(raw["spot0"]),
        exercise_fraction=float(raw["exercise_fraction"]),
        n_paths_used=int(raw["n_paths_used"]),
        n_threads_used=int(raw["n_threads_used"]),
        elapsed_ms=float(raw["elapsed_ms"]),
        raw=raw,
    )


def solve_salant(
    s_cartel: float = 600.0,
    s_fringe: float = 400.0,
    c_cartel: float = 10.0,
    c_fringe: float = 10.0,
    r: float = 0.05,
    a: float = 120.0,
    b: float = 1.0,
    *,
    backstop: float | None = None,
    mpne: bool = False,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> SalantResult:
    """Solve Salant (1976) OPEC dominant-firm vs. competitive-fringe equilibrium."""
    args = [
        "salant",
        "--s-cartel",
        f"{float(s_cartel):.17g}",
        "--s-fringe",
        f"{float(s_fringe):.17g}",
        "--c-cartel",
        f"{float(c_cartel):.17g}",
        "--c-fringe",
        f"{float(c_fringe):.17g}",
        "--r",
        f"{float(r):.17g}",
        "--a",
        f"{float(a):.17g}",
        "--b",
        f"{float(b):.17g}",
        "--json",
    ]
    if backstop is not None:
        args.extend(["--backstop", f"{float(backstop):.17g}"])
    if mpne:
        args.append("--mpne")
    raw = _run_cli_json(args, bin_path=bin_path, timeout=timeout)
    npvs_mpne = None
    if "cartel_npv_mpne" in raw and "fringe_npv_mpne" in raw:
        npvs_mpne = np.array(
            [raw["cartel_npv_mpne"], raw["fringe_npv_mpne"]], dtype=np.float64
        )
    return SalantResult(
        exhaustion_times=np.array(
            [
                raw["t_fringe_exhaustion"],
                raw["competitive_exhaustion"],
                raw["t_cartel_exhaustion"],
                raw["monopoly_exhaustion"],
            ],
            dtype=np.float64,
        ),
        initial_prices=np.array(
            [
                raw["initial_price_competitive"],
                raw["initial_price_nash"],
                raw["initial_price_monopoly"],
            ],
            dtype=np.float64,
        ),
        npvs_olne=np.array(
            [raw["cartel_npv_olne"], raw["fringe_npv_olne"]], dtype=np.float64
        ),
        npvs_mpne=npvs_mpne,
        residual_norm=float(raw["residual_norm"]),
        raw=raw,
    )


def parity(
    data: str | os.PathLike[str] | Any,
    *,
    dates: Sequence[Any] | None = None,
    price_col: str | None = None,
    date_col: str = "date",
    commodity: str | None = None,
    dt: float | None = None,
    paths: int = 50_000,
    threads: int | None = None,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run the full cross-solver parity suite on an input CSV or NumPy price array."""
    with _marshal_csv_input(
        data, dates=dates, price_col=price_col, date_col=date_col, min_obs=24
    ) as csv_path:
        args = ["parity", "--input", str(csv_path), "--paths", str(int(paths))]
        if commodity is not None:
            args.extend(["--commodity", str(commodity)])
        if dt is not None:
            args.extend(["--dt", f"{float(dt):.17g}"])
        if threads is not None:
            args.extend(["--threads", str(int(threads))])
        return _run_cli_json(args, bin_path=bin_path, timeout=timeout)


def bench(
    data: str | os.PathLike[str] | Any | None = None,
    *,
    dates: Sequence[Any] | None = None,
    price_col: str | None = None,
    date_col: str = "date",
    commodity: str | None = None,
    dt: float | None = None,
    runs: int = 3,
    paths: int = 50_000,
    threads: int | None = None,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run the cold + warm end-to-end Rust benchmark suite and return timings + metrics."""
    args = ["bench", "--runs", str(int(runs)), "--paths", str(int(paths))]
    if commodity is not None:
        args.extend(["--commodity", str(commodity)])
    if dt is not None:
        args.extend(["--dt", f"{float(dt):.17g}"])
    if threads is not None:
        args.extend(["--threads", str(int(threads))])

    if data is None:
        raw = _run_cli_json(args, bin_path=bin_path, timeout=timeout)
    else:
        with _marshal_csv_input(
            data, dates=dates, price_col=price_col, date_col=date_col, min_obs=5
        ) as csv_path:
            args.extend(["--input", str(csv_path)])
            raw = _run_cli_json(args, bin_path=bin_path, timeout=timeout)

    raw["warm_runs_ms"] = np.asarray(raw.get("warm_runs_ms", []), dtype=np.float64)
    return raw


def demo(
    *,
    threads: int | None = None,
    bin_path: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run the self-contained synthetic energy-economics demonstration."""
    args = ["demo", "--json"]
    if threads is not None:
        args.extend(["--threads", str(int(threads))])
    return _run_cli_json(args, bin_path=bin_path, timeout=timeout)


class HotellingClient:
    """Reusable handle binding a specific ``hotelling`` binary and default thread count."""

    def __init__(
        self,
        bin_path: str | os.PathLike[str] | None = None,
        *,
        threads: int | None = None,
        timeout: float | None = None,
    ) -> None:
        self.bin_path = find_binary(bin_path)
        self.threads = threads
        self.timeout = timeout

    def estimate(self, data: Any, **kwargs: Any) -> EstimateResult:
        kwargs.setdefault("threads", self.threads)
        kwargs.setdefault("timeout", self.timeout)
        return estimate(data, bin_path=self.bin_path, **kwargs)

    def solve_hotelling(self, **kwargs: Any) -> HotellingResult:
        kwargs.setdefault("timeout", self.timeout)
        return solve_hotelling(bin_path=self.bin_path, **kwargs)

    def solve_pindyck(self, **kwargs: Any) -> PindyckResult:
        kwargs.setdefault("timeout", self.timeout)
        return solve_pindyck(bin_path=self.bin_path, **kwargs)

    def solve_real_options(self, **kwargs: Any) -> RealOptionsResult:
        kwargs.setdefault("timeout", self.timeout)
        return solve_real_options(bin_path=self.bin_path, **kwargs)

    def solve_pde(self, **kwargs: Any) -> PdeResult:
        kwargs.setdefault("timeout", self.timeout)
        return solve_pde(bin_path=self.bin_path, **kwargs)

    def solve_lsmc(self, **kwargs: Any) -> LsmcResult:
        kwargs.setdefault("threads", self.threads)
        kwargs.setdefault("timeout", self.timeout)
        return solve_lsmc(bin_path=self.bin_path, **kwargs)

    def solve_salant(self, **kwargs: Any) -> SalantResult:
        kwargs.setdefault("timeout", self.timeout)
        return solve_salant(bin_path=self.bin_path, **kwargs)

    def demo(self) -> dict[str, Any]:
        return demo(threads=self.threads, bin_path=self.bin_path, timeout=self.timeout)


def _run_example() -> None:
    """Runnable end-to-end demonstration of all core solvers and NumPy marshaling."""
    client = HotellingClient(threads=2)
    print(f"Using Rust binary: {client.bin_path}")

    ro = client.solve_real_options(rho=0.08, delta=0.04, sigma=0.25, cost=10.0, invest=100.0)
    print(
        f"Dixit-Pindyck P_I* = {ro.perpetual_entry_trigger:.6f} "
        f"(option wedge = {ro.option_multiplier:.3f}x), "
        f"4-trigger hysteresis = {np.round(ro.hysteresis_triggers, 4)}"
    )

    h = client.solve_hotelling(s0=100.0, r=0.05, a=120.0, b=2.0, c0=20.0)
    print(
        f"Hotelling T* = {h.exhaustion_times[0]:.6f} yr, "
        f"PV [ana, cheb, vfi] = {np.round(h.present_values, 4)}"
    )

    sal = client.solve_salant(s_cartel=600.0, s_fringe=400.0, c_cartel=10.0, c_fringe=10.0)
    print(
        f"Salant exhaustion [T_F, T_comp, T_C, T_mon] = {np.round(sal.exhaustion_times, 4)}"
    )

    # Empirical calibration directly from an in-memory NumPy price series + dates
    rng = np.random.default_rng(2026)
    n_obs = 240
    dt = 1.0 / 12.0
    phi = np.exp(-0.4 * dt)
    sd = np.sqrt(0.25**2 * (1.0 - phi**2) / (2.0 * 0.4))
    log_p = np.empty(n_obs, dtype=np.float64)
    log_p[0] = 4.25
    for t in range(1, n_obs):
        log_p[t] = 4.25 * (1.0 - phi) + phi * log_p[t - 1] + sd * rng.standard_normal()
    dates = [f"{2000 + i // 12:04d}-{(i % 12) + 1:02d}-01" for i in range(n_obs)]

    est = client.estimate(
        np.exp(log_p),
        dates=dates,
        dt=dt,
        paths=2_000,
        bootstrap=100,
        permutations=100,
    )
    print(
        f"Empirical synthetic OU ({est.n_observations} mo, {est.elapsed_ms:.1f} ms): "
        f"GBM [alpha, sigma] = {np.round(est.gbm_params, 4)}, "
        f"OU [kappa, theta, sigma, half_life] = {np.round(est.ou_params, 4)}, "
        f"DP trigger = {est.real_options_triggers[2]:.2f}"
    )


if __name__ == "__main__":
    import sys

    if "--doctest" in sys.argv:
        import doctest

        res = doctest.testmod(verbose=True)
        sys.exit(0 if res.failed == 0 else 1)
    _run_example()
