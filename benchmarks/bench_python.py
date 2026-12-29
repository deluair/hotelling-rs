#!/usr/bin/env python3
"""Independent vectorized NumPy/SciPy reference oracle and benchmark for hotelling-rs.

Implements every core method in pure Python / NumPy / SciPy without calling Rust:
  1. Hotelling (1931) analytical, backward-time RK4 BVP, Chebyshev-Lobatto HJB
     spectral collocation, and 100-period discrete-time Bellman VFI (PCHIP + Brent).
  2. Pindyck (1978) 4D Hermite-Simpson collocation BVP with sparse Newton-Raphson
     and adaptive horizon continuation on an endpoint-clustered cosine mesh.
  3. Dixit-Pindyck (1994) analytical GBM triggers (Vieta roots, perpetual entry,
     permanent exit, Dixit 1989 reversible switching, full 4-trigger hysteresis).
  4. Free-boundary PDEs: Chebyshev moving-boundary steady-state elliptic PDE
     (entry & abandon) and Crank-Nicolson 200x1000 with Rannacher smoothing &
     Brennan-Schwartz direct tridiagonal LCP.
  5. 2-factor Schwartz-Smith (2000) exact European call and vectorized antithetic
     Longstaff-Schwartz Monte Carlo (Chebyshev total-degree-3 basis + OOS check).
  6. Salant (1976) OPEC dominant-firm competitive-fringe open-loop Nash equilibrium.
  7. Empirical Pink Sheet calibration: GBM MLE, 1F OU exact Gaussian AR(1) MLE,
     2F Schwartz-Smith Joseph-form Kalman filter MLE, mean-reversion OLS with
     classical / White HC1 / Newey-West HAC / one-way cluster SEs, LR test,
     Jarque-Bera / Ljung-Box Q(12) / Durbin-Watson diagnostics, and Politis-Romano
     stationary block bootstrap.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy import linalg as scipy_linalg
from scipy import optimize, sparse, stats
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr

SEED = 42


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def peak_rss_mb() -> float:
    """Process peak resident set size in MiB (Linux reports KiB; macOS reports bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def one_minus_exp_over_x(u: float | np.ndarray) -> float | np.ndarray:
    if np.ndim(u) == 0:
        uf = float(u)
        if abs(uf) < 1e-5:
            return 1.0 - 0.5 * uf + (uf * uf) / 6.0 - (uf**3) / 24.0 + (uf**4) / 120.0
        return -math.expm1(-uf) / uf
    ua = np.asarray(u, dtype=np.float64)
    small = np.abs(ua) < 1e-5
    safe = np.where(small, 1.0, ua)
    return np.where(
        small,
        1.0 - 0.5 * ua + (ua**2) / 6.0 - (ua**3) / 24.0 + (ua**4) / 120.0,
        -np.expm1(-safe) / safe,
    )


def infer_dt_years(freq: str) -> float:
    f = freq.strip().lower()
    if f in ("monthly", "m"):
        return 1.0 / 12.0
    if f in ("quarterly", "q"):
        return 0.25
    if f in ("annual", "yearly", "a", "y"):
        return 1.0
    if f in ("weekly", "w"):
        return 1.0 / 52.0
    if f in ("daily", "d"):
        return 1.0 / 252.0
    return 1.0 / 12.0


def load_pinksheet_series(
    path: Path, commodity: str | None = None, dt_override: float | None = None
) -> dict[str, object]:
    """Load a World Bank Pink Sheet CSV or generic price CSV matching hotelling-cli."""
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {path}")
        cols = [c.strip().lower() for c in reader.fieldnames]
        has_pinksheet = {"freq", "variant", "date", "commodity", "unit", "value"}.issubset(cols)
        for row in reader:
            if not row:
                continue
            rows.append({k.strip().lower(): (v.strip() if v is not None else "") for k, v in row.items()})

    if has_pinksheet:
        available = sorted({r["commodity"] for r in rows if r["commodity"]})
        if commodity is not None:
            chosen = commodity
        elif "Tin" in available:
            chosen = "Tin"
        else:
            chosen = available[0]
        filtered = [(r["date"], float(r["value"]), r["unit"], r["freq"]) for r in rows if r["commodity"] == chosen]
        if not filtered:
            raise ValueError(f"Commodity {chosen!r} not found in {path}")
        filtered.sort(key=lambda item: item[0])
        dates = [item[0] for item in filtered]
        prices = np.array([item[1] for item in filtered], dtype=np.float64)
        unit = filtered[0][2]
        freq = filtered[0][3]
        dt_years = float(dt_override) if dt_override is not None else infer_dt_years(freq)
        return {
            "commodity": chosen,
            "unit": unit,
            "freq": freq,
            "dates": dates,
            "prices": prices,
            "dt_years": dt_years,
        }

    price_col = next((c for c in ("value", "price", "spot", "close", "y") if c in cols), None)
    if price_col is None:
        raise ValueError(f"CSV {path} lacks Pink Sheet schema or price column")
    dates = []
    vals = []
    for idx, r in enumerate(rows):
        p = float(r[price_col])
        if math.isfinite(p) and p > 0.0:
            vals.append(p)
            dates.append(r.get("date", str(idx)))
    return {
        "commodity": commodity or price_col,
        "unit": "price_units",
        "freq": "custom",
        "dates": dates,
        "prices": np.array(vals, dtype=np.float64),
        "dt_years": float(dt_override) if dt_override is not None else 1.0 / 12.0,
    }


def decade_clusters_from_dates(dates: list[str]) -> np.ndarray | None:
    cl = []
    for d in dates:
        if len(d) >= 4 and d[:4].isdigit():
            cl.append(int(d[:4]) // 10)
        else:
            return None
    if len(set(cl)) >= 2:
        return np.array(cl, dtype=np.int64)
    return None


# =============================================================================
# 1. Chebyshev-Lobatto Spectral Basis Utilities
# =============================================================================


def chebyshev_lobatto_basis(lower: float, upper: float, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (xi_nodes, x_nodes, Phi, D_x) on [lower, upper] ordered -1 -> +1."""
    idx = np.arange(n, dtype=np.float64)
    xi = -np.cos(math.pi * idx / (n - 1))
    x = lower + 0.5 * (1.0 + xi) * (upper - lower)
    theta = np.arccos(np.clip(xi, -1.0, 1.0))
    j = np.arange(n, dtype=np.float64)
    phi = np.cos(np.outer(theta, j))

    # Standard Chebyshev-Lobatto differentiation matrix on [-1, 1]
    c = np.ones(n, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    sign = (-1.0) ** idx
    coeff = c * sign
    diff_xi = xi[:, None] - xi[None, :]
    np.fill_diagonal(diff_xi, 1.0)
    d_xi = (coeff[:, None] / coeff[None, :]) / diff_xi
    np.fill_diagonal(d_xi, 0.0)
    d_xi[np.diag_indices(n)] = -np.sum(d_xi, axis=1)
    d_x = d_xi * (2.0 / (upper - lower))
    return xi, x, phi, d_x


def clenshaw_eval_and_deriv(coeffs: np.ndarray, lower: float, upper: float, x: float) -> tuple[float, float]:
    xi = max(-1.0, min(1.0, 2.0 * (x - lower) / (upper - lower) - 1.0))
    n = len(coeffs)
    # Clenshaw for T_j(xi)
    b1 = 0.0
    b2 = 0.0
    for k in range(n - 1, 0, -1):
        b0 = coeffs[k] + 2.0 * xi * b1 - b2
        b2 = b1
        b1 = b0
    val = float(coeffs[0] + xi * b1 - b2)
    # Chebyshev derivative coefficients: c'_k = 2(k+1) c_{k+1} + c'_{k+2} (halved at k=0)
    dc = np.zeros(n, dtype=np.float64)
    for k in range(n - 2, -1, -1):
        dc[k] = 2.0 * (k + 1) * coeffs[k + 1] + (dc[k + 2] if k + 2 < n else 0.0)
    dc[0] *= 0.5
    d1 = 0.0
    d2 = 0.0
    for k in range(n - 1, 0, -1):
        d0 = dc[k] + 2.0 * xi * d1 - d2
        d2 = d1
        d1 = d0
    deriv_xi = float(dc[0] + xi * d1 - d2)
    deriv_x = deriv_xi * (2.0 / (upper - lower))
    return val, deriv_x


# =============================================================================
# 2. Hotelling (1931) Solvers
# =============================================================================


def solve_hotelling_g_equation(r: float, rhs: float) -> float:
    if rhs == 0.0:
        return 0.0
    t = math.sqrt(2.0 * rhs / r) if rhs * r < 0.25 else rhs + 1.0 / r
    for _ in range(64):
        er = math.exp(-r * t)
        f = t - (1.0 - er) / r - rhs
        fp = 1.0 - er
        if abs(f) <= 1e-15 * (1.0 + rhs):
            return t
        t_next = max(0.5 * t, t - f / fp)
        if abs(t_next - t) <= 1e-15 * (1.0 + t):
            return t_next
        t = t_next
    raise RuntimeError("hotelling_g_equation failed to converge")


def solve_hotelling_analytical_linear(
    s0: float, r: float, a: float, b: float, c0: float, monopoly: bool
) -> dict[str, float]:
    delta = a - c0
    kappa_m = 2.0 if monopoly else 1.0
    t_star = solve_hotelling_g_equation(r, kappa_m * b * s0 / delta)
    er0 = math.exp(-r * t_star)
    lam0 = delta * er0
    q0 = (delta / (kappa_m * b)) * (1.0 - er0)
    p0 = a - b * q0
    one_m_e = 1.0 - er0
    pv = (delta * delta / (2.0 * kappa_m * b * r)) * one_m_e * one_m_e
    return {"t_star": t_star, "p0": p0, "rent0": lam0, "pv": pv}


def solve_hotelling_bvp_linear_comp(
    s0: float, r: float, a: float, b: float, c0: float, n_steps: int = 500, tol: float = 1e-12
) -> dict[str, float]:
    lam_term = a - c0

    def step_back(s: float, lam: float, h: float) -> tuple[float, float]:
        def rhs(sv: float, lv: float) -> tuple[float, float]:
            q = max(0.0, (a - c0 - max(0.0, lv)) / b)
            return q, -r * max(0.0, lv)

        ds1, dl1 = rhs(s, lam)
        ds2, dl2 = rhs(s + 0.5 * h * ds1, lam + 0.5 * h * dl1)
        ds3, dl3 = rhs(s + 0.5 * h * ds2, lam + 0.5 * h * dl2)
        ds4, dl4 = rhs(s + h * ds3, lam + h * dl3)
        return (
            s + (h / 6.0) * (ds1 + 2.0 * ds2 + 2.0 * ds3 + ds4),
            lam + (h / 6.0) * (dl1 + 2.0 * dl2 + 2.0 * dl3 + dl4),
        )

    q_scale = max(1e-6, (a - c0) / b)
    t_est = (s0 / q_scale) * 2.0 + 4.0 / r
    h_find = min(0.05, max(1e-4, t_est / (max(n_steps, 200) * 2)))
    tau = 0.0
    s_cur = 0.0
    lam_cur = lam_term
    hit_tol = min(tol, 1e-14)
    for _ in range(max(10_000, math.ceil(t_est * 20.0 / h_find))):
        s_next, lam_next = step_back(s_cur, lam_cur, h_find)
        if s_next >= s0:
            lo, hi = 0.0, h_find
            for _ in range(56):
                mid = 0.5 * (lo + hi)
                sm, _ = step_back(s_cur, lam_cur, mid)
                if sm < s0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo <= hit_tol * (1.0 + h_find):
                    break
            tau += 0.5 * (lo + hi)
            break
        tau += h_find
        s_cur = s_next
        lam_cur = max(0.0, lam_next)

    dt = tau / n_steps
    s_cur = 0.0
    lam_cur = lam_term
    for _ in range(n_steps):
        s_cur, lam_cur = step_back(s_cur, lam_cur, dt)
    return {"t_star": tau, "rent0": max(0.0, lam_cur)}


def solve_hotelling_chebyshev_hjb(
    s0: float, r: float, a: float, b: float, c0: float, n_nodes: int, s_min: float, s_max: float, tol: float = 1e-12
) -> dict[str, float]:
    _, s_nodes, phi, d_s = chebyshev_lobatto_basis(s_min, s_max, n_nodes)
    d_phi = d_s @ phi
    v_smin = solve_hotelling_analytical_linear(s_min, r, a, b, c0, monopoly=False)["pv"]
    margin0 = max(1.0, a - c0)
    ds = np.maximum(0.0, s_nodes - s_min)
    frac = ds / (s_max - s_min)
    v_init = v_smin + 0.4 * margin0 * ds * (1.0 - 0.25 * frac)
    coeffs = np.linalg.solve(phi, v_init)

    def eval_sys(c: np.ndarray, need_jac: bool = False):
        v = phi @ c
        dv = d_phi @ c
        q = np.maximum(0.0, (a - c0 - dv) / b)
        pi = (a - c0) * q - 0.5 * b * q * q
        res = r * v - (pi - q * dv)
        res[0] = v[0] - v_smin
        if not need_jac:
            return res
        jac = r * phi + q[:, None] * d_phi
        jac[0, :] = phi[0, :]
        return res, jac

    for _ in range(80):
        res, jac = eval_sys(coeffs, need_jac=True)
        rn = float(np.max(np.abs(res)))
        if rn <= tol:
            break
        dc = np.linalg.solve(jac, -res)
        step = 1.0
        accepted = False
        for _ in range(20):
            cand = coeffs + step * dc
            rc = eval_sys(cand, need_jac=False)
            rcn = float(np.max(np.abs(rc)))
            if math.isfinite(rcn) and (rcn < rn or rcn <= tol):
                coeffs = cand
                accepted = True
                break
            step *= 0.5
        if not accepted:
            coeffs = coeffs + 0.1 * dc

    v_s0, rent_s0 = clenshaw_eval_and_deriv(coeffs, s_min, s_max, s_max)
    return {"pv": v_s0, "rent0": rent_s0, "max_residual": float(np.max(np.abs(eval_sys(coeffs))))}


def _pchip_slopes_uniform(y: np.ndarray, h: float) -> np.ndarray:
    """Exact Fritsch-Carlson / SciPy PCHIP nodal derivatives on a uniform grid."""
    n = len(y)
    d = np.zeros(n, dtype=np.float64)
    if n == 2:
        m = (y[1] - y[0]) / h
        d[0] = m
        d[1] = m
        return d
    mk = np.diff(y) / h
    mp = mk[:-1]
    mc = mk[1:]
    same = (mp * mc) > 0.0
    if np.any(same):
        d[1:-1] = np.where(
            same,
            2.0 / (1.0 / np.where(same, mp, 1.0) + 1.0 / np.where(same, mc, 1.0)),
            0.0,
        )

    def edge_slope(m0: float, m1: float) -> float:
        val = 0.5 * (3.0 * m0 - m1)
        if np.sign(val) != np.sign(m0):
            return 0.0
        if np.sign(m0) != np.sign(m1) and abs(val) > 3.0 * abs(m0):
            return 3.0 * m0
        return val

    d[0] = edge_slope(float(mk[0]), float(mk[1]))
    d[-1] = edge_slope(float(mk[-1]), float(mk[-2]))
    return d


def _pchip_eval_uniform(y: np.ndarray, d: np.ndarray, h: float, x: np.ndarray) -> np.ndarray:
    """Vectorized cubic Hermite evaluation on uniform grid [0, (n-1)*h]."""
    n = len(y)
    idx = np.clip((x / h).astype(np.int64), 0, n - 2)
    t = (x - idx * h) / h
    om = 1.0 - t
    t2 = t * t
    om2 = om * om
    return (
        (1.0 + 2.0 * t) * om2 * y[idx]
        + t * om2 * h * d[idx]
        + t2 * (3.0 - 2.0 * t) * y[idx + 1]
        + t2 * (t - 1.0) * h * d[idx + 1]
    )


def solve_hotelling_vfi_100p(
    s0: float, r: float, a: float, b: float, c0: float, periods: int = 100, dt: float = 0.15, n_grid: int = 201
) -> dict[str, float]:
    """Vectorized NumPy 100-period Hotelling Bellman VFI (Fritsch-Carlson PCHIP + golden section)."""
    beta = math.exp(-r * dt)
    grid = np.linspace(0.0, s0, n_grid)
    h_grid = float(grid[1] - grid[0])
    q_sat = (a / b) * 1.1
    delta = a - c0
    inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
    inv_phi2 = 1.0 - inv_phi

    v_curr = np.zeros(n_grid, dtype=np.float64)
    v_next = np.zeros(n_grid, dtype=np.float64)
    pol_hist = np.zeros((periods, n_grid), dtype=np.float64)

    s_int = grid[1:]
    q_hi_int = np.minimum(s_int / dt, q_sat)
    active_base = q_hi_int > 1e-14
    n_gs = math.ceil(math.log(1e-12 / max(1.0, q_sat)) / math.log(inv_phi)) + 2

    for t in range(periods - 1, -1, -1):
        slopes = _pchip_slopes_uniform(v_curr, h_grid)
        v_next[0] = 0.0
        pol_hist[t, 0] = 0.0

        lo = np.zeros_like(s_int)
        hi = q_hi_int.copy()
        c_pt = lo + inv_phi2 * (hi - lo)
        d_pt = lo + inv_phi * (hi - lo)

        def eval_obj(qv: np.ndarray, s_sub: np.ndarray, _vc=v_curr, _sl=slopes) -> np.ndarray:
            sn = np.maximum(0.0, s_sub - qv * dt)
            return (delta * qv - 0.5 * b * qv * qv) * dt + beta * _pchip_eval_uniform(_vc, _sl, h_grid, sn)

        fc = eval_obj(c_pt, s_int)
        fd = eval_obj(d_pt, s_int)

        for _ in range(n_gs):
            move_right = fd > fc
            lo = np.where(move_right, c_pt, lo)
            hi = np.where(move_right, hi, d_pt)

            c_new = np.where(move_right, d_pt, lo + inv_phi2 * (hi - lo))
            d_new = np.where(move_right, lo + inv_phi * (hi - lo), c_pt)
            fc_new = np.empty_like(fc)
            fd_new = np.empty_like(fd)

            fc_new[move_right] = fd[move_right]
            idx_c = ~move_right
            if np.any(idx_c):
                fc_new[idx_c] = eval_obj(c_new[idx_c], s_int[idx_c])

            fd_new[idx_c] = fc[idx_c]
            if np.any(move_right):
                fd_new[move_right] = eval_obj(d_new[move_right], s_int[move_right])

            c_pt, d_pt, fc, fd = c_new, d_new, fc_new, fd_new

        q_opt = np.where(active_base, 0.5 * (lo + hi), 0.0)
        v_opt = eval_obj(q_opt, s_int)
        v_0 = eval_obj(np.zeros_like(s_int), s_int)
        v_hi = eval_obj(q_hi_int, s_int)
        take_0 = v_0 > v_opt
        v_opt = np.where(take_0, v_0, v_opt)
        q_opt = np.where(take_0, 0.0, q_opt)
        take_hi = active_base & (v_hi > v_opt)
        v_opt = np.where(take_hi, v_hi, v_opt)
        q_opt = np.where(take_hi, q_hi_int, q_opt)

        v_next[1:] = v_opt
        pol_hist[t, 1:] = q_opt
        v_curr, v_next = v_next, v_curr

    s = s0
    pv = 0.0
    for t in range(periods):
        p_row = pol_hist[t]
        p_sl = _pchip_slopes_uniform(p_row, h_grid)
        q_raw = float(_pchip_eval_uniform(p_row, p_sl, h_grid, np.array([s]))[0])
        q = max(0.0, min(s / dt, q_raw))
        pv += math.exp(-r * t * dt) * (delta * q - 0.5 * b * q * q) * dt
        s = max(0.0, s - q * dt)
    return {"pv": pv}


# =============================================================================
# 3. Pindyck (1978) 4D Hermite-Simpson Collocation BVP
# =============================================================================


def solve_pindyck_bvp() -> dict[str, object]:
    r0, x0, r = 8.0, 0.0, 0.05
    a, b = 100.0, 2.0
    c0, c_r, alpha_r, eps_r = 5.0, 120.0, 1.0, 0.5
    m_disc, gamma, eta = 3.5, 0.6, 0.035
    a_w, b_w = 8.0, 0.5
    horizon, n_steps, tol, max_iter = 50.0, 500, 1e-10, 100

    def c1(rs: float) -> float:
        base = max(1e-8, max(0.0, rs) + eps_r)
        return c0 + c_r * (base ** (-alpha_r))

    def dc1(rs: float) -> float:
        base = max(1e-8, max(0.0, rs) + eps_r)
        return -alpha_r * c_r * (base ** (-alpha_r - 1.0))

    def opt_q(rs: float, l1: float) -> float:
        if rs <= 1e-10:
            return 0.0
        return max(0.0, (a - (c1(rs) + l1)) / b)

    def opt_w(xc: float, mu: float) -> float:
        if mu <= 0.0:
            return 0.0
        coeff = mu * m_disc * gamma * math.exp(-eta * xc)
        if coeff <= 0.0 or not math.isfinite(coeff):
            return 0.0
        p1 = 1.0 - gamma
        p2 = 2.0 - gamma
        w = max(1e-12, min((coeff / a_w) ** (1.0 / p1), (coeff / b_w) ** (1.0 / p2)))
        for _ in range(32):
            wp1 = w**p1
            wp2 = w * wp1
            f = a_w * wp1 + b_w * wp2 - coeff
            if abs(f) <= 1e-14 * (1.0 + coeff):
                break
            fp = (a_w * p1 * wp1 + b_w * p2 * wp2) / w
            wn = max(0.1 * w, w - f / fp)
            if abs(wn - w) <= 1e-14 * (1.0 + w):
                w = wn
                break
            w = wn
        return w

    def disc_rate(w: float, xc: float) -> float:
        if w <= 0.0:
            return 0.0
        return m_disc * (w**gamma) * math.exp(-eta * xc)

    def rhs(z: np.ndarray) -> np.ndarray:
        rs = max(1e-7, float(z[0]))
        xc = max(0.0, float(z[1]))
        l1 = float(z[2])
        l2 = float(z[3])
        q = opt_q(rs, l1)
        mu = l1 + l2
        w = opt_w(xc, mu)
        f = disc_rate(w, xc)
        return np.array([f - q, f, r * l1 + dc1(rs) * q, r * l2 + eta * mu * f], dtype=np.float64)

    def rhs_vec(Z: np.ndarray) -> np.ndarray:
        """Vectorized RHS over Z of shape (N, 4)."""
        out = np.empty_like(Z)
        for idx in range(Z.shape[0]):
            out[idx] = rhs(Z[idx])
        return out

    def rhs_jac(z: np.ndarray) -> np.ndarray:
        jac = np.empty((4, 4), dtype=np.float64)
        for col in range(4):
            h = 1e-6 * (1.0 + abs(float(z[col])))
            zp = z.copy()
            zm = z.copy()
            zp[col] += h
            zm[col] -= h
            jac[:, col] = (rhs(zp) - rhs(zm)) * (0.5 / h)
        return jac

    def flow(z: np.ndarray) -> float:
        rs = max(1e-7, float(z[0]))
        xc = max(0.0, float(z[1]))
        q = opt_q(rs, float(z[2]))
        w = opt_w(xc, float(z[2] + z[3]))
        u_q = a * q - 0.5 * b * q * q
        return u_q - c1(rs) * q - (a_w * w + 0.5 * b_w * w * w)

    def build_grid(h_tot: float, ns: int) -> np.ndarray:
        s = np.linspace(0.0, 1.0, ns + 1)
        mapped = 0.2 * s + 0.8 * 0.5 * (1.0 - np.cos(math.pi * s))
        times = h_tot * mapped
        times[0] = 0.0
        times[-1] = h_tot
        return times

    def fbs_seed(times: np.ndarray) -> np.ndarray:
        m = len(times)
        ns = m - 1
        h_tot = float(times[-1])
        margin = max(1.0, a - c1(r0))
        r_p = np.full(m, r0, dtype=np.float64)
        x_p = np.full(m, x0, dtype=np.float64)
        frac = 1.0 - times / max(1e-12, h_tot)
        l1_p = 0.5 * margin * frac
        l2_p = -0.25 * margin * frac
        l1_b = np.zeros(m, dtype=np.float64)
        l2_b = np.zeros(m, dtype=np.float64)
        omega = 0.25
        prev_diff = math.inf
        for _ in range(800):
            r_p[0] = r0
            x_p[0] = x0
            for k in range(ns):
                h = float(times[k + 1] - times[k])
                rk, xk = float(r_p[k]), float(x_p[k])
                l10, l11 = float(l1_p[k]), float(l1_p[k + 1])
                l1m = 0.5 * (l10 + l11)
                mu0 = l10 + float(l2_p[k])
                mu1 = l11 + float(l2_p[k + 1])
                mum = 0.5 * (mu0 + mu1)

                def erx(rv: float, xv: float, l1v: float, muv: float) -> tuple[float, float]:
                    rs = max(1e-7, rv)
                    xs = max(0.0, xv)
                    qv = opt_q(rs, l1v)
                    fv = disc_rate(opt_w(xs, muv), xs)
                    return fv - qv, fv

                k1r, k1x = erx(rk, xk, l10, mu0)
                k2r, k2x = erx(rk + 0.5 * h * k1r, xk + 0.5 * h * k1x, l1m, mum)
                k3r, k3x = erx(rk + 0.5 * h * k2r, xk + 0.5 * h * k2x, l1m, mum)
                k4r, k4x = erx(rk + h * k3r, xk + h * k3x, l11, mu1)
                r_p[k + 1] = max(1e-6, rk + (h / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r))
                x_p[k + 1] = max(0.0, xk + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x))

            q_p = np.array([opt_q(float(r_p[k]), float(l1_p[k])) for k in range(m)])
            w_p = np.array([opt_w(float(x_p[k]), float(l1_p[k] + l2_p[k])) for k in range(m)])
            l1_b[ns] = 0.0
            l2_b[ns] = 0.0
            for k in range(ns - 1, -1, -1):
                h = float(times[k + 1] - times[k])
                erh = math.exp(-r * h)
                phi_r = (1.0 - erh) / r
                src1 = -0.5 * (dc1(float(r_p[k + 1])) * float(q_p[k + 1]) + dc1(float(r_p[k])) * float(q_p[k]))
                l1_b[k] = erh * l1_b[k + 1] + phi_r * src1
                f_avg = 0.5 * (disc_rate(float(w_p[k]), float(x_p[k])) + disc_rate(float(w_p[k + 1]), float(x_p[k + 1])))
                a_bar = r + eta * f_avg
                eah = math.exp(-a_bar * h)
                phi_a = (1.0 - eah) / a_bar if a_bar > 1e-12 else h
                l1_avg = 0.5 * (l1_b[k] + l1_b[k + 1])
                l2_b[k] = eah * l2_b[k + 1] - phi_a * eta * f_avg * l1_avg

            d1 = np.max(np.abs(l1_b - l1_p) / (1.0 + np.abs(l1_p)))
            d2 = np.max(np.abs(l2_b - l2_p) / (1.0 + np.abs(l2_p)))
            mrd = float(max(d1, d2))
            if mrd > 1.02 * prev_diff:
                omega = max(0.02, omega * 0.65)
            elif mrd < 0.95 * prev_diff:
                omega = min(0.45, omega * 1.05)
            prev_diff = mrd
            l1_p = (1.0 - omega) * l1_p + omega * l1_b
            l2_p = (1.0 - omega) * l2_p + omega * l2_b
            if mrd < 1e-8:
                break
        return np.column_stack([r_p, x_p, l1_p, l2_p]).reshape(-1)

    def eval_res(u: np.ndarray, times: np.ndarray) -> np.ndarray | None:
        ns = len(times) - 1
        Z = u.reshape(ns + 1, 4)
        if not np.all(np.isfinite(Z[:, 0])) or np.any(Z[:, 0] <= 1e-7):
            return None
        F = rhs_vec(Z)
        h = np.diff(times)[:, None]
        Zm = 0.5 * (Z[:-1] + Z[1:]) + (0.125 * h) * (F[:-1] - F[1:])
        Fm = rhs_vec(Zm)
        res = np.empty(4 * (ns + 1), dtype=np.float64)
        res[0] = Z[0, 0] - r0
        res[1] = Z[0, 1] - x0
        res[2 : 2 + 4 * ns] = (Z[1:] - Z[:-1] - (h / 6.0) * (F[:-1] + 4.0 * Fm + F[1:])).reshape(-1)
        res[-2] = Z[-1, 2]
        res[-1] = Z[-1, 3]
        return res

    def eval_jac(u: np.ndarray, times: np.ndarray) -> sparse.csc_matrix:
        ns = len(times) - 1
        n_vars = 4 * (ns + 1)
        Z = u.reshape(ns + 1, 4)
        F = rhs_vec(Z)
        J = [rhs_jac(Z[k]) for k in range(ns + 1)]
        eye4 = np.eye(4, dtype=np.float64)

        rows: list[int] = [0, 1, n_vars - 2, n_vars - 1]
        cols: list[int] = [0, 1, n_vars - 2, n_vars - 1]
        vals: list[float] = [1.0, 1.0, 1.0, 1.0]

        for k in range(ns):
            h = float(times[k + 1] - times[k])
            zm = 0.5 * (Z[k] + Z[k + 1]) + (0.125 * h) * (F[k] - F[k + 1])
            jm = rhs_jac(zm)
            a_blk = -eye4 - (h / 6.0) * J[k] - ((2.0 / 3.0) * h) * (0.5 * jm + (0.125 * h) * (jm @ J[k]))
            b_blk = eye4 - (h / 6.0) * J[k + 1] - ((2.0 / 3.0) * h) * (0.5 * jm - (0.125 * h) * (jm @ J[k + 1]))
            rb = 2 + 4 * k
            cb0 = 4 * k
            cb1 = cb0 + 4
            for rr in range(4):
                for cc in range(4):
                    rows.append(rb + rr)
                    cols.append(cb0 + cc)
                    vals.append(float(a_blk[rr, cc]))
                    rows.append(rb + rr)
                    cols.append(cb1 + cc)
                    vals.append(float(b_blk[rr, cc]))

        return sparse.csc_matrix((vals, (rows, cols)), shape=(n_vars, n_vars))

    def newton_hs(u_init: np.ndarray, times: np.ndarray, tol_here: float) -> tuple[np.ndarray, float]:
        u = u_init.copy()
        res = eval_res(u, times)
        if res is None:
            raise RuntimeError("Invalid initial residual in Pindyck BVP")
        rn = float(np.max(np.abs(res)))
        if rn <= tol_here:
            return u, rn
        for _ in range(max_iter):
            jac = eval_jac(u, times)
            du = spsolve(jac, -res)
            merit0 = 0.5 * float(np.dot(res, res))
            step = 1.0
            accepted = False
            for _ in range(30):
                u_cand = u + step * du
                rc = eval_res(u_cand, times)
                if rc is not None and np.all(np.isfinite(rc)):
                    m1 = 0.5 * float(np.dot(rc, rc))
                    rcn = float(np.max(np.abs(rc)))
                    if m1 <= (1.0 - 1e-4 * step) * merit0 or rcn < rn:
                        u = u_cand
                        res = rc
                        rn = rcn
                        accepted = True
                        break
                step *= 0.5
            if not accepted:
                raise RuntimeError("Pindyck BVP line search failed")
            if rn <= tol_here or (step * float(np.max(np.abs(du))) <= tol_here and rn <= 100.0 * tol_here):
                return u, rn
        raise RuntimeError(f"Pindyck BVP did not converge (res={rn})")

    def resample(u_old: np.ndarray, n_old: int, n_new: int) -> np.ndarray:
        if n_old == n_new:
            return u_old.copy()
        z_old = u_old.reshape(n_old + 1, 4)
        s_old = np.linspace(0.0, 1.0, n_old + 1)
        s_new = np.linspace(0.0, 1.0, n_new + 1)
        z_new = np.column_stack([np.interp(s_new, s_old, z_old[:, c]) for c in range(4)])
        return z_new.reshape(-1)

    h_cap = min(20.0, max(8.0, 1.0 / r))
    cur_h = min(horizon, h_cap)
    cur_steps = max(120, min(n_steps, math.ceil(n_steps * cur_h / horizon))) if cur_h < horizon else n_steps
    cur_times = build_grid(cur_h, cur_steps)
    u, rn = newton_hs(fbs_seed(cur_times), cur_times, max(tol, 1e-9) if cur_h < horizon else tol)

    growth = 1.6
    while cur_h < horizon - 1e-12:
        next_h = min(horizon, cur_h * growth)
        is_final = abs(next_h - horizon) <= 1e-12
        next_steps = n_steps if is_final else max(160, min(n_steps, math.ceil(n_steps * next_h / horizon)))
        next_times = build_grid(next_h, next_steps)
        u_guess = resample(u, cur_steps, next_steps)
        try:
            u, rn = newton_hs(u_guess, next_times, tol if is_final else max(tol, 1e-9))
            cur_h, cur_steps, cur_times = next_h, next_steps, next_times
            growth = min(2.0, growth * 1.15)
        except RuntimeError:
            growth = 1.0 + 0.5 * (growth - 1.0)
            if growth < 1.02:
                raise

    Z = u.reshape(n_steps + 1, 4)
    prices = np.array([a - b * opt_q(max(0.0, float(Z[k, 0])), float(Z[k, 2])) for k in range(n_steps + 1)])
    pv = 0.0
    for k in range(n_steps):
        t0, t1 = float(cur_times[k]), float(cur_times[k + 1])
        h = t1 - t0
        tm = 0.5 * (t0 + t1)
        f0 = rhs(Z[k])
        f1 = rhs(Z[k + 1])
        zm = 0.5 * (Z[k] + Z[k + 1]) + 0.125 * h * (f0 - f1)
        pv += (h / 6.0) * (
            math.exp(-r * t0) * flow(Z[k])
            + 4.0 * math.exp(-r * tm) * flow(zm)
            + math.exp(-r * t1) * flow(Z[k + 1])
        )
    min_idx = int(np.argmin(prices))
    is_u = 0 < min_idx < n_steps and prices[min_idx] < prices[0] - 1e-6 * (1.0 + abs(prices[0])) and prices[min_idx] < prices[-1] - 1e-6 * (1.0 + abs(prices[-1]))
    return {
        "initial_price": float(prices[0]),
        "min_price": float(prices[min_idx]),
        "price_min_time": float(cur_times[min_idx]),
        "terminal_price": float(prices[-1]),
        "is_u_shaped_price": bool(is_u),
        "cumulative_discoveries": float(max(0.0, Z[-1, 1])),
        "present_value": float(pv),
        "bvp_residual_norm": float(rn),
    }


# =============================================================================
# 4. Dixit-Pindyck (1994) Exact Analytical Real Options
# =============================================================================


def fundamental_quadratic_roots(rho: float, delta: float, sigma: float) -> tuple[float, float, float, float]:
    sig2 = sigma * sigma
    b_q = 0.5 - (rho - delta) / sig2
    disc = math.sqrt(b_q * b_q + 2.0 * rho / sig2)
    if b_q >= 0.0:
        b1 = b_q + disc
        b2 = -2.0 * rho / (sig2 * b1)
    else:
        b2 = b_q - disc
        b1 = -2.0 * rho / (sig2 * b2)
    q = lambda x: abs(0.5 * sig2 * x * (x - 1.0) + (rho - delta) * x - rho)
    return b1, b2, q(b1), q(b2)


def solve_entry_given_b2(
    rho: float, delta: float, c: float, inv: float, b1: float, b2: float, coeff_b2: float, lower_p: float
) -> tuple[float, float]:
    p_no_ab = (b1 / (b1 - 1.0)) * delta * (inv + c / rho)
    if coeff_b2 <= 0.0:
        return p_no_ab, (p_no_ab ** (1.0 - b1)) / (b1 * delta)
    c1 = (1.0 - b2 / b1) * coeff_b2
    c2 = (1.0 - 1.0 / b1) / delta
    rhs = inv + c / rho
    f = lambda p: c1 * (p**b2) + c2 * p - rhs
    fp = lambda p: c1 * b2 * (p ** (b2 - 1.0)) + c2
    p_min = ((c1 * (-b2)) / c2) ** (1.0 / (1.0 - b2))
    lo = max(p_min, lower_p * (1.0 + 1e-12))
    hi = p_no_ab
    while f(hi) < 0.0:
        hi *= 2.0
    if f(lo) >= 0.0:
        p = lo
    else:
        p = float(optimize.brentq(f, lo, hi, xtol=1e-14, rtol=1e-14))
        for _ in range(4):
            fv, fpv = f(p), fp(p)
            if abs(fv) <= 1e-15 * (1.0 + rhs) or abs(fpv) <= 1e-15:
                break
            p = max(lo, min(hi, p - fv / fpv))
    a1 = ((p ** (1.0 - b1)) / b1) * (b2 * coeff_b2 * (p ** (b2 - 1.0)) + 1.0 / delta)
    return p, a1


def solve_dixit1989_core(rho: float, delta: float, b1: float, b2: float, c_eff: float, i_eff: float, e_eff: float) -> tuple[float, float, float, float]:
    b12 = b1 - b2

    def sys(u: np.ndarray) -> np.ndarray:
        uh, ul = float(u[0]), float(u[1])
        ph, pl = math.exp(uh), math.exp(ul)
        z = math.exp(ul - uh)
        denom = 1.0 - (z**b12)
        x1 = ph * (1.0 - (z ** (1.0 - b2))) / (delta * b1 * denom)
        x2 = -pl * (1.0 - (z ** (b1 - 1.0))) / (delta * b2 * denom)
        g1 = -x1 + x2 * (z ** (-b2)) + ph / delta - c_eff / rho - i_eff
        g2 = -x1 * (z**b1) + x2 + pl / delta - c_eff / rho + e_eff
        return np.array([g1, g2], dtype=np.float64)

    ph0 = (b1 / (b1 - 1.0)) * delta * (i_eff + c_eff / rho)
    pl0 = min(0.8 * ph0, (b2 / (b2 - 1.0)) * delta * (c_eff / rho - e_eff))
    sol = optimize.root(sys, np.array([math.log(ph0), math.log(max(1e-12, pl0))]), method="hybr", tol=1e-13)
    res_check = float(np.max(np.abs(sys(sol.x))))
    if not sol.success and res_check > 1e-11:
        raise RuntimeError(f"Dixit 1989 failed (res={res_check:.3e}): {sol.message}")
    # Polish to machine precision with damped central-difference Newton
    u_cur = sol.x.astype(np.float64).copy()
    for _ in range(10):
        f_cur = sys(u_cur)
        if float(np.max(np.abs(f_cur))) <= 1e-14:
            break
        jac = np.empty((2, 2), dtype=np.float64)
        for col in range(2):
            du = np.zeros(2, dtype=np.float64)
            du[col] = 1e-7
            jac[:, col] = (sys(u_cur + du) - sys(u_cur - du)) / 2e-7
        step = np.linalg.solve(jac, -f_cur)
        u_cur = u_cur + step
    uh, ul = float(u_cur[0]), float(u_cur[1])
    ph, pl = math.exp(uh), math.exp(ul)
    z = math.exp(ul - uh)
    denom = 1.0 - (z**b12)
    x1 = ph * (1.0 - (z ** (1.0 - b2))) / (delta * b1 * denom)
    x2 = -pl * (1.0 - (z ** (b1 - 1.0))) / (delta * b2 * denom)
    return pl, ph, x1, x2


def solve_real_options_suite() -> dict[str, float]:
    rho, delta, sigma = 0.08, 0.04, 0.25
    c, inv, exit_c = 10.0, 100.0, 10.0
    maint, e_m, r_c, e_a = 2.0, 5.0, 20.0, 5.0

    b1, b2, r1, r2 = fundamental_quadratic_roots(rho, delta, sigma)
    marsh = delta * (inv + c / rho)
    mult = b1 / (b1 - 1.0)
    entry_p = mult * marsh
    sig2 = sigma * sigma
    db1_dsig = -(sigma * b1 * (b1 - 1.0)) / (sig2 * (b1 - 0.5) + (rho - delta))
    dp_dsig = -(entry_p / (b1 * (b1 - 1.0))) * db1_dsig

    # Permanent abandonment
    perm_exit = (b2 / (b2 - 1.0)) * delta * (c / rho - exit_c)
    b2_perm = -(perm_exit ** (1.0 - b2)) / (b2 * delta)
    perm_entry, a1_perm = solve_entry_given_b2(rho, delta, c, inv, b1, b2, b2_perm, perm_exit)
    perm_res = max(
        abs(b2_perm * perm_exit**b2 + perm_exit / delta - c / rho + exit_c),
        abs(b2 * b2_perm * perm_exit ** (b2 - 1.0) + 1.0 / delta),
        abs(-a1_perm * perm_entry**b1 + b2_perm * perm_entry**b2 + perm_entry / delta - c / rho - inv),
        abs(-b1 * a1_perm * perm_entry ** (b1 - 1.0) + b2 * b2_perm * perm_entry ** (b2 - 1.0) + 1.0 / delta),
    )

    # Reversible Dixit (1989)
    rev_exit, rev_entry, x1, x2 = solve_dixit1989_core(rho, delta, b1, b2, c, inv, exit_c)
    a1_rev = x1 * (rev_entry ** (-b1))
    b2_rev = x2 * (rev_exit ** (-b2))
    rev_res = max(
        abs(-a1_rev * rev_entry**b1 + b2_rev * rev_entry**b2 + rev_entry / delta - c / rho - inv),
        abs(-b1 * a1_rev * rev_entry ** (b1 - 1.0) + b2 * b2_rev * rev_entry ** (b2 - 1.0) + 1.0 / delta),
        abs(-a1_rev * rev_exit**b1 + b2_rev * rev_exit**b2 + rev_exit / delta - c / rho + exit_c),
        abs(-b1 * a1_rev * rev_exit ** (b1 - 1.0) + b2 * b2_rev * rev_exit ** (b2 - 1.0) + 1.0 / delta),
    )

    # Full 4-trigger hysteresis
    c_diff = c - maint
    p_m, p_r, y1, y_delta = solve_dixit1989_core(rho, delta, b1, b2, c_diff, r_c, e_m)
    ratio = (maint / rho - e_a) / (y1 * (1.0 - b1 / b2))
    p_a = p_r * (ratio ** (1.0 / b1))
    d1 = y1 * (p_r ** (-b1))
    d2 = -(b1 / b2) * d1 * (p_a ** (b1 - b2))
    cb2 = d2 + y_delta * (p_m ** (-b2))
    p_i, ca1 = solve_entry_given_b2(rho, delta, c, inv, b1, b2, cb2, p_m)
    hyst_res = max(
        abs(d1 * p_a**b1 + d2 * p_a**b2 - maint / rho + e_a),
        abs(b1 * d1 * p_a ** (b1 - 1.0) + b2 * d2 * p_a ** (b2 - 1.0)),
        abs((cb2 - d2) * p_m**b2 - d1 * p_m**b1 + p_m / delta - c_diff / rho + e_m),
        abs(b2 * (cb2 - d2) * p_m ** (b2 - 1.0) - b1 * d1 * p_m ** (b1 - 1.0) + 1.0 / delta),
        abs(d1 * p_r**b1 - (cb2 - d2) * p_r**b2 - p_r / delta + c_diff / rho + r_c),
        abs(b1 * d1 * p_r ** (b1 - 1.0) - b2 * (cb2 - d2) * p_r ** (b2 - 1.0) - 1.0 / delta),
        abs(-ca1 * p_i**b1 + cb2 * p_i**b2 + p_i / delta - c / rho - inv),
        abs(-b1 * ca1 * p_i ** (b1 - 1.0) + b2 * cb2 * p_i ** (b2 - 1.0) + 1.0 / delta),
    )

    return {
        "beta1": b1,
        "beta2": b2,
        "root1_residual": r1,
        "root2_residual": r2,
        "entry_trigger": entry_p,
        "marshallian_trigger": marsh,
        "option_multiplier": mult,
        "d_trigger_d_sigma": dp_dsig,
        "perm_entry_trigger": perm_entry,
        "perm_exit_trigger": perm_exit,
        "perm_residual_norm": perm_res,
        "dixit1989_entry_trigger": rev_entry,
        "dixit1989_exit_trigger": rev_exit,
        "dixit1989_residual_norm": rev_res,
        "hyst_abandon_trigger": p_a,
        "hyst_mothball_trigger": p_m,
        "hyst_reactivate_trigger": p_r,
        "hyst_invest_trigger": p_i,
        "hyst_residual_norm": hyst_res,
    }


# =============================================================================
# 5. Free-Boundary PDE Solvers (Steady-State Chebyshev + CN 200x1000)
# =============================================================================


def solve_steady_state_pde_gbm(
    rho: float, delta: float, sigma: float, c: float, lump_cost: float, far_field_x: float, mode: str, n_nodes: int = 36
) -> dict[str, float]:
    _, _, _, d1 = chebyshev_lobatto_basis(-1.0, 1.0, n_nodes)
    d2 = d1 @ d1
    sig2 = sigma * sigma
    mu_x = rho - delta - 0.5 * sig2
    b1, b2, _, _ = fundamental_quadratic_roots(rho, delta, sigma)

    def smooth_pasting(x_star: float) -> float:
        if mode == "entry":
            x_lo, x_hi = far_field_x, x_star
        else:
            x_lo, x_hi = x_star, far_field_x
        length = x_hi - x_lo
        s = 2.0 / length
        mat = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        rhs = np.zeros(n_nodes, dtype=np.float64)
        xi_nodes = -np.cos(math.pi * np.arange(n_nodes) / (n_nodes - 1))
        x_nodes = x_lo + 0.5 * (1.0 + xi_nodes) * length
        for i in range(1, n_nodes - 1):
            mat[i, :] = 0.5 * sig2 * s * s * d2[i, :] + mu_x * s * d1[i, :]
            mat[i, i] -= rho
            if mode == "abandon":
                rhs[i] = -(math.exp(x_nodes[i]) - c)
        if mode == "entry":
            mat[0, :] = s * d1[0, :]
            mat[0, 0] -= b1
            mat[-1, -1] = 1.0
            rhs[-1] = math.exp(x_star) / delta - c / rho - lump_cost
            v = np.linalg.solve(mat, rhs)
            return float(s * np.dot(d1[-1, :], v) - math.exp(x_star) / delta)
        mat[0, 0] = 1.0
        rhs[0] = -lump_cost
        v_hi = math.exp(x_hi) / delta - c / rho
        dv_hi = math.exp(x_hi) / delta
        mat[-1, :] = s * d1[-1, :]
        mat[-1, -1] -= b2
        rhs[-1] = dv_hi - b2 * v_hi
        v = np.linalg.solve(mat, rhs)
        return float(s * np.dot(d1[0, :], v))

    if mode == "entry":
        x_marsh = math.log(delta * (lump_cost + c / rho))
        xl = max(far_field_x + 0.1, x_marsh + 1e-4)
        xh = xl + 0.5
        sp_lo = smooth_pasting(xl)
        while sp_lo * smooth_pasting(xh) > 0.0:
            xh += 1.0
    else:
        x_marsh = math.log(delta * (c / rho - lump_cost))
        xh = min(far_field_x - 0.1, x_marsh - 1e-4)
        xl = xh - 0.5
        sp_hi = smooth_pasting(xh)
        while smooth_pasting(xl) * sp_hi > 0.0:
            xl -= 1.0

    x_star = float(optimize.brentq(smooth_pasting, xl, xh, xtol=1e-14, rtol=1e-14))
    return {"trigger": math.exp(x_star), "residual": abs(smooth_pasting(x_star))}


def solve_cn_200x1000_entry_gbm(
    rho: float, delta: float, sigma: float, c: float, inv: float, entry_ref: float, n_x: int = 200, n_tau: int = 1000, horizon: float = 100.0
) -> dict[str, float]:
    x_min = math.log(entry_ref * 0.02)
    x_max = math.log(entry_ref * 4.0)
    dx = (x_max - x_min) / n_x
    x_grid = x_min + np.arange(n_x + 1, dtype=np.float64) * dx
    payoff = np.maximum(0.0, np.exp(x_grid) / delta - c / rho - inv)
    v = payoff.copy()
    bc_left = 0.0
    bc_right = float(payoff[-1])

    m = n_x - 1
    sig2 = sigma * sigma
    mu_x = rho - delta - 0.5 * sig2
    pe = abs(mu_x) * dx / sig2
    eff_diff = 0.5 * sig2 * (pe if pe > 30.0 else pe / math.tanh(pe)) if pe > 1.0 else 0.5 * sig2
    l_val = eff_diff / (dx * dx) - 0.5 * mu_x / dx
    u_val = eff_diff / (dx * dx) + 0.5 * mu_x / dx
    d_val = -(l_val + u_val) - rho

    def make_ab(dt_step: float, theta: float) -> tuple[float, float, float, float, float, float]:
        ci = theta * dt_step
        ce = (1.0 - theta) * dt_step
        return -ci * l_val, 1.0 - ci * d_val, -ci * u_val, ce * l_val, 1.0 + ce * d_val, ce * u_val

    dt_full = horizon / n_tau
    rann_equiv = min(2, n_tau)  # 4 half-steps
    n_cn = n_tau - rann_equiv
    pay_int = payoff[1:n_x].tolist()

    # Pre-factor d_mod for Brennan-Schwartz (constant coefficients across time steps!)
    def run_steps(v_arr: list[float], n_steps: int, dt_step: float, theta: float, max_res: float) -> tuple[list[float], float]:
        a_lo, a_di, a_up, b_lo, b_di, b_up = make_ab(dt_step, theta)
        d_mod = [0.0] * m
        m_fac = [0.0] * m
        d_mod[0] = a_di
        for i in range(1, m):
            mf = a_lo / d_mod[i - 1]
            m_fac[i] = mf
            d_mod[i] = a_di - mf * a_up
        bc_r_term = dt_step * u_val * bc_right
        r_mod = [0.0] * m
        rhs = [0.0] * m
        v_new = [0.0] * m
        v_int = v_arr[1:n_x]

        for _ in range(n_steps):
            # Explicit RHS: B * v_int + bc
            rhs[0] = b_di * v_int[0] + b_up * v_int[1] + dt_step * l_val * bc_left
            for i in range(1, m - 1):
                rhs[i] = b_lo * v_int[i - 1] + b_di * v_int[i] + b_up * v_int[i + 1]
            rhs[m - 1] = b_lo * v_int[m - 2] + b_di * v_int[m - 1] + bc_r_term

            # Forward sweep
            r_mod[0] = rhs[0]
            for i in range(1, m):
                r_mod[i] = rhs[i] - m_fac[i] * r_mod[i - 1]

            # Backward Brennan-Schwartz projection (UpperTail)
            v_new[m - 1] = max(pay_int[m - 1], r_mod[m - 1] / d_mod[m - 1])
            for i in range(m - 2, -1, -1):
                v_new[i] = max(pay_int[i], (r_mod[i] - a_up * v_new[i + 1]) / d_mod[i])

            v_int = v_new[:]

        # Verify LCP residual on final step of phase
        for i in range(m):
            av = a_di * v_int[i]
            if i > 0:
                av += a_lo * v_int[i - 1]
            if i + 1 < m:
                av += a_up * v_int[i + 1]
            comp = abs(min(av - rhs[i], v_int[i] - pay_int[i]))
            max_res = max(max_res, comp)
        out = [bc_left] + v_int + [bc_right]
        return out, max_res

    v_list = v.tolist()
    max_res = 0.0
    if rann_equiv > 0:
        v_list, max_res = run_steps(v_list, rann_equiv * 2, 0.5 * dt_full, 1.0, max_res)
    v_list, max_res = run_steps(v_list, n_cn, dt_full, 0.5, max_res)

    v_final = np.array(v_list, dtype=np.float64)
    # Exact obstacle-defect sub-grid trigger extraction matching hotelling-core
    tol = 1e-13
    trigger = float(math.exp(x_grid[-1]))
    for i in range(n_x - 1, 0, -1):
        e_i = float(v_final[i] - payoff[i])
        e_next = float(v_final[i + 1] - payoff[i + 1])
        if e_i > tol * (1.0 + abs(payoff[i])) and e_next <= tol * (1.0 + abs(payoff[i + 1])):
            e_prev = max(0.0, float(v_final[i - 1] - payoff[i - 1]))
            denom = e_prev - 2.0 * e_i
            if denom > 1e-13 * (1.0 + e_prev):
                frac = max(0.0, min(2.0, 0.5 + e_i / denom))
            else:
                s_i = math.sqrt(e_i)
                s_p = math.sqrt(e_prev)
                frac = max(0.0, min(1.5, s_i / (s_p - s_i))) if s_p > s_i + 1e-15 else 0.5
            trigger = math.exp(float(x_grid[i]) + frac * dx)
            break
    return {"trigger": trigger, "max_lcp_residual": max_res}


# =============================================================================
# 6. 2-Factor Schwartz-Smith (2000) Analytical & Vectorized LSMC
# =============================================================================


def schwartz_smith_european_call(
    kappa: float,
    sigma_chi: float,
    lambda_chi: float,
    mu_xi: float,
    sigma_xi: float,
    lambda_xi: float,
    rho_cx: float,
    r: float,
    chi0: float,
    xi0: float,
    strike: float,
    maturity: float,
) -> float:
    e_kt = math.exp(-kappa * maturity)
    phi1 = maturity * float(one_minus_exp_over_x(kappa * maturity))
    phi2 = maturity * float(one_minus_exp_over_x(2.0 * kappa * maturity))
    m_t = e_kt * chi0 + xi0 + (mu_xi - lambda_xi) * maturity - lambda_chi * phi1
    v_t = max(
        0.0,
        sigma_chi * sigma_chi * phi2
        + sigma_xi * sigma_xi * maturity
        + 2.0 * rho_cx * sigma_chi * sigma_xi * phi1,
    )
    df = math.exp(-r * maturity)
    forward = math.exp(m_t + 0.5 * v_t)
    if v_t <= 1e-28:
        return df * max(0.0, forward - strike)
    std_t = math.sqrt(v_t)
    d1 = (math.log(forward / strike) + 0.5 * v_t) / std_t
    d2 = d1 - std_t
    return df * (forward * float(ndtr(d1)) - strike * float(ndtr(d2)))


def cheb2d_total_deg3(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Vectorized 2D Chebyshev basis of total degree 3 (10 columns)."""
    z1 = np.clip(x1 / 3.0, -1.5, 1.5)
    z2 = np.clip(x2 / 3.0, -1.5, 1.5)
    t1 = np.column_stack([np.ones_like(z1), z1, 2.0 * z1 * z1 - 1.0, 4.0 * z1**3 - 3.0 * z1])
    t2 = np.column_stack([np.ones_like(z2), z2, 2.0 * z2 * z2 - 1.0, 4.0 * z2**3 - 3.0 * z2])
    cols = []
    for total in range(4):
        for i in range(total, -1, -1):
            cols.append(t1[:, i] * t2[:, total - i])
    return np.column_stack(cols)


def solve_lsmc_schwartz_smith(
    n_paths: int,
    n_steps: int,
    horizon: float,
    payoff_kind: str,
    n_oos_paths: int = 20_000,
    seed: int = SEED,
) -> dict[str, object]:
    kappa, sigma_chi, lambda_chi = 1.4, 0.28, 0.05
    mu_xi, sigma_xi, lambda_xi = 0.02, 0.16, 0.03
    rho_cx, r, chi0, xi0 = 0.30, 0.05, 0.0, 4.20

    if n_paths % 2 != 0:
        n_paths += 1
    dt = horizon / n_steps
    df = math.exp(-r * dt)
    decay_chi = math.exp(-kappa * dt)
    phi1 = dt * float(one_minus_exp_over_x(kappa * dt))
    phi2 = dt * float(one_minus_exp_over_x(2.0 * kappa * dt))
    drift_chi = -lambda_chi * phi1
    drift_xi = (mu_xi - lambda_xi) * dt
    s11 = sigma_chi * sigma_chi * phi2
    s22 = sigma_xi * sigma_xi * dt
    s12 = rho_cx * sigma_chi * sigma_xi * phi1
    l11 = math.sqrt(max(0.0, s11))
    l21 = s12 / l11 if l11 > 1e-15 else 0.0
    l22 = math.sqrt(max(0.0, s22 - l21 * l21))

    if payoff_kind == "spot_call":
        strike = math.exp(chi0 + xi0)

        def eval_payoff(c_arr: np.ndarray, x_arr: np.ndarray) -> np.ndarray:
            return np.maximum(0.0, np.exp(c_arr + x_arr) - strike)

        imm_val = float(max(0.0, math.exp(chi0 + xi0) - strike))
    else:
        op_cost, inv_cost, proj_life, q_nodes = 45.0, 180.0, 10.0, 16
        gl_x, gl_w = np.polynomial.legendre.leggauss(q_nodes)
        half = 0.5 * proj_life
        s_q = half * (1.0 + gl_x)
        phi1_q = s_q * one_minus_exp_over_x(kappa * s_q)
        phi2_q = s_q * one_minus_exp_over_x(2.0 * kappa * s_q)
        a_q = (mu_xi - lambda_xi) * s_q - lambda_chi * phi1_q + 0.5 * (
            sigma_chi * sigma_chi * phi2_q
            + sigma_xi * sigma_xi * s_q
            + 2.0 * rho_cx * sigma_chi * sigma_xi * phi1_q
        )
        exp_k = np.exp(-kappa * s_q)
        w_a = half * gl_w * np.exp(-r * s_q + a_q)
        pv_cost = op_cost * proj_life * float(one_minus_exp_over_x(r * proj_life)) + inv_cost

        def eval_payoff(c_arr: np.ndarray, x_arr: np.ndarray) -> np.ndarray:
            rev_fac = np.exp(np.outer(c_arr, exp_k)) @ w_a
            return np.maximum(0.0, np.exp(x_arr) * rev_fac - pv_cost)

        imm_val = float(eval_payoff(np.array([chi0]), np.array([xi0]))[0])

    def sim_paths(m_paths: int, rng_local: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        half_m = m_paths // 2
        chi = np.empty((n_steps, m_paths), dtype=np.float64)
        xi = np.empty((n_steps, m_paths), dtype=np.float64)
        c_cur = np.full(m_paths, chi0, dtype=np.float64)
        x_cur = np.full(m_paths, xi0, dtype=np.float64)
        for k in range(n_steps):
            z1 = rng_local.standard_normal(half_m)
            z2 = rng_local.standard_normal(half_m)
            dc = l11 * z1
            dx = l21 * z1 + l22 * z2
            c_cur[:half_m] = decay_chi * c_cur[:half_m] + drift_chi + dc
            x_cur[:half_m] = x_cur[:half_m] + drift_xi + dx
            c_cur[half_m:] = decay_chi * c_cur[half_m:] + drift_chi - dc
            x_cur[half_m:] = x_cur[half_m:] + drift_xi - dx
            chi[k] = c_cur
            xi[k] = x_cur
        return chi, xi

    rng = np.random.default_rng(seed)
    chi_p, xi_p = sim_paths(n_paths, rng)

    cashflow = eval_payoff(chi_p[-1], xi_p[-1])
    stop_step = np.where(cashflow > 0.0, n_steps, 0)
    models: list[tuple[float, float, float, float, np.ndarray] | None] = [None] * (n_steps - 1)
    sqrt_lam = math.sqrt(1e-12)
    eye_p = sqrt_lam * np.eye(10, dtype=np.float64)
    zeros_p = np.zeros(10, dtype=np.float64)

    for k in range(n_steps - 1, 0, -1):
        cashflow *= df
        c_row = chi_p[k - 1]
        x_row = xi_p[k - 1]
        h = eval_payoff(c_row, x_row)
        itm = np.flatnonzero(h > 0.0)
        n_itm = len(itm)
        if n_itm <= 12:
            if n_itm > 0:
                avg_cont = float(np.mean(cashflow[itm]))
                ex = h[itm] >= avg_cont
                ex_idx = itm[ex]
                cashflow[ex_idx] = h[ex_idx]
                stop_step[ex_idx] = k
                const_beta = np.zeros(10, dtype=np.float64)
                const_beta[0] = avg_cont
                models[k - 1] = (0.0, 1.0, 0.0, 1.0, const_beta)
            continue
        ci = c_row[itm]
        xi = x_row[itm]
        mc = float(np.mean(ci))
        mx = float(np.mean(xi))
        sc = float(np.std(ci, ddof=1))
        sx = float(np.std(xi, ddof=1))
        isc = 1.0 / sc if sc > 1e-12 else 1.0
        isx = 1.0 / sx if sx > 1e-12 else 1.0
        X = cheb2d_total_deg3((ci - mc) * isc, (xi - mx) * isx)
        y = cashflow[itm]
        X_aug = np.vstack([X, eye_p])
        y_aug = np.concatenate([y, zeros_p])
        q_mat, r_mat = np.linalg.qr(X_aug, mode="reduced")
        beta = scipy_linalg.solve_triangular(r_mat, q_mat.T @ y_aug, lower=False)
        cont_hat = X @ beta
        ex = h[itm] >= cont_hat
        ex_idx = itm[ex]
        cashflow[ex_idx] = h[ex_idx]
        stop_step[ex_idx] = k
        models[k - 1] = (mc, isc, mx, isx, beta)

    half_m = n_paths // 2
    pair_pv = 0.5 * (cashflow[:half_m] + cashflow[half_m:]) * df
    val_is = max(imm_val, float(np.mean(pair_pv)))
    se_is = float(np.std(pair_pv, ddof=1) / math.sqrt(half_m))
    exercised = stop_step > 0
    ex_frac = float(np.mean(exercised))
    mean_ex_t = float(np.mean(stop_step[exercised]) * dt) if np.any(exercised) else horizon

    val_oos = None
    se_oos = None
    if n_oos_paths > 0:
        if n_oos_paths % 2 != 0:
            n_oos_paths += 1
        rng_oos = np.random.default_rng(seed + 10_007)
        c_o, x_o = sim_paths(n_oos_paths, rng_oos)
        pv_o = np.zeros(n_oos_paths, dtype=np.float64)
        active = np.ones(n_oos_paths, dtype=bool)
        for k in range(1, n_steps):
            reg = models[k - 1]
            if reg is None or not np.any(active):
                continue
            idx = np.flatnonzero(active)
            h = eval_payoff(c_o[k - 1, idx], x_o[k - 1, idx])
            itm_loc = np.flatnonzero(h > 0.0)
            if len(itm_loc) == 0:
                continue
            mc, isc, mx, isx, beta = reg
            X_o = cheb2d_total_deg3((c_o[k - 1, idx[itm_loc]] - mc) * isc, (x_o[k - 1, idx[itm_loc]] - mx) * isx)
            ex = h[itm_loc] >= (X_o @ beta)
            ex_global = idx[itm_loc[ex]]
            pv_o[ex_global] = math.exp(-r * k * dt) * h[itm_loc[ex]]
            active[ex_global] = False
        if np.any(active):
            idx = np.flatnonzero(active)
            pv_o[idx] = math.exp(-r * horizon) * eval_payoff(c_o[-1, idx], x_o[-1, idx])
        ho = n_oos_paths // 2
        pair_oos = 0.5 * (pv_o[:ho] + pv_o[ho:])
        val_oos = max(imm_val, float(np.mean(pair_oos)))
        se_oos = float(np.std(pair_oos, ddof=1) / math.sqrt(ho))

    return {
        "in_sample": val_is,
        "se_in_sample": se_is,
        "out_of_sample": val_oos,
        "se_out_of_sample": se_oos,
        "exercise_fraction": ex_frac,
        "mean_exercise_time": mean_ex_t,
        "n_paths_used": n_paths,
    }


# =============================================================================
# 7. Salant (1976) OPEC Dominant-Firm Competitive-Fringe OLNE
# =============================================================================


def solve_salant_olne() -> dict[str, float]:
    sc, sf, cc, cf, r, a, b = 600.0, 400.0, 10.0, 10.0, 0.05, 120.0, 1.0
    delta = a - cc
    delta_f = a - 2.0 * cf + cc
    t_f = solve_hotelling_g_equation(r, b * sf / delta_f)

    t_c = t_f + (2.0 * b * sc / delta) + 1.0 / r
    for _ in range(64):
        f = (
            0.5 * delta * (t_c - t_f)
            - (0.5 * delta / r) * (1.0 - math.exp(-r * t_c))
            + (0.5 * delta_f / r) * (1.0 - math.exp(-r * t_f))
            + (cf - cc) * t_f
            - b * sc
        )
        if abs(f) <= 1e-14 * (1.0 + b * sc):
            break
        fp = 0.5 * delta * (1.0 - math.exp(-r * t_c))
        t_c = max(t_f + 1e-12, t_c - f / fp)

    lam_c = delta * math.exp(-r * t_c)
    lam_f = 0.5 * (delta_f * math.exp(-r * t_f) + lam_c)
    exp_int = lambda lo, hi: (math.exp(r * hi) - math.exp(r * lo)) / r
    sf_used = (delta_f * t_f - (2.0 * lam_f - lam_c) * exp_int(0.0, t_f)) / b
    sc_used = ((cf - cc) * t_f + (lam_f - lam_c) * exp_int(0.0, t_f)) / b + (
        delta * (t_c - t_f) - lam_c * exp_int(t_f, t_c)
    ) / (2.0 * b)
    res_norm = max(
        abs(sf_used - sf),
        abs(sc_used - sc),
        abs((cf + lam_f * math.exp(r * t_f)) - 0.5 * (a + cc + lam_c * math.exp(r * t_f))),
    )

    gl_x, gl_w = np.polynomial.legendre.leggauss(16)

    def gl_int(ta: float, tb: float, fn) -> float:
        mid = 0.5 * (ta + tb)
        half = 0.5 * (tb - ta)
        ts = mid + half * gl_x
        return float(half * np.sum(gl_w * fn(ts)))

    def p1(t):
        return cf + lam_f * np.exp(r * t)

    def qc1(t):
        return np.maximum(0.0, ((cf - cc) + (lam_f - lam_c) * np.exp(r * t)) / b)

    def qf1(t):
        return np.maximum(0.0, (delta_f - (2.0 * lam_f - lam_c) * np.exp(r * t)) / b)

    def p2(t):
        return 0.5 * (a + cc + lam_c * np.exp(r * t))

    def qc2(t):
        return np.maximum(0.0, (delta - lam_c * np.exp(r * t)) / (2.0 * b))

    fringe_npv = gl_int(0.0, t_f, lambda t: np.exp(-r * t) * (p1(t) - cf) * qf1(t))
    cartel_npv = gl_int(0.0, t_f, lambda t: np.exp(-r * t) * (p1(t) - cc) * qc1(t)) + gl_int(
        t_f, t_c, lambda t: np.exp(-r * t) * (p2(t) - cc) * qc2(t)
    )
    welfare = gl_int(
        0.0,
        t_f,
        lambda t: np.exp(-r * t)
        * (a * (qc1(t) + qf1(t)) - 0.5 * b * (qc1(t) + qf1(t)) ** 2 - cc * qc1(t) - cf * qf1(t)),
    ) + gl_int(
        t_f,
        t_c,
        lambda t: np.exp(-r * t) * (a * qc2(t) - 0.5 * b * qc2(t) ** 2 - cc * qc2(t)),
    )

    comp = solve_hotelling_analytical_linear(sc + sf, r, a, b, 10.0, monopoly=False)
    mon = solve_hotelling_analytical_linear(sc + sf, r, a, b, 10.0, monopoly=True)
    return {
        "t_phase0": 0.0,
        "t_fringe_exhaustion": t_f,
        "t_cartel_exhaustion": t_c,
        "competitive_exhaustion": comp["t_star"],
        "monopoly_exhaustion": mon["t_star"],
        "lambda_fringe": lam_f,
        "lambda_cartel": lam_c,
        "initial_price_nash": cf + lam_f,
        "initial_price_comp": comp["p0"],
        "initial_price_mon": mon["p0"],
        "fringe_npv": fringe_npv,
        "cartel_npv": cartel_npv,
        "total_welfare": welfare,
        "residual_norm": res_norm,
    }


# =============================================================================
# 8. Empirical Calibration & Econometric Inference
# =============================================================================


def estimate_gbm_mle(prices: np.ndarray, dt_years: float) -> dict[str, float]:
    log_rets = np.diff(np.log(prices))
    n = len(log_rets)
    r_bar = float(np.mean(log_rets))
    s_r2 = float(np.var(log_rets, ddof=1))
    mle_r2 = float(np.var(log_rets, ddof=0))
    sigma = math.sqrt(s_r2 / dt_years)
    alpha = r_bar / dt_years + 0.5 * sigma * sigma
    se_sigma = sigma / math.sqrt(2.0 * (n - 1))
    se_alpha = math.sqrt((sigma * sigma) / (n * dt_years) + (sigma**4) / (2.0 * (n - 1)))
    ll = -0.5 * n * (math.log(2.0 * math.pi * mle_r2) + 1.0)
    return {
        "alpha": alpha,
        "sigma": sigma,
        "se_alpha": se_alpha,
        "se_sigma": se_sigma,
        "log_likelihood": ll,
        "aic": 4.0 - 2.0 * ll,
        "bic": 2.0 * math.log(n) - 2.0 * ll,
    }


def observed_hessian_std_errors(theta: np.ndarray, loglik_fn) -> np.ndarray:
    p = len(theta)
    f0 = float(loglik_fn(theta))
    h = 1e-4 * (1.0 + np.abs(theta))
    info = np.zeros((p, p), dtype=np.float64)
    x = theta.copy()
    for i in range(p):
        hi = float(h[i])
        x[i] = theta[i] + hi
        fp = float(loglik_fn(x))
        x[i] = theta[i] - hi
        fm = float(loglik_fn(x))
        x[i] = theta[i]
        info[i, i] = -(fp - 2.0 * f0 + fm) / (hi * hi)
        for j in range(i + 1, p):
            hj = float(h[j])
            x[i], x[j] = theta[i] + hi, theta[j] + hj
            fpp = float(loglik_fn(x))
            x[j] = theta[j] - hj
            fpm = float(loglik_fn(x))
            x[i] = theta[i] - hi
            fmm = float(loglik_fn(x))
            x[j] = theta[j] + hj
            fmp = float(loglik_fn(x))
            x[i], x[j] = theta[i], theta[j]
            val = -(fpp - fpm - fmp + fmm) / (4.0 * hi * hj)
            info[i, j] = val
            info[j, i] = val
    try:
        cov = np.linalg.inv(info)
        diag = np.diag(cov)
        if np.all(np.isfinite(diag)) and np.all(diag > 0.0):
            return np.sqrt(diag)
    except np.linalg.LinAlgError:
        pass
    out = np.full(p, math.nan, dtype=np.float64)
    for i in range(p):
        if math.isfinite(info[i, i]) and info[i, i] > 1e-14:
            out[i] = 1.0 / math.sqrt(info[i, i])
    return out


def ou_analytical_std_errors(y: np.ndarray, dt: float, kappa: float, theta: float, sigma: float) -> np.ndarray:
    """Exact analytical observed Hessian SEs via Jacobian chain rule I = J^T I(phi,c,v) J."""
    n = len(y) - 1
    phi = math.exp(-kappa * dt)
    one_m_phi = -math.expm1(-kappa * dt)
    c = theta * one_m_phi
    u = 2.0 * kappa * dt
    v = sigma * sigma * dt * float(one_minus_exp_over_x(u))
    yp = y[:-1]
    e = y[1:] - c - phi * yp
    i_pcv = np.array(
        [
            [float(np.sum(yp * yp)) / v, float(np.sum(yp)) / v, float(np.sum(e * yp)) / (v * v)],
            [float(np.sum(yp)) / v, n / v, float(np.sum(e)) / (v * v)],
            [
                float(np.sum(e * yp)) / (v * v),
                float(np.sum(e)) / (v * v),
                -0.5 * n / (v * v) + float(np.sum(e * e)) / (v**3),
            ],
        ],
        dtype=np.float64,
    )
    if abs(u) < 1e-4:
        dv_dk = sigma * sigma * dt * dt * (-1.0 + (2.0 / 3.0) * u - 0.25 * u * u + (1.0 / 15.0) * (u**3))
    else:
        e2 = math.exp(-u)
        dv_dk = sigma * sigma * (-(1.0 - e2) / (2.0 * kappa * kappa) + dt * e2 / kappa)
    jac = np.array(
        [
            [-dt * phi, 0.0, 0.0],
            [theta * dt * phi, one_m_phi, 0.0],
            [dv_dk, 0.0, 2.0 * v / sigma],
        ],
        dtype=np.float64,
    )
    info = jac.T @ i_pcv @ jac
    return np.sqrt(np.diag(np.linalg.inv(info)))


def ou_log_likelihood(y: np.ndarray, dt: float, kappa: float, theta: float, sigma: float) -> float:
    if kappa <= 0.0 or sigma <= 0.0:
        return -math.inf
    phi = math.exp(-kappa * dt)
    c = theta * (1.0 - phi)
    var_eps = sigma * sigma * dt * float(one_minus_exp_over_x(2.0 * kappa * dt))
    if var_eps <= 1e-30:
        return -math.inf
    e = y[1:] - c - phi * y[:-1]
    return float(-0.5 * (len(e) * math.log(2.0 * math.pi * var_eps) + np.sum(e * e) / var_eps))


def estimate_ou_mle(prices: np.ndarray, dt_years: float) -> dict[str, object]:
    y = np.log(prices)
    n = len(y) - 1
    yp, yc = y[:-1], y[1:]
    mp, mc = float(np.mean(yp)), float(np.mean(yc))
    dx, dy = yp - mp, yc - mc
    phi = float(np.dot(dx, dy) / np.dot(dx, dx))
    if not (0.0 < phi < 1.0):
        return {"stationary": False}
    c_hat = mc - phi * mp
    resid = yc - c_hat - phi * yp
    sig_eps2 = float(np.mean(resid * resid))
    kappa = -math.log(phi) / dt_years
    theta = c_hat / (1.0 - phi)
    sigma = math.sqrt(2.0 * kappa * sig_eps2 / (1.0 - phi * phi))
    ll = ou_log_likelihood(y, dt_years, kappa, theta, sigma)
    ses = ou_analytical_std_errors(y, dt_years, kappa, theta, sigma)
    return {
        "stationary": True,
        "kappa": kappa,
        "theta": theta,
        "sigma": sigma,
        "se_kappa": float(ses[0]),
        "se_theta": float(ses[1]),
        "se_sigma": float(ses[2]),
        "log_likelihood": ll,
        "half_life_years": math.log(2.0) / kappa,
        "phi_mle": phi,
        "phi_bias_corrected": min(1.0 - 1e-9, phi + (1.0 + 3.0 * phi) / n),
    }


def run_schwartz_smith_kalman(
    y: np.ndarray,
    dt: float,
    kappa: float,
    mu_xi: float,
    sigma_chi: float,
    sigma_xi: float,
    rho: float,
    sigma_obs: float = 0.0,
    store_series: bool = False,
) -> tuple[float, np.ndarray | None]:
    if kappa <= 0.0 or sigma_chi <= 0.0 or sigma_xi <= 0.0 or sigma_obs < 0.0 or abs(rho) >= 0.9999:
        return -math.inf, None
    phi = math.exp(-kappa * dt)
    phi1 = dt * float(one_minus_exp_over_x(kappa * dt))
    phi2 = dt * float(one_minus_exp_over_x(2.0 * kappa * dt))
    q11 = sigma_chi * sigma_chi * phi2
    q22 = sigma_xi * sigma_xi * dt
    q12 = rho * sigma_chi * sigma_xi * phi1
    r_obs = sigma_obs * sigma_obs
    d_xi = mu_xi * dt

    v_chi = (sigma_chi * sigma_chi) / (2.0 * kappa)
    x1 = 0.0
    x2 = float(y[0])
    p11 = v_chi
    p12 = -v_chi
    p22 = v_chi + r_obs
    log_2pi = math.log(2.0 * math.pi)
    ll = 0.0
    innov = np.empty(len(y) - 1, dtype=np.float64) if store_series else None
    phi_sq = phi * phi
    y_list = y.tolist()

    for idx in range(1, len(y_list)):
        y_t = y_list[idx]
        x1_p = phi * x1
        x2_p = x2 + d_xi
        p11_p = phi_sq * p11 + q11
        p12_p = phi * p12 + q12
        p22_p = p22 + q22
        v_t = y_t - (x1_p + x2_p)
        f_t = p11_p + 2.0 * p12_p + p22_p + r_obs
        if not math.isfinite(f_t) or f_t <= 1e-18:
            return -math.inf, None
        ll += -0.5 * (log_2pi + math.log(f_t) + (v_t * v_t) / f_t)
        k1 = (p11_p + p12_p) / f_t
        k2 = (p12_p + p22_p) / f_t
        x1 = x1_p + k1 * v_t
        x2 = x2_p + k2 * v_t
        m11 = 1.0 - k1
        m12 = -k1
        m21 = -k2
        m22 = 1.0 - k2
        a11 = m11 * p11_p + m12 * p12_p
        a12 = m11 * p12_p + m12 * p22_p
        a21 = m21 * p11_p + m22 * p12_p
        a22 = m21 * p12_p + m22 * p22_p
        p11 = max(0.0, a11 * m11 + a12 * m12 + k1 * k1 * r_obs)
        p12 = a11 * m21 + a12 * m22 + k1 * k2 * r_obs
        p22 = max(0.0, a21 * m21 + a22 * m22 + k2 * k2 * r_obs)
        if innov is not None:
            innov[idx - 1] = v_t / math.sqrt(f_t)

    return ll, innov


def estimate_schwartz_smith_kalman(prices: np.ndarray, dt: float) -> dict[str, object]:
    y = np.log(prices)
    gbm = estimate_gbm_mle(prices, dt)
    ou = estimate_ou_mle(prices, dt)
    ou_kappa0 = float(min(4.0, max(0.15, ou["kappa"]))) if ou["stationary"] else 0.8

    def unpack(u: np.ndarray) -> tuple[float, float, float, float, float]:
        return (
            math.exp(max(-6.0, min(4.0, float(u[0])))),
            max(-5.0, min(5.0, float(u[1]))),
            math.exp(max(-8.0, min(3.0, float(u[2])))),
            math.exp(max(-8.0, min(3.0, float(u[3])))),
            0.995 * math.tanh(max(-5.0, min(5.0, float(u[4])))),
        )

    def neg_ll(u: np.ndarray) -> float:
        kap, mux, sc, sx, rho = unpack(u)
        ll, _ = run_schwartz_smith_kalman(y, dt, kap, mux, sc, sx, rho, 0.0, False)
        return -ll if math.isfinite(ll) else 1e30

    mu0 = gbm["alpha"] - 0.5 * gbm["sigma"] ** 2
    init = np.array(
        [
            math.log(ou_kappa0),
            mu0,
            math.log(max(0.05, 0.7 * gbm["sigma"])),
            math.log(max(0.05, 0.6 * gbm["sigma"])),
            0.1,
        ],
        dtype=np.float64,
    )
    nm = optimize.minimize(neg_ll, init, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 600})
    bfgs = optimize.minimize(neg_ll, nm.x, method="BFGS", options={"gtol": 1e-7, "maxiter": 200})
    best_u = bfgs.x if bfgs.fun <= nm.fun else nm.x
    kap, mux, sc, sx, rho = unpack(best_u)
    ll, innov = run_schwartz_smith_kalman(y, dt, kap, mux, sc, sx, rho, 0.0, True)
    assert innov is not None
    return {
        "kappa": kap,
        "mu_xi": mux,
        "sigma_chi": sc,
        "sigma_xi": sx,
        "rho_chi_xi": rho,
        "log_likelihood": ll,
        "std_innovations": innov,
    }


def compute_mean_reversion_test(prices: np.ndarray, clusters: np.ndarray | None) -> dict[str, float | None]:
    log_p = np.log(prices)
    dy = np.diff(log_p)
    n = len(dy)
    k = 2
    X = np.column_stack([np.ones(n, dtype=np.float64), log_p[:-1]])
    beta, _, _, _ = np.linalg.lstsq(X, dy, rcond=None)
    resid = dy - X @ beta
    ssr = float(np.dot(resid, resid))
    tss = float(np.sum((dy - np.mean(dy)) ** 2))
    r2 = float(np.clip(1.0 - ssr / tss, 0.0, 1.0)) if tss > 1e-30 else 0.0
    _, R = np.linalg.qr(X, mode="reduced")
    R_inv = np.linalg.inv(R)
    xtx_inv = R_inv @ R_inv.T
    s2 = ssr / (n - k)
    se_cl = math.sqrt(max(0.0, s2 * float(xtx_inv[1, 1])))

    # White HC1
    scale = n / (n - k)
    XU = X * resid[:, None]
    meat_hc1 = XU.T @ XU
    vcov_hc1 = scale * (xtx_inv @ meat_hc1 @ xtx_inv)
    se_hc1 = math.sqrt(max(0.0, float(vcov_hc1[1, 1])))

    # Newey-West HAC (exact hotelling-core automatic lag rule)
    lags = max(1, min(n - 2, math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    meat_hac = meat_hc1.copy()
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        cross = XU[lag:].T @ XU[:-lag]
        meat_hac += w * (cross + cross.T)
    vcov_hac = scale * (xtx_inv @ meat_hac @ xtx_inv)
    se_nw = math.sqrt(max(0.0, float(vcov_hac[1, 1])))
    t_hac = float(beta[1] / se_nw)
    p_hac = float(2.0 * (1.0 - stats.t.cdf(abs(t_hac), df=n - k)))

    se_cluster: float | None = None
    if clusters is not None:
        cl = clusters[1:] if len(clusters) == len(prices) else clusters
        uniq = np.unique(cl)
        g = len(uniq)
        meat_c = np.zeros((k, k), dtype=np.float64)
        for gid in uniq:
            sg = np.sum(XU[cl == gid], axis=0)
            meat_c += np.outer(sg, sg)
        scale_c = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
        vcov_c = scale_c * (xtx_inv @ meat_c @ xtx_inv)
        se_cluster = math.sqrt(max(0.0, float(vcov_c[1, 1])))

    return {
        "mr_intercept": float(beta[0]),
        "mr_slope_beta": float(beta[1]),
        "mr_se_classical": se_cl,
        "mr_se_hc1": se_hc1,
        "mr_se_newey_west": se_nw,
        "mr_se_cluster": se_cluster,
        "mr_t_stat_hac": t_hac,
        "mr_p_value_hac": p_hac,
        "mr_r_squared": r2,
    }


def compute_diagnostics(series: np.ndarray, lags: int = 12) -> dict[str, float]:
    n = len(series)
    mean = float(np.mean(series))
    d = series - mean
    mle_var = float(np.mean(d * d))
    skew = float(np.mean(d**3)) / (mle_var**1.5)
    ex_kurt = float(np.mean(d**4)) / (mle_var * mle_var) - 3.0
    jb = (n / 6.0) * (skew * skew + 0.25 * ex_kurt * ex_kurt)
    denom = n * mle_var
    q_sum = 0.0
    for lag in range(1, lags + 1):
        rho_l = float(np.dot(d[lag:], d[:-lag])) / denom
        q_sum += (rho_l * rho_l) / (n - lag)
    lb_q = n * (n + 2.0) * q_sum
    dw = float(np.sum(np.diff(series) ** 2) / np.sum(series * series))
    return {"ljung_box_q12": lb_q, "jarque_bera": jb, "durbin_watson": dw}


def stationary_block_bootstrap_gbm_sigma_se(
    prices: np.ndarray, dt_years: float, reps: int = 500, expected_block_len: float = 9.0, seed: int = 2026
) -> float:
    rets = np.diff(np.log(prices))
    n = len(rets)
    p_new = 1.0 / expected_block_len
    rng = np.random.default_rng(seed)
    # Vectorized Politis-Romano stationary block indices across all reps
    starts = rng.integers(0, n, size=(reps, n))
    jumps = rng.random((reps, n)) < p_new
    jumps[:, 0] = True
    idx = np.empty((reps, n), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for step in range(1, n):
        idx[:, step] = np.where(jumps[:, step], starts[:, step], (idx[:, step - 1] + 1) % n)
    boot_rets = rets[idx]
    sigmas = np.sqrt(np.var(boot_rets, axis=1, ddof=1) / dt_years)
    return float(np.std(sigmas, ddof=1))


# =============================================================================
# 9. Full Parity & Scale Benchmark Runners
# =============================================================================


def run_parity_suite(csv_path: Path, lsmc_paths: int = 50_000, commodity: str | None = None) -> dict[str, object]:
    t0 = time.perf_counter()
    series = load_pinksheet_series(csv_path, commodity=commodity)
    prices = series["prices"]
    dt = float(series["dt_years"])
    dates = series["dates"]
    clusters = decade_clusters_from_dates(dates)

    # 1. Hotelling (1931)
    h_ana_c = solve_hotelling_analytical_linear(100.0, 0.05, 120.0, 2.0, 20.0, monopoly=False)
    h_ana_m = solve_hotelling_analytical_linear(100.0, 0.05, 120.0, 2.0, 20.0, monopoly=True)
    h_bvp_c = solve_hotelling_bvp_linear_comp(100.0, 0.05, 120.0, 2.0, 20.0, n_steps=500, tol=1e-12)
    h_cheb_c = solve_hotelling_chebyshev_hjb(100.0, 0.05, 120.0, 2.0, 20.0, n_nodes=48, s_min=1.0, s_max=100.0, tol=1e-12)
    h_vfi_c = solve_hotelling_vfi_100p(100.0, 0.05, 120.0, 2.0, 20.0, periods=100, dt=0.15, n_grid=201)

    # 2. Pindyck (1978)
    pindyck = solve_pindyck_bvp()

    # 3. Dixit-Pindyck (1994)
    ro = solve_real_options_suite()

    # 4. PDEs
    ss_entry = solve_steady_state_pde_gbm(0.08, 0.04, 0.25, 10.0, 100.0, math.log(ro["entry_trigger"] * 0.01), "entry", 36)
    ss_ab = solve_steady_state_pde_gbm(0.08, 0.04, 0.25, 10.0, 10.0, math.log(ro["perm_exit_trigger"] * 100.0), "abandon", 36)
    cn_entry = solve_cn_200x1000_entry_gbm(0.08, 0.04, 0.25, 10.0, 100.0, ro["entry_trigger"], n_x=200, n_tau=1000, horizon=100.0)

    # 5. LSMC (spot call, horizon 3.0)
    strike = math.exp(4.20)
    euro_exact = schwartz_smith_european_call(1.4, 0.28, 0.05, 0.02, 0.16, 0.03, 0.30, 0.05, 0.0, 4.20, strike, 3.0)
    lsmc = solve_lsmc_schwartz_smith(
        n_paths=lsmc_paths,
        n_steps=50,
        horizon=3.0,
        payoff_kind="spot_call",
        n_oos_paths=max(2_000, lsmc_paths * 2 // 5),
        seed=SEED,
    )

    # 6. Salant (1976)
    salant = solve_salant_olne()

    # 7. Empirical calibration
    gbm_emp = estimate_gbm_mle(prices, dt)
    ou_emp = estimate_ou_mle(prices, dt)
    ss_emp = estimate_schwartz_smith_kalman(prices, dt)
    mr_emp = compute_mean_reversion_test(prices, clusters)
    diag_emp = compute_diagnostics(ss_emp["std_innovations"], lags=12)
    lr_stat = max(0.0, 2.0 * (ss_emp["log_likelihood"] - ou_emp["log_likelihood"])) if ou_emp["stationary"] else None
    lr_pval = float(1.0 - stats.chi2.cdf(lr_stat, df=2)) if lr_stat is not None else None
    boot_se_sigma = stationary_block_bootstrap_gbm_sigma_se(prices, dt, reps=500, expected_block_len=9.0, seed=2026)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ou_out: dict[str, object] = {"stationary": ou_emp["stationary"]}
    if ou_emp["stationary"]:
        for k in ("kappa", "theta", "sigma", "se_kappa", "se_theta", "se_sigma", "log_likelihood", "half_life_years"):
            ou_out[k] = ou_emp[k]

    return {
        "input": str(csv_path),
        "commodity": series["commodity"],
        "n_observations": len(prices),
        "hotelling": {
            "comp_t_analytical": h_ana_c["t_star"],
            "comp_t_bvp": h_bvp_c["t_star"],
            "comp_bvp_t_rel_err": abs(h_bvp_c["t_star"] - h_ana_c["t_star"]) / h_ana_c["t_star"],
            "comp_p0_analytical": h_ana_c["p0"],
            "comp_rent0_analytical": h_ana_c["rent0"],
            "comp_rent0_bvp": h_bvp_c["rent0"],
            "comp_rent0_chebyshev": h_cheb_c["rent0"],
            "comp_bvp_rent_rel_err": abs(h_bvp_c["rent0"] - h_ana_c["rent0"]) / h_ana_c["rent0"],
            "comp_cheb_rent_rel_err": abs(h_cheb_c["rent0"] - h_ana_c["rent0"]) / h_ana_c["rent0"],
            "comp_pv_analytical": h_ana_c["pv"],
            "comp_pv_chebyshev": h_cheb_c["pv"],
            "comp_cheb_pv_rel_err": abs(h_cheb_c["pv"] - h_ana_c["pv"]) / h_ana_c["pv"],
            "comp_pv_vfi_100p": h_vfi_c["pv"],
            "comp_vfi_pv_rel_err": abs(h_vfi_c["pv"] - h_ana_c["pv"]) / h_ana_c["pv"],
            "mon_t_analytical": h_ana_m["t_star"],
            "mon_p0_analytical": h_ana_m["p0"],
            "mon_pv_analytical": h_ana_m["pv"],
        },
        "pindyck": pindyck,
        "real_options": ro,
        "pde": {
            "ss_entry_trigger": ss_entry["trigger"],
            "ss_entry_rel_err": abs(ss_entry["trigger"] - ro["entry_trigger"]) / ro["entry_trigger"],
            "ss_entry_residual": ss_entry["residual"],
            "ss_abandon_trigger": ss_ab["trigger"],
            "ss_abandon_rel_err": abs(ss_ab["trigger"] - ro["perm_exit_trigger"]) / ro["perm_exit_trigger"],
            "ss_abandon_residual": ss_ab["residual"],
            "cn_200x1000_trigger": cn_entry["trigger"],
            "cn_200x1000_rel_err": abs(cn_entry["trigger"] - ro["entry_trigger"]) / ro["entry_trigger"],
            "cn_max_lcp_residual": cn_entry["max_lcp_residual"],
        },
        "lsmc": {
            "spot0": strike,
            "european_call_exact": euro_exact,
            "american_in_sample": lsmc["in_sample"],
            "se_in_sample": lsmc["se_in_sample"],
            "american_out_of_sample": lsmc["out_of_sample"],
            "se_out_of_sample": lsmc["se_out_of_sample"],
            "exercise_fraction": lsmc["exercise_fraction"],
            "mean_exercise_time": lsmc["mean_exercise_time"],
            "n_paths_used": lsmc["n_paths_used"],
        },
        "salant": salant,
        "empirical": {
            "gbm_alpha": gbm_emp["alpha"],
            "gbm_sigma": gbm_emp["sigma"],
            "gbm_se_alpha": gbm_emp["se_alpha"],
            "gbm_se_sigma": gbm_emp["se_sigma"],
            "gbm_boot_se_sigma": boot_se_sigma,
            "gbm_log_likelihood": gbm_emp["log_likelihood"],
            "ou": ou_out,
            "ss_kappa": ss_emp["kappa"],
            "ss_mu_xi": ss_emp["mu_xi"],
            "ss_sigma_chi": ss_emp["sigma_chi"],
            "ss_sigma_xi": ss_emp["sigma_xi"],
            "ss_rho_chi_xi": ss_emp["rho_chi_xi"],
            "ss_log_likelihood": ss_emp["log_likelihood"],
            **mr_emp,
            "lr_ou_vs_ss_stat": lr_stat,
            "lr_ou_vs_ss_p_value": lr_pval,
            "kalman_ljung_box_q12": diag_emp["ljung_box_q12"],
            "kalman_jarque_bera": diag_emp["jarque_bera"],
            "kalman_durbin_watson": diag_emp["durbin_watson"],
        },
        "elapsed_ms": elapsed_ms,
    }


def run_single_bench_pass(csv_path: Path, lsmc_paths: int = 50_000, commodity: str | None = None) -> dict[str, object]:
    """Matches hotelling-cli `bench` workload 1-to-1."""
    t_total = time.perf_counter()

    # 1. Hotelling 100-period VFI + Chebyshev HJB (36 nodes, s_min=2.0)
    t_h = time.perf_counter()
    h_ana = solve_hotelling_analytical_linear(100.0, 0.05, 120.0, 2.0, 20.0, monopoly=False)
    h_vfi = solve_hotelling_vfi_100p(100.0, 0.05, 120.0, 2.0, 20.0, periods=100, dt=0.15, n_grid=201)
    h_cheb = solve_hotelling_chebyshev_hjb(100.0, 0.05, 120.0, 2.0, 20.0, n_nodes=36, s_min=2.0, s_max=100.0, tol=1e-12)
    h_rent_err = abs(h_cheb["rent0"] - h_ana["rent0"]) / h_ana["rent0"]
    hotelling_ms = (time.perf_counter() - t_h) * 1000.0

    # 2. Dixit-Pindyck + 200x1000 CN PDE + steady-state Chebyshev PDE
    t_p = time.perf_counter()
    b1, _, _, _ = fundamental_quadratic_roots(0.08, 0.04, 0.25)
    dp_trig = (b1 / (b1 - 1.0)) * 0.04 * (100.0 + 10.0 / 0.08)
    cn = solve_cn_200x1000_entry_gbm(0.08, 0.04, 0.25, 10.0, 100.0, dp_trig, n_x=200, n_tau=1000, horizon=100.0)
    ss_pde = solve_steady_state_pde_gbm(0.08, 0.04, 0.25, 10.0, 100.0, math.log(dp_trig * 0.01), "entry", 36)
    pde_ss_err = abs(ss_pde["trigger"] - dp_trig) / dp_trig
    pde_ms = (time.perf_counter() - t_p) * 1000.0

    # 3. 50,000-path 2F Schwartz-Smith LSMC (ProjectInvestment, horizon 5.0, 20k OOS)
    t_l = time.perf_counter()
    lsmc = solve_lsmc_schwartz_smith(
        n_paths=lsmc_paths,
        n_steps=50,
        horizon=5.0,
        payoff_kind="project",
        n_oos_paths=20_000,
        seed=SEED,
    )
    lsmc_ms = (time.perf_counter() - t_l) * 1000.0

    # 4. Salant OLNE
    t_s = time.perf_counter()
    salant = solve_salant_olne()
    salant_ms = (time.perf_counter() - t_s) * 1000.0

    # 5. Empirical CSV load + GBM MLE + OU MLE
    t_e = time.perf_counter()
    series = load_pinksheet_series(csv_path, commodity=commodity)
    gbm = estimate_gbm_mle(series["prices"], float(series["dt_years"]))
    ou = estimate_ou_mle(series["prices"], float(series["dt_years"]))
    empirical_ms = (time.perf_counter() - t_e) * 1000.0
    total_ms = (time.perf_counter() - t_total) * 1000.0

    return {
        "total_ms": total_ms,
        "hotelling_ms": hotelling_ms,
        "pde_ms": pde_ms,
        "lsmc_ms": lsmc_ms,
        "salant_ms": salant_ms,
        "empirical_ms": empirical_ms,
        "hotelling_chebyshev_rent_rel_err": h_rent_err,
        "hotelling_100p_vfi_pv": h_vfi["pv"],
        "dixit_pindyck_trigger": dp_trig,
        "pde_steady_state_rel_err": pde_ss_err,
        "pde_200x1000_cn_trigger": cn["trigger"],
        "lsmc_50k_in_sample": lsmc["in_sample"],
        "lsmc_50k_se": lsmc["se_in_sample"],
        "lsmc_50k_out_of_sample": lsmc["out_of_sample"],
        "salant_residual_norm": salant["residual_norm"],
        "empirical_series": f"{series['commodity']} ({series['unit']})",
        "empirical_obs": len(series["prices"]),
        "empirical_gbm_sigma": gbm["sigma"],
        "empirical_ou_kappa": ou["kappa"] if ou["stationary"] else None,
    }


def run_bench_suite(csv_path: Path, runs: int = 3, lsmc_paths: int = 50_000, commodity: str | None = None) -> dict[str, object]:
    cold = run_single_bench_pass(csv_path, lsmc_paths=lsmc_paths, commodity=commodity)
    warm = [run_single_bench_pass(csv_path, lsmc_paths=lsmc_paths, commodity=commodity) for _ in range(runs)]
    warm_totals = [float(w["total_ms"]) for w in warm]
    ref = warm[-1]
    return {
        "input": str(csv_path),
        "runs": runs,
        "lsmc_paths": lsmc_paths,
        "cold_elapsed_ms": float(cold["total_ms"]),
        "warm_runs_ms": warm_totals,
        "median_warm_ms": float(np.median(warm_totals)),
        "hotelling_ms": float(np.median([float(w["hotelling_ms"]) for w in warm])),
        "pde_ms": float(np.median([float(w["pde_ms"]) for w in warm])),
        "lsmc_ms": float(np.median([float(w["lsmc_ms"]) for w in warm])),
        "salant_ms": float(np.median([float(w["salant_ms"]) for w in warm])),
        "empirical_ms": float(np.median([float(w["empirical_ms"]) for w in warm])),
        "hotelling_chebyshev_rent_rel_err": ref["hotelling_chebyshev_rent_rel_err"],
        "hotelling_100p_vfi_pv": ref["hotelling_100p_vfi_pv"],
        "dixit_pindyck_trigger": ref["dixit_pindyck_trigger"],
        "pde_steady_state_rel_err": ref["pde_steady_state_rel_err"],
        "pde_200x1000_cn_trigger": ref["pde_200x1000_cn_trigger"],
        "lsmc_50k_in_sample": ref["lsmc_50k_in_sample"],
        "lsmc_50k_se": ref["lsmc_50k_se"],
        "lsmc_50k_out_of_sample": ref["lsmc_50k_out_of_sample"],
        "salant_residual_norm": ref["salant_residual_norm"],
        "empirical_series": ref["empirical_series"],
        "empirical_obs": ref["empirical_obs"],
        "empirical_gbm_sigma": ref["empirical_gbm_sigma"],
        "empirical_ou_kappa": ref["empirical_ou_kappa"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python reference oracle & benchmark for hotelling-rs")
    data_dir = repo_root() / "benchmarks" / "data"
    parser.add_argument("--parity-csv", type=Path, default=data_dir / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=data_dir / "scale.csv")
    parser.add_argument("--output", type=Path, default=repo_root() / "benchmarks" / "python_results.json")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--paths", type=int, default=50_000)
    args = parser.parse_args()

    t_all = time.perf_counter()
    parity_res = run_parity_suite(args.parity_csv, lsmc_paths=args.paths)
    parity_bench = run_bench_suite(args.parity_csv, runs=1, lsmc_paths=args.paths)
    scale_parity = run_parity_suite(args.scale_csv, lsmc_paths=args.paths)
    scale_bench = run_bench_suite(args.scale_csv, runs=args.runs, lsmc_paths=args.paths)
    total_wall_ms = (time.perf_counter() - t_all) * 1000.0

    results = {
        "engine": "python_numpy_scipy",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": __import__("scipy").__version__,
        "peak_rss_mb": peak_rss_mb(),
        "total_wall_ms": total_wall_ms,
        "scale_ms_median": float(scale_bench["median_warm_ms"]),
        "parity": parity_res,
        "parity_bench": parity_bench,
        "scale_parity": scale_parity,
        "scale_bench": scale_bench,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "peak_rss_mb": results["peak_rss_mb"], "parity_ms": parity_res["elapsed_ms"], "scale_parity_ms": scale_parity["elapsed_ms"], "scale_bench_median_ms": scale_bench["median_warm_ms"], "total_wall_ms": total_wall_ms}, indent=2))


if __name__ == "__main__":
    main()
