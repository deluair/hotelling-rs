*! Independent StataNow 19.5 SE Reference Oracle & Benchmark for hotelling-rs
*
* Uses strictly built-in Stata 19.5 SE commands (clear all, set more off,
* set seed, timer, set type double, import delimited, tsset, regress, newey,
* summarize, file) and Mata (zero external SSC packages):
*   1. Hotelling (1931): exact closed-form linear extraction (competitive &
*      monopoly), backward RK4 BVP, Chebyshev-Lobatto HJB spectral collocation,
*      and 100-period discrete-time Bellman VFI (Fritsch-Carlson PCHIP + Brent).
*   2. Pindyck (1978): 4D Hermite-Simpson collocation BVP with O(N) banded LU
*      Newton-Raphson and adaptive horizon continuation.
*   3. Dixit-Pindyck (1994): Vieta fundamental quadratic roots, perpetual entry,
*      permanent exit, Dixit (1989) reversible hysteresis, and 4-trigger
*      entry/mothballing/reactivation/abandonment hysteresis.
*   4. Free-boundary PDEs: Chebyshev moving-boundary steady-state elliptic PDEs
*      (entry & abandon) and 200x1000 Crank-Nicolson PDE with Rannacher
*      smoothing & Brennan-Schwartz direct tridiagonal LCP.
*   5. 2-Factor Schwartz-Smith (2000): exact European call anchor and vectorized
*      antithetic Longstaff-Schwartz Monte Carlo (50,000 in-sample + 20,000
*      out-of-sample paths, total-degree-3 Chebyshev basis, ridge QR).
*   6. Salant (1976): OPEC dominant-firm competitive-fringe open-loop Nash
*      equilibrium (linear demand + 16-point Gauss-Legendre NPV & welfare).
*   7. Empirical World Bank Pink Sheet calibration: GBM exact MLE, Politis-Romano
*      stationary block bootstrap, 1-factor OU exact AR(1) MLE with analytical
*      observed-Hessian SEs, 2-factor Schwartz-Smith Joseph-form Kalman MLE
*      (Nelder-Mead + BFGS), mean-reversion OLS (classical, HC1, Newey-West HAC,
*      decade cluster via built-in Stata regress/newey), LR test, and Ljung-Box /
*      Jarque-Bera / Durbin-Watson diagnostics.
*
* Emits clean valid JSON to benchmarks/stata_results.json.

clear all
set more off
set seed 42
timer clear
set type double

* ---------------------------------------------------------------------------
* Mata Numerical, Real-Options, Equilibrium & State-Space Engine
* ---------------------------------------------------------------------------
mata:
mata set matastrict on

/* ---- Scalar & JSON Helpers ---- */

real scalar min2(real scalar a, real scalar b) return(a < b ? a : b)
real scalar max2(real scalar a, real scalar b) return(a > b ? a : b)

real scalar clamp_s(real scalar x, real scalar lo, real scalar hi)
{
    if (x < lo) return(lo)
    if (x > hi) return(hi)
    return(x)
}

real colvector clamp_col(real colvector x, real scalar lo, real scalar hi)
{
    real colvector r
    r = x
    r = r :+ (lo :- r) :* (r :< lo)
    r = r :+ (hi :- r) :* (r :> hi)
    return(r)
}

real scalar median_colvec(real colvector x)
{
    real colvector sx
    real scalar n
    n = rows(x)
    if (n <= 0) return(.)
    sx = sort(x, 1)
    if (mod(n, 2) == 1) return(sx[(n + 1) / 2])
    return(0.5 * (sx[n / 2] + sx[n / 2 + 1]))
}

real scalar one_minus_exp_over_x_s(real scalar u)
{
    real scalar u2
    if (abs(u) < 1e-5) {
        u2 = u * u
        return(1.0 - 0.5 * u + u2 / 6.0 - (u2 * u) / 24.0 + (u2 * u2) / 120.0)
    }
    return(-expm1(-u) / u)
}

real colvector one_minus_exp_over_x_col(real colvector u)
{
    real colvector out, small_idx, big_idx, us, ub
    out = J(rows(u), 1, 0.0)
    small_idx = selectindex(abs(u) :< 1e-5)
    if (rows(small_idx) > 0) {
        us = u[small_idx]
        out[small_idx] = 1.0 :- 0.5 :* us :+ (us :^ 2) :/ 6.0 :- (us :^ 3) :/ 24.0 :+ (us :^ 4) :/ 120.0
    }
    big_idx = selectindex(abs(u) :>= 1e-5)
    if (rows(big_idx) > 0) {
        ub = u[big_idx]
        out[big_idx] = (-expm1(-ub)) :/ ub
    }
    return(out)
}

string scalar jescape(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, char(34), "\" + char(34), .)
    out = subinstr(out, char(9), "\t", .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    return(out)
}

string scalar jquote(string scalar s)
{
    return(char(34) + jescape(s) + char(34))
}

string scalar jnum(real scalar x)
{
    string scalar s, head, tail
    real scalar epos
    if (missing(x)) return("null")
    if (x == 0.0) return("0.0")
    s = strtrim(strofreal(x, "%24.17g"))
    if (substr(s, 1, 1) == ".") {
        s = "0" + s
    }
    else if (substr(s, 1, 2) == "-.") {
        s = "-0." + substr(s, 3, .)
    }
    epos = strpos(s, "e")
    if (epos == 0) epos = strpos(s, "E")
    if (epos > 0) {
        head = substr(s, 1, epos - 1)
        tail = substr(s, epos, .)
        if (substr(head, strlen(head), 1) == ".") head = head + "0"
        s = head + tail
    }
    else {
        if (substr(s, strlen(s), 1) == ".") s = s + "0"
    }
    return(s)
}

string scalar jint(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%20.0f")))
}

string scalar jbool(real scalar b)
{
    if (b) return("true")
    return("false")
}

/* ---- Struct Definitions ---- */

struct ChebBasis {
    real scalar lower
    real scalar upper
    real scalar n
    real colvector xi
    real colvector x
    real matrix phi
    real matrix d_x
}

struct HotellingAnalyticOut {
    real scalar t_star
    real scalar p0
    real scalar rent0
    real scalar pv
}

struct HotellingSuiteOut {
    real scalar comp_t_analytical
    real scalar comp_t_bvp
    real scalar comp_bvp_t_rel_err
    real scalar comp_p0_analytical
    real scalar comp_rent0_analytical
    real scalar comp_rent0_bvp
    real scalar comp_rent0_chebyshev
    real scalar comp_bvp_rent_rel_err
    real scalar comp_cheb_rent_rel_err
    real scalar comp_pv_analytical
    real scalar comp_pv_chebyshev
    real scalar comp_cheb_pv_rel_err
    real scalar comp_pv_vfi_100p
    real scalar comp_vfi_pv_rel_err
    real scalar mon_t_analytical
    real scalar mon_p0_analytical
    real scalar mon_pv_analytical
}

struct PindyckOut {
    real scalar initial_price
    real scalar min_price
    real scalar price_min_time
    real scalar terminal_price
    real scalar is_u_shaped_price
    real scalar cumulative_discoveries
    real scalar present_value
    real scalar bvp_residual_norm
}

struct RealOptionsOut {
    real scalar beta1
    real scalar beta2
    real scalar root1_residual
    real scalar root2_residual
    real scalar entry_trigger
    real scalar marshallian_trigger
    real scalar option_multiplier
    real scalar d_trigger_d_sigma
    real scalar perm_entry_trigger
    real scalar perm_exit_trigger
    real scalar perm_residual_norm
    real scalar dixit1989_entry_trigger
    real scalar dixit1989_exit_trigger
    real scalar dixit1989_residual_norm
    real scalar hyst_abandon_trigger
    real scalar hyst_mothball_trigger
    real scalar hyst_reactivate_trigger
    real scalar hyst_invest_trigger
    real scalar hyst_residual_norm
}

struct PdeOut {
    real scalar ss_entry_trigger
    real scalar ss_entry_rel_err
    real scalar ss_entry_residual
    real scalar ss_abandon_trigger
    real scalar ss_abandon_rel_err
    real scalar ss_abandon_residual
    real scalar cn_200x1000_trigger
    real scalar cn_200x1000_rel_err
    real scalar cn_max_lcp_residual
}

struct LsmcOut {
    real scalar spot0
    real scalar european_call_exact
    real scalar american_in_sample
    real scalar se_in_sample
    real scalar american_out_of_sample
    real scalar se_out_of_sample
    real scalar exercise_fraction
    real scalar mean_exercise_time
    real scalar n_paths_used
}

struct SalantOut {
    real scalar t_phase0
    real scalar t_fringe_exhaustion
    real scalar t_cartel_exhaustion
    real scalar competitive_exhaustion
    real scalar monopoly_exhaustion
    real scalar lambda_fringe
    real scalar lambda_cartel
    real scalar initial_price_nash
    real scalar initial_price_comp
    real scalar initial_price_mon
    real scalar fringe_npv
    real scalar cartel_npv
    real scalar total_welfare
    real scalar residual_norm
}

struct OuOut {
    real scalar stationary
    real scalar kappa
    real scalar theta
    real scalar sigma
    real scalar se_kappa
    real scalar se_theta
    real scalar se_sigma
    real scalar log_likelihood
    real scalar half_life_years
}

struct EmpiricalOut {
    real scalar gbm_alpha
    real scalar gbm_sigma
    real scalar gbm_se_alpha
    real scalar gbm_se_sigma
    real scalar gbm_boot_se_sigma
    real scalar gbm_log_likelihood
    struct OuOut scalar ou
    real scalar ss_kappa
    real scalar ss_mu_xi
    real scalar ss_sigma_chi
    real scalar ss_sigma_xi
    real scalar ss_rho_chi_xi
    real scalar ss_log_likelihood
    real scalar mr_intercept
    real scalar mr_slope_beta
    real scalar mr_se_classical
    real scalar mr_se_hc1
    real scalar mr_se_newey_west
    real scalar mr_se_cluster
    real scalar mr_t_stat_hac
    real scalar mr_p_value_hac
    real scalar mr_r_squared
    real scalar lr_ou_vs_ss_stat
    real scalar lr_ou_vs_ss_p_value
    real scalar kalman_ljung_box_q12
    real scalar kalman_jarque_bera
    real scalar kalman_durbin_watson
}

struct ParitySuiteOut {
    string scalar input_path
    string scalar commodity
    real scalar n_observations
    struct HotellingSuiteOut scalar hotelling
    struct PindyckOut scalar pindyck
    struct RealOptionsOut scalar real_options
    struct PdeOut scalar pde
    struct LsmcOut scalar lsmc
    struct SalantOut scalar salant
    struct EmpiricalOut scalar empirical
    real scalar elapsed_ms
}

struct BenchPassOut {
    real scalar total_ms
    real scalar hotelling_ms
    real scalar pde_ms
    real scalar lsmc_ms
    real scalar salant_ms
    real scalar empirical_ms
    real scalar hotelling_chebyshev_rent_rel_err
    real scalar hotelling_100p_vfi_pv
    real scalar dixit_pindyck_trigger
    real scalar pde_steady_state_rel_err
    real scalar pde_200x1000_cn_trigger
    real scalar lsmc_50k_in_sample
    real scalar lsmc_50k_se
    real scalar lsmc_50k_out_of_sample
    real scalar salant_residual_norm
    string scalar empirical_series
    real scalar empirical_obs
    real scalar empirical_gbm_sigma
    real scalar empirical_ou_kappa
}

struct BenchSuiteOut {
    string scalar input_path
    real scalar runs
    real scalar lsmc_paths
    real scalar cold_elapsed_ms
    real colvector warm_runs_ms
    real scalar median_warm_ms
    real scalar hotelling_ms
    real scalar pde_ms
    real scalar lsmc_ms
    real scalar salant_ms
    real scalar empirical_ms
    real scalar hotelling_chebyshev_rent_rel_err
    real scalar hotelling_100p_vfi_pv
    real scalar dixit_pindyck_trigger
    real scalar pde_steady_state_rel_err
    real scalar pde_200x1000_cn_trigger
    real scalar lsmc_50k_in_sample
    real scalar lsmc_50k_se
    real scalar lsmc_50k_out_of_sample
    real scalar salant_residual_norm
    string scalar empirical_series
    real scalar empirical_obs
    real scalar empirical_gbm_sigma
    real scalar empirical_ou_kappa
}

struct SeriesInput {
    string scalar commodity
    string scalar unit
    string scalar freq
    real scalar dt_years
    real colvector prices
    real scalar mr_intercept
    real scalar mr_slope_beta
    real scalar mr_se_classical
    real scalar mr_se_hc1
    real scalar mr_se_newey_west
    real scalar mr_se_cluster
    real scalar mr_t_stat_hac
    real scalar mr_p_value_hac
    real scalar mr_r_squared
}

struct QuadRule {
    real colvector nodes
    real colvector weights
}

/* ---- 1. Gauss-Legendre Quadrature & Chebyshev-Lobatto Basis ---- */

struct QuadRule scalar gauss_legendre(real scalar n)
{
    struct QuadRule scalar q
    real scalar m, i, iter, z, p1, p2, p3, pp, dz, w, pi_c, j
    pi_c = pi()
    q.nodes = J(n, 1, 0.0)
    q.weights = J(n, 1, 0.0)
    m = ceil(0.5 * n)
    for (i = 1; i <= m; i++) {
        z = cos(pi_c * ((i - 1) + 0.75) / (n + 0.5))
        pp = 1.0
        for (iter = 1; iter <= 64; iter++) {
            p1 = 1.0
            p2 = 0.0
            for (j = 1; j <= n; j++) {
                p3 = p2
                p2 = p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            dz = p1 / pp
            z = z - dz
            if (abs(dz) <= 1e-15) break
        }
        q.nodes[i] = -z
        q.nodes[n + 1 - i] = z
        w = 2.0 / ((1.0 - z * z) * pp * pp)
        q.weights[i] = w
        q.weights[n + 1 - i] = w
    }
    return(q)
}

struct ChebBasis scalar chebyshev_lobatto_basis(real scalar lower, real scalar upper, real scalar n)
{
    struct ChebBasis scalar cb
    real colvector idx, theta, c, sign_v, coeff
    real rowvector j_row
    real matrix diff_xi, d_xi
    real scalar i
    cb.lower = lower
    cb.upper = upper
    cb.n = n
    idx = (0::(n - 1))
    cb.xi = -cos(pi() :* idx :/ (n - 1))
    cb.xi[1] = -1.0
    cb.xi[n] = 1.0
    cb.x = lower :+ 0.5 :* (1.0 :+ cb.xi) :* (upper - lower)
    theta = acos(clamp_col(cb.xi, -1.0, 1.0))
    j_row = (0..(n - 1))
    cb.phi = cos(theta * j_row)

    c = J(n, 1, 1.0)
    c[1] = 2.0
    c[n] = 2.0
    sign_v = (-1.0) :^ idx
    coeff = c :* sign_v
    diff_xi = cb.xi * J(1, n, 1.0) :- J(n, 1, 1.0) * cb.xi'
    for (i = 1; i <= n; i++) {
        diff_xi[i, i] = 1.0
    }
    d_xi = (coeff * (1.0 :/ coeff')) :/ diff_xi
    for (i = 1; i <= n; i++) {
        d_xi[i, i] = 0.0
        d_xi[i, i] = -sum(d_xi[i, .])
    }
    cb.d_x = d_xi :* (2.0 / (upper - lower))
    return(cb)
}

real rowvector clenshaw_eval_and_deriv(real colvector coeffs, real scalar lower, real scalar upper, real scalar x)
{
    real scalar xi, n, b1, b2, b0, k, val, d1, d2, d0, deriv_xi, deriv_x
    real colvector dc
    xi = clamp_s(2.0 * (x - lower) / (upper - lower) - 1.0, -1.0, 1.0)
    n = rows(coeffs)
    b1 = 0.0
    b2 = 0.0
    for (k = n; k >= 2; k--) {
        b0 = coeffs[k] + 2.0 * xi * b1 - b2
        b2 = b1
        b1 = b0
    }
    val = coeffs[1] + xi * b1 - b2

    dc = J(n, 1, 0.0)
    for (k = n - 1; k >= 1; k--) {
        dc[k] = 2.0 * k * coeffs[k + 1] + (k + 2 <= n ? dc[k + 2] : 0.0)
    }
    dc[1] = 0.5 * dc[1]
    d1 = 0.0
    d2 = 0.0
    for (k = n; k >= 2; k--) {
        d0 = dc[k] + 2.0 * xi * d1 - d2
        d2 = d1
        d1 = d0
    }
    deriv_xi = dc[1] + xi * d1 - d2
    deriv_x = deriv_xi * (2.0 / (upper - lower))
    return((val, deriv_x))
}

/* ---- 2. Hotelling (1931) Solvers ---- */

real scalar solve_hotelling_g_equation(real scalar r, real scalar rhs)
{
    real scalar t, iter, er, f, fp, t_next
    if (rhs == 0.0) return(0.0)
    t = (rhs * r < 0.25 ? sqrt(2.0 * rhs / r) : rhs + 1.0 / r)
    for (iter = 1; iter <= 64; iter++) {
        er = exp(-r * t)
        f = t - (1.0 - er) / r - rhs
        fp = 1.0 - er
        if (abs(f) <= 1e-15 * (1.0 + rhs)) return(t)
        t_next = max2(0.5 * t, t - f / fp)
        if (abs(t_next - t) <= 1e-15 * (1.0 + t)) return(t_next)
        t = t_next
    }
    return(t)
}

struct HotellingAnalyticOut scalar solve_hotelling_analytic_lin(
    real scalar s0, real scalar r, real scalar a, real scalar b, real scalar c0, real scalar monopoly
)
{
    struct HotellingAnalyticOut scalar out
    real scalar delta, kappa_m, t_star, er0, lam0, q0, one_m_e
    delta = a - c0
    kappa_m = (monopoly ? 2.0 : 1.0)
    t_star = solve_hotelling_g_equation(r, kappa_m * b * s0 / delta)
    er0 = exp(-r * t_star)
    lam0 = delta * er0
    q0 = (delta / (kappa_m * b)) * (1.0 - er0)
    one_m_e = 1.0 - er0
    out.t_star = t_star
    out.p0 = a - b * q0
    out.rent0 = lam0
    out.pv = (delta * delta / (2.0 * kappa_m * b * r)) * one_m_e * one_m_e
    return(out)
}

real rowvector hotelling_rk4_back_step(real scalar s, real scalar lam, real scalar h, real scalar a, real scalar b, real scalar c0, real scalar r)
{
    real scalar ds1, dl1, ds2, dl2, ds3, dl3, ds4, dl4, lpos
    lpos = max2(0.0, lam)
    ds1 = max2(0.0, (a - c0 - lpos) / b)
    dl1 = -r * lpos

    lpos = max2(0.0, lam + 0.5 * h * dl1)
    ds2 = max2(0.0, (a - c0 - lpos) / b)
    dl2 = -r * lpos

    lpos = max2(0.0, lam + 0.5 * h * dl2)
    ds3 = max2(0.0, (a - c0 - lpos) / b)
    dl3 = -r * lpos

    lpos = max2(0.0, lam + h * dl3)
    ds4 = max2(0.0, (a - c0 - lpos) / b)
    dl4 = -r * lpos

    return((s + (h / 6.0) * (ds1 + 2.0 * ds2 + 2.0 * ds3 + ds4),
            lam + (h / 6.0) * (dl1 + 2.0 * dl2 + 2.0 * dl3 + dl4)))
}

real rowvector solve_hotelling_bvp_linear_comp(
    real scalar s0, real scalar r, real scalar a, real scalar b, real scalar c0, real scalar n_steps, real scalar tol
)
{
    real scalar lam_term, q_scale, t_est, h_find, tau, s_cur, lam_cur, hit_tol
    real scalar max_find, iter, lo, hi, mid, j, dt
    real rowvector nxt
    lam_term = a - c0
    q_scale = max2(1e-6, (a - c0) / b)
    t_est = (s0 / q_scale) * 2.0 + 4.0 / r
    h_find = clamp_s(t_est / (max2(n_steps, 200) * 2.0), 1e-4, 0.05)
    tau = 0.0
    s_cur = 0.0
    lam_cur = lam_term
    hit_tol = min2(tol, 1e-14)
    max_find = max2(10000, ceil(t_est * 20.0 / h_find))

    for (iter = 1; iter <= max_find; iter++) {
        nxt = hotelling_rk4_back_step(s_cur, lam_cur, h_find, a, b, c0, r)
        if (nxt[1] >= s0) {
            lo = 0.0
            hi = h_find
            for (j = 1; j <= 56; j++) {
                mid = 0.5 * (lo + hi)
                nxt = hotelling_rk4_back_step(s_cur, lam_cur, mid, a, b, c0, r)
                if (nxt[1] < s0) lo = mid
                else hi = mid
                if (hi - lo <= hit_tol * (1.0 + h_find)) break
            }
            tau = tau + 0.5 * (lo + hi)
            break
        }
        tau = tau + h_find
        s_cur = nxt[1]
        lam_cur = max2(0.0, nxt[2])
    }

    dt = tau / n_steps
    s_cur = 0.0
    lam_cur = lam_term
    for (iter = 1; iter <= n_steps; iter++) {
        nxt = hotelling_rk4_back_step(s_cur, lam_cur, dt, a, b, c0, r)
        s_cur = nxt[1]
        lam_cur = nxt[2]
    }
    return((tau, max2(0.0, lam_cur)))
}

real rowvector solve_hotelling_chebyshev_hjb(
    real scalar s0, real scalar r, real scalar a, real scalar b, real scalar c0,
    real scalar n_nodes, real scalar s_min, real scalar s_max, real scalar tol
)
{
    struct ChebBasis scalar cb
    struct HotellingAnalyticOut scalar h_smin
    real matrix d_phi, jac
    real colvector ds, frac, v_init, coeffs, v, dv, q, pi_v, res, dc, cand, rc
    real scalar margin0, v_smin, iter, rn, step, accepted, k, rcn
    real rowvector ev

    cb = chebyshev_lobatto_basis(s_min, s_max, n_nodes)
    d_phi = cb.d_x * cb.phi
    h_smin = solve_hotelling_analytic_lin(s_min, r, a, b, c0, 0)
    v_smin = h_smin.pv
    margin0 = max2(1.0, a - c0)
    ds = cb.x :- s_min
    ds = ds :* (ds :> 0.0)
    frac = ds :/ (s_max - s_min)
    v_init = v_smin :+ 0.4 :* margin0 :* ds :* (1.0 :- 0.25 :* frac)
    coeffs = lusolve(cb.phi, v_init)

    for (iter = 1; iter <= 80; iter++) {
        v = cb.phi * coeffs
        dv = d_phi * coeffs
        q = (a - c0 :- dv) :/ b
        q = q :* (q :> 0.0)
        pi_v = (a - c0) :* q :- 0.5 :* b :* (q :* q)
        res = r :* v :- (pi_v :- q :* dv)
        res[1] = v[1] - v_smin
        rn = max(abs(res))
        if (rn <= tol) break

        jac = r :* cb.phi :+ (q * J(1, n_nodes, 1.0)) :* d_phi
        jac[1, .] = cb.phi[1, .]
        dc = lusolve(jac, -res)
        step = 1.0
        accepted = 0
        for (k = 1; k <= 20; k++) {
            cand = coeffs :+ step :* dc
            v = cb.phi * cand
            dv = d_phi * cand
            q = (a - c0 :- dv) :/ b
            q = q :* (q :> 0.0)
            pi_v = (a - c0) :* q :- 0.5 :* b :* (q :* q)
            rc = r :* v :- (pi_v :- q :* dv)
            rc[1] = v[1] - v_smin
            rcn = max(abs(rc))
            if (!missing(rcn) & (rcn < rn | rcn <= tol)) {
                coeffs = cand
                accepted = 1
                break
            }
            step = 0.5 * step
        }
        if (!accepted) {
            coeffs = coeffs :+ 0.1 :* dc
        }
    }

    ev = clenshaw_eval_and_deriv(coeffs, s_min, s_max, s_max)
    return((ev[1], ev[2]))
}

real colvector pchip_slopes_uniform(real colvector y, real scalar inv_dx, real scalar n)
{
    real colvector delta, d
    real scalar i, d0, dn
    delta = (y[2..n] :- y[1..(n - 1)]) :* inv_dx
    d = J(n, 1, 0.0)
    if (n == 2) {
        d[1] = delta[1]
        d[2] = delta[1]
        return(d)
    }

    for (i = 2; i <= n - 1; i++) {
        if (delta[i - 1] * delta[i] > 0.0) {
            d[i] = 2.0 / (1.0 / delta[i - 1] + 1.0 / delta[i])
        }
        else {
            d[i] = 0.0
        }
    }

    d0 = 0.5 * (3.0 * delta[1] - delta[2])
    if ((d0 > 0.0 ? 1 : (d0 < 0.0 ? -1 : 0)) != (delta[1] > 0.0 ? 1 : (delta[1] < 0.0 ? -1 : 0))) {
        d0 = 0.0
    }
    else if ((delta[1] > 0.0 ? 1 : (delta[1] < 0.0 ? -1 : 0)) != (delta[2] > 0.0 ? 1 : (delta[2] < 0.0 ? -1 : 0)) & abs(d0) > 3.0 * abs(delta[1])) {
        d0 = 3.0 * delta[1]
    }
    d[1] = d0

    dn = 0.5 * (3.0 * delta[n - 1] - delta[n - 2])
    if ((dn > 0.0 ? 1 : (dn < 0.0 ? -1 : 0)) != (delta[n - 1] > 0.0 ? 1 : (delta[n - 1] < 0.0 ? -1 : 0))) {
        dn = 0.0
    }
    else if ((delta[n - 1] > 0.0 ? 1 : (delta[n - 1] < 0.0 ? -1 : 0)) != (delta[n - 2] > 0.0 ? 1 : (delta[n - 2] < 0.0 ? -1 : 0)) & abs(dn) > 3.0 * abs(delta[n - 1])) {
        dn = 3.0 * delta[n - 1]
    }
    d[n] = dn
    return(d)
}

real scalar pchip_eval_uniform(
    real scalar xq, real scalar inv_dx, real scalar dx, real colvector y, real colvector d, real scalar n
)
{
    real scalar pos, idx, t, t2, t3, h00, h10, h01, h11
    if (xq <= 0.0) return(y[1])
    pos = xq * inv_dx
    idx = floor(pos) + 1
    if (idx >= n) return(y[n])
    t = pos - (idx - 1)
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return(h00 * y[idx] + h10 * dx * d[idx] + h01 * y[idx + 1] + h11 * dx * d[idx + 1])
}

real scalar solve_hotelling_vfi_100p(
    real scalar s0, real scalar r, real scalar a, real scalar b, real scalar c0,
    real scalar periods, real scalar dt, real scalar n_grid
)
{
    real scalar beta, dx, inv_dx, q_sat, t, i, it, s_i, q_max
    real scalar ax, bx, x, w, v, fx, fw, fv, d_step, e_step, xm, tol1, tol2
    real scalar u, fu, r_p, q_p, p_p, etemp, sn, cgold, fa, fb, best_x, best_f
    real scalar s, pv, q
    real colvector v_curr, v_next, d_sl
    real matrix pol_hist

    beta = exp(-r * dt)
    dx = s0 / (n_grid - 1)
    inv_dx = 1.0 / dx
    q_sat = (a / b) * 1.1
    cgold = 0.3819660112501051

    v_curr = J(n_grid, 1, 0.0)
    v_next = J(n_grid, 1, 0.0)
    pol_hist = J(periods, n_grid, 0.0)

    for (t = periods; t >= 1; t--) {
        d_sl = pchip_slopes_uniform(v_curr, inv_dx, n_grid)
        v_next[1] = 0.0
        pol_hist[t, 1] = 0.0
        for (i = 2; i <= n_grid; i++) {
            s_i = (i - 1) * dx
            q_max = min2(s_i / dt, q_sat)
            if (q_max <= 1e-14) {
                v_next[i] = beta * pchip_eval_uniform(s_i, inv_dx, dx, v_curr, d_sl, n_grid)
                pol_hist[t, i] = 0.0
                continue
            }

            ax = 0.0
            bx = q_max
            x = ax + cgold * (bx - ax)
            w = x
            v = x
            sn = max2(0.0, s_i - x * dt)
            fx = -(((a - c0) * x - 0.5 * b * x * x) * dt + beta * pchip_eval_uniform(sn, inv_dx, dx, v_curr, d_sl, n_grid))
            fw = fx
            fv = fx
            d_step = 0.0
            e_step = 0.0

            for (it = 1; it <= 80; it++) {
                xm = 0.5 * (ax + bx)
                tol1 = 1e-10 * abs(x) + 1e-13
                tol2 = 2.0 * tol1
                if (abs(x - xm) <= (tol2 - 0.5 * (bx - ax))) break

                if (abs(e_step) > tol1) {
                    r_p = (x - w) * (fx - fv)
                    q_p = (x - v) * (fx - fw)
                    p_p = (x - v) * q_p - (x - w) * r_p
                    q_p = 2.0 * (q_p - r_p)
                    if (q_p > 0.0) {
                        p_p = -p_p
                    }
                    else {
                        q_p = -q_p
                    }
                    etemp = e_step
                    e_step = d_step
                    if (abs(p_p) < abs(0.5 * q_p * etemp) & p_p > q_p * (ax - x) & p_p < q_p * (bx - x)) {
                        d_step = p_p / q_p
                        u = x + d_step
                        if ((u - ax) < tol2 | (bx - u) < tol2) {
                            d_step = (xm >= x ? tol1 : -tol1)
                        }
                    }
                    else {
                        e_step = (x >= xm ? ax - x : bx - x)
                        d_step = cgold * e_step
                    }
                }
                else {
                    e_step = (x >= xm ? ax - x : bx - x)
                    d_step = cgold * e_step
                }

                u = (abs(d_step) >= tol1 ? x + d_step : (d_step >= 0.0 ? x + tol1 : x - tol1))
                sn = max2(0.0, s_i - u * dt)
                fu = -(((a - c0) * u - 0.5 * b * u * u) * dt + beta * pchip_eval_uniform(sn, inv_dx, dx, v_curr, d_sl, n_grid))
                if (fu < fx) {
                    if (u >= x) ax = x
                    else bx = x
                    v = w
                    fv = fw
                    w = x
                    fw = fx
                    x = u
                    fx = fu
                }
                else {
                    if (u < x) ax = u
                    else bx = u
                    if (fu < fw | w == x) {
                        v = w
                        fv = fw
                        w = u
                        fw = fu
                    }
                    else if (fu < fv | v == x | v == w) {
                        v = u
                        fv = fu
                    }
                }
            }

            best_x = x
            best_f = -fx
            fa = beta * pchip_eval_uniform(s_i, inv_dx, dx, v_curr, d_sl, n_grid)
            if (fa > best_f) {
                best_x = 0.0
                best_f = fa
            }
            sn = max2(0.0, s_i - q_max * dt)
            fb = ((a - c0) * q_max - 0.5 * b * q_max * q_max) * dt + beta * pchip_eval_uniform(sn, inv_dx, dx, v_curr, d_sl, n_grid)
            if (fb > best_f) {
                best_x = q_max
                best_f = fb
            }
            v_next[i] = best_f
            pol_hist[t, i] = best_x
        }
        v_curr = v_next
    }

    s = s0
    pv = 0.0
    for (t = 1; t <= periods; t++) {
        v_next = pol_hist[t, .]'
        d_sl = pchip_slopes_uniform(v_next, inv_dx, n_grid)
        q = clamp_s(pchip_eval_uniform(s, inv_dx, dx, v_next, d_sl, n_grid), 0.0, s / dt)
        pv = pv + exp(-r * (t - 1) * dt) * ((a - c0) * q - 0.5 * b * q * q) * dt
        s = max2(0.0, s - q * dt)
    }
    return(pv)
}

/* ---- 3. Banded LU & Pindyck (1978) 4D Hermite-Simpson BVP ---- */

real colvector solve_banded_lu(real scalar n, real scalar kl, real scalar ku, real matrix band, real colvector rhs)
{
    real scalar stride, i, j, k, rows_avail, piv_rel, best_sc, val, sc, piv_abs
    real scalar piv_val, cols_avail, inv_piv, bk, mult, new_row, j_start, j_end, sum_v, c, r
    real colvector row_scale, b_vec, row_scales_win, out, tmp_row
    real matrix u_upper, win

    stride = kl + ku + 1
    row_scale = rowmax(abs(band))
    b_vec = rhs
    u_upper = J(n, stride, 0.0)
    win = J(kl + 1, stride, 0.0)

    c = min2(kl + 1, n)
    for (i = 1; i <= c; i++) {
        j_end = min2(i + ku, n)
        for (j = 1; j <= j_end; j++) {
            if (j + kl >= i) {
                win[i, j] = band[i, j + kl - i + 1]
            }
        }
    }
    row_scales_win = row_scale[1..c]

    for (k = 1; k <= n; k++) {
        rows_avail = min2(kl + 1, n - k + 1)
        piv_rel = 1
        best_sc = -1.0
        for (r = 1; r <= rows_avail; r++) {
            val = abs(win[r, 1])
            sc = (row_scales_win[r] > 0.0 ? val / row_scales_win[r] : val)
            if (sc > best_sc) {
                best_sc = sc
                piv_rel = r
            }
        }
        piv_abs = abs(win[piv_rel, 1])
        if (missing(piv_abs) | piv_abs <= 1e-15 * max2(1.0, row_scales_win[piv_rel])) {
            return(J(n, 1, .))
        }
        if (piv_rel != 1) {
            tmp_row = win[1, .]
            win[1, .] = win[piv_rel, .]
            win[piv_rel, .] = tmp_row
            val = b_vec[k]
            b_vec[k] = b_vec[k + piv_rel - 1]
            b_vec[k + piv_rel - 1] = val
            val = row_scales_win[1]
            row_scales_win[1] = row_scales_win[piv_rel]
            row_scales_win[piv_rel] = val
        }

        piv_val = win[1, 1]
        cols_avail = min2(stride, n - k + 1)
        u_upper[k, 1..cols_avail] = win[1, 1..cols_avail]

        if (rows_avail > 1) {
            inv_piv = 1.0 / piv_val
            bk = b_vec[k]
            for (r = 2; r <= rows_avail; r++) {
                mult = win[r, 1] * inv_piv
                if (mult != 0.0) {
                    if (cols_avail >= 2) {
                        win[r, 2..cols_avail] = win[r, 2..cols_avail] :- mult :* win[1, 2..cols_avail]
                    }
                    b_vec[k + r - 1] = b_vec[k + r - 1] - mult * bk
                }
            }
        }

        if (k < n) {
            for (r = 1; r <= rows_avail - 1; r++) {
                win[r, 1..(stride - 1)] = win[r + 1, 2..stride]
                win[r, stride] = 0.0
                row_scales_win[r] = row_scales_win[r + 1]
            }
            new_row = k + kl + 1
            if (new_row <= n) {
                win[kl + 1, .] = J(1, stride, 0.0)
                j_start = k + 1
                j_end = min2(new_row + ku, n)
                for (j = j_start; j <= j_end; j++) {
                    win[kl + 1, j - j_start + 1] = band[new_row, j + kl - new_row + 1]
                }
                row_scales_win[kl + 1] = row_scale[new_row]
            }
        }
    }

    out = J(n, 1, 0.0)
    for (k = n; k >= 1; k--) {
        cols_avail = min2(stride, n - k + 1)
        sum_v = b_vec[k]
        if (cols_avail >= 2) {
            sum_v = sum_v - (u_upper[k, 2..cols_avail] * out[(k + 1)..(k + cols_avail - 1)])
        }
        out[k] = sum_v / u_upper[k, 1]
    }
    return(out)
}

real scalar pindyck_c1(real scalar rs)
{
    real scalar base
    base = max2(1e-8, max2(0.0, rs) + 0.5)
    return(5.0 + 120.0 / base)
}

real scalar pindyck_dc1(real scalar rs)
{
    real scalar base
    base = max2(1e-8, max2(0.0, rs) + 0.5)
    return(-120.0 / (base * base))
}

real scalar pindyck_opt_q(real scalar rs, real scalar l1)
{
    if (rs <= 1e-10) return(0.0)
    return(max2(0.0, (100.0 - (pindyck_c1(rs) + l1)) / 2.0))
}

real scalar pindyck_opt_w(real scalar xc, real scalar mu)
{
    real scalar coeff, p1, p2, w, wp1, wp2, f, fp, wn, it
    if (mu <= 0.0) return(0.0)
    coeff = mu * 3.5 * 0.6 * exp(-0.035 * xc)
    if (coeff <= 0.0 | missing(coeff)) return(0.0)
    p1 = 0.4
    p2 = 1.4
    w = max2(1e-12, min2((coeff / 8.0) ^ (1.0 / p1), (coeff / 0.5) ^ (1.0 / p2)))
    for (it = 1; it <= 32; it++) {
        wp1 = w ^ p1
        wp2 = w * wp1
        f = 8.0 * wp1 + 0.5 * wp2 - coeff
        if (abs(f) <= 1e-14 * (1.0 + coeff)) break
        fp = (8.0 * p1 * wp1 + 0.5 * p2 * wp2) / w
        wn = max2(0.1 * w, w - f / fp)
        if (abs(wn - w) <= 1e-14 * (1.0 + w)) {
            w = wn
            break
        }
        w = wn
    }
    return(w)
}

real scalar pindyck_disc_rate(real scalar w, real scalar xc)
{
    if (w <= 0.0) return(0.0)
    return(3.5 * (w ^ 0.6) * exp(-0.035 * xc))
}

real rowvector pindyck_rhs(real rowvector z)
{
    real scalar rs, xc, l1, l2, q, mu, w, f
    rs = max2(1e-7, z[1])
    xc = max2(0.0, z[2])
    l1 = z[3]
    l2 = z[4]
    q = pindyck_opt_q(rs, l1)
    mu = l1 + l2
    w = pindyck_opt_w(xc, mu)
    f = pindyck_disc_rate(w, xc)
    return((f - q, f, 0.05 * l1 + pindyck_dc1(rs) * q, 0.05 * l2 + 0.035 * mu * f))
}

real matrix pindyck_rhs_jac(real rowvector z)
{
    real matrix jac
    real rowvector zp, zm
    real scalar col, h
    jac = J(4, 4, 0.0)
    for (col = 1; col <= 4; col++) {
        h = 1e-6 * (1.0 + abs(z[col]))
        zp = z
        zm = z
        zp[col] = z[col] + h
        zm[col] = z[col] - h
        jac[., col] = ((pindyck_rhs(zp) :- pindyck_rhs(zm)) :* (0.5 / h))'
    }
    return(jac)
}

real scalar pindyck_flow(real rowvector z)
{
    real scalar rs, xc, q, w
    rs = max2(1e-7, z[1])
    xc = max2(0.0, z[2])
    q = pindyck_opt_q(rs, z[3])
    w = pindyck_opt_w(xc, z[3] + z[4])
    return((100.0 * q - q * q) - pindyck_c1(rs) * q - (8.0 * w + 0.25 * w * w))
}

real colvector pindyck_build_grid(real scalar h_tot, real scalar ns)
{
    real colvector s, times
    s = (0::ns) :/ ns
    times = h_tot :* (0.2 :* s :+ 0.4 :* (1.0 :- cos(pi() :* s)))
    times[1] = 0.0
    times[ns + 1] = h_tot
    return(times)
}

real colvector pindyck_fbs_seed(real colvector times)
{
    real scalar m, ns, h_tot, margin, omega, prev_diff, iter, k, h, rk, xk
    real scalar l10, l11, l1m, mu0, mu1, mum, k1r, k1x, k2r, k2x, k3r, k3x, k4r, k4x
    real scalar erh, phi_r, src1, f_avg, a_bar, eah, phi_a, l1_avg, d1, d2, mrd
    real scalar rs, xs, qv, fv
    real colvector r_p, x_p, frac, l1_p, l2_p, l1_b, l2_b, q_p, w_p

    m = rows(times)
    ns = m - 1
    h_tot = times[m]
    margin = max2(1.0, 100.0 - pindyck_c1(8.0))
    r_p = J(m, 1, 8.0)
    x_p = J(m, 1, 0.0)
    frac = 1.0 :- times :/ max2(1e-12, h_tot)
    l1_p = 0.5 * margin :* frac
    l2_p = -0.25 * margin :* frac
    l1_b = J(m, 1, 0.0)
    l2_b = J(m, 1, 0.0)
    q_p = J(m, 1, 0.0)
    w_p = J(m, 1, 0.0)
    omega = 0.25
    prev_diff = 1e300

    for (iter = 1; iter <= 800; iter++) {
        r_p[1] = 8.0
        x_p[1] = 0.0
        for (k = 1; k <= ns; k++) {
            h = times[k + 1] - times[k]
            rk = r_p[k]
            xk = x_p[k]
            l10 = l1_p[k]
            l11 = l1_p[k + 1]
            l1m = 0.5 * (l10 + l11)
            mu0 = l10 + l2_p[k]
            mu1 = l11 + l2_p[k + 1]
            mum = 0.5 * (mu0 + mu1)

            rs = max2(1e-7, rk); xs = max2(0.0, xk)
            qv = pindyck_opt_q(rs, l10); fv = pindyck_disc_rate(pindyck_opt_w(xs, mu0), xs)
            k1r = fv - qv; k1x = fv

            rs = max2(1e-7, rk + 0.5 * h * k1r); xs = max2(0.0, xk + 0.5 * h * k1x)
            qv = pindyck_opt_q(rs, l1m); fv = pindyck_disc_rate(pindyck_opt_w(xs, mum), xs)
            k2r = fv - qv; k2x = fv

            rs = max2(1e-7, rk + 0.5 * h * k2r); xs = max2(0.0, xk + 0.5 * h * k2x)
            qv = pindyck_opt_q(rs, l1m); fv = pindyck_disc_rate(pindyck_opt_w(xs, mum), xs)
            k3r = fv - qv; k3x = fv

            rs = max2(1e-7, rk + h * k3r); xs = max2(0.0, xk + h * k3x)
            qv = pindyck_opt_q(rs, l11); fv = pindyck_disc_rate(pindyck_opt_w(xs, mu1), xs)
            k4r = fv - qv; k4x = fv

            r_p[k + 1] = max2(1e-6, rk + (h / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r))
            x_p[k + 1] = max2(0.0, xk + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x))
        }

        for (k = 1; k <= m; k++) {
            q_p[k] = pindyck_opt_q(r_p[k], l1_p[k])
            w_p[k] = pindyck_opt_w(x_p[k], l1_p[k] + l2_p[k])
        }
        l1_b[m] = 0.0
        l2_b[m] = 0.0
        for (k = ns; k >= 1; k--) {
            h = times[k + 1] - times[k]
            erh = exp(-0.05 * h)
            phi_r = (1.0 - erh) / 0.05
            src1 = -0.5 * (pindyck_dc1(r_p[k + 1]) * q_p[k + 1] + pindyck_dc1(r_p[k]) * q_p[k])
            l1_b[k] = erh * l1_b[k + 1] + phi_r * src1
            f_avg = 0.5 * (pindyck_disc_rate(w_p[k], x_p[k]) + pindyck_disc_rate(w_p[k + 1], x_p[k + 1]))
            a_bar = 0.05 + 0.035 * f_avg
            eah = exp(-a_bar * h)
            phi_a = (a_bar > 1e-12 ? (1.0 - eah) / a_bar : h)
            l1_avg = 0.5 * (l1_b[k] + l1_b[k + 1])
            l2_b[k] = eah * l2_b[k + 1] - phi_a * 0.035 * f_avg * l1_avg
        }

        d1 = max(abs(l1_b :- l1_p) :/ (1.0 :+ abs(l1_p)))
        d2 = max(abs(l2_b :- l2_p) :/ (1.0 :+ abs(l2_p)))
        mrd = max2(d1, d2)
        if (mrd > 1.02 * prev_diff) {
            omega = max2(0.02, omega * 0.65)
        }
        else if (mrd < 0.95 * prev_diff) {
            omega = min2(0.45, omega * 1.05)
        }
        prev_diff = mrd
        l1_p = (1.0 - omega) :* l1_p :+ omega :* l1_b
        l2_p = (1.0 - omega) :* l2_p :+ omega :* l2_b
        if (mrd < 1e-8) break
    }
    return(vec((r_p, x_p, l1_p, l2_p)'))
}

real colvector pindyck_eval_res(real colvector u, real colvector times)
{
    real scalar ns, n_vars, k, h, b0, b1, rb
    real matrix Z, F
    real rowvector zm, fm
    real colvector res

    ns = rows(times) - 1
    n_vars = 4 * (ns + 1)
    Z = rowshape(u, ns + 1)
    if (hasmissing(Z) | any(Z[., 1] :<= 1e-7)) {
        return(J(0, 1, 0.0))
    }
    F = J(ns + 1, 4, 0.0)
    for (k = 1; k <= ns + 1; k++) {
        F[k, .] = pindyck_rhs(Z[k, .])
    }
    res = J(n_vars, 1, 0.0)
    res[1] = Z[1, 1] - 8.0
    res[2] = Z[1, 2] - 0.0
    for (k = 1; k <= ns; k++) {
        h = times[k + 1] - times[k]
        zm = 0.5 :* (Z[k, .] :+ Z[k + 1, .]) :+ (0.125 * h) :* (F[k, .] :- F[k + 1, .])
        fm = pindyck_rhs(zm)
        rb = 2 + 4 * (k - 1)
        res[(rb + 1)..(rb + 4)] = (Z[k + 1, .] :- Z[k, .] :- (h / 6.0) :* (F[k, .] :+ 4.0 :* fm :+ F[k + 1, .]))'
    }
    res[n_vars - 1] = Z[ns + 1, 3]
    res[n_vars] = Z[ns + 1, 4]
    return(res)
}

real matrix pindyck_eval_jac_band(real colvector u, real colvector times)
{
    real scalar ns, n_vars, kl, stride, k, h, rb, cb0, cb1, rr, cc
    real matrix Z, F, band, eye4, jk, jk1, jm, a_blk, b_blk
    real rowvector zm

    ns = rows(times) - 1
    n_vars = 4 * (ns + 1)
    kl = 5
    stride = 11
    Z = rowshape(u, ns + 1)
    F = J(ns + 1, 4, 0.0)
    for (k = 1; k <= ns + 1; k++) {
        F[k, .] = pindyck_rhs(Z[k, .])
    }
    band = J(n_vars, stride, 0.0)
    eye4 = I(4)

    band[1, kl + 1] = 1.0
    band[2, kl + 1] = 1.0

    jk = pindyck_rhs_jac(Z[1, .])
    for (k = 1; k <= ns; k++) {
        h = times[k + 1] - times[k]
        jk1 = pindyck_rhs_jac(Z[k + 1, .])
        zm = 0.5 :* (Z[k, .] :+ Z[k + 1, .]) :+ (0.125 * h) :* (F[k, .] :- F[k + 1, .])
        jm = pindyck_rhs_jac(zm)
        a_blk = -eye4 :- (h / 6.0) :* jk :- ((2.0 / 3.0) * h) :* (0.5 :* jm :+ (0.125 * h) :* (jm * jk))
        b_blk = eye4 :- (h / 6.0) :* jk1 :- ((2.0 / 3.0) * h) :* (0.5 :* jm :- (0.125 * h) :* (jm * jk1))
        rb = 2 + 4 * (k - 1)
        cb0 = 4 * (k - 1)
        cb1 = cb0 + 4
        for (rr = 1; rr <= 4; rr++) {
            for (cc = 1; cc <= 4; cc++) {
                band[rb + rr, (cb0 + cc) + kl - (rb + rr) + 1] = a_blk[rr, cc]
                band[rb + rr, (cb1 + cc) + kl - (rb + rr) + 1] = b_blk[rr, cc]
            }
        }
        jk = jk1
    }
    band[n_vars - 1, kl + 1] = 1.0
    band[n_vars, kl + 1] = 1.0
    return(band)
}

real colvector pindyck_newton_hs(
    real colvector u_init, real colvector times, real scalar tol_here, real scalar max_iter, real scalar out_rn
)
{
    real colvector u, res, du, u_cand, rc
    real matrix band
    real scalar n_vars, rn, iter, merit0, step, accepted, ls, m1, rcn

    u = u_init
    res = pindyck_eval_res(u, times)
    if (rows(res) == 0) {
        out_rn = .
        return(J(0, 1, 0.0))
    }
    n_vars = rows(u)
    rn = max(abs(res))
    if (rn <= tol_here) {
        out_rn = rn
        return(u)
    }

    for (iter = 1; iter <= max_iter; iter++) {
        band = pindyck_eval_jac_band(u, times)
        du = solve_banded_lu(n_vars, 5, 5, band, -res)
        if (hasmissing(du)) {
            out_rn = .
            return(J(0, 1, 0.0))
        }
        merit0 = 0.5 * (res' * res)
        step = 1.0
        accepted = 0
        for (ls = 1; ls <= 30; ls++) {
            u_cand = u :+ step :* du
            rc = pindyck_eval_res(u_cand, times)
            if (rows(rc) > 0 & !hasmissing(rc)) {
                m1 = 0.5 * (rc' * rc)
                rcn = max(abs(rc))
                if (m1 <= (1.0 - 1e-4 * step) * merit0 | rcn < rn) {
                    u = u_cand
                    res = rc
                    rn = rcn
                    accepted = 1
                    break
                }
            }
            step = 0.5 * step
        }
        if (!accepted) {
            out_rn = rn
            return(J(0, 1, 0.0))
        }
        if (rn <= tol_here | (step * max(abs(du)) <= tol_here & rn <= 100.0 * tol_here)) {
            out_rn = rn
            return(u)
        }
    }
    out_rn = rn
    return(J(0, 1, 0.0))
}

real colvector pindyck_resample(real colvector u_old, real scalar n_old, real scalar n_new)
{
    real matrix z_old, z_new
    real scalar k, pos, i, frac, c
    if (n_old == n_new) return(u_old)
    z_old = rowshape(u_old, n_old + 1)
    z_new = J(n_new + 1, 4, 0.0)
    for (k = 0; k <= n_new; k++) {
        pos = (k / n_new) * n_old
        i = min2(floor(pos) + 1, n_old)
        frac = clamp_s(pos - (i - 1), 0.0, 1.0)
        for (c = 1; c <= 4; c++) {
            z_new[k + 1, c] = (1.0 - frac) * z_old[i, c] + frac * z_old[i + 1, c]
        }
    }
    return(vec(z_new'))
}

struct PindyckOut scalar solve_pindyck_bvp()
{
    struct PindyckOut scalar out
    real scalar horizon, n_steps, tol, max_iter, r, h_cap, cur_h, cur_steps, rn
    real scalar growth, next_h, is_final, next_steps, rn_try, k, t0, t1, h, tm, pv
    real scalar min_p, min_idx
    real colvector cur_times, next_times, u, u_guess, u_try, prices, idx_vec, w_vec
    real matrix Z
    real rowvector f0, f1, zm

    horizon = 50.0
    n_steps = 500
    tol = 1e-10
    max_iter = 100
    r = 0.05

    h_cap = clamp_s(1.0 / r, 8.0, 20.0)
    cur_h = min2(horizon, h_cap)
    cur_steps = (cur_h < horizon ? clamp_s(ceil(n_steps * cur_h / horizon), 120, n_steps) : n_steps)
    cur_times = pindyck_build_grid(cur_h, cur_steps)
    rn = .
    u = pindyck_newton_hs(pindyck_fbs_seed(cur_times), cur_times, (cur_h < horizon ? max2(tol, 1e-9) : tol), max_iter, rn)

    growth = 1.6
    while (cur_h < horizon - 1e-12) {
        next_h = min2(horizon, cur_h * growth)
        is_final = (abs(next_h - horizon) <= 1e-12)
        next_steps = (is_final ? n_steps : clamp_s(ceil(n_steps * next_h / horizon), 160, n_steps))
        next_times = pindyck_build_grid(next_h, next_steps)
        u_guess = pindyck_resample(u, cur_steps, next_steps)
        rn_try = .
        u_try = pindyck_newton_hs(u_guess, next_times, (is_final ? tol : max2(tol, 1e-9)), max_iter, rn_try)
        if (rows(u_try) > 0) {
            u = u_try
            rn = rn_try
            cur_h = next_h
            cur_steps = next_steps
            cur_times = next_times
            growth = min2(2.0, growth * 1.15)
        }
        else {
            growth = 1.0 + 0.5 * (growth - 1.0)
            if (growth < 1.02) {
                errprintf("Pindyck BVP horizon continuation stalled\n")
                exit(error(498))
            }
        }
    }

    Z = rowshape(u, n_steps + 1)
    prices = J(n_steps + 1, 1, 0.0)
    for (k = 1; k <= n_steps + 1; k++) {
        prices[k] = 100.0 - 2.0 * pindyck_opt_q(max2(0.0, Z[k, 1]), Z[k, 3])
    }
    pv = 0.0
    for (k = 1; k <= n_steps; k++) {
        t0 = cur_times[k]
        t1 = cur_times[k + 1]
        h = t1 - t0
        tm = 0.5 * (t0 + t1)
        f0 = pindyck_rhs(Z[k, .])
        f1 = pindyck_rhs(Z[k + 1, .])
        zm = 0.5 :* (Z[k, .] :+ Z[k + 1, .]) :+ (0.125 * h) :* (f0 :- f1)
        pv = pv + (h / 6.0) * (
            exp(-r * t0) * pindyck_flow(Z[k, .])
            + 4.0 * exp(-r * tm) * pindyck_flow(zm)
            + exp(-r * t1) * pindyck_flow(Z[k + 1, .])
        )
    }
    idx_vec = .
    w_vec = .
    minindex(prices, 1, idx_vec, w_vec)
    min_idx = idx_vec[1]
    min_p = prices[min_idx]

    out.initial_price = prices[1]
    out.min_price = min_p
    out.price_min_time = cur_times[min_idx]
    out.terminal_price = prices[n_steps + 1]
    out.is_u_shaped_price = (min_idx > 1 & min_idx < n_steps + 1
        & min_p < prices[1] - 1e-6 * (1.0 + abs(prices[1]))
        & min_p < prices[n_steps + 1] - 1e-6 * (1.0 + abs(prices[n_steps + 1])))
    out.cumulative_discoveries = max2(0.0, Z[n_steps + 1, 2])
    out.present_value = pv
    out.bvp_residual_norm = rn
    return(out)
}

/* ---- 4. Dixit-Pindyck (1994) Exact Analytical Real Options ---- */

real rowvector fundamental_quadratic_roots(real scalar rho, real scalar delta, real scalar sigma)
{
    real scalar sig2, b_q, disc, b1, b2, r1, r2
    sig2 = sigma * sigma
    b_q = 0.5 - (rho - delta) / sig2
    disc = sqrt(b_q * b_q + 2.0 * rho / sig2)
    if (b_q >= 0.0) {
        b1 = b_q + disc
        b2 = -2.0 * rho / (sig2 * b1)
    }
    else {
        b2 = b_q - disc
        b1 = -2.0 * rho / (sig2 * b2)
    }
    r1 = abs(0.5 * sig2 * b1 * (b1 - 1.0) + (rho - delta) * b1 - rho)
    r2 = abs(0.5 * sig2 * b2 * (b2 - 1.0) + (rho - delta) * b2 - rho)
    return((b1, b2, r1, r2))
}

real rowvector solve_entry_given_b2(
    real scalar rho, real scalar delta, real scalar c, real scalar inv,
    real scalar b1, real scalar b2, real scalar coeff_b2, real scalar lower_p
)
{
    real scalar p_no_ab, c1, c2, rhs, p_min, lo, hi, p, a1
    real scalar xa, xb, xc, fa, fb, fc, d, e, iter, tol1, xm, s, p_b, q_b, q1, r_b
    real scalar p_adj, q_adj, min1, min2, fv, fpv

    p_no_ab = (b1 / (b1 - 1.0)) * delta * (inv + c / rho)
    if (coeff_b2 <= 0.0) {
        return((p_no_ab, (p_no_ab ^ (1.0 - b1)) / (b1 * delta)))
    }
    c1 = (1.0 - b2 / b1) * coeff_b2
    c2 = (1.0 - 1.0 / b1) / delta
    rhs = inv + c / rho
    p_min = ((c1 * (-b2)) / c2) ^ (1.0 / (1.0 - b2))
    lo = max2(p_min, lower_p * (1.0 + 1e-12))
    hi = p_no_ab
    while ((c1 * (hi ^ b2) + c2 * hi - rhs) < 0.0) {
        hi = 2.0 * hi
    }
    fa = c1 * (lo ^ b2) + c2 * lo - rhs
    if (fa >= 0.0) {
        p = lo
    }
    else {
        xa = lo
        xb = hi
        fb = c1 * (xb ^ b2) + c2 * xb - rhs
        xc = xa
        fc = fa
        d = xb - xa
        e = d
        for (iter = 1; iter <= 128; iter++) {
            if ((fb > 0.0 & fc > 0.0) | (fb < 0.0 & fc < 0.0)) {
                xc = xa
                fc = fa
                d = xb - xa
                e = d
            }
            if (abs(fc) < abs(fb)) {
                xa = xb; xb = xc; xc = xa
                fa = fb; fb = fc; fc = fa
            }
            tol1 = 2.0 * 2.220446049250313e-16 * abs(xb) + 0.5 * 1e-14
            xm = 0.5 * (xc - xb)
            if (abs(xm) <= tol1 | fb == 0.0) break
            if (abs(e) >= tol1 & abs(fa) > abs(fb)) {
                s = fb / fa
                if (abs(xa - xc) == 0.0) {
                    p_b = 2.0 * xm * s
                    q_b = 1.0 - s
                }
                else {
                    q1 = fa / fc
                    r_b = fb / fc
                    p_b = s * (2.0 * xm * q1 * (q1 - r_b) - (xb - xa) * (r_b - 1.0))
                    q_b = (q1 - 1.0) * (r_b - 1.0) * (s - 1.0)
                }
                if (p_b > 0.0) {
                    p_adj = p_b; q_adj = -q_b
                }
                else {
                    p_adj = -p_b; q_adj = q_b
                }
                min1 = 3.0 * xm * q_adj - abs(tol1 * q_adj)
                min2 = abs(e * q_adj)
                if (2.0 * p_adj < min2(min1, min2)) {
                    e = d
                    d = p_adj / q_adj
                }
                else {
                    d = xm; e = d
                }
            }
            else {
                d = xm; e = d
            }
            xa = xb
            fa = fb
            if (abs(d) > tol1) xb = xb + d
            else xb = xb + (xm >= 0.0 ? tol1 : -tol1)
            fb = c1 * (xb ^ b2) + c2 * xb - rhs
        }
        p = xb
        for (iter = 1; iter <= 4; iter++) {
            fv = c1 * (p ^ b2) + c2 * p - rhs
            fpv = c1 * b2 * (p ^ (b2 - 1.0)) + c2
            if (abs(fv) <= 1e-15 * (1.0 + rhs) | abs(fpv) <= 1e-15) break
            p = clamp_s(p - fv / fpv, lo, hi)
        }
    }
    a1 = ((p ^ (1.0 - b1)) / b1) * (b2 * coeff_b2 * (p ^ (b2 - 1.0)) + 1.0 / delta)
    return((p, a1))
}

real colvector dixit1989_sys(
    real colvector u, real scalar rho, real scalar delta, real scalar b1, real scalar b2,
    real scalar c_eff, real scalar i_eff, real scalar e_eff
)
{
    real scalar uh, ul, ph, pl, z, denom, x1, x2, g1, g2
    uh = u[1]
    ul = u[2]
    ph = exp(uh)
    pl = exp(ul)
    z = exp(ul - uh)
    denom = 1.0 - (z ^ (b1 - b2))
    if (abs(denom) < 1e-15) return((., .)')
    x1 = ph * (1.0 - (z ^ (1.0 - b2))) / (delta * b1 * denom)
    x2 = -pl * (1.0 - (z ^ (b1 - 1.0))) / (delta * b2 * denom)
    g1 = -x1 + x2 * (z ^ (-b2)) + ph / delta - c_eff / rho - i_eff
    g2 = -x1 * (z ^ b1) + x2 + pl / delta - c_eff / rho + e_eff
    return((g1 \ g2))
}

real rowvector solve_dixit1989_core(
    real scalar rho, real scalar delta, real scalar b1, real scalar b2,
    real scalar c_eff, real scalar i_eff, real scalar e_eff
)
{
    real scalar ph0, pl0, iter, rn, ls, step, accepted, uh, ul, ph, pl, z, denom, x1, x2, b12
    real colvector u, f, f_p, f_m, du, u_cand, f_cand, dv
    real matrix jac

    b12 = b1 - b2
    ph0 = (b1 / (b1 - 1.0)) * delta * (i_eff + c_eff / rho)
    pl0 = min2(0.8 * ph0, (b2 / (b2 - 1.0)) * delta * (c_eff / rho - e_eff))
    u = (ln(ph0) \ ln(max2(1e-12, pl0)))

    for (iter = 1; iter <= 64; iter++) {
        f = dixit1989_sys(u, rho, delta, b1, b2, c_eff, i_eff, e_eff)
        rn = max(abs(f))
        if (rn <= 1e-14) break
        jac = J(2, 2, 0.0)
        for (ls = 1; ls <= 2; ls++) {
            dv = J(2, 1, 0.0)
            dv[ls] = 1e-7
            f_p = dixit1989_sys(u :+ dv, rho, delta, b1, b2, c_eff, i_eff, e_eff)
            f_m = dixit1989_sys(u :- dv, rho, delta, b1, b2, c_eff, i_eff, e_eff)
            jac[., ls] = (f_p :- f_m) :/ 2e-7
        }
        du = lusolve(jac, -f)
        step = 1.0
        accepted = 0
        for (ls = 1; ls <= 25; ls++) {
            u_cand = u :+ step :* du
            if (u_cand[1] > u_cand[2] + 1e-12) {
                f_cand = dixit1989_sys(u_cand, rho, delta, b1, b2, c_eff, i_eff, e_eff)
                if (!hasmissing(f_cand) & (f_cand' * f_cand < f' * f | max(abs(f_cand)) < rn)) {
                    u = u_cand
                    accepted = 1
                    break
                }
            }
            step = 0.5 * step
        }
        if (!accepted) break
    }
    uh = u[1]
    ul = u[2]
    ph = exp(uh)
    pl = exp(ul)
    z = exp(ul - uh)
    denom = 1.0 - (z ^ b12)
    x1 = ph * (1.0 - (z ^ (1.0 - b2))) / (delta * b1 * denom)
    x2 = -pl * (1.0 - (z ^ (b1 - 1.0))) / (delta * b2 * denom)
    return((pl, ph, x1, x2))
}

struct RealOptionsOut scalar solve_real_options_suite()
{
    struct RealOptionsOut scalar out
    real scalar rho, delta, sigma, c, inv, exit_c, maint, e_m, r_c, e_a
    real scalar b1, b2, r1, r2, marsh, mult, entry_p, sig2, db1_dsig, dp_dsig
    real scalar perm_exit, b2_perm, perm_entry, a1_perm, perm_res
    real scalar rev_exit, rev_entry, x1, x2, a1_rev, b2_rev, rev_res
    real scalar c_diff, p_m, p_r, y1, y_delta, ratio, p_a, d1, d2, cb2, p_i, ca1, hyst_res
    real rowvector roots, ee, rev, hyst

    rho = 0.08; delta = 0.04; sigma = 0.25
    c = 10.0; inv = 100.0; exit_c = 10.0
    maint = 2.0; e_m = 5.0; r_c = 20.0; e_a = 5.0

    roots = fundamental_quadratic_roots(rho, delta, sigma)
    b1 = roots[1]; b2 = roots[2]; r1 = roots[3]; r2 = roots[4]
    marsh = delta * (inv + c / rho)
    mult = b1 / (b1 - 1.0)
    entry_p = mult * marsh
    sig2 = sigma * sigma
    db1_dsig = -(sigma * b1 * (b1 - 1.0)) / (sig2 * (b1 - 0.5) + (rho - delta))
    dp_dsig = -(entry_p / (b1 * (b1 - 1.0))) * db1_dsig

    perm_exit = (b2 / (b2 - 1.0)) * delta * (c / rho - exit_c)
    b2_perm = -(perm_exit ^ (1.0 - b2)) / (b2 * delta)
    ee = solve_entry_given_b2(rho, delta, c, inv, b1, b2, b2_perm, perm_exit)
    perm_entry = ee[1]; a1_perm = ee[2]
    perm_res = max((
        abs(b2_perm * (perm_exit ^ b2) + perm_exit / delta - c / rho + exit_c),
        abs(b2 * b2_perm * (perm_exit ^ (b2 - 1.0)) + 1.0 / delta),
        abs(-a1_perm * (perm_entry ^ b1) + b2_perm * (perm_entry ^ b2) + perm_entry / delta - c / rho - inv),
        abs(-b1 * a1_perm * (perm_entry ^ (b1 - 1.0)) + b2 * b2_perm * (perm_entry ^ (b2 - 1.0)) + 1.0 / delta)
    ))

    rev = solve_dixit1989_core(rho, delta, b1, b2, c, inv, exit_c)
    rev_exit = rev[1]; rev_entry = rev[2]; x1 = rev[3]; x2 = rev[4]
    a1_rev = x1 * (rev_entry ^ (-b1))
    b2_rev = x2 * (rev_exit ^ (-b2))
    rev_res = max((
        abs(-a1_rev * (rev_entry ^ b1) + b2_rev * (rev_entry ^ b2) + rev_entry / delta - c / rho - inv),
        abs(-b1 * a1_rev * (rev_entry ^ (b1 - 1.0)) + b2 * b2_rev * (rev_entry ^ (b2 - 1.0)) + 1.0 / delta),
        abs(-a1_rev * (rev_exit ^ b1) + b2_rev * (rev_exit ^ b2) + rev_exit / delta - c / rho + exit_c),
        abs(-b1 * a1_rev * (rev_exit ^ (b1 - 1.0)) + b2 * b2_rev * (rev_exit ^ (b2 - 1.0)) + 1.0 / delta)
    ))

    c_diff = c - maint
    hyst = solve_dixit1989_core(rho, delta, b1, b2, c_diff, r_c, e_m)
    p_m = hyst[1]; p_r = hyst[2]; y1 = hyst[3]; y_delta = hyst[4]
    ratio = (maint / rho - e_a) / (y1 * (1.0 - b1 / b2))
    p_a = p_r * (ratio ^ (1.0 / b1))
    d1 = y1 * (p_r ^ (-b1))
    d2 = -(b1 / b2) * d1 * (p_a ^ (b1 - b2))
    cb2 = d2 + y_delta * (p_m ^ (-b2))
    ee = solve_entry_given_b2(rho, delta, c, inv, b1, b2, cb2, p_m)
    p_i = ee[1]; ca1 = ee[2]
    hyst_res = max((
        abs(d1 * (p_a ^ b1) + d2 * (p_a ^ b2) - maint / rho + e_a),
        abs(b1 * d1 * (p_a ^ (b1 - 1.0)) + b2 * d2 * (p_a ^ (b2 - 1.0))),
        abs((cb2 - d2) * (p_m ^ b2) - d1 * (p_m ^ b1) + p_m / delta - c_diff / rho + e_m),
        abs(b2 * (cb2 - d2) * (p_m ^ (b2 - 1.0)) - b1 * d1 * (p_m ^ (b1 - 1.0)) + 1.0 / delta),
        abs(d1 * (p_r ^ b1) - (cb2 - d2) * (p_r ^ b2) - p_r / delta + c_diff / rho + r_c),
        abs(b1 * d1 * (p_r ^ (b1 - 1.0)) - b2 * (cb2 - d2) * (p_r ^ (b2 - 1.0)) - 1.0 / delta),
        abs(-ca1 * (p_i ^ b1) + cb2 * (p_i ^ b2) + p_i / delta - c / rho - inv),
        abs(-b1 * ca1 * (p_i ^ (b1 - 1.0)) + b2 * cb2 * (p_i ^ (b2 - 1.0)) + 1.0 / delta)
    ))

    out.beta1 = b1
    out.beta2 = b2
    out.root1_residual = r1
    out.root2_residual = r2
    out.entry_trigger = entry_p
    out.marshallian_trigger = marsh
    out.option_multiplier = mult
    out.d_trigger_d_sigma = dp_dsig
    out.perm_entry_trigger = perm_entry
    out.perm_exit_trigger = perm_exit
    out.perm_residual_norm = perm_res
    out.dixit1989_entry_trigger = rev_entry
    out.dixit1989_exit_trigger = rev_exit
    out.dixit1989_residual_norm = rev_res
    out.hyst_abandon_trigger = p_a
    out.hyst_mothball_trigger = p_m
    out.hyst_reactivate_trigger = p_r
    out.hyst_invest_trigger = p_i
    out.hyst_residual_norm = hyst_res
    return(out)
}

/* ---- 5. Free-Boundary PDE Solvers (Steady-State Cheb + CN 200x1000) ---- */

real scalar ss_pde_smooth_pasting(
    real scalar x_star, real scalar rho, real scalar delta, real scalar sigma,
    real scalar c, real scalar lump_cost, real scalar far_field_x, string scalar mode,
    real scalar n_nodes, real scalar b1, real scalar b2, real matrix d1, real matrix d2, real colvector xi_nodes
)
{
    real scalar sig2, mu_x, x_lo, x_hi, length, s, i, v_hi, dv_hi
    real matrix mat
    real colvector rhs, x_nodes, v
    sig2 = sigma * sigma
    mu_x = rho - delta - 0.5 * sig2
    if (mode == "entry") {
        x_lo = far_field_x
        x_hi = x_star
    }
    else {
        x_lo = x_star
        x_hi = far_field_x
    }
    length = x_hi - x_lo
    s = 2.0 / length
    mat = J(n_nodes, n_nodes, 0.0)
    rhs = J(n_nodes, 1, 0.0)
    x_nodes = x_lo :+ 0.5 :* (1.0 :+ xi_nodes) :* length
    for (i = 2; i <= n_nodes - 1; i++) {
        mat[i, .] = 0.5 * sig2 * s * s :* d2[i, .] :+ mu_x * s :* d1[i, .]
        mat[i, i] = mat[i, i] - rho
        if (mode == "abandon") {
            rhs[i] = -(exp(x_nodes[i]) - c)
        }
    }
    if (mode == "entry") {
        mat[1, .] = s :* d1[1, .]
        mat[1, 1] = mat[1, 1] - b1
        mat[n_nodes, n_nodes] = 1.0
        rhs[n_nodes] = exp(x_star) / delta - c / rho - lump_cost
        v = lusolve(mat, rhs)
        return(s * (d1[n_nodes, .] * v) - exp(x_star) / delta)
    }
    mat[1, 1] = 1.0
    rhs[1] = -lump_cost
    v_hi = exp(x_hi) / delta - c / rho
    dv_hi = exp(x_hi) / delta
    mat[n_nodes, .] = s :* d1[n_nodes, .]
    mat[n_nodes, n_nodes] = mat[n_nodes, n_nodes] - b2
    rhs[n_nodes] = dv_hi - b2 * v_hi
    v = lusolve(mat, rhs)
    return(s * (d1[1, .] * v))
}

real rowvector solve_steady_state_pde_gbm(
    real scalar rho, real scalar delta, real scalar sigma, real scalar c,
    real scalar lump_cost, real scalar far_field_x, string scalar mode, real scalar n_nodes
)
{
    struct ChebBasis scalar cb
    real matrix d1, d2
    real rowvector roots
    real scalar b1, b2, x_marsh, xl, xh, sp_lo, sp_hi
    real scalar xa, xb, xc, fa, fb, fc, d, e, iter, tol1, xm, s, p_b, q_b, q1, r_b, p_adj, q_adj, min1, min2

    cb = chebyshev_lobatto_basis(-1.0, 1.0, n_nodes)
    d1 = cb.d_x
    d2 = d1 * d1
    roots = fundamental_quadratic_roots(rho, delta, sigma)
    b1 = roots[1]; b2 = roots[2]

    if (mode == "entry") {
        x_marsh = ln(delta * (lump_cost + c / rho))
        xl = max2(far_field_x + 0.1, x_marsh + 1e-4)
        xh = xl + 0.5
        sp_lo = ss_pde_smooth_pasting(xl, rho, delta, sigma, c, lump_cost, far_field_x, mode, n_nodes, b1, b2, d1, d2, cb.xi)
        while (sp_lo * ss_pde_smooth_pasting(xh, rho, delta, sigma, c, lump_cost, far_field_x, mode, n_nodes, b1, b2, d1, d2, cb.xi) > 0.0) {
            xh = xh + 1.0
        }
    }
    else {
        x_marsh = ln(delta * (c / rho - lump_cost))
        xh = min2(far_field_x - 0.1, x_marsh - 1e-4)
        xl = xh - 0.5
        sp_hi = ss_pde_smooth_pasting(xh, rho, delta, sigma, c, lump_cost, far_field_x, mode, n_nodes, b1, b2, d1, d2, cb.xi)
        while (ss_pde_smooth_pasting(xl, rho, delta, sigma, c, lump_cost, far_field_x, mode, n_nodes, b1, b2, d1, d2, cb.xi) * sp_hi > 0.0) {
            xl = xl - 1.0
        }
    }

    xa = xl; xb = xh
    fa = ss_pde_smooth_pasting(xa, rho, delta, sigma, c, lump_cost, far_field_x, mode, n_nodes, b1, b2, d1, d2, cb.xi)
    fb = ss_pde_smooth_pasting(xb, rho, delta, sigma, c, lump_cost, far_field_x, mode, n_nodes, b1, b2, d1, d2, cb.xi)
    xc = xa; fc = fa; d = xb - xa; e = d
    for (iter = 1; iter <= 128; iter++) {
        if ((fb > 0.0 & fc > 0.0) | (fb < 0.0 & fc < 0.0)) {
            xc = xa; fc = fa; d = xb - xa; e = d
        }
        if (abs(fc) < abs(fb)) {
            xa = xb; xb = xc; xc = xa
            fa = fb; fb = fc; fc = fa
        }
        tol1 = 2.0 * 2.220446049250313e-16 * abs(xb) + 0.5 * 1e-14
        xm = 0.5 * (xc - xb)
        if (abs(xm) <= tol1 | fb == 0.0) break
        if (abs(e) >= tol1 & abs(fa) > abs(fb)) {
            s = fb / fa
            if (abs(xa - xc) == 0.0) {
                p_b = 2.0 * xm * s; q_b = 1.0 - s
            }
            else {
                q1 = fa / fc; r_b = fb / fc
                p_b = s * (2.0 * xm * q1 * (q1 - r_b) - (xb - xa) * (r_b - 1.0))
                q_b = (q1 - 1.0) * (r_b - 1.0) * (s - 1.0)
            }
            if (p_b > 0.0) {
                p_adj = p_b; q_adj = -q_b
            }
            else {
                p_adj = -p_b; q_adj = q_b
            }
            min1 = 3.0 * xm * q_adj - abs(tol1 * q_adj)
            min2 = abs(e * q_adj)
            if (2.0 * p_adj < min2(min1, min2)) {
                e = d; d = p_adj / q_adj
            }
            else {
                d = xm; e = d
            }
        }
        else {
            d = xm; e = d
        }
        xa = xb; fa = fb
        if (abs(d) > tol1) xb = xb + d
        else xb = xb + (xm >= 0.0 ? tol1 : -tol1)
        fb = ss_pde_smooth_pasting(xb, rho, delta, sigma, c, lump_cost, far_field_x, mode, n_nodes, b1, b2, d1, d2, cb.xi)
    }
    return((exp(xb), abs(fb)))
}

real rowvector cn_run_phase(
    real colvector v_int_in, real colvector pay_int, real scalar m, real scalar n_steps,
    real scalar dt_step, real scalar theta, real scalar l_val, real scalar d_val, real scalar u_val,
    real scalar bc_left, real scalar bc_right, real scalar max_res_in, real colvector v_int_out
)
{
    real scalar ci, ce, a_lo, a_di, a_up, b_lo, b_di, b_up, bc_r_term, i, step, av, comp, max_res
    real colvector d_mod, m_fac, r_mod, rhs, v_int, v_new

    ci = theta * dt_step
    ce = (1.0 - theta) * dt_step
    a_lo = -ci * l_val
    a_di = 1.0 - ci * d_val
    a_up = -ci * u_val
    b_lo = ce * l_val
    b_di = 1.0 + ce * d_val
    b_up = ce * u_val

    d_mod = J(m, 1, 0.0)
    m_fac = J(m, 1, 0.0)
    d_mod[1] = a_di
    for (i = 2; i <= m; i++) {
        m_fac[i] = a_lo / d_mod[i - 1]
        d_mod[i] = a_di - m_fac[i] * a_up
    }

    bc_r_term = dt_step * u_val * bc_right
    r_mod = J(m, 1, 0.0)
    rhs = J(m, 1, 0.0)
    v_new = J(m, 1, 0.0)
    v_int = v_int_in

    for (step = 1; step <= n_steps; step++) {
        rhs[1] = b_di * v_int[1] + b_up * v_int[2] + dt_step * l_val * bc_left
        for (i = 2; i <= m - 1; i++) {
            rhs[i] = b_lo * v_int[i - 1] + b_di * v_int[i] + b_up * v_int[i + 1]
        }
        rhs[m] = b_lo * v_int[m - 1] + b_di * v_int[m] + bc_r_term

        r_mod[1] = rhs[1]
        for (i = 2; i <= m; i++) {
            r_mod[i] = rhs[i] - m_fac[i] * r_mod[i - 1]
        }

        v_new[m] = max2(pay_int[m], r_mod[m] / d_mod[m])
        for (i = m - 1; i >= 1; i--) {
            v_new[i] = max2(pay_int[i], (r_mod[i] - a_up * v_new[i + 1]) / d_mod[i])
        }
        v_int = v_new
    }

    max_res = max_res_in
    for (i = 1; i <= m; i++) {
        av = a_di * v_int[i]
        if (i > 1) av = av + a_lo * v_int[i - 1]
        if (i < m) av = av + a_up * v_int[i + 1]
        comp = abs(min2(av - rhs[i], v_int[i] - pay_int[i]))
        if (comp > max_res) max_res = comp
    }
    v_int_out = v_int
    return((max_res, 0.0))
}

real rowvector solve_cn_200x1000_entry_gbm(
    real scalar rho, real scalar delta, real scalar sigma, real scalar c, real scalar inv,
    real scalar entry_ref, real scalar n_x, real scalar n_tau, real scalar horizon
)
{
    real scalar x_min, x_max, dx, bc_left, bc_right, m, sig2, mu_x, pe, eff_diff
    real scalar l_val, u_val, d_val, dt_full, rann_equiv, n_cn, max_res
    real scalar tol, trigger, i, e_i, e_next, e_prev, denom, frac, s_i, s_p
    real colvector x_grid, payoff, pay_int, v_int, v_out, v_final
    real rowvector res_p

    x_min = ln(entry_ref * 0.02)
    x_max = ln(entry_ref * 4.0)
    dx = (x_max - x_min) / n_x
    x_grid = x_min :+ (0::n_x) :* dx
    payoff = exp(x_grid) :/ delta :- c / rho :- inv
    payoff = payoff :* (payoff :> 0.0)
    bc_left = 0.0
    bc_right = payoff[n_x + 1]

    m = n_x - 1
    sig2 = sigma * sigma
    mu_x = rho - delta - 0.5 * sig2
    pe = abs(mu_x) * dx / sig2
    if (pe > 1.0) {
        eff_diff = 0.5 * sig2 * (pe > 30.0 ? pe : pe / tanh(pe))
    }
    else {
        eff_diff = 0.5 * sig2
    }
    l_val = eff_diff / (dx * dx) - 0.5 * mu_x / dx
    u_val = eff_diff / (dx * dx) + 0.5 * mu_x / dx
    d_val = -(l_val + u_val) - rho

    dt_full = horizon / n_tau
    rann_equiv = min2(2, n_tau)
    n_cn = n_tau - rann_equiv
    pay_int = payoff[2..n_x]
    v_int = pay_int
    v_out = J(m, 1, 0.0)
    max_res = 0.0

    if (rann_equiv > 0) {
        res_p = cn_run_phase(v_int, pay_int, m, rann_equiv * 2, 0.5 * dt_full, 1.0, l_val, d_val, u_val, bc_left, bc_right, max_res, v_out)
        max_res = res_p[1]
        v_int = v_out
    }
    res_p = cn_run_phase(v_int, pay_int, m, n_cn, dt_full, 0.5, l_val, d_val, u_val, bc_left, bc_right, max_res, v_out)
    max_res = res_p[1]

    v_final = (bc_left \ v_out \ bc_right)
    tol = 1e-13
    trigger = exp(x_grid[n_x + 1])
    for (i = n_x; i >= 2; i--) {
        e_i = v_final[i] - payoff[i]
        e_next = v_final[i + 1] - payoff[i + 1]
        if (e_i > tol * (1.0 + abs(payoff[i])) & e_next <= tol * (1.0 + abs(payoff[i + 1]))) {
            e_prev = max2(0.0, v_final[i - 1] - payoff[i - 1])
            denom = e_prev - 2.0 * e_i
            if (denom > 1e-13 * (1.0 + e_prev)) {
                frac = clamp_s(0.5 + e_i / denom, 0.0, 2.0)
            }
            else {
                s_i = sqrt(e_i)
                s_p = sqrt(e_prev)
                frac = (s_p > s_i + 1e-15 ? clamp_s(s_i / (s_p - s_i), 0.0, 1.5) : 0.5)
            }
            trigger = exp(x_grid[i] + frac * dx)
            break
        }
    }
    return((trigger, max_res))
}

/* ---- 6. 2-Factor Schwartz-Smith (2000) Analytical & LSMC ---- */

real scalar schwartz_smith_european_call(
    real scalar kappa, real scalar sigma_chi, real scalar lambda_chi,
    real scalar mu_xi, real scalar sigma_xi, real scalar lambda_xi, real scalar rho_cx,
    real scalar r, real scalar chi0, real scalar xi0, real scalar strike, real scalar maturity
)
{
    real scalar e_kt, phi1, phi2, m_t, v_t, df, fwd, std_t, d1, d2
    e_kt = exp(-kappa * maturity)
    phi1 = maturity * one_minus_exp_over_x_s(kappa * maturity)
    phi2 = maturity * one_minus_exp_over_x_s(2.0 * kappa * maturity)
    m_t = e_kt * chi0 + xi0 + (mu_xi - lambda_xi) * maturity - lambda_chi * phi1
    v_t = max2(0.0,
        sigma_chi * sigma_chi * phi2
        + sigma_xi * sigma_xi * maturity
        + 2.0 * rho_cx * sigma_chi * sigma_xi * phi1
    )
    df = exp(-r * maturity)
    fwd = exp(m_t + 0.5 * v_t)
    if (v_t <= 1e-28) return(df * max2(0.0, fwd - strike))
    std_t = sqrt(v_t)
    d1 = (ln(fwd / strike) + 0.5 * v_t) / std_t
    d2 = d1 - std_t
    return(df * (fwd * normal(d1) - strike * normal(d2)))
}

real matrix cheb2d_total_deg3(real colvector x1, real colvector x2)
{
    real colvector z1, z2, ones, t1_2, t1_3, t2_2, t2_3
    real matrix X
    z1 = clamp_col(x1 :/ 3.0, -1.5, 1.5)
    z2 = clamp_col(x2 :/ 3.0, -1.5, 1.5)
    ones = J(rows(z1), 1, 1.0)
    t1_2 = 2.0 :* z1 :* z1 :- 1.0
    t1_3 = 4.0 :* (z1 :^ 3) :- 3.0 :* z1
    t2_2 = 2.0 :* z2 :* z2 :- 1.0
    t2_3 = 4.0 :* (z2 :^ 3) :- 3.0 :* z2

    X = J(rows(z1), 10, 1.0)
    X[., 1] = ones
    X[., 2] = z1
    X[., 3] = z2
    X[., 4] = t1_2
    X[., 5] = z1 :* z2
    X[., 6] = t2_2
    X[., 7] = t1_3
    X[., 8] = t1_2 :* z2
    X[., 9] = z1 :* t2_2
    X[., 10] = t2_3
    return(X)
}

real colvector eval_lsmc_payoff(
    real colvector c_arr, real colvector x_arr, string scalar payoff_kind,
    real scalar strike, real rowvector exp_k, real colvector w_a, real scalar pv_cost
)
{
    real colvector raw
    if (payoff_kind == "spot_call") {
        raw = exp(c_arr :+ x_arr) :- strike
        return(raw :* (raw :> 0.0))
    }
    raw = exp(x_arr) :* (exp(c_arr * exp_k) * w_a) :- pv_cost
    return(raw :* (raw :> 0.0))
}

struct LsmcOut scalar solve_lsmc_schwartz_smith(
    real scalar n_paths, real scalar n_steps, real scalar horizon, string scalar payoff_kind, real scalar n_oos_paths
)
{
    struct LsmcOut scalar out
    struct QuadRule scalar gl
    real scalar kappa, sigma_chi, lambda_chi, mu_xi, sigma_xi, lambda_xi, rho_cx, r, chi0, xi0
    real scalar m_paths, half_m, dt, df, decay_chi, phi1, phi2, drift_chi, drift_xi
    real scalar s11, s22, s12, l11, l21, l22, strike, op_cost, inv_cost, proj_life, half_l, pv_cost
    real scalar imm_val, k, sqrt_lam, n_itm, mc, mx, sc, sx, isc, isx, avg_cont
    real scalar n_ex, m_oos, ho, n_act
    real rowvector exp_k
    real colvector s_q, phi1_q, phi2_q, a_q, w_a, c_cur, x_cur, z1, z2, dc, dx
    real colvector cashflow, stop_step, zeros_p, h, itm, ci, xi_v, y, beta, cont, ex_idx, ex_loc
    real colvector pair_pv, exercised, mod_ok, mod_mc, mod_isc, mod_mx, mod_isx
    real colvector pv_o, active, idx_act, itm_loc, ex_global, pair_oos
    real matrix chi_p, xi_p, eye_p, X, mod_betas, c_o, x_o, X_o

    kappa = 1.4; sigma_chi = 0.28; lambda_chi = 0.05
    mu_xi = 0.02; sigma_xi = 0.16; lambda_xi = 0.03
    rho_cx = 0.30; r = 0.05; chi0 = 0.0; xi0 = 4.20

    m_paths = (mod(n_paths, 2) == 0 ? n_paths : n_paths + 1)
    half_m = m_paths / 2
    dt = horizon / n_steps
    df = exp(-r * dt)
    decay_chi = exp(-kappa * dt)
    phi1 = dt * one_minus_exp_over_x_s(kappa * dt)
    phi2 = dt * one_minus_exp_over_x_s(2.0 * kappa * dt)
    drift_chi = -lambda_chi * phi1
    drift_xi = (mu_xi - lambda_xi) * dt
    s11 = sigma_chi * sigma_chi * phi2
    s22 = sigma_xi * sigma_xi * dt
    s12 = rho_cx * sigma_chi * sigma_xi * phi1
    l11 = sqrt(max2(0.0, s11))
    l21 = (l11 > 1e-15 ? s12 / l11 : 0.0)
    l22 = sqrt(max2(0.0, s22 - l21 * l21))

    strike = exp(chi0 + xi0)
    exp_k = J(1, 16, 0.0)
    w_a = J(16, 1, 0.0)
    pv_cost = 0.0
    if (payoff_kind == "spot_call") {
        imm_val = max2(0.0, exp(chi0 + xi0) - strike)
    }
    else {
        op_cost = 45.0; inv_cost = 180.0; proj_life = 10.0
        gl = gauss_legendre(16)
        half_l = 0.5 * proj_life
        s_q = half_l :* (1.0 :+ gl.nodes)
        phi1_q = s_q :* one_minus_exp_over_x_col(kappa :* s_q)
        phi2_q = s_q :* one_minus_exp_over_x_col((2.0 * kappa) :* s_q)
        a_q = (mu_xi - lambda_xi) :* s_q :- lambda_chi :* phi1_q :+ 0.5 :* (
            (sigma_chi * sigma_chi) :* phi2_q
            :+ (sigma_xi * sigma_xi) :* s_q
            :+ (2.0 * rho_cx * sigma_chi * sigma_xi) :* phi1_q
        )
        exp_k = exp(-kappa :* s_q)'
        w_a = half_l :* gl.weights :* exp(-r :* s_q :+ a_q)
        pv_cost = op_cost * proj_life * one_minus_exp_over_x_s(r * proj_life) + inv_cost
        imm_val = eval_lsmc_payoff(J(1, 1, chi0), J(1, 1, xi0), payoff_kind, strike, exp_k, w_a, pv_cost)[1]
    }

    chi_p = J(m_paths, n_steps, 0.0)
    xi_p = J(m_paths, n_steps, 0.0)
    c_cur = J(m_paths, 1, chi0)
    x_cur = J(m_paths, 1, xi0)
    for (k = 1; k <= n_steps; k++) {
        z1 = rnormal(half_m, 1, 0, 1)
        z2 = rnormal(half_m, 1, 0, 1)
        dc = l11 :* z1
        dx = l21 :* z1 :+ l22 :* z2
        c_cur[1..half_m] = decay_chi :* c_cur[1..half_m] :+ drift_chi :+ dc
        x_cur[1..half_m] = x_cur[1..half_m] :+ drift_xi :+ dx
        c_cur[(half_m + 1)..m_paths] = decay_chi :* c_cur[(half_m + 1)..m_paths] :+ drift_chi :- dc
        x_cur[(half_m + 1)..m_paths] = x_cur[(half_m + 1)..m_paths] :+ drift_xi :- dx
        chi_p[., k] = c_cur
        xi_p[., k] = x_cur
    }

    cashflow = eval_lsmc_payoff(chi_p[., n_steps], xi_p[., n_steps], payoff_kind, strike, exp_k, w_a, pv_cost)
    stop_step = n_steps :* (cashflow :> 0.0)
    sqrt_lam = sqrt(1e-12)
    eye_p = sqrt_lam :* I(10)
    zeros_p = J(10, 1, 0.0)

    mod_ok = J(n_steps - 1, 1, 0)
    mod_mc = J(n_steps - 1, 1, 0.0)
    mod_isc = J(n_steps - 1, 1, 1.0)
    mod_mx = J(n_steps - 1, 1, 0.0)
    mod_isx = J(n_steps - 1, 1, 1.0)
    mod_betas = J(n_steps - 1, 10, 0.0)

    for (k = n_steps - 1; k >= 1; k--) {
        cashflow = cashflow :* df
        c_cur = chi_p[., k]
        x_cur = xi_p[., k]
        h = eval_lsmc_payoff(c_cur, x_cur, payoff_kind, strike, exp_k, w_a, pv_cost)
        itm = selectindex(h :> 0.0)
        n_itm = rows(itm)
        if (n_itm <= 12) {
            if (n_itm > 0) {
                avg_cont = mean(cashflow[itm])
                ex_loc = selectindex(h[itm] :>= avg_cont)
                if (rows(ex_loc) > 0) {
                    ex_idx = itm[ex_loc]
                    cashflow[ex_idx] = h[ex_idx]
                    stop_step[ex_idx] = J(rows(ex_idx), 1, k)
                }
            }
            continue
        }
        ci = c_cur[itm]
        xi_v = x_cur[itm]
        mc = mean(ci)
        mx = mean(xi_v)
        sc = sqrt(variance(ci))
        sx = sqrt(variance(xi_v))
        isc = (sc > 1e-12 ? 1.0 / sc : 1.0)
        isx = (sx > 1e-12 ? 1.0 / sx : 1.0)
        X = cheb2d_total_deg3((ci :- mc) :* isc, (xi_v :- mx) :* isx)
        y = cashflow[itm]
        beta = qrsolve((X \ eye_p), (y \ zeros_p))
        cont = X * beta
        ex_loc = selectindex(h[itm] :>= cont)
        if (rows(ex_loc) > 0) {
            ex_idx = itm[ex_loc]
            cashflow[ex_idx] = h[ex_idx]
            stop_step[ex_idx] = J(rows(ex_idx), 1, k)
        }
        mod_ok[k] = 1
        mod_mc[k] = mc
        mod_isc[k] = isc
        mod_mx[k] = mx
        mod_isx[k] = isx
        mod_betas[k, .] = beta'
    }

    pair_pv = 0.5 :* (cashflow[1..half_m] :+ cashflow[(half_m + 1)..m_paths]) :* df
    out.spot0 = strike
    out.european_call_exact = 0.0
    out.american_in_sample = max2(imm_val, mean(pair_pv))
    out.se_in_sample = sqrt(variance(pair_pv) / half_m)
    exercised = selectindex(stop_step :> 0)
    n_ex = rows(exercised)
    out.exercise_fraction = n_ex / m_paths
    out.mean_exercise_time = (n_ex > 0 ? mean(stop_step[exercised]) * dt : horizon)
    out.n_paths_used = m_paths
    out.american_out_of_sample = .
    out.se_out_of_sample = .

    if (n_oos_paths > 0) {
        m_oos = (mod(n_oos_paths, 2) == 0 ? n_oos_paths : n_oos_paths + 1)
        ho = m_oos / 2
        c_o = J(m_oos, n_steps, 0.0)
        x_o = J(m_oos, n_steps, 0.0)
        c_cur = J(m_oos, 1, chi0)
        x_cur = J(m_oos, 1, xi0)
        for (k = 1; k <= n_steps; k++) {
            z1 = rnormal(ho, 1, 0, 1)
            z2 = rnormal(ho, 1, 0, 1)
            dc = l11 :* z1
            dx = l21 :* z1 :+ l22 :* z2
            c_cur[1..ho] = decay_chi :* c_cur[1..ho] :+ drift_chi :+ dc
            x_cur[1..ho] = x_cur[1..ho] :+ drift_xi :+ dx
            c_cur[(ho + 1)..m_oos] = decay_chi :* c_cur[(ho + 1)..m_oos] :+ drift_chi :- dc
            x_cur[(ho + 1)..m_oos] = x_cur[(ho + 1)..m_oos] :+ drift_xi :- dx
            c_o[., k] = c_cur
            x_o[., k] = x_cur
        }

        pv_o = J(m_oos, 1, 0.0)
        active = J(m_oos, 1, 1)
        for (k = 1; k <= n_steps - 1; k++) {
            if (!mod_ok[k]) continue
            idx_act = selectindex(active)
            n_act = rows(idx_act)
            if (n_act == 0) break
            h = eval_lsmc_payoff(c_o[idx_act, k], x_o[idx_act, k], payoff_kind, strike, exp_k, w_a, pv_cost)
            itm_loc = selectindex(h :> 0.0)
            if (rows(itm_loc) == 0) continue
            X_o = cheb2d_total_deg3(
                (c_o[idx_act[itm_loc], k] :- mod_mc[k]) :* mod_isc[k],
                (x_o[idx_act[itm_loc], k] :- mod_mx[k]) :* mod_isx[k]
            )
            ex_loc = selectindex(h[itm_loc] :>= (X_o * (mod_betas[k, .]')))
            if (rows(ex_loc) > 0) {
                ex_global = idx_act[itm_loc[ex_loc]]
                pv_o[ex_global] = exp(-r * k * dt) :* h[itm_loc[ex_loc]]
                active[ex_global] = J(rows(ex_global), 1, 0)
            }
        }
        idx_act = selectindex(active)
        if (rows(idx_act) > 0) {
            pv_o[idx_act] = exp(-r * horizon) :* eval_lsmc_payoff(c_o[idx_act, n_steps], x_o[idx_act, n_steps], payoff_kind, strike, exp_k, w_a, pv_cost)
        }
        pair_oos = 0.5 :* (pv_o[1..ho] :+ pv_o[(ho + 1)..m_oos])
        out.american_out_of_sample = max2(imm_val, mean(pair_oos))
        out.se_out_of_sample = sqrt(variance(pair_oos) / ho)
    }
    return(out)
}

/* ---- 7. Salant (1976) OPEC Dominant-Firm Competitive-Fringe OLNE ---- */

struct SalantOut scalar solve_salant_olne()
{
    struct SalantOut scalar out
    struct QuadRule scalar gl
    struct HotellingAnalyticOut scalar comp, mon
    real scalar sc, sf, cc, cf, r, a, b, delta, delta_f, t_f, t_c, iter, f, fp
    real scalar lam_c, lam_f, sf_used, sc_used, res_norm
    real scalar mid1, half1, mid2, half2, fringe_npv, cartel_npv, welfare
    real colvector ts1, ts2, p1, qc1, qf1, p2, qc2, qt1

    sc = 600.0; sf = 400.0; cc = 10.0; cf = 10.0; r = 0.05; a = 120.0; b = 1.0
    delta = a - cc
    delta_f = a - 2.0 * cf + cc
    t_f = solve_hotelling_g_equation(r, b * sf / delta_f)

    t_c = t_f + (2.0 * b * sc / delta) + 1.0 / r
    for (iter = 1; iter <= 64; iter++) {
        f = (0.5 * delta * (t_c - t_f)
            - (0.5 * delta / r) * (1.0 - exp(-r * t_c))
            + (0.5 * delta_f / r) * (1.0 - exp(-r * t_f))
            + (cf - cc) * t_f - b * sc)
        if (abs(f) <= 1e-14 * (1.0 + b * sc)) break
        fp = 0.5 * delta * (1.0 - exp(-r * t_c))
        t_c = max2(t_f + 1e-12, t_c - f / fp)
    }

    lam_c = delta * exp(-r * t_c)
    lam_f = 0.5 * (delta_f * exp(-r * t_f) + lam_c)
    sf_used = (delta_f * t_f - (2.0 * lam_f - lam_c) * ((exp(r * t_f) - 1.0) / r)) / b
    sc_used = (((cf - cc) * t_f + (lam_f - lam_c) * ((exp(r * t_f) - 1.0) / r)) / b
        + (delta * (t_c - t_f) - lam_c * ((exp(r * t_c) - exp(r * t_f)) / r)) / (2.0 * b))
    res_norm = max((
        abs(sf_used - sf),
        abs(sc_used - sc),
        abs((cf + lam_f * exp(r * t_f)) - 0.5 * (a + cc + lam_c * exp(r * t_f)))
    ))

    gl = gauss_legendre(16)
    mid1 = 0.5 * t_f
    half1 = 0.5 * t_f
    ts1 = mid1 :+ half1 :* gl.nodes
    p1 = cf :+ lam_f :* exp(r :* ts1)
    qc1 = ((cf - cc) :+ (lam_f - lam_c) :* exp(r :* ts1)) :/ b
    qc1 = qc1 :* (qc1 :> 0.0)
    qf1 = (delta_f :- (2.0 * lam_f - lam_c) :* exp(r :* ts1)) :/ b
    qf1 = qf1 :* (qf1 :> 0.0)
    qt1 = qc1 :+ qf1

    mid2 = 0.5 * (t_f + t_c)
    half2 = 0.5 * (t_c - t_f)
    ts2 = mid2 :+ half2 :* gl.nodes
    p2 = 0.5 :* (a + cc :+ lam_c :* exp(r :* ts2))
    qc2 = (delta :- lam_c :* exp(r :* ts2)) :/ (2.0 * b)
    qc2 = qc2 :* (qc2 :> 0.0)

    fringe_npv = half1 * sum(gl.weights :* exp(-r :* ts1) :* (p1 :- cf) :* qf1)
    cartel_npv = (half1 * sum(gl.weights :* exp(-r :* ts1) :* (p1 :- cc) :* qc1)
        + half2 * sum(gl.weights :* exp(-r :* ts2) :* (p2 :- cc) :* qc2))
    welfare = (half1 * sum(gl.weights :* exp(-r :* ts1) :* (a :* qt1 :- 0.5 * b :* (qt1 :* qt1) :- cc :* qc1 :- cf :* qf1))
        + half2 * sum(gl.weights :* exp(-r :* ts2) :* (a :* qc2 :- 0.5 * b :* (qc2 :* qc2) :- cc :* qc2)))

    comp = solve_hotelling_analytic_lin(sc + sf, r, a, b, 10.0, 0)
    mon = solve_hotelling_analytic_lin(sc + sf, r, a, b, 10.0, 1)

    out.t_phase0 = 0.0
    out.t_fringe_exhaustion = t_f
    out.t_cartel_exhaustion = t_c
    out.competitive_exhaustion = comp.t_star
    out.monopoly_exhaustion = mon.t_star
    out.lambda_fringe = lam_f
    out.lambda_cartel = lam_c
    out.initial_price_nash = cf + lam_f
    out.initial_price_comp = comp.p0
    out.initial_price_mon = mon.p0
    out.fringe_npv = fringe_npv
    out.cartel_npv = cartel_npv
    out.total_welfare = welfare
    out.residual_norm = res_norm
    return(out)
}

/* ---- 8. Empirical Calibration & Econometric Inference ---- */

real rowvector estimate_gbm_mle(real colvector prices, real scalar dt_years)
{
    real colvector log_p, rets, d
    real scalar n, r_bar, s_r2, mle_r2, sigma, alpha, se_sigma, se_alpha, ll
    log_p = ln(prices)
    n = rows(log_p) - 1
    rets = log_p[2..(n + 1)] :- log_p[1..n]
    r_bar = mean(rets)
    d = rets :- r_bar
    mle_r2 = (d' * d) / n
    s_r2 = (d' * d) / (n - 1)
    sigma = sqrt(s_r2 / dt_years)
    alpha = r_bar / dt_years + 0.5 * sigma * sigma
    se_sigma = sigma / sqrt(2.0 * (n - 1))
    se_alpha = sqrt((sigma * sigma) / (n * dt_years) + (sigma ^ 4) / (2.0 * (n - 1)))
    ll = -0.5 * n * (ln(2.0 * pi() * mle_r2) + 1.0)
    return((alpha, sigma, se_alpha, se_sigma, ll))
}

real rowvector ou_analytical_std_errors(real colvector y, real scalar dt, real scalar kappa, real scalar theta, real scalar sigma)
{
    real scalar n, phi, one_m_phi, c, u, v, dv_dk, e2
    real colvector yp, e
    real matrix i_pcv, jac, info, cov
    n = rows(y) - 1
    phi = exp(-kappa * dt)
    one_m_phi = -expm1(-kappa * dt)
    c = theta * one_m_phi
    u = 2.0 * kappa * dt
    v = sigma * sigma * dt * one_minus_exp_over_x_s(u)
    yp = y[1..n]
    e = y[2..(n + 1)] :- c :- phi :* yp

    i_pcv = (
        (yp' * yp) / v, sum(yp) / v, (e' * yp) / (v * v) \
        sum(yp) / v, n / v, sum(e) / (v * v) \
        (e' * yp) / (v * v), sum(e) / (v * v), -0.5 * n / (v * v) + (e' * e) / (v ^ 3)
    )
    if (abs(u) < 1e-4) {
        dv_dk = sigma * sigma * dt * dt * (-1.0 + (2.0 / 3.0) * u - 0.25 * u * u + (1.0 / 15.0) * (u ^ 3))
    }
    else {
        e2 = exp(-u)
        dv_dk = sigma * sigma * (-(1.0 - e2) / (2.0 * kappa * kappa) + dt * e2 / kappa)
    }
    jac = (
        -dt * phi, 0.0, 0.0 \
        theta * dt * phi, one_m_phi, 0.0 \
        dv_dk, 0.0, 2.0 * v / sigma
    )
    info = jac' * i_pcv * jac
    cov = luinv(info)
    return(sqrt(diagonal(cov))')
}

struct OuOut scalar estimate_ou_mle(real colvector prices, real scalar dt_years)
{
    struct OuOut scalar out
    real colvector y, yp, yc, dx, dy, resid
    real scalar n, mp, mc, phi, c_hat, sig_eps2, kappa, theta, sigma, var_eps, ll
    real rowvector ses

    y = ln(prices)
    n = rows(y) - 1
    yp = y[1..n]
    yc = y[2..(n + 1)]
    mp = mean(yp)
    mc = mean(yc)
    dx = yp :- mp
    dy = yc :- mc
    phi = (dx' * dy) / (dx' * dx)

    if (phi <= 0.0 | phi >= 1.0 | missing(phi)) {
        out.stationary = 0
        out.kappa = .; out.theta = .; out.sigma = .
        out.se_kappa = .; out.se_theta = .; out.se_sigma = .
        out.log_likelihood = .; out.half_life_years = .
        return(out)
    }
    c_hat = mc - phi * mp
    resid = yc :- c_hat :- phi :* yp
    sig_eps2 = (resid' * resid) / n
    kappa = -ln(phi) / dt_years
    theta = c_hat / (1.0 - phi)
    sigma = sqrt(2.0 * kappa * sig_eps2 / (1.0 - phi * phi))
    var_eps = sigma * sigma * dt_years * one_minus_exp_over_x_s(2.0 * kappa * dt_years)
    ll = -0.5 * (n * ln(2.0 * pi() * var_eps) + (resid' * resid) / var_eps)
    ses = ou_analytical_std_errors(y, dt_years, kappa, theta, sigma)

    out.stationary = 1
    out.kappa = kappa
    out.theta = theta
    out.sigma = sigma
    out.se_kappa = ses[1]
    out.se_theta = ses[2]
    out.se_sigma = ses[3]
    out.log_likelihood = ll
    out.half_life_years = ln(2.0) / kappa
    return(out)
}

real scalar run_ss_kalman_ll(
    real colvector y, real scalar dt, real scalar kappa, real scalar mu_xi,
    real scalar sigma_chi, real scalar sigma_xi, real scalar rho,
    real scalar store_series, real colvector innov_out
)
{
    real scalar phi, phi1, phi2, q11, q22, q12, d_xi, v_chi
    real scalar x1, x2, p11, p12, p22, log_2pi, ll, phi_sq
    real scalar n_obs, idx, y_t, x1_p, x2_p, p11_p, p12_p, p22_p
    real scalar v_t, f_t, k1, k2, m11, m12, m21, m22, a11, a12, a21, a22

    if (kappa <= 0.0 | sigma_chi <= 0.0 | sigma_xi <= 0.0 | abs(rho) >= 0.9999) return(.)
    phi = exp(-kappa * dt)
    phi1 = dt * one_minus_exp_over_x_s(kappa * dt)
    phi2 = dt * one_minus_exp_over_x_s(2.0 * kappa * dt)
    q11 = sigma_chi * sigma_chi * phi2
    q22 = sigma_xi * sigma_xi * dt
    q12 = rho * sigma_chi * sigma_xi * phi1
    d_xi = mu_xi * dt

    v_chi = (sigma_chi * sigma_chi) / (2.0 * kappa)
    x1 = 0.0
    x2 = y[1]
    p11 = v_chi
    p12 = -v_chi
    p22 = v_chi
    log_2pi = ln(2.0 * pi())
    ll = 0.0
    phi_sq = phi * phi
    n_obs = rows(y)
    if (store_series) innov_out = J(n_obs - 1, 1, 0.0)

    for (idx = 2; idx <= n_obs; idx++) {
        y_t = y[idx]
        x1_p = phi * x1
        x2_p = x2 + d_xi
        p11_p = phi_sq * p11 + q11
        p12_p = phi * p12 + q12
        p22_p = p22 + q22
        v_t = y_t - (x1_p + x2_p)
        f_t = p11_p + 2.0 * p12_p + p22_p
        if (missing(f_t) | f_t <= 1e-18) return(.)
        ll = ll - 0.5 * (log_2pi + ln(f_t) + (v_t * v_t) / f_t)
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
        p11 = max2(0.0, a11 * m11 + a12 * m12)
        p12 = a11 * m21 + a12 * m22
        p22 = max2(0.0, a21 * m21 + a22 * m22)
        if (store_series) innov_out[idx - 1] = v_t / sqrt(f_t)
    }
    return(ll)
}

real rowvector ss_unpack(real colvector u)
{
    return((
        exp(clamp_s(u[1], -6.0, 4.0)),
        clamp_s(u[2], -5.0, 5.0),
        exp(clamp_s(u[3], -8.0, 3.0)),
        exp(clamp_s(u[4], -8.0, 3.0)),
        0.995 * tanh(clamp_s(u[5], -5.0, 5.0))
    ))
}

real scalar ss_neg_ll(real colvector u, real colvector y, real scalar dt)
{
    real rowvector p
    real colvector dummy
    real scalar ll
    p = ss_unpack(u)
    dummy = J(0, 1, 0.0)
    ll = run_ss_kalman_ll(y, dt, p[1], p[2], p[3], p[4], p[5], 0, dummy)
    if (missing(ll)) return(1e30)
    return(-ll)
}

real colvector ss_nelder_mead(
    real colvector x0, real colvector step0, real colvector y_obs, real scalar dt,
    real scalar tol, real scalar max_iter, real scalar f_out
)
{
    real scalar n, i, iter, f_best, f_worst, f_sec, f_ref, f_exp, f_con, f_spread, x_diam, tmp
    real matrix simplex
    real colvector f_vals, order, centroid, trial, alt_pt, diffs

    n = rows(x0)
    simplex = J(n + 1, n, 0.0)
    f_vals = J(n + 1, 1, 0.0)
    simplex[1, .] = x0'
    f_vals[1] = ss_neg_ll(x0, y_obs, dt)
    for (i = 1; i <= n; i++) {
        simplex[i + 1, .] = x0'
        simplex[i + 1, i] = x0[i] + step0[i]
        f_vals[i + 1] = ss_neg_ll(simplex[i + 1, .]', y_obs, dt)
    }

    for (iter = 1; iter <= max_iter; iter++) {
        order = order(f_vals, 1)
        f_best = f_vals[order[1]]
        f_sec = f_vals[order[n]]
        f_worst = f_vals[order[n + 1]]
        f_spread = abs(f_worst - f_best)
        diffs = simplex[order[2..(n + 1)], .] :- J(n, 1, 1.0) * simplex[order[1], .]
        x_diam = max(abs(diffs))
        if (f_spread <= tol & x_diam <= sqrt(tol)) break

        centroid = mean(simplex[order[1..n], .])'
        trial = centroid :+ (centroid :- simplex[order[n + 1], .]')
        f_ref = ss_neg_ll(trial, y_obs, dt)

        if (f_ref < f_best) {
            alt_pt = centroid :+ 2.0 :* (trial :- centroid)
            f_exp = ss_neg_ll(alt_pt, y_obs, dt)
            if (f_exp < f_ref) {
                simplex[order[n + 1], .] = alt_pt'
                f_vals[order[n + 1]] = f_exp
            }
            else {
                simplex[order[n + 1], .] = trial'
                f_vals[order[n + 1]] = f_ref
            }
        }
        else if (f_ref < f_sec) {
            simplex[order[n + 1], .] = trial'
            f_vals[order[n + 1]] = f_ref
        }
        else {
            if (f_ref < f_worst) {
                alt_pt = centroid :+ 0.5 :* (trial :- centroid)
                f_con = ss_neg_ll(alt_pt, y_obs, dt)
                if (f_con <= f_ref) {
                    simplex[order[n + 1], .] = alt_pt'
                    f_vals[order[n + 1]] = f_con
                    continue
                }
            }
            else {
                alt_pt = centroid :+ 0.5 :* (simplex[order[n + 1], .]' :- centroid)
                f_con = ss_neg_ll(alt_pt, y_obs, dt)
                if (f_con < f_worst) {
                    simplex[order[n + 1], .] = alt_pt'
                    f_vals[order[n + 1]] = f_con
                    continue
                }
            }
            for (i = 2; i <= n + 1; i++) {
                simplex[order[i], .] = simplex[order[1], .] :+ 0.5 :* (simplex[order[i], .] :- simplex[order[1], .])
                f_vals[order[i]] = ss_neg_ll(simplex[order[i], .]', y_obs, dt)
            }
        }
    }
    order = order(f_vals, 1)
    f_out = f_vals[order[1]]
    return(simplex[order[1], .]')
}

real colvector ss_bfgs(
    real colvector x0, real colvector y_obs, real scalar dt,
    real scalar tol, real scalar grad_eps, real scalar max_iter, real scalar f_out
)
{
    real scalar n, fx, i, h, fp, fm, iter, dir_deriv, alpha, cand, f_next, found, sy, s_norm, y_norm, rho, yhy, coef, k
    real colvector x, g, p, x_next, g_next, s, yv, hy, xp, xm
    real matrix h_inv

    n = rows(x0)
    x = x0
    fx = ss_neg_ll(x, y_obs, dt)
    g = J(n, 1, 0.0)
    for (i = 1; i <= n; i++) {
        h = grad_eps * (1.0 + abs(x[i]))
        xp = x; xm = x
        xp[i] = x[i] + h; xm[i] = x[i] - h
        fp = ss_neg_ll(xp, y_obs, dt)
        fm = ss_neg_ll(xm, y_obs, dt)
        g[i] = (fp - fm) / (2.0 * h)
    }
    h_inv = I(n)
    if (max(abs(g)) <= tol) {
        f_out = fx
        return(x)
    }

    for (iter = 1; iter <= max_iter; iter++) {
        p = -(h_inv * g)
        dir_deriv = g' * p
        if (dir_deriv >= 0.0 | missing(dir_deriv)) {
            h_inv = I(n)
            p = -g
            dir_deriv = g' * p
        }
        alpha = 1.0
        f_next = fx
        found = 0
        for (k = 1; k <= 35; k++) {
            x_next = x :+ alpha :* p
            cand = ss_neg_ll(x_next, y_obs, dt)
            if (!missing(cand) & cand <= fx + 1e-4 * alpha * dir_deriv) {
                f_next = cand
                found = 1
                break
            }
            alpha = 0.5 * alpha
        }
        if (!found) break

        g_next = J(n, 1, 0.0)
        for (i = 1; i <= n; i++) {
            h = grad_eps * (1.0 + abs(x_next[i]))
            xp = x_next; xm = x_next
            xp[i] = x_next[i] + h; xm[i] = x_next[i] - h
            g_next[i] = (ss_neg_ll(xp, y_obs, dt) - ss_neg_ll(xm, y_obs, dt)) / (2.0 * h)
        }
        s = x_next :- x
        yv = g_next :- g
        sy = s' * yv
        s_norm = sqrt(s' * s)
        y_norm = sqrt(yv' * yv)
        if (sy > 1e-14 * s_norm * y_norm) {
            rho = 1.0 / sy
            hy = h_inv * yv
            yhy = yv' * hy
            coef = rho * (1.0 + rho * yhy)
            h_inv = h_inv :+ coef :* (s * s') :- rho :* (hy * s' :+ s * hy')
        }
        x = x_next
        fx = f_next
        g = g_next
        if (max(abs(g)) <= tol | s_norm <= 1e-14 * (1.0 + max(abs(x)))) break
    }
    f_out = fx
    return(x)
}

real rowvector compute_diagnostics(real colvector s_in, real scalar lags)
{
    real scalar n, m, mle_var, skew, ex_kurt, jb, denom, q_sum, lag, rho_l, lb_q, dw
    real colvector d, diffs
    n = rows(s_in)
    m = mean(s_in)
    d = s_in :- m
    mle_var = (d' * d) / n
    skew = mean(d :^ 3) / (mle_var ^ 1.5)
    ex_kurt = mean(d :^ 4) / (mle_var * mle_var) - 3.0
    jb = (n / 6.0) * (skew * skew + 0.25 * ex_kurt * ex_kurt)
    denom = n * mle_var
    q_sum = 0.0
    for (lag = 1; lag <= lags; lag++) {
        rho_l = (d[(lag + 1)..n]' * d[1..(n - lag)]) / denom
        q_sum = q_sum + (rho_l * rho_l) / (n - lag)
    }
    lb_q = n * (n + 2.0) * q_sum
    diffs = s_in[2..n] :- s_in[1..(n - 1)]
    dw = (diffs' * diffs) / (s_in' * s_in)
    return((lb_q, jb, dw))
}

real scalar stat_block_boot_gbm_sigma_se(
    real colvector prices, real scalar dt_years, real scalar reps, real scalar expected_block_len
)
{
    real colvector log_p, rets, sigmas, idx, u_jump, boot_r, d
    real scalar n, p_new, r, step, s_r2
    log_p = ln(prices)
    n = rows(log_p) - 1
    rets = log_p[2..(n + 1)] :- log_p[1..n]
    p_new = 1.0 / expected_block_len
    sigmas = J(reps, 1, 0.0)
    for (r = 1; r <= reps; r++) {
        idx = J(n, 1, 0)
        idx[1] = ceil(runiform(1, 1) * n)
        u_jump = runiform(n, 1)
        for (step = 2; step <= n; step++) {
            if (u_jump[step] < p_new) {
                idx[step] = ceil(runiform(1, 1) * n)
            }
            else {
                idx[step] = (idx[step - 1] < n ? idx[step - 1] + 1 : 1)
            }
        }
        boot_r = rets[idx]
        d = boot_r :- mean(boot_r)
        s_r2 = (d' * d) / (n - 1)
        sigmas[r] = sqrt(s_r2 / dt_years)
    }
    return(sqrt(variance(sigmas)))
}

struct EmpiricalOut scalar run_empirical_estimation(struct SeriesInput scalar ser, real scalar full_mode)
{
    struct EmpiricalOut scalar out
    struct OuOut scalar ou_est
    real rowvector gbm, p_ss, diag
    real colvector y, init, step0, u_nm, u_bf, best_u, innov
    real scalar ou_k0, mu0, f_nm, f_bf, ll_ss, lr_stat

    gbm = estimate_gbm_mle(ser.prices, ser.dt_years)
    ou_est = estimate_ou_mle(ser.prices, ser.dt_years)

    out.gbm_alpha = gbm[1]
    out.gbm_sigma = gbm[2]
    out.gbm_se_alpha = gbm[3]
    out.gbm_se_sigma = gbm[4]
    out.gbm_log_likelihood = gbm[5]
    out.ou = ou_est

    out.mr_intercept = ser.mr_intercept
    out.mr_slope_beta = ser.mr_slope_beta
    out.mr_se_classical = ser.mr_se_classical
    out.mr_se_hc1 = ser.mr_se_hc1
    out.mr_se_newey_west = ser.mr_se_newey_west
    out.mr_se_cluster = ser.mr_se_cluster
    out.mr_t_stat_hac = ser.mr_t_stat_hac
    out.mr_p_value_hac = ser.mr_p_value_hac
    out.mr_r_squared = ser.mr_r_squared

    if (!full_mode) {
        out.gbm_boot_se_sigma = .
        out.ss_kappa = .; out.ss_mu_xi = .; out.ss_sigma_chi = .; out.ss_sigma_xi = .
        out.ss_rho_chi_xi = .; out.ss_log_likelihood = .
        out.lr_ou_vs_ss_stat = .; out.lr_ou_vs_ss_p_value = .
        out.kalman_ljung_box_q12 = .; out.kalman_jarque_bera = .; out.kalman_durbin_watson = .
        return(out)
    }

    y = ln(ser.prices)
    ou_k0 = (ou_est.stationary ? clamp_s(ou_est.kappa, 0.15, 4.0) : 0.8)
    mu0 = gbm[1] - 0.5 * gbm[2] * gbm[2]
    init = (ln(ou_k0) \ mu0 \ ln(max2(0.05, 0.7 * gbm[2])) \ ln(max2(0.05, 0.6 * gbm[2])) \ 0.1)
    step0 = (0.4 \ 0.05 \ 0.3 \ 0.3 \ 0.4)
    f_nm = .
    f_bf = .
    u_nm = ss_nelder_mead(init, step0, y, ser.dt_years, 1e-8, 600, f_nm)
    u_bf = ss_bfgs(u_nm, y, ser.dt_years, 1e-7, 1e-5, 200, f_bf)
    best_u = (f_bf <= f_nm ? u_bf : u_nm)
    p_ss = ss_unpack(best_u)
    innov = J(0, 1, 0.0)
    ll_ss = run_ss_kalman_ll(y, ser.dt_years, p_ss[1], p_ss[2], p_ss[3], p_ss[4], p_ss[5], 1, innov)
    diag = compute_diagnostics(innov, 12)

    if (ou_est.stationary) {
        lr_stat = max2(0.0, 2.0 * (ll_ss - ou_est.log_likelihood))
        out.lr_ou_vs_ss_stat = lr_stat
        out.lr_ou_vs_ss_p_value = chi2tail(2, lr_stat)
    }
    else {
        out.lr_ou_vs_ss_stat = .
        out.lr_ou_vs_ss_p_value = .
    }

    out.ss_kappa = p_ss[1]
    out.ss_mu_xi = p_ss[2]
    out.ss_sigma_chi = p_ss[3]
    out.ss_sigma_xi = p_ss[4]
    out.ss_rho_chi_xi = p_ss[5]
    out.ss_log_likelihood = ll_ss
    out.kalman_ljung_box_q12 = diag[1]
    out.kalman_jarque_bera = diag[2]
    out.kalman_durbin_watson = diag[3]
    out.gbm_boot_se_sigma = stat_block_boot_gbm_sigma_se(ser.prices, ser.dt_years, 500, 9.0)
    return(out)
}

/* ---- 9. Suite Runners (Parity & Single Bench Pass) ---- */

struct ParitySuiteOut scalar run_parity_suite(string scalar csv_path, struct SeriesInput scalar ser, real scalar lsmc_paths)
{
    struct ParitySuiteOut scalar out
    struct HotellingAnalyticOut scalar h_ana_c, h_ana_m
    real rowvector h_bvp_c, h_cheb_c, ss_entry, ss_ab, cn_entry
    real scalar h_vfi_pv, strike, euro_exact

    timer_clear(60)
    timer_on(60)

    h_ana_c = solve_hotelling_analytic_lin(100.0, 0.05, 120.0, 2.0, 20.0, 0)
    h_ana_m = solve_hotelling_analytic_lin(100.0, 0.05, 120.0, 2.0, 20.0, 1)
    h_bvp_c = solve_hotelling_bvp_linear_comp(100.0, 0.05, 120.0, 2.0, 20.0, 500, 1e-12)
    h_cheb_c = solve_hotelling_chebyshev_hjb(100.0, 0.05, 120.0, 2.0, 20.0, 48, 1.0, 100.0, 1e-12)
    h_vfi_pv = solve_hotelling_vfi_100p(100.0, 0.05, 120.0, 2.0, 20.0, 100, 0.15, 201)

    out.hotelling.comp_t_analytical = h_ana_c.t_star
    out.hotelling.comp_t_bvp = h_bvp_c[1]
    out.hotelling.comp_bvp_t_rel_err = abs(h_bvp_c[1] - h_ana_c.t_star) / h_ana_c.t_star
    out.hotelling.comp_p0_analytical = h_ana_c.p0
    out.hotelling.comp_rent0_analytical = h_ana_c.rent0
    out.hotelling.comp_rent0_bvp = h_bvp_c[2]
    out.hotelling.comp_rent0_chebyshev = h_cheb_c[2]
    out.hotelling.comp_bvp_rent_rel_err = abs(h_bvp_c[2] - h_ana_c.rent0) / h_ana_c.rent0
    out.hotelling.comp_cheb_rent_rel_err = abs(h_cheb_c[2] - h_ana_c.rent0) / h_ana_c.rent0
    out.hotelling.comp_pv_analytical = h_ana_c.pv
    out.hotelling.comp_pv_chebyshev = h_cheb_c[1]
    out.hotelling.comp_cheb_pv_rel_err = abs(h_cheb_c[1] - h_ana_c.pv) / h_ana_c.pv
    out.hotelling.comp_pv_vfi_100p = h_vfi_pv
    out.hotelling.comp_vfi_pv_rel_err = abs(h_vfi_pv - h_ana_c.pv) / h_ana_c.pv
    out.hotelling.mon_t_analytical = h_ana_m.t_star
    out.hotelling.mon_p0_analytical = h_ana_m.p0
    out.hotelling.mon_pv_analytical = h_ana_m.pv

    out.pindyck = solve_pindyck_bvp()
    out.real_options = solve_real_options_suite()

    ss_entry = solve_steady_state_pde_gbm(0.08, 0.04, 0.25, 10.0, 100.0, ln(out.real_options.entry_trigger * 0.01), "entry", 36)
    ss_ab = solve_steady_state_pde_gbm(0.08, 0.04, 0.25, 10.0, 10.0, ln(out.real_options.perm_exit_trigger * 100.0), "abandon", 36)
    cn_entry = solve_cn_200x1000_entry_gbm(0.08, 0.04, 0.25, 10.0, 100.0, out.real_options.entry_trigger, 200, 1000, 100.0)

    out.pde.ss_entry_trigger = ss_entry[1]
    out.pde.ss_entry_rel_err = abs(ss_entry[1] - out.real_options.entry_trigger) / out.real_options.entry_trigger
    out.pde.ss_entry_residual = ss_entry[2]
    out.pde.ss_abandon_trigger = ss_ab[1]
    out.pde.ss_abandon_rel_err = abs(ss_ab[1] - out.real_options.perm_exit_trigger) / out.real_options.perm_exit_trigger
    out.pde.ss_abandon_residual = ss_ab[2]
    out.pde.cn_200x1000_trigger = cn_entry[1]
    out.pde.cn_200x1000_rel_err = abs(cn_entry[1] - out.real_options.entry_trigger) / out.real_options.entry_trigger
    out.pde.cn_max_lcp_residual = cn_entry[2]

    strike = exp(4.20)
    euro_exact = schwartz_smith_european_call(1.4, 0.28, 0.05, 0.02, 0.16, 0.03, 0.30, 0.05, 0.0, 4.20, strike, 3.0)
    out.lsmc = solve_lsmc_schwartz_smith(lsmc_paths, 50, 3.0, "spot_call", max2(2000, floor(lsmc_paths * 2 / 5)))
    out.lsmc.european_call_exact = euro_exact

    out.salant = solve_salant_olne()
    out.empirical = run_empirical_estimation(ser, 1)

    timer_off(60)
    out.input_path = csv_path
    out.commodity = ser.commodity
    out.n_observations = rows(ser.prices)
    out.elapsed_ms = timer_value(60)[1] * 1000.0
    return(out)
}

struct BenchPassOut scalar run_single_bench_pass(struct SeriesInput scalar ser, real scalar lsmc_paths, real scalar io_emp_ms)
{
    struct BenchPassOut scalar bp
    struct HotellingAnalyticOut scalar h_ana
    struct LsmcOut scalar lsmc
    struct SalantOut scalar salant
    struct OuOut scalar ou
    real rowvector h_cheb, roots, cn, ss_pde, gbm
    real scalar h_vfi_pv, dp_trig

    timer_clear(61); timer_on(61)
    h_ana = solve_hotelling_analytic_lin(100.0, 0.05, 120.0, 2.0, 20.0, 0)
    h_vfi_pv = solve_hotelling_vfi_100p(100.0, 0.05, 120.0, 2.0, 20.0, 100, 0.15, 201)
    h_cheb = solve_hotelling_chebyshev_hjb(100.0, 0.05, 120.0, 2.0, 20.0, 36, 2.0, 100.0, 1e-12)
    timer_off(61)
    bp.hotelling_ms = timer_value(61)[1] * 1000.0
    bp.hotelling_chebyshev_rent_rel_err = abs(h_cheb[2] - h_ana.rent0) / h_ana.rent0
    bp.hotelling_100p_vfi_pv = h_vfi_pv

    timer_clear(62); timer_on(62)
    roots = fundamental_quadratic_roots(0.08, 0.04, 0.25)
    dp_trig = (roots[1] / (roots[1] - 1.0)) * 0.04 * (100.0 + 10.0 / 0.08)
    cn = solve_cn_200x1000_entry_gbm(0.08, 0.04, 0.25, 10.0, 100.0, dp_trig, 200, 1000, 100.0)
    ss_pde = solve_steady_state_pde_gbm(0.08, 0.04, 0.25, 10.0, 100.0, ln(dp_trig * 0.01), "entry", 36)
    timer_off(62)
    bp.pde_ms = timer_value(62)[1] * 1000.0
    bp.dixit_pindyck_trigger = dp_trig
    bp.pde_steady_state_rel_err = abs(ss_pde[1] - dp_trig) / dp_trig
    bp.pde_200x1000_cn_trigger = cn[1]

    timer_clear(63); timer_on(63)
    lsmc = solve_lsmc_schwartz_smith(lsmc_paths, 50, 5.0, "project", 20000)
    timer_off(63)
    bp.lsmc_ms = timer_value(63)[1] * 1000.0
    bp.lsmc_50k_in_sample = lsmc.american_in_sample
    bp.lsmc_50k_se = lsmc.se_in_sample
    bp.lsmc_50k_out_of_sample = lsmc.american_out_of_sample

    timer_clear(64); timer_on(64)
    salant = solve_salant_olne()
    timer_off(64)
    bp.salant_ms = timer_value(64)[1] * 1000.0
    bp.salant_residual_norm = salant.residual_norm

    timer_clear(65); timer_on(65)
    gbm = estimate_gbm_mle(ser.prices, ser.dt_years)
    ou = estimate_ou_mle(ser.prices, ser.dt_years)
    timer_off(65)
    bp.empirical_ms = io_emp_ms + timer_value(65)[1] * 1000.0
    bp.empirical_series = ser.commodity + " (" + ser.unit + ")"
    bp.empirical_obs = rows(ser.prices)
    bp.empirical_gbm_sigma = gbm[2]
    bp.empirical_ou_kappa = (ou.stationary ? ou.kappa : .)

    bp.total_ms = bp.hotelling_ms + bp.pde_ms + bp.lsmc_ms + bp.salant_ms + bp.empirical_ms
    return(bp)
}

/* ---- 10. Series Extraction from Active Stata Dataset ---- */

_CUR_COMM = ""
_CUR_UNIT = ""
_CUR_FREQ = ""

void set_series_meta(string scalar c, string scalar u, string scalar f)
{
    external string scalar _CUR_COMM, _CUR_UNIT, _CUR_FREQ
    _CUR_COMM = c
    _CUR_UNIT = u
    _CUR_FREQ = f
}

struct SeriesInput scalar capture_series_from_stata()
{
    external string scalar _CUR_COMM, _CUR_UNIT, _CUR_FREQ
    struct SeriesInput scalar ser
    ser.commodity = _CUR_COMM
    ser.unit = _CUR_UNIT
    ser.freq = _CUR_FREQ
    ser.dt_years = st_numscalar("_cur_dt_years")
    ser.prices = st_data(., "_p_val")
    ser.mr_intercept = st_numscalar("_mr_intercept")
    ser.mr_slope_beta = st_numscalar("_mr_slope_beta")
    ser.mr_se_classical = st_numscalar("_mr_se_classical")
    ser.mr_se_hc1 = st_numscalar("_mr_se_hc1")
    ser.mr_se_newey_west = st_numscalar("_mr_se_newey_west")
    ser.mr_se_cluster = st_numscalar("_mr_se_cluster")
    ser.mr_t_stat_hac = st_numscalar("_mr_t_stat_hac")
    ser.mr_p_value_hac = st_numscalar("_mr_p_value_hac")
    ser.mr_r_squared = st_numscalar("_mr_r_squared")
    return(ser)
}

struct BenchSuiteOut scalar make_bench_suite(
    string scalar input_path, real scalar runs, real scalar lsmc_paths, real scalar cold_ms,
    real colvector totals, real colvector h_ms, real colvector p_ms, real colvector l_ms,
    real colvector s_ms, real colvector e_ms, struct BenchPassOut scalar ref_p
)
{
    struct BenchSuiteOut scalar b
    b.input_path = input_path
    b.runs = runs
    b.lsmc_paths = lsmc_paths
    b.cold_elapsed_ms = cold_ms
    b.warm_runs_ms = totals
    b.median_warm_ms = median_colvec(totals)
    b.hotelling_ms = median_colvec(h_ms)
    b.pde_ms = median_colvec(p_ms)
    b.lsmc_ms = median_colvec(l_ms)
    b.salant_ms = median_colvec(s_ms)
    b.empirical_ms = median_colvec(e_ms)
    b.hotelling_chebyshev_rent_rel_err = ref_p.hotelling_chebyshev_rent_rel_err
    b.hotelling_100p_vfi_pv = ref_p.hotelling_100p_vfi_pv
    b.dixit_pindyck_trigger = ref_p.dixit_pindyck_trigger
    b.pde_steady_state_rel_err = ref_p.pde_steady_state_rel_err
    b.pde_200x1000_cn_trigger = ref_p.pde_200x1000_cn_trigger
    b.lsmc_50k_in_sample = ref_p.lsmc_50k_in_sample
    b.lsmc_50k_se = ref_p.lsmc_50k_se
    b.lsmc_50k_out_of_sample = ref_p.lsmc_50k_out_of_sample
    b.salant_residual_norm = ref_p.salant_residual_norm
    b.empirical_series = ref_p.empirical_series
    b.empirical_obs = ref_p.empirical_obs
    b.empirical_gbm_sigma = ref_p.empirical_gbm_sigma
    b.empirical_ou_kappa = ref_p.empirical_ou_kappa
    return(b)
}

/* ---- 11. JSON Serialization Buffer ---- */

_JBUF = J(400, 1, "")
_JPOS = 0

void jinit()
{
    external string colvector _JBUF
    external real scalar _JPOS
    _JBUF = J(400, 1, "")
    _JPOS = 0
}

void jpush(string scalar line)
{
    external string colvector _JBUF
    external real scalar _JPOS
    if (_JPOS >= rows(_JBUF)) {
        _JBUF = _JBUF \ J(200, 1, "")
    }
    _JPOS = _JPOS + 1
    _JBUF[_JPOS] = line
}

void jpush_parity_block(string scalar ind, string scalar key, struct ParitySuiteOut scalar p, real scalar trailing_comma)
{
    jpush(ind + jquote(key) + ": {")
    jpush(ind + "  " + jquote("input") + ": " + jquote(p.input_path) + ",")
    jpush(ind + "  " + jquote("commodity") + ": " + jquote(p.commodity) + ",")
    jpush(ind + "  " + jquote("n_observations") + ": " + jint(p.n_observations) + ",")

    jpush(ind + "  " + jquote("hotelling") + ": {")
    jpush(ind + "    " + jquote("comp_t_analytical") + ": " + jnum(p.hotelling.comp_t_analytical) + ",")
    jpush(ind + "    " + jquote("comp_t_bvp") + ": " + jnum(p.hotelling.comp_t_bvp) + ",")
    jpush(ind + "    " + jquote("comp_bvp_t_rel_err") + ": " + jnum(p.hotelling.comp_bvp_t_rel_err) + ",")
    jpush(ind + "    " + jquote("comp_p0_analytical") + ": " + jnum(p.hotelling.comp_p0_analytical) + ",")
    jpush(ind + "    " + jquote("comp_rent0_analytical") + ": " + jnum(p.hotelling.comp_rent0_analytical) + ",")
    jpush(ind + "    " + jquote("comp_rent0_bvp") + ": " + jnum(p.hotelling.comp_rent0_bvp) + ",")
    jpush(ind + "    " + jquote("comp_rent0_chebyshev") + ": " + jnum(p.hotelling.comp_rent0_chebyshev) + ",")
    jpush(ind + "    " + jquote("comp_bvp_rent_rel_err") + ": " + jnum(p.hotelling.comp_bvp_rent_rel_err) + ",")
    jpush(ind + "    " + jquote("comp_cheb_rent_rel_err") + ": " + jnum(p.hotelling.comp_cheb_rent_rel_err) + ",")
    jpush(ind + "    " + jquote("comp_pv_analytical") + ": " + jnum(p.hotelling.comp_pv_analytical) + ",")
    jpush(ind + "    " + jquote("comp_pv_chebyshev") + ": " + jnum(p.hotelling.comp_pv_chebyshev) + ",")
    jpush(ind + "    " + jquote("comp_cheb_pv_rel_err") + ": " + jnum(p.hotelling.comp_cheb_pv_rel_err) + ",")
    jpush(ind + "    " + jquote("comp_pv_vfi_100p") + ": " + jnum(p.hotelling.comp_pv_vfi_100p) + ",")
    jpush(ind + "    " + jquote("comp_vfi_pv_rel_err") + ": " + jnum(p.hotelling.comp_vfi_pv_rel_err) + ",")
    jpush(ind + "    " + jquote("mon_t_analytical") + ": " + jnum(p.hotelling.mon_t_analytical) + ",")
    jpush(ind + "    " + jquote("mon_p0_analytical") + ": " + jnum(p.hotelling.mon_p0_analytical) + ",")
    jpush(ind + "    " + jquote("mon_pv_analytical") + ": " + jnum(p.hotelling.mon_pv_analytical))
    jpush(ind + "  },")

    jpush(ind + "  " + jquote("pindyck") + ": {")
    jpush(ind + "    " + jquote("initial_price") + ": " + jnum(p.pindyck.initial_price) + ",")
    jpush(ind + "    " + jquote("min_price") + ": " + jnum(p.pindyck.min_price) + ",")
    jpush(ind + "    " + jquote("price_min_time") + ": " + jnum(p.pindyck.price_min_time) + ",")
    jpush(ind + "    " + jquote("terminal_price") + ": " + jnum(p.pindyck.terminal_price) + ",")
    jpush(ind + "    " + jquote("is_u_shaped_price") + ": " + jbool(p.pindyck.is_u_shaped_price) + ",")
    jpush(ind + "    " + jquote("cumulative_discoveries") + ": " + jnum(p.pindyck.cumulative_discoveries) + ",")
    jpush(ind + "    " + jquote("present_value") + ": " + jnum(p.pindyck.present_value) + ",")
    jpush(ind + "    " + jquote("bvp_residual_norm") + ": " + jnum(p.pindyck.bvp_residual_norm))
    jpush(ind + "  },")

    jpush(ind + "  " + jquote("real_options") + ": {")
    jpush(ind + "    " + jquote("beta1") + ": " + jnum(p.real_options.beta1) + ",")
    jpush(ind + "    " + jquote("beta2") + ": " + jnum(p.real_options.beta2) + ",")
    jpush(ind + "    " + jquote("root1_residual") + ": " + jnum(p.real_options.root1_residual) + ",")
    jpush(ind + "    " + jquote("root2_residual") + ": " + jnum(p.real_options.root2_residual) + ",")
    jpush(ind + "    " + jquote("entry_trigger") + ": " + jnum(p.real_options.entry_trigger) + ",")
    jpush(ind + "    " + jquote("marshallian_trigger") + ": " + jnum(p.real_options.marshallian_trigger) + ",")
    jpush(ind + "    " + jquote("option_multiplier") + ": " + jnum(p.real_options.option_multiplier) + ",")
    jpush(ind + "    " + jquote("d_trigger_d_sigma") + ": " + jnum(p.real_options.d_trigger_d_sigma) + ",")
    jpush(ind + "    " + jquote("perm_entry_trigger") + ": " + jnum(p.real_options.perm_entry_trigger) + ",")
    jpush(ind + "    " + jquote("perm_exit_trigger") + ": " + jnum(p.real_options.perm_exit_trigger) + ",")
    jpush(ind + "    " + jquote("perm_residual_norm") + ": " + jnum(p.real_options.perm_residual_norm) + ",")
    jpush(ind + "    " + jquote("dixit1989_entry_trigger") + ": " + jnum(p.real_options.dixit1989_entry_trigger) + ",")
    jpush(ind + "    " + jquote("dixit1989_exit_trigger") + ": " + jnum(p.real_options.dixit1989_exit_trigger) + ",")
    jpush(ind + "    " + jquote("dixit1989_residual_norm") + ": " + jnum(p.real_options.dixit1989_residual_norm) + ",")
    jpush(ind + "    " + jquote("hyst_abandon_trigger") + ": " + jnum(p.real_options.hyst_abandon_trigger) + ",")
    jpush(ind + "    " + jquote("hyst_mothball_trigger") + ": " + jnum(p.real_options.hyst_mothball_trigger) + ",")
    jpush(ind + "    " + jquote("hyst_reactivate_trigger") + ": " + jnum(p.real_options.hyst_reactivate_trigger) + ",")
    jpush(ind + "    " + jquote("hyst_invest_trigger") + ": " + jnum(p.real_options.hyst_invest_trigger) + ",")
    jpush(ind + "    " + jquote("hyst_residual_norm") + ": " + jnum(p.real_options.hyst_residual_norm))
    jpush(ind + "  },")

    jpush(ind + "  " + jquote("pde") + ": {")
    jpush(ind + "    " + jquote("ss_entry_trigger") + ": " + jnum(p.pde.ss_entry_trigger) + ",")
    jpush(ind + "    " + jquote("ss_entry_rel_err") + ": " + jnum(p.pde.ss_entry_rel_err) + ",")
    jpush(ind + "    " + jquote("ss_entry_residual") + ": " + jnum(p.pde.ss_entry_residual) + ",")
    jpush(ind + "    " + jquote("ss_abandon_trigger") + ": " + jnum(p.pde.ss_abandon_trigger) + ",")
    jpush(ind + "    " + jquote("ss_abandon_rel_err") + ": " + jnum(p.pde.ss_abandon_rel_err) + ",")
    jpush(ind + "    " + jquote("ss_abandon_residual") + ": " + jnum(p.pde.ss_abandon_residual) + ",")
    jpush(ind + "    " + jquote("cn_200x1000_trigger") + ": " + jnum(p.pde.cn_200x1000_trigger) + ",")
    jpush(ind + "    " + jquote("cn_200x1000_rel_err") + ": " + jnum(p.pde.cn_200x1000_rel_err) + ",")
    jpush(ind + "    " + jquote("cn_max_lcp_residual") + ": " + jnum(p.pde.cn_max_lcp_residual))
    jpush(ind + "  },")

    jpush(ind + "  " + jquote("lsmc") + ": {")
    jpush(ind + "    " + jquote("spot0") + ": " + jnum(p.lsmc.spot0) + ",")
    jpush(ind + "    " + jquote("european_call_exact") + ": " + jnum(p.lsmc.european_call_exact) + ",")
    jpush(ind + "    " + jquote("american_in_sample") + ": " + jnum(p.lsmc.american_in_sample) + ",")
    jpush(ind + "    " + jquote("se_in_sample") + ": " + jnum(p.lsmc.se_in_sample) + ",")
    jpush(ind + "    " + jquote("american_out_of_sample") + ": " + jnum(p.lsmc.american_out_of_sample) + ",")
    jpush(ind + "    " + jquote("se_out_of_sample") + ": " + jnum(p.lsmc.se_out_of_sample) + ",")
    jpush(ind + "    " + jquote("exercise_fraction") + ": " + jnum(p.lsmc.exercise_fraction) + ",")
    jpush(ind + "    " + jquote("mean_exercise_time") + ": " + jnum(p.lsmc.mean_exercise_time) + ",")
    jpush(ind + "    " + jquote("n_paths_used") + ": " + jint(p.lsmc.n_paths_used))
    jpush(ind + "  },")

    jpush(ind + "  " + jquote("salant") + ": {")
    jpush(ind + "    " + jquote("t_phase0") + ": " + jnum(p.salant.t_phase0) + ",")
    jpush(ind + "    " + jquote("t_fringe_exhaustion") + ": " + jnum(p.salant.t_fringe_exhaustion) + ",")
    jpush(ind + "    " + jquote("t_cartel_exhaustion") + ": " + jnum(p.salant.t_cartel_exhaustion) + ",")
    jpush(ind + "    " + jquote("competitive_exhaustion") + ": " + jnum(p.salant.competitive_exhaustion) + ",")
    jpush(ind + "    " + jquote("monopoly_exhaustion") + ": " + jnum(p.salant.monopoly_exhaustion) + ",")
    jpush(ind + "    " + jquote("lambda_fringe") + ": " + jnum(p.salant.lambda_fringe) + ",")
    jpush(ind + "    " + jquote("lambda_cartel") + ": " + jnum(p.salant.lambda_cartel) + ",")
    jpush(ind + "    " + jquote("initial_price_nash") + ": " + jnum(p.salant.initial_price_nash) + ",")
    jpush(ind + "    " + jquote("initial_price_comp") + ": " + jnum(p.salant.initial_price_comp) + ",")
    jpush(ind + "    " + jquote("initial_price_mon") + ": " + jnum(p.salant.initial_price_mon) + ",")
    jpush(ind + "    " + jquote("fringe_npv") + ": " + jnum(p.salant.fringe_npv) + ",")
    jpush(ind + "    " + jquote("cartel_npv") + ": " + jnum(p.salant.cartel_npv) + ",")
    jpush(ind + "    " + jquote("total_welfare") + ": " + jnum(p.salant.total_welfare) + ",")
    jpush(ind + "    " + jquote("residual_norm") + ": " + jnum(p.salant.residual_norm))
    jpush(ind + "  },")

    jpush(ind + "  " + jquote("empirical") + ": {")
    jpush(ind + "    " + jquote("gbm_alpha") + ": " + jnum(p.empirical.gbm_alpha) + ",")
    jpush(ind + "    " + jquote("gbm_sigma") + ": " + jnum(p.empirical.gbm_sigma) + ",")
    jpush(ind + "    " + jquote("gbm_se_alpha") + ": " + jnum(p.empirical.gbm_se_alpha) + ",")
    jpush(ind + "    " + jquote("gbm_se_sigma") + ": " + jnum(p.empirical.gbm_se_sigma) + ",")
    jpush(ind + "    " + jquote("gbm_boot_se_sigma") + ": " + jnum(p.empirical.gbm_boot_se_sigma) + ",")
    jpush(ind + "    " + jquote("gbm_log_likelihood") + ": " + jnum(p.empirical.gbm_log_likelihood) + ",")
    jpush(ind + "    " + jquote("ou") + ": {")
    if (p.empirical.ou.stationary) {
        jpush(ind + "      " + jquote("stationary") + ": true,")
        jpush(ind + "      " + jquote("kappa") + ": " + jnum(p.empirical.ou.kappa) + ",")
        jpush(ind + "      " + jquote("theta") + ": " + jnum(p.empirical.ou.theta) + ",")
        jpush(ind + "      " + jquote("sigma") + ": " + jnum(p.empirical.ou.sigma) + ",")
        jpush(ind + "      " + jquote("se_kappa") + ": " + jnum(p.empirical.ou.se_kappa) + ",")
        jpush(ind + "      " + jquote("se_theta") + ": " + jnum(p.empirical.ou.se_theta) + ",")
        jpush(ind + "      " + jquote("se_sigma") + ": " + jnum(p.empirical.ou.se_sigma) + ",")
        jpush(ind + "      " + jquote("log_likelihood") + ": " + jnum(p.empirical.ou.log_likelihood) + ",")
        jpush(ind + "      " + jquote("half_life_years") + ": " + jnum(p.empirical.ou.half_life_years))
    }
    else {
        jpush(ind + "      " + jquote("stationary") + ": false")
    }
    jpush(ind + "    },")
    jpush(ind + "    " + jquote("ss_kappa") + ": " + jnum(p.empirical.ss_kappa) + ",")
    jpush(ind + "    " + jquote("ss_mu_xi") + ": " + jnum(p.empirical.ss_mu_xi) + ",")
    jpush(ind + "    " + jquote("ss_sigma_chi") + ": " + jnum(p.empirical.ss_sigma_chi) + ",")
    jpush(ind + "    " + jquote("ss_sigma_xi") + ": " + jnum(p.empirical.ss_sigma_xi) + ",")
    jpush(ind + "    " + jquote("ss_rho_chi_xi") + ": " + jnum(p.empirical.ss_rho_chi_xi) + ",")
    jpush(ind + "    " + jquote("ss_log_likelihood") + ": " + jnum(p.empirical.ss_log_likelihood) + ",")
    jpush(ind + "    " + jquote("mr_intercept") + ": " + jnum(p.empirical.mr_intercept) + ",")
    jpush(ind + "    " + jquote("mr_slope_beta") + ": " + jnum(p.empirical.mr_slope_beta) + ",")
    jpush(ind + "    " + jquote("mr_se_classical") + ": " + jnum(p.empirical.mr_se_classical) + ",")
    jpush(ind + "    " + jquote("mr_se_hc1") + ": " + jnum(p.empirical.mr_se_hc1) + ",")
    jpush(ind + "    " + jquote("mr_se_newey_west") + ": " + jnum(p.empirical.mr_se_newey_west) + ",")
    jpush(ind + "    " + jquote("mr_se_cluster") + ": " + jnum(p.empirical.mr_se_cluster) + ",")
    jpush(ind + "    " + jquote("mr_t_stat_hac") + ": " + jnum(p.empirical.mr_t_stat_hac) + ",")
    jpush(ind + "    " + jquote("mr_p_value_hac") + ": " + jnum(p.empirical.mr_p_value_hac) + ",")
    jpush(ind + "    " + jquote("mr_r_squared") + ": " + jnum(p.empirical.mr_r_squared) + ",")
    jpush(ind + "    " + jquote("lr_ou_vs_ss_stat") + ": " + jnum(p.empirical.lr_ou_vs_ss_stat) + ",")
    jpush(ind + "    " + jquote("lr_ou_vs_ss_p_value") + ": " + jnum(p.empirical.lr_ou_vs_ss_p_value) + ",")
    jpush(ind + "    " + jquote("kalman_ljung_box_q12") + ": " + jnum(p.empirical.kalman_ljung_box_q12) + ",")
    jpush(ind + "    " + jquote("kalman_jarque_bera") + ": " + jnum(p.empirical.kalman_jarque_bera) + ",")
    jpush(ind + "    " + jquote("kalman_durbin_watson") + ": " + jnum(p.empirical.kalman_durbin_watson))
    jpush(ind + "  },")

    jpush(ind + "  " + jquote("elapsed_ms") + ": " + jnum(p.elapsed_ms))
    jpush(ind + "}" + (trailing_comma ? "," : ""))
}

void jpush_bench_block(string scalar ind, string scalar key, struct BenchSuiteOut scalar b, real scalar trailing_comma)
{
    real scalar i
    string scalar arr_line
    jpush(ind + jquote(key) + ": {")
    jpush(ind + "  " + jquote("input") + ": " + jquote(b.input_path) + ",")
    jpush(ind + "  " + jquote("runs") + ": " + jint(b.runs) + ",")
    jpush(ind + "  " + jquote("lsmc_paths") + ": " + jint(b.lsmc_paths) + ",")
    jpush(ind + "  " + jquote("cold_elapsed_ms") + ": " + jnum(b.cold_elapsed_ms) + ",")
    arr_line = "["
    for (i = 1; i <= rows(b.warm_runs_ms); i++) {
        arr_line = arr_line + (i > 1 ? ", " : "") + jnum(b.warm_runs_ms[i])
    }
    arr_line = arr_line + "]"
    jpush(ind + "  " + jquote("warm_runs_ms") + ": " + arr_line + ",")
    jpush(ind + "  " + jquote("median_warm_ms") + ": " + jnum(b.median_warm_ms) + ",")
    jpush(ind + "  " + jquote("hotelling_ms") + ": " + jnum(b.hotelling_ms) + ",")
    jpush(ind + "  " + jquote("pde_ms") + ": " + jnum(b.pde_ms) + ",")
    jpush(ind + "  " + jquote("lsmc_ms") + ": " + jnum(b.lsmc_ms) + ",")
    jpush(ind + "  " + jquote("salant_ms") + ": " + jnum(b.salant_ms) + ",")
    jpush(ind + "  " + jquote("empirical_ms") + ": " + jnum(b.empirical_ms) + ",")
    jpush(ind + "  " + jquote("hotelling_chebyshev_rent_rel_err") + ": " + jnum(b.hotelling_chebyshev_rent_rel_err) + ",")
    jpush(ind + "  " + jquote("hotelling_100p_vfi_pv") + ": " + jnum(b.hotelling_100p_vfi_pv) + ",")
    jpush(ind + "  " + jquote("dixit_pindyck_trigger") + ": " + jnum(b.dixit_pindyck_trigger) + ",")
    jpush(ind + "  " + jquote("pde_steady_state_rel_err") + ": " + jnum(b.pde_steady_state_rel_err) + ",")
    jpush(ind + "  " + jquote("pde_200x1000_cn_trigger") + ": " + jnum(b.pde_200x1000_cn_trigger) + ",")
    jpush(ind + "  " + jquote("lsmc_50k_in_sample") + ": " + jnum(b.lsmc_50k_in_sample) + ",")
    jpush(ind + "  " + jquote("lsmc_50k_se") + ": " + jnum(b.lsmc_50k_se) + ",")
    jpush(ind + "  " + jquote("lsmc_50k_out_of_sample") + ": " + jnum(b.lsmc_50k_out_of_sample) + ",")
    jpush(ind + "  " + jquote("salant_residual_norm") + ": " + jnum(b.salant_residual_norm) + ",")
    jpush(ind + "  " + jquote("empirical_series") + ": " + jquote(b.empirical_series) + ",")
    jpush(ind + "  " + jquote("empirical_obs") + ": " + jint(b.empirical_obs) + ",")
    jpush(ind + "  " + jquote("empirical_gbm_sigma") + ": " + jnum(b.empirical_gbm_sigma) + ",")
    jpush(ind + "  " + jquote("empirical_ou_kappa") + ": " + jnum(b.empirical_ou_kappa))
    jpush(ind + "}" + (trailing_comma ? "," : ""))
}

void flush_json_to_locals()
{
    external string colvector _JBUF
    external real scalar _JPOS
    real scalar i
    for (i = 1; i <= _JPOS; i++) {
        st_local("jl_" + strofreal(i), _JBUF[i])
    }
    st_numscalar("_J_NLINES", _JPOS)
}
end

* ---------------------------------------------------------------------------
* Built-In Stata Data Preparation & Econometric Regressions (OLS/HC1/NW/Cluster)
* ---------------------------------------------------------------------------
capture program drop prepare_active_series
program define prepare_active_series
    syntax [, FULLOLS]
    quietly {
        capture confirm variable commodity freq unit date value
        if _rc == 0 {
            count if commodity == "Tin"
            if r(N) > 0 {
                keep if commodity == "Tin"
            }
            else {
                sort commodity date
                local first_comm = commodity[1]
                keep if commodity == "`first_comm'"
            }
            local cur_comm = commodity[1]
            local cur_unit = unit[1]
            local cur_freq = lower(strtrim(freq[1]))
            gen double _p_val = value
        }
        else {
            local pcol ""
            foreach c in value price spot close y {
                capture confirm variable `c'
                if _rc == 0 & "`pcol'" == "" {
                    local pcol "`c'"
                }
            }
            if "`pcol'" == "" {
                display as error "CSV lacks Pink Sheet schema or price column"
                exit 198
            }
            gen double _p_val = `pcol'
            local cur_comm "`pcol'"
            local cur_unit "price_units"
            local cur_freq "custom"
            capture confirm variable date
            if _rc != 0 {
                gen str12 date = string(_n)
            }
        }

        keep if _p_val > 0 & !missing(_p_val)
        sort date

        local dt_yrs = 1.0 / 12.0
        if "`cur_freq'" == "monthly" | "`cur_freq'" == "m" {
            local dt_yrs = 1.0 / 12.0
        }
        else if "`cur_freq'" == "quarterly" | "`cur_freq'" == "q" {
            local dt_yrs = 0.25
        }
        else if "`cur_freq'" == "annual" | "`cur_freq'" == "yearly" | "`cur_freq'" == "a" | "`cur_freq'" == "y" {
            local dt_yrs = 1.0
        }
        else if "`cur_freq'" == "weekly" | "`cur_freq'" == "w" {
            local dt_yrs = 1.0 / 52.0
        }
        else if "`cur_freq'" == "daily" | "`cur_freq'" == "d" {
            local dt_yrs = 1.0 / 252.0
        }

        mata: set_series_meta(st_local("cur_comm"), st_local("cur_unit"), st_local("cur_freq"))
        scalar _cur_dt_years = `dt_yrs'

        if "`fullols'" != "" {
            gen double _y = ln(_p_val)
            gen long _t = _n
            tsset _t
            gen double _y_lag = L._y
            gen double _dy = D._y
            gen byte _yr_ok = regexm(date, "^[0-9][0-9][0-9][0-9]")
            count if !_yr_ok
            local bad_dates = r(N)
            gen long _decade = floor(real(substr(date, 1, 4)) / 10) if _yr_ok

            preserve
            keep if _t > 1
            count
            local n_ret = r(N)
            local nw_lags = max(1, min(`n_ret' - 2, floor(4 * (`n_ret' / 100)^(2/9))))

            regress _dy _y_lag
            scalar _mr_intercept = _b[_cons]
            scalar _mr_slope_beta = _b[_y_lag]
            scalar _mr_se_classical = _se[_y_lag]
            scalar _mr_r_squared = e(r2)

            regress _dy _y_lag, vce(robust)
            scalar _mr_se_hc1 = _se[_y_lag]

            newey _dy _y_lag, lag(`nw_lags')
            scalar _mr_se_newey_west = _se[_y_lag]
            scalar _mr_t_stat_hac = _b[_y_lag] / _se[_y_lag]
            scalar _mr_p_value_hac = 2.0 * ttail(e(df_r), abs(_b[_y_lag] / _se[_y_lag]))

            scalar _mr_se_cluster = .
            if `bad_dates' == 0 {
                tab _decade
                if r(r) >= 2 {
                    regress _dy _y_lag, vce(cluster _decade)
                    scalar _mr_se_cluster = _se[_y_lag]
                }
            }

            /* Built-in Stata AR(1) check for 1-factor OU */
            regress _y _y_lag
            scalar _stata_ou_phi = _b[_y_lag]
            restore
        }
        else {
            scalar _mr_intercept = .
            scalar _mr_slope_beta = .
            scalar _mr_se_classical = .
            scalar _mr_se_hc1 = .
            scalar _mr_se_newey_west = .
            scalar _mr_se_cluster = .
            scalar _mr_t_stat_hac = .
            scalar _mr_p_value_hac = .
            scalar _mr_r_squared = .
        }
    }
end

* ---------------------------------------------------------------------------
* Execution: Stage 1 (parity.csv)
* ---------------------------------------------------------------------------
local lsmc_paths = 50000

timer on 1
import delimited using "benchmarks/data/parity.csv", clear
prepare_active_series, fullols
mata:
_P_SER = capture_series_from_stata()
_P_PAR = run_parity_suite("benchmarks/data/parity.csv", _P_SER, `lsmc_paths')
end
timer off 1
quietly timer list 1
local parity_ms = r(t1) * 1000.0

* Timed benchmark suite on parity.csv (1 cold + 1 warm pass)
timer clear 11
timer on 11
import delimited using "benchmarks/data/parity.csv", clear
prepare_active_series
timer off 11
quietly timer list 11
local pb_io_cold = r(t11) * 1000.0
mata:
_PB_SER = capture_series_from_stata()
_PB_COLD = run_single_bench_pass(_PB_SER, `lsmc_paths', `pb_io_cold')
end

timer clear 12
timer on 12
import delimited using "benchmarks/data/parity.csv", clear
prepare_active_series
timer off 12
quietly timer list 12
local pb_io_warm = r(t12) * 1000.0
mata:
_PB_SER = capture_series_from_stata()
_PB_WARM = run_single_bench_pass(_PB_SER, `lsmc_paths', `pb_io_warm')

_PB_SUITE = make_bench_suite(
    "benchmarks/data/parity.csv", 1, `lsmc_paths', _PB_COLD.total_ms,
    J(1, 1, _PB_WARM.total_ms), J(1, 1, _PB_WARM.hotelling_ms), J(1, 1, _PB_WARM.pde_ms),
    J(1, 1, _PB_WARM.lsmc_ms), J(1, 1, _PB_WARM.salant_ms), J(1, 1, _PB_WARM.empirical_ms), _PB_WARM
)
end

* ---------------------------------------------------------------------------
* Execution: Stage 2 (scale.csv)
* ---------------------------------------------------------------------------
timer on 2
import delimited using "benchmarks/data/scale.csv", clear
local scale_n = _N
prepare_active_series, fullols
mata:
_S_SER = capture_series_from_stata()
_S_PAR = run_parity_suite("benchmarks/data/scale.csv", _S_SER, `lsmc_paths')
end

timer clear 20
timer on 20
import delimited using "benchmarks/data/scale.csv", clear
prepare_active_series
timer off 20
quietly timer list 20
local sb_io_cold = r(t20) * 1000.0
mata:
_SB_SER = capture_series_from_stata()
_SB_COLD = run_single_bench_pass(_SB_SER, `lsmc_paths', `sb_io_cold')
end

local target_runs = 3
local actual_runs = 0
mata:
_SB_TOTALS = J(3, 1, 0.0)
_SB_HOT = J(3, 1, 0.0)
_SB_PDE = J(3, 1, 0.0)
_SB_LSMC = J(3, 1, 0.0)
_SB_SAL = J(3, 1, 0.0)
_SB_EMP = J(3, 1, 0.0)
end

forvalues r = 1/`target_runs' {
    if (`r' == 2 & `actual_runs' == 1) {
        mata: st_local("_r1_sec", strofreal(_SB_TOTALS[1] / 1000.0))
        if (`_r1_sec' > 15.0) {
            continue, break
        }
    }
    else if (`r' == 3 & `actual_runs' == 2) {
        mata: st_local("_r12_sec", strofreal((_SB_TOTALS[1] + _SB_TOTALS[2]) / 1000.0))
        if (`_r12_sec' > 30.0) {
            continue, break
        }
    }

    local tid = 20 + `r'
    timer clear `tid'
    timer on `tid'
    import delimited using "benchmarks/data/scale.csv", clear
    prepare_active_series
    timer off `tid'
    quietly timer list `tid'
    local sb_io_w = r(t`tid') * 1000.0
    mata: _SB_SER = capture_series_from_stata(); _SB_REF = run_single_bench_pass(_SB_SER, `lsmc_paths', `sb_io_w'); _SB_TOTALS[`r'] = _SB_REF.total_ms; _SB_HOT[`r'] = _SB_REF.hotelling_ms; _SB_PDE[`r'] = _SB_REF.pde_ms; _SB_LSMC[`r'] = _SB_REF.lsmc_ms; _SB_SAL[`r'] = _SB_REF.salant_ms; _SB_EMP[`r'] = _SB_REF.empirical_ms
    local actual_runs = `actual_runs' + 1
}

timer off 2
quietly timer list 2
local scale_total_ms = r(t2) * 1000.0

if `actual_runs' < `target_runs' {
    local scale_note "Uncapped 10,000 rows in scale.csv, 100p Hotelling VFI, 200x1000 CN PDE, 50,000 LSMC + 20,000 OOS; warm runs capped from 3 to `actual_runs' to stay within 60s timeout."
}
else {
    local scale_note "Uncapped: full 10,000 rows in scale.csv, 100p Hotelling VFI, 200x1000 CN PDE, 50,000 LSMC + 20,000 OOS paths (1 cold + 3 warm runs)."
}

local st_ver = strtrim("`c(stata_version)'")
local st_ed = strtrim("`c(edition_real)'")

mata:
_SB_TOTALS = _SB_TOTALS[1..`actual_runs']
_SB_HOT = _SB_HOT[1..`actual_runs']
_SB_PDE = _SB_PDE[1..`actual_runs']
_SB_LSMC = _SB_LSMC[1..`actual_runs']
_SB_SAL = _SB_SAL[1..`actual_runs']
_SB_EMP = _SB_EMP[1..`actual_runs']

_SB_SUITE = make_bench_suite(
    "benchmarks/data/scale.csv", `actual_runs', `lsmc_paths', _SB_COLD.total_ms,
    _SB_TOTALS, _SB_HOT, _SB_PDE, _SB_LSMC, _SB_SAL, _SB_EMP, _SB_REF
)

jinit()
jpush("{")
jpush("  " + jquote("engine") + ": " + jquote("StataNow 19.5 SE") + ",")
jpush("  " + jquote("stata_version") + ": " + jquote(st_local("st_ver") + " " + st_local("st_ed")) + ",")
jpush("  " + jquote("parity_ms") + ": " + jnum(`parity_ms') + ",")
jpush("  " + jquote("scale_ms_median") + ": " + jnum(_SB_SUITE.median_warm_ms) + ",")
_arr_sc = "["
for (_si = 1; _si <= rows(_SB_TOTALS); _si++) {
    _arr_sc = _arr_sc + (_si > 1 ? ", " : "") + jnum(_SB_TOTALS[_si])
}
_arr_sc = _arr_sc + "]"
jpush("  " + jquote("scale_runs_ms") + ": " + _arr_sc + ",")
jpush("  " + jquote("scale_n") + ": " + jint(`scale_n') + ",")
jpush("  " + jquote("scale_total_ms") + ": " + jnum(`scale_total_ms') + ",")
jpush("  " + jquote("scale_note") + ": " + jquote(st_local("scale_note")) + ",")
jpush_parity_block("  ", "parity_metrics", _P_PAR, 1)
jpush_parity_block("  ", "parity", _P_PAR, 1)
jpush_bench_block("  ", "parity_bench", _PB_SUITE, 1)
jpush_parity_block("  ", "scale_parity", _S_PAR, 1)
jpush_bench_block("  ", "scale_bench", _SB_SUITE, 0)
jpush("}")
flush_json_to_locals()
end

* ---------------------------------------------------------------------------
* Emit Clean Valid JSON to benchmarks/stata_results.json via Stata file open
* ---------------------------------------------------------------------------
capture file close fh
file open fh using "benchmarks/stata_results.json", write replace
local n_json = scalar(_J_NLINES)
quietly forvalues i = 1/`n_json' {
    file write fh `"`macval(jl_`i')'"' _n
}
file close fh

display as text "StataNow 19.5 SE benchmark complete:"
display as text "  parity_ms        = " %12.3f `parity_ms'
display as text "  scale_total_ms   = " %12.3f `scale_total_ms'
mata: printf("  scale_ms_median  = %12.3f\n", _SB_SUITE.median_warm_ms)

exit, clear
