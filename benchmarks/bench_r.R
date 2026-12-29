#!/usr/bin/env Rscript
# Independent R reference oracle and benchmark for hotelling-rs.
#
# Uses ONLY installed packages on the benchmark host:
#   base, stats, utils, Matrix, data.table (zero install.packages(), zero jsonlite).
#
# Implements the full specification from docs/MATH_SPEC.md matching
# benchmarks/bench_python.py:
#   1. Hotelling (1931) analytical, backward-time RK4 BVP, Chebyshev-Lobatto HJB
#      collocation, and 100-period discrete-time Bellman VFI (PCHIP + vectorized
#      golden-section search).
#   2. Pindyck (1978) 4D Hermite-Simpson collocation BVP with Matrix::sparseMatrix
#      Newton-Raphson and adaptive horizon continuation on a cosine-clustered mesh.
#   3. Dixit-Pindyck (1994) analytical GBM triggers (Vieta roots, perpetual entry,
#      permanent exit, Dixit 1989 reversible switching, full 4-trigger hysteresis).
#   4. Free-boundary PDEs: Chebyshev moving-boundary steady-state elliptic PDE
#      (entry & abandon) and Crank-Nicolson 200x1000 with Rannacher smoothing &
#      Brennan-Schwartz direct tridiagonal LCP.
#   5. 2-factor Schwartz-Smith (2000) exact European call and vectorized antithetic
#      Longstaff-Schwartz Monte Carlo (Chebyshev total-degree-3 basis + OOS check).
#   6. Salant (1976) OPEC dominant-firm competitive-fringe open-loop Nash equilibrium.
#   7. Empirical Pink Sheet calibration: GBM MLE, 1F OU exact Gaussian AR(1) MLE
#      with analytical observed Hessian SEs, 2F Schwartz-Smith Joseph-form Kalman
#      filter MLE, mean-reversion OLS (Classical / HC1 / Newey-West / Cluster SEs),
#      LR test, Ljung-Box Q(12) / Jarque-Bera / Durbin-Watson diagnostics, and
#      Politis-Romano stationary block bootstrap.

suppressPackageStartupMessages({
  library(Matrix)
  library(data.table)
})

SEED <- 42L
TOTAL_RUNTIME_CAP_MS <- 55000.0
SINGLE_RUN_SKIP_MULTI_MS <- 15000.0

# =============================================================================
# 0. CLI, Paths, JSON Encoder & Numerical Helpers
# =============================================================================

repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE)
    return(normalizePath(file.path(dirname(script_path), ".."), mustWork = FALSE))
  }
  if (file.exists("benchmarks/data/parity.csv")) {
    return(normalizePath(getwd(), mustWork = FALSE))
  }
  if (file.exists("data/parity.csv")) {
    return(normalizePath(file.path(getwd(), ".."), mustWork = FALSE))
  }
  normalizePath(getwd(), mustWork = FALSE)
}

parse_cli_args <- function(args, root) {
  data_dir <- file.path(root, "benchmarks", "data")
  cfg <- list(
    parity_csv = file.path(data_dir, "parity.csv"),
    scale_csv = file.path(data_dir, "scale.csv"),
    output = file.path(root, "benchmarks", "r_results.json"),
    runs = 3L,
    paths = 50000L
  )
  i <- 1L
  n <- length(args)
  while (i <= n) {
    key <- args[i]
    if (key == "--parity-csv" && i < n) {
      cfg$parity_csv <- args[i + 1L]
      i <- i + 2L
    } else if (key == "--scale-csv" && i < n) {
      cfg$scale_csv <- args[i + 1L]
      i <- i + 2L
    } else if (key == "--output" && i < n) {
      cfg$output <- args[i + 1L]
      i <- i + 2L
    } else if (key == "--runs" && i < n) {
      cfg$runs <- as.integer(args[i + 1L])
      i <- i + 2L
    } else if (key == "--paths" && i < n) {
      cfg$paths <- as.integer(args[i + 1L])
      i <- i + 2L
    } else {
      i <- i + 1L
    }
  }
  cfg
}

json_escape <- function(s) {
  s <- gsub("\\\\", "\\\\\\\\", s)
  s <- gsub("\"", "\\\\\"", s)
  s <- gsub("\n", "\\\\n", s)
  s <- gsub("\r", "\\\\r", s)
  s <- gsub("\t", "\\\\t", s)
  paste0("\"", s, "\"")
}

as_json_array <- function(x) {
  structure(x, class = "json_array")
}

to_json <- function(x, indent = 0L) {
  pad <- paste(rep("  ", indent), collapse = "")
  pad_in <- paste(rep("  ", indent + 1L), collapse = "")

  if (is.null(x)) {
    return("null")
  }
  if (inherits(x, "json_array")) {
    vals <- unclass(x)
    if (length(vals) == 0L) {
      return("[]")
    }
    encoded <- vapply(vals, function(v) to_json(v, indent + 1L), character(1L))
    return(paste0("[", paste(encoded, collapse = ", "), "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (!is.null(nms)) {
      if (length(x) == 0L) {
        return("{}")
      }
      entries <- vapply(seq_along(x), function(k) {
        paste0(pad_in, json_escape(nms[k]), ": ", to_json(x[[k]], indent + 1L))
      }, character(1L))
      return(paste0("{\n", paste(entries, collapse = ",\n"), "\n", pad, "}"))
    } else {
      if (length(x) == 0L) {
        return("[]")
      }
      entries <- vapply(x, function(v) to_json(v, indent + 1L), character(1L))
      return(paste0("[", paste(entries, collapse = ", "), "]"))
    }
  }
  if (is.logical(x)) {
    if (length(x) == 1L) {
      if (is.na(x)) return("null")
      return(if (isTRUE(x)) "true" else "false")
    }
    encoded <- vapply(x, function(v) if (is.na(v)) "null" else if (isTRUE(v)) "true" else "false", character(1L))
    return(paste0("[", paste(encoded, collapse = ", "), "]"))
  }
  if (is.integer(x)) {
    if (length(x) == 1L) {
      if (is.na(x)) return("null")
      return(sprintf("%d", x))
    }
    encoded <- vapply(x, function(v) if (is.na(v)) "null" else sprintf("%d", v), character(1L))
    return(paste0("[", paste(encoded, collapse = ", "), "]"))
  }
  if (is.numeric(x)) {
    if (length(x) == 1L) {
      if (!is.finite(x)) return("null")
      return(sprintf("%.17g", x))
    }
    encoded <- vapply(x, function(v) if (!is.finite(v)) "null" else sprintf("%.17g", v), character(1L))
    return(paste0("[", paste(encoded, collapse = ", "), "]"))
  }
  if (is.character(x)) {
    if (length(x) == 1L) {
      if (is.na(x)) return("null")
      return(json_escape(x))
    }
    encoded <- vapply(x, function(v) if (is.na(v)) "null" else json_escape(v), character(1L))
    return(paste0("[", paste(encoded, collapse = ", "), "]"))
  }
  stop(sprintf("Unsupported type for JSON encoding: %s", paste(class(x), collapse = "/")))
}

one_minus_exp_over_x <- function(u) {
  small <- abs(u) < 1e-5
  safe <- ifelse(small, 1.0, u)
  ifelse(
    small,
    1.0 - 0.5 * u + (u * u) / 6.0 - (u * u * u) / 24.0 + (u^4) / 120.0,
    -expm1(-safe) / safe
  )
}

gauss_legendre <- function(n) {
  if (n == 1L) {
    return(list(x = 0.0, w = 2.0))
  }
  k <- seq_len(n - 1L)
  beta <- k / sqrt(4.0 * k * k - 1.0)
  mat <- matrix(0.0, n, n)
  idx <- cbind(k, k + 1L)
  mat[idx] <- beta
  mat[idx[, c(2L, 1L), drop = FALSE]] <- beta
  ev <- eigen(mat, symmetric = TRUE)
  ord <- order(ev$values)
  list(x = ev$values[ord], w = 2.0 * (ev$vectors[1L, ord]^2))
}

infer_dt_years <- function(freq) {
  f <- tolower(trimws(freq))
  if (f %in% c("monthly", "m")) return(1.0 / 12.0)
  if (f %in% c("quarterly", "q")) return(0.25)
  if (f %in% c("annual", "yearly", "a", "y")) return(1.0)
  if (f %in% c("weekly", "w")) return(1.0 / 52.0)
  if (f %in% c("daily", "d")) return(1.0 / 252.0)
  1.0 / 12.0
}

load_pinksheet_series <- function(path, commodity = NULL, dt_override = NULL) {
  if (!file.exists(path)) {
    stop(sprintf("Input CSV not found: %s", path))
  }
  dt <- data.table::fread(path, showProgress = FALSE)
  orig_names <- names(dt)
  low_names <- tolower(trimws(orig_names))
  data.table::setnames(dt, orig_names, low_names)

  req_ps <- c("freq", "variant", "date", "commodity", "unit", "value")
  if (all(req_ps %in% low_names)) {
    avail <- sort(unique(trimws(as.character(dt$commodity))))
    avail <- avail[nzchar(avail)]
    chosen <- if (!is.null(commodity)) {
      commodity
    } else if ("Tin" %in% avail) {
      "Tin"
    } else {
      avail[1L]
    }
    sub <- dt[trimws(as.character(dt$commodity)) == chosen]
    if (nrow(sub) == 0L) {
      stop(sprintf("Commodity '%s' not found in %s", chosen, path))
    }
    dates_chr <- as.character(sub$date)
    ord <- order(dates_chr)
    sub <- sub[ord]
    dates_chr <- dates_chr[ord]
    prices <- as.numeric(sub$value)
    unit <- as.character(sub$unit[1L])
    freq <- as.character(sub$freq[1L])
    dt_years <- if (!is.null(dt_override)) as.numeric(dt_override) else infer_dt_years(freq)
    return(list(
      commodity = chosen,
      unit = unit,
      freq = freq,
      dates = dates_chr,
      prices = prices,
      dt_years = dt_years
    ))
  }

  price_cands <- c("value", "price", "spot", "close", "y")
  price_col <- price_cands[price_cands %in% low_names][1L]
  if (is.na(price_col)) {
    stop(sprintf("CSV %s lacks Pink Sheet schema or price column", path))
  }
  raw_p <- as.numeric(dt[[price_col]])
  keep <- is.finite(raw_p) & (raw_p > 0.0)
  dates_chr <- if ("date" %in% low_names) as.character(dt$date[keep]) else as.character(seq_len(sum(keep)) - 1L)
  list(
    commodity = if (!is.null(commodity)) commodity else price_col,
    unit = "price_units",
    freq = "custom",
    dates = dates_chr,
    prices = raw_p[keep],
    dt_years = if (!is.null(dt_override)) as.numeric(dt_override) else 1.0 / 12.0
  )
}

decade_clusters_from_dates <- function(dates) {
  if (length(dates) == 0L || !all(grepl("^[0-9]{4}", dates))) {
    return(NULL)
  }
  cl <- as.integer(substr(dates, 1L, 4L)) %/% 10L
  if (length(unique(cl)) >= 2L) cl else NULL
}

# =============================================================================
# 1. Chebyshev-Lobatto Spectral Basis & Uniform-Grid PCHIP Utilities
# =============================================================================

chebyshev_lobatto_basis <- function(lower, upper, n) {
  idx <- seq.int(0L, n - 1L)
  xi <- -cos(pi * idx / (n - 1L))
  x <- lower + 0.5 * (1.0 + xi) * (upper - lower)
  theta <- acos(pmin(1.0, pmax(-1.0, xi)))
  phi <- cos(outer(theta, idx))

  c_vec <- rep(1.0, n)
  c_vec[1L] <- 2.0
  c_vec[n] <- 2.0
  coeff <- c_vec * ((-1.0)^idx)
  diff_xi <- outer(xi, xi, "-")
  diag(diff_xi) <- 1.0
  d_xi <- outer(coeff, coeff, "/") / diff_xi
  diag(d_xi) <- 0.0
  diag(d_xi) <- -rowSums(d_xi)
  d_x <- d_xi * (2.0 / (upper - lower))
  list(xi = xi, x = x, phi = phi, d_x = d_x)
}

clenshaw_eval_and_deriv <- function(coeffs, lower, upper, x) {
  xi <- max(-1.0, min(1.0, 2.0 * (x - lower) / (upper - lower) - 1.0))
  n <- length(coeffs)
  b1 <- 0.0
  b2 <- 0.0
  if (n >= 2L) {
    for (k in seq.int(n, 2L, by = -1L)) {
      b0 <- coeffs[k] + 2.0 * xi * b1 - b2
      b2 <- b1
      b1 <- b0
    }
  }
  val <- coeffs[1L] + xi * b1 - b2

  dc <- numeric(n)
  if (n >= 2L) {
    for (k in seq.int(n - 1L, 1L, by = -1L)) {
      tail_term <- if (k + 2L <= n) dc[k + 2L] else 0.0
      dc[k] <- 2.0 * k * coeffs[k + 1L] + tail_term
    }
  }
  dc[1L] <- 0.5 * dc[1L]

  d1 <- 0.0
  d2 <- 0.0
  if (n >= 2L) {
    for (k in seq.int(n, 2L, by = -1L)) {
      d0 <- dc[k] + 2.0 * xi * d1 - d2
      d2 <- d1
      d1 <- d0
    }
  }
  deriv_xi <- dc[1L] + xi * d1 - d2
  deriv_x <- deriv_xi * (2.0 / (upper - lower))
  list(val = val, deriv_x = deriv_x)
}

# Exact SciPy-matching Fritsch-Carlson PCHIP slopes on a uniform grid [0, s0]
pchip_slopes_uniform <- function(y, h) {
  n <- length(y)
  d <- numeric(n)
  if (n == 2L) {
    m <- (y[2L] - y[1L]) / h
    return(c(m, m))
  }
  mk <- diff(y) / h
  # Interior slopes (uniform spacing => equal weights => harmonic mean)
  m_prev <- mk[1L:(n - 2L)]
  m_curr <- mk[2L:(n - 1L)]
  same_sign <- (m_prev * m_curr) > 0.0
  idx_int <- which(same_sign)
  if (length(idx_int) > 0L) {
    d[idx_int + 1L] <- 2.0 / (1.0 / m_prev[idx_int] + 1.0 / m_curr[idx_int])
  }
  # Edge slopes matching SciPy _edge_case(h, h, m0, m1)
  edge_slope <- function(m0, m1) {
    val <- 0.5 * (3.0 * m0 - m1)
    if (sign(val) != sign(m0)) {
      return(0.0)
    }
    if (sign(m0) != sign(m1) && abs(val) > 3.0 * abs(m0)) {
      return(3.0 * m0)
    }
    val
  }
  d[1L] <- edge_slope(mk[1L], mk[2L])
  d[n] <- edge_slope(mk[n - 1L], mk[n - 2L])
  d
}

pchip_eval_uniform <- function(y, d, h, x) {
  n <- length(y)
  idx <- as.integer(floor(x / h)) + 1L
  idx[idx < 1L] <- 1L
  idx[idx > (n - 1L)] <- n - 1L
  t <- (x - (idx - 1L) * h) / h
  om <- 1.0 - t
  om2 <- om * om
  t2 <- t * t
  h00 <- (1.0 + 2.0 * t) * om2
  h10 <- t * om2
  h01 <- t2 * (3.0 - 2.0 * t)
  h11 <- t2 * (t - 1.0)
  h00 * y[idx] + h10 * h * d[idx] + h01 * y[idx + 1L] + h11 * h * d[idx + 1L]
}

# =============================================================================
# 2. Hotelling (1931) Solvers
# =============================================================================

solve_hotelling_g_equation <- function(r, rhs) {
  if (rhs == 0.0) return(0.0)
  t <- if (rhs * r < 0.25) sqrt(2.0 * rhs / r) else rhs + 1.0 / r
  for (iter in seq_len(64L)) {
    er <- exp(-r * t)
    f <- t - (1.0 - er) / r - rhs
    fp <- 1.0 - er
    if (abs(f) <= 1e-15 * (1.0 + rhs)) {
      return(t)
    }
    t_next <- max(0.5 * t, t - f / fp)
    if (abs(t_next - t) <= 1e-15 * (1.0 + t)) {
      return(t_next)
    }
    t <- t_next
  }
  stop("solve_hotelling_g_equation failed to converge")
}

solve_hotelling_analytical_linear <- function(s0, r, a, b, c0, monopoly) {
  delta <- a - c0
  kappa_m <- if (monopoly) 2.0 else 1.0
  t_star <- solve_hotelling_g_equation(r, kappa_m * b * s0 / delta)
  er0 <- exp(-r * t_star)
  lam0 <- delta * er0
  q0 <- (delta / (kappa_m * b)) * (1.0 - er0)
  p0 <- a - b * q0
  one_m_e <- 1.0 - er0
  pv <- (delta * delta / (2.0 * kappa_m * b * r)) * one_m_e * one_m_e
  list(t_star = t_star, p0 = p0, rent0 = lam0, pv = pv)
}

solve_hotelling_bvp_linear_comp <- function(s0, r, a, b, c0, n_steps = 500L, tol = 1e-12) {
  lam_term <- a - c0
  step_back <- function(s, lam, h) {
    l1 <- max(0.0, lam)
    ds1 <- max(0.0, (a - c0 - l1) / b)
    dl1 <- -r * l1

    l2 <- max(0.0, lam + 0.5 * h * dl1)
    ds2 <- max(0.0, (a - c0 - l2) / b)
    dl2 <- -r * l2

    l3 <- max(0.0, lam + 0.5 * h * dl2)
    ds3 <- max(0.0, (a - c0 - l3) / b)
    dl3 <- -r * l3

    l4 <- max(0.0, lam + h * dl3)
    ds4 <- max(0.0, (a - c0 - l4) / b)
    dl4 <- -r * l4

    c(
      s + (h / 6.0) * (ds1 + 2.0 * ds2 + 2.0 * ds3 + ds4),
      lam + (h / 6.0) * (dl1 + 2.0 * dl2 + 2.0 * dl3 + dl4)
    )
  }

  q_scale <- max(1e-6, (a - c0) / b)
  t_est <- (s0 / q_scale) * 2.0 + 4.0 / r
  h_find <- min(0.05, max(1e-4, t_est / (max(n_steps, 200L) * 2.0)))
  tau <- 0.0
  s_cur <- 0.0
  lam_cur <- lam_term
  hit_tol <- min(tol, 1e-14)
  max_find <- max(10000L, as.integer(ceiling(t_est * 20.0 / h_find)))

  for (iter in seq_len(max_find)) {
    nxt <- step_back(s_cur, lam_cur, h_find)
    if (nxt[1L] >= s0) {
      lo <- 0.0
      hi <- h_find
      for (bis in seq_len(56L)) {
        mid <- 0.5 * (lo + hi)
        sm <- step_back(s_cur, lam_cur, mid)[1L]
        if (sm < s0) {
          lo <- mid
        } else {
          hi <- mid
        }
        if (hi - lo <= hit_tol * (1.0 + h_find)) break
      }
      tau <- tau + 0.5 * (lo + hi)
      break
    }
    tau <- tau + h_find
    s_cur <- nxt[1L]
    lam_cur <- max(0.0, nxt[2L])
  }

  dt <- tau / n_steps
  s_cur <- 0.0
  lam_cur <- lam_term
  for (step in seq_len(n_steps)) {
    nxt <- step_back(s_cur, lam_cur, dt)
    s_cur <- nxt[1L]
    lam_cur <- nxt[2L]
  }
  list(t_star = tau, rent0 = max(0.0, lam_cur))
}

solve_hotelling_chebyshev_hjb <- function(s0, r, a, b, c0, n_nodes, s_min, s_max, tol = 1e-12) {
  basis <- chebyshev_lobatto_basis(s_min, s_max, n_nodes)
  s_nodes <- basis$x
  phi <- basis$phi
  d_phi <- basis$d_x %*% phi
  v_smin <- solve_hotelling_analytical_linear(s_min, r, a, b, c0, monopoly = FALSE)$pv
  margin0 <- max(1.0, a - c0)
  ds <- pmax(0.0, s_nodes - s_min)
  frac <- ds / (s_max - s_min)
  v_init <- v_smin + 0.4 * margin0 * ds * (1.0 - 0.25 * frac)
  coeffs <- as.numeric(solve(phi, v_init))

  eval_sys <- function(c_vec, need_jac = FALSE) {
    v <- as.numeric(phi %*% c_vec)
    dv <- as.numeric(d_phi %*% c_vec)
    q <- pmax(0.0, (a - c0 - dv) / b)
    pi_val <- (a - c0) * q - 0.5 * b * q * q
    res <- r * v - (pi_val - q * dv)
    res[1L] <- v[1L] - v_smin
    if (!need_jac) {
      return(res)
    }
    jac <- r * phi + q * d_phi
    jac[1L, ] <- phi[1L, ]
    list(res = res, jac = jac)
  }

  for (iter in seq_len(80L)) {
    ev <- eval_sys(coeffs, need_jac = TRUE)
    rn <- max(abs(ev$res))
    if (rn <= tol) break
    dc <- as.numeric(solve(ev$jac, -ev$res))
    step <- 1.0
    accepted <- FALSE
    for (ls in seq_len(20L)) {
      cand <- coeffs + step * dc
      rc <- eval_sys(cand, need_jac = FALSE)
      rcn <- max(abs(rc))
      if (is.finite(rcn) && (rcn < rn || rcn <= tol)) {
        coeffs <- cand
        accepted <- TRUE
        break
      }
      step <- 0.5 * step
    }
    if (!accepted) {
      coeffs <- coeffs + 0.1 * dc
    }
  }

  out <- clenshaw_eval_and_deriv(coeffs, s_min, s_max, s_max)
  list(pv = out$val, rent0 = out$deriv_x, max_residual = max(abs(eval_sys(coeffs, FALSE))))
}

# Vectorized golden-section search + exact uniform PCHIP (matches SciPy Brent to <1e-10)
solve_hotelling_vfi_100p <- function(s0, r, a, b, c0, periods = 100L, dt = 0.15, n_grid = 201L) {
  beta <- exp(-r * dt)
  grid <- seq(0.0, s0, length.out = n_grid)
  h_grid <- grid[2L] - grid[1L]
  q_sat <- (a / b) * 1.1
  delta <- a - c0
  inv_phi <- 0.5 * (sqrt(5.0) - 1.0)
  inv_phi2 <- 1.0 - inv_phi

  v_curr <- numeric(n_grid)
  v_next <- numeric(n_grid)
  pol_hist <- matrix(0.0, nrow = periods, ncol = n_grid)

  s_int <- grid[2L:n_grid]
  q_hi_int <- pmin(s_int / dt, q_sat)
  m_int <- n_grid - 1L
  active_base <- q_hi_int > 1e-14

  # Number of golden-section steps to hit ~1e-11 width on q_sat <= 66
  n_gs <- as.integer(ceiling(log(1e-11 / max(1.0, q_sat)) / log(inv_phi))) + 2L

  for (t in seq.int(periods, 1L, by = -1L)) {
    slopes <- pchip_slopes_uniform(v_curr, h_grid)
    v_next[1L] <- 0.0
    pol_hist[t, 1L] <- 0.0

    lo <- numeric(m_int)
    hi <- q_hi_int
    c_pt <- lo + inv_phi2 * (hi - lo)
    d_pt <- lo + inv_phi * (hi - lo)

    val_fn <- function(q_vec) {
      sn <- pmax(0.0, s_int - q_vec * dt)
      (delta * q_vec - 0.5 * b * q_vec * q_vec) * dt + beta * pchip_eval_uniform(v_curr, slopes, h_grid, sn)
    }

    fc <- val_fn(c_pt)
    fd <- val_fn(d_pt)

    for (gs in seq_len(n_gs)) {
      move_right <- fd > fc
      lo <- ifelse(move_right, c_pt, lo)
      hi <- ifelse(move_right, hi, d_pt)

      c_new <- ifelse(move_right, d_pt, lo + inv_phi2 * (hi - lo))
      d_new <- ifelse(move_right, lo + inv_phi * (hi - lo), c_pt)
      fc_new <- ifelse(move_right, fd, NA_real_)
      fd_new <- ifelse(move_right, NA_real_, fc)

      idx_c <- is.na(fc_new)
      if (any(idx_c)) {
        sn <- pmax(0.0, s_int[idx_c] - c_new[idx_c] * dt)
        qv <- c_new[idx_c]
        fc_new[idx_c] <- (delta * qv - 0.5 * b * qv * qv) * dt + beta * pchip_eval_uniform(v_curr, slopes, h_grid, sn)
      }
      idx_d <- is.na(fd_new)
      if (any(idx_d)) {
        sn <- pmax(0.0, s_int[idx_d] - d_new[idx_d] * dt)
        qv <- d_new[idx_d]
        fd_new[idx_d] <- (delta * qv - 0.5 * b * qv * qv) * dt + beta * pchip_eval_uniform(v_curr, slopes, h_grid, sn)
      }

      c_pt <- c_new
      d_pt <- d_new
      fc <- fc_new
      fd <- fd_new
    }

    q_opt <- ifelse(active_base, 0.5 * (lo + hi), 0.0)
    # Check boundary endpoints q = 0 and q = q_hi explicitly for robustness
    v_opt <- val_fn(q_opt)
    v_0 <- val_fn(numeric(m_int))
    v_hi <- val_fn(q_hi_int)
    take_0 <- v_0 > v_opt
    v_opt[take_0] <- v_0[take_0]
    q_opt[take_0] <- 0.0
    take_hi <- active_base & (v_hi > v_opt)
    v_opt[take_hi] <- v_hi[take_hi]
    q_opt[take_hi] <- q_hi_int[take_hi]

    v_next[2L:n_grid] <- v_opt
    pol_hist[t, 2L:n_grid] <- q_opt
    tmp <- v_curr
    v_curr <- v_next
    v_next <- tmp
  }

  s <- s0
  pv <- 0.0
  for (t in seq_len(periods)) {
    p_row <- pol_hist[t, ]
    p_slopes <- pchip_slopes_uniform(p_row, h_grid)
    q_raw <- pchip_eval_uniform(p_row, p_slopes, h_grid, s)
    q <- max(0.0, min(s / dt, q_raw))
    pv <- pv + exp(-r * (t - 1L) * dt) * (delta * q - 0.5 * b * q * q) * dt
    s <- max(0.0, s - q * dt)
  }
  list(pv = pv)
}

# =============================================================================
# 3. Pindyck (1978) 4D Hermite-Simpson Collocation BVP (Sparse Matrix)
# =============================================================================

solve_pindyck_bvp <- function() {
  r0 <- 8.0; x0 <- 0.0; r <- 0.05
  a <- 100.0; b <- 2.0
  c0 <- 5.0; c_r <- 120.0; alpha_r <- 1.0; eps_r <- 0.5
  m_disc <- 3.5; gamma <- 0.6; eta <- 0.035
  a_w <- 8.0; b_w <- 0.5
  horizon <- 50.0; n_steps <- 500L; tol <- 1e-10; max_iter <- 100L
  p1 <- 1.0 - gamma
  p2 <- 2.0 - gamma

  c1_vec <- function(rs) {
    base <- pmax(1e-8, pmax(0.0, rs) + eps_r)
    c0 + c_r * (base^(-alpha_r))
  }
  dc1_vec <- function(rs) {
    base <- pmax(1e-8, pmax(0.0, rs) + eps_r)
    -alpha_r * c_r * (base^(-alpha_r - 1.0))
  }
  opt_q_vec <- function(rs, l1) {
    ifelse(rs <= 1e-10, 0.0, pmax(0.0, (a - (c1_vec(rs) + l1)) / b))
  }
  opt_w_vec <- function(xc, mu) {
    n <- length(xc)
    out <- numeric(n)
    coeff <- mu * m_disc * gamma * exp(-eta * xc)
    act <- which(mu > 0.0 & is.finite(coeff) & coeff > 0.0)
    if (length(act) == 0L) return(out)
    ca <- coeff[act]
    w <- pmax(1e-12, pmin((ca / a_w)^(1.0 / p1), (ca / b_w)^(1.0 / p2)))
    for (iter in seq_len(32L)) {
      wp1 <- w^p1
      wp2 <- w * wp1
      f <- a_w * wp1 + b_w * wp2 - ca
      not_done <- abs(f) > 1e-14 * (1.0 + ca)
      if (!any(not_done)) break
      idx <- which(not_done)
      wi <- w[idx]
      fp <- (a_w * p1 * wp1[idx] + b_w * p2 * wp2[idx]) / wi
      wn <- pmax(0.1 * wi, wi - f[idx] / fp)
      w[idx] <- wn
      if (max(abs(wn - wi) / (1.0 + wi)) <= 1e-14) break
    }
    out[act] <- w
    out
  }
  disc_rate_vec <- function(w, xc) {
    ifelse(w <= 0.0, 0.0, m_disc * (w^gamma) * exp(-eta * xc))
  }

  rhs_mat <- function(Z) {
    rs <- pmax(1e-7, Z[, 1L])
    xc <- pmax(0.0, Z[, 2L])
    l1 <- Z[, 3L]
    l2 <- Z[, 4L]
    q <- opt_q_vec(rs, l1)
    mu <- l1 + l2
    w <- opt_w_vec(xc, mu)
    f <- disc_rate_vec(w, xc)
    cbind(f - q, f, r * l1 + dc1_vec(rs) * q, r * l2 + eta * mu * f)
  }

  rhs_jac_array <- function(Z) {
    n <- nrow(Z)
    J <- array(0.0, dim = c(n, 4L, 4L))
    for (col in 1L:4L) {
      h <- 1e-6 * (1.0 + abs(Z[, col]))
      Zp <- Z; Zp[, col] <- Zp[, col] + h
      Zm <- Z; Zm[, col] <- Zm[, col] - h
      df <- (rhs_mat(Zp) - rhs_mat(Zm)) * (0.5 / h)
      J[, , col] <- df
    }
    J
  }

  flow_vec <- function(Z) {
    rs <- pmax(1e-7, Z[, 1L])
    xc <- pmax(0.0, Z[, 2L])
    q <- opt_q_vec(rs, Z[, 3L])
    w <- opt_w_vec(xc, Z[, 3L] + Z[, 4L])
    (a * q - 0.5 * b * q * q) - c1_vec(rs) * q - (a_w * w + 0.5 * b_w * w * w)
  }

  build_grid <- function(h_tot, ns) {
    s <- seq(0.0, 1.0, length.out = ns + 1L)
    times <- h_tot * (0.2 * s + 0.8 * 0.5 * (1.0 - cos(pi * s)))
    times[1L] <- 0.0
    times[ns + 1L] <- h_tot
    times
  }

  fbs_seed <- function(times) {
    m <- length(times)
    ns <- m - 1L
    h_tot <- times[m]
    margin <- max(1.0, a - c1_vec(r0))
    r_p <- rep(r0, m)
    x_p <- rep(x0, m)
    frac <- 1.0 - times / max(1e-12, h_tot)
    l1_p <- 0.5 * margin * frac
    l2_p <- -0.25 * margin * frac
    l1_b <- numeric(m)
    l2_b <- numeric(m)
    omega <- 0.25
    prev_diff <- Inf
    h_all <- diff(times)
    erh_all <- exp(-r * h_all)
    phir_all <- (1.0 - erh_all) / r

    for (iter in seq_len(800L)) {
      r_p[1L] <- r0
      x_p[1L] <- x0
      for (k in seq_len(ns)) {
        h <- h_all[k]
        rk <- r_p[k]; xk <- x_p[k]
        l10 <- l1_p[k]; l11 <- l1_p[k + 1L]; l1m <- 0.5 * (l10 + l11)
        mu0 <- l10 + l2_p[k]; mu1 <- l11 + l2_p[k + 1L]; mum <- 0.5 * (mu0 + mu1)

        rs1 <- max(1e-7, rk); xs1 <- max(0.0, xk)
        q1 <- opt_q_vec(rs1, l10); f1 <- disc_rate_vec(opt_w_vec(xs1, mu0), xs1)
        k1r <- f1 - q1; k1x <- f1

        rs2 <- max(1e-7, rk + 0.5 * h * k1r); xs2 <- max(0.0, xk + 0.5 * h * k1x)
        q2 <- opt_q_vec(rs2, l1m); f2 <- disc_rate_vec(opt_w_vec(xs2, mum), xs2)
        k2r <- f2 - q2; k2x <- f2

        rs3 <- max(1e-7, rk + 0.5 * h * k2r); xs3 <- max(0.0, xk + 0.5 * h * k2x)
        q3 <- opt_q_vec(rs3, l1m); f3 <- disc_rate_vec(opt_w_vec(xs3, mum), xs3)
        k3r <- f3 - q3; k3x <- f3

        rs4 <- max(1e-7, rk + h * k3r); xs4 <- max(0.0, xk + h * k3x)
        q4 <- opt_q_vec(rs4, l11); f4 <- disc_rate_vec(opt_w_vec(xs4, mu1), xs4)
        k4r <- f4 - q4; k4x <- f4

        r_p[k + 1L] <- max(1e-6, rk + (h / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r))
        x_p[k + 1L] <- max(0.0, xk + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x))
      }

      q_p <- opt_q_vec(r_p, l1_p)
      w_p <- opt_w_vec(x_p, l1_p + l2_p)
      dc_q <- dc1_vec(r_p) * q_p
      f_p <- disc_rate_vec(w_p, x_p)

      l1_b[m] <- 0.0
      l2_b[m] <- 0.0
      for (k in seq.int(ns, 1L, by = -1L)) {
        h <- h_all[k]
        src1 <- -0.5 * (dc_q[k + 1L] + dc_q[k])
        l1_b[k] <- erh_all[k] * l1_b[k + 1L] + phir_all[k] * src1
        f_avg <- 0.5 * (f_p[k] + f_p[k + 1L])
        a_bar <- r + eta * f_avg
        eah <- exp(-a_bar * h)
        phi_a <- if (a_bar > 1e-12) (1.0 - eah) / a_bar else h
        l1_avg <- 0.5 * (l1_b[k] + l1_b[k + 1L])
        l2_b[k] <- eah * l2_b[k + 1L] - phi_a * eta * f_avg * l1_avg
      }

      d1 <- max(abs(l1_b - l1_p) / (1.0 + abs(l1_p)))
      d2 <- max(abs(l2_b - l2_p) / (1.0 + abs(l2_p)))
      mrd <- max(d1, d2)
      if (mrd > 1.02 * prev_diff) {
        omega <- max(0.02, omega * 0.65)
      } else if (mrd < 0.95 * prev_diff) {
        omega <- min(0.45, omega * 1.05)
      }
      prev_diff <- mrd
      l1_p <- (1.0 - omega) * l1_p + omega * l1_b
      l2_p <- (1.0 - omega) * l2_p + omega * l2_b
      if (mrd < 1e-8) break
    }
    as.numeric(t(cbind(r_p, x_p, l1_p, l2_p)))
  }

  eval_res <- function(u, times) {
    ns <- length(times) - 1L
    Z <- matrix(u, nrow = ns + 1L, ncol = 4L, byrow = TRUE)
    if (!all(is.finite(Z[, 1L])) || any(Z[, 1L] <= 1e-7)) {
      return(NULL)
    }
    F_m <- rhs_mat(Z)
    h <- diff(times)
    Zm <- 0.5 * (Z[1L:ns, , drop = FALSE] + Z[2L:(ns + 1L), , drop = FALSE]) +
      (0.125 * h) * (F_m[1L:ns, , drop = FALSE] - F_m[2L:(ns + 1L), , drop = FALSE])
    Fm <- rhs_mat(Zm)
    colloc <- Z[2L:(ns + 1L), , drop = FALSE] - Z[1L:ns, , drop = FALSE] -
      (h / 6.0) * (F_m[1L:ns, , drop = FALSE] + 4.0 * Fm + F_m[2L:(ns + 1L), , drop = FALSE])
    res <- numeric(4L * (ns + 1L))
    res[1L] <- Z[1L, 1L] - r0
    res[2L] <- Z[1L, 2L] - x0
    res[3L:(2L + 4L * ns)] <- as.numeric(t(colloc))
    res[4L * (ns + 1L) - 1L] <- Z[ns + 1L, 3L]
    res[4L * (ns + 1L)] <- Z[ns + 1L, 4L]
    res
  }

  eval_jac <- function(u, times) {
    ns <- length(times) - 1L
    n_vars <- 4L * (ns + 1L)
    Z <- matrix(u, nrow = ns + 1L, ncol = 4L, byrow = TRUE)
    F_m <- rhs_mat(Z)
    J_all <- rhs_jac_array(Z)
    h_all <- diff(times)
    Zm <- 0.5 * (Z[1L:ns, , drop = FALSE] + Z[2L:(ns + 1L), , drop = FALSE]) +
      (0.125 * h_all) * (F_m[1L:ns, , drop = FALSE] - F_m[2L:(ns + 1L), , drop = FALSE])
    Jm_all <- rhs_jac_array(Zm)
    eye4 <- diag(4.0)

    n_nz <- 4L + 32L * ns
    i_idx <- integer(n_nz)
    j_idx <- integer(n_nz)
    vals <- numeric(n_nz)

    i_idx[1L:4L] <- c(1L, 2L, n_vars - 1L, n_vars)
    j_idx[1L:4L] <- c(1L, 2L, n_vars - 1L, n_vars)
    vals[1L:4L] <- c(1.0, 1.0, 1.0, 1.0)

    rr_pat <- rep(1L:4L, each = 4L)
    cc_pat <- rep(1L:4L, times = 4L)
    ptr <- 5L
    for (k in seq_len(ns)) {
      h <- h_all[k]
      Jk <- J_all[k, , ]
      Jk1 <- J_all[k + 1L, , ]
      Jm <- Jm_all[k, , ]
      a_blk <- -eye4 - (h / 6.0) * Jk - ((2.0 / 3.0) * h) * (0.5 * Jm + (0.125 * h) * (Jm %*% Jk))
      b_blk <- eye4 - (h / 6.0) * Jk1 - ((2.0 / 3.0) * h) * (0.5 * Jm - (0.125 * h) * (Jm %*% Jk1))
      rb <- 2L + 4L * (k - 1L)
      cb0 <- 4L * (k - 1L)
      cb1 <- cb0 + 4L
      rng_a <- ptr:(ptr + 15L)
      rng_b <- (ptr + 16L):(ptr + 31L)
      i_idx[rng_a] <- rb + rr_pat
      j_idx[rng_a] <- cb0 + cc_pat
      vals[rng_a] <- as.numeric(t(a_blk))
      i_idx[rng_b] <- rb + rr_pat
      j_idx[rng_b] <- cb1 + cc_pat
      vals[rng_b] <- as.numeric(t(b_blk))
      ptr <- ptr + 32L
    }

    Matrix::sparseMatrix(i = i_idx, j = j_idx, x = vals, dims = c(n_vars, n_vars))
  }

  newton_hs <- function(u_init, times, tol_here) {
    u <- u_init
    res <- eval_res(u, times)
    if (is.null(res)) stop("Invalid initial residual in Pindyck BVP")
    rn <- max(abs(res))
    if (rn <= tol_here) return(list(u = u, rn = rn))
    for (iter in seq_len(max_iter)) {
      jac <- eval_jac(u, times)
      du <- as.numeric(Matrix::solve(jac, -res))
      merit0 <- 0.5 * sum(res * res)
      step <- 1.0
      accepted <- FALSE
      for (ls in seq_len(30L)) {
        u_cand <- u + step * du
        rc <- eval_res(u_cand, times)
        if (!is.null(rc) && all(is.finite(rc))) {
          m1 <- 0.5 * sum(rc * rc)
          rcn <- max(abs(rc))
          if (m1 <= (1.0 - 1e-4 * step) * merit0 || rcn < rn) {
            u <- u_cand
            res <- rc
            rn <- rcn
            accepted <- TRUE
            break
          }
        }
        step <- 0.5 * step
      }
      if (!accepted) stop("Pindyck BVP line search failed")
      if (rn <= tol_here || (step * max(abs(du)) <= tol_here && rn <= 100.0 * tol_here)) {
        return(list(u = u, rn = rn))
      }
    }
    stop(sprintf("Pindyck BVP did not converge (res=%g)", rn))
  }

  resample_u <- function(u_old, n_old, n_new) {
    if (n_old == n_new) return(u_old)
    z_old <- matrix(u_old, nrow = n_old + 1L, ncol = 4L, byrow = TRUE)
    s_old <- seq(0.0, 1.0, length.out = n_old + 1L)
    s_new <- seq(0.0, 1.0, length.out = n_new + 1L)
    z_new <- matrix(0.0, nrow = n_new + 1L, ncol = 4L)
    for (col in 1L:4L) {
      z_new[, col] <- stats::approx(s_old, z_old[, col], xout = s_new, rule = 2L)$y
    }
    as.numeric(t(z_new))
  }

  h_cap <- min(20.0, max(8.0, 1.0 / r))
  cur_h <- min(horizon, h_cap)
  cur_steps <- if (cur_h < horizon) max(120L, min(n_steps, as.integer(ceiling(n_steps * cur_h / horizon)))) else n_steps
  cur_times <- build_grid(cur_h, cur_steps)
  sol <- newton_hs(fbs_seed(cur_times), cur_times, if (cur_h < horizon) max(tol, 1e-9) else tol)
  u <- sol$u
  rn <- sol$rn

  growth <- 1.6
  while (cur_h < horizon - 1e-12) {
    next_h <- min(horizon, cur_h * growth)
    is_final <- abs(next_h - horizon) <= 1e-12
    next_steps <- if (is_final) n_steps else max(160L, min(n_steps, as.integer(ceiling(n_steps * next_h / horizon))))
    next_times <- build_grid(next_h, next_steps)
    u_guess <- resample_u(u, cur_steps, next_steps)
    res_try <- tryCatch(
      newton_hs(u_guess, next_times, if (is_final) tol else max(tol, 1e-9)),
      error = function(e) NULL
    )
    if (!is.null(res_try)) {
      u <- res_try$u
      rn <- res_try$rn
      cur_h <- next_h
      cur_steps <- next_steps
      cur_times <- next_times
      growth <- min(2.0, growth * 1.15)
    } else {
      growth <- 1.0 + 0.5 * (growth - 1.0)
      if (growth < 1.02) stop("Pindyck BVP horizon continuation failed")
    }
  }

  Z <- matrix(u, nrow = n_steps + 1L, ncol = 4L, byrow = TRUE)
  prices <- a - b * opt_q_vec(pmax(0.0, Z[, 1L]), Z[, 3L])
  F_m <- rhs_mat(Z)
  t0 <- cur_times[1L:n_steps]
  t1 <- cur_times[2L:(n_steps + 1L)]
  h <- t1 - t0
  tm <- 0.5 * (t0 + t1)
  Zm <- 0.5 * (Z[1L:n_steps, , drop = FALSE] + Z[2L:(n_steps + 1L), , drop = FALSE]) +
    (0.125 * h) * (F_m[1L:n_steps, , drop = FALSE] - F_m[2L:(n_steps + 1L), , drop = FALSE])
  fl_all <- flow_vec(Z)
  fl_m <- flow_vec(Zm)
  pv <- sum((h / 6.0) * (exp(-r * t0) * fl_all[1L:n_steps] + 4.0 * exp(-r * tm) * fl_m + exp(-r * t1) * fl_all[2L:(n_steps + 1L)]))

  min_idx <- which.min(prices)
  is_u <- (min_idx > 1L) && (min_idx < (n_steps + 1L)) &&
    (prices[min_idx] < prices[1L] - 1e-6 * (1.0 + abs(prices[1L]))) &&
    (prices[min_idx] < prices[n_steps + 1L] - 1e-6 * (1.0 + abs(prices[n_steps + 1L])))

  list(
    initial_price = prices[1L],
    min_price = prices[min_idx],
    price_min_time = cur_times[min_idx],
    terminal_price = prices[n_steps + 1L],
    is_u_shaped_price = is_u,
    cumulative_discoveries = max(0.0, Z[n_steps + 1L, 2L]),
    present_value = pv,
    bvp_residual_norm = rn
  )
}

# =============================================================================
# 4. Dixit-Pindyck (1994) Exact Analytical Real Options
# =============================================================================

fundamental_quadratic_roots <- function(rho, delta, sigma) {
  sig2 <- sigma * sigma
  b_q <- 0.5 - (rho - delta) / sig2
  disc <- sqrt(b_q * b_q + 2.0 * rho / sig2)
  if (b_q >= 0.0) {
    b1 <- b_q + disc
    b2 <- -2.0 * rho / (sig2 * b1)
  } else {
    b2 <- b_q - disc
    b1 <- -2.0 * rho / (sig2 * b2)
  }
  q_fn <- function(x) abs(0.5 * sig2 * x * (x - 1.0) + (rho - delta) * x - rho)
  list(b1 = b1, b2 = b2, r1 = q_fn(b1), r2 = q_fn(b2))
}

solve_entry_given_b2 <- function(rho, delta, c_val, inv, b1, b2, coeff_b2, lower_p) {
  p_no_ab <- (b1 / (b1 - 1.0)) * delta * (inv + c_val / rho)
  if (coeff_b2 <= 0.0) {
    return(list(p = p_no_ab, a1 = (p_no_ab^(1.0 - b1)) / (b1 * delta)))
  }
  c1 <- (1.0 - b2 / b1) * coeff_b2
  c2 <- (1.0 - 1.0 / b1) / delta
  rhs <- inv + c_val / rho
  f <- function(p) c1 * (p^b2) + c2 * p - rhs
  fp <- function(p) c1 * b2 * (p^(b2 - 1.0)) + c2
  p_min <- ((c1 * (-b2)) / c2)^(1.0 / (1.0 - b2))
  lo <- max(p_min, lower_p * (1.0 + 1e-12))
  hi <- p_no_ab
  while (f(hi) < 0.0) hi <- 2.0 * hi
  if (f(lo) >= 0.0) {
    p <- lo
  } else {
    p <- stats::uniroot(f, lower = lo, upper = hi, tol = 1e-14, maxiter = 200L)$root
    for (iter in seq_len(6L)) {
      fv <- f(p); fpv <- fp(p)
      if (abs(fv) <= 1e-15 * (1.0 + rhs) || abs(fpv) <= 1e-15) break
      p <- max(lo, min(hi, p - fv / fpv))
    }
  }
  a1 <- ((p^(1.0 - b1)) / b1) * (b2 * coeff_b2 * (p^(b2 - 1.0)) + 1.0 / delta)
  list(p = p, a1 = a1)
}

solve_dixit1989_core <- function(rho, delta, b1, b2, c_eff, i_eff, e_eff) {
  b12 <- b1 - b2
  sys <- function(u) {
    uh <- u[1L]; ul <- u[2L]
    ph <- exp(uh); pl <- exp(ul)
    z <- exp(ul - uh)
    denom <- 1.0 - (z^b12)
    x1 <- ph * (1.0 - (z^(1.0 - b2))) / (delta * b1 * denom)
    x2 <- -pl * (1.0 - (z^(b1 - 1.0))) / (delta * b2 * denom)
    g1 <- -x1 + x2 * (z^(-b2)) + ph / delta - c_eff / rho - i_eff
    g2 <- -x1 * (z^b1) + x2 + pl / delta - c_eff / rho + e_eff
    c(g1, g2)
  }

  ph0 <- (b1 / (b1 - 1.0)) * delta * (i_eff + c_eff / rho)
  pl0 <- min(0.8 * ph0, (b2 / (b2 - 1.0)) * delta * (c_eff / rho - e_eff))
  u_cur <- c(log(ph0), log(max(1e-12, pl0)))

  tol_stop <- 1e-13 * (1.0 + abs(i_eff) + abs(c_eff / rho))
  for (iter in seq_len(80L)) {
    f_cur <- sys(u_cur)
    rn <- max(abs(f_cur))
    if (rn <= tol_stop) break
    merit0 <- 0.5 * sum(f_cur * f_cur)
    jac <- matrix(0.0, 2L, 2L)
    h <- 1e-7
    for (col in 1L:2L) {
      du <- numeric(2L)
      du[col] <- h
      jac[, col] <- (sys(u_cur + du) - sys(u_cur - du)) / (2.0 * h)
    }
    step_vec <- as.numeric(solve(jac, -f_cur))
    max_s <- max(abs(step_vec))
    if (max_s > 2.0) step_vec <- step_vec * (2.0 / max_s)
    alpha <- 1.0
    accepted <- FALSE
    for (ls in seq_len(30L)) {
      u_cand <- u_cur + alpha * step_vec
      if (u_cand[1L] > u_cand[2L] + 1e-6) {
        fc <- sys(u_cand)
        if (all(is.finite(fc))) {
          m1 <- 0.5 * sum(fc * fc)
          if (m1 <= (1.0 - 1e-4 * alpha) * merit0 || max(abs(fc)) < rn) {
            u_cur <- u_cand
            accepted <- TRUE
            break
          }
        }
      }
      alpha <- 0.5 * alpha
    }
    if (!accepted) break
  }

  f_end <- sys(u_cur)
  if (max(abs(f_end)) > 1e-11) {
    stop(sprintf("solve_dixit1989_core failed (res=%g)", max(abs(f_end))))
  }
  uh <- u_cur[1L]; ul <- u_cur[2L]
  ph <- exp(uh); pl <- exp(ul)
  z <- exp(ul - uh)
  denom <- 1.0 - (z^b12)
  x1 <- ph * (1.0 - (z^(1.0 - b2))) / (delta * b1 * denom)
  x2 <- -pl * (1.0 - (z^(b1 - 1.0))) / (delta * b2 * denom)
  list(pl = pl, ph = ph, x1 = x1, x2 = x2)
}

solve_real_options_suite <- function() {
  rho <- 0.08; delta <- 0.04; sigma <- 0.25
  c_val <- 10.0; inv <- 100.0; exit_c <- 10.0
  maint <- 2.0; e_m <- 5.0; r_c <- 20.0; e_a <- 5.0

  roots <- fundamental_quadratic_roots(rho, delta, sigma)
  b1 <- roots$b1; b2 <- roots$b2
  marsh <- delta * (inv + c_val / rho)
  mult <- b1 / (b1 - 1.0)
  entry_p <- mult * marsh
  sig2 <- sigma * sigma
  db1_dsig <- -(sigma * b1 * (b1 - 1.0)) / (sig2 * (b1 - 0.5) + (rho - delta))
  dp_dsig <- -(entry_p / (b1 * (b1 - 1.0))) * db1_dsig

  # Permanent abandonment
  perm_exit <- (b2 / (b2 - 1.0)) * delta * (c_val / rho - exit_c)
  b2_perm <- -(perm_exit^(1.0 - b2)) / (b2 * delta)
  pe_sol <- solve_entry_given_b2(rho, delta, c_val, inv, b1, b2, b2_perm, perm_exit)
  perm_entry <- pe_sol$p; a1_perm <- pe_sol$a1
  perm_res <- max(
    abs(b2_perm * perm_exit^b2 + perm_exit / delta - c_val / rho + exit_c),
    abs(b2 * b2_perm * perm_exit^(b2 - 1.0) + 1.0 / delta),
    abs(-a1_perm * perm_entry^b1 + b2_perm * perm_entry^b2 + perm_entry / delta - c_val / rho - inv),
    abs(-b1 * a1_perm * perm_entry^(b1 - 1.0) + b2 * b2_perm * perm_entry^(b2 - 1.0) + 1.0 / delta)
  )

  # Reversible Dixit (1989)
  rev <- solve_dixit1989_core(rho, delta, b1, b2, c_val, inv, exit_c)
  rev_exit <- rev$pl; rev_entry <- rev$ph
  a1_rev <- rev$x1 * (rev_entry^(-b1))
  b2_rev <- rev$x2 * (rev_exit^(-b2))
  rev_res <- max(
    abs(-a1_rev * rev_entry^b1 + b2_rev * rev_entry^b2 + rev_entry / delta - c_val / rho - inv),
    abs(-b1 * a1_rev * rev_entry^(b1 - 1.0) + b2 * b2_rev * rev_entry^(b2 - 1.0) + 1.0 / delta),
    abs(-a1_rev * rev_exit^b1 + b2_rev * rev_exit^b2 + rev_exit / delta - c_val / rho + exit_c),
    abs(-b1 * a1_rev * rev_exit^(b1 - 1.0) + b2 * b2_rev * rev_exit^(b2 - 1.0) + 1.0 / delta)
  )

  # Full 4-trigger hysteresis
  c_diff <- c_val - maint
  mr <- solve_dixit1989_core(rho, delta, b1, b2, c_diff, r_c, e_m)
  p_m <- mr$pl; p_r <- mr$ph; y1 <- mr$x1; y_delta <- mr$x2
  ratio <- (maint / rho - e_a) / (y1 * (1.0 - b1 / b2))
  p_a <- p_r * (ratio^(1.0 / b1))
  d1 <- y1 * (p_r^(-b1))
  d2 <- -(b1 / b2) * d1 * (p_a^(b1 - b2))
  cb2 <- d2 + y_delta * (p_m^(-b2))
  pi_sol <- solve_entry_given_b2(rho, delta, c_val, inv, b1, b2, cb2, p_m)
  p_i <- pi_sol$p; ca1 <- pi_sol$a1
  hyst_res <- max(
    abs(d1 * p_a^b1 + d2 * p_a^b2 - maint / rho + e_a),
    abs(b1 * d1 * p_a^(b1 - 1.0) + b2 * d2 * p_a^(b2 - 1.0)),
    abs((cb2 - d2) * p_m^b2 - d1 * p_m^b1 + p_m / delta - c_diff / rho + e_m),
    abs(b2 * (cb2 - d2) * p_m^(b2 - 1.0) - b1 * d1 * p_m^(b1 - 1.0) + 1.0 / delta),
    abs(d1 * p_r^b1 - (cb2 - d2) * p_r^b2 - p_r / delta + c_diff / rho + r_c),
    abs(b1 * d1 * p_r^(b1 - 1.0) - b2 * (cb2 - d2) * p_r^(b2 - 1.0) - 1.0 / delta),
    abs(-ca1 * p_i^b1 + cb2 * p_i^b2 + p_i / delta - c_val / rho - inv),
    abs(-b1 * ca1 * p_i^(b1 - 1.0) + b2 * cb2 * p_i^(b2 - 1.0) + 1.0 / delta)
  )

  list(
    beta1 = b1,
    beta2 = b2,
    root1_residual = roots$r1,
    root2_residual = roots$r2,
    entry_trigger = entry_p,
    marshallian_trigger = marsh,
    option_multiplier = mult,
    d_trigger_d_sigma = dp_dsig,
    perm_entry_trigger = perm_entry,
    perm_exit_trigger = perm_exit,
    perm_residual_norm = perm_res,
    dixit1989_entry_trigger = rev_entry,
    dixit1989_exit_trigger = rev_exit,
    dixit1989_residual_norm = rev_res,
    hyst_abandon_trigger = p_a,
    hyst_mothball_trigger = p_m,
    hyst_reactivate_trigger = p_r,
    hyst_invest_trigger = p_i,
    hyst_residual_norm = hyst_res
  )
}

# =============================================================================
# 5. Free-Boundary PDE Solvers (Steady-State Chebyshev + CN 200x1000)
# =============================================================================

solve_steady_state_pde_gbm <- function(rho, delta, sigma, c_val, lump_cost, far_field_x, mode, n_nodes = 36L) {
  d1 <- chebyshev_lobatto_basis(-1.0, 1.0, n_nodes)$d_x
  d2 <- d1 %*% d1
  sig2 <- sigma * sigma
  mu_x <- rho - delta - 0.5 * sig2
  roots <- fundamental_quadratic_roots(rho, delta, sigma)
  b1 <- roots$b1; b2 <- roots$b2
  xi_nodes <- -cos(pi * seq.int(0L, n_nodes - 1L) / (n_nodes - 1L))

  smooth_pasting <- function(x_star) {
    if (mode == "entry") {
      x_lo <- far_field_x; x_hi <- x_star
    } else {
      x_lo <- x_star; x_hi <- far_field_x
    }
    len <- x_hi - x_lo
    s <- 2.0 / len
    mat <- matrix(0.0, n_nodes, n_nodes)
    rhs <- numeric(n_nodes)
    x_nodes <- x_lo + 0.5 * (1.0 + xi_nodes) * len
    int_idx <- 2L:(n_nodes - 1L)
    mat[int_idx, ] <- 0.5 * sig2 * s * s * d2[int_idx, ] + mu_x * s * d1[int_idx, ]
    diag_idx <- cbind(int_idx, int_idx)
    mat[diag_idx] <- mat[diag_idx] - rho
    if (mode == "abandon") {
      rhs[int_idx] <- -(exp(x_nodes[int_idx]) - c_val)
    }

    if (mode == "entry") {
      mat[1L, ] <- s * d1[1L, ]
      mat[1L, 1L] <- mat[1L, 1L] - b1
      mat[n_nodes, n_nodes] <- 1.0
      rhs[n_nodes] <- exp(x_star) / delta - c_val / rho - lump_cost
      v <- as.numeric(solve(mat, rhs))
      return(s * sum(d1[n_nodes, ] * v) - exp(x_star) / delta)
    }
    mat[1L, 1L] <- 1.0
    rhs[1L] <- -lump_cost
    v_hi <- exp(x_hi) / delta - c_val / rho
    dv_hi <- exp(x_hi) / delta
    mat[n_nodes, ] <- s * d1[n_nodes, ]
    mat[n_nodes, n_nodes] <- mat[n_nodes, n_nodes] - b2
    rhs[n_nodes] <- dv_hi - b2 * v_hi
    v <- as.numeric(solve(mat, rhs))
    s * sum(d1[1L, ] * v)
  }

  if (mode == "entry") {
    x_marsh <- log(delta * (lump_cost + c_val / rho))
    xl <- max(far_field_x + 0.1, x_marsh + 1e-4)
    xh <- xl + 0.5
    sp_lo <- smooth_pasting(xl)
    while (sp_lo * smooth_pasting(xh) > 0.0) xh <- xh + 1.0
  } else {
    x_marsh <- log(delta * (c_val / rho - lump_cost))
    xh <- min(far_field_x - 0.1, x_marsh - 1e-4)
    xl <- xh - 0.5
    sp_hi <- smooth_pasting(xh)
    while (smooth_pasting(xl) * sp_hi > 0.0) xl <- xl - 1.0
  }

  x_star <- stats::uniroot(smooth_pasting, lower = xl, upper = xh, tol = 1e-14, maxiter = 200L)$root
  list(trigger = exp(x_star), residual = abs(smooth_pasting(x_star)))
}

solve_cn_200x1000_entry_gbm <- function(rho, delta, sigma, c_val, inv, entry_ref, n_x = 200L, n_tau = 1000L, horizon = 100.0) {
  x_min <- log(entry_ref * 0.02)
  x_max <- log(entry_ref * 4.0)
  dx <- (x_max - x_min) / n_x
  x_grid <- x_min + seq.int(0L, n_x) * dx
  payoff <- pmax(0.0, exp(x_grid) / delta - c_val / rho - inv)
  bc_left <- 0.0
  bc_right <- payoff[n_x + 1L]

  m <- n_x - 1L
  sig2 <- sigma * sigma
  mu_x <- rho - delta - 0.5 * sig2
  pe <- abs(mu_x) * dx / sig2
  eff_diff <- if (pe > 1.0) 0.5 * sig2 * (if (pe > 30.0) pe else pe / tanh(pe)) else 0.5 * sig2
  l_val <- eff_diff / (dx * dx) - 0.5 * mu_x / dx
  u_val <- eff_diff / (dx * dx) + 0.5 * mu_x / dx
  d_val <- -(l_val + u_val) - rho

  pay_int <- payoff[2L:n_x]
  dt_full <- horizon / n_tau
  rann_equiv <- min(2L, n_tau) # 4 half-steps
  n_cn <- n_tau - rann_equiv

  run_steps <- function(v_int, n_steps, dt_step, theta, max_res) {
    ci <- theta * dt_step
    ce <- (1.0 - theta) * dt_step
    a_lo <- -ci * l_val; a_di <- 1.0 - ci * d_val; a_up <- -ci * u_val
    b_lo <- ce * l_val; b_di <- 1.0 + ce * d_val; b_up <- ce * u_val

    d_mod <- numeric(m)
    m_fac <- numeric(m)
    d_mod[1L] <- a_di
    for (i in 2L:m) {
      mf <- a_lo / d_mod[i - 1L]
      m_fac[i] <- mf
      d_mod[i] <- a_di - mf * a_up
    }
    inv_d <- 1.0 / d_mod
    bc_l_term <- dt_step * l_val * bc_left
    bc_r_term <- dt_step * u_val * bc_right
    r_mod <- numeric(m)
    v_new <- numeric(m)
    rhs <- numeric(m)
    idx_mid <- 2L:(m - 1L)

    for (st in seq_len(n_steps)) {
      rhs[1L] <- b_di * v_int[1L] + b_up * v_int[2L] + bc_l_term
      rhs[idx_mid] <- b_lo * v_int[idx_mid - 1L] + b_di * v_int[idx_mid] + b_up * v_int[idx_mid + 1L]
      rhs[m] <- b_lo * v_int[m - 1L] + b_di * v_int[m] + bc_r_term

      r_mod[1L] <- rhs[1L]
      for (i in 2L:m) {
        r_mod[i] <- rhs[i] - m_fac[i] * r_mod[i - 1L]
      }

      vm <- r_mod[m] * inv_d[m]
      v_new[m] <- if (vm > pay_int[m]) vm else pay_int[m]
      for (i in seq.int(m - 1L, 1L, by = -1L)) {
        vi <- (r_mod[i] - a_up * v_new[i + 1L]) * inv_d[i]
        pi_v <- pay_int[i]
        v_new[i] <- if (vi > pi_v) vi else pi_v
      }
      v_int <- v_new
    }

    av <- a_di * v_int
    av[2L:m] <- av[2L:m] + a_lo * v_int[1L:(m - 1L)]
    av[1L:(m - 1L)] <- av[1L:(m - 1L)] + a_up * v_int[2L:m]
    comp <- max(abs(pmin(av - rhs, v_int - pay_int)))
    list(v_int = v_int, max_res = max(max_res, comp))
  }

  v_int <- pay_int
  max_res <- 0.0
  if (rann_equiv > 0L) {
    res1 <- run_steps(v_int, rann_equiv * 2L, 0.5 * dt_full, 1.0, max_res)
    v_int <- res1$v_int
    max_res <- res1$max_res
  }
  res2 <- run_steps(v_int, n_cn, dt_full, 0.5, max_res)
  v_final <- c(bc_left, res2$v_int, bc_right)
  max_res <- res2$max_res

  # Obstacle-defect sub-grid trigger extraction matching bench_python.py
  tol <- 1e-13
  trigger <- exp(x_grid[n_x + 1L])
  for (i in seq.int(n_x, 2L, by = -1L)) {
    e_i <- v_final[i] - payoff[i]
    e_next <- v_final[i + 1L] - payoff[i + 1L]
    if (e_i > tol * (1.0 + abs(payoff[i])) && e_next <= tol * (1.0 + abs(payoff[i + 1L]))) {
      e_prev <- max(0.0, v_final[i - 1L] - payoff[i - 1L])
      denom <- e_prev - 2.0 * e_i
      if (denom > 1e-13 * (1.0 + e_prev)) {
        frac <- max(0.0, min(2.0, 0.5 + e_i / denom))
      } else {
        s_i <- sqrt(e_i)
        s_p <- sqrt(e_prev)
        frac <- if (s_p > s_i + 1e-15) max(0.0, min(1.5, s_i / (s_p - s_i))) else 0.5
      }
      trigger <- exp(x_grid[i] + frac * dx)
      break
    }
  }
  list(trigger = trigger, max_lcp_residual = max_res)
}

# =============================================================================
# 6. 2-Factor Schwartz-Smith (2000) Analytical & Vectorized LSMC
# =============================================================================

schwartz_smith_european_call <- function(
    kappa, sigma_chi, lambda_chi, mu_xi, sigma_xi, lambda_xi,
    rho_cx, r, chi0, xi0, strike, maturity
) {
  e_kt <- exp(-kappa * maturity)
  phi1 <- maturity * one_minus_exp_over_x(kappa * maturity)
  phi2 <- maturity * one_minus_exp_over_x(2.0 * kappa * maturity)
  m_t <- e_kt * chi0 + xi0 + (mu_xi - lambda_xi) * maturity - lambda_chi * phi1
  v_t <- max(
    0.0,
    sigma_chi * sigma_chi * phi2 + sigma_xi * sigma_xi * maturity +
      2.0 * rho_cx * sigma_chi * sigma_xi * phi1
  )
  df <- exp(-r * maturity)
  forward <- exp(m_t + 0.5 * v_t)
  if (v_t <= 1e-28) {
    return(df * max(0.0, forward - strike))
  }
  std_t <- sqrt(v_t)
  d1 <- (log(forward / strike) + 0.5 * v_t) / std_t
  d2 <- d1 - std_t
  df * (forward * stats::pnorm(d1) - strike * stats::pnorm(d2))
}

cheb2d_total_deg3 <- function(x1, x2) {
  z1 <- pmin(1.5, pmax(-1.5, x1 / 3.0))
  z2 <- pmin(1.5, pmax(-1.5, x2 / 3.0))
  z1_2 <- z1 * z1
  z2_2 <- z2 * z2
  t1_0 <- rep(1.0, length(z1)); t1_1 <- z1; t1_2 <- 2.0 * z1_2 - 1.0; t1_3 <- 4.0 * z1_2 * z1 - 3.0 * z1
  t2_0 <- rep(1.0, length(z2)); t2_1 <- z2; t2_2 <- 2.0 * z2_2 - 1.0; t2_3 <- 4.0 * z2_2 * z2 - 3.0 * z2
  cbind(
    t1_0 * t2_0,
    t1_1 * t2_0, t1_0 * t2_1,
    t1_2 * t2_0, t1_1 * t2_1, t1_0 * t2_2,
    t1_3 * t2_0, t1_2 * t2_1, t1_1 * t2_2, t1_0 * t2_3
  )
}

solve_lsmc_schwartz_smith <- function(n_paths, n_steps, horizon, payoff_kind, n_oos_paths = 20000L, seed = SEED) {
  kappa <- 1.4; sigma_chi <- 0.28; lambda_chi <- 0.05
  mu_xi <- 0.02; sigma_xi <- 0.16; lambda_xi <- 0.03
  rho_cx <- 0.30; r <- 0.05; chi0 <- 0.0; xi0 <- 4.20

  n_paths <- as.integer(n_paths)
  if (n_paths %% 2L != 0L) n_paths <- n_paths + 1L
  n_steps <- as.integer(n_steps)
  half_m <- n_paths %/% 2L

  dt <- horizon / n_steps
  df <- exp(-r * dt)
  decay_chi <- exp(-kappa * dt)
  phi1 <- dt * one_minus_exp_over_x(kappa * dt)
  phi2 <- dt * one_minus_exp_over_x(2.0 * kappa * dt)
  drift_chi <- -lambda_chi * phi1
  drift_xi <- (mu_xi - lambda_xi) * dt
  s11 <- sigma_chi * sigma_chi * phi2
  s22 <- sigma_xi * sigma_xi * dt
  s12 <- rho_cx * sigma_chi * sigma_xi * phi1
  l11 <- sqrt(max(0.0, s11))
  l21 <- if (l11 > 1e-15) s12 / l11 else 0.0
  l22 <- sqrt(max(0.0, s22 - l21 * l21))

  if (payoff_kind == "spot_call") {
    strike <- exp(chi0 + xi0)
    eval_payoff <- function(c_arr, x_arr) pmax(0.0, exp(c_arr + x_arr) - strike)
    imm_val <- max(0.0, exp(chi0 + xi0) - strike)
  } else {
    op_cost <- 45.0; inv_cost <- 180.0; proj_life <- 10.0; q_nodes <- 16L
    gl <- gauss_legendre(q_nodes)
    half_l <- 0.5 * proj_life
    s_q <- half_l * (1.0 + gl$x)
    phi1_q <- s_q * one_minus_exp_over_x(kappa * s_q)
    phi2_q <- s_q * one_minus_exp_over_x(2.0 * kappa * s_q)
    a_q <- (mu_xi - lambda_xi) * s_q - lambda_chi * phi1_q + 0.5 * (
      sigma_chi * sigma_chi * phi2_q + sigma_xi * sigma_xi * s_q +
        2.0 * rho_cx * sigma_chi * sigma_xi * phi1_q
    )
    exp_k <- exp(-kappa * s_q)
    w_a <- half_l * gl$w * exp(-r * s_q + a_q)
    pv_cost <- op_cost * proj_life * one_minus_exp_over_x(r * proj_life) + inv_cost
    eval_payoff <- function(c_arr, x_arr) {
      rev_fac <- as.numeric(exp(outer(c_arr, exp_k)) %*% w_a)
      pmax(0.0, exp(x_arr) * rev_fac - pv_cost)
    }
    imm_val <- eval_payoff(chi0, xi0)[1L]
  }

  # Column-major storage (m_paths x n_steps) so each step k is contiguous in memory
  sim_paths <- function(m_paths) {
    hm <- m_paths %/% 2L
    chi_mat <- matrix(0.0, nrow = m_paths, ncol = n_steps)
    xi_mat <- matrix(0.0, nrow = m_paths, ncol = n_steps)
    c_pos <- rep(chi0, hm); c_neg <- rep(chi0, hm)
    x_pos <- rep(xi0, hm); x_neg <- rep(xi0, hm)
    idx_pos <- 1L:hm
    idx_neg <- (hm + 1L):m_paths
    for (k in seq_len(n_steps)) {
      z1 <- stats::rnorm(hm)
      z2 <- stats::rnorm(hm)
      dc <- l11 * z1
      dx <- l21 * z1 + l22 * z2
      c_pos <- decay_chi * c_pos + drift_chi + dc
      x_pos <- x_pos + drift_xi + dx
      c_neg <- decay_chi * c_neg + drift_chi - dc
      x_neg <- x_neg + drift_xi - dx
      chi_mat[idx_pos, k] <- c_pos
      chi_mat[idx_neg, k] <- c_neg
      xi_mat[idx_pos, k] <- x_pos
      xi_mat[idx_neg, k] <- x_neg
    }
    list(chi = chi_mat, xi = xi_mat)
  }

  set.seed(seed)
  paths <- sim_paths(n_paths)
  chi_p <- paths$chi
  xi_p <- paths$xi

  cashflow <- eval_payoff(chi_p[, n_steps], xi_p[, n_steps])
  stop_step <- ifelse(cashflow > 0.0, n_steps, 0L)
  models <- vector("list", n_steps - 1L)
  sqrt_lam <- sqrt(1e-12)
  eye_p <- sqrt_lam * diag(10L)
  zeros_p <- numeric(10L)

  for (k in seq.int(n_steps - 1L, 1L, by = -1L)) {
    cashflow <- cashflow * df
    c_col <- chi_p[, k]
    x_col <- xi_p[, k]
    h <- eval_payoff(c_col, x_col)
    itm <- which(h > 0.0)
    n_itm <- length(itm)
    if (n_itm <= 12L) {
      if (n_itm > 0L) {
        avg_cont <- mean(cashflow[itm])
        ex_loc <- h[itm] >= avg_cont
        ex_idx <- itm[ex_loc]
        cashflow[ex_idx] <- h[ex_idx]
        stop_step[ex_idx] <- k
      }
      next
    }
    ci <- c_col[itm]
    xi <- x_col[itm]
    mc <- mean(ci); mx <- mean(xi)
    sc <- stats::sd(ci); sx <- stats::sd(xi)
    isc <- if (is.finite(sc) && sc > 1e-12) 1.0 / sc else 1.0
    isx <- if (is.finite(sx) && sx > 1e-12) 1.0 / sx else 1.0
    X <- cheb2d_total_deg3((ci - mc) * isc, (xi - mx) * isx)
    y <- cashflow[itm]
    X_aug <- rbind(X, eye_p)
    y_aug <- c(y, zeros_p)
    beta <- stats::lm.fit(X_aug, y_aug)$coefficients
    beta[!is.finite(beta)] <- 0.0
    cont_hat <- as.numeric(X %*% beta)
    ex_loc <- h[itm] >= cont_hat
    ex_idx <- itm[ex_loc]
    cashflow[ex_idx] <- h[ex_idx]
    stop_step[ex_idx] <- k
    models[[k]] <- list(mc = mc, isc = isc, mx = mx, isx = isx, beta = beta)
  }

  pair_pv <- 0.5 * (cashflow[1L:half_m] + cashflow[(half_m + 1L):n_paths]) * df
  val_is <- max(imm_val, mean(pair_pv))
  se_is <- stats::sd(pair_pv) / sqrt(half_m)
  exercised <- stop_step > 0L
  ex_frac <- mean(exercised)
  mean_ex_t <- if (any(exercised)) mean(stop_step[exercised]) * dt else horizon

  val_oos <- NULL
  se_oos <- NULL
  if (n_oos_paths > 0L) {
    n_oos_paths <- as.integer(n_oos_paths)
    if (n_oos_paths %% 2L != 0L) n_oos_paths <- n_oos_paths + 1L
    set.seed(seed + 10007L)
    oos <- sim_paths(n_oos_paths)
    c_o <- oos$chi
    x_o <- oos$xi
    pv_o <- numeric(n_oos_paths)
    active <- rep(TRUE, n_oos_paths)
    for (k in seq_len(n_steps - 1L)) {
      reg <- models[[k]]
      if (is.null(reg) || !any(active)) next
      idx <- which(active)
      h <- eval_payoff(c_o[idx, k], x_o[idx, k])
      itm_loc <- which(h > 0.0)
      if (length(itm_loc) == 0L) next
      g_idx <- idx[itm_loc]
      X_o <- cheb2d_total_deg3((c_o[g_idx, k] - reg$mc) * reg$isc, (x_o[g_idx, k] - reg$mx) * reg$isx)
      ex <- h[itm_loc] >= as.numeric(X_o %*% reg$beta)
      if (any(ex)) {
        ex_g <- g_idx[ex]
        pv_o[ex_g] <- exp(-r * k * dt) * h[itm_loc[ex]]
        active[ex_g] <- FALSE
      }
    }
    if (any(active)) {
      idx <- which(active)
      pv_o[idx] <- exp(-r * horizon) * eval_payoff(c_o[idx, n_steps], x_o[idx, n_steps])
    }
    ho <- n_oos_paths %/% 2L
    pair_oos <- 0.5 * (pv_o[1L:ho] + pv_o[(ho + 1L):n_oos_paths])
    val_oos <- max(imm_val, mean(pair_oos))
    se_oos <- stats::sd(pair_oos) / sqrt(ho)
  }

  list(
    in_sample = val_is,
    se_in_sample = se_is,
    out_of_sample = val_oos,
    se_out_of_sample = se_oos,
    exercise_fraction = ex_frac,
    mean_exercise_time = mean_ex_t,
    n_paths_used = n_paths
  )
}

# =============================================================================
# 7. Salant (1976) OPEC Dominant-Firm Competitive-Fringe OLNE
# =============================================================================

solve_salant_olne <- function() {
  sc <- 600.0; sf <- 400.0; cc <- 10.0; cf <- 10.0; r <- 0.05; a <- 120.0; b <- 1.0
  delta <- a - cc
  delta_f <- a - 2.0 * cf + cc
  t_f <- solve_hotelling_g_equation(r, b * sf / delta_f)

  t_c <- t_f + (2.0 * b * sc / delta) + 1.0 / r
  for (iter in seq_len(64L)) {
    f <- 0.5 * delta * (t_c - t_f) -
      (0.5 * delta / r) * (1.0 - exp(-r * t_c)) +
      (0.5 * delta_f / r) * (1.0 - exp(-r * t_f)) +
      (cf - cc) * t_f - b * sc
    if (abs(f) <= 1e-14 * (1.0 + b * sc)) break
    fp <- 0.5 * delta * (1.0 - exp(-r * t_c))
    t_c <- max(t_f + 1e-12, t_c - f / fp)
  }

  lam_c <- delta * exp(-r * t_c)
  lam_f <- 0.5 * (delta_f * exp(-r * t_f) + lam_c)
  exp_int <- function(lo, hi) (exp(r * hi) - exp(r * lo)) / r
  sf_used <- (delta_f * t_f - (2.0 * lam_f - lam_c) * exp_int(0.0, t_f)) / b
  sc_used <- ((cf - cc) * t_f + (lam_f - lam_c) * exp_int(0.0, t_f)) / b +
    (delta * (t_c - t_f) - lam_c * exp_int(t_f, t_c)) / (2.0 * b)
  res_norm <- max(
    abs(sf_used - sf),
    abs(sc_used - sc),
    abs((cf + lam_f * exp(r * t_f)) - 0.5 * (a + cc + lam_c * exp(r * t_f)))
  )

  gl <- gauss_legendre(16L)
  gl_int <- function(ta, tb, fn) {
    mid <- 0.5 * (ta + tb)
    half <- 0.5 * (tb - ta)
    ts <- mid + half * gl$x
    half * sum(gl$w * fn(ts))
  }

  p1 <- function(t) cf + lam_f * exp(r * t)
  qc1 <- function(t) pmax(0.0, ((cf - cc) + (lam_f - lam_c) * exp(r * t)) / b)
  qf1 <- function(t) pmax(0.0, (delta_f - (2.0 * lam_f - lam_c) * exp(r * t)) / b)
  p2 <- function(t) 0.5 * (a + cc + lam_c * exp(r * t))
  qc2 <- function(t) pmax(0.0, (delta - lam_c * exp(r * t)) / (2.0 * b))

  fringe_npv <- gl_int(0.0, t_f, function(t) exp(-r * t) * (p1(t) - cf) * qf1(t))
  cartel_npv <- gl_int(0.0, t_f, function(t) exp(-r * t) * (p1(t) - cc) * qc1(t)) +
    gl_int(t_f, t_c, function(t) exp(-r * t) * (p2(t) - cc) * qc2(t))
  welfare <- gl_int(
    0.0, t_f,
    function(t) {
      qtot <- qc1(t) + qf1(t)
      exp(-r * t) * (a * qtot - 0.5 * b * qtot * qtot - cc * qc1(t) - cf * qf1(t))
    }
  ) + gl_int(
    t_f, t_c,
    function(t) {
      q2 <- qc2(t)
      exp(-r * t) * (a * q2 - 0.5 * b * q2 * q2 - cc * q2)
    }
  )

  comp <- solve_hotelling_analytical_linear(sc + sf, r, a, b, 10.0, monopoly = FALSE)
  mon <- solve_hotelling_analytical_linear(sc + sf, r, a, b, 10.0, monopoly = TRUE)

  list(
    t_phase0 = 0.0,
    t_fringe_exhaustion = t_f,
    t_cartel_exhaustion = t_c,
    competitive_exhaustion = comp$t_star,
    monopoly_exhaustion = mon$t_star,
    lambda_fringe = lam_f,
    lambda_cartel = lam_c,
    initial_price_nash = cf + lam_f,
    initial_price_comp = comp$p0,
    initial_price_mon = mon$p0,
    fringe_npv = fringe_npv,
    cartel_npv = cartel_npv,
    total_welfare = welfare,
    residual_norm = res_norm
  )
}

# =============================================================================
# 8. Empirical Calibration & Econometric Inference
# =============================================================================

estimate_gbm_mle <- function(prices, dt_years) {
  log_rets <- diff(log(prices))
  n <- length(log_rets)
  r_bar <- mean(log_rets)
  s_r2 <- stats::var(log_rets)
  mle_r2 <- s_r2 * (n - 1.0) / n
  sigma <- sqrt(s_r2 / dt_years)
  alpha <- r_bar / dt_years + 0.5 * sigma * sigma
  se_sigma <- sigma / sqrt(2.0 * (n - 1.0))
  se_alpha <- sqrt((sigma * sigma) / (n * dt_years) + (sigma^4) / (2.0 * (n - 1.0)))
  ll <- -0.5 * n * (log(2.0 * pi * mle_r2) + 1.0)
  list(
    alpha = alpha,
    sigma = sigma,
    se_alpha = se_alpha,
    se_sigma = se_sigma,
    log_likelihood = ll,
    aic = 4.0 - 2.0 * ll,
    bic = 2.0 * log(n) - 2.0 * ll
  )
}

ou_analytical_std_errors <- function(y, dt, kappa, theta, sigma) {
  n <- length(y) - 1L
  phi <- exp(-kappa * dt)
  one_m_phi <- -expm1(-kappa * dt)
  c_val <- theta * one_m_phi
  u <- 2.0 * kappa * dt
  v <- sigma * sigma * dt * one_minus_exp_over_x(u)
  yp <- y[1L:n]
  e <- y[2L:(n + 1L)] - c_val - phi * yp
  s_yp <- sum(yp)
  s_yp2 <- sum(yp * yp)
  s_e <- sum(e)
  s_eyp <- sum(e * yp)
  s_e2 <- sum(e * e)
  i_pcv <- matrix(
    c(
      s_yp2 / v, s_yp / v, s_eyp / (v * v),
      s_yp / v, n / v, s_e / (v * v),
      s_eyp / (v * v), s_e / (v * v), -0.5 * n / (v * v) + s_e2 / (v^3)
    ),
    nrow = 3L, ncol = 3L, byrow = TRUE
  )
  if (abs(u) < 1e-4) {
    dv_dk <- sigma * sigma * dt * dt * (-1.0 + (2.0 / 3.0) * u - 0.25 * u * u + (1.0 / 15.0) * (u^3))
  } else {
    e2 <- exp(-u)
    dv_dk <- sigma * sigma * (-(1.0 - e2) / (2.0 * kappa * kappa) + dt * e2 / kappa)
  }
  jac <- matrix(
    c(
      -dt * phi, 0.0, 0.0,
      theta * dt * phi, one_m_phi, 0.0,
      dv_dk, 0.0, 2.0 * v / sigma
    ),
    nrow = 3L, ncol = 3L, byrow = TRUE
  )
  info <- t(jac) %*% i_pcv %*% jac
  sqrt(diag(solve(info)))
}

ou_log_likelihood <- function(y, dt, kappa, theta, sigma) {
  if (kappa <= 0.0 || sigma <= 0.0) return(-Inf)
  phi <- exp(-kappa * dt)
  c_val <- theta * (1.0 - phi)
  var_eps <- sigma * sigma * dt * one_minus_exp_over_x(2.0 * kappa * dt)
  if (var_eps <= 1e-30) return(-Inf)
  n <- length(y) - 1L
  e <- y[2L:(n + 1L)] - c_val - phi * y[1L:n]
  -0.5 * (n * log(2.0 * pi * var_eps) + sum(e * e) / var_eps)
}

estimate_ou_mle <- function(prices, dt_years) {
  y <- log(prices)
  n <- length(y) - 1L
  yp <- y[1L:n]
  yc <- y[2L:(n + 1L)]
  mp <- mean(yp); mc <- mean(yc)
  dx <- yp - mp; dy <- yc - mc
  phi <- sum(dx * dy) / sum(dx * dx)
  if (!(phi > 0.0 && phi < 1.0)) {
    return(list(stationary = FALSE))
  }
  c_hat <- mc - phi * mp
  resid <- yc - c_hat - phi * yp
  sig_eps2 <- mean(resid * resid)
  kappa <- -log(phi) / dt_years
  theta <- c_hat / (1.0 - phi)
  sigma <- sqrt(2.0 * kappa * sig_eps2 / (1.0 - phi * phi))
  ll <- ou_log_likelihood(y, dt_years, kappa, theta, sigma)
  ses <- ou_analytical_std_errors(y, dt_years, kappa, theta, sigma)
  list(
    stationary = TRUE,
    kappa = kappa,
    theta = theta,
    sigma = sigma,
    se_kappa = ses[1L],
    se_theta = ses[2L],
    se_sigma = ses[3L],
    log_likelihood = ll,
    half_life_years = log(2.0) / kappa
  )
}

run_schwartz_smith_kalman <- function(y, dt, kappa, mu_xi, sigma_chi, sigma_xi, rho, sigma_obs = 0.0, store_series = FALSE) {
  if (kappa <= 0.0 || sigma_chi <= 0.0 || sigma_xi <= 0.0 || sigma_obs < 0.0 || abs(rho) >= 0.9999) {
    return(list(ll = -Inf, innov = NULL))
  }
  phi <- exp(-kappa * dt)
  phi1 <- dt * one_minus_exp_over_x(kappa * dt)
  phi2 <- dt * one_minus_exp_over_x(2.0 * kappa * dt)
  q11 <- sigma_chi * sigma_chi * phi2
  q22 <- sigma_xi * sigma_xi * dt
  q12 <- rho * sigma_chi * sigma_xi * phi1
  r_obs <- sigma_obs * sigma_obs
  d_xi <- mu_xi * dt

  v_chi <- (sigma_chi * sigma_chi) / (2.0 * kappa)
  x1 <- 0.0
  x2 <- y[1L]
  p11 <- v_chi
  p12 <- -v_chi
  p22 <- v_chi + r_obs
  log_2pi <- log(2.0 * pi)
  ll <- 0.0
  n <- length(y)
  innov <- if (store_series) numeric(n - 1L) else NULL
  phi_sq <- phi * phi

  for (idx in 2L:n) {
    x1_p <- phi * x1
    x2_p <- x2 + d_xi
    p11_p <- phi_sq * p11 + q11
    p12_p <- phi * p12 + q12
    p22_p <- p22 + q22
    v_t <- y[idx] - (x1_p + x2_p)
    f_t <- p11_p + 2.0 * p12_p + p22_p + r_obs
    if (!is.finite(f_t) || f_t <= 1e-18) {
      return(list(ll = -Inf, innov = NULL))
    }
    ll <- ll - 0.5 * (log_2pi + log(f_t) + (v_t * v_t) / f_t)
    k1 <- (p11_p + p12_p) / f_t
    k2 <- (p12_p + p22_p) / f_t
    x1 <- x1_p + k1 * v_t
    x2 <- x2_p + k2 * v_t
    m11 <- 1.0 - k1
    m12 <- -k1
    m21 <- -k2
    m22 <- 1.0 - k2
    a11 <- m11 * p11_p + m12 * p12_p
    a12 <- m11 * p12_p + m12 * p22_p
    a21 <- m21 * p11_p + m22 * p12_p
    a22 <- m21 * p12_p + m22 * p22_p
    p11 <- max(0.0, a11 * m11 + a12 * m12 + k1 * k1 * r_obs)
    p12 <- a11 * m21 + a12 * m22 + k1 * k2 * r_obs
    p22 <- max(0.0, a21 * m21 + a22 * m22 + k2 * k2 * r_obs)
    if (store_series) {
      innov[idx - 1L] <- v_t / sqrt(f_t)
    }
  }
  list(ll = ll, innov = innov)
}

estimate_schwartz_smith_kalman <- function(prices, dt) {
  y <- log(prices)
  gbm <- estimate_gbm_mle(prices, dt)
  ou <- estimate_ou_mle(prices, dt)
  ou_kappa0 <- if (isTRUE(ou$stationary)) min(4.0, max(0.15, ou$kappa)) else 0.8

  unpack <- function(u) {
    c(
      exp(max(-6.0, min(4.0, u[1L]))),
      max(-5.0, min(5.0, u[2L])),
      exp(max(-8.0, min(3.0, u[3L]))),
      exp(max(-8.0, min(3.0, u[4L]))),
      0.995 * tanh(max(-5.0, min(5.0, u[5L])))
    )
  }

  neg_ll <- function(u) {
    p <- unpack(u)
    ll <- run_schwartz_smith_kalman(y, dt, p[1L], p[2L], p[3L], p[4L], p[5L], 0.0, FALSE)$ll
    if (is.finite(ll)) -ll else 1e30
  }

  mu0 <- gbm$alpha - 0.5 * gbm$sigma * gbm$sigma
  init <- c(
    log(ou_kappa0),
    mu0,
    log(max(0.05, 0.7 * gbm$sigma)),
    log(max(0.05, 0.6 * gbm$sigma)),
    0.1
  )
  nm <- stats::optim(init, neg_ll, method = "Nelder-Mead", control = list(maxit = 600L, reltol = 1e-10))
  bfgs <- tryCatch(
    stats::optim(nm$par, neg_ll, method = "BFGS", control = list(maxit = 200L, reltol = 1e-10)),
    error = function(e) nm
  )
  best_u <- if (is.finite(bfgs$value) && bfgs$value <= nm$value) bfgs$par else nm$par
  p <- unpack(best_u)
  kf <- run_schwartz_smith_kalman(y, dt, p[1L], p[2L], p[3L], p[4L], p[5L], 0.0, TRUE)
  list(
    kappa = p[1L],
    mu_xi = p[2L],
    sigma_chi = p[3L],
    sigma_xi = p[4L],
    rho_chi_xi = p[5L],
    log_likelihood = kf$ll,
    std_innovations = kf$innov
  )
}

compute_mean_reversion_test <- function(prices, clusters) {
  log_p <- log(prices)
  dy <- diff(log_p)
  n <- length(dy)
  k <- 2L
  X <- cbind(1.0, log_p[1L:n])
  qrx <- qr(X)
  beta <- as.numeric(qr.coef(qrx, dy))
  resid <- dy - as.numeric(X %*% beta)
  ssr <- sum(resid * resid)
  tss <- sum((dy - mean(dy))^2)
  r2 <- if (tss > 1e-30) max(0.0, min(1.0, 1.0 - ssr / tss)) else 0.0
  R_inv <- backsolve(qr.R(qrx), diag(k))
  xtx_inv <- tcrossprod(R_inv)
  s2 <- ssr / (n - k)
  se_cl <- sqrt(max(0.0, s2 * xtx_inv[2L, 2L]))

  scale <- n / (n - k)
  XU <- X * resid
  meat_hc1 <- crossprod(XU)
  vcov_hc1 <- scale * (xtx_inv %*% meat_hc1 %*% xtx_inv)
  se_hc1 <- sqrt(max(0.0, vcov_hc1[2L, 2L]))

  lags <- max(1L, min(n - 2L, as.integer(floor(4.0 * ((n / 100.0)^(2.0 / 9.0))))))
  meat_hac <- meat_hc1
  for (lag in seq_len(lags)) {
    w <- 1.0 - lag / (lags + 1.0)
    cross <- crossprod(XU[(lag + 1L):n, , drop = FALSE], XU[1L:(n - lag), , drop = FALSE])
    meat_hac <- meat_hac + w * (cross + t(cross))
  }
  vcov_hac <- scale * (xtx_inv %*% meat_hac %*% xtx_inv)
  se_nw <- sqrt(max(0.0, vcov_hac[2L, 2L]))
  t_hac <- beta[2L] / se_nw
  p_hac <- 2.0 * stats::pt(-abs(t_hac), df = n - k)

  se_cluster <- NULL
  if (!is.null(clusters)) {
    cl <- if (length(clusters) == length(prices)) clusters[2L:length(clusters)] else clusters
    uniq <- unique(cl)
    g <- length(uniq)
    if (g >= 2L) {
      meat_c <- matrix(0.0, k, k)
      for (gid in uniq) {
        sg <- colSums(XU[cl == gid, , drop = FALSE])
        meat_c <- meat_c + tcrossprod(sg)
      }
      scale_c <- (g / (g - 1.0)) * ((n - 1.0) / (n - k))
      vcov_c <- scale_c * (xtx_inv %*% meat_c %*% xtx_inv)
      se_cluster <- sqrt(max(0.0, vcov_c[2L, 2L]))
    }
  }

  list(
    mr_intercept = beta[1L],
    mr_slope_beta = beta[2L],
    mr_se_classical = se_cl,
    mr_se_hc1 = se_hc1,
    mr_se_newey_west = se_nw,
    mr_se_cluster = se_cluster,
    mr_t_stat_hac = t_hac,
    mr_p_value_hac = p_hac,
    mr_r_squared = r2
  )
}

compute_diagnostics <- function(series, lags = 12L) {
  n <- length(series)
  d <- series - mean(series)
  mle_var <- mean(d * d)
  skew <- mean(d^3) / (mle_var^1.5)
  ex_kurt <- mean(d^4) / (mle_var * mle_var) - 3.0
  jb <- (n / 6.0) * (skew * skew + 0.25 * ex_kurt * ex_kurt)
  denom <- n * mle_var
  q_sum <- 0.0
  for (lag in seq_len(lags)) {
    rho_l <- sum(d[(lag + 1L):n] * d[1L:(n - lag)]) / denom
    q_sum <- q_sum + (rho_l * rho_l) / (n - lag)
  }
  lb_q <- n * (n + 2.0) * q_sum
  dw <- sum(diff(series)^2) / sum(series * series)
  list(ljung_box_q12 = lb_q, jarque_bera = jb, durbin_watson = dw)
}

stationary_block_bootstrap_gbm_sigma_se <- function(prices, dt_years, reps = 500L, expected_block_len = 9.0, seed = 2026L) {
  rets <- diff(log(prices))
  n <- length(rets)
  p_new <- 1.0 / expected_block_len
  set.seed(seed)
  starts <- matrix(sample.int(n, reps * n, replace = TRUE), nrow = reps, ncol = n)
  jumps <- matrix(stats::runif(reps * n) < p_new, nrow = reps, ncol = n)
  jumps[, 1L] <- TRUE
  idx <- matrix(0L, nrow = reps, ncol = n)
  idx[, 1L] <- starts[, 1L]
  for (st in 2L:n) {
    prev_next <- (idx[, st - 1L] %% n) + 1L
    idx[, st] <- ifelse(jumps[, st], starts[, st], prev_next)
  }
  boot_rets <- matrix(rets[idx], nrow = reps, ncol = n)
  row_means <- rowMeans(boot_rets)
  row_vars <- rowSums((boot_rets - row_means)^2) / (n - 1.0)
  sigmas <- sqrt(row_vars / dt_years)
  stats::sd(sigmas)
}

# =============================================================================
# 9. Full Parity & Scale Benchmark Suites
# =============================================================================

run_parity_suite <- function(csv_path, lsmc_paths = 50000L, commodity = NULL) {
  t0 <- proc.time()[["elapsed"]]
  series <- load_pinksheet_series(csv_path, commodity = commodity)
  prices <- series$prices
  dt <- series$dt_years
  clusters <- decade_clusters_from_dates(series$dates)

  # 1. Hotelling (1931)
  h_ana_c <- solve_hotelling_analytical_linear(100.0, 0.05, 120.0, 2.0, 20.0, monopoly = FALSE)
  h_ana_m <- solve_hotelling_analytical_linear(100.0, 0.05, 120.0, 2.0, 20.0, monopoly = TRUE)
  h_bvp_c <- solve_hotelling_bvp_linear_comp(100.0, 0.05, 120.0, 2.0, 20.0, n_steps = 500L, tol = 1e-12)
  h_cheb_c <- solve_hotelling_chebyshev_hjb(100.0, 0.05, 120.0, 2.0, 20.0, n_nodes = 48L, s_min = 1.0, s_max = 100.0, tol = 1e-12)
  h_vfi_c <- solve_hotelling_vfi_100p(100.0, 0.05, 120.0, 2.0, 20.0, periods = 100L, dt = 0.15, n_grid = 201L)

  # 2. Pindyck (1978)
  pindyck <- solve_pindyck_bvp()

  # 3. Dixit-Pindyck (1994)
  ro <- solve_real_options_suite()

  # 4. PDEs
  ss_entry <- solve_steady_state_pde_gbm(0.08, 0.04, 0.25, 10.0, 100.0, log(ro$entry_trigger * 0.01), "entry", 36L)
  ss_ab <- solve_steady_state_pde_gbm(0.08, 0.04, 0.25, 10.0, 10.0, log(ro$perm_exit_trigger * 100.0), "abandon", 36L)
  cn_entry <- solve_cn_200x1000_entry_gbm(0.08, 0.04, 0.25, 10.0, 100.0, ro$entry_trigger, n_x = 200L, n_tau = 1000L, horizon = 100.0)

  # 5. LSMC (spot call, horizon 3.0)
  strike <- exp(4.20)
  euro_exact <- schwartz_smith_european_call(1.4, 0.28, 0.05, 0.02, 0.16, 0.03, 0.30, 0.05, 0.0, 4.20, strike, 3.0)
  lsmc <- solve_lsmc_schwartz_smith(
    n_paths = lsmc_paths,
    n_steps = 50L,
    horizon = 3.0,
    payoff_kind = "spot_call",
    n_oos_paths = max(2000L, as.integer(lsmc_paths * 2L %/% 5L)),
    seed = SEED
  )

  # 6. Salant (1976)
  salant <- solve_salant_olne()

  # 7. Empirical calibration
  gbm_emp <- estimate_gbm_mle(prices, dt)
  ou_emp <- estimate_ou_mle(prices, dt)
  ss_emp <- estimate_schwartz_smith_kalman(prices, dt)
  mr_emp <- compute_mean_reversion_test(prices, clusters)
  diag_emp <- compute_diagnostics(ss_emp$std_innovations, lags = 12L)
  lr_stat <- if (isTRUE(ou_emp$stationary)) max(0.0, 2.0 * (ss_emp$log_likelihood - ou_emp$log_likelihood)) else NULL
  lr_pval <- if (!is.null(lr_stat)) stats::pchisq(lr_stat, df = 2.0, lower.tail = FALSE) else NULL
  boot_se_sigma <- stationary_block_bootstrap_gbm_sigma_se(prices, dt, reps = 500L, expected_block_len = 9.0, seed = 2026L)

  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  ou_out <- if (isTRUE(ou_emp$stationary)) {
    list(
      stationary = TRUE,
      kappa = ou_emp$kappa,
      theta = ou_emp$theta,
      sigma = ou_emp$sigma,
      se_kappa = ou_emp$se_kappa,
      se_theta = ou_emp$se_theta,
      se_sigma = ou_emp$se_sigma,
      log_likelihood = ou_emp$log_likelihood,
      half_life_years = ou_emp$half_life_years
    )
  } else {
    list(stationary = FALSE)
  }

  emp_out <- c(
    list(
      gbm_alpha = gbm_emp$alpha,
      gbm_sigma = gbm_emp$sigma,
      gbm_se_alpha = gbm_emp$se_alpha,
      gbm_se_sigma = gbm_emp$se_sigma,
      gbm_boot_se_sigma = boot_se_sigma,
      gbm_log_likelihood = gbm_emp$log_likelihood,
      ou = ou_out,
      ss_kappa = ss_emp$kappa,
      ss_mu_xi = ss_emp$mu_xi,
      ss_sigma_chi = ss_emp$sigma_chi,
      ss_sigma_xi = ss_emp$sigma_xi,
      ss_rho_chi_xi = ss_emp$rho_chi_xi,
      ss_log_likelihood = ss_emp$log_likelihood
    ),
    mr_emp,
    list(
      lr_ou_vs_ss_stat = lr_stat,
      lr_ou_vs_ss_p_value = lr_pval,
      kalman_ljung_box_q12 = diag_emp$ljung_box_q12,
      kalman_jarque_bera = diag_emp$jarque_bera,
      kalman_durbin_watson = diag_emp$durbin_watson
    )
  )

  metrics <- list(
    input = as.character(csv_path),
    commodity = series$commodity,
    n_observations = as.integer(length(prices)),
    hotelling = list(
      comp_t_analytical = h_ana_c$t_star,
      comp_t_bvp = h_bvp_c$t_star,
      comp_bvp_t_rel_err = abs(h_bvp_c$t_star - h_ana_c$t_star) / h_ana_c$t_star,
      comp_p0_analytical = h_ana_c$p0,
      comp_rent0_analytical = h_ana_c$rent0,
      comp_rent0_bvp = h_bvp_c$rent0,
      comp_rent0_chebyshev = h_cheb_c$rent0,
      comp_bvp_rent_rel_err = abs(h_bvp_c$rent0 - h_ana_c$rent0) / h_ana_c$rent0,
      comp_cheb_rent_rel_err = abs(h_cheb_c$rent0 - h_ana_c$rent0) / h_ana_c$rent0,
      comp_pv_analytical = h_ana_c$pv,
      comp_pv_chebyshev = h_cheb_c$pv,
      comp_cheb_pv_rel_err = abs(h_cheb_c$pv - h_ana_c$pv) / h_ana_c$pv,
      comp_pv_vfi_100p = h_vfi_c$pv,
      comp_vfi_pv_rel_err = abs(h_vfi_c$pv - h_ana_c$pv) / h_ana_c$pv,
      mon_t_analytical = h_ana_m$t_star,
      mon_p0_analytical = h_ana_m$p0,
      mon_pv_analytical = h_ana_m$pv
    ),
    pindyck = pindyck,
    real_options = ro,
    pde = list(
      ss_entry_trigger = ss_entry$trigger,
      ss_entry_rel_err = abs(ss_entry$trigger - ro$entry_trigger) / ro$entry_trigger,
      ss_entry_residual = ss_entry$residual,
      ss_abandon_trigger = ss_ab$trigger,
      ss_abandon_rel_err = abs(ss_ab$trigger - ro$perm_exit_trigger) / ro$perm_exit_trigger,
      ss_abandon_residual = ss_ab$residual,
      cn_200x1000_trigger = cn_entry$trigger,
      cn_200x1000_rel_err = abs(cn_entry$trigger - ro$entry_trigger) / ro$entry_trigger,
      cn_max_lcp_residual = cn_entry$max_lcp_residual
    ),
    lsmc = list(
      spot0 = strike,
      european_call_exact = euro_exact,
      american_in_sample = lsmc$in_sample,
      se_in_sample = lsmc$se_in_sample,
      american_out_of_sample = lsmc$out_of_sample,
      se_out_of_sample = lsmc$se_out_of_sample,
      exercise_fraction = lsmc$exercise_fraction,
      mean_exercise_time = lsmc$mean_exercise_time,
      n_paths_used = as.integer(lsmc$n_paths_used)
    ),
    salant = salant,
    empirical = emp_out,
    elapsed_ms = elapsed_ms
  )

  list(metrics = metrics, elapsed_ms = elapsed_ms)
}

run_single_bench_pass <- function(csv_path, lsmc_paths = 50000L, commodity = NULL) {
  t_total <- proc.time()[["elapsed"]]

  # 1. Hotelling 100-period VFI + Chebyshev HJB (36 nodes, s_min = 2.0)
  t_h <- proc.time()[["elapsed"]]
  h_ana <- solve_hotelling_analytical_linear(100.0, 0.05, 120.0, 2.0, 20.0, monopoly = FALSE)
  h_vfi <- solve_hotelling_vfi_100p(100.0, 0.05, 120.0, 2.0, 20.0, periods = 100L, dt = 0.15, n_grid = 201L)
  h_cheb <- solve_hotelling_chebyshev_hjb(100.0, 0.05, 120.0, 2.0, 20.0, n_nodes = 36L, s_min = 2.0, s_max = 100.0, tol = 1e-12)
  h_rent_err <- abs(h_cheb$rent0 - h_ana$rent0) / h_ana$rent0
  hotelling_ms <- (proc.time()[["elapsed"]] - t_h) * 1000.0

  # 2. Dixit-Pindyck + 200x1000 CN PDE + steady-state Chebyshev PDE
  t_p <- proc.time()[["elapsed"]]
  b1 <- fundamental_quadratic_roots(0.08, 0.04, 0.25)$b1
  dp_trig <- (b1 / (b1 - 1.0)) * 0.04 * (100.0 + 10.0 / 0.08)
  cn <- solve_cn_200x1000_entry_gbm(0.08, 0.04, 0.25, 10.0, 100.0, dp_trig, n_x = 200L, n_tau = 1000L, horizon = 100.0)
  ss_pde <- solve_steady_state_pde_gbm(0.08, 0.04, 0.25, 10.0, 100.0, log(dp_trig * 0.01), "entry", 36L)
  pde_ss_err <- abs(ss_pde$trigger - dp_trig) / dp_trig
  pde_ms <- (proc.time()[["elapsed"]] - t_p) * 1000.0

  # 3. 50,000-path 2F Schwartz-Smith LSMC (ProjectInvestment, horizon 5.0, 20k OOS)
  t_l <- proc.time()[["elapsed"]]
  lsmc <- solve_lsmc_schwartz_smith(
    n_paths = lsmc_paths,
    n_steps = 50L,
    horizon = 5.0,
    payoff_kind = "project",
    n_oos_paths = 20000L,
    seed = SEED
  )
  lsmc_ms <- (proc.time()[["elapsed"]] - t_l) * 1000.0

  # 4. Salant OLNE
  t_s <- proc.time()[["elapsed"]]
  salant <- solve_salant_olne()
  salant_ms <- (proc.time()[["elapsed"]] - t_s) * 1000.0

  # 5. Empirical CSV load + GBM MLE + OU MLE
  t_e <- proc.time()[["elapsed"]]
  series <- load_pinksheet_series(csv_path, commodity = commodity)
  gbm <- estimate_gbm_mle(series$prices, series$dt_years)
  ou <- estimate_ou_mle(series$prices, series$dt_years)
  empirical_ms <- (proc.time()[["elapsed"]] - t_e) * 1000.0
  total_ms <- (proc.time()[["elapsed"]] - t_total) * 1000.0

  list(
    total_ms = total_ms,
    hotelling_ms = hotelling_ms,
    pde_ms = pde_ms,
    lsmc_ms = lsmc_ms,
    salant_ms = salant_ms,
    empirical_ms = empirical_ms,
    hotelling_chebyshev_rent_rel_err = h_rent_err,
    hotelling_100p_vfi_pv = h_vfi$pv,
    dixit_pindyck_trigger = dp_trig,
    pde_steady_state_rel_err = pde_ss_err,
    pde_200x1000_cn_trigger = cn$trigger,
    lsmc_50k_in_sample = lsmc$in_sample,
    lsmc_50k_se = lsmc$se_in_sample,
    lsmc_50k_out_of_sample = lsmc$out_of_sample,
    salant_residual_norm = salant$residual_norm,
    empirical_series = sprintf("%s (%s)", series$commodity, series$unit),
    empirical_obs = as.integer(length(series$prices)),
    empirical_gbm_sigma = gbm$sigma,
    empirical_ou_kappa = if (isTRUE(ou$stationary)) ou$kappa else NULL
  )
}

main <- function() {
  t_start_all <- proc.time()[["elapsed"]]
  root <- repo_root()
  cfg <- parse_cli_args(commandArgs(trailingOnly = TRUE), root)

  # 1. Parity suite on parity.csv (exact same metric keys as python_results.json)
  parity_res <- run_parity_suite(cfg$parity_csv, lsmc_paths = cfg$paths)

  # 2. Cold warmup + timed warm scale benchmark runs on scale.csv (matching Rust/Python/Stata)
  target_runs <- max(1L, as.integer(cfg$runs))
  cold_pass <- run_single_bench_pass(cfg$scale_csv, lsmc_paths = cfg$paths)
  cold_ms <- cold_pass$total_ms
  scale_n <- cold_pass$empirical_obs

  runs_list <- list()
  run_times_ms <- numeric(0L)

  for (r_idx in seq_len(target_runs)) {
    elapsed_so_far_ms <- (proc.time()[["elapsed"]] - t_start_all) * 1000.0
    est_next_ms <- if (r_idx == 1L) cold_ms else run_times_ms[r_idx - 1L]
    if (r_idx > 1L && est_next_ms > SINGLE_RUN_SKIP_MULTI_MS) break
    if (length(run_times_ms) >= 1L && elapsed_so_far_ms + est_next_ms > TOTAL_RUNTIME_CAP_MS) break
    if (r_idx == 1L && elapsed_so_far_ms + cold_ms > TOTAL_RUNTIME_CAP_MS) break
    pass <- run_single_bench_pass(cfg$scale_csv, lsmc_paths = cfg$paths)
    runs_list[[r_idx]] <- pass
    run_times_ms <- c(run_times_ms, pass$total_ms)
  }
  if (length(runs_list) == 0L) {
    runs_list[[1L]] <- cold_pass
    run_times_ms <- c(cold_ms)
  }

  last_pass <- runs_list[[length(runs_list)]]
  scale_bench <- list(
    input = as.character(cfg$scale_csv),
    runs = as.integer(length(run_times_ms)),
    lsmc_paths = as.integer(cfg$paths),
    cold_elapsed_ms = cold_ms,
    warm_runs_ms = as_json_array(run_times_ms),
    median_warm_ms = stats::median(run_times_ms),
    hotelling_ms = stats::median(vapply(runs_list, function(w) w$hotelling_ms, numeric(1L))),
    pde_ms = stats::median(vapply(runs_list, function(w) w$pde_ms, numeric(1L))),
    lsmc_ms = stats::median(vapply(runs_list, function(w) w$lsmc_ms, numeric(1L))),
    salant_ms = stats::median(vapply(runs_list, function(w) w$salant_ms, numeric(1L))),
    empirical_ms = stats::median(vapply(runs_list, function(w) w$empirical_ms, numeric(1L))),
    hotelling_chebyshev_rent_rel_err = last_pass$hotelling_chebyshev_rent_rel_err,
    hotelling_100p_vfi_pv = last_pass$hotelling_100p_vfi_pv,
    dixit_pindyck_trigger = last_pass$dixit_pindyck_trigger,
    pde_steady_state_rel_err = last_pass$pde_steady_state_rel_err,
    pde_200x1000_cn_trigger = last_pass$pde_200x1000_cn_trigger,
    lsmc_50k_in_sample = last_pass$lsmc_50k_in_sample,
    lsmc_50k_se = last_pass$lsmc_50k_se,
    lsmc_50k_out_of_sample = last_pass$lsmc_50k_out_of_sample,
    salant_residual_norm = last_pass$salant_residual_norm,
    empirical_series = last_pass$empirical_series,
    empirical_obs = last_pass$empirical_obs,
    empirical_gbm_sigma = last_pass$empirical_gbm_sigma,
    empirical_ou_kappa = last_pass$empirical_ou_kappa
  )

  results <- list(
    engine = "R",
    r_version = R.version.string,
    parity_metrics = parity_res$metrics,
    parity_ms = parity_res$elapsed_ms,
    scale_ms_median = stats::median(run_times_ms),
    scale_runs_ms = as_json_array(run_times_ms),
    scale_n = as.integer(scale_n),
    scale_bench = scale_bench
  )

  out_dir <- dirname(cfg$output)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  }
  writeLines(to_json(results), con = cfg$output, useBytes = TRUE)

  cat(sprintf(
    "{\"output\": %s, \"parity_ms\": %.3f, \"scale_ms_median\": %.3f, \"runs_completed\": %d, \"scale_n\": %d}\n",
    json_escape(cfg$output),
    parity_res$elapsed_ms,
    results$scale_ms_median,
    length(run_times_ms),
    scale_n
  ))
}

main()
