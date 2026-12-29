# Zero-extra-crate R wrapper for the pure-Rust `hotelling-rs` engine.
#
# Marshals R numeric vectors, data.frames / data.tables, or CSV paths into the
# compiled `hotelling` CLI binary (package `hotelling-cli`) via
# `data.table::fwrite` and returns tidy R lists and `data.frame` objects.
#
# Uses only base R + `data.table::fwrite` (zero `jsonlite` required; a compact
# pure-R RFC-8259 JSON parser is built in).
#
# Quick start:
#   source("wrappers/r/hotelling.R")
#   ro  <- hotelling_real_options(rho = 0.08, delta = 0.04, sigma = 0.25)
#   est <- hotelling_estimate(df, price_col = "value", date_col = "date", dt = 1/12)

# ---------------------------------------------------------------------------
# 1. Binary Discovery & Process Execution
# ---------------------------------------------------------------------------

.hotelling_script_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE)
    return(normalizePath(file.path(dirname(script_path), "..", ".."), mustWork = FALSE))
  }
  frames <- sys.frames()
  for (i in rev(seq_along(frames))) {
    ofile <- frames[[i]]$ofile
    if (!is.null(ofile) && is.character(ofile) && nzchar(ofile)) {
      script_path <- normalizePath(ofile, mustWork = FALSE)
      return(normalizePath(file.path(dirname(script_path), "..", ".."), mustWork = FALSE))
    }
  }
  NULL
}

.hotelling_is_executable <- function(path) {
  is.character(path) && length(path) == 1L && nzchar(path) &&
    file.exists(path) && !dir.exists(path) &&
    (identical(.Platform$OS.type, "windows") || file.access(path, mode = 1L) == 0L)
}

#' Locate the compiled Rust `hotelling` (`hotelling-cli`) binary.
#'
#' Search order: explicit `bin_path`, `HOTELLING_BIN`, `$CARGO_TARGET_DIR`,
#' repo-relative / working-directory `target/{release,debug}`, then `PATH`.
hotelling_find_binary <- function(bin_path = NULL) {
  if (!is.null(bin_path)) {
    cand <- normalizePath(path.expand(bin_path), mustWork = FALSE)
    if (.hotelling_is_executable(cand)) {
      return(cand)
    }
    stop(sprintf("hotelling binary not found or not executable: %s", cand), call. = FALSE)
  }

  env_bin <- Sys.getenv("HOTELLING_BIN", unset = "")
  if (nzchar(env_bin)) {
    cand <- normalizePath(path.expand(env_bin), mustWork = FALSE)
    if (.hotelling_is_executable(cand)) {
      return(cand)
    }
    stop(sprintf("HOTELLING_BIN is set but not executable: %s", cand), call. = FALSE)
  }

  names <- c("hotelling", "hotelling-cli")
  if (identical(.Platform$OS.type, "windows")) {
    names <- c(paste0(names, ".exe"), names)
  }

  target_roots <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    target_roots <- c(target_roots, path.expand(cargo_target))
  }
  repo_root <- .hotelling_script_repo_root()
  if (!is.null(repo_root)) {
    target_roots <- c(target_roots, file.path(repo_root, "target"))
  }
  target_roots <- unique(c(target_roots, file.path(getwd(), "target")))

  for (root in target_roots) {
    for (profile in c("release", "debug")) {
      for (nm in names) {
        cand <- file.path(root, profile, nm)
        if (.hotelling_is_executable(cand)) {
          return(normalizePath(cand, mustWork = TRUE))
        }
      }
    }
  }

  for (nm in c("hotelling", "hotelling-cli")) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && .hotelling_is_executable(found)) {
      return(normalizePath(found, mustWork = TRUE))
    }
  }

  stop(
    paste0(
      "Could not locate compiled `hotelling` (`hotelling-cli`) binary. ",
      "Build with `cargo build --release` or set HOTELLING_BIN."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# 2. Pure Base-R RFC-8259 JSON Decoder (Zero External JSON Package Needed)
# ---------------------------------------------------------------------------

.hotelling_parse_json <- function(text) {
  if (length(text) > 1L) {
    text <- paste(text, collapse = "\n")
  }
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  pos <- 1L

  skip_ws <- function() {
    while (pos <= n && chars[pos] %in% c(" ", "\t", "\r", "\n")) {
      pos <<- pos + 1L
    }
  }

  parse_string <- function() {
    pos <<- pos + 1L # consume opening quote
    out <- character(0L)
    while (pos <= n) {
      ch <- chars[pos]
      pos <<- pos + 1L
      if (ch == "\"") {
        return(paste(out, collapse = ""))
      }
      if (ch == "\\") {
        if (pos > n) stop("Unterminated JSON escape sequence", call. = FALSE)
        esc <- chars[pos]
        pos <<- pos + 1L
        val <- switch(
          esc,
          "\"" = "\"",
          "\\" = "\\",
          "/"  = "/",
          "b"  = "\b",
          "f"  = "\f",
          "n"  = "\n",
          "r"  = "\r",
          "t"  = "\t",
          "u"  = {
            if (pos + 3L > n) stop("Invalid JSON \\u escape", call. = FALSE)
            hex <- paste(chars[pos:(pos + 3L)], collapse = "")
            pos <<- pos + 4L
            intToUtf8(strtoi(hex, base = 16L))
          },
          esc
        )
        out <- c(out, val)
      } else {
        out <- c(out, ch)
      }
    }
    stop("Unterminated JSON string", call. = FALSE)
  }

  parse_number <- function() {
    start <- pos
    while (pos <= n && grepl("^[0-9eE.+\\-]$", chars[pos])) {
      pos <<- pos + 1L
    }
    tok <- paste(chars[start:(pos - 1L)], collapse = "")
    val <- suppressWarnings(as.numeric(tok))
    if (is.na(val)) {
      stop(sprintf("Invalid JSON number: %s", tok), call. = FALSE)
    }
    val
  }

  parse_array <- function() {
    pos <<- pos + 1L # consume '['
    skip_ws()
    items <- list()
    if (pos <= n && chars[pos] == "]") {
      pos <<- pos + 1L
      return(numeric(0L))
    }
    repeat {
      skip_ws()
      items[[length(items) + 1L]] <- parse_value()
      skip_ws()
      if (pos > n) stop("Unterminated JSON array", call. = FALSE)
      if (chars[pos] == "]") {
        pos <<- pos + 1L
        break
      }
      if (chars[pos] != ",") {
        stop(sprintf("Expected ',' or ']' in JSON array at char %d", pos), call. = FALSE)
      }
      pos <<- pos + 1L
    }
    if (all(vapply(items, function(x) is.numeric(x) && length(x) == 1L, logical(1L)))) {
      return(unlist(items, use.names = FALSE))
    }
    if (all(vapply(items, function(x) is.character(x) && length(x) == 1L, logical(1L)))) {
      return(unlist(items, use.names = FALSE))
    }
    items
  }

  parse_object <- function() {
    pos <<- pos + 1L # consume '{'
    skip_ws()
    obj <- list()
    if (pos <= n && chars[pos] == "}") {
      pos <<- pos + 1L
      return(obj)
    }
    repeat {
      skip_ws()
      if (pos > n || chars[pos] != "\"") {
        stop(sprintf("Expected JSON string key at char %d", pos), call. = FALSE)
      }
      key <- parse_string()
      skip_ws()
      if (pos > n || chars[pos] != ":") {
        stop(sprintf("Expected ':' after key '%s'", key), call. = FALSE)
      }
      pos <<- pos + 1L
      skip_ws()
      obj[[key]] <- parse_value()
      skip_ws()
      if (pos > n) stop("Unterminated JSON object", call. = FALSE)
      if (chars[pos] == "}") {
        pos <<- pos + 1L
        break
      }
      if (chars[pos] != ",") {
        stop(sprintf("Expected ',' or '}' in JSON object at char %d", pos), call. = FALSE)
      }
      pos <<- pos + 1L
    }
    obj
  }

  parse_value <- function() {
    skip_ws()
    if (pos > n) stop("Unexpected end of JSON input", call. = FALSE)
    ch <- chars[pos]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t" && pos + 3L <= n && paste(chars[pos:(pos + 3L)], collapse = "") == "true") {
      pos <<- pos + 4L
      return(TRUE)
    }
    if (ch == "f" && pos + 4L <= n && paste(chars[pos:(pos + 4L)], collapse = "") == "false") {
      pos <<- pos + 5L
      return(FALSE)
    }
    if (ch == "n" && pos + 3L <= n && paste(chars[pos:(pos + 3L)], collapse = "") == "null") {
      pos <<- pos + 4L
      return(NULL)
    }
    parse_number()
  }

  res <- parse_value()
  skip_ws()
  res
}

.hotelling_num <- function(x) {
  if (is.null(x) || length(x) == 0L) NA_real_ else as.numeric(x[1L])
}

.hotelling_fmt <- function(x) {
  formatC(as.numeric(x), digits = 17L, format = "g")
}

.hotelling_run_cli <- function(args, bin_path = NULL) {
  bin <- hotelling_find_binary(bin_path)
  out_file <- tempfile(pattern = "hotelling_out_", fileext = ".json")
  err_file <- tempfile(pattern = "hotelling_err_", fileext = ".log")
  on.exit(unlink(c(out_file, err_file), force = TRUE), add = TRUE)

  status <- system2(bin, args = as.character(args), stdout = out_file, stderr = err_file)
  if (!identical(status, 0L)) {
    err_txt <- if (file.exists(err_file)) paste(readLines(err_file, warn = FALSE), collapse = "\n") else ""
    out_txt <- if (file.exists(out_file)) paste(readLines(out_file, warn = FALSE), collapse = "\n") else ""
    msg <- if (nzchar(err_txt)) err_txt else out_txt
    stop(
      sprintf("`%s %s` failed (exit %d): %s", basename(bin), paste(args, collapse = " "), status, msg),
      call. = FALSE
    )
  }

  raw_json <- paste(readLines(out_file, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    jsonlite::fromJSON(raw_json, simplifyVector = TRUE)
  } else {
    .hotelling_parse_json(raw_json)
  }
}

# ---------------------------------------------------------------------------
# 3. Automatic CSV Marshaling via `data.table::fwrite`
# ---------------------------------------------------------------------------

.hotelling_prepare_csv <- function(data, price_col = NULL, date_col = "date", min_obs = 3L) {
  if (is.character(data) && length(data) == 1L) {
    path <- path.expand(data)
    if (!file.exists(path)) {
      stop(sprintf("Input CSV file not found: %s", path), call. = FALSE)
    }
    return(list(path = path, is_temp = FALSE))
  }

  candidates <- c("value", "price", "spot", "close", "y")
  dates <- NULL

  if (is.data.frame(data)) {
    cols <- names(data)
    chosen <- price_col
    if (is.null(chosen)) {
      hit <- intersect(candidates, cols)
      if (length(hit) == 0L) {
        stop(
          sprintf("Could not locate a price column (%s) in data.frame.", paste(candidates, collapse = "/")),
          call. = FALSE
        )
      }
      chosen <- hit[1L]
    }
    if (!(chosen %in% cols)) {
      stop(sprintf("Column `%s` not found in data.frame.", chosen), call. = FALSE)
    }
    prices <- as.numeric(data[[chosen]])
    if (!is.null(date_col) && date_col %in% cols) {
      raw_dates <- data[[date_col]]
      dates <- if (inherits(raw_dates, c("Date", "POSIXt"))) {
        format(raw_dates, "%Y-%m-%d")
      } else {
        substr(as.character(raw_dates), 1L, 10L)
      }
    }
  } else if (is.numeric(data)) {
    prices <- as.numeric(data)
  } else {
    stop("`data` must be a CSV file path, a numeric vector, or a data.frame / data.table.", call. = FALSE)
  }

  keep <- is.finite(prices) & (prices > 0)
  prices <- prices[keep]
  if (length(prices) < min_obs) {
    stop(sprintf("Need at least %d finite strictly positive prices, got %d.", min_obs, length(prices)), call. = FALSE)
  }

  payload <- if (!is.null(dates)) {
    data.frame(date = dates[keep], value = prices, stringsAsFactors = FALSE)
  } else {
    data.frame(value = prices, stringsAsFactors = FALSE)
  }

  tmp_csv <- tempfile(pattern = "hotelling_in_", fileext = ".csv")
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(payload, file = tmp_csv)
  } else {
    fallback <- payload
    fallback$value <- formatC(payload$value, digits = 17L, format = "g")
    utils::write.csv(fallback, file = tmp_csv, row.names = FALSE, quote = FALSE)
  }
  list(path = tmp_csv, is_temp = TRUE)
}

# ---------------------------------------------------------------------------
# 4. Public R Wrapper Functions (Tidy Lists + `data.frame` Outputs)
# ---------------------------------------------------------------------------

#' Empirical GBM, 1F OU, 2F Schwartz-Smith Kalman MLE, diagnostics & real options.
#'
#' @param data CSV file path, numeric price vector, or `data.frame`/`data.table`.
#' @param price_col Optional price column name when `data` is a `data.frame`.
#' @param date_col Optional date column name (enables decade-clustered SEs).
#' @param commodity Optional commodity label (for World Bank Pink Sheet CSVs).
#' @param dt Time step in years (e.g. `1/12` monthly, `1/252` daily).
#' @param paths Number of antithetic LSMC paths.
#' @param bootstrap Number of stationary block bootstrap replicates.
#' @param permutations Number of regime-shift permutation replicates.
#' @param threads Worker thread count (`NULL` = all cores).
#' @param bin_path Optional explicit path to the `hotelling` binary.
#' @return Tidy S3 list (`hotelling_estimate`) with `$summary`, `$model_fit`,
#'   `$mean_reversion`, `$diagnostics`, `$real_options`, `$meta`, and `$raw`.
hotelling_estimate <- function(
  data,
  price_col = NULL,
  date_col = "date",
  commodity = NULL,
  dt = NULL,
  paths = 20000L,
  bootstrap = 1000L,
  permutations = 1000L,
  threads = NULL,
  bin_path = NULL
) {
  csv_info <- .hotelling_prepare_csv(data, price_col = price_col, date_col = date_col, min_obs = 24L)
  if (isTRUE(csv_info$is_temp)) {
    on.exit(unlink(csv_info$path, force = TRUE), add = TRUE)
  }

  args <- c(
    "estimate",
    "--input", csv_info$path,
    "--paths", as.character(as.integer(paths)),
    "--bootstrap", as.character(as.integer(bootstrap)),
    "--permutations", as.character(as.integer(permutations))
  )
  if (!is.null(commodity)) args <- c(args, "--commodity", as.character(commodity))
  if (!is.null(dt))        args <- c(args, "--dt", .hotelling_fmt(dt))
  if (!is.null(threads))   args <- c(args, "--threads", as.character(as.integer(threads)))

  raw <- .hotelling_run_cli(args, bin_path = bin_path)
  gbm <- raw$gbm
  ou  <- raw$ou
  ss  <- raw$schwartz_smith
  mr  <- raw$mean_reversion_test
  dg  <- raw$diagnostics
  ro  <- raw$calibrated_real_options

  summary_df <- data.frame(
    model = c(
      "GBM", "GBM",
      "OU_1F", "OU_1F", "OU_1F", "OU_1F",
      "SchwartzSmith_2F", "SchwartzSmith_2F", "SchwartzSmith_2F",
      "SchwartzSmith_2F", "SchwartzSmith_2F"
    ),
    parameter = c(
      "alpha", "sigma",
      "kappa", "theta", "sigma", "half_life_years",
      "kappa", "mu_xi", "sigma_chi", "sigma_xi", "rho_chi_xi"
    ),
    estimate = c(
      .hotelling_num(gbm$alpha), .hotelling_num(gbm$sigma),
      .hotelling_num(ou$kappa), .hotelling_num(ou$theta),
      .hotelling_num(ou$sigma), .hotelling_num(ou$half_life_years),
      .hotelling_num(ss$kappa), .hotelling_num(ss$mu_xi),
      .hotelling_num(ss$sigma_chi), .hotelling_num(ss$sigma_xi),
      .hotelling_num(ss$rho_chi_xi)
    ),
    std_error = c(
      .hotelling_num(gbm$se_alpha), .hotelling_num(gbm$se_sigma),
      .hotelling_num(ou$se_kappa), .hotelling_num(ou$se_theta),
      .hotelling_num(ou$se_sigma), NA_real_,
      .hotelling_num(ss$se_kappa), .hotelling_num(ss$se_mu_xi),
      .hotelling_num(ss$se_sigma_chi), .hotelling_num(ss$se_sigma_xi),
      .hotelling_num(ss$se_rho_chi_xi)
    ),
    bootstrap_se = c(
      .hotelling_num(gbm$bootstrap_se_alpha), .hotelling_num(gbm$bootstrap_se_sigma),
      .hotelling_num(raw$ou_bootstrap_se_kappa), NA_real_, NA_real_, NA_real_,
      NA_real_, NA_real_, NA_real_, NA_real_, NA_real_
    ),
    stringsAsFactors = FALSE
  )

  model_fit_df <- data.frame(
    model = c("GBM", "OU_1F", "SchwartzSmith_2F"),
    log_likelihood = c(
      .hotelling_num(gbm$log_likelihood),
      .hotelling_num(ou$log_likelihood),
      .hotelling_num(ss$log_likelihood)
    ),
    aic = c(.hotelling_num(gbm$aic), .hotelling_num(ou$aic), .hotelling_num(ss$aic)),
    bic = c(.hotelling_num(gbm$bic), .hotelling_num(ou$bic), .hotelling_num(ss$bic)),
    stringsAsFactors = FALSE
  )

  mean_reversion_df <- data.frame(
    metric = c(
      "intercept", "slope_beta", "se_classical", "se_hc1",
      "se_newey_west", "se_cluster", "t_stat_hac", "p_value_hac", "r_squared"
    ),
    value = c(
      .hotelling_num(mr$intercept), .hotelling_num(mr$slope_beta),
      .hotelling_num(mr$se_classical), .hotelling_num(mr$se_hc1),
      .hotelling_num(mr$se_newey_west), .hotelling_num(mr$se_cluster),
      .hotelling_num(mr$t_stat_hac), .hotelling_num(mr$p_value_hac),
      .hotelling_num(mr$r_squared)
    ),
    stringsAsFactors = FALSE
  )

  diagnostics_df <- data.frame(
    test = c(
      "jarque_bera", "ljung_box_q12", "durbin_watson",
      "lr_ou_vs_ss", "regime_permutation"
    ),
    statistic = c(
      .hotelling_num(dg$jarque_bera_stat),
      .hotelling_num(dg$ljung_box_q12),
      .hotelling_num(dg$durbin_watson),
      .hotelling_num(dg$lr_ou_vs_ss_stat),
      .hotelling_num(dg$regime_perm_diff)
    ),
    p_value = c(
      .hotelling_num(dg$jarque_bera_p_value),
      .hotelling_num(dg$ljung_box_p_value),
      NA_real_,
      .hotelling_num(dg$lr_ou_vs_ss_p_value),
      .hotelling_num(dg$regime_perm_p_value)
    ),
    stringsAsFactors = FALSE
  )

  real_options_df <- data.frame(
    metric = c(
      "spot_last", "dp_marshallian_trigger", "dp_entry_trigger",
      "dp_option_multiplier", "lsmc_american_call_is", "lsmc_se_is",
      "lsmc_american_call_oos", "lsmc_se_oos"
    ),
    value = c(
      .hotelling_num(ro$spot_last),
      .hotelling_num(ro$dp_marshallian_trigger),
      .hotelling_num(ro$dp_entry_trigger),
      .hotelling_num(ro$dp_option_multiplier),
      .hotelling_num(ro$lsmc_american_call_is),
      .hotelling_num(ro$lsmc_se_is),
      .hotelling_num(ro$lsmc_american_call_oos),
      .hotelling_num(ro$lsmc_se_oos)
    ),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      summary = summary_df,
      model_fit = model_fit_df,
      mean_reversion = mean_reversion_df,
      diagnostics = diagnostics_df,
      real_options = real_options_df,
      meta = list(
        commodity = raw$commodity,
        unit = raw$unit,
        n_observations = as.integer(raw$n_observations),
        date_start = raw$date_start,
        date_end = raw$date_end,
        ou_stationary = isTRUE(ou$stationary),
        n_threads_used = as.integer(raw$n_threads_used),
        elapsed_ms = .hotelling_num(raw$elapsed_ms)
      ),
      raw = raw
    ),
    class = c("hotelling_estimate", "hotelling_result")
  )
}

#' Hotelling (1931) exhaustible extraction solver (analytical, BVP, Chebyshev, VFI).
hotelling_solve <- function(
  s0 = 100,
  r = 0.05,
  a = 120,
  b = 2,
  c0 = 20,
  backstop = NULL,
  periods = 100L,
  market = "competitive",
  bin_path = NULL
) {
  args <- c(
    "hotelling",
    "--s0", .hotelling_fmt(s0),
    "--r", .hotelling_fmt(r),
    "--a", .hotelling_fmt(a),
    "--b", .hotelling_fmt(b),
    "--c0", .hotelling_fmt(c0),
    "--periods", as.character(as.integer(periods)),
    "--market", as.character(market),
    "--json"
  )
  if (!is.null(backstop)) args <- c(args, "--backstop", .hotelling_fmt(backstop))
  raw <- .hotelling_run_cli(args, bin_path = bin_path)

  tbl <- data.frame(
    method = c("analytical", "bvp", "chebyshev_hjb", "vfi"),
    exhaustion_time = c(
      .hotelling_num(raw$exhaustion_time_analytical),
      .hotelling_num(raw$exhaustion_time_bvp),
      NA_real_,
      NA_real_
    ),
    initial_rent = c(
      .hotelling_num(raw$initial_rent_analytical),
      NA_real_,
      .hotelling_num(raw$initial_rent_chebyshev),
      NA_real_
    ),
    present_value = c(
      .hotelling_num(raw$present_value_analytical),
      NA_real_,
      .hotelling_num(raw$present_value_chebyshev),
      .hotelling_num(raw$present_value_vfi)
    ),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      subcommand = "hotelling",
      table = tbl,
      initial_price = .hotelling_num(raw$initial_price_analytical),
      chebyshev_rent_rel_error = .hotelling_num(raw$chebyshev_rent_rel_error),
      raw = raw
    ),
    class = "hotelling_result"
  )
}

#' Pindyck (1978) joint optimal extraction and reserve exploration 4D BVP.
hotelling_pindyck <- function(r0 = 8, r = 0.05, horizon = 50, steps = 500L, bin_path = NULL) {
  args <- c(
    "pindyck",
    "--r0", .hotelling_fmt(r0),
    "--r", .hotelling_fmt(r),
    "--horizon", .hotelling_fmt(horizon),
    "--steps", as.character(as.integer(steps)),
    "--json"
  )
  raw <- .hotelling_run_cli(args, bin_path = bin_path)
  tbl <- data.frame(
    metric = c(
      "initial_price", "min_price", "price_min_time", "terminal_price",
      "cumulative_discoveries", "present_value", "bvp_residual_norm"
    ),
    value = c(
      .hotelling_num(raw$initial_price), .hotelling_num(raw$min_price),
      .hotelling_num(raw$price_min_time), .hotelling_num(raw$terminal_price),
      .hotelling_num(raw$cumulative_discoveries), .hotelling_num(raw$present_value),
      .hotelling_num(raw$bvp_residual_norm)
    ),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      subcommand = "pindyck",
      table = tbl,
      is_u_shaped_price = isTRUE(raw$is_u_shaped_price),
      raw = raw
    ),
    class = "hotelling_result"
  )
}

#' Dixit-Pindyck (1994) analytical GBM triggers & 4-trigger hysteresis.
hotelling_real_options <- function(
  rho = 0.08,
  delta = 0.04,
  sigma = 0.25,
  cost = 10,
  invest = 100,
  maint = 2,
  mothball_cost = 5,
  reactivate_cost = 20,
  abandon_cost = 5,
  bin_path = NULL
) {
  args <- c(
    "real-options",
    "--rho", .hotelling_fmt(rho),
    "--delta", .hotelling_fmt(delta),
    "--sigma", .hotelling_fmt(sigma),
    "--cost", .hotelling_fmt(cost),
    "--invest", .hotelling_fmt(invest),
    "--maint", .hotelling_fmt(maint),
    "--mothball-cost", .hotelling_fmt(mothball_cost),
    "--reactivate-cost", .hotelling_fmt(reactivate_cost),
    "--abandon-cost", .hotelling_fmt(abandon_cost),
    "--json"
  )
  raw <- .hotelling_run_cli(args, bin_path = bin_path)
  tbl <- data.frame(
    trigger = c(
      "marshallian", "perpetual_entry", "hysteresis_abandon",
      "hysteresis_mothball", "hysteresis_reactivate", "hysteresis_invest"
    ),
    price = c(
      .hotelling_num(raw$marshallian_trigger),
      .hotelling_num(raw$perpetual_entry_trigger),
      .hotelling_num(raw$hysteresis_abandon_trigger),
      .hotelling_num(raw$hysteresis_mothball_trigger),
      .hotelling_num(raw$hysteresis_reactivate_trigger),
      .hotelling_num(raw$hysteresis_invest_trigger)
    ),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      subcommand = "real-options",
      table = tbl,
      roots = c(beta1 = .hotelling_num(raw$beta1), beta2 = .hotelling_num(raw$beta2)),
      option_multiplier = .hotelling_num(raw$option_multiplier),
      mothballing_active = isTRUE(raw$mothballing_active),
      hysteresis_residual_norm = .hotelling_num(raw$hysteresis_residual_norm),
      raw = raw
    ),
    class = "hotelling_result"
  )
}

#' Crank-Nicolson & steady-state Chebyshev free-boundary PDE solver.
hotelling_pde <- function(
  rho = 0.08,
  delta = 0.04,
  sigma = 0.25,
  cost = 10,
  invest = 100,
  nx = 200L,
  ntau = 1000L,
  horizon = 100,
  bin_path = NULL
) {
  args <- c(
    "pde",
    "--rho", .hotelling_fmt(rho),
    "--delta", .hotelling_fmt(delta),
    "--sigma", .hotelling_fmt(sigma),
    "--cost", .hotelling_fmt(cost),
    "--invest", .hotelling_fmt(invest),
    "--nx", as.character(as.integer(nx)),
    "--ntau", as.character(as.integer(ntau)),
    "--horizon", .hotelling_fmt(horizon),
    "--json"
  )
  raw <- .hotelling_run_cli(args, bin_path = bin_path)
  tbl <- data.frame(
    solver = c("analytical", "steady_state_chebyshev", "crank_nicolson"),
    trigger = c(
      .hotelling_num(raw$analytical_trigger),
      .hotelling_num(raw$steady_state_chebyshev_trigger),
      .hotelling_num(raw$crank_nicolson_trigger)
    ),
    rel_error = c(
      0.0,
      .hotelling_num(raw$steady_state_rel_error),
      .hotelling_num(raw$crank_nicolson_rel_error)
    ),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      subcommand = "pde",
      table = tbl,
      max_lcp_residual = .hotelling_num(raw$max_lcp_residual),
      raw = raw
    ),
    class = "hotelling_result"
  )
}

#' 2-Factor Schwartz-Smith parallel Longstaff-Schwartz Monte Carlo solver.
hotelling_lsmc <- function(
  paths = 50000L,
  oos_paths = 20000L,
  steps = 50L,
  horizon = 5,
  threads = NULL,
  seed = 42L,
  bin_path = NULL
) {
  args <- c(
    "lsmc",
    "--paths", as.character(as.integer(paths)),
    "--oos-paths", as.character(as.integer(oos_paths)),
    "--steps", as.character(as.integer(steps)),
    "--horizon", .hotelling_fmt(horizon),
    "--seed", as.character(as.integer(seed)),
    "--json"
  )
  if (!is.null(threads)) args <- c(args, "--threads", as.character(as.integer(threads)))
  raw <- .hotelling_run_cli(args, bin_path = bin_path)
  tbl <- data.frame(
    estimator = c("european_call_exact", "american_lsmc_in_sample", "american_lsmc_out_of_sample"),
    value = c(
      .hotelling_num(raw$european_call_exact),
      .hotelling_num(raw$american_lsmc_in_sample),
      .hotelling_num(raw$american_lsmc_out_of_sample)
    ),
    std_error = c(
      0.0,
      .hotelling_num(raw$se_in_sample),
      .hotelling_num(raw$se_out_of_sample)
    ),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      subcommand = "lsmc",
      table = tbl,
      spot0 = .hotelling_num(raw$spot0),
      exercise_fraction = .hotelling_num(raw$exercise_fraction),
      n_paths_used = as.integer(raw$n_paths_used),
      n_threads_used = as.integer(raw$n_threads_used),
      elapsed_ms = .hotelling_num(raw$elapsed_ms),
      raw = raw
    ),
    class = "hotelling_result"
  )
}

#' Salant (1976) OPEC dominant-firm competitive-fringe Nash equilibrium.
hotelling_salant <- function(
  s_cartel = 600,
  s_fringe = 400,
  c_cartel = 10,
  c_fringe = 10,
  r = 0.05,
  a = 120,
  b = 1,
  backstop = NULL,
  mpne = FALSE,
  bin_path = NULL
) {
  args <- c(
    "salant",
    "--s-cartel", .hotelling_fmt(s_cartel),
    "--s-fringe", .hotelling_fmt(s_fringe),
    "--c-cartel", .hotelling_fmt(c_cartel),
    "--c-fringe", .hotelling_fmt(c_fringe),
    "--r", .hotelling_fmt(r),
    "--a", .hotelling_fmt(a),
    "--b", .hotelling_fmt(b),
    "--json"
  )
  if (!is.null(backstop)) args <- c(args, "--backstop", .hotelling_fmt(backstop))
  if (isTRUE(mpne))       args <- c(args, "--mpne")
  raw <- .hotelling_run_cli(args, bin_path = bin_path)

  tbl <- data.frame(
    regime = c("fringe_nash", "competitive", "cartel_nash", "monopoly"),
    exhaustion_time = c(
      .hotelling_num(raw$t_fringe_exhaustion),
      .hotelling_num(raw$competitive_exhaustion),
      .hotelling_num(raw$t_cartel_exhaustion),
      .hotelling_num(raw$monopoly_exhaustion)
    ),
    initial_price = c(
      .hotelling_num(raw$initial_price_nash),
      .hotelling_num(raw$initial_price_competitive),
      .hotelling_num(raw$initial_price_nash),
      .hotelling_num(raw$initial_price_monopoly)
    ),
    npv_olne = c(
      .hotelling_num(raw$fringe_npv_olne),
      NA_real_,
      .hotelling_num(raw$cartel_npv_olne),
      NA_real_
    ),
    stringsAsFactors = FALSE
  )

  structure(
    list(
      subcommand = "salant",
      table = tbl,
      residual_norm = .hotelling_num(raw$residual_norm),
      raw = raw
    ),
    class = "hotelling_result"
  )
}

#' Self-contained synthetic energy-economics demo.
hotelling_demo <- function(threads = NULL, bin_path = NULL) {
  args <- c("demo", "--json")
  if (!is.null(threads)) args <- c(args, "--threads", as.character(as.integer(threads)))
  raw <- .hotelling_run_cli(args, bin_path = bin_path)
  structure(list(subcommand = "demo", raw = raw), class = "hotelling_result")
}

#' Unified dispatcher: `hotelling("estimate", df, ...)` or `hotelling("real-options", ...)`.
hotelling <- function(subcommand = "estimate", ...) {
  switch(
    tolower(as.character(subcommand)),
    "estimate"     = hotelling_estimate(...),
    "hotelling"    = hotelling_solve(...),
    "pindyck"      = hotelling_pindyck(...),
    "real-options" = hotelling_real_options(...),
    "pde"          = hotelling_pde(...),
    "lsmc"         = hotelling_lsmc(...),
    "salant"       = hotelling_salant(...),
    "demo"         = hotelling_demo(...),
    stop(sprintf("Unsupported subcommand `%s`.", subcommand), call. = FALSE)
  )
}

print.hotelling_estimate <- function(x, ...) {
  cat(sprintf(
    "hotelling-rs Estimate: %s (%s, n = %d, %s..%s, %.1f ms, %d threads)\n\n",
    x$meta$commodity, x$meta$unit, x$meta$n_observations,
    x$meta$date_start, x$meta$date_end, x$meta$elapsed_ms, x$meta$n_threads_used
  ))
  print(x$summary, row.names = FALSE)
  cat("\nCalibrated Real Options:\n")
  print(x$real_options, row.names = FALSE)
  invisible(x)
}

print.hotelling_result <- function(x, ...) {
  cat(sprintf("hotelling-rs Result [%s]\n", x$subcommand))
  if (!is.null(x$table)) {
    print(x$table, row.names = FALSE)
  } else {
    utils::str(x$raw)
  }
  invisible(x)
}

# ---------------------------------------------------------------------------
# 5. Runnable CLI Smoke Example (`Rscript wrappers/r/hotelling.R`)
# ---------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  cat("Binary:", hotelling_find_binary(), "\n\n")
  print(hotelling_real_options(rho = 0.08, delta = 0.04, sigma = 0.25, cost = 10, invest = 100))
  cat("\n")
  print(hotelling_salant(s_cartel = 600, s_fringe = 400))
  cat("\n")

  set.seed(2026L)
  n_obs <- 180L
  dt <- 1 / 12
  phi <- exp(-0.4 * dt)
  sd_eps <- sqrt(0.25^2 * (1 - phi^2) / (2 * 0.4))
  lp <- numeric(n_obs)
  lp[1L] <- 4.25
  for (t in 2:n_obs) {
    lp[t] <- 4.25 * (1 - phi) + phi * lp[t - 1L] + sd_eps * stats::rnorm(1L)
  }
  df <- data.frame(
    date = seq.Date(as.Date("2005-01-01"), by = "month", length.out = n_obs),
    value = exp(lp)
  )
  print(hotelling_estimate(df, dt = dt, paths = 2000L, bootstrap = 100L, permutations = 100L, threads = 2L))
}
