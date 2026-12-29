# Empirical Results & Public-Data Provenance (`hotelling-rs`)

Every number, parameter estimate, standard error, diagnostic statistic, free-boundary trigger, and structural counterfactual in this document was generated directly by running the compiled pure-Rust `hotelling` (`hotelling-cli`) release binary against verified public datasets via:

```bash
python3 examples/real_data_analysis.py --write-doc docs/EMPIRICAL_RESULTS.md
```

- **Execution Timestamp (UTC):** `2026-12-29T17:26:14Z`
- **Compiled Pure-Rust Binary:** `hotelling` (`hotelling 0.1.0`, `16` hardware threads)
- **Total Pure-Rust CLI Invocations:** `43` (total wall time: `2.805 s`)

---

## 1. Exact Public-Data Provenance

### 1.1 Primary Commodity Price Dataset — World Bank Pink Sheet

| Field | Verified Value |
| :--- | :--- |
| **Source Agency** | The World Bank — Prospects Group, *Commodity Markets Outlook* ("Pink Sheet" Monthly Prices) |
| **Upstream Fleet Lineage** | `b1/finobservatory/data/parquet/wb_pinksheet.parquet` |
| **Local Input File** | `$REAL_DATA_DIR/wb_energy_commodities_real.csv` |
| **Dataset Vintage / Date Span** | `1960-01-01` through `2026-07-01` (monthly nominal spot prices) |
| **Exact Row Count & File Size** | `15,000` data rows + 1 header row (`840,553` bytes; `0` invalid/missing rows) |
| **Series Coverage** | `20` commodity series (`5` exhaustible mineral / hydrocarbon-feedstock; `15` renewable agricultural benchmarks) |
| **Schema** | `freq,variant,date,commodity,unit,value` (`freq=monthly`, `variant=price_nominal`) |
| **SHA-256 Checksum** | `f69ad71701f0b2c3b5bbab9d2f63cf33aca6fc3c2bd0ef3b5aef168bcd1b45d2` |
| **Rust Parser Verification** | `hotelling calibrate --csv ... --list --json` matched `20/20` series and `15,000/15,000` rows identically |

### 1.2 Risk-Free Discount Rate Anchor — U.S. Department of the Treasury

| Field | Verified Value |
| :--- | :--- |
| **Source Agency** | U.S. Department of the Treasury — Daily Treasury Par Yield Curve Rates |
| **Local Input File** | `$REAL_DATA_DIR/ust_yield_curve_real.csv` |
| **Dataset Vintage / Date Span** | `2022-06-10` through `2026-12-14` |
| **Exact Row Count & File Size** | `15,000` data rows + 1 header row (`287,799` bytes across `14` maturities: `1M`–`30Y`) |
| **Observed 10Y Treasury Par Yield** | Mean `4.155%` (`n = 1,126` trading days), Min `2.60%` (`2022-08-01`), Max `5.31%` (`2026-10-05`), Latest `4.86%` (`2026-12-14`) |
| **Other Key Tenors (Latest `2026-12-14`)** | 2Y: `4.72%`, 10Y: `4.86%`, 30Y: `5.24%` |
| **SHA-256 Checksum** | `5b7695a8695a1d8e52fe540ab69b7f1af09443f3fe6af9e5f60de390add6f676` |

---

## 2. Descriptive Statistics of All Real World Bank Pink Sheet Series

Panel A covers all five exhaustible mineral and hydrocarbon/phosphate-feedstock series (`3,755` monthly observations). Panel B covers all `15` renewable agricultural benchmark series (`11,245` monthly observations) in the same 15,000-row World Bank Pink Sheet file, enabling an uncherry-picked exhaustible-versus-renewable empirical test of Hotelling scarcity drift versus mean reversion.

| Panel | Commodity | Subcategory | Unit | Obs | Date Span | Min | Mean | Max | Latest Spot |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| A (Exh.) | `Tin` | Base Metal | `$/mt` | 799 | `1960-01-01`..`2026-07-01` | 2,163.00 | 11,555.21 | 53,563.00 | 52,971.00 |
| A (Exh.) | `Zinc` | Base Metal | `$/mt` | 799 | `1960-01-01`..`2026-07-01` | 177.00 | 1,314.27 | 4,405.00 | 3,599.00 |
| A (Exh.) | `Silver` | Precious Metal | `$/troy oz` | 559 | `1980-01-01`..`2026-07-01` | 3.60 | 13.74 | 92.10 | 58.80 |
| A (Exh.) | `Urea` | Nat.-Gas Feedstock | `$/mt` | 799 | `1960-01-01`..`2026-07-01` | 16.00 | 177.18 | 925.00 | 400.00 |
| A (Exh.) | `TSP` | Phosphate Mineral | `$/mt` | 799 | `1960-01-01`..`2026-07-01` | 36.00 | 215.28 | 1,131.50 | 719.50 |
| B (Ren.) | `Sorghum` | Agricultural | `$/mt` | 799 | `1960-01-01`..`2026-07-01` | 35.00 | 125.36 | 323.60 | 205.80 |
| B (Ren.) | `Soybean meal` | Agricultural | `$/mt` | 799 | `1960-01-01`..`2026-07-01` | 69.00 | 257.40 | 651.00 | 398.00 |
| B (Ren.) | `Soybean oil` | Agricultural | `$/mt` | 799 | `1960-01-01`..`2026-07-01` | 157.00 | 622.32 | 1,963.00 | 1,660.00 |
| B (Ren.) | `Soybeans` | Agricultural | `$/mt` | 799 | `1960-01-01`..`2026-07-01` | 88.00 | 293.46 | 737.00 | 459.00 |
| B (Ren.) | `Sugar, EU` | Agricultural | `$/kg` | 799 | `1960-01-01`..`2026-07-01` | 0.11 | 0.40 | 0.78 | 0.37 |
| B (Ren.) | `Sugar, US` | Agricultural | `$/kg` | 799 | `1960-01-01`..`2026-07-01` | 0.12 | 0.45 | 1.26 | 0.79 |
| B (Ren.) | `Sugar, world` | Agricultural | `$/kg` | 799 | `1960-01-01`..`2026-07-01` | 0.03 | 0.25 | 1.24 | 0.34 |
| B (Ren.) | `Sunflower oil` | Agricultural | `$/mt` | 289 | `2002-02-01`..`2026-07-01` | 543.00 | 1,024.78 | 2,361.00 | 1,483.00 |
| B (Ren.) | `Tea, Colombo` | Agricultural | `$/kg` | 799 | `1960-01-01`..`2026-07-01` | 0.43 | 1.89 | 4.49 | 3.58 |
| B (Ren.) | `Tea, Kolkata` | Agricultural | `$/kg` | 799 | `1960-01-01`..`2026-07-01` | 0.66 | 1.91 | 4.07 | 3.14 |
| B (Ren.) | `Tea, Mombasa` | Agricultural | `$/kg` | 799 | `1960-01-01`..`2026-07-01` | 0.72 | 1.70 | 3.39 | 2.24 |
| B (Ren.) | `Tea, avg 3 auctions` | Agricultural | `$/kg` | 799 | `1960-01-01`..`2026-07-01` | 0.71 | 1.83 | 3.37 | 2.98 |
| B (Ren.) | `Tobacco, US import u.v.` | Agricultural | `$/mt` | 797 | `1960-01-01`..`2026-05-01` | 1,001.00 | 2,997.84 | 7,054.00 | 6,754.00 |
| B (Ren.) | `Wheat, US HRW` | Agricultural | `$/mt` | 799 | `1960-01-01`..`2026-07-01` | 52.20 | 165.61 | 522.30 | 310.00 |
| B (Ren.) | `Wheat, US SRW` | Agricultural | `$/mt` | 571 | `1979-01-01`..`2026-07-01` | 85.30 | 180.86 | 446.70 | 258.10 |

---

## 3. Pure-Rust Stochastic Price Calibration (`hotelling estimate`)

Each series was estimated via `hotelling estimate --input <csv> --commodity <name> --paths 20000 --bootstrap 1000 --permutations 1000` (exact monthly step $\Delta t = 1/12$ year, expected stationary block length $L_b = 9$ months).

### 3.1 GBM Exact MLE, 1-Factor Schwartz (1997) OU MLE & Block Bootstrap

| Commodity | Cat | Obs | $\hat{\alpha}_{\text{GBM}}$ | $\hat{\sigma}_{\text{GBM}}$ | Asym. SE($\hat{\sigma}$) | Boot SE($\hat{\sigma}$) | 95% Boot CI($\hat{\sigma}$) | $\hat{\kappa}_{\text{OU}}$ | Half-Life (yr) | $\hat{\phi}_{\text{MLE}}$ | $\hat{\phi}_{\text{MP}}$ | Best AIC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| `Tin` | Exh | 799 | 0.0652 | 0.1857 | 0.0047 | 0.0123 | `[0.1625, 0.2096]` | 0.0117 | 59.18 | 0.99902 | 1.00000 | **GBM** |
| `Zinc` | Exh | 799 | 0.0616 | 0.2106 | 0.0053 | 0.0140 | `[0.1840, 0.2380]` | 0.0352 | 19.67 | 0.99707 | 1.00000 | **GBM** |
| `Silver` | Exh | 559 | 0.0433 | 0.2622 | 0.0079 | 0.0264 | `[0.2143, 0.3124]` | 0.0399 | 17.38 | 0.99668 | 1.00000 | **2F-SS** |
| `Urea` | Exh | 799 | 0.1296 | 0.4376 | 0.0110 | 0.0474 | `[0.3491, 0.5328]` | 0.1377 | 5.03 | 0.98859 | 0.99356 | **2F-SS** |
| `TSP` | Exh | 799 | 0.0606 | 0.2069 | 0.0052 | 0.0238 | `[0.1612, 0.2557]` | 0.0212 | 32.67 | 0.99823 | 1.00000 | **GBM** |
| `Sorghum` | Ren | 799 | 0.0431 | 0.1900 | 0.0048 | 0.0111 | `[0.1680, 0.2109]` | 0.0826 | 8.39 | 0.99314 | 0.99813 | **1F-OU** |
| `Soybean meal` | Ren | 799 | 0.0476 | 0.2263 | 0.0057 | 0.0260 | `[0.1838, 0.2821]` | 0.1008 | 6.87 | 0.99163 | 0.99661 | **2F-SS** |
| `Soybean oil` | Ren | 799 | 0.0545 | 0.2143 | 0.0054 | 0.0125 | `[0.1916, 0.2389]` | 0.0675 | 10.26 | 0.99439 | 0.99938 | **GBM** |
| `Soybeans` | Ren | 799 | 0.0429 | 0.1951 | 0.0049 | 0.0172 | `[0.1654, 0.2321]` | 0.0928 | 7.47 | 0.99230 | 0.99728 | **1F-OU** |
| `Sugar, EU` | Ren | 799 | 0.0315 | 0.1708 | 0.0043 | 0.0403 | `[0.1021, 0.2508]` | 0.0672 | 10.31 | 0.99441 | 0.99941 | **2F-SS** |
| `Sugar, US` | Ren | 799 | 0.0480 | 0.1983 | 0.0050 | 0.0247 | `[0.1516, 0.2444]` | 0.0874 | 7.93 | 0.99274 | 0.99773 | **1F-OU** |
| `Sugar, world` | Ren | 799 | 0.0870 | 0.3557 | 0.0089 | 0.0208 | `[0.3154, 0.3968]` | 0.1426 | 4.86 | 0.98819 | 0.99316 | **1F-OU** |
| `Sunflower oil` | Ren | 289 | 0.0638 | 0.2216 | 0.0092 | 0.0316 | `[0.1568, 0.2799]` | 0.2548 | 2.72 | 0.97899 | 0.99266 | **1F-OU** |
| `Tea, Colombo` | Ren | 799 | 0.0578 | 0.2739 | 0.0069 | 0.0283 | `[0.2170, 0.3264]` | 0.0987 | 7.02 | 0.99181 | 0.99679 | **2F-SS** |
| `Tea, Kolkata` | Ren | 799 | 0.1200 | 0.4571 | 0.0114 | 0.0322 | `[0.3934, 0.5212]` | 0.6384 | 1.09 | 0.94819 | 0.95301 | **2F-SS** |
| `Tea, Mombasa` | Ren | 799 | 0.0356 | 0.2193 | 0.0055 | 0.0175 | `[0.1852, 0.2538]` | 0.1763 | 3.93 | 0.98542 | 0.99037 | **2F-SS** |
| `Tea, avg 3 auctions` | Ren | 799 | 0.0375 | 0.2073 | 0.0052 | 0.0195 | `[0.1695, 0.2475]` | 0.1109 | 6.25 | 0.99080 | 0.99578 | **2F-SS** |
| `Tobacco, US import u.v.` | Ren | 797 | 0.0233 | 0.0747 | 0.0019 | 0.0076 | `[0.0612, 0.0901]` | — | — | — | — | **2F-SS** |
| `Wheat, US HRW` | Ren | 799 | 0.0442 | 0.1971 | 0.0049 | 0.0151 | `[0.1698, 0.2276]` | 0.0757 | 9.15 | 0.99371 | 0.99870 | **1F-OU** |
| `Wheat, US SRW` | Ren | 571 | 0.0396 | 0.2315 | 0.0069 | 0.0137 | `[0.2072, 0.2596]` | 0.2189 | 3.17 | 0.98192 | 0.98885 | **1F-OU** |

**Key empirical observations (Table 3.1):**
- Politis–Romano stationary block bootstrap standard errors `Boot SE(sigma)` are **`1.99x`–`9.42x` larger** (median `3.39x` across all `20` series) than i.i.d. Gaussian asymptotic standard errors, reflecting volatility clustering and heavy tails in monthly commodity prices.
- After Marriott–Pope / Kendall finite-sample bias correction ($\hat{\phi}_{\text{MP}}$), `4` of the `5` exhaustible series reach the unit-root boundary (`Tin` (`1.00000`), `Zinc` (`1.00000`), `Silver` (`1.00000`), `TSP` (`1.00000`)), while natural-gas feedstock `Urea` retains the fastest exhaustible mean reversion ($\hat{\kappa} = 0.1377$, half-life `5.03` yr, $\hat{\phi}_{\text{MP}} = 0.99356$) and phosphate-rock `TSP` reverts slowly ($\hat{\kappa} = 0.0212$, half-life `32.67` yr). Among renewable series, `Tobacco, US import u.v.` is non-stationary even before bias correction ($\hat{\phi}_{\text{MLE}} \ge 1$).

### 3.2 2-Factor Schwartz–Smith (2000) Kalman Filter MLE & Econometric Diagnostics

The mean-reversion regression estimates $\Delta \ln P_t = \alpha + \beta \ln P_{t-1} + u_t$ with Classical OLS, White HC1, Newey–West HAC, and decade-clustered standard errors. `LR(2F vs 1F)` tests the 2-factor Schwartz–Smith Kalman likelihood against 1-factor OU ($\chi^2_2$). `JB` (Jarque–Bera), `LB Q(12)` (Ljung–Box at 12 monthly lags), and `DW` (Durbin–Watson) are evaluated on the standardized Kalman prediction innovations; `Perm p` is a 1,000-replication half-sample regime-shift permutation test on monthly log returns.

| Commodity | $\hat{\kappa}_{\text{SS}}$ | $\hat{\mu}_\xi$ | $\hat{\sigma}_\chi$ | $\hat{\sigma}_\xi$ | $\hat{\rho}_{\chi\xi}$ | LR(2F vs 1F) | LR $p$ | $\hat{\beta}_{\text{MR}}$ | $t_{\text{HAC}}$ | SE$_{\text{HAC}}$ | SE$_{\text{Decade}}$ | LB $Q(12)$ | DW | JB Stat | Perm $p$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Tin` | 0.0437 | 0.0442 | 0.1853 | 0.0003 | 0.995 | 0.63 | 0.7308 | -0.00098 | -0.281 | 0.00347 | 0.00271 | 123.93 | 1.338 | 365.0 | 0.4256 |
| `Zinc` | 0.1977 | 0.0388 | 0.2111 | 0.0003 | 0.621 | 3.75 | 0.1535 | -0.00293 | -0.984 | 0.00298 | 0.00250 | 105.45 | 1.416 | 331.0 | 0.9690 |
| `Silver` | 29.5336 | 0.0079 | 0.3284 | 0.3301 | -0.995 | 39.78 | <0.0001 | -0.00332 | -0.514 | 0.00645 | 0.00693 | 19.50 | 1.996 | 390.4 | 0.0100 |
| `Urea` | 0.3703 | 0.0345 | 0.4409 | 0.0003 | -0.958 | 5.55 | 0.0624 | -0.01141 | -1.837 | 0.00621 | 0.00588 | 14.71 | 1.839 | 36066.2 | 0.7982 |
| `TSP` | 0.1339 | 0.0375 | 0.2069 | 0.0003 | 0.986 | 2.61 | 0.2706 | -0.00177 | -0.345 | 0.00513 | 0.00386 | 285.71 | 1.136 | 6935.9 | 0.5015 |
| `Sorghum` | 0.2347 | 0.0242 | 0.1904 | 0.0003 | 0.995 | 2.32 | 0.3129 | -0.00686 | -1.917 | 0.00358 | 0.00300 | 63.90 | 1.539 | 693.8 | 0.9471 |
| `Soybean meal` | 0.3419 | 0.0238 | 0.2274 | 0.0003 | 0.981 | 5.27 | 0.0719 | -0.00837 | -1.907 | 0.00439 | 0.00536 | 100.92 | 1.377 | 3225.5 | 0.9950 |
| `Soybean oil` | 0.2064 | 0.0262 | 0.2154 | 0.0003 | -0.995 | 3.01 | 0.2219 | -0.00561 | -1.087 | 0.00516 | 0.00379 | 86.42 | 1.383 | 427.9 | 0.7522 |
| `Soybeans` | 0.2417 | 0.0231 | 0.1961 | 0.0003 | -0.332 | 2.05 | 0.3583 | -0.00770 | -1.931 | 0.00399 | 0.00506 | 60.16 | 1.517 | 1214.8 | 0.8521 |
| `Sugar, EU` | 54.5982 | 0.0170 | 0.2843 | 0.1344 | -0.395 | 27.44 | <0.0001 | -0.00559 | -1.853 | 0.00301 | 0.00517 | 52.87 | 2.008 | 147510.8 | 0.1049 |
| `Sugar, US` | 0.1838 | 0.0257 | 0.1986 | 0.0003 | 0.990 | 0.30 | 0.8597 | -0.00726 | -1.884 | 0.00385 | 0.00459 | 99.34 | 1.631 | 3319.6 | 0.5824 |
| `Sugar, world` | 0.2155 | 0.0242 | 0.3567 | 0.0003 | 0.995 | 0.16 | 0.9209 | -0.01181 | -1.639 | 0.00721 | 0.00531 | 52.09 | 1.539 | 181.6 | 0.7612 |
| `Sunflower oil` | 0.2292 | 0.0315 | 0.2218 | 0.0003 | 0.995 | 0.00 | 1.0000 | -0.02101 | -1.305 | 0.01611 | 0.00469 | 50.60 | 1.314 | 1191.3 | 0.9800 |
| `Tea, Colombo` | 0.6509 | 0.0274 | 0.2778 | 0.0003 | -0.875 | 15.01 | 0.0006 | -0.00819 | -1.975 | 0.00415 | 0.00517 | 68.56 | 1.753 | 2284.9 | 0.8671 |
| `Tea, Kolkata` | 3.6087 | 0.0143 | 0.4096 | 0.1043 | 0.716 | 45.20 | <0.0001 | -0.05181 | -4.675 | 0.01108 | 0.02314 | 318.19 | 1.851 | 2522.2 | 0.9740 |
| `Tea, Mombasa` | 0.4986 | 0.0152 | 0.2218 | 0.0003 | -0.994 | 7.88 | 0.0194 | -0.01458 | -2.526 | 0.00577 | 0.00851 | 26.81 | 1.848 | 9723.6 | 0.9580 |
| `Tea, avg 3 auctions` | 1.1729 | 0.0168 | 0.1732 | 0.0894 | 0.214 | 8.74 | 0.0127 | -0.00920 | -2.223 | 0.00414 | 0.00720 | 115.35 | 2.107 | 4052.2 | 0.8891 |
| `Tobacco, US import u.v.` | 2.5641 | 0.0202 | 0.0603 | 0.1240 | -0.971 | — | — | 0.00078 | 0.353 | 0.00221 | 0.00341 | 166.98 | 1.947 | 31693.6 | 0.5355 |
| `Wheat, US HRW` | 0.2200 | 0.0235 | 0.1980 | 0.0003 | -0.267 | 2.86 | 0.2388 | -0.00629 | -1.445 | 0.00435 | 0.00517 | 71.79 | 1.506 | 3874.2 | 0.9590 |
| `Wheat, US SRW` | 0.3888 | 0.0156 | 0.2335 | 0.0003 | -0.995 | 2.29 | 0.3190 | -0.01808 | -1.831 | 0.00987 | 0.00468 | 31.24 | 1.647 | 147.9 | 0.8062 |

**Specification diagnostic notes (Table 3.2):**
- Monthly Kalman innovations reject Gaussianity at the 1% level on `20/20` series (`JB` $p < 0.01$) and reject white-noise autocorrelation (`LB Q(12)` $p < 0.01$) on `18/20` series (`DW` $\in [1.136, 2.107]$), consistent with World Bank monthly-average time aggregation (Working 1960 effect) and inventory-cycle persistence.
- Under Dickey–Fuller left-tail inference ($t_{\text{HAC}} < -2.86$ at 5%), `0/5` exhaustible series reject a unit root in nominal log prices over 1960–2026 (strongest negative statistic: `Urea` at $t_{\text{HAC}} = -1.837$). Among renewables, `Tea, Kolkata` ($t_{\text{HAC}} = -4.675$) crosses the 5% Dickey–Fuller threshold. In the 1,000-replication half-sample regime-shift permutation test, `Silver` ($p = 0.0100$) shows a significant shift at the 5% level.
- As documented in [`docs/PHD_GUIDE.md`](PHD_GUIDE.md), spot-only 2-factor Schwartz–Smith estimation without a futures term structure can approach boundary ridges ($\hat{\sigma}_\xi \to 0$ or $|\hat{\rho}| \to 0.995$) when persistence is near-unit-root (e.g., `Tin`), and market prices of risk $(\lambda_\chi, \lambda_\xi)$ remain unidentified from spot prices alone.

### 3.3 Exhaustible vs. Renewable Benchmark Contrast (All 20 World Bank Series)

| Cross-Sectional Statistic | Exhaustible Panel (`n = 5`) | Renewable Panel (`n = 15`) | Difference (`Exh - Ren`) |
| :--- | ---: | ---: | ---: |
| Median annualized GBM drift (alpha) | 0.0616 | 0.0442 | +0.0175 |
| Mean annualized GBM drift (alpha) | 0.0721 | 0.0517 | +0.0203 |
| Median annualized volatility (sigma) | 0.2106 | 0.2143 | -0.0037 |
| Mean annualized volatility (sigma) | 0.2606 | 0.2289 | +0.0317 |
| Median Boot SE / Asym SE ratio (sigma) | 3.36 | 3.42 | -0.05 |
| Median 1F OU speed (kappa, stationary) | 0.0352 | 0.0997 | -0.0645 |
| Median 1F OU half-life (years) | 19.67 | 6.95 | +12.72 |
| Median Hotelling mean-reversion t_HAC | -0.514 | -1.884 | +1.369 |
| Median Dixit-Pindyck option wedge (x) | 2.85 | 2.88 | -0.03 |

---

## 4. Empirical Real Options, 4-Trigger Hysteresis, PDE Parity & 2F LSMC

To connect empirical calibration directly to capital budgeting under uncertainty, each of the five exhaustible commodities is evaluated at its **latest observed World Bank nominal spot price** (`2026-07-01`) using its pure-Rust GBM volatility $\hat{\sigma}$ and a discount-rate structure anchored to the observed U.S. Treasury 10-Year Par Yield mean ($r_{\text{10Y}} = 4.155\%$, `2022-06-10`..`2026-12-14`):

- Project risk-adjusted hurdle rate: $\rho = r_{\text{10Y}} + 4.00\% = 8.155\%$
- Net convenience yield: $\delta = 4.00\%$
- Normalized unit-capacity mine/plant cost structure: operating flow cost $C = 0.60 P_{\text{last}}$, sunk capital investment $I = 5.00 P_{\text{last}}$, mothballed maintenance $M = 0.15 P_{\text{last}}$, mothballing cost $E_M = 0.40 P_{\text{last}}$, reactivation cost $R_c = 1.20 P_{\text{last}}$, abandonment cost $E_A = 0.50 P_{\text{last}}$.

For every commodity, `hotelling real-options` computes exact analytical perpetual entry ($P_I^*$) and the coupled 4-trigger hysteresis band ($P_A^* < P_M^* < P_R^* < P_I^*$); `hotelling pde` independently verifies both the steady-state Chebyshev moving-boundary PDE and the `200 × 1000` Crank–Nicolson Brennan–Schwartz parabolic LCP; and `hotelling estimate` prices an at-the-money 3-year American spot call under the calibrated 2-factor Schwartz–Smith process (`20,000` in-sample + `10,000` out-of-sample paths).

| Commodity | Unit | $P_{\text{last}}$ (`2026-07`) | $\hat{\sigma}$ | $P_A^*$ | $P_M^*$ | $P_R^*$ | $P_I^*$ (4-Trig) | $P_I^*$ (Perp.) | Option Wedge | SS PDE Rel Err | CN (`200×1000`) Rel Err | 2F LSMC OOS (SE) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Tin` | `$/mt` | 52,971.00 | 0.1857 | 7,561.09 | 13,361.91 | 38,012.32 | 71,102.67 | 71,220.55 | 2.72x | `1.277e-13` | `4.174e-04` | 10,202.76 (±84.67) |
| `Zinc` | `$/mt` | 3,599.00 | 0.2106 | 463.78 | 888.29 | 2,707.10 | 5,115.91 | 5,136.09 | 2.89x | `1.330e-13` | `3.834e-04` | 727.47 (±3.93) |
| `Silver` | `$/troy oz` | 58.80 | 0.2622 | 6.11 | 13.87 | 48.51 | 94.00 | 95.21 | 3.28x | `2.458e-13` | `2.966e-04` | 18.35 (±0.24) |
| `Urea` | `$/mt` | 400.00 | 0.4376 | 20.60 | 81.87 | 434.81 | 922.77 | 994.02 | 5.03x | `1.353e-13` | `3.194e-03` | 160.58 (±1.08) |
| `TSP` | `$/mt` | 719.50 | 0.2069 | 94.17 | 178.17 | 537.43 | 1,013.96 | 1,017.53 | 2.86x | `4.536e-14` | `3.884e-04` | 114.71 (±0.80) |

**Verification & economic takeaways (Table 4):**
- Across all `5` exhaustible commodities, the steady-state Chebyshev PDE matches the exact analytical Dixit–Pindyck trigger to `<= 2.458e-13` relative error, and the `200 × 1000` Crank–Nicolson parabolic LCP agrees within `[2.966e-04, 3.194e-03]` relative error (maximum LCP complementarity residual `1.164e-09`).
- Empirical volatility differences translate sharply into investment inertia: lowest-volatility `Tin` ($\hat{\sigma} = 0.1857$) requires a `2.72x` option-value wedge above the Marshallian zero-NPV threshold, whereas highest-volatility `Urea` ($\hat{\sigma} = 0.4376$) requires a `5.03x` wedge and exhibits a wide mothballing/reactivation hysteresis band.

---

## 5. Structural Hotelling (1931) & Salant (1976) Sensitivity to Observed Treasury Yields

Using four empirically observed 10-Year U.S. Treasury Par Yield regimes from `$REAL_DATA_DIR/ust_yield_curve_real.csv` (sample minimum, 4.5-year sample mean, latest observation, and sample maximum), we invoke `hotelling hotelling` ($S_0 = 100$, $P(q) = 120 - 2q$, $c_0 = 20$) and `hotelling salant --mpne` ($S_C = 600$, $S_F = 400$, $c_C = c_F = 10$, $P(Q) = 120 - Q$) to trace how real-world discount-rate shifts alter exhaustible extraction timing and oligopoly rents.

| Observed UST 10Y Regime | Yield $r$ | $T^*_{\text{comp}}$ (yr) | $T^*_{\text{mon}}$ (yr) | $P_{\text{comp}}(0)$ | $\lambda_{\text{comp}}(0)$ | Cheb Rent Rel Err | Salant $T_F$ (yr) | Salant $T_C$ (yr) | Cartel NPV (OLNE) | Cartel NPV (MPNE) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sample Min (2022-08-01) | `2.600%` | 13.1075 | 18.9822 | 91.1204 | 71.1204 | `5.924e-11` | 18.0300 | 39.0855 | 31,069.46 | 31,476.39 |
| Sample Mean (n=1,126) | `4.155%` | 10.5260 | 15.3472 | 84.5732 | 64.5732 | `9.835e-11` | 14.5614 | 32.3319 | 24,761.73 | 25,280.04 |
| Latest (2026-12-14) | `4.860%` | 9.7908 | 14.3138 | 82.1368 | 62.1368 | `1.168e-10` | 13.5750 | 30.4333 | 22,588.37 | 23,141.33 |
| Sample Max (2026-10-05) | `5.310%` | 9.4004 | 13.7655 | 80.7041 | 60.7041 | `1.287e-10` | 13.0515 | 29.4316 | 21,355.94 | 21,927.20 |

**Comparative statics verified by pure-Rust solvers (Table 5):**
- Higher real interest rates tilt extraction sharply toward the present: moving from the observed 10Y sample trough (`2.60%`) to the sample peak (`5.31%`) accelerates competitive exhaustion from `13.11` to `9.40` years and compresses initial scarcity rent $\lambda(0)$ from `71.12` to `60.70`.
- Across every observed Treasury yield regime, the strict Salant (1976) exhaustion ordering $T_F < T_{\text{comp}} < T_C < T_{\text{mon}}$ holds (max OLNE residual norm `4.547e-13`), Chebyshev HJB collocation recovers analytical initial scarcity rent to `<= 1.287e-10` relative error, and discrete-time Markov-Perfect feedback NPV tracks the same monotonic discount-rate comparative statics (with a small ~1.3%–2.7% level offset relative to continuous-time OLNE from discrete-period discounting).

---

## 6. Reproducibility & Repository Hygiene

- **Zero fabricated numbers:** All outputs in Tables 1–5 are parsed directly from live JSON emitted by the compiled `hotelling` binary reading `$REAL_DATA_DIR/wb_energy_commodities_real.csv` and `$REAL_DATA_DIR/ust_yield_curve_real.csv`.
- **Large-file & gitignore policy:** Neither the 15,000-row fleet CSVs nor generated benchmark CSVs in `benchmarks/data/` are committed to git (`benchmarks/data/` is gitignored; `scripts/verify.sh` enforces `< 2 MB` across the repository). When `$REAL_DATA_DIR` is absent on an external machine, `examples/real_data_analysis.py` falls back cleanly to the committed 186 KB verbatim exhaustible slice at `crates/hotelling-core/tests/fixtures/wb_pinksheet_exhaustible_slice.csv`.
