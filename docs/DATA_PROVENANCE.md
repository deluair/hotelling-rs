# Empirical Data Provenance

## Primary Fleet Dataset: World Bank Commodity Price Data ("Pink Sheet")

- **Source Agency:** The World Bank — Prospects Group, Commodity Markets Outlook ("Pink Sheet" Monthly Prices)
- **Origin File:** `b1/finobservatory/data/parquet/wb_pinksheet.parquet`
- **Fleet Local CSV Path:** `$REAL_DATA_DIR/wb_energy_commodities_real.csv` (840,553 bytes; 15,000 data rows + 1 header row)
- **Schema:** `freq,variant,date,commodity,unit,value`
  - `freq`: `monthly` (all 15,000 rows)
  - `variant`: `price_nominal` (all 15,000 rows)
  - `date`: ISO-8601 monthly dates spanning `1960-01-01` through `2026-07-01`
  - `commodity`: 20 distinct World Bank Pink Sheet commodity series
  - `unit`: `$/kg`, `$/mt`, or `$/troy oz`
  - `value`: positive floating-point nominal monthly spot price

### Verified Inventory of `$REAL_DATA_DIR/wb_energy_commodities_real.csv` (Checked 2026-12-28)

The 15,000-row fleet CSV extract contains the following 20 World Bank Pink Sheet monthly series. Exhaustible mineral and hydrocarbon-feedstock series used directly for empirical Hotelling/real-options calibration are highlighted first:

| Commodity | Category | Unit | Observations | Date Span | Min | Max |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| `Tin` | Exhaustible Base Metal | `$/mt` | 799 | 1960-01-01 .. 2026-07-01 | 2163.00 | 53563.00 |
| `Zinc` | Exhaustible Base Metal | `$/mt` | 799 | 1960-01-01 .. 2026-07-01 | 177.00 | 4405.00 |
| `Silver` | Exhaustible Precious Metal | `$/troy oz` | 559 | 1980-01-01 .. 2026-07-01 | 3.60 | 92.10 |
| `Urea` | Natural-Gas Feedstock Fertilizer | `$/mt` | 799 | 1960-01-01 .. 2026-07-01 | 16.00 | 925.00 |
| `TSP` | Phosphate-Rock Mineral Fertilizer | `$/mt` | 799 | 1960-01-01 .. 2026-07-01 | 36.00 | 1131.50 |
| `Sorghum` | Agricultural | `$/mt` | 799 | 1960-01-01 .. 2026-07-01 | 35.00 | 323.60 |
| `Soybean meal` | Agricultural | `$/mt` | 799 | 1960-01-01 .. 2026-07-01 | 69.00 | 651.00 |
| `Soybean oil` | Agricultural | `$/mt` | 799 | 1960-01-01 .. 2026-07-01 | 157.00 | 1963.00 |
| `Soybeans` | Agricultural | `$/mt` | 799 | 1960-01-01 .. 2026-07-01 | 88.00 | 737.00 |
| `Sugar, EU` | Agricultural | `$/kg` | 799 | 1960-01-01 .. 2026-07-01 | 0.11 | 0.78 |
| `Sugar, US` | Agricultural | `$/kg` | 799 | 1960-01-01 .. 2026-07-01 | 0.12 | 1.26 |
| `Sugar, world` | Agricultural | `$/kg` | 799 | 1960-01-01 .. 2026-07-01 | 0.03 | 1.24 |
| `Sunflower oil` | Agricultural | `$/mt` | 289 | 2002-02-01 .. 2026-07-01 | 543.00 | 2361.00 |
| `Tea, Colombo` | Agricultural | `$/kg` | 799 | 1960-01-01 .. 2026-07-01 | 0.43 | 4.49 |
| `Tea, Kolkata` | Agricultural | `$/kg` | 799 | 1960-01-01 .. 2026-07-01 | 0.66 | 4.07 |
| `Tea, Mombasa` | Agricultural | `$/kg` | 799 | 1960-01-01 .. 2026-07-01 | 0.72 | 3.39 |
| `Tea, avg 3 auctions` | Agricultural | `$/kg` | 799 | 1960-01-01 .. 2026-07-01 | 0.71 | 3.37 |
| `Tobacco, US import u.v.` | Agricultural | `$/mt` | 797 | 1960-01-01 .. 2026-05-01 | 1001.00 | 7054.00 |
| `Wheat, US HRW` | Agricultural | `$/mt` | 799 | 1960-01-01 .. 2026-07-01 | 52.20 | 522.30 |
| `Wheat, US SRW` | Agricultural | `$/mt` | 571 | 1979-01-01 .. 2026-07-01 | 85.30 | 446.70 |

**Note on Schema Generality:** `hotelling_core::io::load_pinksheet_csv` and `hotelling_core::io::load_pinksheet_series` parse any World Bank Pink Sheet CSV adhering to the canonical `freq,variant,date,commodity,unit,value` layout — including crude oil (`Crude oil, Brent`, `Crude oil, WTI`, `Crude oil, average`), natural gas, and coal when present in full Pink Sheet exports, as well as the verified exhaustible mineral/energy-feedstock series (`Tin`, `Zinc`, `Silver`, `Urea`, `TSP`) shipped in `$REAL_DATA_DIR/wb_energy_commodities_real.csv`.

## Committed Empirical Test Fixture Slice (`< 190 KB`)

- **Path:** `crates/hotelling-core/tests/fixtures/wb_pinksheet_exhaustible_slice.csv`
- **Size:** 186,575 bytes (3,755 data rows + 1 header row)
- **Provenance:** Exact verbatim subset of `$REAL_DATA_DIR/wb_energy_commodities_real.csv` (World Bank Prospects Group "Pink Sheet" Monthly Nominal Commodity Prices, `b1/finobservatory/data/parquet/wb_pinksheet.parquet`) containing all five exhaustible mineral and hydrocarbon-feedstock series:
  - `Silver` (`$/troy oz`, 559 monthly rows, `1980-01-01` .. `2026-07-01`)
  - `TSP` (`$/mt`, 799 monthly rows, `1960-01-01` .. `2026-07-01`)
  - `Tin` (`$/mt`, 799 monthly rows, `1960-01-01` .. `2026-07-01`)
  - `Urea` (`$/mt`, 799 monthly rows, `1960-01-01` .. `2026-07-01`)
  - `Zinc` (`$/mt`, 799 monthly rows, `1960-01-01` .. `2026-07-01`)
- No data files $> 500\text{ KB}$ are committed to git; `benchmarks/data/*.csv` is gitignored.
