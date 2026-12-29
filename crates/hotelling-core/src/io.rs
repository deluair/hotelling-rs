//! Zero-dependency CSV loading (World Bank Pink Sheet schema & general
//! streaming CSV parsing), JSON serialization, and report formatting utilities.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{HotellingError, Result};

/// A single row from a World Bank Pink Sheet CSV (`freq,variant,date,commodity,unit,value`).
#[derive(Debug, Clone, PartialEq)]
pub struct PinkSheetRow {
    /// Observation frequency (e.g., `"monthly"`).
    pub freq: String,
    /// Price variant (e.g., `"price_nominal"` or `"price_real"`).
    pub variant: String,
    /// ISO-8601 observation date (e.g., `"1960-01-01"`).
    pub date: String,
    /// World Bank commodity series label (e.g., `"Tin"`, `"Zinc"`, `"Silver"`, `"Crude oil, Brent"`).
    pub commodity: String,
    /// Reported physical price unit (e.g., `"$/mt"`, `"$/bbl"`, `"$/troy oz"`).
    pub unit: String,
    /// Positive spot price value.
    pub value: f64,
}

/// Ordered univariate commodity price time series extracted from a Pink Sheet CSV.
#[derive(Debug, Clone, PartialEq)]
pub struct CommoditySeries {
    /// Commodity label.
    pub commodity: String,
    /// Unit string.
    pub unit: String,
    /// Observation frequency (`"monthly"`, etc.).
    pub freq: String,
    /// Price variant (`"price_nominal"`, etc.).
    pub variant: String,
    /// Chronologically sorted ISO-8601 date labels.
    pub dates: Vec<String>,
    /// Chronologically sorted spot prices $P_t > 0$.
    pub prices: Vec<f64>,
    /// Time step $\Delta t$ in years (e.g., $1/12$ for monthly data).
    pub dt_years: f64,
}

impl CommoditySeries {
    /// Number of price observations $n + 1$.
    pub fn len(&self) -> usize {
        self.prices.len()
    }

    /// Returns `true` if no observations are present.
    pub fn is_empty(&self) -> bool {
        self.prices.is_empty()
    }
}

/// Generic streaming CSV table loaded with header names and string cells.
#[derive(Debug, Clone, PartialEq)]
pub struct CsvTable {
    /// Column header labels.
    pub headers: Vec<String>,
    /// Parsed data rows (each of length `headers.len()`).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Read an arbitrary RFC-4180 CSV file via streaming `BufReader`.
    pub fn from_path(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| HotellingError::IoError {
            context: path.display().to_string(),
            message: e.to_string(),
        })?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        let header_line = match lines.next() {
            Some(Ok(l)) => l,
            Some(Err(e)) => {
                return Err(HotellingError::IoError {
                    context: path.display().to_string(),
                    message: e.to_string(),
                });
            }
            None => {
                return Err(HotellingError::EmptySeries {
                    name: path.display().to_string(),
                });
            }
        };
        let headers: Vec<String> = parse_csv_line(&header_line)?
            .into_iter()
            .map(|h| h.trim().trim_start_matches('\u{feff}').to_string())
            .collect();
        let expected_cols = headers.len();
        let mut rows = Vec::new();

        for (idx, line_res) in lines.enumerate() {
            let line_no = idx + 2;
            let line = line_res.map_err(|e| HotellingError::IoError {
                context: path.display().to_string(),
                message: e.to_string(),
            })?;
            if line.trim().is_empty() {
                continue;
            }
            let fields = parse_csv_line(&line).map_err(|e| match e {
                HotellingError::ParseError { message, .. } => HotellingError::ParseError {
                    line: line_no,
                    message,
                },
                other => other,
            })?;
            if fields.len() != expected_cols {
                return Err(HotellingError::ParseError {
                    line: line_no,
                    message: format!("expected {expected_cols} columns, got {}", fields.len()),
                });
            }
            rows.push(fields);
        }

        Ok(Self { headers, rows })
    }

    /// Find column index by exact trimmed header name.
    pub fn col_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Extract a numeric `f64` column by header name.
    pub fn f64_column(&self, name: &str) -> Result<Vec<f64>> {
        let idx = self.col_index(name).ok_or_else(|| {
            HotellingError::invalid_param("column", format!("missing column `{name}`"))
        })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r, row) in self.rows.iter().enumerate() {
            let v: f64 = row[idx]
                .trim()
                .parse()
                .map_err(|_| HotellingError::ParseError {
                    line: r + 2,
                    message: format!("invalid f64 `{}` in column `{name}`", row[idx]),
                })?;
            out.push(v);
        }
        Ok(out)
    }

    /// Extract an integer `i64` column by header name.
    pub fn i64_column(&self, name: &str) -> Result<Vec<i64>> {
        let idx = self.col_index(name).ok_or_else(|| {
            HotellingError::invalid_param("column", format!("missing column `{name}`"))
        })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r, row) in self.rows.iter().enumerate() {
            let v: i64 = row[idx]
                .trim()
                .parse()
                .map_err(|_| HotellingError::ParseError {
                    line: r + 2,
                    message: format!("invalid i64 `{}` in column `{name}`", row[idx]),
                })?;
            out.push(v);
        }
        Ok(out)
    }

    /// Extract a trimmed `String` column by header name.
    pub fn string_column(&self, name: &str) -> Result<Vec<String>> {
        let idx = self.col_index(name).ok_or_else(|| {
            HotellingError::invalid_param("column", format!("missing column `{name}`"))
        })?;
        Ok(self
            .rows
            .iter()
            .map(|row| row[idx].trim().to_string())
            .collect())
    }
}

/// Parse a single RFC-4180 CSV line (supporting quoted fields with embedded
/// commas and escaped double quotes `""`).
pub fn parse_csv_line(line: &str) -> Result<Vec<String>> {
    let trimmed = line.strip_suffix('\r').unwrap_or(line);
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = trimmed.chars().peekable();
    let mut in_quotes = false;
    let mut field_started = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else {
            match ch {
                ',' => {
                    fields.push(std::mem::take(&mut current));
                    field_started = false;
                }
                '"' if !field_started => {
                    in_quotes = true;
                    field_started = true;
                }
                '"' => {
                    return Err(HotellingError::ParseError {
                        line: 0,
                        message: String::from("unexpected quote inside unquoted CSV field"),
                    });
                }
                _ => {
                    current.push(ch);
                    field_started = true;
                }
            }
        }
    }

    if in_quotes {
        return Err(HotellingError::ParseError {
            line: 0,
            message: String::from("unterminated quoted CSV field"),
        });
    }
    fields.push(current);
    Ok(fields)
}

fn infer_dt_years(freq: &str) -> f64 {
    match freq.trim().to_ascii_lowercase().as_str() {
        "monthly" | "m" => 1.0 / 12.0,
        "quarterly" | "q" => 0.25,
        "annual" | "yearly" | "a" | "y" => 1.0,
        "weekly" | "w" => 1.0 / 52.0,
        "daily" | "d" => 1.0 / 252.0,
        _ => 1.0 / 12.0,
    }
}

struct PinkSheetHeaderIdx {
    freq: usize,
    variant: usize,
    date: usize,
    commodity: usize,
    unit: usize,
    value: usize,
    total_cols: usize,
}

fn parse_pinksheet_header(line: &str) -> Result<PinkSheetHeaderIdx> {
    let cols: Vec<String> = parse_csv_line(line)?
        .into_iter()
        .map(|s| s.trim().trim_start_matches('\u{feff}').to_ascii_lowercase())
        .collect();
    let find = |name: &str| -> Result<usize> {
        cols.iter()
            .position(|c| c == name)
            .ok_or_else(|| HotellingError::ParseError {
                line: 1,
                message: format!("Pink Sheet CSV missing required header column `{name}`"),
            })
    };
    Ok(PinkSheetHeaderIdx {
        freq: find("freq")?,
        variant: find("variant")?,
        date: find("date")?,
        commodity: find("commodity")?,
        unit: find("unit")?,
        value: find("value")?,
        total_cols: cols.len(),
    })
}

/// Stream-parse all rows from a World Bank Pink Sheet CSV file (`freq,variant,date,commodity,unit,value`).
pub fn load_pinksheet_csv(path: &Path) -> Result<Vec<PinkSheetRow>> {
    let file = File::open(path).map_err(|e| HotellingError::IoError {
        context: path.display().to_string(),
        message: e.to_string(),
    })?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let header_line = match lines.next() {
        Some(Ok(l)) => l,
        Some(Err(e)) => {
            return Err(HotellingError::IoError {
                context: path.display().to_string(),
                message: e.to_string(),
            });
        }
        None => {
            return Err(HotellingError::EmptySeries {
                name: path.display().to_string(),
            });
        }
    };
    let hidx = parse_pinksheet_header(&header_line)?;
    let mut out = Vec::new();

    for (idx, line_res) in lines.enumerate() {
        let line_no = idx + 2;
        let line = line_res.map_err(|e| HotellingError::IoError {
            context: path.display().to_string(),
            message: e.to_string(),
        })?;
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(&line).map_err(|e| match e {
            HotellingError::ParseError { message, .. } => HotellingError::ParseError {
                line: line_no,
                message,
            },
            other => other,
        })?;
        if fields.len() != hidx.total_cols {
            return Err(HotellingError::ParseError {
                line: line_no,
                message: format!("expected {} columns, got {}", hidx.total_cols, fields.len()),
            });
        }
        let val_str = fields[hidx.value].trim();
        let val: f64 = val_str.parse().map_err(|_| HotellingError::ParseError {
            line: line_no,
            message: format!("invalid numeric value `{val_str}`"),
        })?;
        if !val.is_finite() || val <= 0.0 {
            return Err(HotellingError::ParseError {
                line: line_no,
                message: format!("commodity price must be finite and > 0, got {val}"),
            });
        }
        out.push(PinkSheetRow {
            freq: fields[hidx.freq].trim().to_string(),
            variant: fields[hidx.variant].trim().to_string(),
            date: fields[hidx.date].trim().to_string(),
            commodity: fields[hidx.commodity].trim().to_string(),
            unit: fields[hidx.unit].trim().to_string(),
            value: val,
        });
    }

    if out.is_empty() {
        return Err(HotellingError::EmptySeries {
            name: path.display().to_string(),
        });
    }
    Ok(out)
}

/// Load a specific commodity price series from a World Bank Pink Sheet CSV file.
///
/// Filters rows matching `commodity` (exact match, trimmed), validates positive
/// finite prices, and sorts chronologically by ISO-8601 `date`.
/// Reuses a single line buffer and borrows unquoted fields directly to avoid
/// per-row heap allocations.
pub fn load_pinksheet_series(path: &Path, commodity: &str) -> Result<CommoditySeries> {
    let target = commodity.trim();
    if target.is_empty() {
        return Err(HotellingError::invalid_param(
            "commodity",
            "commodity name must be non-empty",
        ));
    }
    load_pinksheet_series_inner(path, Some(target))
}

/// Load a commodity series from a World Bank Pink Sheet CSV in a single pass.
/// When `commodity` is `None`, selects `"Tin"` if present, otherwise the
/// alphabetically first commodity (matching `list_pinksheet_commodities` +
/// `load_pinksheet_series` without reading the file twice).
pub fn load_pinksheet_series_auto(path: &Path, commodity: Option<&str>) -> Result<CommoditySeries> {
    let target = match commodity {
        Some(c) => {
            let trimmed = c.trim();
            if trimmed.is_empty() {
                return Err(HotellingError::invalid_param(
                    "commodity",
                    "commodity name must be non-empty",
                ));
            }
            Some(trimmed)
        }
        None => None,
    };
    load_pinksheet_series_inner(path, target)
}

fn load_pinksheet_series_inner(path: &Path, target: Option<&str>) -> Result<CommoditySeries> {
    let file = File::open(path).map_err(|e| HotellingError::IoError {
        context: path.display().to_string(),
        message: e.to_string(),
    })?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf = String::with_capacity(256);

    let first_bytes = reader
        .read_line(&mut line_buf)
        .map_err(|e| HotellingError::IoError {
            context: path.display().to_string(),
            message: e.to_string(),
        })?;
    if first_bytes == 0 {
        return Err(HotellingError::EmptySeries {
            name: path.display().to_string(),
        });
    }
    let header_line = line_buf.trim_end_matches(['\r', '\n']);
    let hidx = parse_pinksheet_header(header_line)?;

    let mut pairs: Vec<(String, f64)> = Vec::new();
    let mut chosen = String::new();
    let mut locked_tin = false;
    let mut unit = String::new();
    let mut freq = String::new();
    let mut variant = String::new();
    let mut is_sorted = true;
    let mut raw_spans: Vec<(usize, usize)> = Vec::with_capacity(hidx.total_cols);
    let mut quoted_fields: Vec<String>;
    let mut line_no = 1usize;

    loop {
        line_buf.clear();
        let n_bytes = reader
            .read_line(&mut line_buf)
            .map_err(|e| HotellingError::IoError {
                context: path.display().to_string(),
                message: e.to_string(),
            })?;
        if n_bytes == 0 {
            break;
        }
        line_no += 1;
        let line = line_buf.trim_end_matches(['\r', '\n']);
        if line.trim().is_empty() {
            continue;
        }

        let (f_comm, f_date, f_val, f_unit, f_freq, f_var): (&str, &str, &str, &str, &str, &str) =
            if !line.as_bytes().contains(&b'"') {
                raw_spans.clear();
                let bytes = line.as_bytes();
                let mut start = 0usize;
                for (pos, &b) in bytes.iter().enumerate() {
                    if b == b',' {
                        raw_spans.push((start, pos));
                        start = pos + 1;
                    }
                }
                raw_spans.push((start, bytes.len()));
                if raw_spans.len() != hidx.total_cols {
                    return Err(HotellingError::ParseError {
                        line: line_no,
                        message: format!(
                            "expected {} columns, got {}",
                            hidx.total_cols,
                            raw_spans.len()
                        ),
                    });
                }
                let cell = |col: usize| -> &str {
                    let (s, e) = raw_spans[col];
                    line[s..e].trim()
                };
                (
                    cell(hidx.commodity),
                    cell(hidx.date),
                    cell(hidx.value),
                    cell(hidx.unit),
                    cell(hidx.freq),
                    cell(hidx.variant),
                )
            } else {
                quoted_fields = parse_csv_line(line).map_err(|e| match e {
                    HotellingError::ParseError { message, .. } => HotellingError::ParseError {
                        line: line_no,
                        message,
                    },
                    other => other,
                })?;
                if quoted_fields.len() != hidx.total_cols {
                    return Err(HotellingError::ParseError {
                        line: line_no,
                        message: format!(
                            "expected {} columns, got {}",
                            hidx.total_cols,
                            quoted_fields.len()
                        ),
                    });
                }
                (
                    quoted_fields[hidx.commodity].trim(),
                    quoted_fields[hidx.date].trim(),
                    quoted_fields[hidx.value].trim(),
                    quoted_fields[hidx.unit].trim(),
                    quoted_fields[hidx.freq].trim(),
                    quoted_fields[hidx.variant].trim(),
                )
            };

        match target {
            Some(req) => {
                if f_comm != req {
                    continue;
                }
                if chosen.is_empty() {
                    chosen.push_str(req);
                }
            }
            None => {
                if f_comm.is_empty() {
                    continue;
                }
                if locked_tin {
                    if f_comm != "Tin" {
                        continue;
                    }
                } else if f_comm == "Tin" {
                    pairs.clear();
                    chosen.clear();
                    chosen.push_str("Tin");
                    unit.clear();
                    freq.clear();
                    variant.clear();
                    is_sorted = true;
                    locked_tin = true;
                } else if chosen.is_empty() || f_comm < chosen.as_str() {
                    pairs.clear();
                    chosen.clear();
                    chosen.push_str(f_comm);
                    unit.clear();
                    freq.clear();
                    variant.clear();
                    is_sorted = true;
                } else if f_comm != chosen.as_str() {
                    continue;
                }
            }
        }

        let val: f64 = f_val.parse().map_err(|_| HotellingError::ParseError {
            line: line_no,
            message: format!("invalid numeric value `{f_val}`"),
        })?;
        if !val.is_finite() || val <= 0.0 {
            return Err(HotellingError::ParseError {
                line: line_no,
                message: format!("commodity price must be finite and > 0, got {val}"),
            });
        }
        if unit.is_empty() {
            unit.push_str(f_unit);
            freq.push_str(f_freq);
            variant.push_str(f_var);
        }
        if is_sorted {
            if let Some((prev_d, _)) = pairs.last() {
                if f_date < prev_d.as_str() {
                    is_sorted = false;
                }
            }
        }
        pairs.push((f_date.to_string(), val));
    }

    if pairs.is_empty() {
        return Err(HotellingError::EmptySeries {
            name: target.unwrap_or(&chosen).to_string(),
        });
    }

    if !is_sorted {
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
    }
    let mut dates = Vec::with_capacity(pairs.len());
    let mut prices = Vec::with_capacity(pairs.len());
    for (d, p) in pairs {
        dates.push(d);
        prices.push(p);
    }

    let dt_years = infer_dt_years(&freq);
    Ok(CommoditySeries {
        commodity: chosen,
        unit,
        freq,
        variant,
        dates,
        prices,
        dt_years,
    })
}

/// List all unique `(commodity, unit, observation_count)` tuples present in a
/// World Bank Pink Sheet CSV file, sorted alphabetically by commodity name.
pub fn list_pinksheet_commodities(path: &Path) -> Result<Vec<(String, String, usize)>> {
    let file = File::open(path).map_err(|e| HotellingError::IoError {
        context: path.display().to_string(),
        message: e.to_string(),
    })?;
    let reader = BufReader::new(file);
    let mut lines = reader.lines();

    let header_line = match lines.next() {
        Some(Ok(l)) => l,
        Some(Err(e)) => {
            return Err(HotellingError::IoError {
                context: path.display().to_string(),
                message: e.to_string(),
            });
        }
        None => {
            return Err(HotellingError::EmptySeries {
                name: path.display().to_string(),
            });
        }
    };
    let hidx = parse_pinksheet_header(&header_line)?;

    let mut map: BTreeMap<String, (String, usize)> = BTreeMap::new();
    for (idx, line_res) in lines.enumerate() {
        let line_no = idx + 2;
        let line = line_res.map_err(|e| HotellingError::IoError {
            context: path.display().to_string(),
            message: e.to_string(),
        })?;
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(&line).map_err(|e| match e {
            HotellingError::ParseError { message, .. } => HotellingError::ParseError {
                line: line_no,
                message,
            },
            other => other,
        })?;
        if fields.len() != hidx.total_cols {
            return Err(HotellingError::ParseError {
                line: line_no,
                message: format!("expected {} columns, got {}", hidx.total_cols, fields.len()),
            });
        }
        let comm = fields[hidx.commodity].trim().to_string();
        let unit = fields[hidx.unit].trim().to_string();
        let entry = map.entry(comm).or_insert((unit, 0));
        entry.1 += 1;
    }

    Ok(map
        .into_iter()
        .map(|(comm, (unit, count))| (comm, unit, count))
        .collect())
}

/// Minimal zero-dependency JSON value tree for deterministic CLI and benchmark
/// serialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON finite number (`NaN`/`Inf` serialize safely as `null`).
    Number(f64),
    /// JSON UTF-8 string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Ordered JSON object preserving insertion order for deterministic diffs.
    Object(Vec<(String, JsonValue)>),
}

fn push_escaped_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_number(out: &mut String, x: f64) {
    if !x.is_finite() {
        out.push_str("null");
        return;
    }
    if x == 0.0 {
        out.push('0');
        return;
    }
    use std::fmt::Write;
    let _ = write!(out, "{x}");
}

fn write_json_recursive(out: &mut String, val: &JsonValue, indent: Option<usize>, depth: usize) {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(x) => push_json_number(out, *x),
        JsonValue::String(s) => push_escaped_json_string(out, s),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..((depth + 1) * ind) {
                        out.push(' ');
                    }
                }
                write_json_recursive(out, item, indent, depth + 1);
            }
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..(depth * ind) {
                    out.push(' ');
                }
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..((depth + 1) * ind) {
                        out.push(' ');
                    }
                }
                push_escaped_json_string(out, k);
                if indent.is_some() {
                    out.push_str(": ");
                } else {
                    out.push(':');
                }
                write_json_recursive(out, v, indent, depth + 1);
            }
            if let Some(ind) = indent {
                out.push('\n');
                for _ in 0..(depth * ind) {
                    out.push(' ');
                }
            }
            out.push('}');
        }
    }
}

impl JsonValue {
    /// Serialize this JSON value to a compact single-line string.
    pub fn to_compact_string(&self) -> Result<String> {
        let mut out = String::new();
        write_json_recursive(&mut out, self, None, 0);
        Ok(out)
    }

    /// Serialize this JSON value to a human-readable indented string.
    pub fn to_pretty_string(&self, indent_spaces: usize) -> Result<String> {
        let mut out = String::new();
        write_json_recursive(&mut out, self, Some(indent_spaces), 0);
        Ok(out)
    }
}
