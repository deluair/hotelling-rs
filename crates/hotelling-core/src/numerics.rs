//! Core numerical primitives: compensated summation, Welford variance,
//! log-sum-exp, special & distribution functions (normal, Student-t, chi2, F,
//! Gamma/Beta), Chebyshev collocation bases, Gaussian quadrature rules,
//! monotone cubic PCHIP interpolation, and 1D root-finding / optimization.

use std::f64::consts::PI;

use crate::error::{HotellingError, Result};
use crate::linalg::Matrix;

/// Neumaier (1974) compensated floating-point accumulator minimizing $O(n \varepsilon_{\text{mach}})$ drift.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NeumaierSum {
    /// Running partial sum.
    sum: f64,
    /// Running lost-low-order-bits compensation term.
    comp: f64,
}

impl NeumaierSum {
    /// Create a zeroed Neumaier accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one observation `x` into the compensated sum.
    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// Return the compensated total.
    #[inline]
    pub fn total(&self) -> f64 {
        self.sum + self.comp
    }
}

/// Welford (1962) single-pass online mean and variance accumulator with exact
/// degrees-of-freedom control.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WelfordStats {
    /// Number of observations ingested.
    count: usize,
    /// Running mean.
    mean: f64,
    /// Running sum of squared deviations $\sum (x_i - \bar{x})^2$.
    m2: f64,
}

impl WelfordStats {
    /// Create an empty Welford accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ingest a single observation `x`.
    #[inline]
    pub fn push(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Total number of observations ingested.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Merge another independent Welford accumulator into `self` using Chan's
    /// (1983) numerically stable parallel variance combination formula.
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        let na = self.count as f64;
        let nb = other.count as f64;
        let n_tot = na + nb;
        let delta = other.mean - self.mean;
        self.mean += delta * (nb / n_tot);
        self.m2 += other.m2 + delta * delta * (na * nb / n_tot);
        self.count += other.count;
    }

    /// Sample mean (returns error if empty).
    pub fn mean(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(HotellingError::EmptySeries {
                name: String::from("WelfordStats"),
            });
        }
        Ok(self.mean)
    }

    /// Unbiased sample variance using exact DOF divisor $n - 1$ (requires $n \ge 2$).
    pub fn sample_variance(&self) -> Result<f64> {
        if self.count < 2 {
            return Err(HotellingError::InsufficientObservations {
                required: 2,
                actual: self.count,
            });
        }
        Ok(self.m2 / ((self.count - 1) as f64))
    }

    /// Population / Gaussian MLE variance using divisor $n$ (requires $n \ge 1$).
    pub fn mle_variance(&self) -> Result<f64> {
        if self.count == 0 {
            return Err(HotellingError::EmptySeries {
                name: String::from("WelfordStats"),
            });
        }
        Ok(self.m2 / (self.count as f64))
    }

    /// Standard error of the sample mean $s / \sqrt{n}$ (requires $n \ge 2$).
    pub fn standard_error(&self) -> Result<f64> {
        let var = self.sample_variance()?;
        Ok((var / (self.count as f64)).sqrt())
    }
}

/// Overflow-safe $\ln \sum_i e^{z_i}$ using the maximum shift trick and Neumaier summation.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(HotellingError::EmptySeries {
            name: String::from("log_sum_exp"),
        });
    }
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return Err(HotellingError::invalid_param(
                "values",
                "log_sum_exp received NaN",
            ));
        }
        if v > max_v {
            max_v = v;
        }
    }
    if max_v == f64::NEG_INFINITY {
        return Ok(f64::NEG_INFINITY);
    }
    if max_v == f64::INFINITY {
        return Ok(f64::INFINITY);
    }
    let mut sum = NeumaierSum::new();
    for &v in values {
        sum.add((v - max_v).exp());
    }
    Ok(max_v + sum.total().ln())
}

/// Complementary error function $\operatorname{erfc}(x)$ accurate to $< 10^{-15}$
/// across all real $x$ (Cody 1969 rational Chebyshev approximation).
#[allow(clippy::excessive_precision)]
pub fn erfc_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();
    if y > 26.543 {
        return if x > 0.0 { 0.0 } else { 2.0 };
    }

    let result = if y <= 0.46875 {
        // Compute erf(y) then 1 - erf(y)
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e0,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_020_2e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_170_6e3,
        ];
        let ysq = y * y;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_y = y * (xnum + A[3]) / (xden + B[3]);
        1.0 - erf_y
    } else if y <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_9e-1,
            8.883_149_794_388_375_9e0,
            6.611_919_063_714_163_0e1,
            2.986_351_381_974_001_3e2,
            8.819_522_212_417_690_9e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_3e3,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_124_9e2,
            5.371_811_018_620_098_6e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247_2e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let mut res = (xnum + C[7]) / (xden + D[7]);
        // Exact split of y^2 to avoid exp(-y^2) rounding loss
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        res *= (-ysq * ysq).exp() * (-del).exp();
        res
    } else {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_227_7e-2,
            6.587_491_615_298_378_0e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822_4e0,
            1.872_952_849_923_460_5e0,
            5.279_051_029_514_284_1e-1,
            6.051_834_131_244_131_9e-2,
            2.335_204_976_268_691_9e-3,
        ];
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut res = ysq * (xnum + P[4]) / (xden + Q[4]);
        res = (0.564_189_583_547_756_3 - res) / y;
        let ysq_split = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq_split) * (y + ysq_split);
        res *= (-ysq_split * ysq_split).exp() * (-del).exp();
        res
    };

    if x < 0.0 {
        2.0 - result
    } else {
        result
    }
}

/// Standard normal probability density function $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2/2}$.
pub fn norm_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal cumulative distribution function $\Phi(z)$ to near machine precision ($< 10^{-15}$).
pub fn norm_cdf(z: f64) -> Result<f64> {
    HotellingError::check_finite("z", z)?;
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    Ok(0.5 * erfc_approx(-z * INV_SQRT_2))
}

/// Inverse standard normal CDF $\Phi^{-1}(p)$ for $p \in (0, 1)$ accurate to $< 10^{-15}$
/// via Acklam's rational approximation followed by two Halley refinement steps.
#[allow(clippy::excessive_precision)]
pub fn norm_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(HotellingError::invalid_param(
            "p",
            format!("probability must lie in (0, 1), got {p}"),
        ));
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Halley refinement for full IEEE-754 double precision
    for _ in 0..2 {
        let e = norm_cdf(x)? - p;
        let pdf = norm_pdf(x);
        if pdf > 1e-300 {
            let u = e / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    Ok(x)
}

/// Natural logarithm of the Gamma function $\ln \Gamma(x)$ for $x > 0$
/// via Lanczos approximation ($g = 7$, $n = 9$, accuracy $< 10^{-14}$).
#[allow(clippy::excessive_precision)]
pub fn ln_gamma(x: f64) -> Result<f64> {
    HotellingError::check_positive("x", x)?;
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let sin_px = (PI * x).sin();
        return Ok(PI.ln() - sin_px.abs().ln() - ln_gamma(1.0 - x)?);
    }
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + (i as f64));
    }
    let t = z + 7.5;
    Ok(0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Regularized lower incomplete gamma function $P(a, x) = \frac{1}{\Gamma(a)} \int_0^x t^{a-1} e^{-t}\,dt$.
pub fn reg_incomplete_gamma_lower(a: f64, x: f64) -> Result<f64> {
    HotellingError::check_positive("a", a)?;
    HotellingError::check_non_negative("x", x)?;
    if x == 0.0 {
        return Ok(0.0);
    }
    let gln = ln_gamma(a)?;
    if x < a + 1.0 {
        // Series representation
        let mut ap = a;
        let mut del = 1.0 / a;
        let mut sum = del;
        for _ in 0..2_000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1e-15 {
                return Ok((sum * (-x + a * x.ln() - gln).exp()).clamp(0.0, 1.0));
            }
        }
        Err(HotellingError::ConvergenceFailure {
            algorithm: String::from("reg_incomplete_gamma_lower"),
            iterations: 2_000,
            residual: del.abs(),
        })
    } else {
        // Lentz continued fraction for Q(a, x) = 1 - P(a, x)
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-300;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=2_000 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-300 {
                d = 1e-300;
            }
            c = b + an / c;
            if c.abs() < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                let q = ((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0);
                return Ok((1.0 - q).clamp(0.0, 1.0));
            }
        }
        Err(HotellingError::ConvergenceFailure {
            algorithm: String::from("reg_incomplete_gamma_upper"),
            iterations: 2_000,
            residual: 1.0,
        })
    }
}

/// Regularized incomplete beta function $I_x(a, b)$ via Lentz continued fraction.
pub fn reg_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    HotellingError::check_positive("a", a)?;
    HotellingError::check_positive("b", b)?;
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(HotellingError::invalid_param(
            "x",
            format!("must lie in [0, 1], got {x}"),
        ));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let betacf = |x_v: f64, a_v: f64, b_v: f64| -> Result<f64> {
        const FPMIN: f64 = 1e-300;
        let qab = a_v + b_v;
        let qap = a_v + 1.0;
        let qam = a_v - 1.0;
        let mut c = 1.0_f64;
        let mut d = 1.0 - qab * x_v / qap;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        d = 1.0 / d;
        let mut h = d;
        for m in 1..=2_000 {
            let mf = m as f64;
            let m2 = 2.0 * mf;
            let aa = mf * (b_v - mf) * x_v / ((qam + m2) * (a_v + m2));
            d = 1.0 + aa * d;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = 1.0 + aa / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            h *= d * c;
            let aa2 = -(a_v + mf) * (qab + mf) * x_v / ((a_v + m2) * (qap + m2));
            d = 1.0 + aa2 * d;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = 1.0 + aa2 / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                return Ok(h);
            }
        }
        Err(HotellingError::ConvergenceFailure {
            algorithm: String::from("reg_incomplete_beta"),
            iterations: 2_000,
            residual: 1.0,
        })
    };

    let bt =
        (ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf(x, a, b)? / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(1.0 - x, b, a)? / b).clamp(0.0, 1.0))
    }
}

/// Chi-squared cumulative distribution function $F_{\chi^2}(x; \nu)$.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    HotellingError::check_positive("df", df)?;
    HotellingError::check_finite("x", x)?;
    if x <= 0.0 {
        return Ok(0.0);
    }
    reg_incomplete_gamma_lower(0.5 * df, 0.5 * x)
}

/// Student-$t$ cumulative distribution function $F_t(t; \nu)$.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    HotellingError::check_positive("df", df)?;
    HotellingError::check_finite("t", t)?;
    let x = df / (df + t * t);
    let ib = reg_incomplete_beta(x, 0.5 * df, 0.5)?;
    if t >= 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Fisher-$F$ cumulative distribution function $F_F(x; d_1, d_2)$.
pub fn f_cdf(x: f64, d1: f64, d2: f64) -> Result<f64> {
    HotellingError::check_positive("d1", d1)?;
    HotellingError::check_positive("d2", d2)?;
    HotellingError::check_finite("x", x)?;
    if x <= 0.0 {
        return Ok(0.0);
    }
    let u = (d1 * x) / (d1 * x + d2);
    reg_incomplete_beta(u, 0.5 * d1, 0.5 * d2)
}

/// Inverse chi-squared CDF $F_{\chi^2}^{-1}(p; \nu)$ for $p \in (0, 1)$ accurate to $< 10^{-13}$.
pub fn chi2_inv_cdf(p: f64, df: f64) -> Result<f64> {
    HotellingError::check_positive("df", df)?;
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(HotellingError::invalid_param(
            "p",
            format!("probability must lie in (0, 1), got {p}"),
        ));
    }
    // Exact closed form for df == 2
    if (df - 2.0).abs() <= 1e-15 {
        return Ok(-2.0 * (1.0 - p).ln());
    }

    // Wilson-Hilferty starting approximation
    let z = norm_inv_cdf(p)?;
    let w = 2.0 / (9.0 * df);
    let cube = 1.0 - w + z * w.sqrt();
    let mut x = if cube > 0.1 {
        df * cube * cube * cube
    } else {
        // Small-df lower-tail power-law asymptote: P(a, x/2) ~ (x/2)^a / Gamma(a+1)
        let a = 0.5 * df;
        2.0 * (p * (ln_gamma(a + 1.0)?).exp()).powf(1.0 / a).max(1e-100)
    };

    // Bracket [lo, hi] around quantile for guaranteed monotone convergence
    let mut lo = 0.0_f64;
    let mut hi = x.max(1.0) * 2.0;
    let mut bracket_steps = 0usize;
    while chi2_cdf(hi, df)? < p {
        lo = hi;
        hi *= 2.0;
        bracket_steps += 1;
        if !hi.is_finite() || bracket_steps > 1_024 {
            return Err(HotellingError::DomainError {
                message: format!(
                    "chi2_inv_cdf failed to bracket upper quantile for p={p}, df={df}"
                ),
            });
        }
    }
    x = x.clamp(lo.max(1e-300), hi);

    let half_df = 0.5 * df;
    let log_norm_const = half_df * (0.5_f64).ln() - ln_gamma(half_df)?;

    for _ in 0..50 {
        let cdf = chi2_cdf(x, df)?;
        let err = cdf - p;
        if err.abs() <= 1e-14 {
            return Ok(x);
        }
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let log_pdf = log_norm_const + (half_df - 1.0) * x.ln() - 0.5 * x;
        let pdf = log_pdf.exp();
        let cand = if pdf > 1e-300 {
            x - err / pdf
        } else {
            0.5 * (lo + hi)
        };
        let next_x = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (next_x - x).abs() <= 1e-14 * (1.0 + x) {
            return Ok(next_x);
        }
        x = next_x;
    }
    Ok(x)
}

/// Inverse Student-$t$ CDF $F_t^{-1}(p; \nu)$ for $p \in (0, 1)$ accurate to $< 10^{-13}$.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    HotellingError::check_positive("df", df)?;
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(HotellingError::invalid_param(
            "p",
            format!("probability must lie in (0, 1), got {p}"),
        ));
    }
    if (p - 0.5).abs() <= 1e-16 {
        return Ok(0.0);
    }
    // Exact closed form for Cauchy (df == 1)
    if (df - 1.0).abs() <= 1e-15 {
        return Ok((PI * (p - 0.5)).tan());
    }
    // Exact closed form for df == 2
    if (df - 2.0).abs() <= 1e-15 {
        return Ok((2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt());
    }

    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let p_up = if p > 0.5 { p } else { 1.0 - p };
    let z = norm_inv_cdf(p_up)?;
    // Cornish-Fisher expansion on positive half-line
    let z2 = z * z;
    let g1 = (z2 + 1.0) * z / 4.0;
    let g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0;
    let mut t = (z + g1 / df + g2 / (df * df)).max(1e-12);

    let mut lo = 0.0_f64;
    let mut hi = t.max(1.0) * 2.0;
    let mut bracket_steps = 0usize;
    while student_t_cdf(hi, df)? < p_up {
        lo = hi;
        hi *= 2.0;
        bracket_steps += 1;
        if !hi.is_finite() || bracket_steps > 1_024 {
            return Err(HotellingError::DomainError {
                message: format!(
                    "student_t_inv_cdf failed to bracket upper quantile for p={p}, df={df}"
                ),
            });
        }
    }
    t = t.clamp(lo, hi);

    let log_c = ln_gamma(0.5 * (df + 1.0))? - ln_gamma(0.5 * df)? - 0.5 * (df * PI).ln();
    for _ in 0..50 {
        let cdf = student_t_cdf(t, df)?;
        let err = cdf - p_up;
        if err.abs() <= 1e-14 {
            return Ok(sign * t);
        }
        if err < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let pdf = (log_c - 0.5 * (df + 1.0) * (1.0 + (t * t) / df).ln()).exp();
        let cand = if pdf > 1e-300 {
            t - err / pdf
        } else {
            0.5 * (lo + hi)
        };
        let next_t = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (next_t - t).abs() <= 1e-14 * (1.0 + t) {
            return Ok(sign * next_t);
        }
        t = next_t;
    }
    Ok(sign * t)
}

/// Inverse Fisher-$F$ CDF $F_F^{-1}(p; d_1, d_2)$ for $p \in (0, 1)$ accurate to $< 10^{-13}$.
pub fn f_inv_cdf(p: f64, d1: f64, d2: f64) -> Result<f64> {
    HotellingError::check_positive("d1", d1)?;
    HotellingError::check_positive("d2", d2)?;
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(HotellingError::invalid_param(
            "p",
            format!("probability must lie in (0, 1), got {p}"),
        ));
    }

    // Initial guess from ratio of independent chi-squared quantiles / degrees of freedom
    let x1 = chi2_inv_cdf(p, d1)? / d1;
    let mut x = x1.max(1e-8);
    let mut lo = 0.0_f64;
    let mut hi = x.max(1.0) * 2.0;
    let mut bracket_steps = 0usize;
    while f_cdf(hi, d1, d2)? < p {
        lo = hi;
        hi *= 2.0;
        bracket_steps += 1;
        if !hi.is_finite() || bracket_steps > 1_024 {
            return Err(HotellingError::DomainError {
                message: format!(
                    "f_inv_cdf failed to bracket upper quantile for p={p}, d1={d1}, d2={d2}"
                ),
            });
        }
    }
    while lo > 0.0 && f_cdf(lo, d1, d2)? > p {
        lo *= 0.5;
    }
    x = x.clamp(lo.max(1e-300), hi);

    let a = 0.5 * d1;
    let b = 0.5 * d2;
    let log_beta = ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?;
    let ratio = d1 / d2;

    for _ in 0..60 {
        let cdf = f_cdf(x, d1, d2)?;
        let err = cdf - p;
        if err.abs() <= 1e-14 {
            return Ok(x);
        }
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let log_pdf =
            a * ratio.ln() + (a - 1.0) * x.ln() - (a + b) * (1.0 + ratio * x).ln() - log_beta;
        let pdf = log_pdf.exp();
        let cand = if pdf > 1e-300 {
            x - err / pdf
        } else {
            0.5 * (lo + hi)
        };
        let next_x = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
        if (next_x - x).abs() <= 1e-14 * (1.0 + x) {
            return Ok(next_x);
        }
        x = next_x;
    }
    Ok(x)
}

/// Standard bivariate normal CDF $\Phi_2(x, y; \rho) = \mathbb{P}(Z_1 \le x, Z_2 \le y)$
/// for $\rho \in [-1, 1]$ accurate to $< 10^{-14}$ via Genz (2004) 20-point
/// Gauss-Legendre integration.
pub fn bivariate_norm_cdf(x: f64, y: f64, rho: f64) -> Result<f64> {
    HotellingError::check_finite("x", x)?;
    HotellingError::check_finite("y", y)?;
    if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
        return Err(HotellingError::invalid_param(
            "rho",
            format!("correlation must lie in [-1, 1], got {rho}"),
        ));
    }
    if rho == 0.0 {
        return Ok((norm_cdf(x)? * norm_cdf(y)?).clamp(0.0, 1.0));
    }
    if rho == 1.0 {
        return norm_cdf(x.min(y));
    }
    if rho == -1.0 {
        return Ok((norm_cdf(x)? + norm_cdf(y)? - 1.0).clamp(0.0, 1.0));
    }

    let quad = QuadratureRule::gauss_legendre(20)?;
    let inv_two_pi = 1.0 / (2.0 * PI);

    if rho.abs() < 0.925 {
        let theta_max = rho.asin();
        let hs = 0.5 * (x * x + y * y);
        let xy = x * y;
        let integral = quad.integrate_on(0.0, theta_max, |theta| {
            let s = theta.sin();
            let c2 = 1.0 - s * s;
            (-(hs - xy * s) / c2).exp()
        })?;
        let res = norm_cdf(x)? * norm_cdf(y)? + inv_two_pi * integral;
        Ok(res.clamp(0.0, 1.0))
    } else {
        // High-correlation regime |rho| >= 0.925 (Genz 2004):
        // Separate the exact analytical leading integral over [0, asr] from the
        // smooth, cancellation-free remainder, splitting the integration interval
        // around the boundary layer u ~ a so 20-point Gauss-Legendre achieves < 1e-14.
        let asr = (1.0 - rho * rho).max(0.0).sqrt();
        let (a, b) = if rho > 0.0 {
            ((x - y).abs(), x * y)
        } else {
            ((x + y).abs(), -x * y)
        };

        let lead = if a == 0.0 {
            asr * (-0.5 * b).exp()
        } else {
            let z = a / (std::f64::consts::SQRT_2 * asr);
            let expo_end = -0.5 * b - z * z;
            if expo_end < -745.0 {
                0.0
            } else if z < 26.0 && (-0.5 * b).abs() < 700.0 {
                (-0.5 * b).exp() * (asr * (-z * z).exp() - a * (0.5 * PI).sqrt() * erfc_approx(z))
            } else {
                let inv_2z2 = 0.5 / (z * z);
                asr * expo_end.exp()
                    * (inv_2z2 - 3.0 * inv_2z2 * inv_2z2 + 15.0 * inv_2z2 * inv_2z2 * inv_2z2)
            }
        };

        let u_lo = if a > 0.0 { (a / 40.0).min(asr) } else { 0.0 };
        let mut pts = [0.0_f64; 5];
        let mut n_pts = 0usize;
        pts[n_pts] = u_lo;
        n_pts += 1;
        if a > 0.0 {
            for &scale in &[0.5, 1.5, 4.0] {
                let c = scale * a;
                if c > u_lo && c < asr {
                    pts[n_pts] = c;
                    n_pts += 1;
                }
            }
        }
        pts[n_pts] = asr;
        n_pts += 1;

        let half_a2 = 0.5 * a * a;
        let half_b = 0.5 * b;
        let mut rem = 0.0_f64;
        for seg in 0..(n_pts - 1) {
            let lo = pts[seg];
            let hi = pts[seg + 1];
            if hi <= lo {
                continue;
            }
            rem += quad.integrate_on(lo, hi, |u| {
                if u <= 1e-16 {
                    return 0.0;
                }
                let u2 = u * u;
                let root = (1.0 - u2).max(1e-30).sqrt();
                let one_p_root = 1.0 + root;
                let base_exp = -half_a2 / u2 - half_b;
                let delta_b = -half_b * u2 / (one_p_root * one_p_root);
                if base_exp < -700.0 && base_exp + delta_b < -700.0 {
                    return 0.0;
                }
                base_exp.exp() * (delta_b.exp_m1() + u2 / one_p_root) / root
            })?;
        }

        let integral = lead + rem;
        if rho > 0.0 {
            let res = norm_cdf(x.min(y))? - inv_two_pi * integral;
            Ok(res.clamp(0.0, 1.0))
        } else {
            let base = if x + y <= 0.0 {
                0.0
            } else if x >= y {
                (norm_cdf(y)? - norm_cdf(-x)?).max(0.0)
            } else {
                (norm_cdf(x)? - norm_cdf(-y)?).max(0.0)
            };
            Ok((base + inv_two_pi * integral).clamp(0.0, 1.0))
        }
    }
}

/// Chebyshev collocation grid type on $[-1, 1]$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChebyshevNodeKind {
    /// Chebyshev-Gauss-Lobatto extrema nodes $\xi_i = -\cos(\pi i / (N - 1))$ including endpoints $\pm 1$.
    Lobatto,
    /// Chebyshev-Gauss interior roots $\xi_i = -\cos((2i + 1)\pi / (2N))$.
    Gauss,
}

/// One-dimensional Chebyshev polynomial basis mapped to an arbitrary interval $[a, b]$.
#[derive(Debug, Clone, PartialEq)]
pub struct ChebyshevBasis {
    /// Lower domain endpoint $a$.
    pub lower: f64,
    /// Upper domain endpoint $b$.
    pub upper: f64,
    /// Number of basis functions / collocation nodes $N$.
    pub n_nodes: usize,
    /// Node placement kind (Lobatto or Gauss).
    pub kind: ChebyshevNodeKind,
    /// Reference nodes $\xi_i \in [-1, 1]$ in ascending order.
    pub xi_nodes: Vec<f64>,
    /// Physical nodes $x_i \in [a, b]$ in ascending order.
    pub x_nodes: Vec<f64>,
    /// Collocation matrix $\Phi \in \mathbb{R}^{N \times N}$ where $\Phi_{ij} = T_j(\xi_i)$.
    pub phi: Matrix,
}

impl ChebyshevBasis {
    /// Construct a Chebyshev collocation basis on `[lower, upper]` with `n_nodes >= 2`.
    pub fn new(lower: f64, upper: f64, n_nodes: usize, kind: ChebyshevNodeKind) -> Result<Self> {
        HotellingError::check_finite("lower", lower)?;
        HotellingError::check_finite("upper", upper)?;
        if upper <= lower {
            return Err(HotellingError::invalid_param(
                "upper",
                format!("must exceed lower ({lower}), got {upper}"),
            ));
        }
        if n_nodes < 2 {
            return Err(HotellingError::invalid_param(
                "n_nodes",
                format!("must be >= 2, got {n_nodes}"),
            ));
        }

        let mut xi_nodes = Vec::with_capacity(n_nodes);
        let mut x_nodes = Vec::with_capacity(n_nodes);
        let half = 0.5 * (upper - lower);
        let mid = 0.5 * (upper + lower);

        for i in 0..n_nodes {
            let xi = match kind {
                ChebyshevNodeKind::Lobatto => {
                    if i == 0 {
                        -1.0
                    } else if i + 1 == n_nodes {
                        1.0
                    } else {
                        -(PI * (i as f64) / ((n_nodes - 1) as f64)).cos()
                    }
                }
                ChebyshevNodeKind::Gauss => -(PI * (2 * i + 1) as f64 / (2 * n_nodes) as f64).cos(),
            };
            xi_nodes.push(xi);
            x_nodes.push(mid + half * xi);
        }

        let mut phi = Matrix::zeros(n_nodes, n_nodes);
        for (i, &xi) in xi_nodes.iter().enumerate() {
            let mut t_prev = 1.0_f64;
            let mut t_curr = xi;
            phi.set(i, 0, t_prev)?;
            if n_nodes > 1 {
                phi.set(i, 1, t_curr)?;
            }
            for j in 2..n_nodes {
                let t_next = 2.0 * xi * t_curr - t_prev;
                phi.set(i, j, t_next)?;
                t_prev = t_curr;
                t_curr = t_next;
            }
        }

        Ok(Self {
            lower,
            upper,
            n_nodes,
            kind,
            xi_nodes,
            x_nodes,
            phi,
        })
    }

    /// Map physical coordinate $x \in [a, b]$ to reference $\xi \in [-1, 1]$.
    #[inline]
    pub fn to_xi(&self, x: f64) -> f64 {
        2.0 * (x - self.lower) / (self.upper - self.lower) - 1.0
    }

    /// Evaluate the Chebyshev expansion $\sum_{j=0}^{N-1} c_j T_j(\xi(x))$ via
    /// Clenshaw's recurrence.
    pub fn eval(&self, coeffs: &[f64], x: f64) -> Result<f64> {
        if coeffs.len() != self.n_nodes {
            return Err(HotellingError::InvalidDimension {
                expected: format!("{} Chebyshev coefficients", self.n_nodes),
                actual: format!("{} coefficients", coeffs.len()),
            });
        }
        let xi = self.to_xi(x);
        Ok(clenshaw_eval(coeffs, xi))
    }

    /// Evaluate the first derivative $\frac{d}{dx} \sum_{j=0}^{N-1} c_j T_j(\xi(x))$.
    pub fn eval_deriv(&self, coeffs: &[f64], x: f64) -> Result<f64> {
        if coeffs.len() != self.n_nodes {
            return Err(HotellingError::InvalidDimension {
                expected: format!("{} Chebyshev coefficients", self.n_nodes),
                actual: format!("{} coefficients", coeffs.len()),
            });
        }
        let xi = self.to_xi(x);
        let d_dxi = clenshaw_deriv_xi(coeffs, xi);
        Ok(d_dxi * (2.0 / (self.upper - self.lower)))
    }

    /// Fit Chebyshev coefficients interpolating `values` into caller-owned `coeffs`
    /// with zero heap allocation (DCT-I for Lobatto, DCT-II for Gauss).
    pub fn fit_coefficients_into(&self, values: &[f64], coeffs: &mut [f64]) -> Result<()> {
        if values.len() != self.n_nodes || coeffs.len() != self.n_nodes {
            return Err(HotellingError::InvalidDimension {
                expected: format!("{} nodal values and coefficients", self.n_nodes),
                actual: format!("{} values, {} coeffs", values.len(), coeffs.len()),
            });
        }
        let n = self.n_nodes;
        let phi_slice = self.phi.as_slice();

        match self.kind {
            ChebyshevNodeKind::Lobatto => {
                let m = (n - 1) as f64;
                for (j, coeff_j) in coeffs.iter_mut().enumerate().take(n) {
                    let mut sum = 0.5 * values[0] * phi_slice[j]
                        + 0.5 * values[n - 1] * phi_slice[(n - 1) * n + j];
                    for (i, &val_i) in values.iter().enumerate().take(n - 1).skip(1) {
                        sum += val_i * phi_slice[i * n + j];
                    }
                    let scale = if j == 0 || j + 1 == n {
                        1.0 / m
                    } else {
                        2.0 / m
                    };
                    *coeff_j = scale * sum;
                }
            }
            ChebyshevNodeKind::Gauss => {
                let nf = n as f64;
                for (j, coeff_j) in coeffs.iter_mut().enumerate().take(n) {
                    let mut sum = 0.0_f64;
                    for (i, &val_i) in values.iter().enumerate().take(n) {
                        sum += val_i * phi_slice[i * n + j];
                    }
                    let scale = if j == 0 { 1.0 / nf } else { 2.0 / nf };
                    *coeff_j = scale * sum;
                }
            }
        }
        Ok(())
    }

    /// Fit Chebyshev coefficients $c$ interpolating nodal values $f(x_i)$ via
    /// exact discrete orthogonality (DCT-I for Lobatto, DCT-II for Gauss).
    pub fn fit_coefficients(&self, values: &[f64]) -> Result<Vec<f64>> {
        let mut coeffs = vec![0.0; self.n_nodes];
        self.fit_coefficients_into(values, &mut coeffs)?;
        Ok(coeffs)
    }

    /// Construct the exact $N \times N$ Chebyshev spectral differentiation matrix
    /// $D_x$ mapping nodal values $f(x_i)$ to nodal derivatives $f'(x_i)$.
    pub fn diff_matrix(&self) -> Result<Matrix> {
        let n = self.n_nodes;
        let scale = 2.0 / (self.upper - self.lower);
        let mut d = Matrix::zeros(n, n);

        match self.kind {
            ChebyshevNodeKind::Lobatto => {
                // Exact Trefethen (2000) formula for ascending Lobatto nodes
                // xi_i = -cos(pi * i / (N - 1))
                let m = (n - 1) as f64;
                let c_w = |k: usize| -> f64 {
                    if k == 0 || k + 1 == n {
                        2.0
                    } else {
                        1.0
                    }
                };
                for i in 0..n {
                    let mut row_sum = 0.0_f64;
                    for j in 0..n {
                        if i != j {
                            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                            // Note: ascending order negates the sign relative to descending cos(pi i / M),
                            // which is captured automatically by (xi_i - xi_j)!
                            let val =
                                (c_w(i) / c_w(j)) * sign / (self.xi_nodes[i] - self.xi_nodes[j]);
                            d.set(i, j, val * scale)?;
                            row_sum += val;
                        }
                    }
                    // Negative sum trick guarantees exact D * 1 = 0 to machine precision
                    let _ = m;
                    d.set(i, i, -row_sum * scale)?;
                }
            }
            ChebyshevNodeKind::Gauss => {
                // Barycentric differentiation weights for Chebyshev-Gauss nodes:
                // w_j = (-1)^j * sin((2j+1)pi / (2N))
                let mut w = vec![0.0; n];
                for (j, w_j) in w.iter_mut().enumerate().take(n) {
                    let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                    let theta = PI * ((2 * j + 1) as f64) / ((2 * n) as f64);
                    *w_j = sign * theta.sin();
                }
                for i in 0..n {
                    let mut row_sum = 0.0_f64;
                    for j in 0..n {
                        if i != j {
                            let val = (w[j] / w[i]) / (self.xi_nodes[i] - self.xi_nodes[j]);
                            d.set(i, j, val * scale)?;
                            row_sum += val;
                        }
                    }
                    d.set(i, i, -row_sum * scale)?;
                }
            }
        }
        Ok(d)
    }
}

/// Evaluate $\sum_{j=0}^{N-1} c_j T_j(\xi)$ via Clenshaw's recurrence.
#[inline]
pub fn clenshaw_eval(coeffs: &[f64], xi: f64) -> f64 {
    let n = coeffs.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return coeffs[0];
    }
    let mut b_k1 = 0.0_f64;
    let mut b_k2 = 0.0_f64;
    let two_xi = 2.0 * xi;
    for k in (1..n).rev() {
        let b_k = two_xi * b_k1 - b_k2 + coeffs[k];
        b_k2 = b_k1;
        b_k1 = b_k;
    }
    xi * b_k1 - b_k2 + coeffs[0]
}

/// Evaluate $\frac{d}{d\xi}\sum_{j=0}^{N-1} c_j T_j(\xi)$ via exact Chebyshev derivative
/// coefficient recurrence ($c'_k = c'_{k+2} + 2(k+1) c_{k+1}$) and Clenshaw evaluation.
pub fn clenshaw_deriv_xi(coeffs: &[f64], xi: f64) -> f64 {
    let n = coeffs.len();
    if n <= 1 {
        return 0.0;
    }
    let mut dc = vec![0.0; n - 1];
    dc[n - 2] = 2.0 * ((n - 1) as f64) * coeffs[n - 1];
    for k in (0..(n - 2)).rev() {
        let next2 = if k + 2 < n - 1 { dc[k + 2] } else { 0.0 };
        dc[k] = next2 + 2.0 * ((k + 1) as f64) * coeffs[k + 1];
    }
    dc[0] *= 0.5;
    clenshaw_eval(&dc, xi)
}

/// Gaussian quadrature nodes and weights for high-order numerical integration.
#[derive(Debug, Clone, PartialEq)]
pub struct QuadratureRule {
    /// Quadrature abscissas.
    pub nodes: Vec<f64>,
    /// Quadrature weights corresponding to `nodes`.
    pub weights: Vec<f64>,
}

impl QuadratureRule {
    /// Generate an $n$-point Gauss-Legendre rule on $[-1, 1]$ (exact for
    /// polynomials up to degree $2n - 1$) to machine precision.
    pub fn gauss_legendre(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(HotellingError::invalid_param("n", "must be >= 1"));
        }
        let mut nodes = vec![0.0; n];
        let mut weights = vec![0.0; n];
        let m = n.div_ceil(2);
        let nf = n as f64;

        for i in 0..m {
            let mut z = (PI * ((i as f64) + 0.75) / (nf + 0.5)).cos();
            let mut pp = 1.0_f64;
            for _ in 0..64 {
                let mut p1 = 1.0_f64;
                let mut p2 = 0.0_f64;
                for j in 1..=n {
                    let jf = j as f64;
                    let p3 = p2;
                    p2 = p1;
                    p1 = ((2.0 * jf - 1.0) * z * p2 - (jf - 1.0) * p3) / jf;
                }
                pp = nf * (z * p1 - p2) / (z * z - 1.0);
                let dz = p1 / pp;
                z -= dz;
                if dz.abs() <= 1e-15 {
                    break;
                }
            }
            // Store in ascending order
            nodes[i] = -z;
            nodes[n - 1 - i] = z;
            let w = 2.0 / ((1.0 - z * z) * pp * pp);
            weights[i] = w;
            weights[n - 1 - i] = w;
        }
        Ok(Self { nodes, weights })
    }

    /// Integrate a scalar function $f$ on $[a, b]$ using this rule (mapped from $[-1, 1]$).
    pub fn integrate_on<F>(&self, a: f64, b: f64, f: F) -> Result<f64>
    where
        F: Fn(f64) -> f64,
    {
        HotellingError::check_finite("a", a)?;
        HotellingError::check_finite("b", b)?;
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        let mut acc = NeumaierSum::new();
        for (&xi, &w) in self.nodes.iter().zip(self.weights.iter()) {
            let val = f(mid + half * xi);
            if !val.is_finite() {
                return Err(HotellingError::DomainError {
                    message: String::from("integrand evaluated to non-finite value"),
                });
            }
            acc.add(w * val);
        }
        Ok(half * acc.total())
    }
}

/// Find a root of a continuous scalar function $f(x) = 0$ on bracket $[a, b]$
/// with $f(a) f(b) \le 0$ using Brent's method.
pub fn brent_root<F>(a: f64, b: f64, tol: f64, max_iter: usize, f: F) -> Result<f64>
where
    F: Fn(f64) -> f64,
{
    HotellingError::check_finite("a", a)?;
    HotellingError::check_finite("b", b)?;
    HotellingError::check_positive("tol", tol)?;

    let mut xa = a;
    let mut xb = b;
    let mut fa = f(xa);
    let mut fb = f(xb);
    if !fa.is_finite() || !fb.is_finite() {
        return Err(HotellingError::DomainError {
            message: String::from("brent_root endpoint evaluated to non-finite value"),
        });
    }
    if fa == 0.0 {
        return Ok(xa);
    }
    if fb == 0.0 {
        return Ok(xb);
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(HotellingError::DomainError {
            message: format!("root not bracketed: f({a})={fa:.3e}, f({b})={fb:.3e}"),
        });
    }

    let mut xc = xa;
    let mut fc = fa;
    let mut d = xb - xa;
    let mut e = d;

    for _ in 0..max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            xc = xa;
            fc = fa;
            d = xb - xa;
            e = d;
        }
        if fc.abs() < fb.abs() {
            xa = xb;
            xb = xc;
            xc = xa;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * xb.abs() + 0.5 * tol;
        let xm = 0.5 * (xc - xb);
        if xm.abs() <= tol1 || fb == 0.0 {
            return Ok(xb);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if (xa - xc).abs() == 0.0 {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q1 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q1 * (q1 - r) - (xb - xa) * (r - 1.0)),
                    (q1 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let (p_adj, q_adj) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let min1 = 3.0 * xm * q_adj - (tol1 * q_adj).abs();
            let min2 = (e * q_adj).abs();
            if 2.0 * p_adj < min1.min(min2) {
                e = d;
                d = p_adj / q_adj;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        xa = xb;
        fa = fb;
        if d.abs() > tol1 {
            xb += d;
        } else {
            xb += if xm >= 0.0 { tol1 } else { -tol1 };
        }
        fb = f(xb);
        if !fb.is_finite() {
            return Err(HotellingError::DomainError {
                message: format!("brent_root function became non-finite at x={xb}"),
            });
        }
    }

    Err(HotellingError::ConvergenceFailure {
        algorithm: String::from("brent_root"),
        iterations: max_iter,
        residual: fb.abs(),
    })
}

/// Maximize a unimodal scalar function $f(x)$ on $[a, b]$ via Brent's parabolic
/// interpolation / golden-section search, returning `(x_star, f(x_star))`.
pub fn brent_maximize<F>(a: f64, b: f64, tol: f64, max_iter: usize, f: F) -> Result<(f64, f64)>
where
    F: Fn(f64) -> f64,
{
    HotellingError::check_finite("a", a)?;
    HotellingError::check_finite("b", b)?;
    HotellingError::check_positive("tol", tol)?;
    if b < a {
        return Err(HotellingError::invalid_param(
            "b",
            format!("must be >= a ({a}), got {b}"),
        ));
    }
    if (b - a).abs() <= f64::EPSILON * (1.0 + a.abs()) {
        let fa = f(a);
        return Ok((a, fa));
    }

    // Standard Brent minimization applied to g(x) = -f(x)
    const CGOLD: f64 = 0.381_966_011_250_105_1; // 1 - 1/phi
    let mut ax = a;
    let mut bx = b;
    let mut x = ax + CGOLD * (bx - ax);
    let mut w = x;
    let mut v = x;
    let mut fx = -f(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..max_iter {
        let xm = 0.5 * (ax + bx);
        let tol1 = tol * x.abs() + 1e-13;
        let tol2 = 2.0 * tol1;

        if (x - xm).abs() <= (tol2 - 0.5 * (bx - ax)) {
            break;
        }

        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (ax - x) && p < q * (bx - x) {
                d = p / q;
                let u = x + d;
                if (u - ax) < tol2 || (bx - u) < tol2 {
                    d = if xm >= x { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }

        if use_golden {
            e = if x >= xm { ax - x } else { bx - x };
            d = CGOLD * e;
        }

        let u = if d.abs() >= tol1 {
            x + d
        } else if d >= 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = -f(u);

        if fu < fx {
            if u >= x {
                ax = x;
            } else {
                bx = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                ax = u;
            } else {
                bx = u;
            }
            if fu < fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu < fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }

    // Check endpoints against interior best so boundary optima are exact
    let fa = f(a);
    let fb = f(b);
    let mut best_x = x;
    let mut best_f = -fx;
    if fa > best_f {
        best_x = a;
        best_f = fa;
    }
    if fb > best_f {
        best_x = b;
        best_f = fb;
    }
    Ok((best_x, best_f))
}

/// Piecewise Cubic Hermite Interpolating Polynomial (PCHIP, Fritsch-Carlson 1980)
/// preserving monotonicity and $C^1$ smoothness for value-function iteration.
#[derive(Debug, Clone, PartialEq)]
pub struct PchipSpline {
    /// Strictly increasing abscissas $x_0 < x_1 < \dots < x_{n-1}$.
    x: Vec<f64>,
    /// Nodal values $y_i$.
    y: Vec<f64>,
    /// Shape-preserving nodal derivatives $d_i$.
    d: Vec<f64>,
    /// Optional `(x0, h, inv_h)` metadata enabling $O(1)$ lookup on uniform grids.
    uniform_grid: Option<(f64, f64, f64)>,
}

impl PchipSpline {
    /// Construct a monotone PCHIP interpolant from sorted grid points and values.
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self> {
        let n = x.len();
        if n < 2 || y.len() != n {
            return Err(HotellingError::InvalidDimension {
                expected: format!("equal lengths >= 2 ({n})"),
                actual: format!("x={}, y={}", x.len(), y.len()),
            });
        }
        for i in 0..n {
            HotellingError::check_finite("x", x[i])?;
            HotellingError::check_finite("y", y[i])?;
        }
        for i in 0..(n - 1) {
            if x[i + 1] <= x[i] {
                return Err(HotellingError::invalid_param(
                    "x",
                    "grid nodes must be strictly increasing",
                ));
            }
        }
        let span = x[n - 1] - x[0];
        let h_uni = span / ((n - 1) as f64);
        let tol_uni = 1e-12 * (1.0 + span);
        let is_uniform = h_uni > 0.0
            && (1..(n - 1)).all(|i| ((x[i] - x[0]) - (i as f64) * h_uni).abs() <= tol_uni);
        let uniform_grid = if is_uniform {
            Some((x[0], h_uni, 1.0 / h_uni))
        } else {
            None
        };
        let d = vec![0.0; n];
        let mut spline = Self {
            x,
            y,
            d,
            uniform_grid,
        };
        spline.recompute_derivatives();
        Ok(spline)
    }

    /// Update nodal values in place on the fixed grid `self.x` with zero heap allocation.
    pub fn update_values(&mut self, y: &[f64]) -> Result<()> {
        if y.len() != self.x.len() {
            return Err(HotellingError::InvalidDimension {
                expected: format!("{} nodal values", self.x.len()),
                actual: format!("{} nodal values", y.len()),
            });
        }
        for &v in y {
            HotellingError::check_finite("y", v)?;
        }
        self.y.copy_from_slice(y);
        self.recompute_derivatives();
        Ok(())
    }

    fn recompute_derivatives(&mut self) {
        let n = self.x.len();
        let x = &self.x;
        let y = &self.y;
        let d = &mut self.d;

        let h0 = x[1] - x[0];
        let d0 = (y[1] - y[0]) / h0;
        if n == 2 {
            d[0] = d0;
            d[1] = d0;
            return;
        }

        // Exact 3-way sign in {-1, 0, +1} matching Fritsch-Carlson / SciPy _edge_case
        let sgn = |v: f64| -> i8 {
            if v > 0.0 {
                1
            } else if v < 0.0 {
                -1
            } else {
                0
            }
        };
        let endpoint_slope = |ha: f64, hb: f64, da: f64, db: f64| -> f64 {
            let mut slope = ((2.0 * ha + hb) * da - ha * db) / (ha + hb);
            if sgn(slope) != sgn(da) {
                slope = 0.0;
            } else if sgn(da) != sgn(db) && slope.abs() > 3.0 * da.abs() {
                slope = 3.0 * da;
            }
            slope
        };

        let mut h_prev = h0;
        let mut delta_prev = d0;
        let h1 = x[2] - x[1];
        let delta1 = (y[2] - y[1]) / h1;
        d[0] = endpoint_slope(h0, h1, d0, delta1);

        for i in 1..(n - 1) {
            let h_curr = x[i + 1] - x[i];
            let delta_curr = (y[i + 1] - y[i]) / h_curr;
            if delta_prev * delta_curr > 0.0 {
                let w1 = 2.0 * h_curr + h_prev;
                let w2 = h_curr + 2.0 * h_prev;
                d[i] = (w1 + w2) / (w1 / delta_prev + w2 / delta_curr);
            } else {
                d[i] = 0.0;
            }
            if i + 2 == n {
                d[n - 1] = endpoint_slope(h_curr, h_prev, delta_curr, delta_prev);
            }
            h_prev = h_curr;
            delta_prev = delta_curr;
        }
    }

    /// Evaluate the PCHIP interpolant at `xq` (clamping smoothly to endpoints),
    /// using an $O(1)$ direct index path on uniform grids.
    #[inline]
    pub fn eval(&self, xq: f64) -> f64 {
        let n = self.x.len();
        if xq <= self.x[0] {
            return self.y[0];
        }
        if xq >= self.x[n - 1] {
            return self.y[n - 1];
        }
        let (idx, h, t) = if let Some((x0, h_uni, inv_h)) = self.uniform_grid {
            let mut i = ((xq - x0) * inv_h) as usize;
            if i >= n - 1 {
                i = n - 2;
            }
            if xq < self.x[i] {
                i = i.saturating_sub(1);
            } else if i + 1 < n - 1 && xq >= self.x[i + 1] {
                i += 1;
            }
            let h_loc = self.x[i + 1] - self.x[i];
            let t_loc = if h_loc == h_uni {
                (xq - self.x[i]) * inv_h
            } else {
                (xq - self.x[i]) / h_loc
            };
            (i, h_loc, t_loc)
        } else {
            let i = match self.x.binary_search_by(|v| v.total_cmp(&xq)) {
                Ok(hit) => return self.y[hit],
                Err(ins) => ins.saturating_sub(1).min(n - 2),
            };
            let h_loc = self.x[i + 1] - self.x[i];
            (i, h_loc, (xq - self.x[i]) / h_loc)
        };
        let om = 1.0 - t;
        let t2 = t * t;
        let om2 = om * om;
        ((1.0 + 2.0 * t) * self.y[idx] + t * h * self.d[idx]) * om2
            + ((3.0 - 2.0 * t) * self.y[idx + 1] + (t - 1.0) * h * self.d[idx + 1]) * t2
    }

    /// Return the nodal derivatives $d_i$.
    pub fn nodal_derivatives(&self) -> &[f64] {
        &self.d
    }
}
