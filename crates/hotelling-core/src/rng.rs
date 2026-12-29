//! Deterministic, zero-dependency pseudo-random number generation for Monte Carlo
//! simulation and stationary block bootstrap.
//!
//! Uses `Xoshiro256StarStar` (Blackman & Vigna 2018) seeded via `SplitMix64`,
//! with exact $2^{128}$-step [`Xoshiro256StarStar::jump`] substreams for
//! bit-reproducible multi-core simulation under `std::thread::scope`, plus
//! Marsaglia polar Normal, Marsaglia-Tsang Gamma, Beta, Dirichlet, and
//! Student-$t$ samplers.

use crate::error::{HotellingError, Result};

/// High-quality 256-bit deterministic PRNG (`xoshiro256**`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Xoshiro256StarStar {
    /// Four 64-bit state words.
    state: [u64; 4],
    /// Cached spare standard normal variate from polar Box-Muller sampling.
    spare_normal: Option<u64>,
}

impl Xoshiro256StarStar {
    /// Seed a new generator deterministically from a 64-bit seed via `SplitMix64`.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            state: [next_sm(), next_sm(), next_sm(), next_sm()],
            spare_normal: None,
        }
    }

    /// Generate the next raw 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Generate a uniform `f64` in $[0, 1)$ with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Advance the generator state by $2^{128}$ calls for independent parallel
    /// worker streams under `std::thread::scope`.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];
        let mut s = [0u64; 4];
        for &j in &JUMP {
            for b in 0..64 {
                if (j & (1u64 << b)) != 0 {
                    s[0] ^= self.state[0];
                    s[1] ^= self.state[1];
                    s[2] ^= self.state[2];
                    s[3] ^= self.state[3];
                }
                let _ = self.next_u64();
            }
        }
        self.state = s;
        self.spare_normal = None;
    }

    /// Draw a standard normal variate $Z \sim \mathcal{N}(0, 1)$ via the
    /// Marsaglia polar method (exact, rejection-safe, no trig calls).
    #[inline]
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(bits) = self.spare_normal.take() {
            return f64::from_bits(bits);
        }
        loop {
            let u1 = 2.0 * self.next_f64() - 1.0;
            let u2 = 2.0 * self.next_f64() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                let z0 = u1 * factor;
                let z1 = u2 * factor;
                self.spare_normal = Some(z1.to_bits());
                return z0;
            }
        }
    }

    /// Draw an independent pair $(Z_0, Z_1) \sim \mathcal{N}(0, I_2)$ via the
    /// Marsaglia polar method, bypassing the spare-variate cache on fresh calls.
    #[inline]
    pub fn next_standard_normal_pair(&mut self) -> (f64, f64) {
        if let Some(bits) = self.spare_normal.take() {
            let z0 = f64::from_bits(bits);
            let z1 = self.next_standard_normal();
            return (z0, z1);
        }
        loop {
            let u1 = 2.0 * self.next_f64() - 1.0;
            let u2 = 2.0 * self.next_f64() - 1.0;
            let s = u1 * u1 + u2 * u2;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                return (u1 * factor, u2 * factor);
            }
        }
    }

    /// Draw a correlated bivariate standard normal pair $(Z_1, Z_2)$ with
    /// correlation $\rho \in [-1, 1]$.
    pub fn next_bivariate_normal(&mut self, rho: f64) -> Result<(f64, f64)> {
        if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
            return Err(HotellingError::invalid_param(
                "rho",
                format!("correlation must lie in [-1, 1], got {rho}"),
            ));
        }
        let z1 = self.next_standard_normal();
        let z_indep = self.next_standard_normal();
        let z2 = rho * z1 + (1.0 - rho * rho).max(0.0).sqrt() * z_indep;
        Ok((z1, z2))
    }

    /// Draw a uniform integer index in `0..upper` using unbiased rejection reduction.
    pub fn next_usize(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(HotellingError::invalid_param("upper", "must be > 0"));
        }
        let bound = upper as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Ok((r % bound) as usize);
            }
        }
    }

    /// Draw a Gamma($\alpha$, $\text{scale}$) variate via the Marsaglia-Tsang (2000)
    /// squeeze-rejection algorithm ($\alpha > 0$, $\text{scale} > 0$).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        HotellingError::check_positive("shape", shape)?;
        HotellingError::check_positive("scale", scale)?;
        if shape < 1.0 {
            // Boost via Gamma(shape + 1) * U^(1/shape)
            let g1 = self.next_gamma(shape + 1.0, 1.0)?;
            let mut u = self.next_f64();
            while u <= 0.0 {
                u = self.next_f64();
            }
            return Ok(scale * g1 * u.powf(1.0 / shape));
        }

        let d = shape - (1.0 / 3.0);
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let mut u = self.next_f64();
            while u <= 0.0 {
                u = self.next_f64();
            }
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(scale * d * v);
            }
        }
    }

    /// Draw a Beta($\alpha$, $\beta$) variate via ratio of independent Gammas.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let sum = x + y;
        if sum <= 0.0 {
            return Err(HotellingError::DomainError {
                message: String::from("beta sampler encountered zero gamma sum"),
            });
        }
        Ok(x / sum)
    }

    /// Draw a Dirichlet($\alpha_1, \dots, \alpha_k$) probability vector.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(HotellingError::invalid_param("alphas", "must be non-empty"));
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            sum += g;
            draws.push(g);
        }
        if sum <= 0.0 {
            return Err(HotellingError::DomainError {
                message: String::from("dirichlet sampler encountered zero gamma sum"),
            });
        }
        for d in &mut draws {
            *d /= sum;
        }
        Ok(draws)
    }

    /// Draw a Student-$t(\nu)$ variate ($\nu > 0$).
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        HotellingError::check_positive("df", df)?;
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Perform an unbiased in-place Fisher-Yates permutation of `slice`.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) -> Result<()> {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1)?;
            slice.swap(i, j);
        }
        Ok(())
    }
}
