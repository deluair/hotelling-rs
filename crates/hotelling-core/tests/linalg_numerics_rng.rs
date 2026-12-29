//! Comprehensive tests for `linalg`, `numerics`, `rng`, and `io` modules.

use std::path::Path;

use hotelling_core::io::{
    list_pinksheet_commodities, load_pinksheet_csv, load_pinksheet_series,
    load_pinksheet_series_auto, parse_csv_line, CsvTable, JsonValue,
};
use hotelling_core::linalg::{
    bfgs_minimize, cholesky_lower, finite_diff_jacobian, invert_matrix, jacobi_eigen_symmetric,
    nelder_mead_minimize, newton_system, qr_xtx_inv, rk45_integrate_to, rk4_integrate,
    solve_banded_lu, solve_brennan_schwartz, solve_cholesky, solve_lp_revised_simplex, solve_lu,
    solve_qr_ols, solve_tridiagonal, solve_tridiagonal_psor, BrennanSchwartzFactor, CsrMatrix,
    ExerciseRegionSide, Matrix, NewtonConfig, OptimizerConfig, PsorConfig, TridiagonalMatrix,
};
use hotelling_core::numerics::{
    bivariate_norm_cdf, brent_maximize, brent_root, chi2_cdf, chi2_inv_cdf, f_cdf, f_inv_cdf,
    ln_gamma, log_sum_exp, norm_cdf, norm_inv_cdf, reg_incomplete_beta, reg_incomplete_gamma_lower,
    student_t_cdf, student_t_inv_cdf, ChebyshevBasis, ChebyshevNodeKind, NeumaierSum, PchipSpline,
    QuadratureRule, WelfordStats,
};
use hotelling_core::rng::Xoshiro256StarStar;

#[test]
fn linalg_lu_invert_cholesky_qr_exact_precision() {
    // Symmetric positive definite 4x4 matrix
    let a = Matrix::from_vec(
        4,
        4,
        vec![
            10.0, 2.0, -1.0, 0.5, 2.0, 8.0, 1.5, -1.0, -1.0, 1.5, 9.0, 2.0, 0.5, -1.0, 2.0, 7.0,
        ],
    )
    .expect("valid 4x4");
    let x_true = vec![1.25, -0.75, 2.5, -1.5];
    let b = a.matvec(&x_true).expect("matvec");

    let x_lu = solve_lu(&a, &b).expect("solve_lu");
    let x_chol = solve_cholesky(&a, &b).expect("solve_cholesky");
    for i in 0..4 {
        assert!((x_lu[i] - x_true[i]).abs() < 1e-13);
        assert!((x_chol[i] - x_true[i]).abs() < 1e-13);
    }

    let l = cholesky_lower(&a).expect("cholesky");
    let llt = l.matmul(&l.transpose()).expect("L L^T");
    for i in 0..4 {
        for j in 0..4 {
            assert!((llt.get(i, j).unwrap() - a.get(i, j).unwrap()).abs() < 1e-13);
        }
    }

    let a_inv = invert_matrix(&a).expect("invert");
    let prod = a.matmul(&a_inv).expect("A A^-1");
    for i in 0..4 {
        for j in 0..4 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((prod.get(i, j).unwrap() - expected).abs() < 1e-13);
        }
    }

    // Overdetermined Householder QR least squares & (X^T X)^{-1}
    let m = 50usize;
    let p = 3usize;
    let mut x_data = Vec::with_capacity(m * p);
    let mut y = Vec::with_capacity(m);
    let beta_true = [2.5, -1.25, 0.75];
    for i in 0..m {
        let t = (i as f64) / (m as f64);
        let r0 = 1.0;
        let r1 = t;
        let r2 = t * t;
        x_data.extend_from_slice(&[r0, r1, r2]);
        y.push(beta_true[0] * r0 + beta_true[1] * r1 + beta_true[2] * r2);
    }
    let x_mat = Matrix::from_vec(m, p, x_data).expect("design");
    let beta_hat = solve_qr_ols(&x_mat, &y, 0.0).expect("qr ols");
    for j in 0..p {
        assert!((beta_hat[j] - beta_true[j]).abs() < 1e-12);
    }

    let xtx = x_mat.transpose().matmul(&x_mat).expect("X^T X");
    let xtx_inv_qr = qr_xtx_inv(&x_mat).expect("qr_xtx_inv");
    let id = xtx.matmul(&xtx_inv_qr).expect("id");
    for i in 0..p {
        for j in 0..p {
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((id.get(i, j).unwrap() - exp).abs() < 1e-12);
        }
    }
}

#[test]
fn linalg_banded_tridiagonal_lcp_and_csr() {
    // Compare solve_banded_lu (kl=3, ku=2) against dense solve_lu on a 25x25 system
    let n = 25usize;
    let kl = 3usize;
    let ku = 2usize;
    let stride = kl + ku + 1;
    let mut dense = Matrix::zeros(n, n);
    let mut band = vec![0.0_f64; n * stride];
    let mut rng = Xoshiro256StarStar::from_seed(12345);
    let mut x_true = vec![0.0; n];
    for i in 0..n {
        x_true[i] = rng.next_standard_normal();
        for j in i.saturating_sub(kl)..=(i + ku).min(n - 1) {
            let val = if i == j {
                5.0 + rng.next_f64()
            } else {
                rng.next_standard_normal() * 0.5
            };
            dense.set(i, j, val).unwrap();
            band[i * stride + (j + kl - i)] = val;
        }
    }
    let rhs = dense.matvec(&x_true).unwrap();
    let x_banded = solve_banded_lu(n, kl, ku, &band, &rhs).expect("banded lu");
    let x_dense = solve_lu(&dense, &rhs).expect("dense lu");
    for i in 0..n {
        assert!((x_banded[i] - x_true[i]).abs() < 1e-12);
        assert!((x_banded[i] - x_dense[i]).abs() < 1e-12);
    }

    // Tridiagonal Thomas + CSR matvec parity
    let tri = TridiagonalMatrix::new(
        vec![0.0, -1.0, -1.0, -1.0, -1.0],
        vec![4.0, 4.0, 4.0, 4.0, 4.0],
        vec![-1.0, -1.0, -1.0, -1.0, 0.0],
    )
    .expect("tri");
    let b_tri = vec![1.0, 2.0, 3.0, 2.0, 1.0];
    let x_tri = solve_tridiagonal(&tri, &b_tri).expect("thomas");
    let check_b = tri.matvec(&x_tri).expect("tri matvec");
    for i in 0..5 {
        assert!((check_b[i] - b_tri[i]).abs() < 1e-14);
    }

    // Brennan-Schwartz vs PSOR exact LCP parity on both UpperTail and LowerTail
    let payoff_up = vec![0.0, 0.0, 0.2, 1.5, 4.0];
    let v_bs_up =
        solve_brennan_schwartz(&tri, &b_tri, &payoff_up, ExerciseRegionSide::UpperTail).unwrap();
    let mut v_psor_up = payoff_up.clone();
    let _ = solve_tridiagonal_psor(
        &tri,
        &b_tri,
        &payoff_up,
        &mut v_psor_up,
        &PsorConfig::default(),
    )
    .unwrap();
    for i in 0..5 {
        assert!((v_bs_up[i] - v_psor_up[i]).abs() < 1e-11);
    }

    let payoff_lo = vec![4.0, 1.5, 0.2, 0.0, 0.0];
    let v_bs_lo =
        solve_brennan_schwartz(&tri, &b_tri, &payoff_lo, ExerciseRegionSide::LowerTail).unwrap();
    let mut v_psor_lo = payoff_lo.clone();
    let _ = solve_tridiagonal_psor(
        &tri,
        &b_tri,
        &payoff_lo,
        &mut v_psor_lo,
        &PsorConfig::default(),
    )
    .unwrap();
    for i in 0..5 {
        assert!((v_bs_lo[i] - v_psor_lo[i]).abs() < 1e-11);
    }

    // CSR vs dense matvec
    let csr = CsrMatrix::from_dense(&dense, 0.0).expect("csr");
    let y_csr = csr.matvec(&x_true).expect("csr matvec");
    for i in 0..n {
        assert!((y_csr[i] - rhs[i]).abs() < 1e-13);
    }
}

#[test]
fn linalg_eigen_lp_optimizers_and_ode() {
    // Symmetric Jacobi eigendecomposition
    let sym = Matrix::from_vec(3, 3, vec![4.0, 1.0, -2.0, 1.0, 3.0, 0.5, -2.0, 0.5, 5.0]).unwrap();
    let eig = jacobi_eigen_symmetric(&sym, 1e-14, 100).expect("jacobi");
    let q = &eig.eigenvectors;
    let qtq = q.transpose().matmul(q).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((qtq.get(i, j).unwrap() - exp).abs() < 1e-13);
        }
    }
    let mut lam = Matrix::zeros(3, 3);
    for (i, &ev) in eig.eigenvalues.iter().enumerate().take(3) {
        lam.set(i, i, ev).unwrap();
    }
    let recon = q.matmul(&lam).unwrap().matmul(&q.transpose()).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert!((recon.get(i, j).unwrap() - sym.get(i, j).unwrap()).abs() < 1e-13);
        }
    }

    // Revised Simplex LP: max 3x1 + 5x2 s.t. x1 <= 4, 2x2 <= 12, 3x1 + 2x2 <= 18
    // Exact optimum: x = (2, 6), obj = 36, duals = (0, 1.5, 1.0)
    let c = vec![3.0, 5.0];
    let a_ub = Matrix::from_vec(3, 2, vec![1.0, 0.0, 0.0, 2.0, 3.0, 2.0]).unwrap();
    let b_ub = vec![4.0, 12.0, 18.0];
    let lp = solve_lp_revised_simplex(&c, &a_ub, &b_ub, 100).expect("lp");
    assert!((lp.x[0] - 2.0).abs() < 1e-12);
    assert!((lp.x[1] - 6.0).abs() < 1e-12);
    assert!((lp.objective - 36.0).abs() < 1e-12);
    assert!((lp.dual_shadow_prices[0] - 0.0).abs() < 1e-12);
    assert!((lp.dual_shadow_prices[1] - 1.5).abs() < 1e-12);
    assert!((lp.dual_shadow_prices[2] - 1.0).abs() < 1e-12);

    // Newton system: x^2 + y^2 = 5, x - y = 1 => (2, 1)
    let f_sys = |v: &[f64]| Ok(vec![v[0] * v[0] + v[1] * v[1] - 5.0, v[0] - v[1] - 1.0]);
    let nr = newton_system(
        &[3.0, 0.5],
        f_sys,
        |v| finite_diff_jacobian(v, 1e-7, &f_sys),
        &NewtonConfig::default(),
    )
    .expect("newton");
    assert!((nr.x[0] - 2.0).abs() < 1e-12);
    assert!((nr.x[1] - 1.0).abs() < 1e-12);

    // BFGS and Nelder-Mead on Rosenbrock (minimum at (1, 1), f = 0)
    let rosen = |v: &[f64]| {
        let a = 1.0 - v[0];
        let b = v[1] - v[0] * v[0];
        Ok(a * a + 100.0 * b * b)
    };
    let bfgs = bfgs_minimize(&[-1.2, 1.0], rosen, &OptimizerConfig::default()).expect("bfgs");
    assert!((bfgs.x[0] - 1.0).abs() < 1e-6);
    assert!((bfgs.x[1] - 1.0).abs() < 1e-6);
    let nm = nelder_mead_minimize(
        &[-0.5, 0.5],
        &[0.2, 0.2],
        rosen,
        &OptimizerConfig {
            tol: 1e-10,
            max_iter: 2_000,
            grad_eps: 1e-6,
        },
    )
    .expect("nelder_mead");
    assert!((nm.x[0] - 1.0).abs() < 1e-4);
    assert!((nm.x[1] - 1.0).abs() < 1e-4);

    // RK4 and RK45 on harmonic oscillator y'' = -y, y(0) = 1, y'(0) = 0 => y(t) = cos(t)
    // Exact RK4 global phase error over [0, 2*pi] is (2*pi/120)*h^4 (~1.306e-9 at N=500, ~8.16e-11 at N=1000).
    let rhs = |_t: f64, y: &[f64]| Ok(vec![y[1], -y[0]]);
    let t_end = 2.0 * std::f64::consts::PI;
    let (_, rk4_500) = rk4_integrate(0.0, t_end, &[1.0, 0.0], 500, rhs).expect("rk4 500");
    let (_, rk4_1000) = rk4_integrate(0.0, t_end, &[1.0, 0.0], 1_000, rhs).expect("rk4 1000");
    let last_500 = rk4_500.last().unwrap();
    let last_1000 = rk4_1000.last().unwrap();
    assert!((last_1000[0] - 1.0).abs() < 1e-10);
    assert!(last_1000[1].abs() < 1e-10);
    let phase_ratio = last_500[1].abs() / last_1000[1].abs();
    assert!(
        (phase_ratio - 16.0).abs() < 0.2,
        "expected O(h^4) ratio ~16, got {phase_ratio}"
    );

    let y_rk45 =
        rk45_integrate_to(0.0, t_end, &[1.0, 0.0], 1e-12, 1e-14, 5_000, rhs).expect("rk45");
    assert!((y_rk45[0] - 1.0).abs() < 1e-10);
    assert!(y_rk45[1].abs() < 1e-10);
}

#[test]
fn numerics_distributions_special_chebyshev_and_quadrature() {
    // Neumaier cancellation safety
    let mut ns = NeumaierSum::new();
    ns.add(1.0);
    ns.add(1e16);
    ns.add(1.0);
    ns.add(-1e16);
    assert!((ns.total() - 2.0).abs() < 1e-15);

    // Welford exact DOF
    let mut ws = WelfordStats::new();
    for &x in &[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
        ws.push(x);
    }
    assert!((ws.mean().unwrap() - 5.0).abs() < 1e-15);
    assert!((ws.mle_variance().unwrap() - 4.0).abs() < 1e-15);
    assert!((ws.sample_variance().unwrap() - (32.0 / 7.0)).abs() < 1e-14);

    // Log-sum-exp overflow safety
    let lse = log_sum_exp(&[1000.0, 1000.0]).unwrap();
    assert!((lse - (1000.0 + 2.0_f64.ln())).abs() < 1e-12);

    // Normal CDF & inverse CDF round-trip
    for &p in &[1e-8, 0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999, 1.0 - 1e-8] {
        let z = norm_inv_cdf(p).unwrap();
        let p_back = norm_cdf(z).unwrap();
        assert!((p_back - p).abs() < 1e-13, "p={p}, z={z}, p_back={p_back}");
    }

    // Gamma, incomplete gamma, incomplete beta
    assert!((ln_gamma(5.0).unwrap().exp() - 24.0).abs() < 1e-12);
    assert!(
        (reg_incomplete_gamma_lower(1.0, 2.0).unwrap() - (1.0 - (-2.0_f64).exp())).abs() < 1e-14
    );
    assert!((reg_incomplete_beta(0.5, 2.0, 2.0).unwrap() - 0.5).abs() < 1e-14);

    // Chi2, Student-t, F round-trips
    for &df in &[1.0, 2.0, 5.0, 25.0] {
        for &p in &[0.01, 0.25, 0.5, 0.95, 0.99] {
            let x = chi2_inv_cdf(p, df).unwrap();
            assert!((chi2_cdf(x, df).unwrap() - p).abs() < 1e-12);

            let t = student_t_inv_cdf(p, df).unwrap();
            assert!((student_t_cdf(t, df).unwrap() - p).abs() < 1e-12);
        }
    }
    for &p in &[0.05, 0.5, 0.95, 0.99] {
        let fv = f_inv_cdf(p, 4.0, 20.0).unwrap();
        assert!((f_cdf(fv, 4.0, 20.0).unwrap() - p).abs() < 1e-12);
    }

    // Bivariate normal CDF exact identities across moderate and extreme correlations
    for &rho in &[-0.99_f64, -0.95, -0.6, 0.0, 0.6, 0.95, 0.99] {
        let exact_00 = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
        let got_00 = bivariate_norm_cdf(0.0, 0.0, rho).unwrap();
        assert!(
            (got_00 - exact_00).abs() < 1e-12,
            "rho={rho}: got={got_00}, exact={exact_00}"
        );

        // Marginal identity: Phi2(x, y; rho) + Phi2(x, -y; -rho) = Phi(x)
        let x = 0.7;
        let y = -0.4;
        let lhs = bivariate_norm_cdf(x, y, rho).unwrap() + bivariate_norm_cdf(x, -y, -rho).unwrap();
        let rhs = norm_cdf(x).unwrap();
        assert!((lhs - rhs).abs() < 1e-12, "rho={rho}: lhs={lhs}, rhs={rhs}");
    }

    // Chebyshev Lobatto & Gauss interpolation + differentiation on sin(x)
    for &kind in &[ChebyshevNodeKind::Lobatto, ChebyshevNodeKind::Gauss] {
        let basis = ChebyshevBasis::new(0.0, 2.0, 20, kind).unwrap();
        let vals: Vec<f64> = basis.x_nodes.iter().map(|&x| x.sin()).collect();
        let coeffs = basis.fit_coefficients(&vals).unwrap();
        let dmat = basis.diff_matrix().unwrap();
        let dvals = dmat.matvec(&vals).unwrap();
        for (i, &x) in basis.x_nodes.iter().enumerate() {
            assert!((basis.eval(&coeffs, x).unwrap() - x.sin()).abs() < 1e-13);
            assert!((basis.eval_deriv(&coeffs, x).unwrap() - x.cos()).abs() < 1e-11);
            assert!((dvals[i] - x.cos()).abs() < 1e-11);
        }
    }

    // Gauss-Legendre 8-point integrates degree-15 polynomial exactly
    let quad = QuadratureRule::gauss_legendre(8).unwrap();
    let int_val = quad.integrate_on(0.0, 1.0, |x| x.powi(15)).unwrap();
    assert!((int_val - 1.0 / 16.0).abs() < 1e-14);

    // Brent root & maximize + PCHIP monotonicity
    let root = brent_root(0.0, 3.0, 1e-14, 100, |x| x * x - 2.0).unwrap();
    assert!((root - 2.0_f64.sqrt()).abs() < 1e-13);
    let (xm, fm) =
        brent_maximize(0.0, 4.0, 1e-12, 100, |x| -(x - 1.37) * (x - 1.37) + 5.0).unwrap();
    assert!((xm - 1.37).abs() < 1e-10);
    assert!((fm - 5.0).abs() < 1e-12);

    let pchip = PchipSpline::new(vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 1.5, 4.0]).unwrap();
    let mut prev = pchip.eval(0.0);
    for k in 1..=60 {
        let cur = pchip.eval(3.0 * (k as f64) / 60.0);
        assert!(cur >= prev - 1e-15);
        prev = cur;
    }
}

#[test]
fn rng_samplers_and_determinism() {
    let mut r1 = Xoshiro256StarStar::from_seed(2026);
    let mut r2 = Xoshiro256StarStar::from_seed(2026);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }

    // Jump substream independence
    let mut r_jump = Xoshiro256StarStar::from_seed(2026);
    r_jump.jump();
    assert_ne!(
        r_jump.next_u64(),
        Xoshiro256StarStar::from_seed(2026).next_u64()
    );

    // Moments of Normal, Gamma (shape < 1 and > 1), Beta, Dirichlet, Student-t
    let mut rng = Xoshiro256StarStar::from_seed(77);
    let n = 40_000usize;
    let mut s_norm = WelfordStats::new();
    let mut s_gam_lo = WelfordStats::new();
    let mut s_gam_hi = WelfordStats::new();
    let mut s_beta = WelfordStats::new();
    let mut s_t = WelfordStats::new();
    let mut corr_sum = 0.0_f64;

    for _ in 0..n {
        let (z1, z2) = rng.next_bivariate_normal(0.6).unwrap();
        s_norm.push(z1);
        corr_sum += z1 * z2;
        s_gam_lo.push(rng.next_gamma(0.5, 2.0).unwrap()); // mean = 1.0, var = 2.0
        s_gam_hi.push(rng.next_gamma(3.5, 1.5).unwrap()); // mean = 5.25
        s_beta.push(rng.next_beta(2.0, 5.0).unwrap()); // mean = 2/7
        s_t.push(rng.next_student_t(8.0).unwrap()); // mean = 0, var = 8/6
    }

    assert!(s_norm.mean().unwrap().abs() < 0.02);
    assert!((s_norm.sample_variance().unwrap() - 1.0).abs() < 0.03);
    assert!((corr_sum / (n as f64) - 0.6).abs() < 0.02);
    assert!((s_gam_lo.mean().unwrap() - 1.0).abs() < 0.03);
    assert!((s_gam_hi.mean().unwrap() - 5.25).abs() < 0.06);
    assert!((s_beta.mean().unwrap() - (2.0 / 7.0)).abs() < 0.01);
    assert!(s_t.mean().unwrap().abs() < 0.03);
    assert!((s_t.sample_variance().unwrap() - (8.0 / 6.0)).abs() < 0.06);

    let dir = rng.next_dirichlet(&[1.0, 2.0, 3.0]).unwrap();
    assert!((dir.iter().sum::<f64>() - 1.0).abs() < 1e-14);
}

#[test]
fn io_csv_pinksheet_and_json() {
    // RFC-4180 quoted fields with embedded comma and escaped quotes
    let fields =
        parse_csv_line(r#"monthly,price_nominal,1960-01-01,"Crude oil, ""Brent""",$/bbl,2.9"#)
            .expect("rfc4180");
    assert_eq!(fields.len(), 6);
    assert_eq!(fields[3], r#"Crude oil, "Brent""#);

    // Real World Bank Pink Sheet fixture
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wb_pinksheet_exhaustible_slice.csv");
    let rows = load_pinksheet_csv(&fixture).expect("load_pinksheet_csv");
    assert_eq!(rows.len(), 3_755);

    let list = list_pinksheet_commodities(&fixture).expect("list");
    assert_eq!(list.len(), 5);

    let tin = load_pinksheet_series(&fixture, "Tin").expect("tin");
    assert_eq!(tin.len(), 799);
    assert_eq!(tin.unit, "$/mt");
    assert!((tin.dt_years - 1.0 / 12.0).abs() < 1e-15);

    let table = CsvTable::from_path(&fixture).expect("csv table");
    assert_eq!(table.rows.len(), 3_755);
    let vals = table.f64_column("value").expect("f64 col");
    assert_eq!(vals.len(), 3_755);

    // JSON serializer
    let j = JsonValue::Object(vec![
        (
            String::from("name"),
            JsonValue::String(String::from("a\"b\nc")),
        ),
        (String::from("ok"), JsonValue::Bool(true)),
        (String::from("val"), JsonValue::Number(1.5)),
        (String::from("nan"), JsonValue::Number(f64::NAN)),
        (
            String::from("arr"),
            JsonValue::Array(vec![JsonValue::Null, JsonValue::Number(0.0)]),
        ),
    ]);
    let compact = j.to_compact_string().expect("compact");
    assert_eq!(
        compact,
        r#"{"name":"a\"b\nc","ok":true,"val":1.5,"nan":null,"arr":[null,0]}"#
    );
    let pretty = j.to_pretty_string(2).expect("pretty");
    assert!(pretty.contains("\n  \"name\": "));
}

#[test]
fn tiled_kernels_factor_uniform_pchip_and_auto_loader() {
    // Non-multiple-of-4 tiled matmul (> KC=64, NC=64) vs naive triple loop
    let (m, k_dim, n) = (67usize, 69usize, 65usize);
    let mut rng = Xoshiro256StarStar::from_seed(999);
    let a_data: Vec<f64> = (0..m * k_dim).map(|_| rng.next_standard_normal()).collect();
    let b_data: Vec<f64> = (0..k_dim * n).map(|_| rng.next_standard_normal()).collect();
    let a = Matrix::from_vec(m, k_dim, a_data.clone()).unwrap();
    let b = Matrix::from_vec(k_dim, n, b_data.clone()).unwrap();
    let c = a.matmul(&b).unwrap();
    for i in 0..m {
        for j in 0..n {
            let mut ref_sum = 0.0_f64;
            for k in 0..k_dim {
                ref_sum += a_data[i * k_dim + k] * b_data[k * n + j];
            }
            assert!((c.get(i, j).unwrap() - ref_sum).abs() < 1e-12);
        }
    }

    // Tiled transpose (>= 1024 elems)
    let t_mat = a.transpose();
    assert_eq!(t_mat.rows(), k_dim);
    assert_eq!(t_mat.cols(), m);
    for i in 0..m {
        for j in 0..k_dim {
            assert_eq!(t_mat.get(j, i).unwrap(), a.get(i, j).unwrap());
        }
    }

    // Pre-factored BrennanSchwartzFactor matches direct solve on both sides
    let sz = 12usize;
    let tri = TridiagonalMatrix::new(
        (0..sz).map(|i| if i == 0 { 0.0 } else { -1.2 }).collect(),
        vec![4.5; sz],
        (0..sz)
            .map(|i| if i + 1 == sz { 0.0 } else { -0.8 })
            .collect(),
    )
    .unwrap();
    let rhs: Vec<f64> = (0..sz).map(|i| (i as f64) * 0.7 - 2.0).collect();
    let pay_up: Vec<f64> = (0..sz)
        .map(|i| if i > 7 { (i - 7) as f64 } else { 0.0 })
        .collect();
    let pay_lo: Vec<f64> = (0..sz)
        .map(|i| if i < 4 { (4 - i) as f64 } else { 0.0 })
        .collect();
    let mut fac_up = BrennanSchwartzFactor::new(&tri, ExerciseRegionSide::UpperTail).unwrap();
    let mut fac_lo = BrennanSchwartzFactor::new(&tri, ExerciseRegionSide::LowerTail).unwrap();
    let mut out_up = vec![0.0; sz];
    let mut out_lo = vec![0.0; sz];
    fac_up.solve_into(&rhs, &pay_up, &mut out_up).unwrap();
    fac_lo.solve_into(&rhs, &pay_lo, &mut out_lo).unwrap();
    let ref_up =
        solve_brennan_schwartz(&tri, &rhs, &pay_up, ExerciseRegionSide::UpperTail).unwrap();
    let ref_lo =
        solve_brennan_schwartz(&tri, &rhs, &pay_lo, ExerciseRegionSide::LowerTail).unwrap();
    for i in 0..sz {
        assert!((out_up[i] - ref_up[i]).abs() < 1e-13);
        assert!((out_lo[i] - ref_lo[i]).abs() < 1e-13);
    }

    // Uniform PchipSpline matches non-uniform binary-search path to machine precision
    let xs: Vec<f64> = (0..51).map(|i| (i as f64) * 0.2).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
    let sp = PchipSpline::new(xs.clone(), ys.clone()).unwrap();
    let mut xs_nu = xs.clone();
    xs_nu[25] += 1e-9; // disables uniform fast path while shifting node by 1e-9
    let sp_nu = PchipSpline::new(xs_nu, ys).unwrap();
    for k in 0..=100 {
        let xq = (k as f64) * 0.1;
        assert!((sp.eval(xq) - sp_nu.eval(xq)).abs() < 1e-8);
    }
    for (i, &x) in xs.iter().enumerate() {
        assert!((sp.eval(x) - x.sin()).abs() < 1e-14, "node {i}");
    }

    // Single-pass auto loader defaults to Tin on multi-commodity Pink Sheet CSV
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wb_pinksheet_exhaustible_slice.csv");
    let tin_auto = load_pinksheet_series_auto(&fixture, None).unwrap();
    assert_eq!(tin_auto.commodity, "Tin");
    assert_eq!(tin_auto.len(), 799);
}
