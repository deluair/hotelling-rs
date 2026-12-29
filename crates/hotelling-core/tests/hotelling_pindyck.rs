//! Parity and verification tests for Hotelling (1931) and Pindyck (1978).

use hotelling_core::hotelling::{
    solve_hotelling_analytical, solve_hotelling_bvp, solve_hotelling_chebyshev,
    solve_hotelling_vfi, DemandSpec, ExtractionCostSpec, HotellingChebyshevConfig, HotellingParams,
    HotellingVfiConfig, MarketStructure,
};
use hotelling_core::numerics::QuadratureRule;
use hotelling_core::pindyck::{
    solve_pindyck_bvp, solve_pindyck_chebyshev, PindyckBvpConfig, PindyckChebyshevConfig,
    PindyckParams,
};

#[test]
fn hotelling_analytical_bvp_chebyshev_1e9_parity() {
    let comp = HotellingParams {
        s0: 100.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: None,
        },
        cost: ExtractionCostSpec::Constant { c0: 20.0 },
        market: MarketStructure::Competitive,
    };
    let mon = HotellingParams {
        market: MarketStructure::Monopoly,
        ..comp
    };

    let ana_c = solve_hotelling_analytical(&comp, 101).expect("ana comp");
    let ana_m = solve_hotelling_analytical(&mon, 101).expect("ana mon");
    assert!(ana_m.exhaustion_time > ana_c.exhaustion_time);
    assert!(ana_m.prices[0] > ana_c.prices[0]);

    // Verify exact closed-form PV against 32-point Gauss-Legendre integration
    let quad = QuadratureRule::gauss_legendre(32).unwrap();
    let delta = 100.0;
    let pv_num_c = quad
        .integrate_on(0.0, ana_c.exhaustion_time, |t| {
            let q = (delta / 2.0) * (1.0 - (-0.05 * (ana_c.exhaustion_time - t)).exp());
            (-0.05 * t).exp() * (120.0 * q - q * q - 20.0 * q)
        })
        .unwrap();
    assert!((ana_c.present_value - pv_num_c).abs() / pv_num_c < 1e-12);

    // BVP shooting parity <= 1e-9 against analytical
    let bvp_c = solve_hotelling_bvp(&comp, 500, 1e-12).expect("bvp comp");
    assert!((bvp_c.exhaustion_time - ana_c.exhaustion_time).abs() / ana_c.exhaustion_time < 1e-9);
    assert!(
        (bvp_c.scarcity_rents[0] - ana_c.scarcity_rents[0]).abs() / ana_c.scarcity_rents[0] < 1e-9
    );
    assert!((bvp_c.present_value - ana_c.present_value).abs() / ana_c.present_value < 1e-9);

    // Chebyshev HJB collocation parity <= 1e-9 on scarcity rent and value function
    let cheb_hjb = solve_hotelling_chebyshev(
        &comp,
        &HotellingChebyshevConfig {
            n_nodes: 48,
            s_min: 1.0,
            s_max: 100.0,
            dt: 0.25,
            continuous_hjb: true,
            tol: 1e-12,
            max_iter: 80,
        },
    )
    .expect("cheb hjb");
    let v_cheb = cheb_hjb.basis.eval(&cheb_hjb.coefficients, 100.0).unwrap();
    let lam_cheb = cheb_hjb
        .basis
        .eval_deriv(&cheb_hjb.coefficients, 100.0)
        .unwrap();
    assert!((v_cheb - ana_c.present_value).abs() / ana_c.present_value < 1e-9);
    assert!((lam_cheb - ana_c.scarcity_rents[0]).abs() / ana_c.scarcity_rents[0] < 1e-9);

    // Discrete-time Chebyshev Bellman collocation converges cleanly
    let cheb_bell = solve_hotelling_chebyshev(
        &comp,
        &HotellingChebyshevConfig {
            n_nodes: 24,
            s_min: 0.0,
            s_max: 100.0,
            dt: 0.25,
            continuous_hjb: false,
            tol: 1e-9,
            max_iter: 60,
        },
    )
    .expect("cheb bellman");
    assert!(cheb_bell.max_residual < 1e-9);
}

#[test]
fn hotelling_backstop_isoelastic_stock_cost_and_vfi() {
    // Linear demand with binding backstop: verify analytical PV by numerical quadrature
    let comp_bs = HotellingParams {
        s0: 100.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: Some(80.0),
        },
        cost: ExtractionCostSpec::Constant { c0: 20.0 },
        market: MarketStructure::Competitive,
    };
    let ana_bs = solve_hotelling_analytical(&comp_bs, 101).expect("comp backstop");
    assert!((*ana_bs.prices.last().unwrap() - 80.0).abs() < 1e-12);
    let quad = QuadratureRule::gauss_legendre(32).unwrap();
    let pv_check = quad
        .integrate_on(0.0, ana_bs.exhaustion_time, |t| {
            let lam = 60.0 * (-0.05 * (ana_bs.exhaustion_time - t)).exp();
            let q = (100.0 - lam) / 2.0;
            let u = comp_bs.demand.gross_flow(MarketStructure::Competitive, q);
            (-0.05 * t).exp() * (u - 20.0 * q)
        })
        .unwrap();
    assert!((ana_bs.present_value - pv_check).abs() / pv_check < 1e-12);

    // Monopoly with backstop
    let mon_bs = HotellingParams {
        market: MarketStructure::Monopoly,
        ..comp_bs
    };
    let ana_mon_bs = solve_hotelling_analytical(&mon_bs, 101).expect("mon backstop");
    assert!((*ana_mon_bs.prices.last().unwrap() - 80.0).abs() < 1e-12);
    assert!(ana_mon_bs.exhaustion_time > ana_bs.exhaustion_time);

    // Isoelastic demand: Stiglitz (1976) exact neutrality q_mon(t) == q_comp(t)
    let iso_c = HotellingParams {
        s0: 100.0,
        r: 0.05,
        demand: DemandSpec::Isoelastic {
            scale: 50.0,
            elasticity: 2.0,
            backstop: None,
        },
        cost: ExtractionCostSpec::Constant { c0: 0.0 },
        market: MarketStructure::Competitive,
    };
    let iso_m = HotellingParams {
        market: MarketStructure::Monopoly,
        ..iso_c
    };
    let tr_ic = solve_hotelling_analytical(&iso_c, 51).expect("iso comp");
    let tr_im = solve_hotelling_analytical(&iso_m, 51).expect("iso mon");
    for k in 0..51 {
        assert!((tr_ic.extractions[k] - tr_im.extractions[k]).abs() < 1e-13);
        assert!((tr_ic.prices[k] - tr_im.prices[k]).abs() < 1e-13);
    }

    // Stock-dependent extraction costs -> economic exhaustion S(T*) = S_econ > 0, lambda(T*) = 0
    let stock_dep = HotellingParams {
        s0: 100.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: None,
        },
        cost: ExtractionCostSpec::StockInversePower {
            c0: 10.0,
            c_s: 1500.0,
            alpha: 1.0,
            eps_s: 0.0,
        },
        market: MarketStructure::Competitive,
    };
    let s_econ_exact = 1500.0 / (120.0 - 10.0); // 13.63636...
    let bvp_sd = solve_hotelling_bvp(&stock_dep, 400, 1e-11).expect("stock dep bvp");
    assert!((bvp_sd.terminal_stock - s_econ_exact).abs() < 1e-3);
    assert!(bvp_sd.scarcity_rents.last().copied().unwrap() < 1e-3);
    // Scarcity rent grows strictly slower than r when C_S < 0 (and declines near exhaustion)
    assert!(bvp_sd.scarcity_rents[0] > *bvp_sd.scarcity_rents.last().unwrap());

    // 100-period finite-horizon VFI & infinite-horizon VFI with Howard acceleration
    let base = HotellingParams {
        s0: 100.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 120.0,
            b: 2.0,
            backstop: None,
        },
        cost: ExtractionCostSpec::Constant { c0: 20.0 },
        market: MarketStructure::Competitive,
    };
    let ana = solve_hotelling_analytical(&base, 51).unwrap();
    let vfi_100 = solve_hotelling_vfi(
        &base,
        &HotellingVfiConfig {
            horizon_periods: 100,
            dt: 0.15,
            n_stock_grid: 201,
            infinite_horizon: false,
            ..HotellingVfiConfig::default()
        },
    )
    .expect("100p vfi");
    assert!(
        (vfi_100.trajectory.present_value - ana.present_value).abs() / ana.present_value < 0.01
    );

    let vfi_inf = solve_hotelling_vfi(
        &base,
        &HotellingVfiConfig {
            horizon_periods: 100,
            dt: 0.25,
            n_stock_grid: 101,
            infinite_horizon: true,
            tol: 1e-8,
            max_iter: 1_000,
            howard_steps: 10,
        },
    )
    .expect("inf vfi");
    assert!(vfi_inf.bellman_residual < 1e-7);
}

#[test]
fn pindyck_bvp_u_shaped_prices_and_2d_chebyshev() {
    let params = PindyckParams {
        r0: 8.0,
        x0: 0.0,
        r: 0.05,
        demand: DemandSpec::Linear {
            a: 100.0,
            b: 2.0,
            backstop: None,
        },
        market: MarketStructure::Competitive,
        c0: 5.0,
        c_r: 120.0,
        alpha_r: 1.0,
        eps_r: 0.5,
        discovery_scale: 3.5,
        discovery_gamma: 0.6,
        discovery_eta: 0.035,
        explore_cost_linear: 8.0,
        explore_cost_quad: 0.5,
    };

    let traj = solve_pindyck_bvp(
        &params,
        &PindyckBvpConfig {
            horizon: 50.0,
            n_steps: 500,
            tol: 1e-10,
            max_iter: 100,
        },
    )
    .expect("pindyck bvp T=50");

    assert!(traj.bvp_residual_norm < 1e-10);
    assert!(
        traj.is_u_shaped_price,
        "expected classic Pindyck U-shaped price path"
    );
    assert!(traj.price_min_time > 0.5 && traj.price_min_time < 5.0);
    assert!((traj.reserves[0] - params.r0).abs() < 1e-12);
    assert!(traj.lambda_reserves.last().copied().unwrap().abs() < 1e-10);
    assert!(traj.lambda_discoveries.last().copied().unwrap().abs() < 1e-10);

    // Check Pindyck's exact competitive price ODE at an interior point:
    // dP/dt = r*(P - C1(R)) + C1'(R)*f(w, X)
    let k = 150usize;
    let dp_num =
        (traj.prices[k + 1] - traj.prices[k - 1]) / (traj.times[k + 1] - traj.times[k - 1]);
    let dp_theory = params.r * (traj.prices[k] - traj.unit_extraction_cost[k])
        + params.d_unit_extraction_cost(traj.reserves[k]) * traj.discovery_rate[k];
    assert!(
        (dp_num - dp_theory).abs() < 1e-2,
        "dp_num={dp_num}, dp_theory={dp_theory}"
    );

    // 2D tensor-product Chebyshev Bellman VFI
    let cheb_2d = solve_pindyck_chebyshev(
        &params,
        &PindyckChebyshevConfig {
            r_min: 1.0,
            r_max: 25.0,
            x_max: 80.0,
            n_r: 7,
            n_x: 7,
            dt: 1.0,
            tol: 1e-3,
            max_iter: 150,
        },
    )
    .expect("pindyck 2d chebyshev");
    assert!(cheb_2d.max_residual <= 1e-3);
    // Higher proved reserves strictly increase value function
    let n_x = 7usize;
    assert!(cheb_2d.value_grid[(7 - 1) * n_x] > cheb_2d.value_grid[0]);
    let v_mid = cheb_2d.evaluate_value(10.0, 10.0).expect("eval 2d value");
    let (dv_dr, dv_dx) = cheb_2d
        .evaluate_shadow_rents(10.0, 10.0)
        .expect("eval 2d shadow rents");
    assert!(v_mid > 0.0 && dv_dr > 0.0 && dv_dx < 0.0);
}
