# Mathematical Specification: `hotelling-rs`

**Crate Prefix:** `hotelling` (`hotelling-core`, `hotelling-cli`)  
**Domain:** Energy & Natural Resource Economics — Exhaustible Resource Dynamics, Real Options, and Dynamic Resource Oligopoly  
**Implementation Standard:** Pure Base Rust (`std` only, zero external crates), IEEE-754 `f64`, zero `unwrap()`/`expect()` in library code.  
**Parity Tolerance Target:** $\le 10^{-9}$ relative/absolute parity on analytical Dixit-Pindyck investment/hysteresis triggers, Hotelling scarcity rents & exhaustion paths, Salant open-loop Nash equilibria, and steady-state/free-boundary PDE triggers.

---

## 1. Conventions, Precision, and Numerical Infrastructure

### 1.1 Floating-Point & Summation Guarantees
All real scalars use IEEE-754 binary64 (`f64`, machine epsilon $\varepsilon_{\text{mach}} = 2^{-52} \approx 2.2204 \times 10^{-16}$).
- **Compensated summation (Neumaier 1974):** Used in long time-series sums, Monte Carlo accumulators, and quadrature integrals to suppress $O(N \varepsilon_{\text{mach}})$ drift:
  $$t = s + x_i, \quad c \leftarrow c + \begin{cases} (s - t) + x_i & |s| \ge |x_i|, \\ (x_i - t) + s & |s| < |x_i|, \end{cases} \quad s \leftarrow t, \qquad \text{sum} = s + c.$$
- **Welford online mean & variance (Welford 1962):** Used for Monte Carlo standard errors, empirical log-return moments, and bootstrap distributions with exact degrees-of-freedom divisor $n - 1$ (unbiased sample variance) or $n$ (Gaussian MLE), avoiding catastrophic cancellation in $\sum x_i^2 - (\sum x_i)^2/n$.
- **Log-sum-exp:** $\operatorname{lse}(z) = m + \ln \sum_i e^{z_i - m}$ with $m = \max_i z_i$ for overflow/underflow-safe log-likelihoods and softmax smoothing.
- **Dense linear algebra (`linalg.rs`):**
  - Square linear systems $Ax = b$ ($A \in \mathbb{R}^{n \times n}$): Gaussian elimination with scaled partial pivoting ($PA = LU$), rank/singularity detection via pivot threshold $\tau_{\text{piv}} = 100 \, n \, \varepsilon_{\text{mach}} \|A\|_\infty$.
  - Symmetric positive definite systems (covariance matrices, Kalman innovations, ridge normal equations): Cholesky factorization $A = L L^\top$ with diagonal positivity check $L_{ii} > 0$.
  - Overdetermined least squares $\min_\beta \|X \beta - y\|_2$ ($X \in \mathbb{R}^{m \times p}$, $m \ge p$): Householder QR factorization $X = Q R$ (never naive normal equations $X^\top X$, which square the condition number $\kappa(X)$). When $R$ is near-singular ($\min_j |R_{jj}| / \max_j |R_{jj}| < 10^{-12}$), fall back to damped Tikhonov QR on $\begin{bmatrix} X \\ \sqrt{\lambda} I_p \end{bmatrix}$.
  - Tridiagonal systems ($M \times M$): Thomas algorithm in $O(M)$ time and space; strictly diagonally dominant matrices ($|b_i| > |a_i| + |c_i|$) require no pivoting.
- **Deterministic Parallel PRNG (`rng.rs`):** `Xoshiro256StarStar` seeded via `SplitMix64`, supporting exact $2^{128}$-step `jump()` substreams so multi-core execution under `std::thread::scope` is bit-for-bit identical for any fixed partition of paths.

---

## 2. Hotelling (1931) Exhaustible Resource Dynamics with Stock-Dependent Costs

### 2.1 Continuous-Time Formulation
Consider a finite non-renewable stock $S(t) \ge 0$ with initial endowment $S(0) = S_0 > 0$, discount rate $r > 0$, extraction rate $q(t) \ge 0$, and stock evolution
$$\dot{S}(t) = -q(t), \qquad S(0) = S_0, \qquad S(T) \ge 0.$$

Let $P(q)$ denote inverse market demand ($P'(q) < 0$), gross social utility $U(q) = \int_0^q P(u)\,du$, and extraction cost $C(q, S)$ with $C_q > 0$, $C_{qq} \ge 0$, and stock-depletion effect $C_S(q, S) \le 0$ (unit extraction costs rise as remaining stock $S$ declines).

Supported demand specifications:
1. **Linear demand:** $P(q) = a - b q$ ($a > 0, b > 0$, choke price $\bar{P} = a$), $U(q) = a q - \frac{1}{2} b q^2$, $MR(q) = a - 2 b q$.
2. **Isoelastic demand:** $P(q) = A q^{-1/\epsilon}$ ($A > 0, \epsilon > 0$, $\epsilon \neq 1$ for finite utility), $MR(q) = (1 - 1/\epsilon) A q^{-1/\epsilon}$ (monopoly requires $\epsilon > 1$).
3. **Backstop technology cap:** Market price is capped at backstop price $\bar{P}_B > 0$ (with $\bar{P}_B < a$ for linear demand), yielding truncated inverse demand $P_{\text{eff}}(q) = \min(P(q), \bar{P}_B)$.

Supported extraction cost specifications:
1. **Constant marginal cost:** $C(q, S) = c_0 q$ ($c_0 \ge 0$).
2. **Convex flow cost:** $C(q, S) = c_0 q + \frac{1}{2} c_1 q^2$ ($c_1 \ge 0$).
3. **Stock-dependent unit cost (Heal 1976; Solow & Wan 1976; Pindyck 1978):**
   $$C(q, S) = c(S)\,q, \qquad c(S) = c_0 + c_s (S + \varepsilon_S)^{-\alpha} \quad (c_s \ge 0, \; \alpha > 0, \; \varepsilon_S \ge 0)$$
   or cumulative-extraction form $c(S) = c_0 + c_s (S_0 - S)^\eta$ ($\eta > 0$).

The social planner (or equivalently a price-taking competitive industry) maximizes present discounted surplus, while a monopolist maximizes present discounted profit:
$$\max_{\{q(t)\ge 0\}, \, T \ge 0} \int_0^T e^{-rt} \bigl[ W(q(t)) - C(q(t), S(t)) \bigr] \, dt,$$
where $W(q) = U(q)$ (competitive/planner) or $W(q) = P(q) q$ (monopolist).

### 2.2 Pontryagin Maximum Principle & Generalized Hotelling Rule
Define the current-value Hamiltonian with co-state (in-situ scarcity rent / shadow value of reserves) $\lambda(t) \ge 0$:
$$\mathcal{H}(S, q, \lambda) = W(q) - C(q, S) - \lambda q.$$
Necessary and sufficient conditions (when $\mathcal{H}$ is jointly concave in $(S, q)$):
1. **Static optimality (for interior $q > 0$):**
   $$W'(q(t)) - C_q(q(t), S(t)) = \lambda(t).$$
   Thus $P(t) - C_q(q, S) = \lambda(t)$ under competition and $MR(t) - C_q(q, S) = \lambda(t)$ under monopoly.
2. **Co-state equation (Generalized Hotelling Rule):**
   $$\dot{\lambda}(t) = r \lambda(t) - \frac{\partial \mathcal{H}}{\partial S} = r \lambda(t) + C_S(q(t), S(t)).$$
   When $C_S \equiv 0$, this yields the classic Hotelling (1931) $r$-percent rule $\dot{\lambda}/\lambda = r \implies \lambda(t) = \lambda_0 e^{rt}$. When $C_S(q, S) < 0$ (stock-dependent degradation), scarcity rent grows strictly slower than $r$: $\dot{\lambda}/\lambda = r + C_S/\lambda < r$, and marginal extraction cost rises over time while scarcity rent eventually declines to zero at economic exhaustion.
3. **Free-terminal-time transversality:**
   $$\mathcal{H}(S(T), q(T), \lambda(T)) = 0, \qquad \lambda(T) S(T) = 0, \qquad \lambda(T) \ge 0, \; S(T) \ge 0.$$
   - **Physical exhaustion ($S(T) = 0$):** Occurs when $C_q(0, 0) < \bar{P}_{\text{eff}}$; terminal price reaches choke/backstop $\bar{P}_{\text{eff}}$ and $\lambda(T) = \bar{P}_{\text{eff}} - C_q(0, 0) > 0$.
   - **Economic exhaustion ($S(T) = S_{\text{econ}} > 0$):** Occurs when $c(0) > \bar{P}_{\text{eff}}$; extraction ceases when unit cost hits the choke/backstop price, $c(S_{\text{econ}}) = \bar{P}_{\text{eff}}$, with $\lambda(T) = 0$ and $q(T) = 0$.

### 2.3 Exact Analytical Closed-Form Benchmarks (Parity Target $\le 10^{-9}$)

#### Benchmark 2.3.1: Linear Demand, Constant Marginal Cost ($c_0 < a$)
Let $\Delta = a - c_0 > 0$ and define the scale factor $\kappa_m = 1$ (competitive) or $\kappa_m = 2$ (monopoly).
- Without backstop ($\bar{P}_B \ge a$): $P(T^*) = a$, $\lambda(T^*) = \Delta$, so $\lambda(t) = \Delta e^{-r(T^* - t)}$ and
  $$q(t) = \frac{\Delta}{\kappa_m b}\bigl(1 - e^{-r(T^* - t)}\bigr), \qquad P(t) = c_0 + \Delta \left(1 - \frac{1 - e^{-r(T^* - t)}}{\kappa_m}\right).$$
  Stock exhaustion $\int_0^{T^*} q(t)\,dt = S_0$ gives the exact scalar equation for $T^*$:
  $$g(T^*) \equiv T^* - \frac{1 - e^{-r T^*}}{r} = \frac{\kappa_m b S_0}{\Delta}.$$
  Since $g(0) = 0$, $g'(T) = 1 - e^{-r T} > 0$, $g''(T) = r e^{-rT} > 0$, $g$ is strictly increasing and strictly convex; damped Newton-Raphson with initial guess $T_0 = \frac{\kappa_m b S_0}{\Delta} + \frac{1}{r}$ converges quadratically to $< 10^{-15}$ in $\le 8$ iterations.
  Exact present value of cumulative profits/surplus is computed analytically:
  $$W_{\text{comp}}^* = \frac{\Delta^2}{2 b r} \left[1 - 2 r T^* e^{-r T^*} - e^{-2 r T^*}\right] + \text{(check via exact integration of } U(q) - c_0 q \text{)}.$$
  Explicitly, since $U(q) - c_0 q = \Delta q - \frac{1}{2} b q^2 = \frac{\Delta^2}{2b}\bigl(1 - e^{-2 r (T^* - t)}\bigr)$:
  $$W_{\text{comp}}^* = \frac{\Delta^2}{2b} \int_0^{T^*} e^{-rt}\bigl(1 - e^{-2r(T^* - t)}\bigr)\,dt = \frac{\Delta^2}{2 b r}\left[1 - e^{-r T^*} - e^{-2 r T^*}(e^{r T^*} - 1)\right] = \frac{\Delta^2}{2 b r}\bigl(1 - e^{-r T^*}\bigr)^2.$$
  And for monopoly, $\Pi_{\text{mon}}(q) = \Delta q - b q^2 = \frac{\Delta^2}{4 b}\bigl(1 - e^{-2 r(T^* - t)}\bigr)$, yielding
  $$\Pi_{\text{mon}}^* = \frac{\Delta^2}{4 b r}\bigl(1 - e^{-r T^*}\bigr)^2, \qquad \text{with } T_{\text{mon}}^* > T_{\text{comp}}^*.$$

#### Benchmark 2.3.2: Linear Demand with Backstop Price ($c_0 < \bar{P}_B < a$)
Under competition, terminal price hits $\bar{P}_B$, so $\lambda(T^*) = \bar{P}_B - c_0 \equiv \Delta_B$, $\lambda(t) = \Delta_B e^{-r(T^* - t)}$, and $q(t) = \frac{1}{b}\bigl(\Delta - \Delta_B e^{-r(T^* - t)}\bigr)$. Exhaustion $T^*$ solves:
$$\Delta T^* - \Delta_B \frac{1 - e^{-r T^*}}{r} = b S_0.$$
Because $q(T^*) = \frac{a - \bar{P}_B}{b} > 0$, extraction drops discontinuously to zero at $T^*$ as the backstop seamlessly takes over at price $\bar{P}_B$.

#### Benchmark 2.3.3: Isoelastic Demand ($P(q) = A q^{-1/\epsilon}$, $c_0 = 0$, Infinite Horizon)
For $\epsilon > 0$, $\dot{P}/P = r \implies \dot{q}/q = -r\epsilon$, so:
$$q(t) = r \epsilon S_0 e^{-r \epsilon t}, \qquad S(t) = S_0 e^{-r \epsilon t}, \qquad P(t) = \lambda(t) = A (r \epsilon S_0)^{-1/\epsilon} e^{rt}.$$
Under monopoly ($\epsilon > 1$), $MR(q) = (1 - 1/\epsilon) P(q)$ grows at rate $r$, which induces the **exact same extraction path** $q_{\text{mon}}(t) = q_{\text{comp}}(t)$ (Stiglitz 1976 neutrality result).

### 2.4 Discrete-Time Bellman Value Function Iteration (VFI)
For step size $\Delta t > 0$ and discount factor $\beta = e^{-r \Delta t} \in (0, 1)$, the Bellman equation for stock $S \in [0, S_0]$ is:
$$V(S) = \max_{q \in [0, S]} \left\{ \pi(q, S) \, \Delta t + \beta V(S - q) \right\},$$
where $\pi(q, S) = W(q) - C(q, S)$ (using midpoint or integral stock cost $\int_{S-q}^S c(u)\,du$ for exact discrete-time consistency with stock-dependent costs).

- **Finite-horizon $T$-period VFI (benchmark spec: $T = 100$ periods):**
  Initialize $V_T(S) = 0$ on stock grid $\{S_0^{\text{grid}}, \dots, S_{N_S - 1}^{\text{grid}}\} \subset [0, S_0]$. For $t = T-1, \dots, 0$:
  $$V_t(S_i) = \max_{q \in [0, S_i]} \bigl\{ \pi(q, S_i) \Delta t + \beta V_{t+1}(S_i - q) \bigr\},$$
  solved continuously over $q \in [0, S_i]$ via Brent's / golden-section optimization on piecewise-cubic Hermite (PCHIP) or Chebyshev interpolation of $V_{t+1}$, achieving $O(T N_S \log(1/\varepsilon_q))$ complexity without discrete-action staircase artifacts.
- **Infinite-horizon VFI with Howard Policy Improvement:**
  Iterate $V^{(k+1)} = \mathcal{T} V^{(k)}$; every $m_H$ Bellman maximization steps, perform $p_H$ linear policy-evaluation iterations using the frozen greedy policy $q^{(k)}(S_i)$ until $\|V^{(k+1)} - V^{(k)}\|_\infty < \varepsilon_{\text{VFI}} (1 - \beta)$.

### 2.5 Chebyshev Collocation for Continuous-State Bellman & HJB Equations
Map $S \in [S_{\min}, S_{\max}]$ to $\xi(S) = \frac{2(S - S_{\min})}{S_{\max} - S_{\min}} - 1 \in [-1, 1]$. Approximate
$$V(S) \approx \hat{V}(S; c) = \sum_{j=0}^{N-1} c_j T_j(\xi(S)),$$
where $T_j(\xi) = \cos(j \arccos \xi)$ are Chebyshev polynomials of the first kind evaluated via the Clenshaw recurrence ($O(N)$ per point, numerically stable).
Choose $N$ Chebyshev-Lobatto nodes $\xi_i = -\cos\bigl(\frac{\pi i}{N - 1}\bigr)$ (or Gauss nodes $\xi_i = -\cos\bigl(\frac{(2i+1)\pi}{2N}\bigr)$) for $i = 0, \dots, N-1$, forming collocation matrix $\Phi \in \mathbb{R}^{N \times N}$ with $\Phi_{ij} = T_j(\xi_i)$.

- **Discrete-time Bellman collocation:** Solve the nonlinear residual system $R(c) = 0 \in \mathbb{R}^N$:
  $$R_i(c) = \sum_{j=0}^{N-1} \Phi_{ij} c_j - \max_{q \in [0, S_i]} \left\{ \pi(q, S_i) \Delta t + \beta \sum_{j=0}^{N-1} c_j T_j(\xi(S_i - q)) \right\} = 0.$$
  By the **Envelope Theorem**, the exact Jacobian $J(c) \in \mathbb{R}^{N \times N}$ at the optimal policy $q_i^*(c)$ is
  $$J_{ij}(c) = \Phi_{ij} - \beta \, T_j\bigl(\xi(S_i - q_i^*(c))\bigr),$$
  enabling quadratic Newton-Kantorovich convergence ($c^{(k+1)} = c^{(k)} - J(c^{(k)})^{-1} R(c^{(k)})$) in $O(K N^3)$ time.
- **Continuous-time HJB collocation:** Using the exact Chebyshev differentiation matrix $D_S = \frac{2}{S_{\max} - S_{\min}} D_\xi \in \mathbb{R}^{N \times N}$, the HJB residual at interior nodes $i = 1, \dots, N-1$ is
  $$r \hat{V}(S_i) - \max_{q \ge 0} \bigl\{ \pi(q, S_i) - q \hat{V}'(S_i) \bigr\} = 0, \qquad \hat{V}(S_{\min}) = 0,$$
  where $\lambda(S_i) = \hat{V}'(S_i)$ directly gives the scarcity rent function! For linear demand $P = a - bq$ and stock cost $c(S)$, the inner maximization is exact in closed form: $q^*(S) = \max\bigl(0, \frac{a - c(S) - \hat{V}'(S)}{\kappa_m b}\bigr)$, giving the exact Jacobian
  $$J_{ij}^{\text{HJB}} = r \Phi_{ij} + q^*(S_i) (D_S \Phi)_{ij} \quad (i \ge 1), \qquad J_{0,j}^{\text{HJB}} = \Phi_{0,j}.$$
  This converges quadratically to spectral accuracy ($< 10^{-12}$ for smooth cost functions with $N \approx 24$–$32$).

---

## 3. Pindyck (1978, JPE) Optimal Extraction and Exploration

### 3.1 Model Structure
Following Pindyck (1978, *Journal of Political Economy* 86(5), 841–861), a resource industry or firm simultaneously chooses extraction rate $q(t) \ge 0$ and exploratory effort $w(t) \ge 0$.
- **State variables:**
  - $R(t) \ge 0$: proved reserves in the ground ($R(0) = R_0 > 0$).
  - $X(t) \ge 0$: cumulative reserve additions/discoveries ($X(0) = X_0 \ge 0$), tracking depletion of the undiscovered reserve base.
- **Discovery production function:**
  $$\dot{X}(t) = f(w(t), X(t)) = m \, w(t)^\gamma e^{-\eta X(t)}, \qquad m > 0, \; \gamma \in (0, 1), \; \eta > 0,$$
  so $f_w = \gamma f / w > 0$, $f_{ww} < 0$, and $f_X = -\eta f < 0$.
- **Reserve identity:**
  $$\dot{R}(t) = \dot{X}(t) - q(t) = f(w(t), X(t)) - q(t).$$
- **Costs:**
  - Reserve-dependent average/marginal extraction cost: $C_1(R) = c_0 + c_r (R + \varepsilon_R)^{-\alpha_r}$ (classic Pindyck: $C_1(R) = m_1 / R$, so $C_1'(R) < 0$ and $C_1''(R) > 0$).
  - Convex exploration cost: $C_2(w) = a_w w + \frac{1}{2} b_w w^2$ (or $k_w w^\phi$, $\phi \ge 1$).
- **Objective (competitive/social planner $W(q) = U(q)$ or monopoly $W(q) = P(q) q$):**
  $$\max_{\{q(t)\ge 0, \, w(t)\ge 0\}} \int_0^T e^{-rt} \bigl[ W(q(t)) - C_1(R(t)) q(t) - C_2(w(t)) \bigr] \, dt.$$

### 3.2 Pontryagin Maximum Principle & U-Shaped Price Dynamics
Current-value Hamiltonian with co-states $\lambda_1(t)$ (shadow value of proved reserves $R$) and $\lambda_2(t) \le 0$ (shadow cost of cumulative discoveries $X$ depleting future exploration productivity):
$$\mathcal{H}(R, X, q, w, \lambda_1, \lambda_2) = W(q) - C_1(R) q - C_2(w) + \lambda_1 \bigl(f(w, X) - q\bigr) + \lambda_2 f(w, X).$$
Define net marginal discovery value $\mu(t) \equiv \lambda_1(t) + \lambda_2(t)$.
1. **Static FOCs:**
   - Extraction: $W'(q) - C_1(R) = \lambda_1$ (for $q > 0$; $q = 0$ if $W'(0) \le C_1(R) + \lambda_1$).
   - Exploration: $C_2'(w) = (\lambda_1 + \lambda_2) f_w(w, X) = \mu \, m \gamma w^{\gamma - 1} e^{-\eta X}$ when $\mu > 0$, else $w = 0$.
     - When $C_2(w) = a_w w$ (linear exploration cost, $b_w = 0$), exact closed form:
       $$w^*(X, \mu) = \left( \frac{\mu \, m \gamma e^{-\eta X}}{a_w} \right)^{\frac{1}{1-\gamma}}.$$
     - When $C_2(w) = a_w w + \frac{1}{2} b_w w^2$ ($b_w > 0$), $a_w + b_w w - \mu m \gamma e^{-\eta X} w^{\gamma-1} = 0$ is strictly increasing in $w > 0$ and solved to $10^{-14}$ by 1D Newton-Raphson.
2. **Co-state ODEs:**
   $$\dot{\lambda}_1 = r \lambda_1 + C_1'(R) q, \qquad \dot{\lambda}_2 = r \lambda_2 - (\lambda_1 + \lambda_2) f_X(w, X) = r \lambda_2 + \eta (\lambda_1 + \lambda_2) f(w, X).$$
3. **Pindyck Price Dynamics (Competitive Industry):**
   Differentiating $P = C_1(R) + \lambda_1$ along the optimal trajectory yields
   $$\dot{P} = C_1'(R)\bigl(f(w, X) - q\bigr) + r \lambda_1 + C_1'(R) q = r \bigl[P - C_1(R)\bigr] + C_1'(R) f(w, X).$$
   Because $C_1'(R) < 0$ and $f(w, X) > 0$, when initial reserves $R_0$ are low and discoveries $f(w, X)$ are high, $C_1'(R) f(w, X)$ can exceed $-r(P - C_1(R))$, producing Pindyck's **U-shaped price trajectory** ($\dot{P} < 0$ early, $\dot{P} > 0$ late) and hump-shaped extraction & reserve paths.
4. **Transversality Conditions (Finite Horizon $T$ or Free Terminal Time):**
   At fixed large horizon $T$ with zero scrap value: $\lambda_1(T) = 0$ (or $R(T) = R_{\text{econ}}$) and $\lambda_2(T) = 0$ (so $\mu(T) = 0 \implies w(T) = 0$).

### 3.3 Numerical Solvers
1. **4D Two-Point BVP Shooting Solver (`solve_pindyck_bvp`):**
   Integrate the 4-state ODE $z(t) = (R, X, \lambda_1, \lambda_2)^\top \in \mathbb{R}^4$ forward via classical 4th-order Runge-Kutta (RK4) from $(R_0, X_0, \lambda_{1,0}, \lambda_{2,0})$. Solve the $2 \times 2$ shooting system $F(\lambda_{1,0}, \lambda_{2,0}) = (\lambda_1(T), \lambda_2(T))^\top = 0$ (or free-time $3 \times 3$ system including $\mathcal{H}(T) = 0$) via damped Newton-Raphson with central-difference Jacobian and Armijo line search. Complexity: $O(K_{\text{Newton}} N_t)$.
2. **2D Tensor-Product Chebyshev Bellman VFI (`solve_pindyck_chebyshev`):**
   On domain $[R_{\min}, R_{\max}] \times [0, X_{\max}]$ with $N_R \times N_X$ Chebyshev-Lobatto nodes, approximate
   $$V(R, X) \approx \sum_{i=0}^{N_R - 1} \sum_{j=0}^{N_X - 1} C_{ij} T_i(\xi_R(R)) T_j(\xi_X(X)).$$
   Using Kronecker factorization $\Phi_R C \Phi_X^\top = V_{\text{grid}}$, coefficient updates cost $O(N_R^2 N_X + N_R N_X^2)$ per Bellman iteration (rather than $O(N_R^3 N_X^3)$!). At each grid node $(R_i, X_j)$, maximize
   $$\max_{q \ge 0, \, w \ge 0} \left\{ \bigl[W(q) - C_1(R_i) q - C_2(w)\bigr]\Delta t + \beta \hat{V}\bigl(R_i + (f(w, X_j) - q)\Delta t, \; X_j + f(w, X_j)\Delta t\bigr) \right\}$$
   via coordinate / Nelder-Mead / projected Newton optimization using exact analytic derivatives $\partial \hat{V}/\partial R, \partial \hat{V}/\partial X$.

---

## 4. Dixit-Pindyck (1994) Real Options — Exact Analytical GBM Formulations

### 4.1 Price Dynamics & Fundamental Quadratic
Let commodity output price $P_t > 0$ follow geometric Brownian motion under the risk-adjusted (or risk-neutral) measure:
$$dP_t = (\rho - \delta) P_t \, dt + \sigma P_t \, dW_t,$$
where $\rho > 0$ is the risk-adjusted discount rate (or risk-free rate $r$ under $\mathbb{Q}$), $\delta > 0$ is the rate-of-return shortfall / convenience yield ($\delta = \rho - \alpha > 0$ is strictly required for finite perpetual option values; if $\delta \le 0$, waiting forever dominates), and $\sigma > 0$ is volatility.

Any perpetual contingent claim $F(P)$ in a region with constant flow $\pi_0 + \pi_1 P$ satisfies the Euler-Cauchy ODE:
$$\frac{1}{2} \sigma^2 P^2 F''(P) + (\rho - \delta) P F'(P) - \rho F(P) + \pi_0 + \pi_1 P = 0.$$
The general solution is $F(P) = A_1 P^{\beta_1} + A_2 P^{\beta_2} + \frac{\pi_1 P}{\delta} + \frac{\pi_0}{\rho}$, where $\beta_1 > 1$ and $\beta_2 < 0$ are the roots of the **fundamental quadratic**:
$$\mathcal{Q}(\beta) = \frac{1}{2}\sigma^2 \beta(\beta - 1) + (\rho - \delta)\beta - \rho = 0.$$
Let $b_q = \frac{1}{2} - \frac{\rho - \delta}{\sigma^2}$ and $\Delta_q = \sqrt{b_q^2 + \frac{2\rho}{\sigma^2}} > |b_q|$. To eliminate catastrophic cancellation when $|b_q| \gg \sqrt{2\rho}/\sigma$, compute the sign-reinforcing root first and obtain the second via Vieta's product $\beta_1 \beta_2 = -\frac{2\rho}{\sigma^2}$:
$$\text{if } b_q \ge 0: \quad \beta_1 = b_q + \Delta_q, \quad \beta_2 = -\frac{2\rho}{\sigma^2 \beta_1}; \qquad \text{if } b_q < 0: \quad \beta_2 = b_q - \Delta_q, \quad \beta_1 = -\frac{2\rho}{\sigma^2 \beta_2}.$$
Verification identity: $|\mathcal{Q}(\beta_k)| < 10^{-14}$ for $k \in \{1, 2\}$.

### 4.2 Perpetual Investment Entry (Dixit-Pindyck Ch. 5–6)
An idle project can be irreversibly installed at lump-sum cost $I > 0$, thereafter generating perpetual operating flow $P - C$ (operating cost $C \ge 0$) with present value $V(P) = \frac{P}{\delta} - \frac{C}{\rho}$.
- Value of option to wait ($P < P_I^*$): $F(P) = A_1 P^{\beta_1}$ (since $F(0) = 0 \implies A_2 = 0$).
- Value-matching and smooth-pasting at $P_I^*$:
  $$A_1 (P_I^*)^{\beta_1} = \frac{P_I^*}{\delta} - \frac{C}{\rho} - I, \qquad \beta_1 A_1 (P_I^*)^{\beta_1 - 1} = \frac{1}{\delta}.$$
- **Exact closed-form solution:**
  $$P_I^* = \frac{\beta_1}{\beta_1 - 1} \, \delta \left(I + \frac{C}{\rho}\right), \qquad A_1 = \frac{(P_I^*)^{1 - \beta_1}}{\beta_1 \delta}.$$
- **Marshallian threshold vs. Option wedge:** $P_{\text{Marsh}} = \delta(I + C/\rho)$, option multiplier $M_{\text{opt}} = \frac{\beta_1}{\beta_1 - 1} > 1$.
- **Exact comparative statics (analytic derivatives):**
  $$\frac{\partial \beta_1}{\partial \sigma} = -\frac{\sigma \beta_1(\beta_1 - 1)}{\sigma^2(\beta_1 - \tfrac{1}{2}) + (\rho - \delta)} < 0, \qquad \frac{\partial P_I^*}{\partial \sigma} = -\frac{P_I^*}{\beta_1(\beta_1 - 1)} \frac{\partial \beta_1}{\partial \sigma} > 0.$$

### 4.3 Perpetual Entry and Abandonment Hysteresis (Dixit 1989; Dixit-Pindyck Ch. 7.1)
Consider an asset switching between **Idle** (value $V_0(P) = A_1 P^{\beta_1}$ for $P < P_H$, flow $0$) and **Active** (value $V_1(P) = B_2 P^{\beta_2} + \frac{P}{\delta} - \frac{C}{\rho}$ for $P > P_L$, flow $P - C$), with entry cost $I > 0$ and exit cost $E$ (or salvage value $-E$; hysteresis requires $I + E > 0$ and $C > \rho E$ for positive $P_L$).
Two modes are supported:
1. **Permanent abandonment ($V_{\text{ab}} = 0$, no re-entry after abandonment):**
   - Active value $V_1(P) = B_2 P^{\beta_2} + \frac{P}{\delta} - \frac{C}{\rho}$ for $P > P_A$.
   - At $P_A$: $V_1(P_A) = -E$, $V_1'(P_A) = 0 \implies$ **exact closed form**:
     $$P_A^* = \frac{\beta_2}{\beta_2 - 1} \, \delta \left(\frac{C}{\rho} - E\right) \quad \left(\text{valid when } \frac{C}{\rho} > E\right), \qquad B_2 = -\frac{(P_A^*)^{1 - \beta_2}}{\beta_2 \delta} > 0.$$
   - Entry trigger $P_I^*$ then solves the 1D smooth-pasting / value-matching scalar equation (eliminating $A_1 = \frac{1}{\beta_1} P_I^{1-\beta_1}(\beta_2 B_2 P_I^{\beta_2 - 1} + 1/\delta)$):
     $$f(P_I) \equiv \left(1 - \frac{\beta_2}{\beta_1}\right) B_2 P_I^{\beta_2} + \left(1 - \frac{1}{\beta_1}\right) \frac{P_I}{\delta} - \left(I + \frac{C}{\rho}\right) = 0, \quad P_I > P_A^*.$$
     Notice $f'(P_I) = \frac{1}{\delta}(1 - \frac{1}{\beta_1}) + \beta_2(1 - \frac{\beta_2}{\beta_1}) B_2 P_I^{\beta_2 - 1}$. Using $B_2 = -(P_A^*)^{1-\beta_2}/(\beta_2 \delta)$, $f'(P_I) = \frac{1}{\delta}\bigl[(1 - \frac{1}{\beta_1}) - (1 - \frac{\beta_2}{\beta_1})(P_A^*/P_I)^{1-\beta_2}\bigr]$; Newton-Raphson in $u = \ln P_I$ converges to $< 10^{-14}$.
2. **Reversible entry/exit (Dixit 1989 hysteresis, $V_0$ re-entered on exit):**
   Four conditions in $(A_1, B_2, P_H, P_L)$ with $0 < P_L < P_H$:
   $$\begin{aligned}
   -A_1 P_H^{\beta_1} + B_2 P_H^{\beta_2} + \frac{P_H}{\delta} - \frac{C}{\rho} - I &= 0, \\
   -\beta_1 A_1 P_H^{\beta_1 - 1} + \beta_2 B_2 P_H^{\beta_2 - 1} + \frac{1}{\delta} &= 0, \\
   -A_1 P_L^{\beta_1} + B_2 P_L^{\beta_2} + \frac{P_L}{\delta} - \frac{C}{\rho} + E &= 0, \\
   -\beta_1 A_1 P_L^{\beta_1 - 1} + \beta_2 B_2 P_L^{\beta_2 - 1} + \frac{1}{\delta} &= 0.
   \end{aligned}$$
   Eliminating $(A_1, B_2)$ linearly from the two smooth-pasting equations (with $z \equiv P_L / P_H \in (0, 1)$):
   $$A_1 = \frac{1}{\delta \beta_1} \frac{P_H^{1-\beta_2} - P_L^{1-\beta_2}}{P_H^{\beta_1-\beta_2} - P_L^{\beta_1-\beta_2}}, \qquad B_2 = \frac{1}{\delta \beta_2} \frac{P_H^{1-\beta_1} - P_L^{1-\beta_1}}{P_H^{\beta_1-\beta_2} - P_L^{\beta_1-\beta_2}} \cdot \text{(sign carefully matched)}.$$
   More cleanly, let $u_H = \ln P_H, u_L = \ln P_L$ ($u_H > u_L$). The linear $2 \times 2$ smooth-pasting system for $(x_1, x_2) = (A_1 P_H^{\beta_1}, B_2 P_L^{\beta_2})$ is well-scaled ($O(1)$ entries!):
   $$\begin{pmatrix} -\beta_1 & \beta_2 z^{-\beta_2} \\ -\beta_1 z^{\beta_1} & \beta_2 \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} -P_H/\delta \\ -P_L/\delta \end{pmatrix}, \qquad z = e^{u_L - u_H} \in (0, 1).$$
   Its determinant is $-\beta_1 \beta_2 (1 - z^{\beta_1 - \beta_2}) > 0$ (strictly positive since $\beta_1 > 1 > 0 > \beta_2$ and $z < 1$, zero overflow/underflow!). Solving explicitly:
   $$x_1 = \frac{P_H (1 - z^{1 - \beta_2})}{\delta \beta_1 (1 - z^{\beta_1 - \beta_2})}, \qquad x_2 = -\frac{P_L (1 - z^{\beta_1 - 1})}{\delta \beta_2 (1 - z^{\beta_1 - \beta_2})}.$$
   Substituting $(x_1, x_2)$ into the two value-matching equations yields a well-conditioned $2 \times 2$ nonlinear system $G(u_H, u_L) = 0$, solved via damped Newton-Raphson with analytic $2 \times 2$ Jacobian to $\|G\|_\infty < 10^{-14}$.

### 4.4 Full 4-Trigger Entry / Mothballing / Reactivation / Abandonment System (Dixit-Pindyck Ch. 7.2)
Three operational states with parameters: investment cost $I > 0$, active operating cost $C > 0$, mothballing lump-sum cost $E_M \ge 0$, mothballed maintenance flow cost $M \ge 0$ ($M < C$), reactivation lump-sum cost $R_c > 0$ ($R_c < I$), and permanent abandonment cost $E_A$ (salvage if $E_A < 0$; require $M/\rho > E_A$ for positive $P_A$).

Value functions by regime:
- **Idle ($P < P_I$):** $V_0(P) = A_1 P^{\beta_1}$.
- **Active ($P > P_M$):** $V_1(P) = B_2 P^{\beta_2} + \frac{P}{\delta} - \frac{C}{\rho}$.
- **Mothballed ($P_A < P < P_R$):** $V_M(P) = D_1 P^{\beta_1} + D_2 P^{\beta_2} - \frac{M}{\rho}$.
- **Abandoned ($P \le P_A$):** $V_{\text{ab}} = 0$ (permanent exit).

Ordering of thresholds: $0 < P_A < P_M < P_R < P_I$ (when mothballing is strictly optimal).

**Decoupled 6-Equation Post-Investment System in $(B_2, D_1, D_2, P_A, P_M, P_R)$:**
1. Abandonment at $P_A$:
   $$D_1 P_A^{\beta_1} + D_2 P_A^{\beta_2} - \frac{M}{\rho} = -E_A, \qquad \beta_1 D_1 P_A^{\beta_1} + \beta_2 D_2 P_A^{\beta_2} = 0.$$
2. Mothballing at $P_M$:
   $$B_2 P_M^{\beta_2} + \frac{P_M}{\delta} - \frac{C}{\rho} = D_1 P_M^{\beta_1} + D_2 P_M^{\beta_2} - \frac{M}{\rho} - E_M, \qquad \beta_2 (B_2 - D_2) P_M^{\beta_2} - \beta_1 D_1 P_M^{\beta_1} + \frac{P_M}{\delta} = 0.$$
3. Reactivation at $P_R$:
   $$D_1 P_R^{\beta_1} + D_2 P_R^{\beta_2} - \frac{M}{\rho} = B_2 P_R^{\beta_2} + \frac{P_R}{\delta} - \frac{C}{\rho} - R_c, \qquad \beta_1 D_1 P_R^{\beta_1} - \beta_2 (B_2 - D_2) P_R^{\beta_2} - \frac{P_R}{\delta} = 0.$$

**Exact Linear Elimination of $(B_2, D_1, D_2)$ (Overflow-Safe Scaled Form):**
Notice that $B_2$ and $D_2$ appear in (2) and (3) *only* through the difference $\Delta_2 \equiv B_2 - D_2$!
Define $z_{MR} = P_M / P_R \in (0, 1)$, $z_{AM} = P_A / P_M \in (0, 1)$, and scaled coefficients:
$$y_1 \equiv D_1 P_R^{\beta_1}, \qquad y_\Delta \equiv (B_2 - D_2) P_M^{\beta_2}.$$
The two smooth-pasting equations at $P_M$ and $P_R$ form a $2 \times 2$ linear system identical in structure to Section 4.3, yielding exact closed forms for $y_1$ and $y_\Delta$:
$$y_1 = \frac{P_R (1 - z_{MR}^{1 - \beta_2})}{\delta \beta_1 (1 - z_{MR}^{\beta_1 - \beta_2})}, \qquad y_\Delta = -\frac{P_M (1 - z_{MR}^{\beta_1 - 1})}{\delta \beta_2 (1 - z_{MR}^{\beta_1 - \beta_2})}.$$
From abandonment smooth pasting at $P_A$:
$$\beta_2 D_2 P_A^{\beta_2} = -\beta_1 D_1 P_A^{\beta_1} = -\beta_1 y_1 (P_A / P_R)^{\beta_1} \implies D_2 P_A^{\beta_2} = -\frac{\beta_1}{\beta_2} y_1 (P_A / P_R)^{\beta_1} > 0,$$
and therefore $B_2 = D_2 + y_\Delta P_M^{-\beta_2}$ is recovered directly!
Substituting $(y_1, y_\Delta, D_2)$ into the three value-matching equations at $(P_A, P_M, P_R)$ produces a smooth, globally well-scaled $3 \times 3$ nonlinear system $H(u_A, u_M, u_R) = 0$ in log-thresholds $u_k = \ln P_k$ ($u_A < u_M < u_R$):
$$\begin{aligned}
H_1 &= y_1 \left(\frac{P_A}{P_R}\right)^{\beta_1} \left(1 - \frac{\beta_1}{\beta_2}\right) - \left(\frac{M}{\rho} - E_A\right) = 0, \\
H_2 &= y_\Delta - y_1 z_{MR}^{\beta_1} + \frac{P_M}{\delta} - \frac{C - M}{\rho} + E_M = 0, \\
H_3 &= y_1 - y_\Delta z_{MR}^{-\beta_2} - \frac{P_R}{\delta} + \frac{C - M}{\rho} + R_c = 0.
\end{aligned}$$
**Key structural simplification:** $H_2$ and $H_3$ depend **ONLY on $(P_M, P_R)$**, NOT on $P_A$!!
Look closely at $H_1, H_2, H_3$:
1. $(P_M^*, P_R^*)$ solve the exact $2 \times 2$ system $(H_2, H_3) = (0, 0)$ (identical to Dixit 1989 with effective operating flow difference $C - M$, entry cost $R_c$, exit cost $E_M$)!
2. Given $(P_M^*, P_R^*)$ and hence $y_1 > 0$, $H_1 = 0$ solves for $P_A^*$ **in closed form**:
   $$P_A^* = P_R^* \left[ \frac{\frac{M}{\rho} - E_A}{y_1 \left(1 - \frac{\beta_1}{\beta_2}\right)} \right]^{1/\beta_1}!!$$
3. **Mothballing dominance check:** Mothballing is strictly optimal iff $0 < P_A^* < P_M^*$. If the resulting $P_A^* \ge P_M^*$ (e.g., $M$ is too high relative to $C$ or $R_c + E_M$ is too high), the mothballed region collapses to empty and the firm abandons directly from Active at $P_A^{\text{direct}} = \frac{\beta_2}{\beta_2 - 1} \delta (\frac{C}{\rho} - E_A)$.
4. Finally, given $B_2 = D_2 + y_\Delta (P_M^*)^{-\beta_2}$, investment entry $(P_I^*, A_1)$ solves the 1D equation from Section 4.3:
   $$\left(1 - \frac{\beta_2}{\beta_1}\right) B_2 (P_I^*)^{\beta_2} + \left(1 - \frac{1}{\beta_1}\right) \frac{P_I^*}{\delta} - \left(I + \frac{C}{\rho}\right) = 0, \quad A_1 = \frac{1}{\beta_1}(P_I^*)^{1-\beta_1}\left(\beta_2 B_2 (P_I^*)^{\beta_2 - 1} + \frac{1}{\delta}\right).$$
This reduction guarantees convergence to $< 10^{-14}$ with zero sensitivity to initial guesses!

---

## 5. Crank-Nicolson Free-Boundary PDE Solver

### 5.1 Parabolic Free-Boundary Formulation
Work in log-price coordinates $x = \ln P \in [x_{\min}, x_{\max}]$ on a uniform grid $x_i = x_{\min} + i \Delta x$ ($i = 0, \dots, N_x$, benchmark spec $N_x = 200$) and time-to-maturity $\tau = T - t \in [0, T]$ with step $\Delta \tau = T / N_\tau$ (benchmark spec $N_\tau = 1000$).

In any continuation region, the value function $V(x, \tau)$ satisfies the backward parabolic PDE:
$$\frac{\partial V}{\partial \tau} = \mathcal{L} V + f(x), \qquad \mathcal{L} V = \frac{1}{2} \sigma^2 \frac{\partial^2 V}{\partial x^2} + \mu_x(x) \frac{\partial V}{\partial x} - \rho V,$$
where:
- **GBM:** $\mu_x(x) = \rho - \delta - \frac{1}{2} \sigma^2$ (constant in $x$).
- **1-Factor Schwartz (1997) Mean-Reverting OU (risk-neutral):** $\mu_x(x) = \kappa (\bar{\theta}^{\mathbb{Q}} - x) - \frac{1}{2}\sigma^2$, where $\bar{\theta}^{\mathbb{Q}} = \theta - \lambda_{\text{mp}} \sigma / \kappa$.
- **Flow payoff $f(x)$:** $f(x) = 0$ (waiting option), $f(x) = e^x - C$ (active project), or $f(x) = -M$ (mothballed project).

### 5.2 Finite-Difference Spatial Discretization & $\theta$-Scheme
At interior nodes $i = 1, \dots, N_x - 1$, central differences yield tridiagonal coefficients:
$$l_i = \frac{\sigma^2}{2 \Delta x^2} - \frac{\mu_x(x_i)}{2 \Delta x}, \qquad d_i = -\frac{\sigma^2}{\Delta x^2} - \rho, \qquad u_i = \frac{\sigma^2}{2 \Delta x^2} + \frac{\mu_x(x_i)}{2 \Delta x}.$$
**Peclet stability guard:** If $|\mu_x(x_i)| \Delta x > \sigma^2$ (which can happen in extreme mean-reversion tails of OU grids), switch smoothly at that node to exponentially fitted (Scharfetter-Gummel / Il'in) or upwind differencing so $l_i \ge 0$ and $u_i \ge 0$ (preserving the M-matrix property and discrete maximum principle).

Let $L \in \mathbb{R}^{M \times M}$ ($M = N_x - 1$ interior nodes) be the resulting tridiagonal matrix and $b_{\text{bc}}(\tau)$ the boundary forcing vector. The $\theta$-scheme advances from $\tau_n$ to $\tau_{n+1}$:
$$\underbrace{(I - \theta \Delta \tau L)}_{A} V^{n+1} = \underbrace{(I + (1 - \theta) \Delta \tau L)}_{B} V^n + \Delta \tau \bigl[\theta (f + b_{\text{bc}}^{n+1}) + (1 - \theta)(f + b_{\text{bc}}^n)\bigr] \equiv r^n.$$
- **Rannacher smoothing:** Execute the first $4$ half-steps ($\Delta \tau / 2$) with fully implicit Euler ($\theta = 1$) to eliminate non-physical Crank-Nicolson oscillations at payoff kinks $\max(0, V_{\text{act}}(x) - I)$, then run standard **Crank-Nicolson** ($\theta = \frac{1}{2}$, unconditionally stable, $O(\Delta \tau^2 + \Delta x^2)$) for all remaining steps.

### 5.3 Linear Complementarity Problem (LCP) & Free-Boundary Solvers
With immediate exercise payoff $g(x)$ (e.g., $g(x) = \frac{e^x}{\delta} - \frac{C}{\rho} - I$ for perpetual-flow entry option, or finite-horizon active value $V_1(x, \tau) - I$), the discrete American/real-option step is the tridiagonal LCP:
$$A V^{n+1} \ge r^n, \qquad V^{n+1} \ge g, \qquad (A V^{n+1} - r^n)^\top (V^{n+1} - g) = 0.$$

We specify three solvers:
1. **Brennan-Schwartz (1977) Direct Tridiagonal Elimination:** When the exercise region is single-connected ($x \ge x^*(\tau)$ for entry call-like options, or $x \le x^*(\tau)$ for abandonment put-like options), perform one forward/backward sweep in exact $O(M)$ operations, projecting $V_i^{n+1} = \max(g_i, \tilde{V}_i)$ during back-substitution. Zero iterative residual!
2. **Projected Successive Over-Relaxation (PSOR):** General-purpose solver for arbitrary payoff obstacles (including multi-connected regions):
   $$v_i^{(k+1/2)} = \frac{1}{A_{ii}} \left(r_i^n - A_{i,i-1} v_{i-1}^{(k+1)} - A_{i,i+1} v_{i+1}^{(k)}\right), \qquad v_i^{(k+1)} = \max\!\left(g_i, \; (1 - \omega) v_i^{(k)} + \omega v_i^{(k+1/2)}\right),$$
   with optimal relaxation $\omega \in [1.0, 1.8]$ and stopping criterion $\|v^{(k+1)} - v^{(k)}\|_\infty < 10^{-12}$.
3. **Coupled Multi-Regime Hysteresis PDE (Active / Mothballed / Idle):**
   At each step $\tau_n \to \tau_{n+1}$, solve the coupled system via projected Gauss-Seidel / policy iteration over regimes:
   $$\begin{aligned}
   \min\bigl(A V_1^{n+1} - r_1^n, \; V_1^{n+1} - (V_M^{n+1} - E_M)\bigr) &= 0, \\
   \min\bigl(A V_M^{n+1} - r_M^n, \; V_M^{n+1} - \max(V_1^{n+1} - R_c, \, -E_A)\bigr) &= 0, \\
   \min\bigl(A V_0^{n+1} - r_0^n, \; V_0^{n+1} - (V_1^{n+1} - I)\bigr) &= 0.
   \end{aligned}$$
   Since switching costs $E_M + R_c > 0$, this is a contraction under policy iteration and converges in 2–5 outer iterations per time step.

### 5.4 Sub-Grid Free-Boundary Extraction & $10^{-9}$ Parity Verification
Let $i^*$ be the last continuation node ($V_{i^*} > g_{i^*}$, $V_{i^* + 1} = g_{i^* + 1}$ for entry). Define excess $e_i = V_i - g_i$. Since $e(x^*) = 0$ and $e'(x^*) = 0$ (smooth pasting!), near $x^*$ we have $e(x) \approx \frac{1}{2} e''(x^*)(x - x^*)^2$. Taking the square root $\sqrt{e(x)}$ is **linear** near $x^*$, yielding the second-order sub-grid trigger estimator:
$$\hat{x}^* = x_{i^*} + \Delta x \, \frac{\sqrt{e_{i^*}}}{\sqrt{e_{i^*}} - \sqrt{e_{i^*-1}}} \quad (\text{or clamped quadratic fit on } e_{i^*-1}, e_{i^*}), \qquad \hat{P}^* = e^{\hat{x}^*}.$$
To verify $< 10^{-9}$ parity on the PDE free boundary against analytical Dixit-Pindyck:
1. **Steady-State Elliptic Free-Boundary PDE Solver (Chebyshev Moving-Domain):** Transform continuation region $[x_{\min}, x^*]$ to $\xi \in [-1, 1]$ via $x(\xi) = x_{\min} + \frac{1+\xi}{2}(x^* - x_{\min})$. Solve the stationary PDE $\mathcal{L} V + f(x) = 0$ jointly with value-matching $V(x^*) = g(x^*)$ and smooth-pasting $V'(x^*) = g'(x^*)$ using $N$-node Chebyshev spectral collocation + Newton-Raphson in $(V_0, \dots, V_{N-1}, x^*)$. This achieves $< 10^{-12}$ parity with analytical GBM triggers AND solves general mean-reverting OU perpetual free-boundary PDEs (which lack elementary closed forms!) to $10^{-12}$ accuracy!
2. **Crank-Nicolson Convergence & Richardson Extrapolation:** On finite-horizon ($200 \times 1000$) and refined ($400 \times 2000$) grids, Richardson extrapolation $\hat{V}_{\text{Rich}} = \frac{4 V_{h/2} - V_h}{3}$ cancels $O(\Delta x^2 + \Delta \tau^2)$ leading error.

**Complexity:** $O(N_\tau N_x)$ for Brennan-Schwartz Crank-Nicolson (for $200 \times 1000$, $\sim 2 \times 10^5$ inner ops, running in $< 5$ ms in release Rust); $O(N_\tau N_x K_{\text{PSOR}})$ for PSOR; $O(K_{\text{Newton}} N^3)$ for spectral steady-state free boundary.

---

## 6. Longstaff-Schwartz Monte Carlo (LSMC) for Multi-Factor Mean-Reverting Commodity Prices

### 6.1 Schwartz & Smith (2000) Two-Factor Commodity Model
The spot commodity price $S_t$ decomposes into a mean-reverting short-term deviation $\chi_t$ and a non-stationary long-term equilibrium log-price $\xi_t$:
$$\ln S_t = \chi_t + \xi_t.$$
Under the physical measure $\mathbb{P}$:
$$d\chi_t = -\kappa \chi_t \, dt + \sigma_\chi \, dW_{\chi, t}, \qquad d\xi_t = \mu_\xi \, dt + \sigma_\xi \, dW_{\xi, t}, \qquad \operatorname{Corr}(dW_\chi, dW_\xi) = \rho_{\chi\xi} \in (-1, 1).$$
Under the risk-neutral pricing measure $\mathbb{Q}$ (with constant market prices of risk $\lambda_\chi, \lambda_\xi$):
$$d\chi_t = (-\kappa \chi_t - \lambda_\chi) \, dt + \sigma_\chi \, dW_{\chi, t}^{\mathbb{Q}}, \qquad d\xi_t = (\mu_\xi - \lambda_\xi) \, dt + \sigma_\xi \, dW_{\xi, t}^{\mathbb{Q}}.$$

#### Exact Transition Distribution (Zero Euler Discretization Error)
Over any interval $\Delta t > 0$, $(\chi_{t+\Delta t}, \xi_{t+\Delta t}) \mid (\chi_t, \xi_t)$ is exactly bivariate normal:
$$\begin{pmatrix} \chi_{t+\Delta t} \\ \xi_{t+\Delta t} \end{pmatrix} = \begin{pmatrix} e^{-\kappa \Delta t} \chi_t - \frac{\lambda_\chi}{\kappa}(1 - e^{-\kappa \Delta t}) \\ \xi_t + (\mu_\xi - \lambda_\xi)\Delta t \end{pmatrix} + L(\Delta t) Z_t, \qquad Z_t \sim \mathcal{N}(0, I_2),$$
where $L(\Delta t)$ is the lower-triangular Cholesky factor of the exact covariance matrix $\Sigma(\Delta t) = L(\Delta t) L(\Delta t)^\top$:
$$\Sigma_{11} = \frac{\sigma_\chi^2}{2\kappa}\bigl(1 - e^{-2\kappa \Delta t}\bigr), \quad \Sigma_{22} = \sigma_\xi^2 \Delta t, \quad \Sigma_{12} = \frac{\rho_{\chi\xi} \sigma_\chi \sigma_\xi}{\kappa}\bigl(1 - e^{-\kappa \Delta t}\bigr).$$
(For the $\kappa \to 0$ limit, Taylor expand $\frac{1 - e^{-u}}{u} = 1 - \frac{u}{2} + \frac{u^2}{6} - \frac{u^3}{24}$ to prevent $0/0$ cancellation.)

#### Exact Risk-Neutral Futures Curve Formula (Validation Anchor)
For maturity $\tau = T - t$, $F(t, T) = \mathbb{E}_t^{\mathbb{Q}}[S_T] = \exp\bigl(e^{-\kappa \tau}\chi_t + \xi_t + A(\tau)\bigr)$, where
$$A(\tau) = (\mu_\xi - \lambda_\xi)\tau - \frac{\lambda_\chi}{\kappa}(1 - e^{-\kappa \tau}) + \frac{1}{2}\left[\frac{\sigma_\chi^2}{2\kappa}(1 - e^{-2\kappa\tau}) + \sigma_\xi^2 \tau + 2\frac{\rho_{\chi\xi}\sigma_\chi\sigma_\xi}{\kappa}(1 - e^{-\kappa\tau})\right].$$
And for a European-style real option (exercise only at $T$), $\ln S_T \mid (\chi_0, \xi_0) \sim \mathcal{N}(m_T, v_T)$ gives an exact Black-76 analytical closed form for parity verification of the Monte Carlo simulator!

### 6.2 Longstaff-Schwartz (2001) Least-Squares Monte Carlo Algorithm
Given $M$ simulated paths (benchmark spec: $M = 50{,}000$, structured as $M/2$ antithetic pairs $(Z, -Z)$ for variance reduction) across exercise grid $0 = t_0 < t_1 < \dots < t_K = T$ ($\Delta t = T / K$, discount factor $df = e^{-r \Delta t}$):

1. **Forward simulation (parallelized via `std::thread::scope`):**
   Partition $M/2$ antithetic pairs across $W$ worker threads; thread $w$ uses RNG state jumped $w$ times from base seed, generating exact Gaussian transitions $(\chi_{m,k}, \xi_{m,k})$ and spot prices $S_{m,k} = \exp(\chi_{m,k} + \xi_{m,k})$.
2. **Terminal condition ($k = K$):**
   Set realized cashflow $Y_m = h(S_{m,K}, \chi_{m,K}, \xi_{m,K}) = \max(0, V_{\text{proj}}(\chi_{m,K}, \xi_{m,K}) - I)$ and stopping index $\tau_m = K$.
   For an investment option on a finite-lived or perpetual project, $V_{\text{proj}}(\chi, \xi)$ is evaluated analytically from the integrated risk-neutral futures curve $\int_0^{L_{\text{life}}} e^{-r s} \bigl[F(\chi, \xi; s) - C\bigr]\,ds$ via Gauss-Legendre quadrature (exact to $10^{-14}$!).
3. **Backward induction ($k = K-1, \dots, 1$):**
   - Discount cashflows one period: $Y_m \leftarrow df \cdot Y_m$.
   - Identify in-the-money paths $\mathcal{I}_k = \{m : h_{m,k} > 0\}$.
   - Standardize state regressors $(\tilde{\chi}, \tilde{\xi})$ on $\mathcal{I}_k$ to zero mean and unit standard deviation (preventing Vandermonde ill-conditioning!) and form basis matrix $\Psi_k \in \mathbb{R}^{|\mathcal{I}_k| \times P}$ using:
     - **2D Total-Degree Chebyshev / Power / Laguerre Polynomials** up to degree $d \in \{2, 3, 4\}$: for $d = 3$, $P = \binom{3+2}{2} = 10$ basis functions $\{1, \tilde{\chi}, \tilde{\xi}, \tilde{\chi}^2, \tilde{\chi}\tilde{\xi}, \tilde{\xi}^2, \tilde{\chi}^3, \tilde{\chi}^2\tilde{\xi}, \tilde{\chi}\tilde{\xi}^2, \tilde{\xi}^3\}$.
   - Solve $\hat{\beta}_k = \arg\min_\beta \|\Psi_k \beta - Y_{\mathcal{I}_k}\|_2$ via Householder QR decomposition ($O(|\mathcal{I}_k| P^2)$).
   - For each $m \in \mathcal{I}_k$, compute estimated continuation value $\hat{C}_{m,k} = \Psi_{m,k} \hat{\beta}_k$. If $h_{m,k} \ge \hat{C}_{m,k}$, exercise: set $Y_m \leftarrow h_{m,k}$, $\tau_m \leftarrow k$.
4. **Valuation & Out-of-Sample Bias Control:**
   - Discount final $Y_m$ to $t = 0$ and check immediate exercise at $t = 0$: $\hat{V}_0^{\text{IS}} = \max\bigl(h_0, \, \frac{1}{M} \sum_{m=1}^M df \cdot Y_m\bigr)$.
   - Compute antithetic pair averages $\bar{Y}_p = \frac{1}{2}(df \cdot Y_{2p} + df \cdot Y_{2p+1})$ ($p = 0, \dots, M/2 - 1$) and Welford standard error $\text{SE} = s_{\bar{Y}} / \sqrt{M/2}$ (exact DOF $M/2 - 1$).
   - **Out-of-sample (split-sample) validation:** Apply frozen regression coefficients $\{\hat{\beta}_k\}_{k=1}^{K-1}$ to an independent validation sample of $M_{\text{oos}}$ paths to obtain a strictly unbiased lower bound $\hat{V}_0^{\text{OOS}}$.
   - **Complexity:** $O(M K P^2 / W)$ wall-clock across $W$ cores. For $M = 50{,}000$, $K = 50$, $P = 10$, total flops $\approx 2.5 \times 10^8$, executing in $< 0.25$ s on multi-core Rust.

---

## 7. Salant (1976, JPE) OPEC Dominant-Firm Competitive-Fringe Equilibrium

### 7.1 Market Structure
Following Salant (1976, *Journal of Political Economy* 84(5), 1079–1093):
- **Dominant Cartel (OPEC):** Initial reserves $S_{C,0} > 0$, constant unit extraction cost $c_C \ge 0$, extraction path $q_C(t) \ge 0$.
- **Competitive Fringe (Non-OPEC):** Aggregate initial reserves $S_{F,0} > 0$, constant unit extraction cost $c_F \ge 0$, extraction path $q_F(t) \ge 0$, behaving as price takers.
- **Market demand:** $P(t) = P(Q(t))$ where $Q(t) = q_C(t) + q_F(t)$, discount rate $r > 0$. Supported demand: linear $P(Q) = a - b Q$ (optional backstop $\bar{P}_B < a$) and isoelastic $P(Q) = A Q^{-1/\epsilon}$ ($\epsilon > 1$) with backstop $\bar{P}_B$.

### 7.2 Open-Loop Cournot-Nash Equilibrium (OLNE)
In an Open-Loop Nash Equilibrium, the fringe takes $\{P(t)\}$ as given and the cartel takes $\{q_F(t)\}$ as given:
1. **Fringe necessary conditions:** There exists $\lambda_F \ge 0$ such that
   $$P(t) - c_F \le \lambda_F e^{rt} \quad \forall t \ge 0, \qquad \bigl[P(t) - c_F - \lambda_F e^{rt}\bigr] q_F(t) = 0, \qquad \int_0^\infty q_F(t)\,dt = S_{F,0}.$$
2. **Cartel necessary conditions:** There exists $\lambda_C \ge 0$ such that
   $$P(Q(t)) + q_C(t) P'(Q(t)) - c_C \le \lambda_C e^{rt} \quad \forall t \ge 0, \qquad \bigl[P(Q) + q_C P'(Q) - c_C - \lambda_C e^{rt}\bigr] q_C(t) = 0, \qquad \int_0^\infty q_C(t)\,dt = S_{C,0}.$$
3. **No-arbitrage price continuity:** $P(t)$ is continuous across any regime boundary $T_F$ (otherwise fringe producers would profitably reallocate extraction across $T_F$).

#### Exact Analytical / Semi-Closed-Form Solution (Linear Demand $P = a - bQ$, $c_C \le c_F$, No Backstop)
Define $\Delta = a - c_C > 0$ and $\Delta_F = a - 2 c_F + c_C > 0$. The equilibrium has two phases:
- **Phase I ($0 \le t \le T_F$, simultaneous extraction):**
  - Fringe Hotelling price: $P(t) = c_F + \lambda_F e^{rt}$.
  - Cartel supply: $q_C(t) = \frac{1}{b}\bigl[(c_F - c_C) + (\lambda_F - \lambda_C) e^{rt}\bigr]$.
  - Fringe supply: $q_F(t) = \frac{1}{b}\bigl[\Delta_F - (2\lambda_F - \lambda_C) e^{rt}\bigr]$.
- **Phase II ($T_F \le t \le T_C$, cartel monopoly post-fringe-exhaustion):**
  - $q_F(t) = 0$, $q_C(t) = \frac{1}{2b}\bigl[\Delta - \lambda_C e^{rt}\bigr]$, $P(t) = \frac{1}{2}\bigl(a + c_C + \lambda_C e^{rt}\bigr)$.
- **Boundary & exhaustion conditions:**
  1. Cartel exhaustion at $T_C$: $q_C(T_C) = 0 \implies \lambda_C = \Delta e^{-r T_C}$.
  2. Price continuity at $T_F$: $c_F + \lambda_F e^{r T_F} = \frac{1}{2}(a + c_C + \lambda_C e^{r T_F}) \implies 2\lambda_F - \lambda_C = \Delta_F e^{-r T_F}$, which simultaneously ensures $q_F(T_F^-) = 0$ and $q_C(T_F^-) = q_C(T_F^+)$! Hence:
     $$\lambda_F = \frac{1}{2}\bigl(\Delta_F e^{-r T_F} + \Delta e^{-r T_C}\bigr).$$
  3. Fringe exhaustion (exact decoupled scalar equation for $T_F$):
     $$g(T_F) \equiv T_F - \frac{1 - e^{-r T_F}}{r} = \frac{b S_{F,0}}{\Delta_F}.$$
  4. Cartel exhaustion (exact scalar equation for $T_C > T_F$ given $T_F$):
     $$\frac{\Delta}{2}(T_C - T_F) - \frac{\Delta}{2r}\bigl(1 - e^{-r T_C}\bigr) + \frac{\Delta_F}{2r}\bigl(1 - e^{-r T_F}\bigr) + (c_F - c_C) T_F = b S_{C,0}.$$
     (When $c_C = c_F = c$, this simplifies identically to $\frac{\Delta}{2}\bigl[T_C - T_F - \frac{e^{-r T_F} - e^{-r T_C}}{r}\bigr] = b S_{C,0}$.)
- **Key theoretical parity invariants (checked in unit tests to $< 10^{-9}$):**
  1. $0 < T_F < T_{\text{comp}} < T_C < T_{\text{mon}}$ (fringe exhausts strictly before the competitive exhaustion date; cartel extends horizon beyond competition).
  2. $P_{\text{comp}}(0) < P_{\text{Nash}}(0) < P_{\text{mon}}(0)$ (for $c_C = c_F$, proved by strict convexity of $u \mapsto e^{-r g^{-1}(u)}$).
  3. $\Pi_F^{\text{Nash}} > \Pi_F^{\text{comp}}$ and $\Pi_C^{\text{Nash}} > \Pi_C^{\text{comp}}$ (fringe free-rides on cartel's price umbrella; cartel still strictly gains over competition).
  4. Limit checks: $S_{F,0} \to 0 \implies$ exact pure monopoly; $S_{C,0} \to 0 \implies$ exact pure competition.

#### General Cost Orderings ($c_C > c_F$, Phase 0 Fringe-Only) & Backstop / Isoelastic Extensions
- **High-cost cartel ($c_C > c_F$):** If $c_F - c_C + \lambda_F - \lambda_C < 0$, Phase 0 occurs on $[0, T_0]$ with $q_C(t) = 0$, $q_F(t) = \frac{a - c_F - \lambda_F e^{rt}}{b}$, until $T_0 = \frac{1}{r}\ln\frac{c_C - c_F}{\lambda_F - \lambda_C}$, followed by Phase I $[T_0, T_F]$ and Phase II $[T_F, T_C]$. Solved as a $3 \times 3$ Newton system in $(T_0, T_F, T_C)$ (or $(T_F, T_C)$ when $T_0 = 0$).
- **Backstop price $\bar{P}_B < a$:** Cartel terminal condition changes to $P(T_C) = \bar{P}_B$ (so $\lambda_C = (2 \bar{P}_B - a - c_C) e^{-r T_C}$ when $2 \bar{P}_B > a + c_C$, or a limit-pricing Phase III where cartel holds $P(t) = \bar{P}_B$ identically until exhaustion).
- **Isoelastic demand ($P = A Q^{-1/\epsilon}, \epsilon > 1$) with backstop $\bar{P}_B$:** Solved via composite 16-point Gauss-Legendre quadrature on $[0, T_F]$ and $[T_F, T_C]$ inside a $2 \times 2$ damped Newton solver for $(T_F, T_C)$.

### 7.3 Discrete-Time Markov-Perfect (Feedback) Dynamic Cournot-Nash Equilibrium
To contrast open-loop commitment against time-consistent feedback strategies (Newbery 1981; Ulph & Folie 1980), we also specify a discrete-time $T$-period dynamic Cournot-Nash equilibrium on 2D reserve state space $(S_C, S_F) \in [0, S_{C,0}] \times [0, S_{F,0}]$:
- At period $t$, given continuation values $V_{C,t+1}(S_C', S_F')$ and $V_{F,t+1}(S_C', S_F')$ (where fringe is modeled as $N_F$ symmetric competitive firms or price-taking representative fringe taking $P_t = P(q_{C,t} + q_{F,t})$ as given):
  - Cartel best response:
    $$q_C^*(q_F) = \arg\max_{0 \le q_C \le S_C} \left\{ \bigl[P(q_C + q_F) - c_C\bigr] q_C \Delta t + \beta V_{C,t+1}(S_C - q_C, S_F - q_F) \right\}.$$
  - Competitive fringe Euler condition (price-taking marginal user cost $\lambda_{F,t} = \beta \frac{\partial V_{F,t+1}}{\partial S_F}$):
    $$P(q_C + q_F) - c_F = \beta \frac{\partial V_{F,t+1}}{\partial S_F}(S_C - q_C, S_F - q_F) \quad (\text{projected onto } q_F \in [0, S_F]).$$
- Solve the coupled stage-game fixed point $(q_C^*, q_F^*)$ at every 2D bilinear/Chebyshev grid node $(S_{C,i}, S_{F,j})$ via damped Gauss-Seidel / Newton iteration backward from $t = T - 1$ to $0$. Complexity: $O(T N_C N_F K_{\text{Nash}})$.

---

## 8. Empirical Calibration to Real Commodity Price Data

Given monthly nominal or real commodity price series $\{P_t\}_{t=0}^n$ with $\Delta t = 1/12$ year (sourced from the World Bank Commodity Price Data "Pink Sheet"), define $y_t = \ln P_t$ and log-returns $r_t = y_t - y_{t-1}$ ($t = 1, \dots, n$).

### 8.1 Geometric Brownian Motion (GBM) Exact MLE & Small-Sample Corrections
- Sample mean $\bar{r} = \frac{1}{n} \sum_{t=1}^n r_t$ (Neumaier sum).
- Unbiased sample variance (exact DOF $n - 1$): $s_r^2 = \frac{1}{n - 1} \sum_{t=1}^n (r_t - \bar{r})^2$ (Welford); Gaussian MLE variance $\hat{\sigma}_{r,\text{MLE}}^2 = \frac{n-1}{n} s_r^2$.
- Annualized estimators:
  $$\hat{\sigma} = \sqrt{\frac{s_r^2}{\Delta t}}, \qquad \hat{\alpha} = \frac{\bar{r}}{\Delta t} + \frac{1}{2} \hat{\sigma}^2,$$
  with exact asymptotic standard errors (accounting for the Itô $\frac{1}{2}\sigma^2$ Jacobian term):
  $$\operatorname{SE}(\hat{\sigma}) = \frac{\hat{\sigma}}{\sqrt{2(n - 1)}}, \qquad \operatorname{SE}(\hat{\alpha}) = \sqrt{\frac{\hat{\sigma}^2}{n \Delta t} + \frac{\hat{\sigma}^4}{2(n - 1)}}.$$
- Exact Gaussian log-likelihood (on log-returns): $\ell_{\text{GBM}} = -\frac{n}{2}\bigl[\ln(2\pi \hat{\sigma}_{r,\text{MLE}}^2) + 1\bigr]$, $\text{AIC} = 4 - 2\ell_{\text{GBM}}$, $\text{BIC} = 2\ln n - 2\ell_{\text{GBM}}$.

### 8.2 One-Factor Ornstein-Uhlenbeck (Schwartz 1997) Exact Gaussian AR(1) MLE
Discretizing $dy_t = \kappa(\theta - y_t)\,dt + \sigma\,dW_t$ exactly yields
$$y_t = c + \phi y_{t-1} + \varepsilon_t, \qquad \phi = e^{-\kappa \Delta t} \in (0, 1), \quad c = \theta(1 - \phi), \quad \sigma_\varepsilon^2 = \frac{\sigma^2}{2\kappa}(1 - \phi^2).$$
Closed-form conditional MLE (exact OLS on $y_t$ vs. $(1, y_{t-1})$):
$$\hat{\phi} = \frac{\sum_{t=1}^n (y_{t-1} - \bar{y}_{-})(y_t - \bar{y}_{+})}{\sum_{t=1}^n (y_{t-1} - \bar{y}_{-})^2}, \qquad \hat{c} = \bar{y}_{+} - \hat{\phi}\bar{y}_{-}, \qquad \hat{\sigma}_{\varepsilon,\text{MLE}}^2 = \frac{1}{n}\sum_{t=1}^n (y_t - \hat{c} - \hat{\phi} y_{t-1})^2.$$
- Exact DOF-adjusted residual variance: $s_\varepsilon^2 = \frac{n}{n - 2} \hat{\sigma}_{\varepsilon,\text{MLE}}^2$ (2 estimated mean parameters: $c, \phi$).
- Continuous-time parameter recovery (valid when $0 < \hat{\phi} < 1$; if $\hat{\phi} \ge 1$, return `HotellingError::NonStationaryProcess`):
  $$\hat{\kappa} = -\frac{\ln \hat{\phi}}{\Delta t}, \qquad \hat{\theta} = \frac{\hat{c}}{1 - \hat{\phi}}, \qquad \hat{\sigma} = \sqrt{\frac{2 \hat{\kappa} \hat{\sigma}_{\varepsilon,\text{MLE}}^2}{1 - \hat{\phi}^2}}, \qquad t_{1/2} = \frac{\ln 2}{\hat{\kappa}}.$$
- **Exact finite-sample AR(1) bias diagnostic (Marriott-Pope 1954 / Kendall 1954):** Report both MLE $\hat{\phi}$ and first-order bias-corrected $\hat{\phi}_{\text{MP}} = \hat{\phi} + \frac{1 + 3\hat{\phi}}{n}$ (clamped below $1$), since MLE of $\kappa$ is biased upward in finite samples.
- **Delta-method standard errors** from the exact observed Hessian of $\ell(\kappa, \theta, \sigma)$ (3 parameters: $\text{AIC} = 6 - 2\ell_{\text{OU}}$, $\text{BIC} = 3\ln n - 2\ell_{\text{OU}}$).

### 8.3 Two-Factor Schwartz-Smith (2000) State-Space Kalman Filter MLE
State vector $x_t = (\chi_t, \xi_t)^\top \in \mathbb{R}^2$, observation $y_t = \ln P_t \in \mathbb{R}$ (or $m$-vector of futures log-prices):
$$x_t = d + T x_{t-1} + \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q), \qquad y_t = H x_t + \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, R_{\text{obs}}),$$
with $T = \operatorname{diag}(e^{-\kappa \Delta t}, 1)$, $d = (0, \mu_\xi \Delta t)^\top$, $Q = \Sigma(\Delta t)$ from Section 6.1, $H = [1, 1]$ for spot-only observations, and measurement variance $R_{\text{obs}} = \sigma_{\text{obs}}^2 \ge 0$.

- **Initialization (partially diffuse prior for non-stationary $\xi_0$):**
  Set $x_{0|0} = (0, y_0)^\top$ and $P_{0|0} = \operatorname{diag}\!\bigl(\frac{\sigma_\chi^2}{2\kappa}, \, \sigma_{\text{init}}^2\bigr)$ (or exact diffuse initialization on $t = 1$ with $\xi_1 \mid y_0$ centered at $y_0$).
- **Numerically stable Kalman recursion ($t = 1, \dots, n$):**
  $$\begin{aligned}
  x_{t|t-1} &= d + T x_{t-1|t-1}, & P_{t|t-1} &= T P_{t-1|t-1} T^\top + Q, \\
  v_t &= y_t - H x_{t|t-1}, & F_t &= H P_{t|t-1} H^\top + R_{\text{obs}}, \\
  K_t &= P_{t|t-1} H^\top F_t^{-1}, & x_{t|t} &= x_{t|t-1} + K_t v_t, \\
  P_{t|t} &= (I_2 - K_t H) P_{t|t-1} (I_2 - K_t H)^\top + K_t R_{\text{obs}} K_t^\top \quad \text{(Joseph form, guaranteed PSD!)}.
  \end{aligned}$$
- **Log-likelihood:** $\ell(\Theta) = -\frac{1}{2}\sum_{t=1}^n \bigl[\ln(2\pi) + \ln F_t + v_t^2 / F_t\bigr]$ (summed via Neumaier summation).
- **Identification note:** From a single spot price series $\{y_t\}$, the five physical dynamics parameters $(\kappa, \mu_\xi, \sigma_\chi, \sigma_\xi, \rho_{\chi\xi})$ plus measurement noise $\sigma_{\text{obs}}$ are identified via the autocovariance structure of $\Delta y_t$ (an ARMA(1,1) process). The risk premia $(\lambda_\chi, \lambda_\xi)$ are not identified from spot prices alone and require either futures-curve observations or explicit user-supplied convenience yield / Sharpe ratio assumptions.
- **Optimization & Inference:** Unconstrained parameter transform $\vartheta = (\ln \kappa, \mu_\xi, \ln \sigma_\chi, \ln \sigma_\xi, \operatorname{atanh}(\rho_{\chi\xi}), \ln \sigma_{\text{obs}})$ maximized via Nelder-Mead simplex followed by BFGS quasi-Newton polish; standard errors via central-difference Hessian inversion + optional Politis-Romano (1994) stationary block bootstrap (expected block length $L_b = \lceil n^{1/3} \rceil$) preserving serial correlation.

---

## 9. Edge Cases, Input Validation, and Algorithmic Complexity

### 9.1 Mandatory Input Validation & Edge Cases
Every public solver validates inputs before allocating buffers and returns `Result<T, HotellingError>` (never panicking):
- Strictly positive parameters: $r > 0, \rho > 0, \delta > 0, \sigma > 0, S_0 > 0, T > 0, \Delta t > 0, a > 0, b > 0, I > 0$; NaN/Inf rejected immediately.
- Economic feasibility guards: $c_0 < a$ (otherwise optimal extraction is $q \equiv 0$ immediately); backstop $\bar{P}_B > c_0$; monopoly isoelastic $\epsilon > 1$; correlation $|\rho_{\chi\xi}| < 1$ (strictly positive definite $\Sigma(\Delta t)$).
- Hysteresis degeneracy: $I + E \le 0$ rejected (arbitrage loop); if mothballing is dominated ($P_A^* \ge P_M^*$), explicitly flag `mothballing_active = false` and return the exact direct-abandonment solution rather than diverging.
- PDE boundary safety: enforce $x_{\min} < \ln P^* < x_{\max}$ with automatic domain diagnostic warning if free boundary touches grid walls.
- Singular matrices / non-convergence: return `HotellingError::SingularMatrix`, `HotellingError::ConvergenceFailure`, or `HotellingError::DomainError` with exact iteration count and residual norm.

### 9.2 Algorithmic Complexity Summary

| Algorithm | Module | State / Problem Size | Time Complexity | Space Complexity | Parity Target |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Hotelling closed-form & Newton | `hotelling` | 1D scalar | $O(K_{\text{Newt}})$ ($\le 10$ iters) | $O(N_t)$ | $\le 10^{-14}$ (spec $10^{-9}$) |
| Hotelling finite-horizon VFI | `hotelling` | $T$ periods, $N_S$ stock nodes | $O(T N_S \log(1/\varepsilon_q))$ | $O(T N_S)$ | $\le 10^{-6}$ (grid) / $10^{-9}$ (Cheb) |
| Hotelling Chebyshev collocation | `hotelling` | $N$ Chebyshev nodes | $O(K_{\text{Newt}} N^3)$ | $O(N^2)$ | $\le 10^{-9}$ |
| Pindyck 4D Pontryagin BVP | `pindyck` | $N_t$ RK4 steps, 4 states | $O(K_{\text{Newt}} N_t)$ | $O(N_t)$ | $\le 10^{-9}$ |
| Pindyck 2D Chebyshev VFI | `pindyck` | $N_R \times N_X$ tensor grid | $O(K_{\text{VFI}} N_R N_X (N_R + N_X))$ | $O(N_R N_X)$ | $\le 10^{-6}$ |
| Dixit-Pindyck analytical GBM (1–4 triggers) | `real_options` | 1–3 log-triggers | $O(K_{\text{Newt}})$ ($\le 12$ iters) | $O(1)$ | $\le 10^{-13}$ (spec $10^{-9}$) |
| Crank-Nicolson free-boundary PDE | `pde` | $N_x \times N_\tau$ ($200 \times 1000$) | $O(N_\tau N_x)$ (BS) / $O(N_\tau N_x K_{\text{PSOR}})$ | $O(N_x)$ | $\le 10^{-9}$ (steady-state) / $O(\Delta x^2 + \Delta \tau^2)$ |
| 2-Factor Schwartz-Smith LSMC | `lsmc` | $M = 50{,}000$, $K$ steps, $P$ basis | $O(M K P^2 / W_{\text{threads}})$ | $O(M K)$ | Within $2\times$ MC SE / exact European |
| Salant OPEC-fringe OLNE | `salant` | 2–3 phase times $(T_0, T_F, T_C)$ | $O(K_{\text{Newt}})$ (linear) / $O(K_{\text{Newt}} N_q)$ | $O(N_t)$ | $\le 10^{-12}$ (spec $10^{-9}$) |
| Salant discrete-time MPNE | `salant` | $T \times N_C \times N_F$ grid | $O(T N_C N_F K_{\text{Nash}})$ | $O(N_C N_F)$ | Policy residual $\le 10^{-8}$ |
| Calibration (GBM / OU / 2F Kalman) | `calibration` | $n$ monthly obs ($n \approx 800$) | $O(n)$ (GBM/OU) / $O(K_{\text{opt}} n)$ (KF) | $O(n)$ | Exact MLE / analytical score $< 10^{-9}$ |

---

## 10. Academic References

1. **Hotelling, H. (1931).** "The Economics of Exhaustible Resources." *Journal of Political Economy*, 39(2), 137–175.
2. **Salant, S. W. (1976).** "Exhaustible Resources and Industrial Structure: A Nash-Cournot Approach to the World Oil Market." *Journal of Political Economy*, 84(5), 1079–1093.
3. **Pindyck, R. S. (1978).** "The Optimal Exploration and Production of Nonrenewable Resources." *Journal of Political Economy*, 86(5), 841–861.
4. **Dixit, A. K., & Pindyck, R. S. (1994).** *Investment under Uncertainty*. Princeton University Press, Princeton, NJ.
5. **Dixit, A. K. (1989).** "Entry and Exit Decisions under Uncertainty." *Journal of Political Economy*, 97(3), 620–638.
6. **Brennan, M. J., & Schwartz, E. S. (1977).** "The Valuation of American Put Options." *Journal of Finance*, 32(2), 449–462.
7. **Brennan, M. J., & Schwartz, E. S. (1985).** "Evaluating Natural Resource Investments." *Journal of Business*, 58(2), 135–157.
8. **McDonald, R., & Siegel, D. (1986).** "The Value of Waiting to Invest." *Quarterly Journal of Economics*, 101(4), 707–727.
9. **Schwartz, E. S. (1997).** "The Stochastic Behavior of Commodity Prices: Implications for Valuation and Hedging." *Journal of Finance*, 52(3), 923–973.
10. **Schwartz, E. S., & Smith, J. E. (2000).** "Short-Term Variations and Long-Term Dynamics in Commodity Prices." *Management Science*, 46(7), 893–911.
11. **Longstaff, F. A., & Schwartz, E. S. (2001).** "Valuing American Options by Simulation: A Simple Least-Squares Approach." *Review of Financial Studies*, 14(1), 113–147.
12. **Heal, G. (1976).** "The Relationship between Price and Extraction Cost for a Resource with a Backstop Technology." *Bell Journal of Economics*, 7(2), 371–378.
13. **Stiglitz, J. E. (1976).** "Monopoly and the Rate of Extraction of Exhaustible Resources." *American Economic Review*, 66(4), 655–661.
14. **Newbery, D. M. G. (1981).** "Oil Prices, Cartels, and the Problem of Dynamic Inconsistency." *Economic Journal*, 91(363), 617–646.
15. **Judd, K. L. (1998).** *Numerical Methods in Economics*. MIT Press, Cambridge, MA.
16. **Miranda, M. J., & Fackler, P. L. (2002).** *Applied Computational Economics and Finance*. MIT Press, Cambridge, MA.
17. **Politis, D. N., & Romano, J. P. (1994).** "The Stationary Bootstrap." *Journal of the American Statistical Association*, 89(428), 1303–1313.
18. **Neumaier, A. (1974).** "Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen." *Zeitschrift für Angewandte Mathematik und Mechanik*, 54(1), 39–51.
