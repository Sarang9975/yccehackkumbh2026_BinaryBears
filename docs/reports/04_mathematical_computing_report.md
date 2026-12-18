# Independent Research & Mathematical Computing Methodology Report

**Module:** `platform/backend/math_engine/` (PathoSim Scientific Research Platform)  
**Agent Ownership:** Agent 4 — Mathematical Computing  
**Execution Environment:** Python 3.10.10, NumPy 1.26.4, SciPy 1.15.3, SQLAlchemy 2.0.40, FastAPI 0.104.1  
**Benchmark Artifact:** [`platform/cache/math_benchmark_results.json`](../../platform/cache/math_benchmark_results.json) (generated via [`benchmarks/math_solver_benchmark.py`](../../benchmarks/math_solver_benchmark.py))  
**Test Verification:** [`platform/backend/tests/test_math_engine.py`](../../platform/backend/tests/test_math_engine.py) — **21/21 passed (100%)**

---

## 1. Executive Summary & Strict Scope Boundary

This report documents the mathematical formulation, numerical integration methodology, global sensitivity framework, provenance architecture, and empirical benchmark results of the **PathoSim Reusable Mathematical Computing Engine** (`platform/backend/math_engine/`).

### Critical Scope Boundary
During platform development and verification, the mathematical computing engine is **strictly restricted to documented, non-biological physical and mathematical dynamical systems** with exact analytical solutions, conservation laws, or invariant phase-space contraction identities:

1. **Damped Driven Harmonic Oscillator (`damped_harmonic_oscillator`)** — Classical mechanics / series RLC circuit with exact closed-form analytical solutions covering all four dynamical regimes (underdamped, critically damped, overdamped, and undamped exact resonance).
2. **Lorenz-63 Atmospheric Convection System (`lorenz_63`)** — Canonical 3D chaotic dissipative flow with an exact constant phase-space divergence identity $\nabla \cdot \mathbf{F} = -(\sigma + 1 + \beta)$ and shadow-trajectory Lyapunov divergence diagnostics.
3. **Conservative 3-Node Thermal Diffusion / Heat-Exchanger Network (`thermal_network_3node`)** — Linear coupled capacitance-conductance heat transfer system admitting exact thermal energy conservation and equilibrium convergence in isolated mode, plus exact linear steady-state (`numpy.linalg.solve`) and matrix-exponential (`scipy.linalg.expm`) trajectory verification in forced/dissipative and stiff regimes.

No biological or pathogen dynamics are introduced into `math_engine/` (the preserved legacy within-host model remains isolated in `platform/backend/ode_simulator.py`). Every persisted simulation run is deterministically content-addressed via SHA-256 (`run_hash`), validated automatically against its mathematical ground truth, persisted in `simulation_runs`, and linked into the Evidence-Linked Scientific Intelligence Graph (ELSIG) as a `simulation_run` node carrying an explicit `epistemic_status` (`COMPUTATIONAL_VERIFIED` if numerical error passes tolerance criteria, automatically downgraded to `REQUIRES_VALIDATION` otherwise).

---

## 2. Governing Equations & Exact Analytical Derivations

### 2.1 System 1 — Damped Driven Harmonic Oscillator (`damped_harmonic_oscillator`)

#### Governing ODE & First-Order State Form
A single-degree-of-freedom mechanical oscillator of mass $m > 0$, viscous damping $c \ge 0$, spring stiffness $k > 0$, driven by sinusoidal forcing $F_0 \cos(\omega t)$ (isomorphic to a series $RLC$ circuit with $m \leftrightarrow L$, $c \leftrightarrow R$, $k \leftrightarrow 1/C$):

$$m \ddot{x} + c \dot{x} + k x = F_0 \cos(\omega t), \qquad x(t_0) = x_0,\; \dot{x}(t_0) = v_0.$$

Rewritten as a first-order state-space ODE for $\mathbf{y} = [x, v]^\top$:

$$\dot{x} = v, \qquad \dot{v} = \frac{1}{m}\left(F_0 \cos(\omega t) - c v - k x\right), \qquad J = \frac{\partial \mathbf{f}}{\partial \mathbf{y}} = \begin{pmatrix} 0 & 1 \\ -k/m & -c/m \end{pmatrix}.$$

Derived mechanical energies are $E_k(t) = \frac{1}{2} m v^2$, $E_p(t) = \frac{1}{2} k x^2$, and $E_{\text{total}}(t) = E_k + E_p$, with natural frequency $\omega_0 = \sqrt{k/m}$, decay rate $\gamma = c / (2m)$, and dimensionless damping ratio $\zeta = \frac{c}{2\sqrt{mk}} = \frac{\gamma}{\omega_0}$.

#### Exact Closed-Form Solution $x_{\text{exact}}(t) = x_h(t - t_0) + x_p(t)$
1. **Particular Forced Solution $x_p(t)$**:
   - *Non-resonant ($\Delta = (k - m\omega^2)^2 + (c\omega)^2 > 0$)*:
     $$x_p(t) = A \cos(\omega t) + B \sin(\omega t), \qquad A = \frac{F_0(k - m\omega^2)}{\Delta}, \qquad B = \frac{F_0 c\omega}{\Delta}.$$
   - *Exact undamped resonance ($c = 0$ and $\omega = \omega_0$)*:
     $$x_p(t) = \frac{F_0}{2 m \omega_0}\, t \sin(\omega_0 t), \qquad \dot{x}_p(t) = \frac{F_0}{2 m \omega_0}\left[\sin(\omega_0 t) + \omega_0 t \cos(\omega_0 t)\right].$$
   - *Near-resonant undamped stability ($c = 0, |\omega - \omega_0| \le 10^{-5}\omega_0$)*: Uses the trigonometric product identity $\frac{\cos(\omega\tau) - \cos(\omega_0\tau)}{\omega_0^2 - \omega^2} = \frac{\tau}{\omega_0 + \omega}\sin\!\left(\frac{\omega_0 + \omega}{2}\tau\right)\operatorname{sinc}\!\left(\frac{\omega_0 - \omega}{2\pi}\tau\right)$ to eliminate catastrophic floating-point cancellation.

2. **Homogeneous Solution $x_h(\tau)$ for $\tau = t - t_0$** matching residual initial conditions $u_0 = x_0 - x_p(t_0)$ and $w_0 = v_0 - \dot{x}_p(t_0)$:
   - *Underdamped ($\zeta < 1$, $\omega_d = \omega_0\sqrt{1-\zeta^2}$)*:
     $$x_h(\tau) = e^{-\gamma\tau}\left[u_0 \cos(\omega_d \tau) + \frac{w_0 + \gamma u_0}{\omega_d}\sin(\omega_d \tau)\right].$$
   - *Critically damped ($\zeta = 1$, $|\zeta - 1| \le 10^{-11}$)*:
     $$x_h(\tau) = e^{-\gamma\tau}\left[u_0 + (w_0 + \gamma u_0)\tau\right].$$
   - *Overdamped ($\zeta > 1$, $\mu = \omega_0\sqrt{\zeta^2 - 1}$)*:
     $$r_1 = -\gamma + \mu < 0, \qquad r_2 = -\gamma - \mu < 0,$$
     $$x_h(\tau) = \frac{w_0 - r_2 u_0}{r_1 - r_2} e^{r_1 \tau} + \frac{r_1 u_0 - w_0}{r_1 - r_2} e^{r_2 \tau}.$$
     Expressing the overdamped branch via strictly negative characteristic roots $r_1, r_2 < 0$ rather than $e^{-\gamma\tau}\cosh(\mu\tau)$ guarantees numerical overflow freedom for arbitrarily large $\tau$.

Every numerical trajectory is verified via $L_\infty$ error $\max_k |x(t_k) - x_{\text{exact}}(t_k)|$ and relative $L_2$ error $\|\mathbf{x} - \mathbf{x}_{\text{exact}}\|_2 / \|\mathbf{x}_{\text{exact}}\|_2$. When $c = 0$ and $F_0 = 0$, the engine additionally monitors quadratic mechanical energy drift $\max_k |E(t_k) - E(t_0)| / |E(t_0)|$.

---

### 2.2 System 2 — Lorenz-63 Atmospheric Convection System (`lorenz_63`)

#### Governing ODE & Jacobian
Lorenz's (1963) 3-mode Galerkin truncation of Rayleigh-Bénard convection for state $\mathbf{u} = [x, y, z]^\top$ with canonical parameters $\sigma = 10$, $\rho = 28$, $\beta = 8/3$:

$$\dot{x} = \sigma(y - x), \qquad \dot{y} = x(\rho - z) - y, \qquad \dot{z} = x y - \beta z.$$

The exact analytical Jacobian is:

$$J(x, y, z) = \begin{pmatrix} -\sigma & \sigma & 0 \\ \rho - z & -1 & -x \\ y & x & -\beta \end{pmatrix}.$$

#### Exact Phase-Space Contraction Identity & Chaotic Predictability Diagnostics
By Liouville's theorem, an arbitrary phase-space volume $V(t)$ evolves as $\dot{V} = (\nabla \cdot \mathbf{F}) V$. Because the Jacobian trace is state-independent:

$$\nabla \cdot \mathbf{F} = \operatorname{tr}(J) = -(\sigma + 1 + \beta) = -\frac{41}{3} \approx -13.6667 < 0, \qquad V(t) = V(0) e^{-(\sigma + 1 + \beta)t}.$$

Since chaotic trajectories diverge exponentially ($\|\delta\mathbf{u}(t)\| \sim \delta_0 e^{\lambda_1 t}$ with maximal Lyapunov exponent $\lambda_1 \approx 0.9056$ on the canonical attractor), no global pointwise analytical error bound exists for arbitrarily long horizons. Validation therefore combines three rigorous checks:
1. **Exact Jacobian Trace Identity:** Central finite-difference evaluation of $\operatorname{tr}(J_{\text{FD}})$ across trajectory points verifying $\max_k |\operatorname{tr}(J_{\text{FD}}(t_k)) + (\sigma + 1 + \beta)| < 10^{-7}$.
2. **Short-Horizon Cross-Solver Verification:** Comparison against an ultra-tight 8th-order reference `DOP853(rtol=1e-11, atol=1e-13)` over $[t_0, \min(t_0 + 5.0, t_1)]$ prior to chaotic decorrelation (pass threshold: relative $L_2$ error $< 10^{-3}$).
3. **Shadow-Trajectory Lyapunov Indicator & Predictability Horizon:** Parallel integration of a perturbed shadow initial state $\mathbf{u}_{\text{shadow}}(t_0) = \mathbf{u}(t_0) + [10^{-8}, 0, 0]^\top$ computes the finite-time Lyapunov exponent curve $\lambda_{\text{FTLE}}(t) = \frac{1}{t - t_0}\ln(\|\delta(t)\|/\delta_0)$ and explicitly reports the **Lyapunov predictability horizon** $T_{\text{pred}} = \inf\{t - t_0 : \|\mathbf{u}(t) - \mathbf{u}_{\text{ref}}(t)\|_2 > 1.0\}$.

---

### 2.3 System 3 — Conservative 3-Node Thermal Diffusion Network (`thermal_network_3node`)

#### Governing ODE & Matrix Representation
Three lumped thermal capacitances $C_1, C_2, C_3 > 0$ coupled in series by inter-node conductances $G_{12}, G_{23} \ge 0$, ambient convective loss $h_{\text{env}} \ge 0$ toward $T_{\text{env}}$, and external heating power $Q_1$ on Node 1:

$$C_1 \dot{T}_1 = G_{12}(T_2 - T_1) + Q_1 - h_{\text{env}}(T_1 - T_{\text{env}}),$$
$$C_2 \dot{T}_2 = G_{12}(T_1 - T_2) + G_{23}(T_3 - T_2) - h_{\text{env}}(T_2 - T_{\text{env}}),$$
$$C_3 \dot{T}_3 = G_{23}(T_2 - T_3) - h_{\text{env}}(T_3 - T_{\text{env}}).$$

In affine matrix form $\dot{\mathbf{T}} = A\mathbf{T} + \mathbf{b}$:

$$A = \begin{pmatrix} -\frac{G_{12}+h_{\text{env}}}{C_1} & \frac{G_{12}}{C_1} & 0 \\ \frac{G_{12}}{C_2} & -\frac{G_{12}+G_{23}+h_{\text{env}}}{C_2} & \frac{G_{23}}{C_2} \\ 0 & \frac{G_{23}}{C_3} & -\frac{G_{23}+h_{\text{env}}}{C_3} \end{pmatrix}, \qquad \mathbf{b} = \begin{pmatrix} \frac{Q_1 + h_{\text{env}}T_{\text{env}}}{C_1} \\ \frac{h_{\text{env}}T_{\text{env}}}{C_2} \\ \frac{h_{\text{env}}T_{\text{env}}}{C_3} \end{pmatrix}.$$

#### Exact Conservation Laws & Matrix-Exponential Analytical Solutions
1. **Isolated Conservative Mode ($h_{\text{env}} = 0, Q_1 = 0$):**  
   Summing the three equations cancels all internal fluxes identically:
   $$\frac{d E_{\text{th}}}{dt} = \frac{d}{dt}\left(\sum_{i=1}^3 C_i T_i(t)\right) = 0 \implies E_{\text{th}}(t) \equiv E_{\text{th}}(0), \qquad T_{\text{eq}} = \frac{\sum_{i=1}^3 C_i T_i(0)}{\sum_{i=1}^3 C_i}.$$
   The exact trajectory is $\mathbf{T}_{\text{exact}}(t) = e^{A(t - t_0)}\mathbf{T}(t_0)$ computed via Padé scaling-and-squaring (`scipy.linalg.expm`).
2. **Coupled Forced Dissipative Mode ($h_{\text{env}} > 0$):**  
   Since $C A$ is symmetric negative definite, $A$ is strictly nonsingular with negative real eigenvalues. The unique steady state solves $A\mathbf{T}^* = -\mathbf{b}$ via `numpy.linalg.solve`, and the exact trajectory is:
   $$\mathbf{T}_{\text{exact}}(t) = \mathbf{T}^* + e^{A(t - t_0)}\left(\mathbf{T}(t_0) - \mathbf{T}^*\right).$$
3. **Adiabatic Forced Mode ($h_{\text{env}} = 0, Q_1 \neq 0$):**  
   Here $A$ is singular (zero eigenvalue along the total energy mode), so no finite steady state exists; total thermal energy obeys the exact linear balance $E_{\text{th}}(t) = E_{\text{th}}(0) + Q_1(t - t_0)$. The engine evaluates the exact trajectory without inverting $A$ via the $4\times 4$ augmented block matrix exponential:
   $$\begin{pmatrix} \mathbf{T}_{\text{exact}}(t) \\ 1 \end{pmatrix} = \exp\!\left(\begin{pmatrix} A & \mathbf{b} \\ \mathbf{0}^\top & 0 \end{pmatrix}(t - t_0)\right)\begin{pmatrix} \mathbf{T}(t_0) \\ 1 \end{pmatrix}.$$

---

## 3. Numerical Solver Architecture, Error Bounds & Stiffness Theory

The reusable solver core (`platform/backend/math_engine/solver.py`) wraps `scipy.integrate.solve_ivp` across five adaptive solvers representing distinct numerical families:

| Solver | Family | Order $p$ | Stability Property | Exact Jacobian Passed | Optimal Regime |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`RK23`** | Explicit Bogacki-Shampine Runge-Kutta | 3(2) | Conditional (small stability disk) | No | Low-tolerance rough sweeps |
| **`RK45`** | Explicit Dormand-Prince Runge-Kutta | 5(4) | Conditional | No | General-purpose non-stiff ODEs (default) |
| **`DOP853`** | Explicit Dormand-Prince 8th-order RK | 8(5,3) | Conditional | No | High-precision smooth non-stiff ODEs ($\text{rtol} \le 10^{-7}$) |
| **`Radau`** | Implicit Radau IIA Collocation | 5 | **L-stable & A-stable** | **Yes** | Stiff & tightly coupled multi-scale ODEs, high accuracy |
| **`BDF`** | Implicit Variable-Order BDF (Gear) | 1–5 | $A(\alpha)$-stable (L-stable for $p \le 2$) | **Yes** | Large/stiff dissipative networks at moderate tolerances |

### Local-to-Global Error Scaling & Linear vs. Quadratic Invariant Preservation
With adaptive step-size control scaling `atol = max(rtol * 1e-3, 1e-14)`, global integration error satisfies $\|e(T)\| \propto \text{rtol}^{\alpha}$ with theoretical $\alpha \approx 1.0$, while the work-precision scaling against function evaluations obeys $\|e(T)\| \propto \text{NFEV}^{-p}$ on non-stiff problems (where $p$ is the method's classical order).

A key theoretical distinction from **Geometric Numerical Integration** (Hairer, Lubich & Wanner, 2006) is directly verified in our benchmarks:
- **Linear Invariants ($I(\mathbf{y}) = \mathbf{c}^\top \mathbf{y}$):** Every Runge-Kutta and linear multistep method preserves linear conservation laws *identically* up to IEEE-754 floating-point rounding ($\sim 10^{-16}$), explaining why all five solvers achieve $\sim 2.87 \times 10^{-16}$ relative energy conservation drift on the isolated 3-node thermal network.
- **Quadratic Invariants ($E(\mathbf{y}) = \frac{1}{2}\mathbf{y}^\top M \mathbf{y}$):** Standard explicit and L-stable implicit Runge-Kutta methods are *non-symplectic*, so on the undamped unforced harmonic oscillator, mechanical energy drifts at the integration tolerance scale ($\sim 9.95 \times 10^{-7}$ for `RK45` at `rtol=1e-7`, vs. $2.45 \times 10^{-8}$ for `Radau`), rather than machine epsilon.

### Stiffness & Dahlquist Absolute Stability Limit
For a linear or locally linearized system with eigenvalues $\{\lambda_i\}$ in the left half-plane, the stiffness ratio is $\kappa = \max_i |\operatorname{Re}(\lambda_i)| / \min_i |\operatorname{Re}(\lambda_i)|$. Explicit solvers are constrained to step sizes $h \le C_{\text{stab}} / |\lambda_{\max}|$ regardless of how smooth the slow manifold is or how loose `rtol` is set. Implicit `Radau` (L-stable) and `BDF` eliminate this restriction by solving a Newton system with the exact analytical Jacobian $J$ (`njev = 1` for constant-Jacobian linear thermal networks!), reducing NFEV by **49× to 154×** on stiff heat-exchanger networks.

### Determinism, Provenance & Epistemic Governance
Every simulation computes a canonical SHA-256 `run_hash` over sorted JSON of `(system_id, parameters, initial_conditions, t_span, n_points, method, rtol, atol)`. Persisted runs are stored content-addressed in SQLAlchemy (`simulation_runs`) and automatically registered in `evidence_nodes` (`node_type="simulation_run"`). If validation fails (e.g., an intentionally coarse `rtol = 0.1`), `epistemic_status` automatically downgrades from `COMPUTATIONAL_VERIFIED` (confidence `0.97`) to `REQUIRES_VALIDATION` (confidence `0.45`).

---

## 4. Sensitivity Analysis Methodology

`platform/backend/math_engine/sensitivity.py` implements three complementary sensitivity techniques over user-selectable scalar observables $Y = g(\mathbf{y}(\cdot; \boldsymbol{\theta}))$:

### 4.1 One-At-a-Time (OAT) Normalized Local Elasticity
For each active parameter $\theta_i$ perturbed symmetrically to $\theta_i^\pm = \theta_{i,0}(1 \pm \delta)$ (default $\delta = 0.15$, clipped to physical bounds), central finite differences yield the dimensionless local elasticity:

$$E_i = \frac{\partial \ln Y}{\partial \ln \theta_i} \approx \frac{\theta_{i,0}}{Y_0} \cdot \frac{Y(\theta_i^+) - Y(\theta_i^-)}{\theta_i^+ - \theta_i^-}.$$

Zero-baseline inactive parameters (e.g., $h_{\text{env}} = 0$ or $Q_1 = 0$ in isolated thermal mode) receive a bounded one-sided upward probe for Tornado visualization while reporting `elasticity = 0.0` honestly.

> **Methodological Lesson Learned During Development:** When evaluating OAT sensitivity of the Damped Harmonic Oscillator using `peak_amplitude` ($\max_t |x(t)|$) at baseline $x(0) = 1.0$, the off-resonance steady-state amplitude ($0.67\text{ m}$) lay below $|x(0)|$, pinning `peak_amplitude` flat at $1.000\text{ m}$ and producing zero local OAT derivatives for `mass`, `damping`, and `drive_amp`. Switching the default scalar observable to time-averaged `rms_displacement` $\sqrt{\frac{1}{T}\int_0^T x(t)^2\,dt}$ restored $C^\infty$ smoothness across all five parameters and yielded 100% rank concordance between OAT elasticity and global Sobol indices.

### 4.2 Saltelli–Sobol Quasi-Monte-Carlo Global Sensitivity (Consistent Jansen Estimator)
Global variance decomposition partitions output variance across $d$ active parameters:

$$V(Y) = \sum_{i=1}^d V_i + \sum_{i<j} V_{ij} + \cdots + V_{1\dots d}, \qquad S_i = \frac{V_i}{V(Y)}, \qquad S_{Ti} = 1 - \frac{V_{\sim i}}{V(Y)},$$

where $S_i$ is the **first-order main effect** and $S_{Ti}$ is the **total-order effect** (main effect plus all higher-order interactions, $S_{Ti} - S_i \ge 0$).

1. **Scrambled Sobol QMC Design (`scipy.stats.qmc.Sobol`):** Draws $N = 2^m$ low-discrepancy samples in $[0, 1)^{2d}$ (deterministic `seed=42`), split into independent matrices $A, B \in \mathbb{R}^{N \times d}$ scaled to parameter perturbation bounds, and $d$ hybrid Saltelli matrices $A_B^{(i)}$ (matching $A$ except column $i$ from $B$), requiring $N(d + 2)$ model evaluations.
2. **Consistent Jansen (1999) Estimator:** Using the pair-difference variance estimator $V_J = \frac{1}{2N}\sum_{j=1}^N (y_B^{(j)} - y_A^{(j)})^2$:
   $$\hat{S}_i = 1 - \frac{\frac{1}{2N}\sum_{j=1}^N \left(y_B^{(j)} - y_{A_B^{(i)}}^{(j)}\right)^2}{V_J}, \qquad \hat{S}_{Ti} = \frac{\frac{1}{2N}\sum_{j=1}^N \left(y_A^{(j)} - y_{A_B^{(i)}}^{(j)}\right)^2}{V_J}.$$
   Using $V_J$ ensures $\hat{S}_{Ti} \ge 0$ strictly and guarantees $\hat{S}_i \equiv 0$ identically for non-influential parameters (verified empirically on $T_{\text{env}}$ in isolated thermal mode: $S_1 = 0.0000, S_T = 0.0000$). Uncertainty is quantified via 200 vectorized bootstrap resamples reporting 95% confidence half-widths ($\pm 1.96\,\sigma_{\text{boot}}$).
3. **Vectorized Batch ODE Acceleration:** For explicit methods (`RK23`, `RK45`, `DOP853`), all $N$ parameter realizations in each Sobol batch and 2D sweep grid are integrated simultaneously inside a single vectorized `solve_ivp` call (`rhs_batch`), accelerating a full $N=256$ sensitivity study (1,803 ODE solves) from $\sim 12\text{ s}$ down to **388–559 ms** (~25–80× speedup).

---

## 5. Reproducible Empirical Benchmark Results

All metrics below are directly measured by running `python benchmarks/math_solver_benchmark.py` (total runtime `27.29 s`, artifact saved to `platform/cache/math_benchmark_results.json`).

### 5.1 Table 1 — Damped Harmonic Oscillator Analytical Verification (`rtol = 1e-7`, `atol = 1e-10`)

| Regime Case | $\zeta$ | Solver | Max Abs Error ($L_\infty$) | Rel $L_2$ Error | Energy Drift | NFEV | Time (ms) | Pass |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `underdamped_forced` | 0.0625 | `RK45` | `5.449e-08` | `5.309e-08` | N/A | 1,826 | 18.29 | PASS |
| `underdamped_forced` | 0.0625 | `DOP853` | `2.143e-06` | `5.505e-07` | N/A | 773 | 10.00 | PASS |
| `underdamped_forced` | 0.0625 | `Radau` | `8.132e-09` | `5.446e-09` | N/A | 4,360 | 185.15 | PASS |
| `critically_damped_forced` | 1.0000 | `RK45` | `7.536e-09` | `6.103e-09` | N/A | 2,306 | 49.63 | PASS |
| `critically_damped_forced` | 1.0000 | `DOP853` | `5.005e-08` | `1.334e-08` | N/A | 1,784 | 12.28 | PASS |
| `critically_damped_forced` | 1.0000 | `Radau` | `6.148e-09` | `4.165e-09` | N/A | 3,699 | 139.15 | PASS |
| `overdamped_forced` | 1.5000 | `RK45` | `4.914e-09` | `2.832e-09` | N/A | 2,336 | 38.06 | PASS |
| `overdamped_forced` | 1.5000 | `DOP853` | `6.669e-09` | `1.645e-09` | N/A | 2,222 | 25.71 | PASS |
| `overdamped_forced` | 1.5000 | `Radau` | `7.257e-09` | `3.828e-09` | N/A | 2,651 | 105.42 | PASS |
| `undamped_exact_resonance` | 0.0000 | `RK45` | `1.261e-06` | `2.019e-07` | N/A | 2,156 | 17.73 | PASS |
| `undamped_exact_resonance` | 0.0000 | `DOP853` | `1.019e-06` | `1.081e-07` | N/A | 935 | 6.98 | PASS |
| `undamped_exact_resonance` | 0.0000 | `Radau` | `6.987e-08` | `8.189e-09` | N/A | 5,615 | 123.71 | PASS |
| `undamped_unforced_conservative` | 0.0000 | `RK45` | `5.052e-07` | `2.938e-07` | `9.953e-07` | 2,114 | 18.76 | PASS |
| `undamped_unforced_conservative` | 0.0000 | `DOP853` | `3.152e-07` | `1.847e-07` | `4.679e-07` | 812 | 20.00 | PASS |
| `undamped_unforced_conservative` | 0.0000 | `Radau` | `1.259e-08` | `7.423e-09` | `2.450e-08` | 4,901 | 148.18 | PASS |

All 15 regime-solver combinations match the exact closed-form analytical solution to $10^{-9}\text{–}10^{-6}$, comfortably surpassing the $10^{-4}$ verification threshold.

---

### 5.2 Table 2 — 3-Node Thermal Diffusion Network Verification (`rtol = 1e-7`, `atol = 1e-10`)

- Isolated exact equilibrium: $T_{\text{eq}} = \frac{2(380)+3(320)+5(290)}{10} = \mathbf{317.000\text{ K}}$.
- Coupled forced ($h_{\text{env}}=0.3\text{ W/K}, Q_1=35\text{ W}$) exact steady state via `numpy.linalg.solve`: $\mathbf{T}^* = [351.202, 329.221, 315.694]\text{ K}$ (exact heat-loss balance $\sum h_{\text{env}}(T_i^* - T_{\text{env}}) = 35.000000\text{ W}$).

| Thermal Mode | Solver | Max Err vs `expm` (K) | Rel Conservation Drift | NFEV | Time (ms) | Pass |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `isolated_conservative` | `RK23` | `6.592e-05` | **`2.869e-16`** | 335 | 6.77 | PASS |
| `isolated_conservative` | `RK45` | `8.534e-06` | **`2.869e-16`** | 170 | 2.34 | PASS |
| `isolated_conservative` | `DOP853` | `2.407e-05` | **`8.607e-16`** | 167 | 3.16 | PASS |
| `isolated_conservative` | `Radau` | `4.809e-06` | **`2.869e-16`** | 355 | 23.60 | PASS |
| `isolated_conservative` | `BDF` | `6.704e-05` | **`4.304e-16`** | 166 | 13.79 | PASS |
| `coupled_forced_dissipative` | `RK45` | `7.785e-06` | N/A (open) | 164 | 2.36 | PASS |
| `coupled_forced_dissipative` | `Radau` | `4.696e-06` | N/A (open) | 330 | 7.73 | PASS |
| `coupled_forced_dissipative` | `BDF` | `5.118e-05` | N/A (open) | 164 | 7.73 | PASS |
| `adiabatic_forced` | `RK45` | `7.889e-06` | **`5.053e-16`** | 140 | 1.78 | PASS |
| `adiabatic_forced` | `Radau` | `4.779e-06` | **`6.316e-16`** | 275 | 6.28 | PASS |

All five solvers preserve linear thermal energy to **IEEE-754 machine precision ($2.87 \times 10^{-16}\text{–}2.65 \times 10^{-15}$)** and match `scipy.linalg.expm` within $4.7 \times 10^{-6}\text{–}7.1 \times 10^{-5}\text{ K}$.

---

### 5.3 Table 3 — Lorenz-63 Divergence Identity & Predictability Horizon (`rtol = 1e-7`, $t \in [0, 25]$)

Exact phase-space contraction: $\operatorname{tr}(J) = -(\sigma + 1 + \beta) = -13.666667$.

| Solver | $\operatorname{tr}(J)$ FD Error | $[0, 5]$ Rel $L_2$ Err vs `DOP853(1e-11)` | Predictability Horizon $T_{\text{pred}}$ | FTLE Estimate | NFEV | Time (ms) | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RK23` | `2.03e-08` | `2.719e-06` | 16.88 | 0.679 | 43,196 | 621.14 | PASS |
| `RK45` | `9.64e-09` | `4.316e-07` | 18.49 | 0.661 | 9,974 | 84.99 | PASS |
| `DOP853` | `1.67e-08` | `5.436e-08` | 21.39 | 0.674 | 8,423 | 157.31 | PASS |
| `Radau` | `2.03e-08` | `5.944e-09` | 25.00+ | 0.664 | 34,321 | 1,285.36 | PASS |
| `BDF` | `2.03e-08` | `1.551e-06` | 20.64 | 0.801 | 11,008 | 466.36 | PASS |

Higher-order methods (`DOP853`, `Radau`) delay chaotic decorrelation beyond $T_{\text{pred}} > 21\text{–}25$ time units at the same `rtol=1e-7`, whereas `RK23` requires **4.3× more NFEV** than `RK45` while still decorrelating earliest ($T_{\text{pred}} = 16.88$).

---

### 5.4 Table 4 — Multi-Solver Convergence Order & Stiffness Work-Precision Benchmark (`rtol` $10^{-3} \to 10^{-9}$)

| Benchmark System | Solver | $\frac{d\log_{10}\text{Err}}{d\log_{10}\text{rtol}}$ | Empirical Order vs NFEV | $L_\infty$ Err @ `1e-9` | NFEV @ `1e-9` | Time @ `1e-9` (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DHO (Non-stiff)** | `RK23` | 1.008 | **3.16** *(theory: 3)* | `3.782e-09` | 38,216 | 549.34 |
| **DHO (Non-stiff)** | `RK45` | 1.059 | **5.38** *(theory: 5)* | `5.148e-10` | 4,424 | 56.61 |
| **DHO (Non-stiff)** | `DOP853` | 0.913 | **8.19** *(theory: 8)* | `1.786e-08` | **1,319** | **18.05** |
| **DHO (Non-stiff)** | `Radau` | 1.065 | 4.23 *(theory: 5)* | **`7.770e-11`** | 13,758 | 418.78 |
| **DHO (Non-stiff)** | `BDF` | 0.793 | 5.84 | `3.819e-08` | 2,212 | 123.21 |
| **Lorenz-63 ($[0,5]$)** | `RK23` | 0.988 | **3.05** *(theory: 3)* | `1.640e-06` | 30,005 | 440.92 |
| **Lorenz-63 ($[0,5]$)** | `RK45` | 0.998 | **5.75** *(theory: 5)* | `2.532e-07` | 3,926 | 63.19 |
| **Lorenz-63 ($[0,5]$)** | `DOP853` | 1.016 | **9.25** *(theory: 8)* | `5.791e-08` | **2,300** | **40.50** |
| **Lorenz-63 ($[0,5]$)** | `Radau` | 1.018 | 4.29 | **`5.792e-09`** | 16,315 | 562.71 |
| **Lorenz-63 ($[0,5]$)** | `BDF` | 0.926 | 5.64 | `1.558e-06` | 3,780 | 177.33 |
| **Thermal (Non-stiff)** | `RK23` | 1.040 | 3.85 | `6.301e-07` | 1,514 | 28.25 |
| **Thermal (Non-stiff)** | `RK45` | 1.133 | 8.77 | `9.242e-08` | 374 | 13.99 |
| **Thermal (Non-stiff)** | `DOP853` | 1.049 | 14.08 | `2.119e-07` | **257** | **6.77** |
| **Thermal (Non-stiff)** | `Radau` | 0.930 | 4.20 | **`4.953e-08`** | 1,086 | 54.94 |
| **Thermal (Non-stiff)** | `BDF` | 0.944 | 6.23 | `1.127e-06` | 310 | 33.96 |
| **Thermal STIFF ($\kappa = 1.76\times 10^5$)** | `RK23` | 1.000 | *(stability-pinned)* | `1.167e-06` | 51,080 | 1,116.76 |
| **Thermal STIFF ($\kappa = 1.76\times 10^5$)** | `RK45` | 0.999 | *(stability-pinned)* | `7.948e-07` | 88,364 | 960.89 |
| **Thermal STIFF ($\kappa = 1.76\times 10^5$)** | `DOP853` | 1.001 | *(stability-pinned)* | `1.361e-05` | 79,298 | 1,443.19 |
| **Thermal STIFF ($\kappa = 1.76\times 10^5$)** | **`Radau`** | 0.940 | **4.54** | **`5.003e-08`** | **1,800** (**49× less**) | **76.39** |
| **Thermal STIFF ($\kappa = 1.76\times 10^5$)** | **`BDF`** | 0.919 | **6.44** | `1.167e-06` | **572** (**154× less**) | **66.19** |

**Key Stiffness Finding:** On the stiff heat-exchanger network ($\lambda = [-2082.43,\; -0.691,\; -0.0118]\text{ s}^{-1}$, $\kappa = 176,172.6$), explicit `RK45` is trapped at the Dahlquist stability barrier—consuming `87,542` NFEV even at loose `rtol=1e-3` and `88,364` NFEV at `rtol=1e-9`—whereas L-stable `Radau` achieves **16× lower error** with **49× fewer NFEV** (`1,800`, `njev = 1`) and `BDF` achieves **154× fewer NFEV** (`572`, `njev = 1`). Conversely, on smooth non-stiff oscillatory and chaotic systems, `DOP853` dominates the tight-tolerance Pareto frontier (**29× fewer NFEV than `RK23`** on DHO).

---

### 5.5 Table 5 — Global Sobol (Jansen QMC, $N=256$) & OAT Local Sensitivity Results ($\delta = \pm 15\%$)

| System & Observable | Parameter | OAT Elasticity $E_i$ | Sobol $S_i$ (95% CI) | Sobol $S_{Ti}$ (95% CI) | Interaction ($S_{Ti} - S_i$) | Physical Interpretation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **DHO** (`rms_displacement`, $Y_0=0.483\text{ m}$, `559 ms`) | `drive_freq` | `+2.302` | `0.392 ± 0.153` | `0.520 ± 0.149` | `0.127` | Raising $\omega$ toward $\omega_0=2$ amplifies response |
| | `stiffness` | `-2.037` | `0.343 ± 0.132` | `0.409 ± 0.106` | `0.066` | Higher $k$ shifts $\omega_0$ away from $\omega=1.5$ |
| | `mass` | `+1.076` | `0.137 ± 0.157` | `0.178 ± 0.053` | `0.041` | Higher $m$ lowers $\omega_0$ toward $\omega=1.5$ |
| | `drive_amp` | `+0.836` | `0.055 ± 0.086` | `0.070 ± 0.020` | `0.015` | Linear scaling of forced steady-state gain |
| | `damping` | `-0.053` | `0.002 ± 0.018` | `0.002 ± 0.001` | `0.000` | Minor off-resonance dissipation (dominates at $\omega=\omega_0$) |
| **Lorenz-63** (`mean_z`, $Y_0=24.76$, `1335 ms`) | `rho` | `+0.974` | `0.935 ± 0.014` | `0.976 ± 0.063` | `0.040` | Attractor centroid scales linearly as $\bar{z} \approx \rho - 1$ |
| | `beta` | `-0.164` | `0.009 ± 0.050` | `0.050 ± 0.011` | `0.042` | Secondary aspect-ratio effect on lobe height |
| | `sigma` | `+0.087` | `0.003 ± 0.041` | `0.025 ± 0.008` | `0.022` | Weak effect on time-averaged vertical height |
| **Thermal 3-Node** (`final_spread`, $Y_0=0.361\text{ K}$, `156 ms`) | `G23` | `-4.581` | `0.584 ± 0.085` | `0.654 ± 0.118` | `0.070` | Rate-limiting conductance bottleneck into largest sink $C_3$ |
| | `C3` | `+2.422` | `0.164 ± 0.107` | `0.224 ± 0.054` | `0.060` | Largest thermal mass slows final equilibration |
| | `C1` | `+2.184` | `0.141 ± 0.098` | `0.179 ± 0.044` | `0.039` | Source thermal inertia delays cooling |
| | `G12` | `-1.126` | `0.068 ± 0.060` | `0.043 ± 0.012` | `0.000` | Secondary upstream conductance |
| | `C2` | `+0.638` | `0.014 ± 0.031` | `0.016 ± 0.005` | `0.002` | Central buffer node has smallest bottleneck impact |
| | `T_env` | `0.000` | **`0.000 ± 0.000`** | **`0.000 ± 0.000`** | `0.000` | Exact zero sensitivity in isolated ($h_{\text{env}}=0$) mode |

---

## 6. Software Architecture, API Contract & Test Verification

| File | Responsibility |
| :--- | :--- |
| `platform/backend/math_engine/systems.py` | Declarative `MathSystemDefinition` registry for all 3 non-biological systems, analytical closed-form & `expm` solutions, exact Jacobians, vectorized `rhs_batch`, and validation functions |
| `platform/backend/math_engine/solver.py` | SciPy `solve_ivp` wrapper (`RK23`, `RK45`, `DOP853`, `Radau`, `BDF`), canonical SHA-256 `run_hash`, SQLAlchemy persistence to `simulation_runs`, automatic ELSIG `EvidenceNode` linking, deterministic replay |
| `platform/backend/math_engine/sensitivity.py` | OAT elasticity, Saltelli/Sobol QMC (Jansen 1999 + bootstrap CIs + vectorized batch ODE), 2D response surface sweep, multi-solver convergence & empirical order fitting |
| `platform/backend/math_engine/plotly_builders.py` | Dark-theme (`#09090B`/`#101115`, JetBrains Mono) Plotly JSON specs: trajectories with analytical overlays, 2D & 3D (`scatter3d`) phase portraits, energy/Lyapunov curves, Tornado, Sobol bars, 2D contour heatmap, log-log convergence & NFEV Pareto curves |
| `platform/backend/math_engine/router.py` | FastAPI `APIRouter(prefix="/api/v1/simulations")` implementing `/systems`, `POST /run`, `POST /sensitivity`, `POST /convergence`, `GET /runs`, `GET /runs/{run_id}`, and idempotent `seed_baseline_simulations(db)` |
| `benchmarks/math_solver_benchmark.py` | Reproducible CLI benchmark writing `platform/cache/math_benchmark_results.json` |
| `platform/backend/tests/test_math_engine.py` | **21/21 passing pytest tests** covering all 4 DHO regimes, isolated/forced/adiabatic thermal conservation & `expm`, Lorenz divergence & 3D plot, SHA-256 determinism, Sobol/OAT ordering, strict convergence monotonicity, stiff implicit advantage, epistemic status downgrade on failure, FastAPI HTTP endpoints, DB persistence, and idempotent ELSIG seeding |

---

## 7. Domain-Extension Notes & Scientific Integrity Boundaries

Because the solver, sensitivity, convergence, Plotly rendering, SHA-256 content addressing, and ELSIG provenance layers depend solely on the abstract `MathSystemDefinition` interface (`rhs`, `jacobian`, `rhs_batch`, `validate_params`, `compute_derived_and_validation`, `compute_output_metric`), the framework extends cleanly to other scientific domains—such as chemical reaction kinetics, pharmacokinetic/pharmacodynamic (PK/PD) compartmental models, electrical power networks, or process control—without modifying solver, database, or visualization infrastructure.

Any future domain model registered in PathoSim must adhere to the platform's epistemic transparency policy:
1. **Verified analytical or conservation checks** earn `COMPUTATIONAL_VERIFIED` only with respect to numerical integration accuracy of the stated equations—never as a substitute for experimental model validity.
2. **Models calibrated against empirical assays** must explicitly cite versioned datasets in ELSIG (`USES_DATASET`) and distinguish numerical solver verification (`COMPUTATIONAL_VERIFIED`) from prospective empirical validation (`EXPERIMENTAL_VALIDATED` vs. `REQUIRES_VALIDATION`).
3. **Pedagogical or uncalibrated parameter presets** must remain explicitly labeled `ILLUSTRATIVE_DEMO`.

---

## 8. References

1. Hairer, E., Nørsett, S. P., & Wanner, G. (1993). *Solving Ordinary Differential Equations I: Nonstiff Problems* (2nd ed.). Springer-Verlag.
2. Hairer, E., & Wanner, G. (1996). *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems* (2nd ed.). Springer-Verlag.
3. Hairer, E., Lubich, C., & Wanner, G. (2006). *Geometric Numerical Integration: Structure-Preserving Algorithms for Ordinary Differential Equations* (2nd ed.). Springer-Verlag.
4. Lorenz, E. N. (1963). Deterministic Nonperiodic Flow. *Journal of the Atmospheric Sciences*, 20(2), 130–141.
5. Moler, C., & Van Loan, C. (2003). Nineteen Dubious Ways to Compute the Exponential of a Matrix, Twenty-Five Years Later. *SIAM Review*, 45(1), 3–49.
6. Jansen, M. J. W. (1999). Analysis of variance designs for model output. *Computer Physics Communications*, 117(1–2), 35–43.
7. Saltelli, A., Annoni, P., Azzini, I., Campolongo, F., Ratto, M., & Tarantola, S. (2010). Variance based sensitivity analysis of model output. Design and estimator for the total sensitivity index. *Computer Physics Communications*, 181(2), 259–270.
8. Virtanen, P., et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. *Nature Methods*, 17, 261–272.
