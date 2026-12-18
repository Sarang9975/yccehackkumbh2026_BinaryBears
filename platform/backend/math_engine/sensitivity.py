"""Sensitivity analysis (OAT elasticity, Saltelli/Sobol QMC Jansen indices, 2D sweeps)
and multi-method SciPy solver convergence analysis.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import qmc

from .plotly_builders import (
    build_convergence_figures,
    build_sensitivity_figures,
    sanitize_for_json,
)
from .solver import (
    IMPLICIT_METHODS,
    SUPPORTED_METHODS,
    resolve_initial_conditions,
    resolve_parameters,
    solve_ode_core,
    validate_solver_config,
)
from .systems import (
    MathSystemDefinition,
    dho_exact_solution,
    get_system,
    thermal_exact_solution,
)


def _eval_batch_observables(
    system_def: MathSystemDefinition,
    base_params: Dict[str, float],
    varied_names: Sequence[str],
    sample_matrix: np.ndarray,
    ic: Dict[str, float],
    t_span: Tuple[float, float],
    output_metric: str,
    n_points: int = 140,
    method: str = "RK45",
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> np.ndarray:
    """Evaluate scalar observable for a batch of parameter sets.

    Uses vectorized NumPy batch solve_ivp for explicit methods (~50-80x faster)
    and per-sample solve_ode_core (with analytical Jacobian) for implicit methods.
    """
    n_batch = int(sample_matrix.shape[0])
    if n_batch == 0:
        return np.empty(0, dtype=np.float64)

    if system_def.rhs_batch is not None and method not in IMPLICIT_METHODS:
        n_states = len(system_def.state_variables)
        t_eval = np.linspace(t_span[0], t_span[1], int(n_points), dtype=np.float64)
        param_arrays: Dict[str, np.ndarray] = {
            k: np.full(n_batch, float(v), dtype=np.float64)
            for k, v in base_params.items()
        }
        for col_idx, pname in enumerate(varied_names):
            param_arrays[pname] = np.asarray(sample_matrix[:, col_idx], dtype=np.float64)

        y0_single = system_def.state_vector_from_dict(ic)
        y0_flat = np.repeat(y0_single, n_batch).astype(np.float64)

        def rhs_flat(t: float, y_flat: np.ndarray) -> np.ndarray:
            y_2d = y_flat.reshape((n_states, n_batch))
            dy_2d = system_def.rhs_batch(t, y_2d, param_arrays)  # type: ignore[misc]
            return dy_2d.reshape(-1)

        sol = solve_ivp(
            rhs_flat,
            t_span,
            y0_flat,
            method=method,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        if sol.success and sol.y.shape[1] == len(t_eval):
            y_3d = sol.y.reshape((n_states, n_batch, len(t_eval)))
            out = np.empty(n_batch, dtype=np.float64)
            for b in range(n_batch):
                p_b = dict(base_params)
                for col_idx, pname in enumerate(varied_names):
                    p_b[pname] = float(sample_matrix[b, col_idx])
                out[b] = float(system_def.compute_output_metric(sol.t, y_3d[:, b, :], p_b, output_metric))
            return out

    # Fallback: per-sample scalar solve_ode_core
    out = np.empty(n_batch, dtype=np.float64)
    for row_idx in range(n_batch):
        p_cur = dict(base_params)
        for col_idx, pname in enumerate(varied_names):
            p_cur[pname] = float(sample_matrix[row_idx, col_idx])
        out[row_idx] = _eval_scalar_observable(
            system_def,
            p_cur,
            ic,
            t_span,
            output_metric,
            n_points=n_points,
            method=method,
            rtol=rtol,
            atol=atol,
        )
    return out


def _eval_scalar_observable(
    system_def: MathSystemDefinition,
    params: Dict[str, float],
    ic: Dict[str, float],
    t_span: Tuple[float, float],
    output_metric: str,
    n_points: int = 140,
    method: str = "RK45",
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> float:
    """Solve ODE once and extract the scalar observable for sensitivity/sweep."""
    t_arr, y_arr, _, _ = solve_ode_core(
        system_def=system_def,
        parameters=params,
        initial_conditions=ic,
        t_span=t_span,
        n_points=n_points,
        method=method,
        rtol=rtol,
        atol=atol,
    )
    return float(system_def.compute_output_metric(t_arr, y_arr, params, output_metric))


def _parameter_interval(
    base_val: float,
    min_val: float,
    max_val: float,
    perturbation_frac: float,
) -> Tuple[float, float, bool]:
    """Compute bounded [low, high] perturbation interval around base_val.

    Returns (low, high, is_active_nonzero).
    """
    if abs(base_val) > 1e-12:
        delta = abs(base_val) * perturbation_frac
        low = max(min_val, base_val - delta)
        high = min(max_val, base_val + delta)
        if high <= low + 1e-15:
            return base_val, base_val, False
        return float(low), float(high), True
    return float(base_val), float(base_val), False


def run_sensitivity_analysis(
    system_id: str,
    base_parameters: Optional[Dict[str, float]] = None,
    initial_conditions: Optional[Dict[str, float]] = None,
    t_span: Optional[Sequence[float]] = None,
    output_metric: Optional[str] = None,
    perturbation_frac: float = 0.15,
    n_samples: int = 128,
    sweep_params: Optional[Sequence[str]] = None,
    sweep_grid_size: int = 12,
    method: str = "RK45",
) -> Dict[str, Any]:
    """Execute OAT local elasticity, Saltelli/Sobol QMC global sensitivity, and 2D sweep."""
    t_wall_start = time.perf_counter()

    system_def = get_system(system_id)
    params = resolve_parameters(system_def, base_parameters)
    ic = resolve_initial_conditions(system_def, initial_conditions)
    system_def.validate_params(params, ic)

    valid_metrics = {m.name for m in system_def.output_metrics}
    metric = output_metric or system_def.default_output_metric
    if metric not in valid_metrics:
        raise ValueError(
            f"Unknown output_metric '{metric}' for '{system_id}'. "
            f"Valid metrics: {sorted(valid_metrics)}"
        )

    if not (0.01 <= perturbation_frac <= 0.5):
        raise ValueError(f"perturbation_frac must be in [0.01, 0.5]; got {perturbation_frac}.")

    effective_span = system_def.default_t_span if t_span is None else t_span
    t0, t1 = validate_solver_config(method, effective_span, 200, 1e-5, 1e-8)
    span_tuple = (t0, t1)

    eval_count = 0
    spec_map = system_def.parameter_spec_map()

    # ------------------------------------------------------------------
    # 1. Baseline & OAT Local Normalized Elasticity (Central Differences)
    # ------------------------------------------------------------------
    y0_base = _eval_scalar_observable(system_def, params, ic, span_tuple, metric, method=method)
    eval_count += 1

    oat_results: List[Dict[str, Any]] = []
    active_param_names: List[str] = []
    active_lows: List[float] = []
    active_highs: List[float] = []

    for spec in system_def.parameters:
        p_name = spec.name
        base_val = params[p_name]
        low_val, high_val, is_active = _parameter_interval(
            base_val, spec.min_value, spec.max_value, perturbation_frac
        )

        if is_active:
            active_param_names.append(p_name)
            active_lows.append(low_val)
            active_highs.append(high_val)

            p_low = dict(params)
            p_low[p_name] = low_val
            y_low = _eval_scalar_observable(system_def, p_low, ic, span_tuple, metric, method=method)

            p_high = dict(params)
            p_high[p_name] = high_val
            y_high = _eval_scalar_observable(system_def, p_high, ic, span_tuple, metric, method=method)
            eval_count += 2

            dtheta = high_val - low_val
            raw_deriv = (y_high - y_low) / dtheta
            denom_y = y0_base if abs(y0_base) > 1e-12 else (1e-12 if y0_base >= 0 else -1e-12)
            elasticity = (base_val / denom_y) * raw_deriv
            one_sided = False
        else:
            # Zero-valued inactive baseline parameter (e.g. isolated h_env=0, Q1=0):
            # perform a small one-sided upward probe for informational Tornado bar.
            probe_step = min(spec.max_value - base_val, perturbation_frac * 0.1 * (spec.max_value - spec.min_value))
            low_val = base_val
            high_val = base_val + max(probe_step, 0.0)
            y_low = y0_base
            if high_val > base_val + 1e-15:
                p_high = dict(params)
                p_high[p_name] = high_val
                y_high = _eval_scalar_observable(system_def, p_high, ic, span_tuple, metric, method=method)
                eval_count += 1
                raw_deriv = (y_high - y_low) / (high_val - low_val)
            else:
                y_high = y0_base
                raw_deriv = 0.0
            elasticity = 0.0
            one_sided = True

        oat_results.append(
            {
                "parameter": p_name,
                "symbol": spec.symbol,
                "label": spec.label,
                "units": spec.units,
                "base_value": float(base_val),
                "low_value": float(low_val),
                "high_value": float(high_val),
                "y_low": float(y_low),
                "y_high": float(y_high),
                "delta_low": float(y_low - y0_base),
                "delta_high": float(y_high - y0_base),
                "swing": float(abs(y_high - y_low)),
                "raw_derivative": float(raw_deriv),
                "elasticity": float(elasticity),
                "abs_elasticity": float(abs(elasticity)),
                "one_sided": one_sided,
                "active": is_active,
            }
        )

    oat_results.sort(key=lambda item: (item["abs_elasticity"], item["swing"]), reverse=True)

    # ------------------------------------------------------------------
    # 2. Saltelli / Sobol Quasi-Monte-Carlo Global Sensitivity (Jansen 1999)
    # ------------------------------------------------------------------
    m_pow = int(round(math.log2(max(16, min(512, int(n_samples))))))
    m_pow = max(4, min(9, m_pow))
    n_base = 2 ** m_pow
    d_active = len(active_param_names)

    sobol_results: List[Dict[str, Any]] = []
    if d_active >= 1:
        sampler = qmc.Sobol(d=2 * d_active, scramble=True, seed=42)
        u_mat = sampler.random_base2(m=m_pow)  # shape (N, 2d)
        lower = np.array(active_lows, dtype=np.float64)
        upper = np.array(active_highs, dtype=np.float64)

        mat_a = qmc.scale(u_mat[:, :d_active], lower, upper)
        mat_b = qmc.scale(u_mat[:, d_active:], lower, upper)

        def _eval_batch(sample_matrix: np.ndarray) -> np.ndarray:
            nonlocal eval_count
            out = _eval_batch_observables(
                system_def=system_def,
                base_params=params,
                varied_names=active_param_names,
                sample_matrix=sample_matrix,
                ic=ic,
                t_span=span_tuple,
                output_metric=metric,
                n_points=140,
                method=method,
                rtol=1e-5,
                atol=1e-8,
            )
            eval_count += int(sample_matrix.shape[0])
            return out

        y_a = _eval_batch(mat_a)
        y_b = _eval_batch(mat_b)
        # Consistent Jansen pair-difference variance estimator V_J = (1 / 2N) sum((y_B - y_A)^2)
        # Guarantees S1 = 0 identically for zero-effect parameters with zero finite-sample drift.
        v_jansen = float(0.5 * np.mean((y_b - y_a) ** 2))

        # Vectorized bootstrap indices for 95% confidence half-widths
        rng_boot = np.random.default_rng(12345)
        n_boot = 200
        boot_idx = rng_boot.integers(0, n_base, size=(n_boot, n_base))
        y_a_boot = y_a[boot_idx]
        y_b_boot = y_b[boot_idx]
        v_boot = 0.5 * np.mean((y_b_boot - y_a_boot) ** 2, axis=1)
        v_boot_safe = np.where(v_boot > 1e-30, v_boot, 1.0)

        for col_idx, p_name in enumerate(active_param_names):
            mat_ab_i = mat_a.copy()
            mat_ab_i[:, col_idx] = mat_b[:, col_idx]
            y_ab_i = _eval_batch(mat_ab_i)

            if v_jansen > 1e-30:
                # Jansen (1999) estimators with consistent pair-difference variance V_J:
                #   S1_i = 1 - [ (1 / (2N)) * sum( (y_B - y_AB_i)^2 ) ] / V_J
                #   ST_i =     [ (1 / (2N)) * sum( (y_A - y_AB_i)^2 ) ] / V_J
                s1_raw = float(1.0 - (0.5 * np.mean((y_b - y_ab_i) ** 2)) / v_jansen)
                st_raw = float((0.5 * np.mean((y_a - y_ab_i) ** 2)) / v_jansen)

                y_ab_boot = y_ab_i[boot_idx]
                s1_b = 1.0 - (0.5 * np.mean((y_b_boot - y_ab_boot) ** 2, axis=1)) / v_boot_safe
                st_b = (0.5 * np.mean((y_a_boot - y_ab_boot) ** 2, axis=1)) / v_boot_safe
                s1_conf = float(1.96 * np.std(s1_b, ddof=1))
                st_conf = float(1.96 * np.std(st_b, ddof=1))
            else:
                s1_raw, st_raw, s1_conf, st_conf = 0.0, 0.0, 0.0, 0.0

            s1_clamped = float(np.clip(s1_raw, 0.0, 1.0))
            st_clamped = float(np.clip(st_raw, 0.0, 1.0))
            spec = spec_map[p_name]
            sobol_results.append(
                {
                    "parameter": p_name,
                    "symbol": spec.symbol,
                    "label": spec.label,
                    "bounds": [float(lower[col_idx]), float(upper[col_idx])],
                    "S1": s1_clamped,
                    "ST": st_clamped,
                    "S1_raw": s1_raw,
                    "ST_raw": st_raw,
                    "S1_conf": s1_conf,
                    "ST_conf": st_conf,
                    "interaction": float(max(0.0, st_clamped - s1_clamped)),
                    "active": True,
                }
            )

    # Append any inactive (zero-baseline) parameters with S1 = ST = 0 for completeness
    active_set = set(active_param_names)
    for spec in system_def.parameters:
        if spec.name not in active_set:
            sobol_results.append(
                {
                    "parameter": spec.name,
                    "symbol": spec.symbol,
                    "label": spec.label,
                    "bounds": [float(params[spec.name]), float(params[spec.name])],
                    "S1": 0.0,
                    "ST": 0.0,
                    "S1_raw": 0.0,
                    "ST_raw": 0.0,
                    "S1_conf": 0.0,
                    "ST_conf": 0.0,
                    "interaction": 0.0,
                    "active": False,
                }
            )

    sobol_results.sort(key=lambda item: (item["ST"], item["S1"]), reverse=True)

    # ------------------------------------------------------------------
    # 3. 2D Parameter Sweep Grid (Interactive Contour / Heatmap Surface)
    # ------------------------------------------------------------------
    sweep_2d: Optional[Dict[str, Any]] = None
    if sweep_grid_size >= 2:
        chosen_pair: Optional[Tuple[str, str]] = None
        if sweep_params is not None:
            if len(sweep_params) != 2:
                raise ValueError("sweep_params must contain exactly 2 parameter names.")
            px, py = str(sweep_params[0]), str(sweep_params[1])
            if px not in spec_map or py not in spec_map:
                raise ValueError(f"Unknown sweep_params {sweep_params} for '{system_id}'.")
            if px == py:
                raise ValueError("sweep_params must specify two distinct parameters.")
            chosen_pair = (px, py)
        elif len(active_param_names) >= 2:
            # Automatically select top 2 highest Sobol ST parameters
            top_active = [item["parameter"] for item in sobol_results if item["active"]]
            chosen_pair = (top_active[0], top_active[1])

        if chosen_pair is not None:
            px, py = chosen_pair
            spec_x, spec_y = spec_map[px], spec_map[py]
            lx, hx, act_x = _parameter_interval(params[px], spec_x.min_value, spec_x.max_value, perturbation_frac)
            ly, hy, act_y = _parameter_interval(params[py], spec_y.min_value, spec_y.max_value, perturbation_frac)
            if not act_x:
                lx = spec_x.min_value
                hx = min(spec_x.max_value, lx + max(0.2 * (spec_x.max_value - spec_x.min_value), 1e-3))
            if not act_y:
                ly = spec_y.min_value
                hy = min(spec_y.max_value, ly + max(0.2 * (spec_y.max_value - spec_y.min_value), 1e-3))

            grid_n = int(min(max(sweep_grid_size, 3), 25))
            x_vals = np.linspace(lx, hx, grid_n, dtype=np.float64)
            y_vals = np.linspace(ly, hy, grid_n, dtype=np.float64)
            xx, yy = np.meshgrid(x_vals, y_vals)  # shape (grid_n, grid_n)
            grid_samples = np.column_stack([xx.ravel(), yy.ravel()])
            z_flat = _eval_batch_observables(
                system_def=system_def,
                base_params=params,
                varied_names=(px, py),
                sample_matrix=grid_samples,
                ic=ic,
                t_span=span_tuple,
                output_metric=metric,
                n_points=120,
                method=method,
                rtol=1e-5,
                atol=1e-8,
            )
            z_mat = z_flat.reshape((grid_n, grid_n))
            eval_count += grid_n * grid_n
            sweep_2d = {
                "param_x": px,
                "param_y": py,
                "x_values": x_vals.tolist(),
                "y_values": y_vals.tolist(),
                "z_matrix": z_mat.tolist(),
                "grid_size": grid_n,
                "output_metric": metric,
            }

    plotly_figures = build_sensitivity_figures(
        system_id=system_id,
        output_metric=metric,
        baseline_output=y0_base,
        oat_sensitivities=oat_results,
        sobol_indices=sobol_results,
        sweep_2d=sweep_2d,
    )

    elapsed_ms = (time.perf_counter() - t_wall_start) * 1000.0
    return sanitize_for_json(
        {
            "system_id": system_id,
            "output_metric": metric,
            "baseline_output": float(y0_base),
            "perturbation_frac": float(perturbation_frac),
            "n_samples_used": int(n_base),
            "total_evaluations": int(eval_count),
            "oat_sensitivities": oat_results,
            "sobol_indices": sobol_results,
            "sweep_2d": sweep_2d,
            "plotly_figures": plotly_figures,
            "elapsed_ms": round(float(elapsed_ms), 3),
        }
    )


def run_convergence_analysis(
    system_id: str,
    parameters: Optional[Dict[str, float]] = None,
    initial_conditions: Optional[Dict[str, float]] = None,
    t_span: Optional[Sequence[float]] = None,
    methods: Optional[Sequence[str]] = None,
    tolerances: Optional[Sequence[float]] = None,
    n_points: int = 300,
) -> Dict[str, Any]:
    """Benchmark solver accuracy, conservation drift, NFEV, and runtime across methods & rtol."""
    t_wall_start = time.perf_counter()

    system_def = get_system(system_id)
    params = resolve_parameters(system_def, parameters)
    ic = resolve_initial_conditions(system_def, initial_conditions)
    system_def.validate_params(params, ic)

    req_methods = list(methods) if methods else ["RK23", "RK45", "DOP853", "Radau"]
    for m in req_methods:
        if m not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported solver '{m}'. Supported: {list(SUPPORTED_METHODS)}")

    req_tols = sorted([float(r) for r in (tolerances or [1e-3, 1e-5, 1e-7, 1e-9])], reverse=True)
    for r in req_tols:
        if r <= 0.0 or r > 1e-1:
            raise ValueError(f"Each rtol must lie in (0, 0.1]; got {r}.")

    effective_span = system_def.default_t_span if t_span is None else t_span
    t0, t1 = validate_solver_config(req_methods[0], effective_span, n_points, req_tols[-1], req_tols[-1] * 1e-3)

    # For chaotic Lorenz-63, cap convergence evaluation horizon at min(t0 + 5.0, t1)
    # so Lyapunov chaos decorrelation does not obscure solver convergence order.
    if system_id == "lorenz_63":
        eval_t1 = min(t0 + 5.0, t1)
    else:
        eval_t1 = t1
    span_tuple = (t0, eval_t1)
    t_eval = np.linspace(t0, eval_t1, int(n_points), dtype=np.float64)

    # Compute exact or ultra-tight reference trajectory
    if system_id == "damped_harmonic_oscillator":
        x_exact, v_exact, _ = dho_exact_solution(t_eval, params, ic)
        y_ref = np.vstack([x_exact, v_exact])
        reference_type = "exact_closed_form_analytical"
    elif system_id == "thermal_network_3node":
        t_exact, _, _ = thermal_exact_solution(t_eval, params, ic)
        y_ref = t_exact
        reference_type = "exact_matrix_exponential"
    else:
        y0 = system_def.state_vector_from_dict(ic)
        ref_sol = solve_ivp(
            lambda tt, yy: system_def.rhs(tt, yy, params),
            span_tuple,
            y0,
            method="DOP853",
            t_eval=t_eval,
            rtol=1e-12,
            atol=1e-14,
        )
        y_ref = ref_sol.y
        reference_type = "dop853_rtol_1e-12_short_horizon"

    records: List[Dict[str, Any]] = []
    for method in req_methods:
        for rtol in req_tols:
            atol = max(rtol * 1e-3, 1e-14)
            try:
                t_arr, y_arr, stats, solve_ms = solve_ode_core(
                    system_def=system_def,
                    parameters=params,
                    initial_conditions=ic,
                    t_span=span_tuple,
                    n_points=int(n_points),
                    method=method,
                    rtol=rtol,
                    atol=atol,
                )
                if system_id == "damped_harmonic_oscillator":
                    # Track primary displacement error matching validation
                    max_abs_err = float(np.max(np.abs(y_arr[0] - y_ref[0])))
                    l2_rel_err = float(
                        np.linalg.norm(y_arr[0] - y_ref[0]) / max(float(np.linalg.norm(y_ref[0])), 1e-12)
                    )
                    cons_drift = None
                    if params["damping"] == 0.0 and params["drive_amp"] == 0.0:
                        e_tot = 0.5 * params["mass"] * (y_arr[1] ** 2) + 0.5 * params["stiffness"] * (y_arr[0] ** 2)
                        cons_drift = float(np.max(np.abs(e_tot - e_tot[0])) / max(abs(float(e_tot[0])), 1e-12))
                elif system_id == "thermal_network_3node":
                    max_abs_err = float(np.max(np.abs(y_arr - y_ref)))
                    l2_rel_err = float(
                        np.linalg.norm(y_arr - y_ref) / max(float(np.linalg.norm(y_ref)), 1e-12)
                    )
                    cons_drift = None
                    if abs(params["h_env"]) <= 1e-15 and abs(params["Q1"]) <= 1e-15:
                        e_th = params["C1"] * y_arr[0] + params["C2"] * y_arr[1] + params["C3"] * y_arr[2]
                        cons_drift = float(np.max(np.abs(e_th - e_th[0])) / max(abs(float(e_th[0])), 1e-12))
                else:
                    max_abs_err = float(np.max(np.abs(y_arr - y_ref)))
                    l2_rel_err = float(
                        np.linalg.norm(y_arr - y_ref) / max(float(np.linalg.norm(y_ref)), 1e-12)
                    )
                    cons_drift = None

                records.append(
                    {
                        "method": method,
                        "rtol": float(rtol),
                        "atol": float(atol),
                        "max_abs_error": max_abs_err,
                        "l2_rel_error": l2_rel_err,
                        "conservation_drift": cons_drift,
                        "nfev": int(stats["nfev"]),
                        "njev": int(stats["njev"]),
                        "elapsed_ms": round(float(solve_ms), 4),
                        "success": True,
                    }
                )
            except Exception as exc:
                records.append(
                    {
                        "method": method,
                        "rtol": float(rtol),
                        "atol": float(atol),
                        "max_abs_error": None,
                        "l2_rel_error": None,
                        "conservation_drift": None,
                        "nfev": 0,
                        "njev": 0,
                        "elapsed_ms": 0.0,
                        "success": False,
                        "error_message": str(exc),
                    }
                )

    # Compute empirical log-log convergence slopes per solver
    method_summaries: List[Dict[str, Any]] = []
    for method in req_methods:
        valid_recs = [
            r
            for r in records
            if r["method"] == method
            and r["success"]
            and r["max_abs_error"] is not None
            and r["max_abs_error"] > 1e-15
        ]
        if len(valid_recs) >= 2:
            log_rtol = np.log10([r["rtol"] for r in valid_recs])
            log_err = np.log10([r["max_abs_error"] for r in valid_recs])
            log_nfev = np.log10([max(1, r["nfev"]) for r in valid_recs])
            tol_slope = float(np.polyfit(log_rtol, log_err, 1)[0])
            # Empirical order p from error ~ NFEV^(-p)
            nfev_order = float(-np.polyfit(log_nfev, log_err, 1)[0]) if np.std(log_nfev) > 1e-9 else None
        else:
            tol_slope = None
            nfev_order = None

        all_m = [r for r in records if r["method"] == method and r["success"]]
        tightest = min(all_m, key=lambda r: r["rtol"]) if all_m else None
        method_summaries.append(
            {
                "method": method,
                "error_vs_rtol_slope": round(tol_slope, 3) if tol_slope is not None else None,
                "empirical_order_vs_nfev": round(nfev_order, 3) if nfev_order is not None else None,
                "tightest_rtol": tightest["rtol"] if tightest else None,
                "tightest_max_abs_error": tightest["max_abs_error"] if tightest else None,
                "tightest_nfev": tightest["nfev"] if tightest else None,
                "tightest_elapsed_ms": tightest["elapsed_ms"] if tightest else None,
            }
        )

    plotly_figures = build_convergence_figures(
        system_id=system_id,
        records=records,
        reference_type=reference_type,
    )
    elapsed_ms = (time.perf_counter() - t_wall_start) * 1000.0

    return sanitize_for_json(
        {
            "system_id": system_id,
            "reference_type": reference_type,
            "t_span": [t0, eval_t1],
            "records": records,
            "method_summaries": method_summaries,
            "plotly_figures": plotly_figures,
            "elapsed_ms": round(float(elapsed_ms), 3),
        }
    )
