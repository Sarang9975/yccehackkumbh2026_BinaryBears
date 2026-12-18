"""Registry of documented non-biological mathematical demonstration ODE systems.

CRITICAL SCOPE BOUNDARY:
All systems in this module are classical non-biological mathematical / physical
dynamical systems with exact analytical solutions, conservation laws, or phase-space
divergence identities used to verify the reusable SciPy numerical computing engine:
  1. damped_harmonic_oscillator — Damped Driven Harmonic Oscillator (Mechanical / RLC)
  2. lorenz_63                  — Lorenz-63 Atmospheric Convection System (Chaos)
  3. thermal_network_3node      — Coupled 3-Node Thermal Diffusion / Heat-Exchanger Network
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm


@dataclass(frozen=True)
class VariableSpec:
    """Metadata specification for a model parameter or initial condition."""

    name: str
    symbol: str
    label: str
    default: float
    min_value: float
    max_value: float
    units: str
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "symbol": self.symbol,
            "label": self.label,
            "default": self.default,
            "min": self.min_value,
            "max": self.max_value,
            "units": self.units,
            "description": self.description,
        }


@dataclass(frozen=True)
class OutputMetricSpec:
    """Scalar summary observable available for sensitivity analysis."""

    name: str
    label: str
    units: str
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "units": self.units,
            "description": self.description,
        }


@dataclass(frozen=True)
class MathSystemDefinition:
    """Complete definition of a documented non-biological ODE system."""

    system_id: str
    name: str
    short_name: str
    domain: str
    description: str
    latex_equations: List[str]
    state_variables: Tuple[str, ...]
    parameters: Tuple[VariableSpec, ...]
    initial_conditions: Tuple[VariableSpec, ...]
    default_t_span: Tuple[float, float]
    default_output_metric: str
    output_metrics: Tuple[OutputMetricSpec, ...]
    validation_criteria: str
    references: Tuple[str, ...]
    rhs: Callable[[float, np.ndarray, Dict[str, float]], np.ndarray]
    jacobian: Callable[[float, np.ndarray, Dict[str, float]], np.ndarray]
    validate_params: Callable[[Dict[str, float], Dict[str, float]], None]
    compute_derived_and_validation: Callable[
        [
            np.ndarray,
            np.ndarray,
            Dict[str, float],
            Dict[str, float],
            str,
            float,
            float,
        ],
        Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, Any]],
    ]
    compute_output_metric: Callable[
        [np.ndarray, np.ndarray, Dict[str, float], str], float
    ]
    rhs_batch: Optional[
        Callable[[float, np.ndarray, Dict[str, np.ndarray]], np.ndarray]
    ] = None
    baseline_label: str = ""
    epistemic_note: str = (
        "Non-biological mathematical verification system with exact analytical "
        "or conservation-law validation; serves as a verified computational substrate."
    )

    def default_parameters_dict(self) -> Dict[str, float]:
        return {p.name: float(p.default) for p in self.parameters}

    def default_initial_conditions_dict(self) -> Dict[str, float]:
        return {ic.name: float(ic.default) for ic in self.initial_conditions}

    def parameter_spec_map(self) -> Dict[str, VariableSpec]:
        return {p.name: p for p in self.parameters}

    def state_vector_from_dict(self, ic: Dict[str, float]) -> np.ndarray:
        return np.array([float(ic[spec.name]) for spec in self.initial_conditions], dtype=np.float64)

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "system_id": self.system_id,
            "name": self.name,
            "short_name": self.short_name,
            "domain": self.domain,
            "description": self.description,
            "latex_equations": list(self.latex_equations),
            "state_variables": list(self.state_variables),
            "parameters": [p.to_dict() for p in self.parameters],
            "initial_conditions": [ic.to_dict() for ic in self.initial_conditions],
            "default_t_span": list(self.default_t_span),
            "default_output_metric": self.default_output_metric,
            "output_metrics": [m.to_dict() for m in self.output_metrics],
            "validation_criteria": self.validation_criteria,
            "references": list(self.references),
            "epistemic_note": self.epistemic_note,
            "non_biological_verification_system": True,
        }


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _trapz_mean(t: np.ndarray, y: np.ndarray) -> float:
    span = float(t[-1] - t[0])
    if span <= 0.0:
        return float(np.mean(y))
    return float(np.trapz(y, t) / span)


def _trapz_rms(t: np.ndarray, y: np.ndarray) -> float:
    span = float(t[-1] - t[0])
    if span <= 0.0:
        return float(np.sqrt(np.mean(y ** 2)))
    return float(np.sqrt(max(0.0, float(np.trapz(y ** 2, t)) / span)))


def _l2_relative_error(num: np.ndarray, ref: np.ndarray) -> float:
    diff_norm = float(np.linalg.norm(num - ref))
    ref_norm = float(np.linalg.norm(ref))
    return diff_norm / max(ref_norm, 1e-12)


# ===========================================================================
# SYSTEM 1: Damped Driven Harmonic Oscillator (Mechanical / RLC Circuit)
# ===========================================================================

def _dho_validate_params(params: Dict[str, float], ic: Dict[str, float]) -> None:
    if params["mass"] <= 0.0:
        raise ValueError("mass must be strictly positive (> 0).")
    if params["damping"] < 0.0:
        raise ValueError("damping must be non-negative (>= 0).")
    if params["stiffness"] <= 0.0:
        raise ValueError("stiffness must be strictly positive (> 0).")
    if params["drive_freq"] < 0.0:
        raise ValueError("drive_freq must be non-negative (>= 0).")


def _dho_rhs(t: float, y: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    x, v = float(y[0]), float(y[1])
    m = params["mass"]
    c = params["damping"]
    k = params["stiffness"]
    f0 = params["drive_amp"]
    w = params["drive_freq"]
    acc = (f0 * math.cos(w * t) - c * v - k * x) / m
    return np.array([v, acc], dtype=np.float64)


def _dho_rhs_batch(t: float, y: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    x = y[0]
    v = y[1]
    acc = (params["drive_amp"] * np.cos(params["drive_freq"] * t) - params["damping"] * v - params["stiffness"] * x) / params["mass"]
    return np.vstack([v, acc])


def _dho_jacobian(t: float, y: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    m = params["mass"]
    c = params["damping"]
    k = params["stiffness"]
    return np.array([[0.0, 1.0], [-k / m, -c / m]], dtype=np.float64)


def dho_exact_solution(
    t: np.ndarray,
    params: Dict[str, float],
    ic: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact closed-form solution x(t), v(t) covering all damping & resonance regimes.

    Solves:
        m * x'' + c * x' + k * x = F0 * cos(w * t)
        x(t0) = x0,  x'(t0) = v0

    Handles:
      - Underdamped (zeta < 1)
      - Critically damped (zeta == 1, within |zeta - 1| <= 1e-11)
      - Overdamped (zeta > 1) using strictly decaying exponentials (overflow-free)
      - Undamped exact resonance (c == 0 and w == w0) and near-resonance stability
      - Arbitrary nonzero start time t0 = t[0]
    """
    t = np.asarray(t, dtype=np.float64)
    t0 = float(t[0])
    tau = t - t0

    m = float(params["mass"])
    c = float(params["damping"])
    k = float(params["stiffness"])
    f0 = float(params["drive_amp"])
    w = float(params["drive_freq"])
    x0 = float(ic["x0"])
    v0 = float(ic["v0"])

    w0 = math.sqrt(k / m)
    gamma = c / (2.0 * m)
    zeta = gamma / w0

    # --- 1. Particular solution x_p(t), v_p(t) ---
    denom_re = k - m * (w ** 2)
    denom_im = c * w
    delta = denom_re ** 2 + denom_im ** 2

    is_exact_resonant = (abs(f0) > 0.0) and (c <= 1e-14 * math.sqrt(m * k)) and (abs(w - w0) <= 1e-10 * w0)
    is_near_undamped_resonant = (
        (abs(f0) > 0.0)
        and (c <= 1e-14 * math.sqrt(m * k))
        and (not is_exact_resonant)
        and (abs(w - w0) <= 1e-5 * w0)
    )

    if abs(f0) == 0.0:
        x_p = np.zeros_like(t)
        v_p = np.zeros_like(t)
        xp_t0 = 0.0
        vp_t0 = 0.0
    elif is_exact_resonant:
        # m (x'' + w0^2 x) = F0 cos(w0 t) => x_p(t) = (F0 / (2 m w0)) * t * sin(w0 t)
        amp = f0 / (2.0 * m * w0)
        x_p = amp * t * np.sin(w0 * t)
        v_p = amp * (np.sin(w0 * t) + w0 * t * np.cos(w0 * t))
        xp_t0 = amp * t0 * math.sin(w0 * t0)
        vp_t0 = amp * (math.sin(w0 * t0) + w0 * t0 * math.cos(w0 * t0))
    elif is_near_undamped_resonant:
        # Cancellation-free beating formula relative to t0:
        # x_forced_zero_ic(t) satisfies zero ICs at t0 using sin((w0-w)tau/2) / (w0-w)
        # Solve directly via shift: F0 cos(w(t0+tau)) = F0 cos(w t0) cos(w tau) - F0 sin(w t0) sin(w tau)
        a_c = f0 * math.cos(w * t0)
        a_s = -f0 * math.sin(w * t0)
        w_sum = 0.5 * (w0 + w)
        w_diff = 0.5 * (w0 - w)
        # np.sinc(u) = sin(pi * u) / (pi * u)
        sinc_term = np.sinc((w_diff * tau) / math.pi)
        # Part from a_c cos(w tau): (a_c / (m*(w0^2 - w^2))) * (cos(w tau) - cos(w0 tau))
        #   = (a_c / (2 m w_sum)) * tau * sin(w_sum * tau) * sinc(w_diff * tau / pi)
        part_c = (a_c / (2.0 * m * w_sum)) * tau * np.sin(w_sum * tau) * sinc_term
        dpart_c = (a_c / (m * (w0 ** 2 - w ** 2))) * (-w * np.sin(w * tau) + w0 * np.sin(w0 * tau))
        # Part from a_s sin(w tau): (a_s / (m*(w0^2 - w^2))) * (sin(w tau) - (w/w0) sin(w0 tau))
        part_s = (a_s / (m * (w0 ** 2 - w ** 2))) * (np.sin(w * tau) - (w / w0) * np.sin(w0 * tau))
        dpart_s = (a_s * w / (m * (w0 ** 2 - w ** 2))) * (np.cos(w * tau) - np.cos(w0 * tau))
        x_p = part_c + part_s
        v_p = dpart_c + dpart_s
        xp_t0 = 0.0
        vp_t0 = 0.0
    else:
        a_coeff = f0 * denom_re / delta
        b_coeff = f0 * denom_im / delta
        cos_wt = np.cos(w * t)
        sin_wt = np.sin(w * t)
        x_p = a_coeff * cos_wt + b_coeff * sin_wt
        v_p = -w * a_coeff * sin_wt + w * b_coeff * cos_wt
        xp_t0 = a_coeff * math.cos(w * t0) + b_coeff * math.sin(w * t0)
        vp_t0 = -w * a_coeff * math.sin(w * t0) + w * b_coeff * math.cos(w * t0)

    # --- 2. Homogeneous solution x_h(tau), v_h(tau) matching residual ICs at t0 ---
    u0 = x0 - xp_t0
    w_init = v0 - vp_t0

    if abs(zeta - 1.0) <= 1e-11:
        regime = "critically_damped"
        exp_term = np.exp(-gamma * tau)
        c1 = u0
        c2 = w_init + gamma * u0
        x_h = exp_term * (c1 + c2 * tau)
        v_h = exp_term * (w_init - gamma * c2 * tau)
    elif zeta < 1.0:
        regime = "undamped_resonant" if is_exact_resonant else ("undamped" if c == 0.0 else "underdamped")
        wd = w0 * math.sqrt(max(0.0, 1.0 - zeta ** 2))
        exp_term = np.exp(-gamma * tau)
        c1 = u0
        c2 = (w_init + gamma * u0) / wd
        cos_wd = np.cos(wd * tau)
        sin_wd = np.sin(wd * tau)
        x_h = exp_term * (c1 * cos_wd + c2 * sin_wd)
        v_h = exp_term * ((-gamma * c1 + wd * c2) * cos_wd + (-gamma * c2 - wd * c1) * sin_wd)
    else:
        regime = "overdamped"
        mu = w0 * math.sqrt(zeta ** 2 - 1.0)
        # Both roots r1, r2 are strictly negative for m, k, c > 0 -> guaranteed overflow-free!
        r1 = -gamma + mu
        r2 = -gamma - mu
        a1 = (w_init - r2 * u0) / (r1 - r2)
        a2 = (r1 * u0 - w_init) / (r1 - r2)
        e1 = np.exp(r1 * tau)
        e2 = np.exp(r2 * tau)
        x_h = a1 * e1 + a2 * e2
        v_h = r1 * a1 * e1 + r2 * a2 * e2

    x_exact = x_h + x_p
    v_exact = v_h + v_p
    meta = {
        "regime": regime,
        "natural_freq_w0": float(w0),
        "damping_ratio_zeta": float(zeta),
        "is_resonant": bool(is_exact_resonant),
    }
    return x_exact, v_exact, meta


def _dho_output_metric(t: np.ndarray, y: np.ndarray, params: Dict[str, float], metric: str) -> float:
    x = y[0]
    v = y[1]
    e_total = 0.5 * params["mass"] * (v ** 2) + 0.5 * params["stiffness"] * (x ** 2)
    if metric == "peak_amplitude":
        return float(np.max(np.abs(x)))
    if metric == "rms_displacement":
        return _trapz_rms(t, x)
    if metric == "final_value":
        return float(x[-1])
    if metric == "max_energy":
        return float(np.max(e_total))
    if metric == "final_energy":
        return float(e_total[-1])
    raise ValueError(f"Unknown output_metric '{metric}' for damped_harmonic_oscillator.")


def _dho_derived_and_validation(
    t: np.ndarray,
    y: np.ndarray,
    params: Dict[str, float],
    ic: Dict[str, float],
    method: str,
    rtol: float,
    atol: float,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, Any]]:
    x = y[0]
    v = y[1]
    e_kin = 0.5 * params["mass"] * (v ** 2)
    e_pot = 0.5 * params["stiffness"] * (x ** 2)
    e_tot = e_kin + e_pot

    x_exact, v_exact, exact_meta = dho_exact_solution(t, params, ic)
    abs_err_x = np.abs(x - x_exact)
    max_abs_error = float(np.max(abs_err_x))
    l2_rel_error = _l2_relative_error(x, x_exact)
    max_abs_error_v = float(np.max(np.abs(v - v_exact)))

    # Conservative check when undamped AND unforced
    conservation_drift: Optional[float] = None
    if params["damping"] == 0.0 and params["drive_amp"] == 0.0:
        e0 = float(e_tot[0])
        conservation_drift = float(np.max(np.abs(e_tot - e0)) / max(abs(e0), 1e-12))

    threshold = 1e-4
    passed = bool(max_abs_error < threshold)

    series = {
        "x": x,
        "v": v,
        "x_analytical": x_exact,
        "v_analytical": v_exact,
        "abs_error": abs_err_x,
        "energy_kinetic": e_kin,
        "energy_potential": e_pot,
        "energy_total": e_tot,
    }
    summary_metrics = {
        "peak_amplitude": float(np.max(np.abs(x))),
        "rms_displacement": _trapz_rms(t, x),
        "final_value": float(x[-1]),
        "max_energy": float(np.max(e_tot)),
        "final_energy": float(e_tot[-1]),
        "damping_ratio_zeta": exact_meta["damping_ratio_zeta"],
        "natural_freq_w0": exact_meta["natural_freq_w0"],
    }
    validation = {
        "validation_type": "exact_analytical_solution",
        "max_abs_error": max_abs_error,
        "l2_rel_error": l2_rel_error,
        "velocity_max_abs_error": max_abs_error_v,
        "conservation_drift": conservation_drift,
        "regime": exact_meta["regime"],
        "threshold": threshold,
        "passed": passed,
        "details": (
            f"{method} agrees with exact closed-form {exact_meta['regime']} solution "
            f"(zeta={exact_meta['damping_ratio_zeta']:.4f}, w0={exact_meta['natural_freq_w0']:.4f} rad/s): "
            f"max|x - x_exact| = {max_abs_error:.3e}, L2 rel error = {l2_rel_error:.3e} "
            f"(pass threshold {threshold:.1e})."
        ),
    }
    return series, summary_metrics, validation


# ===========================================================================
# SYSTEM 2: Lorenz-63 Atmospheric Convection System (Nonlinear Chaos)
# ===========================================================================

def _lorenz_validate_params(params: Dict[str, float], ic: Dict[str, float]) -> None:
    if params["sigma"] <= 0.0:
        raise ValueError("sigma must be strictly positive (> 0).")
    if params["rho"] < 0.0:
        raise ValueError("rho must be non-negative (>= 0).")
    if params["beta"] <= 0.0:
        raise ValueError("beta must be strictly positive (> 0).")


def _lorenz_rhs(t: float, y: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    x, yv, z = float(y[0]), float(y[1]), float(y[2])
    sigma = params["sigma"]
    rho = params["rho"]
    beta = params["beta"]
    return np.array(
        [
            sigma * (yv - x),
            x * (rho - z) - yv,
            x * yv - beta * z,
        ],
        dtype=np.float64,
    )


def _lorenz_rhs_batch(t: float, y: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    x, yv, z = y[0], y[1], y[2]
    return np.vstack(
        [
            params["sigma"] * (yv - x),
            x * (params["rho"] - z) - yv,
            x * yv - params["beta"] * z,
        ]
    )


def _lorenz_jacobian(t: float, y: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    x, yv, z = float(y[0]), float(y[1]), float(y[2])
    sigma = params["sigma"]
    rho = params["rho"]
    beta = params["beta"]
    return np.array(
        [
            [-sigma, sigma, 0.0],
            [rho - z, -1.0, -x],
            [yv, x, -beta],
        ],
        dtype=np.float64,
    )


def _lorenz_output_metric(t: np.ndarray, y: np.ndarray, params: Dict[str, float], metric: str) -> float:
    x, yv, z = y[0], y[1], y[2]
    radius = np.sqrt(x ** 2 + yv ** 2 + z ** 2)
    if metric == "mean_z":
        return _trapz_mean(t, z)
    if metric == "max_z":
        return float(np.max(z))
    if metric == "rms_radius":
        return _trapz_rms(t, radius)
    if metric == "mean_radius":
        return _trapz_mean(t, radius)
    if metric == "final_z":
        return float(z[-1])
    raise ValueError(f"Unknown output_metric '{metric}' for lorenz_63.")


def _lorenz_derived_and_validation(
    t: np.ndarray,
    y: np.ndarray,
    params: Dict[str, float],
    ic: Dict[str, float],
    method: str,
    rtol: float,
    atol: float,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, Any]]:
    x, yv, z = y[0], y[1], y[2]
    radius = np.sqrt(x ** 2 + yv ** 2 + z ** 2)
    exact_divergence = -(params["sigma"] + 1.0 + params["beta"])
    divergence_arr = np.full_like(t, exact_divergence, dtype=np.float64)

    # 1. Numerical finite-difference check of Jacobian trace identity across trajectory points
    sample_idx = np.linspace(0, len(t) - 1, min(15, len(t)), dtype=int)
    eps_fd = 1e-6
    max_div_error = 0.0
    for idx in sample_idx:
        pt = y[:, idx]
        trace_fd = 0.0
        for dim in range(3):
            e_vec = np.zeros(3, dtype=np.float64)
            e_vec[dim] = eps_fd
            fp = _lorenz_rhs(float(t[idx]), pt + e_vec, params)[dim]
            fm = _lorenz_rhs(float(t[idx]), pt - e_vec, params)[dim]
            trace_fd += (fp - fm) / (2.0 * eps_fd)
        max_div_error = max(max_div_error, abs(trace_fd - exact_divergence))

    # 2. Shadow trajectory perturbation (delta0 = 1e-8) for finite-time Lyapunov indicator
    delta0 = 1e-8
    y0 = np.array([ic["x0"], ic["y0"], ic["z0"]], dtype=np.float64)
    y0_shadow = y0 + np.array([delta0, 0.0, 0.0], dtype=np.float64)
    rhs_wrapped = lambda tt, yy: _lorenz_rhs(tt, yy, params)
    jac_wrapped = lambda tt, yy: _lorenz_jacobian(tt, yy, params)
    shadow_kwargs: Dict[str, Any] = {
        "method": method,
        "t_eval": t,
        "rtol": rtol,
        "atol": atol,
    }
    if method in ("Radau", "BDF"):
        shadow_kwargs["jac"] = jac_wrapped
    shadow_sol = solve_ivp(rhs_wrapped, (float(t[0]), float(t[-1])), y0_shadow, **shadow_kwargs)
    if shadow_sol.success and shadow_sol.y.shape == y.shape:
        shadow_sep = np.linalg.norm(shadow_sol.y - y, axis=0)
    else:
        shadow_sep = np.full_like(t, delta0, dtype=np.float64)

    dt_arr = t - float(t[0])
    ftle_curve = np.zeros_like(t, dtype=np.float64)
    valid_dt = dt_arr > 1e-9
    ftle_curve[valid_dt] = np.log(np.maximum(shadow_sep[valid_dt], 1e-16) / delta0) / dt_arr[valid_dt]

    # Estimate finite-time Lyapunov exponent over exponential-growth regime before saturation
    growth_mask = (dt_arr >= 0.5) & (shadow_sep > 2.0 * delta0) & (shadow_sep < 1.0)
    if np.count_nonzero(growth_mask) >= 5:
        slope, _ = np.polyfit(dt_arr[growth_mask], np.log(shadow_sep[growth_mask] / delta0), 1)
        ftle_estimate = float(slope)
    else:
        ftle_estimate = float(ftle_curve[-1]) if len(ftle_curve) > 1 else 0.0

    # 3. High-order DOP853 reference trajectory for short-horizon agreement & predictability horizon
    ref_sol = solve_ivp(
        rhs_wrapped,
        (float(t[0]), float(t[-1])),
        y0,
        method="DOP853",
        t_eval=t,
        rtol=1e-11,
        atol=1e-13,
    )
    short_horizon_end = min(float(t[0]) + 5.0, float(t[-1]))
    short_mask = t <= (short_horizon_end + 1e-12)
    if ref_sol.success and ref_sol.y.shape == y.shape:
        ref_diff_norm = np.linalg.norm(y - ref_sol.y, axis=0)
        short_max_abs_err = float(np.max(np.abs(y[:, short_mask] - ref_sol.y[:, short_mask])))
        short_l2_rel_err = _l2_relative_error(y[:, short_mask], ref_sol.y[:, short_mask])
        exceed_idx = np.where(ref_diff_norm > 1.0)[0]
        if len(exceed_idx) > 0:
            predictability_horizon: Optional[float] = float(t[exceed_idx[0]] - t[0])
        else:
            predictability_horizon = float(t[-1] - t[0])
    else:
        ref_diff_norm = np.zeros_like(t)
        short_max_abs_err = float("nan")
        short_l2_rel_err = float("nan")
        predictability_horizon = None

    div_threshold = 1e-7
    short_l2_threshold = 1e-3
    passed = bool((max_div_error < div_threshold) and (not math.isnan(short_l2_rel_err)) and (short_l2_rel_err < short_l2_threshold))

    series = {
        "x": x,
        "y": yv,
        "z": z,
        "radius": radius,
        "divergence": divergence_arr,
        "shadow_separation": shadow_sep,
        "ftle_curve": ftle_curve,
        "ref_deviation_norm": ref_diff_norm,
    }
    summary_metrics = {
        "mean_z": _trapz_mean(t, z),
        "max_z": float(np.max(z)),
        "rms_radius": _trapz_rms(t, radius),
        "mean_radius": _trapz_mean(t, radius),
        "final_z": float(z[-1]),
        "exact_divergence": float(exact_divergence),
        "ftle_estimate": float(ftle_estimate),
        "predictability_horizon": float(predictability_horizon) if predictability_horizon is not None else 0.0,
    }
    validation = {
        "validation_type": "phase_space_divergence",
        "max_abs_error": short_max_abs_err,
        "l2_rel_error": short_l2_rel_err,
        "conservation_drift": None,
        "exact_divergence": float(exact_divergence),
        "jacobian_trace_error": float(max_div_error),
        "short_horizon_t_end": float(short_horizon_end),
        "predictability_horizon": predictability_horizon,
        "ftle_estimate": float(ftle_estimate),
        "threshold": short_l2_threshold,
        "passed": passed,
        "details": (
            f"Exact phase-space contraction tr(J) = -(sigma+1+beta) = {exact_divergence:.4f} "
            f"verified to {max_div_error:.2e}; {method} vs DOP853(1e-11) on [0, {short_horizon_end - float(t[0]):.1f}] "
            f"has L2 rel error = {short_l2_rel_err:.3e} (threshold {short_l2_threshold:.1e}); "
            f"Lyapunov predictability horizon ~ {predictability_horizon:.2f} time units "
            f"(FTLE ~ {ftle_estimate:.3f})."
        ),
    }
    return series, summary_metrics, validation


# ===========================================================================
# SYSTEM 3: Coupled 3-Node Thermal Diffusion / Heat-Exchanger Network
# ===========================================================================

def _thermal_validate_params(params: Dict[str, float], ic: Dict[str, float]) -> None:
    for c_key in ("C1", "C2", "C3"):
        if params[c_key] <= 0.0:
            raise ValueError(f"{c_key} must be strictly positive (> 0).")
    for g_key in ("G12", "G23", "h_env"):
        if params[g_key] < 0.0:
            raise ValueError(f"{g_key} must be non-negative (>= 0).")


def thermal_linear_system(params: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact linear ODE matrices A, b such that dT/dt = A T + b."""
    c1, c2, c3 = params["C1"], params["C2"], params["C3"]
    g12, g23 = params["G12"], params["G23"]
    h_env = params["h_env"]
    t_env = params["T_env"]
    q1 = params["Q1"]

    a_mat = np.array(
        [
            [-(g12 + h_env) / c1, g12 / c1, 0.0],
            [g12 / c2, -(g12 + g23 + h_env) / c2, g23 / c2],
            [0.0, g23 / c3, -(g23 + h_env) / c3],
        ],
        dtype=np.float64,
    )
    b_vec = np.array(
        [
            (q1 + h_env * t_env) / c1,
            (h_env * t_env) / c2,
            (h_env * t_env) / c3,
        ],
        dtype=np.float64,
    )
    return a_mat, b_vec


def thermal_exact_solution(
    t: np.ndarray,
    params: Dict[str, float],
    ic: Dict[str, float],
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Exact matrix-exponential trajectory T(t) and steady-state / equilibrium temperature.

    - Isolated (h_env == 0, Q1 == 0):
        T(t) = expm(A * (t - t0)) @ T(t0), exact equilibrium T_eq = sum(C_i T_i(0)) / sum(C_i)
    - Coupled / forced with heat loss (h_env > 0):
        A T* = -b solved via numpy.linalg.solve, T(t) = T* + expm(A * (t - t0)) @ (T(t0) - T*)
    - Adiabatic forced (h_env == 0, Q1 != 0):
        Augmented 4x4 block matrix exponential (exact even with singular A!)
    """
    t = np.asarray(t, dtype=np.float64)
    t0 = float(t[0])
    tau = t - t0
    a_mat, b_vec = thermal_linear_system(params)
    y0 = np.array([ic["T1_0"], ic["T2_0"], ic["T3_0"]], dtype=np.float64)

    is_isolated = (abs(params["h_env"]) <= 1e-15) and (abs(params["Q1"]) <= 1e-15)
    t_exact = np.empty((3, len(t)), dtype=np.float64)

    if is_isolated:
        c_vec = np.array([params["C1"], params["C2"], params["C3"]], dtype=np.float64)
        t_eq = float(np.dot(c_vec, y0) / np.sum(c_vec))
        t_steady = np.array([t_eq, t_eq, t_eq], dtype=np.float64)
        for i, dt in enumerate(tau):
            t_exact[:, i] = expm(a_mat * float(dt)) @ y0
        mode = "isolated_conservative"
    elif params["h_env"] > 1e-15:
        t_steady = np.linalg.solve(a_mat, -b_vec)
        delta0 = y0 - t_steady
        for i, dt in enumerate(tau):
            t_exact[:, i] = t_steady + expm(a_mat * float(dt)) @ delta0
        mode = "coupled_forced_dissipative"
    else:
        # Adiabatic forced: h_env == 0, Q1 != 0 -> augmented 4x4 block matrix exponential
        aug = np.zeros((4, 4), dtype=np.float64)
        aug[:3, :3] = a_mat
        aug[:3, 3] = b_vec
        y0_aug = np.array([y0[0], y0[1], y0[2], 1.0], dtype=np.float64)
        for i, dt in enumerate(tau):
            t_exact[:, i] = (expm(aug * float(dt)) @ y0_aug)[:3]
        t_steady = None
        mode = "adiabatic_forced"

    eigenvalues = np.sort(np.real(np.linalg.eigvals(a_mat))).tolist()
    meta = {
        "mode": mode,
        "is_isolated": is_isolated,
        "eigenvalues": [float(ev) for ev in eigenvalues],
        "steady_state": [float(v) for v in t_steady] if t_steady is not None else None,
    }
    return t_exact, t_steady, meta


def _thermal_rhs(t: float, y: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    a_mat, b_vec = thermal_linear_system(params)
    return a_mat @ y + b_vec


def _thermal_rhs_batch(t: float, y: np.ndarray, params: Dict[str, np.ndarray]) -> np.ndarray:
    t1, t2, t3 = y[0], y[1], y[2]
    g12 = params["G12"]
    g23 = params["G23"]
    h_env = params["h_env"]
    t_env = params["T_env"]
    q1 = params["Q1"]
    dt1 = (g12 * (t2 - t1) + q1 - h_env * (t1 - t_env)) / params["C1"]
    dt2 = (g12 * (t1 - t2) + g23 * (t3 - t2) - h_env * (t2 - t_env)) / params["C2"]
    dt3 = (g23 * (t2 - t3) - h_env * (t3 - t_env)) / params["C3"]
    return np.vstack([dt1, dt2, dt3])


def _thermal_jacobian(t: float, y: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    a_mat, _ = thermal_linear_system(params)
    return a_mat


def _thermal_output_metric(t: np.ndarray, y: np.ndarray, params: Dict[str, float], metric: str) -> float:
    spread = np.max(y, axis=0) - np.min(y, axis=0)
    energy = params["C1"] * y[0] + params["C2"] * y[1] + params["C3"] * y[2]
    if metric == "final_spread":
        return float(spread[-1])
    if metric == "mean_spread":
        return _trapz_mean(t, spread)
    if metric == "t3_final":
        return float(y[2, -1])
    if metric == "t1_final":
        return float(y[0, -1])
    if metric == "total_energy_final":
        return float(energy[-1])
    raise ValueError(f"Unknown output_metric '{metric}' for thermal_network_3node.")


def _thermal_derived_and_validation(
    t: np.ndarray,
    y: np.ndarray,
    params: Dict[str, float],
    ic: Dict[str, float],
    method: str,
    rtol: float,
    atol: float,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, Any]]:
    t1, t2, t3 = y[0], y[1], y[2]
    c_vec = np.array([params["C1"], params["C2"], params["C3"]], dtype=np.float64)
    energy_total = c_vec[0] * t1 + c_vec[1] * t2 + c_vec[2] * t3
    thermal_spread = np.max(y, axis=0) - np.min(y, axis=0)

    t_exact, t_steady, exact_meta = thermal_exact_solution(t, params, ic)
    abs_err_vec = np.max(np.abs(y - t_exact), axis=0)
    max_abs_error = float(np.max(abs_err_vec))
    l2_rel_error = _l2_relative_error(y, t_exact)

    e0 = float(energy_total[0])
    if exact_meta["is_isolated"]:
        conservation_drift: Optional[float] = float(
            np.max(np.abs(energy_total - e0)) / max(abs(e0), 1e-12)
        )
        t_eq = float(t_steady[0]) if t_steady is not None else float("nan")
        # Check conservation law (< 1e-7) AND exact expm agreement (< 1e-3 K)
        cons_threshold = 1e-7
        err_threshold = 1e-3
        passed = bool((conservation_drift < cons_threshold) and (max_abs_error < err_threshold))
        validation_type = "conservation_law"
        details = (
            f"Isolated 3-node thermal network exact energy conservation drift = "
            f"{conservation_drift:.3e} (threshold {cons_threshold:.1e}); "
            f"exact equilibrium T_eq = {t_eq:.3f} K; "
            f"{method} vs exact matrix exponential expm(A*t) max|dT| = {max_abs_error:.3e} K "
            f"(L2 rel error = {l2_rel_error:.3e})."
        )
    elif exact_meta["mode"] == "adiabatic_forced":
        expected_energy = e0 + params["Q1"] * (t - float(t[0]))
        conservation_drift = float(
            np.max(np.abs(energy_total - expected_energy)) / max(float(np.max(np.abs(expected_energy))), 1e-12)
        )
        err_threshold = 1e-3
        passed = bool((conservation_drift < 1e-7) and (max_abs_error < err_threshold))
        validation_type = "conservation_law"
        details = (
            f"Adiabatic forced thermal balance drift = {conservation_drift:.3e}; "
            f"{method} vs exact augmented expm max|dT| = {max_abs_error:.3e} K "
            f"(L2 rel error = {l2_rel_error:.3e})."
        )
    else:
        conservation_drift = None
        err_threshold = 1e-3
        passed = bool(max_abs_error < err_threshold)
        validation_type = "exact_analytical_solution"
        ss_str = ", ".join(f"{val:.2f} K" for val in (exact_meta["steady_state"] or []))
        details = (
            f"Coupled forced thermal network steady state T* = [{ss_str}] via numpy.linalg.solve(A, -b); "
            f"{method} vs exact T* + expm(A*t)(T0 - T*) max|dT| = {max_abs_error:.3e} K, "
            f"L2 rel error = {l2_rel_error:.3e} (threshold {err_threshold:.1e} K)."
        )

    series = {
        "T1": t1,
        "T2": t2,
        "T3": t3,
        "T1_analytical": t_exact[0],
        "T2_analytical": t_exact[1],
        "T3_analytical": t_exact[2],
        "energy_total": energy_total,
        "thermal_spread": thermal_spread,
        "abs_error": abs_err_vec,
    }
    summary_metrics = {
        "final_spread": float(thermal_spread[-1]),
        "mean_spread": _trapz_mean(t, thermal_spread),
        "t1_final": float(t1[-1]),
        "t2_final": float(t2[-1]),
        "t3_final": float(t3[-1]),
        "initial_energy": e0,
        "total_energy_final": float(energy_total[-1]),
        "equilibrium_or_steady_t1": float(t_steady[0]) if t_steady is not None else float(t1[-1]),
    }
    validation = {
        "validation_type": validation_type,
        "max_abs_error": max_abs_error,
        "l2_rel_error": l2_rel_error,
        "conservation_drift": conservation_drift,
        "thermal_mode": exact_meta["mode"],
        "steady_state": exact_meta["steady_state"],
        "eigenvalues": exact_meta["eigenvalues"],
        "threshold": err_threshold,
        "passed": passed,
        "details": details,
    }
    return series, summary_metrics, validation


# ===========================================================================
# SYSTEM REGISTRY
# ===========================================================================

SYSTEM_REGISTRY: Dict[str, MathSystemDefinition] = {
    "damped_harmonic_oscillator": MathSystemDefinition(
        system_id="damped_harmonic_oscillator",
        name="Damped Driven Harmonic Oscillator",
        short_name="Harmonic Oscillator",
        domain="Classical Mechanics / Linear RLC Circuit",
        description=(
            "Second-order linear non-autonomous mechanical oscillator (isomorphic to a series "
            "RLC circuit) subject to viscous damping and sinusoidal forcing. Covers underdamped, "
            "critically damped, overdamped, and undamped resonant regimes with an exact closed-form "
            "analytical solution."
        ),
        latex_equations=[
            r"m \ddot{x} + c \dot{x} + k x = F_0 \cos(\omega t)",
            r"\dot{x} = v, \quad \dot{v} = \frac{1}{m}\left(F_0 \cos(\omega t) - c v - k x\right)",
            r"E_{\mathrm{total}}(t) = \frac{1}{2} m v^2 + \frac{1}{2} k x^2, \quad \zeta = \frac{c}{2\sqrt{mk}}",
        ],
        state_variables=("x", "v"),
        parameters=(
            VariableSpec("mass", "m", "Mass", 1.0, 0.1, 20.0, "kg", "Inertial mass (or circuit inductance L)"),
            VariableSpec("damping", "c", "Damping", 0.25, 0.0, 20.0, "N*s/m", "Linear viscous damping coefficient (or resistance R)"),
            VariableSpec("stiffness", "k", "Stiffness", 4.0, 0.1, 50.0, "N/m", "Hookean spring stiffness (or inverse capacitance 1/C)"),
            VariableSpec("drive_amp", "F_0", "Drive Amplitude", 1.2, 0.0, 20.0, "N", "Amplitude of external sinusoidal forcing"),
            VariableSpec("drive_freq", r"\omega", "Drive Frequency", 1.5, 0.05, 15.0, "rad/s", "Angular frequency of external sinusoidal forcing"),
        ),
        initial_conditions=(
            VariableSpec("x0", "x(0)", "Initial Displacement", 1.0, -10.0, 10.0, "m", "Initial oscillator position"),
            VariableSpec("v0", "v(0)", "Initial Velocity", 0.0, -20.0, 20.0, "m/s", "Initial oscillator velocity"),
        ),
        default_t_span=(0.0, 20.0),
        default_output_metric="rms_displacement",
        output_metrics=(
            OutputMetricSpec("peak_amplitude", "Peak Displacement |x|_max", "m", "Maximum absolute displacement over [t0, t1]"),
            OutputMetricSpec("rms_displacement", "RMS Displacement", "m", "Time-averaged root-mean-square displacement"),
            OutputMetricSpec("final_value", "Final Displacement x(T)", "m", "Displacement at end of time span"),
            OutputMetricSpec("max_energy", "Peak Mechanical Energy", "J", "Maximum total mechanical energy E_k + E_p"),
            OutputMetricSpec("final_energy", "Final Mechanical Energy", "J", "Total mechanical energy at final time"),
        ),
        validation_criteria=(
            "Exact closed-form analytical solution x_exact(t) = x_h(t) + x_p(t) across underdamped, "
            "critically damped, overdamped, and undamped resonant regimes (pass: max_abs_error < 1e-4)."
        ),
        references=(
            "Hairer, Norsett, Wanner (1993), Solving Ordinary Differential Equations I: Nonstiff Problems, Springer.",
            "Taylor, J. R. (2005), Classical Mechanics, Chapter 5: Oscillations, University Science Books.",
        ),
        rhs=_dho_rhs,
        jacobian=_dho_jacobian,
        validate_params=_dho_validate_params,
        compute_derived_and_validation=_dho_derived_and_validation,
        compute_output_metric=_dho_output_metric,
        rhs_batch=_dho_rhs_batch,
        baseline_label="Underdamped Forced Harmonic Oscillator Baseline",
    ),
    "lorenz_63": MathSystemDefinition(
        system_id="lorenz_63",
        name="Lorenz-63 Atmospheric Convection System",
        short_name="Lorenz-63 Chaos",
        domain="Atmospheric Fluid Convection / Nonlinear Dynamical Systems",
        description=(
            "Classic 3D autonomous dissipative nonlinear ODE system modeling Rayleigh-Benard "
            "atmospheric convection. Exhibits deterministic chaos with constant phase-space "
            "volume contraction and exponential sensitivity to initial conditions."
        ),
        latex_equations=[
            r"\dot{x} = \sigma (y - x), \quad \dot{y} = x(\rho - z) - y, \quad \dot{z} = x y - \beta z",
            r"\nabla \cdot \mathbf{F} = \mathrm{tr}(J) = -(\sigma + 1 + \beta) < 0",
            r"r(t) = \sqrt{x^2 + y^2 + z^2}, \quad \lambda_{\mathrm{FTLE}}(t) = \frac{1}{t}\ln\frac{\|\delta(t)\|}{\delta_0}",
        ],
        state_variables=("x", "y", "z"),
        parameters=(
            VariableSpec("sigma", r"\sigma", "Prandtl Number", 10.0, 0.5, 30.0, "dimless", "Ratio of momentum diffusivity to thermal diffusivity"),
            VariableSpec("rho", r"\rho", "Rayleigh Ratio", 28.0, 0.5, 60.0, "dimless", "Normalized buoyancy driving parameter (chaos onset near 24.74)"),
            VariableSpec("beta", r"\beta", "Aspect Ratio", 8.0 / 3.0, 0.2, 10.0, "dimless", "Convection cell geometric factor (canonical 8/3)"),
        ),
        initial_conditions=(
            VariableSpec("x0", "x(0)", "Initial x(0)", 1.0, -30.0, 30.0, "dimless", "Initial convective roll intensity"),
            VariableSpec("y0", "y(0)", "Initial y(0)", 1.0, -30.0, 30.0, "dimless", "Initial horizontal temperature difference"),
            VariableSpec("z0", "z(0)", "Initial z(0)", 1.0, 0.0, 60.0, "dimless", "Initial vertical temperature profile distortion"),
        ),
        default_t_span=(0.0, 25.0),
        default_output_metric="mean_z",
        output_metrics=(
            OutputMetricSpec("mean_z", "Time-Averaged z", "dimless", "Mean vertical convection coordinate z over [t0, t1]"),
            OutputMetricSpec("max_z", "Peak z", "dimless", "Maximum vertical convection amplitude"),
            OutputMetricSpec("rms_radius", "RMS Phase Radius", "dimless", "Root-mean-square phase-space radius r(t)"),
            OutputMetricSpec("mean_radius", "Mean Phase Radius", "dimless", "Time-averaged phase-space radius r(t)"),
            OutputMetricSpec("final_z", "Final z(T)", "dimless", "Final vertical coordinate z(T)"),
        ),
        validation_criteria=(
            "Exact phase-space contraction identity tr(J) = -(sigma + 1 + beta) verified via "
            "numerical Jacobian (< 1e-7) plus cross-solver short-horizon agreement against "
            "high-order DOP853(rtol=1e-11) on [t0, min(t0+5, t1)] (< 1e-3 L2 rel error) with "
            "Lyapunov predictability horizon reporting."
        ),
        references=(
            "Lorenz, E. N. (1963), Deterministic Nonperiodic Flow, J. Atmos. Sci. 20(2):130-141.",
            "Strogatz, S. H. (2015), Nonlinear Dynamics and Chaos, 2nd Ed., Westview Press.",
        ),
        rhs=_lorenz_rhs,
        jacobian=_lorenz_jacobian,
        validate_params=_lorenz_validate_params,
        compute_derived_and_validation=_lorenz_derived_and_validation,
        compute_output_metric=_lorenz_output_metric,
        rhs_batch=_lorenz_rhs_batch,
        baseline_label="Lorenz-63 Canonical Chaotic Attractor Baseline",
    ),
    "thermal_network_3node": MathSystemDefinition(
        system_id="thermal_network_3node",
        name="Conservative 3-Node Thermal Diffusion Network",
        short_name="3-Node Thermal Network",
        domain="Heat Transfer / Lumped-Parameter Thermodynamics",
        description=(
            "Linear coupled 3-node thermal capacitance-conductance heat-exchanger network. "
            "Satisfies exact thermal energy conservation and equilibrium convergence when isolated "
            "(h_env = 0, Q1 = 0), and admits an exact matrix-exponential trajectory plus linear "
            "steady-state solution when coupled to ambient convection and source power."
        ),
        latex_equations=[
            r"C_i \frac{dT_i}{dt} = \sum_{j \neq i} G_{ij}(T_j - T_i) + Q_i - h_{\mathrm{env}}(T_i - T_{\mathrm{env}}), \quad i \in \{1, 2, 3\}",
            r"E_{\mathrm{th}}(t) = \sum_{i=1}^3 C_i T_i(t), \quad T_{\mathrm{eq}} = \frac{\sum_i C_i T_i(0)}{\sum_i C_i} \;\; (h_{\mathrm{env}}=Q_1=0)",
            r"\mathbf{T}(t) = \mathbf{T}^* + e^{A(t-t_0)}\left(\mathbf{T}(t_0) - \mathbf{T}^*\right), \quad A\mathbf{T}^* = -\mathbf{b}",
        ],
        state_variables=("T1", "T2", "T3"),
        parameters=(
            VariableSpec("C1", "C_1", "Node 1 Capacitance", 2.0, 0.2, 20.0, "J/K", "Thermal capacitance of Node 1 (source side)"),
            VariableSpec("C2", "C_2", "Node 2 Capacitance", 3.0, 0.2, 20.0, "J/K", "Thermal capacitance of Node 2 (central exchanger)"),
            VariableSpec("C3", "C_3", "Node 3 Capacitance", 5.0, 0.2, 20.0, "J/K", "Thermal capacitance of Node 3 (thermal sink)"),
            VariableSpec("G12", "G_{12}", "Conductance 1-2", 0.8, 0.01, 10.0, "W/K", "Inter-node thermal conductance between Node 1 and Node 2"),
            VariableSpec("G23", "G_{23}", "Conductance 2-3", 0.5, 0.01, 10.0, "W/K", "Inter-node thermal conductance between Node 2 and Node 3"),
            VariableSpec("h_env", r"h_{\mathrm{env}}", "Ambient Heat Loss", 0.0, 0.0, 5.0, "W/K", "Convective heat-loss coefficient to ambient (0 = isolated conservative)"),
            VariableSpec("T_env", r"T_{\mathrm{env}}", "Ambient Temperature", 293.15, 250.0, 350.0, "K", "Environment ambient temperature"),
            VariableSpec("Q1", "Q_1", "Node 1 Heat Input", 0.0, 0.0, 100.0, "W", "External heating power injected into Node 1 (0 = isolated)"),
        ),
        initial_conditions=(
            VariableSpec("T1_0", "T_1(0)", "Node 1 Initial Temp", 380.0, 250.0, 600.0, "K", "Initial temperature of Node 1"),
            VariableSpec("T2_0", "T_2(0)", "Node 2 Initial Temp", 320.0, 250.0, 600.0, "K", "Initial temperature of Node 2"),
            VariableSpec("T3_0", "T_3(0)", "Node 3 Initial Temp", 290.0, 250.0, 600.0, "K", "Initial temperature of Node 3"),
        ),
        default_t_span=(0.0, 30.0),
        default_output_metric="final_spread",
        output_metrics=(
            OutputMetricSpec("final_spread", "Final Thermal Spread", "K", "Equilibration temperature range max(T) - min(T) at t1"),
            OutputMetricSpec("mean_spread", "Mean Thermal Spread", "K", "Time-averaged temperature spread over [t0, t1]"),
            OutputMetricSpec("t3_final", "Node 3 Final Temp", "K", "Final temperature of sink Node 3"),
            OutputMetricSpec("t1_final", "Node 1 Final Temp", "K", "Final temperature of source Node 1"),
            OutputMetricSpec("total_energy_final", "Final Thermal Energy", "J", "Total network thermal energy sum(C_i T_i) at t1"),
        ),
        validation_criteria=(
            "Isolated mode (h_env=0, Q1=0): exact relative thermal energy conservation drift < 1e-7 "
            "plus exact equilibrium T_eq and matrix-exponential trajectory match; Coupled/forced mode: "
            "exact linear steady state A T* = -b and matrix exponential T* + expm(A*t)(T0 - T*) match (< 1e-3 K)."
        ),
        references=(
            "Incropera, DeWitt, Bergman, Lavine (2007), Fundamentals of Heat and Mass Transfer, Wiley.",
            "Moler, C., Van Loan, C. (2003), Nineteen Dubious Ways to Compute the Exponential of a Matrix, SIAM Review 45(1):3-49.",
        ),
        rhs=_thermal_rhs,
        jacobian=_thermal_jacobian,
        validate_params=_thermal_validate_params,
        compute_derived_and_validation=_thermal_derived_and_validation,
        compute_output_metric=_thermal_output_metric,
        rhs_batch=_thermal_rhs_batch,
        baseline_label="Isolated Conservative 3-Node Thermal Diffusion Baseline",
    ),
}


def get_system(system_id: str) -> MathSystemDefinition:
    """Lookup a documented mathematical system by ID."""
    if system_id not in SYSTEM_REGISTRY:
        valid = ", ".join(sorted(SYSTEM_REGISTRY.keys()))
        raise KeyError(f"Unknown mathematical system '{system_id}'. Valid systems: {valid}")
    return SYSTEM_REGISTRY[system_id]


def list_systems_metadata() -> List[Dict[str, Any]]:
    """Return full API metadata dicts for all registered mathematical systems."""
    return [sys_def.to_metadata_dict() for sys_def in SYSTEM_REGISTRY.values()]
