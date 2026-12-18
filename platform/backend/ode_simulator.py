"""Within-Host 5-Organ Coupled ODE & Intra-Host Mutant Selection Window (MSW) Simulator.

Solves a real target-cell-limited coupled multi-compartment ODE system across:
  Nasal, Lung, Gut, CNS, and Liver
using `scipy.integrate.solve_ivp` with adaptive immunity A(t), antibody neutralization
or antibiotic Hill PK/PD kinetics, inter-organ trafficking, and dual-strain competitive
co-infection to map the exact Mutant Selection Window (MSW) and Source-Sink seeding.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from scipy.integrate import solve_ivp

ORGANS = ["nasal", "lung", "gut", "cns", "liver"]

# Baseline anatomical compartment constants (biologically grounded target-cell-limited parameters)
# T0: initial susceptible target cells (arbitrary normalized density units), beta: baseline infectivity,
# p: viral production rate, delta: infected cell death rate, c: free virion clearance rate.
ORGAN_BASE_PARAMS: Dict[str, Dict[str, float]] = {
    "nasal": {"T0": 1.0, "beta": 2.35, "p": 3.4, "delta": 1.15, "c": 2.6},
    "lung":  {"T0": 1.4, "beta": 1.95, "p": 3.8, "delta": 0.95, "c": 2.2},
    "gut":   {"T0": 1.2, "beta": 1.25, "p": 2.5, "delta": 1.05, "c": 2.5},
    "cns":   {"T0": 0.5, "beta": 0.72, "p": 2.1, "delta": 0.70, "c": 1.8},
    "liver": {"T0": 0.9, "beta": 0.85, "p": 2.2, "delta": 0.90, "c": 2.3},
}

# Anatomical viral migration matrix M[dst, src] (day^-1)
# Nasal <-> Lung (micro-aspiration & mucociliary clearance), Lung -> Gut/Liver/CNS (hematogenous / olfactory)
MIGRATION_MATRIX = np.array(
    [
        # src: nasal, lung,  gut,   cns,   liver
        [0.00,  0.04,  0.00,  0.01,  0.00],  # -> nasal
        [0.14,  0.00,  0.01,  0.00,  0.01],  # -> lung
        [0.05,  0.06,  0.00,  0.00,  0.02],  # -> gut
        [0.025, 0.02,  0.00,  0.00,  0.00],  # -> cns (BBB gated)
        [0.01,  0.05,  0.03,  0.00,  0.00],  # -> liver
    ],
    dtype=np.float64,
)


def _solve_single_strain(
    receptor_affinity: float,
    antibody_neutralization: float,
    escape_fraction: float,
    viability_factor: float,
    preexisting_immunity: float,
    inoculum_log10: float,
    antibiotic_dose: float,
    fold_mic: float,
    organ_tropism: Dict[str, float],
    duration_days: float,
    t_eval: np.ndarray,
    is_mutant: bool,
) -> Dict[str, Any]:
    """Integrate 16 coupled ODEs: 5x(T_k, I_k, V_k) + Adaptive Immunity A(t)."""
    n_org = len(ORGANS)
    T0 = np.array([ORGAN_BASE_PARAMS[o]["T0"] for o in ORGANS], dtype=np.float64)
    beta_base = np.array([ORGAN_BASE_PARAMS[o]["beta"] for o in ORGANS], dtype=np.float64)
    p_base = np.array([ORGAN_BASE_PARAMS[o]["p"] for o in ORGANS], dtype=np.float64)
    delta_base = np.array([ORGAN_BASE_PARAMS[o]["delta"] for o in ORGANS], dtype=np.float64)
    c_base = np.array([ORGAN_BASE_PARAMS[o]["c"] for o in ORGANS], dtype=np.float64)

    trop_mult = np.array([max(0.15, float(organ_tropism.get(o, 1.0))) for o in ORGANS], dtype=np.float64)

    if is_mutant:
        beta = beta_base * receptor_affinity * trop_mult * (0.45 + 0.55 * viability_factor)
        p = p_base * (0.65 + 0.35 * viability_factor)
        eff_ab = antibody_neutralization * (1.0 - escape_fraction)
        eff_mic = max(1.0, fold_mic)
    else:
        beta = beta_base
        p = p_base
        eff_ab = antibody_neutralization
        eff_mic = 1.0

    # Antibiotic Hill PD kill/suppression rate (0 when antibiotic_dose == 0)
    # E_max = 3.2 day^-1 when dose >> MIC
    abx_suppression = (
        3.2 * (antibiotic_dose ** 2.0) / ((eff_mic ** 2.0) + (antibiotic_dose ** 2.0))
        if antibiotic_dose > 0.0
        else 0.0
    )

    # Initial state: nasal receives primary inoculum, others start at 0
    y0 = np.zeros(3 * n_org + 1, dtype=np.float64)
    y0[0:n_org] = T0
    # Convert inoculum_log10 (1..6) -> normalized viral density V_0
    v_init = 10.0 ** ((inoculum_log10 - 4.0) * 0.65 - 1.5)
    y0[2 * n_org] = v_init  # Nasal initial inoculum
    y0[3 * n_org] = preexisting_immunity

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        y_pos = np.maximum(y, 0.0)
        T = y_pos[0:n_org]
        I = y_pos[n_org : 2 * n_org]
        V = y_pos[2 * n_org : 3 * n_org]
        A = y_pos[3 * n_org]

        inf_flux = beta * T * V
        # Slow homeostatic target cell regeneration
        dT = 0.025 * (T0 - T) - inf_flux
        dI = inf_flux - (delta_base + 0.25 * A) * I

        # Inter-organ transport
        transport = MIGRATION_MATRIX @ V - np.sum(MIGRATION_MATRIX, axis=0) * V
        # Immune neutralization + antibiotic Hill suppression
        clearance = (c_base + 2.1 * eff_ab * (0.35 + A) + abx_suppression) * V
        dV = p * I - clearance + transport

        # Adaptive humoral/cellular immunity driven by total viral burden
        total_v = float(np.sum(V))
        dA = 0.58 * (total_v / (0.04 + total_v)) * (1.0 - A / 4.5) - 0.04 * A
        if t < 2.0 and preexisting_immunity == 0.0:
            dA *= 0.25  # realistic adaptive lag

        return np.concatenate([dT, dI, dV, [dA]])

    sol = solve_ivp(
        rhs,
        (0.0, duration_days),
        y0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-5,
        atol=1e-8,
    )
    if not sol.success:
        sol = solve_ivp(rhs, (0.0, duration_days), y0, t_eval=t_eval, method="Radau")

    Y = np.maximum(sol.y, 0.0)
    curves: Dict[str, List[float]] = {}
    metrics: Dict[str, Dict[str, float]] = {}

    for idx, organ in enumerate(ORGANS):
        V_raw = Y[2 * n_org + idx]
        # Map normalized V_raw to clinically interpretable log10 copies/mL (floor 0.0, typical peak 6-9)
        log10_v = np.log10(1.0 + V_raw * 1.0e7)
        curves[organ] = [round(float(x), 3) for x in log10_v]

        peak = float(np.max(log10_v))
        t_peak = float(t_eval[int(np.argmax(log10_v))])
        auc_val = float(np.trapezoid(log10_v, t_eval) if hasattr(np, "trapezoid") else np.trapz(log10_v, t_eval))
        cleared_idx = np.where((t_eval > t_peak) & (log10_v < 1.5))[0]
        clearance_day = float(t_eval[cleared_idx[0]]) if len(cleared_idx) > 0 else float(duration_days)
        metrics[organ] = {
            "peak_log10": round(peak, 3),
            "time_to_peak_days": round(t_peak, 2),
            "auc_log10_days": round(auc_val, 2),
            "clearance_day": round(clearance_day, 1),
        }

    immune_curve = [round(float(x), 3) for x in Y[3 * n_org]]
    return {
        "curves": curves,
        "metrics": metrics,
        "immune": immune_curve,
    }


def _solve_competitive_msw(
    receptor_affinity: float,
    antibody_neutralization: float,
    escape_fraction: float,
    viability_factor: float,
    preexisting_immunity: float,
    inoculum_log10: float,
    antibiotic_dose: float,
    fold_mic: float,
    organ_tropism: Dict[str, float],
    duration_days: float,
    t_eval: np.ndarray,
) -> Dict[str, Any]:
    """26-ODE Intra-Host Competitive WT vs Mutant Co-Infection & Mutant Selection Window (MSW)."""
    n_org = len(ORGANS)
    T0 = np.array([ORGAN_BASE_PARAMS[o]["T0"] for o in ORGANS], dtype=np.float64)
    beta_wt = np.array([ORGAN_BASE_PARAMS[o]["beta"] for o in ORGANS], dtype=np.float64)
    p_wt = np.array([ORGAN_BASE_PARAMS[o]["p"] for o in ORGANS], dtype=np.float64)
    delta_base = np.array([ORGAN_BASE_PARAMS[o]["delta"] for o in ORGANS], dtype=np.float64)
    c_base = np.array([ORGAN_BASE_PARAMS[o]["c"] for o in ORGANS], dtype=np.float64)

    trop_mult = np.array([max(0.15, float(organ_tropism.get(o, 1.0))) for o in ORGANS], dtype=np.float64)
    beta_mut = beta_wt * receptor_affinity * trop_mult * (0.45 + 0.55 * viability_factor)
    p_mut = p_wt * (0.65 + 0.35 * viability_factor)

    eff_ab_wt = antibody_neutralization
    eff_ab_mut = antibody_neutralization * (1.0 - escape_fraction)

    abx_wt = 3.2 * (antibiotic_dose ** 2.0) / (1.0 + antibiotic_dose ** 2.0) if antibiotic_dose > 0 else 0.0
    abx_mut = (
        3.2 * (antibiotic_dose ** 2.0) / ((max(1.0, fold_mic) ** 2.0) + antibiotic_dose ** 2.0)
        if antibiotic_dose > 0
        else 0.0
    )

    def _run_coinfection(ab_val: float, abx_w: float, abx_m: float, ab_m_val: float) -> np.ndarray:
        # State: T(5), Iw(5), Im(5), Vw(5), Vm(5), A(1) => 26 vars
        y0 = np.zeros(5 * n_org + 1, dtype=np.float64)
        y0[0:n_org] = T0
        v_init = 10.0 ** ((inoculum_log10 - 4.0) * 0.65 - 1.5)
        # Seed 95% WT + 5% de-novo/initial mutant subpopulation in nasal compartment
        y0[3 * n_org] = v_init * 0.95
        y0[4 * n_org] = v_init * 0.05
        y0[5 * n_org] = preexisting_immunity

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            yp = np.maximum(y, 0.0)
            T = yp[0:n_org]
            Iw = yp[n_org : 2 * n_org]
            Im = yp[2 * n_org : 3 * n_org]
            Vw = yp[3 * n_org : 4 * n_org]
            Vm = yp[4 * n_org : 5 * n_org]
            A = yp[5 * n_org]

            fw = beta_wt * T * Vw
            fm = beta_mut * T * Vm
            dT = 0.025 * (T0 - T) - fw - fm
            dIw = fw - (delta_base + 0.25 * A) * Iw
            dIm = fm - (delta_base + 0.25 * A) * Im

            tr_w = MIGRATION_MATRIX @ Vw - np.sum(MIGRATION_MATRIX, axis=0) * Vw
            tr_m = MIGRATION_MATRIX @ Vm - np.sum(MIGRATION_MATRIX, axis=0) * Vm

            cl_w = (c_base + 2.1 * ab_val * (0.35 + A) + abx_w) * Vw
            cl_m = (c_base + 2.1 * ab_m_val * (0.35 + A) + abx_m) * Vm

            # 1e-4 forward mutation rate from WT -> Mutant during replication
            mu = 2e-4
            dVw = (1.0 - mu) * p_wt * Iw - cl_w + tr_w
            dVm = mu * p_wt * Iw + p_mut * Im - cl_m + tr_m

            tot_v = float(np.sum(Vw + Vm))
            dA = 0.58 * (tot_v / (0.04 + tot_v)) * (1.0 - A / 4.5) - 0.04 * A
            if t < 2.0 and preexisting_immunity == 0.0:
                dA *= 0.25
            return np.concatenate([dT, dIw, dIm, dVw, dVm, [dA]])

        sol = solve_ivp(rhs, (0.0, duration_days), y0, t_eval=t_eval, method="RK45", rtol=1e-4, atol=1e-7)
        if not sol.success:
            sol = solve_ivp(rhs, (0.0, duration_days), y0, t_eval=t_eval, method="Radau")
        return np.maximum(sol.y, 0.0)

    Y = _run_coinfection(eff_ab_wt, abx_wt, abx_mut, eff_ab_mut)
    mutant_freq_curves: Dict[str, List[float]] = {}
    wt_comp_curves: Dict[str, List[float]] = {}
    mut_comp_curves: Dict[str, List[float]] = {}
    selective_adv: Dict[str, float] = {}

    for idx, organ in enumerate(ORGANS):
        Vw = Y[3 * n_org + idx]
        Vm = Y[4 * n_org + idx]
        tot = Vw + Vm
        freq = np.where(tot > 1e-10, (Vm / np.maximum(tot, 1e-12)) * 100.0, 0.0)
        mutant_freq_curves[organ] = [round(float(x), 2) for x in freq]
        wt_comp_curves[organ] = [round(float(np.log10(1.0 + x * 1e7)), 3) for x in Vw]
        mut_comp_curves[organ] = [round(float(np.log10(1.0 + x * 1e7)), 3) for x in Vm]

        # Organ R_eff ratio at early/mid pressure (A ~ 1.0)
        r_wt = (beta_wt[idx] * T0[idx] * p_wt[idx]) / (delta_base[idx] * (c_base[idx] + 2.1 * eff_ab_wt + abx_wt))
        r_mut = (beta_mut[idx] * T0[idx] * p_mut[idx]) / (delta_base[idx] * (c_base[idx] + 2.1 * eff_ab_mut + abx_mut))
        selective_adv[organ] = round(float(r_mut - r_wt), 3)

    final_nasal_freq = mutant_freq_curves["nasal"][-1]
    final_lung_freq = mutant_freq_curves["lung"][-1]
    max_lung_r = selective_adv["lung"]
    max_nasal_r = selective_adv["nasal"]

    if max_nasal_r > 0.15 or max_lung_r > 0.15:
        msw_status = "INSIDE_MSW_ESCAPE_SWEEP"
    elif antibody_neutralization > 2.2 or antibiotic_dose > fold_mic * 1.5:
        msw_status = "SUPPRESSED_ABOVE_MPC"
    else:
        msw_status = "WT_DOMINANT_BELOW_MSW"

    source_sink_alert = None
    if final_lung_freq > 55.0 and final_nasal_freq > 35.0:
        source_sink_alert = (
            f"Source-Sink Escape Seeding: Mutant reaches {final_lung_freq:.0f}% in Lung and "
            f"{final_nasal_freq:.0f}% in Nasal airway, enabling airborne onward transmission."
        )
    elif final_lung_freq > 50.0:
        source_sink_alert = (
            f"Deep-Lung Selective Sweep: Mutant outcompetes WT in Lung ({final_lung_freq:.0f}% share) "
            f"under sub-sterilizing immune/drug pressure."
        )

    # 13-point MSW sweep across immune neutralization (or antibiotic dose if bacterial AMR)
    msw_sweep: List[Dict[str, float]] = []
    if antibiotic_dose > 0.0 or fold_mic > 1.5:
        pressures = np.linspace(0.0, max(6.0, fold_mic * 0.25), 13)
        sweep_param = "antibiotic_dose"
    else:
        pressures = np.linspace(0.0, 3.2, 13)
        sweep_param = "antibody_neutralization"

    for p_val in pressures:
        p_f = float(p_val)
        if sweep_param == "antibody_neutralization":
            ab_w_s = p_f
            ab_m_s = p_f * (1.0 - escape_fraction)
            abx_w_s, abx_m_s = abx_wt, abx_mut
        else:
            ab_w_s, ab_m_s = eff_ab_wt, eff_ab_mut
            abx_w_s = 3.2 * (p_f ** 2.0) / (1.0 + p_f ** 2.0)
            abx_m_s = 3.2 * (p_f ** 2.0) / ((max(1.0, fold_mic) ** 2.0) + p_f ** 2.0)

        r_w = (beta_wt[1] * T0[1] * p_wt[1]) / (delta_base[1] * (c_base[1] + 2.1 * ab_w_s + abx_w_s))
        r_m = (beta_mut[1] * T0[1] * p_mut[1]) / (delta_base[1] * (c_base[1] + 2.1 * ab_m_s + abx_m_s))
        msw_sweep.append(
            {
                "pressure": round(p_f, 2),
                "wt_reff": round(float(r_w), 3),
                "mutant_reff": round(float(r_m), 3),
                "selective_advantage": round(float(r_m - r_w), 3),
            }
        )

    return {
        "msw_status": msw_status,
        "sweep_parameter": sweep_param,
        "selective_advantage": selective_adv,
        "source_sink_alert": source_sink_alert,
        "mutant_frequency_pct": mutant_freq_curves,
        "wt_coinfection_curves": wt_comp_curves,
        "mutant_coinfection_curves": mut_comp_curves,
        "msw_sweep": msw_sweep,
    }


def simulate_within_host_ode(
    receptor_affinity: float = 1.0,
    antibody_neutralization: float = 0.65,
    escape_fraction: float = 0.55,
    viability_factor: float = 1.0,
    preexisting_immunity: float = 0.25,
    inoculum_log10: float = 3.5,
    antibiotic_dose: float = 0.0,
    fold_mic: float = 1.0,
    organ_tropism: Optional[Dict[str, float]] = None,
    duration_days: float = 21.0,
    include_msw: bool = True,
) -> Dict[str, Any]:
    """Run coupled 5-organ ODE kinetic simulation for WT vs Mutant (+ optional competitive MSW)."""
    trop = organ_tropism or {o: 1.0 for o in ORGANS}
    n_pts = 85
    t_eval = np.linspace(0.0, float(duration_days), n_pts)

    wt_res = _solve_single_strain(
        receptor_affinity=1.0,
        antibody_neutralization=antibody_neutralization,
        escape_fraction=0.0,
        viability_factor=1.0,
        preexisting_immunity=preexisting_immunity,
        inoculum_log10=inoculum_log10,
        antibiotic_dose=antibiotic_dose,
        fold_mic=1.0,
        organ_tropism={o: 1.0 for o in ORGANS},
        duration_days=duration_days,
        t_eval=t_eval,
        is_mutant=False,
    )
    mut_res = _solve_single_strain(
        receptor_affinity=receptor_affinity,
        antibody_neutralization=antibody_neutralization,
        escape_fraction=escape_fraction,
        viability_factor=viability_factor,
        preexisting_immunity=preexisting_immunity,
        inoculum_log10=inoculum_log10,
        antibiotic_dose=antibiotic_dose,
        fold_mic=fold_mic,
        organ_tropism=trop,
        duration_days=duration_days,
        t_eval=t_eval,
        is_mutant=True,
    )

    # Summary comparative deltas
    wt_auc_total = sum(wt_res["metrics"][o]["auc_log10_days"] for o in ORGANS)
    mut_auc_total = sum(mut_res["metrics"][o]["auc_log10_days"] for o in ORGANS)
    burden_delta_pct = round(((mut_auc_total - wt_auc_total) / max(wt_auc_total, 1e-6)) * 100.0, 1)

    organ_deltas = {
        o: round(mut_res["metrics"][o]["peak_log10"] - wt_res["metrics"][o]["peak_log10"], 3)
        for o in ORGANS
    }

    payload: Dict[str, Any] = {
        "t_days": [round(float(x), 2) for x in t_eval],
        "wt_curves": wt_res["curves"],
        "mutant_curves": mut_res["curves"],
        "wt_immune": wt_res["immune"],
        "mutant_immune": mut_res["immune"],
        "wt_metrics": wt_res["metrics"],
        "mutant_metrics": mut_res["metrics"],
        "organ_peak_deltas": organ_deltas,
        "systemic_burden_delta_pct": burden_delta_pct,
        "parameters_used": {
            "receptor_affinity": receptor_affinity,
            "antibody_neutralization": antibody_neutralization,
            "escape_fraction": escape_fraction,
            "viability_factor": viability_factor,
            "preexisting_immunity": preexisting_immunity,
            "inoculum_log10": inoculum_log10,
            "antibiotic_dose": antibiotic_dose,
            "fold_mic": fold_mic,
        },
    }

    if include_msw:
        payload["msw"] = _solve_competitive_msw(
            receptor_affinity=receptor_affinity,
            antibody_neutralization=antibody_neutralization,
            escape_fraction=escape_fraction,
            viability_factor=viability_factor,
            preexisting_immunity=preexisting_immunity,
            inoculum_log10=inoculum_log10,
            antibiotic_dose=antibiotic_dose,
            fold_mic=fold_mic,
            organ_tropism=trop,
            duration_days=duration_days,
            t_eval=t_eval,
        )

    return payload
