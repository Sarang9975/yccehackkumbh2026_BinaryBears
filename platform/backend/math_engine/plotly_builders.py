"""Dark-theme Plotly JSON figure specification builders for Mathematical Computing.

Theme adheres to AegisSci tactical scientific styling:
  - Canvas background: #09090B (paper) / #101115 (plot)
  - Palette: Teal (#2DD4BF), Rose (#FB7185), Amber (#FBBF24), Violet (#A78BFA), Sky (#38BDF8)
  - Typography: JetBrains Mono, monospace
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

PAPER_BG = "#09090B"
PLOT_BG = "#101115"
GRID_COLOR = "rgba(255, 255, 255, 0.08)"
LINE_COLOR = "#27272A"
TEXT_COLOR = "#E4E4E7"
MUTED_TEXT = "#A1A1AA"
FONT_FAMILY = "JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, monospace"

PALETTE = {
    "teal": "#2DD4BF",
    "rose": "#FB7185",
    "amber": "#FBBF24",
    "violet": "#A78BFA",
    "sky": "#38BDF8",
    "emerald": "#34D399",
    "slate": "#94A3B8",
}

METHOD_COLORS = {
    "RK23": PALETTE["rose"],
    "RK45": PALETTE["teal"],
    "DOP853": PALETTE["sky"],
    "Radau": PALETTE["amber"],
    "BDF": PALETTE["violet"],
}

METHOD_SYMBOLS = {
    "RK23": "triangle-up",
    "RK45": "circle",
    "DOP853": "diamond",
    "Radau": "square",
    "BDF": "cross",
}


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats into JSON-safe Python values."""
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    return obj


def _to_list(arr: Any) -> List[Optional[float]]:
    if isinstance(arr, np.ndarray):
        return [
            None if (math.isnan(float(x)) or math.isinf(float(x))) else float(x)
            for x in arr
        ]
    return sanitize_for_json(list(arr))


def _base_layout(
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 360,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    layout: Dict[str, Any] = {
        "title": {
            "text": title,
            "font": {"family": FONT_FAMILY, "size": 13, "color": TEXT_COLOR},
            "x": 0.02,
            "xanchor": "left",
        },
        "paper_bgcolor": PAPER_BG,
        "plot_bgcolor": PLOT_BG,
        "font": {"family": FONT_FAMILY, "size": 11, "color": TEXT_COLOR},
        "height": height,
        "margin": {"l": 58, "r": 54, "t": 44, "b": 48},
        "hovermode": "closest",
        "legend": {
            "bgcolor": "rgba(16, 17, 21, 0.85)",
            "bordercolor": LINE_COLOR,
            "borderwidth": 1,
            "font": {"size": 10, "color": TEXT_COLOR},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 1.0,
        },
        "xaxis": {
            "title": {"text": xaxis_title, "font": {"size": 11, "color": MUTED_TEXT}},
            "gridcolor": GRID_COLOR,
            "zerolinecolor": LINE_COLOR,
            "linecolor": LINE_COLOR,
            "tickfont": {"size": 10, "color": MUTED_TEXT},
        },
        "yaxis": {
            "title": {"text": yaxis_title, "font": {"size": 11, "color": MUTED_TEXT}},
            "gridcolor": GRID_COLOR,
            "zerolinecolor": LINE_COLOR,
            "linecolor": LINE_COLOR,
            "tickfont": {"size": 10, "color": MUTED_TEXT},
        },
    }
    if extra:
        layout.update(extra)
    return layout


def build_simulation_figures(
    system_id: str,
    t: np.ndarray,
    series: Dict[str, np.ndarray],
    validation: Dict[str, Any],
    params: Dict[str, float],
    method: str,
) -> Dict[str, Dict[str, Any]]:
    """Generate trajectory, phase portrait (2D/3D), and error/energy Plotly specs."""
    t_list = _to_list(t)

    if system_id == "damped_harmonic_oscillator":
        return _build_dho_figures(t_list, series, validation, method)
    if system_id == "lorenz_63":
        return _build_lorenz_figures(t_list, series, validation, method)
    if system_id == "thermal_network_3node":
        return _build_thermal_figures(t_list, series, validation, method)
    raise KeyError(f"Unsupported system_id for Plotly builder: {system_id}")


def _build_dho_figures(
    t_list: List[Optional[float]],
    series: Dict[str, np.ndarray],
    validation: Dict[str, Any],
    method: str,
) -> Dict[str, Dict[str, Any]]:
    x_list = _to_list(series["x"])
    v_list = _to_list(series["v"])
    x_exact_list = _to_list(series["x_analytical"])
    abs_err = np.maximum(series["abs_error"], 1e-16)

    trajectory = {
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"x(t) [{method}]",
                "x": t_list,
                "y": x_list,
                "line": {"color": PALETTE["teal"], "width": 2.2},
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "x_exact(t) [Analytical]",
                "x": t_list,
                "y": x_exact_list,
                "line": {"color": PALETTE["amber"], "width": 1.6, "dash": "dash"},
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "v(t) [Velocity]",
                "x": t_list,
                "y": v_list,
                "line": {"color": PALETTE["rose"], "width": 1.4, "dash": "dot"},
                "opacity": 0.8,
            },
        ],
        "layout": _base_layout(
            title=f"Oscillator Trajectory vs Exact Analytical ({validation.get('regime', '')})",
            xaxis_title="Time t (s)",
            yaxis_title="Displacement x (m) / Velocity v (m/s)",
        ),
    }

    phase_portrait = {
        "data": [
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": "Phase Trajectory (x, v)",
                "x": x_list,
                "y": v_list,
                "line": {"color": PALETTE["teal"], "width": 1.6},
                "marker": {
                    "size": 3.5,
                    "color": t_list,
                    "colorscale": [[0.0, PALETTE["teal"]], [0.5, PALETTE["violet"]], [1.0, PALETTE["rose"]]],
                    "colorbar": {
                        "title": {"text": "t (s)", "font": {"size": 10, "color": MUTED_TEXT}},
                        "thickness": 10,
                        "tickfont": {"size": 9, "color": MUTED_TEXT},
                    },
                },
            },
            {
                "type": "scatter",
                "mode": "markers",
                "name": "Initial State (t0)",
                "x": [x_list[0]],
                "y": [v_list[0]],
                "marker": {"size": 9, "color": PALETTE["amber"], "symbol": "diamond"},
            },
        ],
        "layout": _base_layout(
            title="2D Phase Portrait (x vs v)",
            xaxis_title="Displacement x (m)",
            yaxis_title="Velocity v (m/s)",
        ),
    }

    error_or_energy = {
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Total Energy E(t)",
                "x": t_list,
                "y": _to_list(series["energy_total"]),
                "line": {"color": PALETTE["amber"], "width": 2.0},
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Kinetic E_k(t)",
                "x": t_list,
                "y": _to_list(series["energy_kinetic"]),
                "line": {"color": PALETTE["sky"], "width": 1.2},
                "opacity": 0.7,
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Potential E_p(t)",
                "x": t_list,
                "y": _to_list(series["energy_potential"]),
                "line": {"color": PALETTE["emerald"], "width": 1.2},
                "opacity": 0.7,
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "|x - x_exact| (log)",
                "x": t_list,
                "y": _to_list(abs_err),
                "yaxis": "y2",
                "line": {"color": PALETTE["rose"], "width": 1.5, "dash": "dot"},
            },
        ],
        "layout": _base_layout(
            title="Mechanical Energy Decomposition & Analytical Residual",
            xaxis_title="Time t (s)",
            yaxis_title="Mechanical Energy (J)",
            extra={
                "yaxis2": {
                    "title": {"text": "|x - x_exact| (m)", "font": {"size": 10, "color": PALETTE["rose"]}},
                    "overlaying": "y",
                    "side": "right",
                    "type": "log",
                    "showgrid": False,
                    "tickfont": {"size": 9, "color": PALETTE["rose"]},
                }
            },
        ),
    }
    return sanitize_for_json(
        {
            "trajectory": trajectory,
            "phase_portrait": phase_portrait,
            "error_or_energy": error_or_energy,
        }
    )


def _build_lorenz_figures(
    t_list: List[Optional[float]],
    series: Dict[str, np.ndarray],
    validation: Dict[str, Any],
    method: str,
) -> Dict[str, Dict[str, Any]]:
    x_list = _to_list(series["x"])
    y_list = _to_list(series["y"])
    z_list = _to_list(series["z"])

    trajectory = {
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "x(t) Convective Roll",
                "x": t_list,
                "y": x_list,
                "line": {"color": PALETTE["teal"], "width": 1.7},
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "y(t) Horizontal Temp",
                "x": t_list,
                "y": y_list,
                "line": {"color": PALETTE["amber"], "width": 1.5},
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "z(t) Vertical Temp",
                "x": t_list,
                "y": z_list,
                "line": {"color": PALETTE["rose"], "width": 1.7},
            },
        ],
        "layout": _base_layout(
            title=f"Lorenz-63 State Evolution [{method}] (div F = {validation.get('exact_divergence', 0.0):.3f})",
            xaxis_title="Dimensionless Time t",
            yaxis_title="State Coordinates (x, y, z)",
        ),
    }

    phase_portrait = {
        "data": [
            {
                "type": "scatter3d",
                "mode": "lines",
                "name": "Lorenz-63 Strange Attractor",
                "x": x_list,
                "y": y_list,
                "z": z_list,
                "line": {
                    "width": 3.0,
                    "color": t_list,
                    "colorscale": [[0.0, PALETTE["teal"]], [0.5, PALETTE["violet"]], [1.0, PALETTE["rose"]]],
                    "colorbar": {
                        "title": {"text": "t", "font": {"size": 10, "color": MUTED_TEXT}},
                        "thickness": 10,
                        "tickfont": {"size": 9, "color": MUTED_TEXT},
                    },
                },
            },
            {
                "type": "scatter3d",
                "mode": "markers",
                "name": "Initial State",
                "x": [x_list[0]],
                "y": [y_list[0]],
                "z": [z_list[0]],
                "marker": {"size": 5, "color": PALETTE["amber"], "symbol": "diamond"},
            },
        ],
        "layout": {
            "title": {
                "text": "3D Lorenz-63 Phase-Space Attractor (scatter3d)",
                "font": {"family": FONT_FAMILY, "size": 13, "color": TEXT_COLOR},
                "x": 0.02,
                "xanchor": "left",
            },
            "paper_bgcolor": PAPER_BG,
            "font": {"family": FONT_FAMILY, "size": 11, "color": TEXT_COLOR},
            "height": 400,
            "margin": {"l": 12, "r": 12, "t": 40, "b": 12},
            "scene": {
                "bgcolor": PLOT_BG,
                "xaxis": {"title": "x", "gridcolor": GRID_COLOR, "backgroundcolor": PLOT_BG, "showbackground": True},
                "yaxis": {"title": "y", "gridcolor": GRID_COLOR, "backgroundcolor": PLOT_BG, "showbackground": True},
                "zaxis": {"title": "z", "gridcolor": GRID_COLOR, "backgroundcolor": PLOT_BG, "showbackground": True},
            },
            "legend": {
                "bgcolor": "rgba(16, 17, 21, 0.85)",
                "bordercolor": LINE_COLOR,
                "borderwidth": 1,
                "font": {"size": 10, "color": TEXT_COLOR},
            },
        },
    }

    shadow_sep = np.maximum(series["shadow_separation"], 1e-16)
    ref_dev = np.maximum(series["ref_deviation_norm"], 1e-16)
    error_or_energy = {
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Shadow Perturbation ||delta(t)|| (delta0=1e-8)",
                "x": t_list,
                "y": _to_list(shadow_sep),
                "line": {"color": PALETTE["rose"], "width": 2.0},
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"||{method} - DOP853_ref||",
                "x": t_list,
                "y": _to_list(ref_dev),
                "line": {"color": PALETTE["amber"], "width": 1.6, "dash": "dash"},
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Phase Radius r(t)",
                "x": t_list,
                "y": _to_list(series["radius"]),
                "yaxis": "y2",
                "line": {"color": PALETTE["teal"], "width": 1.3},
                "opacity": 0.75,
            },
        ],
        "layout": _base_layout(
            title=f"Chaotic Shadow Divergence & Predictability Horizon (~{validation.get('predictability_horizon', 0.0):.2f})",
            xaxis_title="Dimensionless Time t",
            yaxis_title="Trajectory Separation (log scale)",
            extra={
                "yaxis": {
                    "title": {"text": "Trajectory Separation ||delta||", "font": {"size": 11, "color": MUTED_TEXT}},
                    "type": "log",
                    "gridcolor": GRID_COLOR,
                    "linecolor": LINE_COLOR,
                    "tickfont": {"size": 10, "color": MUTED_TEXT},
                },
                "yaxis2": {
                    "title": {"text": "Radius r(t)", "font": {"size": 10, "color": PALETTE["teal"]}},
                    "overlaying": "y",
                    "side": "right",
                    "showgrid": False,
                    "tickfont": {"size": 9, "color": PALETTE["teal"]},
                },
            },
        ),
    }

    return sanitize_for_json(
        {
            "trajectory": trajectory,
            "phase_portrait": phase_portrait,
            "error_or_energy": error_or_energy,
        }
    )


def _build_thermal_figures(
    t_list: List[Optional[float]],
    series: Dict[str, np.ndarray],
    validation: Dict[str, Any],
    method: str,
) -> Dict[str, Dict[str, Any]]:
    t1_list = _to_list(series["T1"])
    t2_list = _to_list(series["T2"])
    t3_list = _to_list(series["T3"])

    traces: List[Dict[str, Any]] = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"T1(t) [{method}]",
            "x": t_list,
            "y": t1_list,
            "line": {"color": PALETTE["rose"], "width": 2.2},
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"T2(t) [{method}]",
            "x": t_list,
            "y": t2_list,
            "line": {"color": PALETTE["amber"], "width": 2.2},
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": f"T3(t) [{method}]",
            "x": t_list,
            "y": t3_list,
            "line": {"color": PALETTE["teal"], "width": 2.2},
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "T1_exact (expm)",
            "x": t_list,
            "y": _to_list(series["T1_analytical"]),
            "line": {"color": "#FDA4AF", "width": 1.2, "dash": "dash"},
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "T3_exact (expm)",
            "x": t_list,
            "y": _to_list(series["T3_analytical"]),
            "line": {"color": "#99F6E4", "width": 1.2, "dash": "dash"},
        },
    ]

    steady = validation.get("steady_state")
    if steady and validation.get("thermal_mode") == "isolated_conservative":
        t_eq = float(steady[0])
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": f"Exact T_eq ({t_eq:.2f} K)",
                "x": [t_list[0], t_list[-1]],
                "y": [t_eq, t_eq],
                "line": {"color": PALETTE["violet"], "width": 1.4, "dash": "dot"},
            }
        )

    trajectory = {
        "data": traces,
        "layout": _base_layout(
            title=f"3-Node Thermal Diffusion Trajectory ({validation.get('thermal_mode', '')})",
            xaxis_title="Time t (s)",
            yaxis_title="Temperature T_i (K)",
        ),
    }

    phase_traces: List[Dict[str, Any]] = [
        {
            "type": "scatter3d",
            "mode": "lines",
            "name": "State Trajectory (T1, T2, T3)",
            "x": t1_list,
            "y": t2_list,
            "z": t3_list,
            "line": {
                "width": 4.0,
                "color": t_list,
                "colorscale": [[0.0, PALETTE["rose"]], [0.5, PALETTE["amber"]], [1.0, PALETTE["teal"]]],
            },
        },
        {
            "type": "scatter3d",
            "mode": "markers",
            "name": "Initial T(0)",
            "x": [t1_list[0]],
            "y": [t2_list[0]],
            "z": [t3_list[0]],
            "marker": {"size": 5, "color": PALETTE["rose"], "symbol": "circle"},
        },
    ]
    if steady:
        phase_traces.append(
            {
                "type": "scatter3d",
                "mode": "markers",
                "name": "Exact Equilibrium / Steady State T*",
                "x": [float(steady[0])],
                "y": [float(steady[1])],
                "z": [float(steady[2])],
                "marker": {"size": 6, "color": PALETTE["teal"], "symbol": "diamond"},
            }
        )

    phase_portrait = {
        "data": phase_traces,
        "layout": {
            "title": {
                "text": "3D Thermal Equilibration Trajectory (T1, T2, T3)",
                "font": {"family": FONT_FAMILY, "size": 13, "color": TEXT_COLOR},
                "x": 0.02,
                "xanchor": "left",
            },
            "paper_bgcolor": PAPER_BG,
            "font": {"family": FONT_FAMILY, "size": 11, "color": TEXT_COLOR},
            "height": 380,
            "margin": {"l": 12, "r": 12, "t": 40, "b": 12},
            "scene": {
                "bgcolor": PLOT_BG,
                "xaxis": {"title": "T1 (K)", "gridcolor": GRID_COLOR, "backgroundcolor": PLOT_BG, "showbackground": True},
                "yaxis": {"title": "T2 (K)", "gridcolor": GRID_COLOR, "backgroundcolor": PLOT_BG, "showbackground": True},
                "zaxis": {"title": "T3 (K)", "gridcolor": GRID_COLOR, "backgroundcolor": PLOT_BG, "showbackground": True},
            },
            "legend": {
                "bgcolor": "rgba(16, 17, 21, 0.85)",
                "bordercolor": LINE_COLOR,
                "borderwidth": 1,
                "font": {"size": 10, "color": TEXT_COLOR},
            },
        },
    }

    error_or_energy = {
        "data": [
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Total Thermal Energy E_th(t)",
                "x": t_list,
                "y": _to_list(series["energy_total"]),
                "line": {"color": PALETTE["teal"], "width": 2.2},
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": "Thermal Spread max(T) - min(T)",
                "x": t_list,
                "y": _to_list(series["thermal_spread"]),
                "yaxis": "y2",
                "line": {"color": PALETTE["amber"], "width": 1.8, "dash": "dash"},
            },
        ],
        "layout": _base_layout(
            title="Thermal Energy Conservation & Equilibration Spread",
            xaxis_title="Time t (s)",
            yaxis_title="Total Thermal Energy sum(C_i T_i) (J)",
            extra={
                "yaxis2": {
                    "title": {"text": "Temperature Spread (K)", "font": {"size": 10, "color": PALETTE["amber"]}},
                    "overlaying": "y",
                    "side": "right",
                    "showgrid": False,
                    "tickfont": {"size": 9, "color": PALETTE["amber"]},
                }
            },
        ),
    }

    return sanitize_for_json(
        {
            "trajectory": trajectory,
            "phase_portrait": phase_portrait,
            "error_or_energy": error_or_energy,
        }
    )


def build_sensitivity_figures(
    system_id: str,
    output_metric: str,
    baseline_output: float,
    oat_sensitivities: List[Dict[str, Any]],
    sobol_indices: List[Dict[str, Any]],
    sweep_2d: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build Tornado (OAT), Sobol S1/ST grouped bars, and optional 2D sweep contour heatmap."""
    # Reverse order for horizontal bar chart so highest-impact parameter sits at top
    oat_ordered = list(reversed(oat_sensitivities))
    oat_labels = [f"{item['parameter']} (E={item['elasticity']:+.2f})" for item in oat_ordered]
    delta_low = [float(item["delta_low"]) for item in oat_ordered]
    delta_high = [float(item["delta_high"]) for item in oat_ordered]

    tornado = {
        "data": [
            {
                "type": "bar",
                "orientation": "h",
                "name": "Low Perturbation (-delta)",
                "y": oat_labels,
                "x": delta_low,
                "marker": {"color": PALETTE["rose"]},
            },
            {
                "type": "bar",
                "orientation": "h",
                "name": "High Perturbation (+delta)",
                "y": oat_labels,
                "x": delta_high,
                "marker": {"color": PALETTE["teal"]},
            },
        ],
        "layout": _base_layout(
            title=f"OAT Local Elasticity Tornado — {output_metric} (baseline={baseline_output:.4g})",
            xaxis_title=f"Delta {output_metric} relative to baseline",
            yaxis_title="Parameter",
            height=340,
            extra={
                "barmode": "overlay",
                "margin": {"l": 148, "r": 24, "t": 44, "b": 46},
                "shapes": [
                    {
                        "type": "line",
                        "x0": 0.0,
                        "x1": 0.0,
                        "y0": -0.5,
                        "y1": max(0.5, len(oat_labels) - 0.5),
                        "line": {"color": TEXT_COLOR, "width": 1.2, "dash": "dot"},
                    }
                ],
            },
        ),
    }

    sobol_params = [item["parameter"] for item in sobol_indices]
    s1_vals = [float(item["S1"]) for item in sobol_indices]
    st_vals = [float(item["ST"]) for item in sobol_indices]
    s1_err = [float(item.get("S1_conf", 0.0)) for item in sobol_indices]
    st_err = [float(item.get("ST_conf", 0.0)) for item in sobol_indices]

    sobol_bars = {
        "data": [
            {
                "type": "bar",
                "name": "First-Order S_i (Main Effect)",
                "x": sobol_params,
                "y": s1_vals,
                "error_y": {"type": "data", "array": s1_err, "visible": True, "color": "#CBD5E1", "thickness": 1.2},
                "marker": {"color": PALETTE["teal"]},
            },
            {
                "type": "bar",
                "name": "Total-Order S_Ti (Main + Interactions)",
                "x": sobol_params,
                "y": st_vals,
                "error_y": {"type": "data", "array": st_err, "visible": True, "color": "#FDE68A", "thickness": 1.2},
                "marker": {"color": PALETTE["amber"]},
            },
        ],
        "layout": _base_layout(
            title=f"Sobol Global Sensitivity Indices (Jansen QMC) — {system_id} ({output_metric})",
            xaxis_title="Model Parameter",
            yaxis_title="Variance Fraction (S_i / S_Ti)",
            height=340,
            extra={
                "barmode": "group",
                "yaxis": {
                    "title": {"text": "Sobol Index (0 to 1)", "font": {"size": 11, "color": MUTED_TEXT}},
                    "range": [0.0, max(1.05, max(st_vals, default=1.0) + 0.1)],
                    "gridcolor": GRID_COLOR,
                    "linecolor": LINE_COLOR,
                    "tickfont": {"size": 10, "color": MUTED_TEXT},
                },
            },
        ),
    }

    figures: Dict[str, Dict[str, Any]] = {
        "tornado": tornado,
        "sobol_bars": sobol_bars,
    }

    if sweep_2d is not None:
        sweep_heatmap = {
            "data": [
                {
                    "type": "contour",
                    "x": sweep_2d["x_values"],
                    "y": sweep_2d["y_values"],
                    "z": sweep_2d["z_matrix"],
                    "colorscale": [
                        [0.0, "#0F172A"],
                        [0.25, "#0D9488"],
                        [0.55, "#2DD4BF"],
                        [0.8, "#FBBF24"],
                        [1.0, "#FB7185"],
                    ],
                    "contours": {"coloring": "heatmap", "showlabels": True, "labelfont": {"size": 9, "color": TEXT_COLOR}},
                    "colorbar": {
                        "title": {"text": output_metric, "font": {"size": 10, "color": MUTED_TEXT}},
                        "thickness": 12,
                        "tickfont": {"size": 9, "color": MUTED_TEXT},
                    },
                }
            ],
            "layout": _base_layout(
                title=f"2D Response Surface: {output_metric} vs ({sweep_2d['param_x']}, {sweep_2d['param_y']})",
                xaxis_title=sweep_2d["param_x"],
                yaxis_title=sweep_2d["param_y"],
                height=360,
            ),
        }
        figures["sweep_heatmap"] = sweep_heatmap

    return sanitize_for_json(figures)


def build_convergence_figures(
    system_id: str,
    records: List[Dict[str, Any]],
    reference_type: str,
) -> Dict[str, Dict[str, Any]]:
    """Build log-log convergence curves: error vs rtol and error vs NFEV Pareto frontier."""
    methods_seen: List[str] = []
    for rec in records:
        if rec["method"] not in methods_seen:
            methods_seen.append(rec["method"])

    traces_tol: List[Dict[str, Any]] = []
    traces_nfev: List[Dict[str, Any]] = []

    for method in methods_seen:
        m_recs = [r for r in records if r["method"] == method and r.get("success", True)]
        m_recs.sort(key=lambda r: r["rtol"], reverse=True)
        rtols = [float(r["rtol"]) for r in m_recs]
        errs = [max(float(r["max_abs_error"]), 1e-16) for r in m_recs]
        nfevs = [int(r["nfev"]) for r in m_recs]
        color = METHOD_COLORS.get(method, PALETTE["slate"])
        symbol = METHOD_SYMBOLS.get(method, "circle")

        traces_tol.append(
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": method,
                "x": rtols,
                "y": errs,
                "line": {"color": color, "width": 2.2},
                "marker": {"size": 7, "color": color, "symbol": symbol},
            }
        )
        traces_nfev.append(
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": method,
                "x": nfevs,
                "y": errs,
                "line": {"color": color, "width": 2.2},
                "marker": {"size": 7, "color": color, "symbol": symbol},
                "text": [f"rtol={r:.0e}, {rec['elapsed_ms']:.2f} ms" for r, rec in zip(rtols, m_recs)],
            }
        )

    convergence_error_vs_tol = {
        "data": traces_tol,
        "layout": _base_layout(
            title=f"Solver Accuracy vs Tolerance ({system_id} — {reference_type})",
            xaxis_title="Relative Tolerance (rtol, log scale)",
            yaxis_title="Max Absolute Error (L_inf, log scale)",
            height=360,
            extra={
                "xaxis": {
                    "title": {"text": "Relative Tolerance (rtol)", "font": {"size": 11, "color": MUTED_TEXT}},
                    "type": "log",
                    "autorange": "reversed",
                    "gridcolor": GRID_COLOR,
                    "linecolor": LINE_COLOR,
                    "tickfont": {"size": 10, "color": MUTED_TEXT},
                },
                "yaxis": {
                    "title": {"text": "Max Absolute Error (L_inf)", "font": {"size": 11, "color": MUTED_TEXT}},
                    "type": "log",
                    "gridcolor": GRID_COLOR,
                    "linecolor": LINE_COLOR,
                    "tickfont": {"size": 10, "color": MUTED_TEXT},
                },
            },
        ),
    }

    efficiency_error_vs_nfev = {
        "data": traces_nfev,
        "layout": _base_layout(
            title=f"Work-Precision Pareto Frontier: Error vs Function Evaluations ({system_id})",
            xaxis_title="RHS Function Evaluations (NFEV, log scale)",
            yaxis_title="Max Absolute Error (L_inf, log scale)",
            height=360,
            extra={
                "xaxis": {
                    "title": {"text": "Function Evaluations (NFEV)", "font": {"size": 11, "color": MUTED_TEXT}},
                    "type": "log",
                    "gridcolor": GRID_COLOR,
                    "linecolor": LINE_COLOR,
                    "tickfont": {"size": 10, "color": MUTED_TEXT},
                },
                "yaxis": {
                    "title": {"text": "Max Absolute Error (L_inf)", "font": {"size": 11, "color": MUTED_TEXT}},
                    "type": "log",
                    "gridcolor": GRID_COLOR,
                    "linecolor": LINE_COLOR,
                    "tickfont": {"size": 10, "color": MUTED_TEXT},
                },
            },
        ),
    }

    return sanitize_for_json(
        {
            "convergence_error_vs_tol": convergence_error_vs_tol,
            "efficiency_error_vs_nfev": efficiency_error_vs_nfev,
        }
    )
