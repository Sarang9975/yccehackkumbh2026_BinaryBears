"""Reproducible Numerical Solver Benchmark Suite for AegisSci Mathematical Computing.

Measures:
  1. Analytical accuracy (L_inf, L_2 relative error) across all 4 regimes of the
     Damped Driven Harmonic Oscillator (underdamped, critically damped, overdamped,
     undamped resonant) against exact closed-form solutions.
  2. Exact isolated thermal energy conservation drift & equilibrium convergence plus
     forced coupled matrix-exponential (scipy.linalg.expm + numpy.linalg.solve) match
     for the 3-Node Thermal Diffusion Network.
  3. Phase-space contraction identity tr(J) = -(sigma + 1 + beta), short-horizon
     accuracy vs DOP853(1e-12), and Lyapunov predictability horizon for Lorenz-63.
  4. Multi-solver convergence orders (error vs rtol slope & empirical NFEV order),
     accuracy vs NFEV, energy conservation drift, and wall-clock latency across
     RK23, RK45, DOP853, Radau, and BDF on:
       - damped_harmonic_oscillator (non-stiff oscillatory)
       - lorenz_63 (chaotic nonlinear, short horizon [0, 5])
       - thermal_network_3node (isolated conservative linear)
       - thermal_network_3node_stiff (stiff linear heat exchanger, stiffness ratio ~3e4)
  5. Global Sobol (Jansen QMC, N=256) & OAT local elasticity sensitivity profiles across
     all 3 documented non-biological systems.

Saves structured reproducible output to: platform/cache/math_benchmark_results.json
"""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "platform" / "backend"
CACHE_DIR = REPO_ROOT / "platform" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = CACHE_DIR / "math_benchmark_results.json"

sys.path.insert(0, str(BACKEND_DIR))

from math_engine.plotly_builders import sanitize_for_json
from math_engine.sensitivity import run_convergence_analysis, run_sensitivity_analysis
from math_engine.solver import run_simulation
from math_engine.systems import get_system, thermal_linear_system

SOLVERS = ["RK23", "RK45", "DOP853", "Radau", "BDF"]
TOLERANCES = [1e-3, 1e-5, 1e-7, 1e-9]


def benchmark_dho_regimes() -> List[Dict[str, Any]]:
    """Verify exact closed-form analytical agreement across all 4 DHO regimes."""
    regimes = [
        {
            "name": "underdamped_forced",
            "params": {"mass": 1.0, "damping": 0.25, "stiffness": 4.0, "drive_amp": 1.2, "drive_freq": 1.5},
            "ic": {"x0": 1.0, "v0": 0.0},
            "t_span": [0.0, 20.0],
        },
        {
            "name": "critically_damped_forced",
            "params": {"mass": 1.0, "damping": 4.0, "stiffness": 4.0, "drive_amp": 1.0, "drive_freq": 1.5},
            "ic": {"x0": 1.0, "v0": 2.0},
            "t_span": [0.0, 20.0],
        },
        {
            "name": "overdamped_forced",
            "params": {"mass": 1.0, "damping": 6.0, "stiffness": 4.0, "drive_amp": 1.0, "drive_freq": 1.0},
            "ic": {"x0": 1.5, "v0": -0.5},
            "t_span": [0.0, 20.0],
        },
        {
            "name": "undamped_exact_resonance",
            "params": {"mass": 1.0, "damping": 0.0, "stiffness": 4.0, "drive_amp": 1.0, "drive_freq": 2.0},
            "ic": {"x0": 0.0, "v0": 0.0},
            "t_span": [0.0, 20.0],
        },
        {
            "name": "undamped_unforced_conservative",
            "params": {"mass": 1.0, "damping": 0.0, "stiffness": 4.0, "drive_amp": 0.0, "drive_freq": 1.0},
            "ic": {"x0": 1.0, "v0": 0.5},
            "t_span": [0.0, 20.0],
        },
    ]
    rows: List[Dict[str, Any]] = []
    for cfg in regimes:
        for method in ("RK45", "DOP853", "Radau"):
            res = run_simulation(
                system_id="damped_harmonic_oscillator",
                parameters=cfg["params"],
                initial_conditions=cfg["ic"],
                t_span=cfg["t_span"],
                n_points=400,
                method=method,
                rtol=1e-7,
                atol=1e-10,
                persist=False,
                include_figures=False,
            )
            val = res["validation"]
            rows.append(
                {
                    "regime_case": cfg["name"],
                    "detected_regime": val["regime"],
                    "zeta": res["summary_metrics"]["damping_ratio_zeta"],
                    "method": method,
                    "rtol": 1e-7,
                    "max_abs_error": val["max_abs_error"],
                    "l2_rel_error": val["l2_rel_error"],
                    "conservation_drift": val["conservation_drift"],
                    "nfev": res["solver_stats"]["nfev"],
                    "elapsed_ms": res["elapsed_ms"],
                    "passed": val["passed"],
                }
            )
    return rows


def benchmark_thermal_modes() -> List[Dict[str, Any]]:
    """Verify isolated conservation + coupled forced steady-state expm accuracy."""
    modes = [
        {
            "name": "isolated_conservative",
            "params": {
                "C1": 2.0, "C2": 3.0, "C3": 5.0,
                "G12": 0.8, "G23": 0.5,
                "h_env": 0.0, "T_env": 293.15, "Q1": 0.0,
            },
            "ic": {"T1_0": 380.0, "T2_0": 320.0, "T3_0": 290.0},
            "t_span": [0.0, 30.0],
        },
        {
            "name": "coupled_forced_dissipative",
            "params": {
                "C1": 2.0, "C2": 3.0, "C3": 5.0,
                "G12": 0.8, "G23": 0.5,
                "h_env": 0.3, "T_env": 293.15, "Q1": 35.0,
            },
            "ic": {"T1_0": 310.0, "T2_0": 300.0, "T3_0": 295.0},
            "t_span": [0.0, 40.0],
        },
        {
            "name": "adiabatic_forced",
            "params": {
                "C1": 2.0, "C2": 3.0, "C3": 5.0,
                "G12": 0.8, "G23": 0.5,
                "h_env": 0.0, "T_env": 293.15, "Q1": 20.0,
            },
            "ic": {"T1_0": 300.0, "T2_0": 300.0, "T3_0": 300.0},
            "t_span": [0.0, 30.0],
        },
    ]
    rows: List[Dict[str, Any]] = []
    for cfg in modes:
        for method in SOLVERS:
            res = run_simulation(
                system_id="thermal_network_3node",
                parameters=cfg["params"],
                initial_conditions=cfg["ic"],
                t_span=cfg["t_span"],
                n_points=400,
                method=method,
                rtol=1e-7,
                atol=1e-10,
                persist=False,
                include_figures=False,
            )
            val = res["validation"]
            rows.append(
                {
                    "mode_case": cfg["name"],
                    "method": method,
                    "rtol": 1e-7,
                    "max_abs_error": val["max_abs_error"],
                    "l2_rel_error": val["l2_rel_error"],
                    "conservation_drift": val["conservation_drift"],
                    "steady_state": val["steady_state"],
                    "nfev": res["solver_stats"]["nfev"],
                    "njev": res["solver_stats"]["njev"],
                    "elapsed_ms": res["elapsed_ms"],
                    "passed": val["passed"],
                }
            )
    return rows


def benchmark_lorenz_verification() -> List[Dict[str, Any]]:
    """Verify Lorenz-63 Jacobian trace identity and predictability horizon across solvers."""
    rows: List[Dict[str, Any]] = []
    for method in SOLVERS:
        res = run_simulation(
            system_id="lorenz_63",
            method=method,
            rtol=1e-7,
            atol=1e-10,
            n_points=500,
            persist=False,
            include_figures=False,
        )
        val = res["validation"]
        rows.append(
            {
                "method": method,
                "rtol": 1e-7,
                "exact_divergence": val["exact_divergence"],
                "jacobian_trace_error": val["jacobian_trace_error"],
                "short_horizon_max_abs_error": val["max_abs_error"],
                "short_horizon_l2_rel_error": val["l2_rel_error"],
                "predictability_horizon": val["predictability_horizon"],
                "ftle_estimate": val["ftle_estimate"],
                "nfev": res["solver_stats"]["nfev"],
                "njev": res["solver_stats"]["njev"],
                "elapsed_ms": res["elapsed_ms"],
                "passed": val["passed"],
            }
        )
    return rows


def benchmark_convergence_suite() -> Dict[str, Any]:
    """Run full multi-solver convergence sweeps across all 3 systems + stiff thermal case."""
    suite: Dict[str, Any] = {}

    for sid in ("damped_harmonic_oscillator", "lorenz_63", "thermal_network_3node"):
        conv = run_convergence_analysis(
            system_id=sid,
            methods=SOLVERS,
            tolerances=TOLERANCES,
            n_points=300,
        )
        suite[sid] = {
            "reference_type": conv["reference_type"],
            "t_span": conv["t_span"],
            "method_summaries": conv["method_summaries"],
            "records": conv["records"],
        }

    # Stiff 3-node thermal network (eigenvalue stiffness ratio ~ 1e4)
    stiff_params = {
        "C1": 0.02, "C2": 0.5, "C3": 10.0,
        "G12": 40.0, "G23": 0.25,
        "h_env": 0.05, "T_env": 293.15, "Q1": 25.0,
    }
    stiff_ic = {"T1_0": 420.0, "T2_0": 340.0, "T3_0": 295.0}
    a_mat, _ = thermal_linear_system(stiff_params)
    eigs = np.sort(np.abs(np.real(np.linalg.eigvals(a_mat))))
    stiffness_ratio = float(eigs[-1] / max(eigs[0], 1e-15))

    stiff_conv = run_convergence_analysis(
        system_id="thermal_network_3node",
        parameters=stiff_params,
        initial_conditions=stiff_ic,
        t_span=[0.0, 20.0],
        methods=SOLVERS,
        tolerances=TOLERANCES,
        n_points=300,
    )
    suite["thermal_network_3node_stiff"] = {
        "reference_type": stiff_conv["reference_type"],
        "t_span": stiff_conv["t_span"],
        "eigenvalues": [float(v) for v in np.sort(np.real(np.linalg.eigvals(a_mat)))],
        "stiffness_ratio": round(stiffness_ratio, 2),
        "method_summaries": stiff_conv["method_summaries"],
        "records": stiff_conv["records"],
    }
    return suite


def benchmark_sensitivity_suite() -> Dict[str, Any]:
    """Run Sobol (Jansen QMC, N=256) and OAT sensitivity across all 3 systems."""
    out: Dict[str, Any] = {}
    for sid in ("damped_harmonic_oscillator", "lorenz_63", "thermal_network_3node"):
        sens = run_sensitivity_analysis(
            system_id=sid,
            perturbation_frac=0.15,
            n_samples=256,
            sweep_grid_size=0,  # skip heatmap grid in benchmark json for compactness
        )
        out[sid] = {
            "output_metric": sens["output_metric"],
            "baseline_output": sens["baseline_output"],
            "n_samples_used": sens["n_samples_used"],
            "total_evaluations": sens["total_evaluations"],
            "elapsed_ms": sens["elapsed_ms"],
            "oat_sensitivities": sens["oat_sensitivities"],
            "sobol_indices": sens["sobol_indices"],
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("AegisSci Mathematical Computing — Reproducible Numerical Solver Benchmark")
    print("=" * 78)

    dho_regimes = benchmark_dho_regimes()
    print("\n[1/5] Damped Harmonic Oscillator Analytical Regime Verification (rtol=1e-7):")
    print(f"{'Regime Case':<32} {'Method':<8} {'Max Abs Err':>12} {'L2 Rel Err':>12} {'NFEV':>7} {'ms':>7}")
    for r in dho_regimes:
        print(
            f"{r['regime_case']:<32} {r['method']:<8} {r['max_abs_error']:>12.3e} "
            f"{r['l2_rel_error']:>12.3e} {r['nfev']:>7d} {r['elapsed_ms']:>7.2f}"
        )

    thermal_modes = benchmark_thermal_modes()
    print("\n[2/5] 3-Node Thermal Network Conservation & Matrix Exponential Verification (rtol=1e-7):")
    print(f"{'Mode':<26} {'Method':<8} {'Max Err (K)':>12} {'Cons Drift':>12} {'NFEV':>7} {'ms':>7}")
    for r in thermal_modes:
        cd = f"{r['conservation_drift']:.3e}" if r["conservation_drift"] is not None else "N/A"
        print(
            f"{r['mode_case']:<26} {r['method']:<8} {r['max_abs_error']:>12.3e} "
            f"{cd:>12} {r['nfev']:>7d} {r['elapsed_ms']:>7.2f}"
        )

    lorenz_ver = benchmark_lorenz_verification()
    print("\n[3/5] Lorenz-63 Phase-Space Divergence & Predictability Horizon (rtol=1e-7):")
    print(f"{'Method':<8} {'div Err':>10} {'[0,5] L2 Err':>13} {'T_pred':>8} {'FTLE':>7} {'NFEV':>7} {'ms':>7}")
    for r in lorenz_ver:
        print(
            f"{r['method']:<8} {r['jacobian_trace_error']:>10.2e} {r['short_horizon_l2_rel_error']:>13.3e} "
            f"{r['predictability_horizon']:>8.2f} {r['ftle_estimate']:>7.3f} {r['nfev']:>7d} {r['elapsed_ms']:>7.2f}"
        )

    convergence = benchmark_convergence_suite()
    print("\n[4/5] Multi-Solver Convergence Order & Work-Precision Summary (rtol 1e-3 -> 1e-9):")
    for bench_name, data in convergence.items():
        extra = f" (stiffness={data['stiffness_ratio']:.1f})" if "stiffness_ratio" in data else ""
        print(f"  -- {bench_name}{extra} --")
        print(f"  {'Method':<8} {'Err/rtol Slope':>14} {'NFEV Order':>11} {'Err@1e-9':>12} {'NFEV@1e-9':>10} {'ms@1e-9':>8}")
        for s in data["method_summaries"]:
            slope_s = f"{s['error_vs_rtol_slope']:.3f}" if s["error_vs_rtol_slope"] is not None else "N/A"
            ord_s = f"{s['empirical_order_vs_nfev']:.3f}" if s["empirical_order_vs_nfev"] is not None else "N/A"
            err_s = f"{s['tightest_max_abs_error']:.3e}" if s["tightest_max_abs_error"] is not None else "N/A"
            print(
                f"  {s['method']:<8} {slope_s:>14} {ord_s:>11} {err_s:>12} "
                f"{(s['tightest_nfev'] or 0):>10d} {(s['tightest_elapsed_ms'] or 0.0):>8.2f}"
            )

    sensitivity = benchmark_sensitivity_suite()
    print("\n[5/5] Global Sobol Sensitivity (Jansen QMC, N=256) Summary:")
    for sid, sdata in sensitivity.items():
        print(f"  -- {sid} ({sdata['output_metric']}, {sdata['elapsed_ms']:.1f} ms, {sdata['total_evaluations']} evals) --")
        for idx in sdata["sobol_indices"]:
            if idx["active"]:
                print(
                    f"     {idx['parameter']:<12} S1={idx['S1']:.4f} (+/-{idx['S1_conf']:.4f})  "
                    f"ST={idx['ST']:.4f} (+/-{idx['ST_conf']:.4f})  int={idx['interaction']:.4f}"
                )

    total_s = time.perf_counter() - t0
    payload = sanitize_for_json(
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "platform": platform.platform(),
            },
            "total_benchmark_seconds": round(total_s, 3),
            "solvers": SOLVERS,
            "tolerances": TOLERANCES,
            "dho_regime_verification": dho_regimes,
            "thermal_mode_verification": thermal_modes,
            "lorenz_verification": lorenz_ver,
            "convergence_benchmarks": convergence,
            "sensitivity_benchmarks": sensitivity,
        }
    )

    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"Benchmark completed in {total_s:.2f} s. Results saved to: {OUTPUT_PATH}")
    print("=" * 78)


if __name__ == "__main__":
    main()
