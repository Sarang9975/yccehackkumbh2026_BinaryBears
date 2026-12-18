"""Reusable SciPy ODE solver wrapper with deterministic SHA-256 hashing,
analytical/conservation validation, SQLAlchemy persistence, and ELSIG auto-linking.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from sqlalchemy.orm import Session

try:
    from db.models import EvidenceNode, SimulationRun
except ImportError:  # pragma: no cover - package import fallback
    from ..db.models import EvidenceNode, SimulationRun  # type: ignore

from .plotly_builders import build_simulation_figures, sanitize_for_json
from .systems import MathSystemDefinition, get_system

SUPPORTED_METHODS: Tuple[str, ...] = ("RK23", "RK45", "DOP853", "Radau", "BDF")
IMPLICIT_METHODS: Tuple[str, ...] = ("Radau", "BDF")


def resolve_parameters(
    system_def: MathSystemDefinition,
    overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Merge parameter overrides onto defaults and verify all keys are valid."""
    resolved = system_def.default_parameters_dict()
    if overrides:
        valid_keys = set(resolved.keys())
        unknown = sorted(set(overrides.keys()) - valid_keys)
        if unknown:
            raise ValueError(
                f"Unknown parameter(s) for '{system_def.system_id}': {unknown}. "
                f"Valid parameters: {sorted(valid_keys)}"
            )
        for k, v in overrides.items():
            resolved[k] = float(v)
    return resolved


def resolve_initial_conditions(
    system_def: MathSystemDefinition,
    overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Merge initial condition overrides onto defaults and verify all keys are valid."""
    resolved = system_def.default_initial_conditions_dict()
    if overrides:
        valid_keys = set(resolved.keys())
        unknown = sorted(set(overrides.keys()) - valid_keys)
        if unknown:
            raise ValueError(
                f"Unknown initial condition(s) for '{system_def.system_id}': {unknown}. "
                f"Valid initial conditions: {sorted(valid_keys)}"
            )
        for k, v in overrides.items():
            resolved[k] = float(v)
    return resolved


def validate_solver_config(
    method: str,
    t_span: Sequence[float],
    n_points: int,
    rtol: float,
    atol: float,
) -> Tuple[float, float]:
    """Validate numerical solver configuration parameters."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported ODE solver method '{method}'. Supported methods: {list(SUPPORTED_METHODS)}"
        )
    if len(t_span) != 2:
        raise ValueError("t_span must contain exactly two values: [t_start, t_end].")
    t0, t1 = float(t_span[0]), float(t_span[1])
    if not (np.isfinite(t0) and np.isfinite(t1)) or t1 <= t0:
        raise ValueError(f"t_span must satisfy finite t_start < t_end; got [{t0}, {t1}].")
    if n_points < 10 or n_points > 10000:
        raise ValueError(f"n_points must be between 10 and 10000; got {n_points}.")
    if rtol <= 0.0 or rtol > 1e-1:
        raise ValueError(f"rtol must be in (0, 0.1]; got {rtol}.")
    if atol <= 0.0 or atol > 1e-1:
        raise ValueError(f"atol must be in (0, 0.1]; got {atol}.")
    return t0, t1


def compute_run_hash(
    system_id: str,
    parameters: Dict[str, float],
    initial_conditions: Dict[str, float],
    t_span: Tuple[float, float],
    n_points: int,
    method: str,
    rtol: float,
    atol: float,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over canonical simulation inputs."""
    canonical_payload = {
        "system_id": system_id,
        "parameters": {k: float(parameters[k]) for k in sorted(parameters.keys())},
        "initial_conditions": {k: float(initial_conditions[k]) for k in sorted(initial_conditions.keys())},
        "t_span": [float(t_span[0]), float(t_span[1])],
        "n_points": int(n_points),
        "method": str(method),
        "rtol": float(rtol),
        "atol": float(atol),
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def solve_ode_core(
    system_def: MathSystemDefinition,
    parameters: Dict[str, float],
    initial_conditions: Dict[str, float],
    t_span: Tuple[float, float],
    n_points: int = 400,
    method: str = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], float]:
    """Execute SciPy solve_ivp with analytical Jacobian support for implicit solvers."""
    t_eval = np.linspace(t_span[0], t_span[1], int(n_points), dtype=np.float64)
    y0 = system_def.state_vector_from_dict(initial_conditions)

    rhs_fn = lambda t, y: system_def.rhs(t, y, parameters)
    kwargs: Dict[str, Any] = {
        "method": method,
        "t_eval": t_eval,
        "rtol": float(rtol),
        "atol": float(atol),
    }
    if method in IMPLICIT_METHODS:
        kwargs["jac"] = lambda t, y: system_def.jacobian(t, y, parameters)

    t_start = time.perf_counter()
    sol = solve_ivp(rhs_fn, t_span, y0, **kwargs)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    solver_stats = {
        "nfev": int(getattr(sol, "nfev", 0)),
        "njev": int(getattr(sol, "njev", 0)),
        "nlu": int(getattr(sol, "nlu", 0)),
        "status": int(sol.status),
        "success": bool(sol.success),
        "message": str(sol.message),
    }
    if not sol.success or sol.y.shape[1] != len(t_eval):
        raise RuntimeError(f"SciPy solve_ivp({method}) failed: {sol.message}")

    return sol.t, sol.y, solver_stats, float(elapsed_ms)


def _persist_run_and_elsig_node(
    db: Session,
    *,
    run_id: str,
    run_hash: str,
    system_def: MathSystemDefinition,
    label: str,
    method: str,
    rtol: float,
    atol: float,
    epistemic_status: str,
    parameters: Dict[str, float],
    initial_conditions: Dict[str, float],
    t_span: Tuple[float, float],
    n_points: int,
    solver_stats: Dict[str, Any],
    summary_metrics: Dict[str, float],
    validation: Dict[str, Any],
    elapsed_ms: float,
) -> str:
    """Persist deterministic SimulationRun and register linked ELSIG simulation_run node."""
    elsig_node_id = f"sim_node_{run_hash[:16]}"
    clean_label = label.strip() or f"{system_def.name} ({method}, rtol={rtol:.0e})"

    # Store n_points inside solver_stats so deterministic replay reproduces exact grid
    persisted_stats = dict(solver_stats)
    persisted_stats["n_points"] = int(n_points)

    existing_run = db.get(SimulationRun, run_id)
    if existing_run is None:
        sim_row = SimulationRun(
            run_id=run_id,
            run_hash=run_hash,
            system_id=system_def.system_id,
            label=clean_label,
            method=method,
            rtol=float(rtol),
            atol=float(atol),
            epistemic_status=epistemic_status,
            parameters_json=sanitize_for_json(parameters),
            initial_conditions_json=sanitize_for_json(initial_conditions),
            t_span_json=[float(t_span[0]), float(t_span[1])],
            solver_stats_json=sanitize_for_json(persisted_stats),
            summary_metrics_json=sanitize_for_json(summary_metrics),
            validation_json=sanitize_for_json(validation),
            elapsed_ms=float(elapsed_ms),
            elsig_node_id=elsig_node_id,
        )
        db.add(sim_row)
    else:
        if label.strip():
            existing_run.label = clean_label
        existing_run.epistemic_status = epistemic_status
        existing_run.solver_stats_json = sanitize_for_json(persisted_stats)
        existing_run.summary_metrics_json = sanitize_for_json(summary_metrics)
        existing_run.validation_json = sanitize_for_json(validation)
        existing_run.elapsed_ms = float(elapsed_ms)
        existing_run.elsig_node_id = elsig_node_id

    passed = bool(validation.get("passed", False))
    confidence = 0.97 if passed else 0.45
    uncertainty = round(1.0 - confidence, 4)

    node_title = f"Simulation: {clean_label}"
    node_summary = (
        f"Deterministic SciPy {method} simulation of non-biological system "
        f"'{system_def.name}' (run_hash={run_hash[:12]}). {validation.get('details', '')}"
    )
    node_metadata = sanitize_for_json(
        {
            "run_id": run_id,
            "run_hash": run_hash,
            "system_id": system_def.system_id,
            "domain": system_def.domain,
            "method": method,
            "rtol": float(rtol),
            "atol": float(atol),
            "t_span": [float(t_span[0]), float(t_span[1])],
            "n_points": int(n_points),
            "parameters": parameters,
            "validation_type": validation.get("validation_type"),
            "validation_passed": passed,
            "max_abs_error": validation.get("max_abs_error"),
            "l2_rel_error": validation.get("l2_rel_error"),
            "conservation_drift": validation.get("conservation_drift"),
            "nfev": solver_stats.get("nfev"),
        }
    )

    existing_node = db.get(EvidenceNode, elsig_node_id)
    if existing_node is None:
        node = EvidenceNode(
            node_id=elsig_node_id,
            node_type="simulation_run",
            title=node_title[:320],
            summary=node_summary,
            epistemic_status=epistemic_status,
            confidence=confidence,
            uncertainty=uncertainty,
            source_uri=f"/api/v1/simulations/runs/{run_id}",
            citation_key=f"AegisSci:Sim:{system_def.system_id}:{run_hash[:8]}",
            license="MIT (AegisSci SciPy Simulation Artifact)",
            artifact_ref_id=run_id,
            metadata_json=node_metadata,
        )
        db.add(node)
    else:
        existing_node.title = node_title[:320]
        existing_node.summary = node_summary
        existing_node.epistemic_status = epistemic_status
        existing_node.confidence = confidence
        existing_node.uncertainty = uncertainty
        existing_node.metadata_json = node_metadata

    db.commit()
    return elsig_node_id


def run_simulation(
    system_id: str,
    parameters: Optional[Dict[str, float]] = None,
    initial_conditions: Optional[Dict[str, float]] = None,
    t_span: Optional[Sequence[float]] = None,
    n_points: int = 400,
    method: str = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    persist: bool = True,
    label: str = "",
    db: Optional[Session] = None,
    include_figures: bool = True,
) -> Dict[str, Any]:
    """Run, validate, optionally persist + link to ELSIG, and render Plotly specs."""
    system_def = get_system(system_id)
    resolved_params = resolve_parameters(system_def, parameters)
    resolved_ic = resolve_initial_conditions(system_def, initial_conditions)
    system_def.validate_params(resolved_params, resolved_ic)

    effective_span = system_def.default_t_span if t_span is None else t_span
    t0, t1 = validate_solver_config(method, effective_span, n_points, rtol, atol)
    span_tuple = (t0, t1)

    run_hash = compute_run_hash(
        system_id=system_def.system_id,
        parameters=resolved_params,
        initial_conditions=resolved_ic,
        t_span=span_tuple,
        n_points=int(n_points),
        method=method,
        rtol=float(rtol),
        atol=float(atol),
    )
    run_id = f"sim_{run_hash[:16]}"

    t_arr, y_arr, solver_stats, solve_ms = solve_ode_core(
        system_def=system_def,
        parameters=resolved_params,
        initial_conditions=resolved_ic,
        t_span=span_tuple,
        n_points=int(n_points),
        method=method,
        rtol=float(rtol),
        atol=float(atol),
    )

    series_arrays, summary_metrics, validation = system_def.compute_derived_and_validation(
        t_arr,
        y_arr,
        resolved_params,
        resolved_ic,
        method,
        float(rtol),
        float(atol),
    )

    epistemic_status = (
        "COMPUTATIONAL_VERIFIED"
        if (solver_stats["success"] and validation.get("passed", False))
        else "REQUIRES_VALIDATION"
    )

    elsig_node_id: Optional[str] = None
    if persist and db is not None:
        elsig_node_id = _persist_run_and_elsig_node(
            db,
            run_id=run_id,
            run_hash=run_hash,
            system_def=system_def,
            label=label,
            method=method,
            rtol=float(rtol),
            atol=float(atol),
            epistemic_status=epistemic_status,
            parameters=resolved_params,
            initial_conditions=resolved_ic,
            t_span=span_tuple,
            n_points=int(n_points),
            solver_stats=solver_stats,
            summary_metrics=summary_metrics,
            validation=validation,
            elapsed_ms=solve_ms,
        )

    plotly_figures: Dict[str, Any] = {}
    if include_figures:
        plotly_figures = build_simulation_figures(
            system_id=system_def.system_id,
            t=t_arr,
            series=series_arrays,
            validation=validation,
            params=resolved_params,
            method=method,
        )

    response = {
        "run_id": run_id,
        "run_hash": run_hash,
        "system_id": system_def.system_id,
        "label": label.strip() or f"{system_def.name} ({method})",
        "method": method,
        "rtol": float(rtol),
        "atol": float(atol),
        "t_span": [t0, t1],
        "n_points": int(n_points),
        "parameters": resolved_params,
        "initial_conditions": resolved_ic,
        "epistemic_status": epistemic_status,
        "elapsed_ms": round(float(solve_ms), 4),
        "solver_stats": solver_stats,
        "t": t_arr.tolist(),
        "series": {k: v.tolist() for k, v in series_arrays.items()},
        "summary_metrics": summary_metrics,
        "validation": validation,
        "plotly_figures": plotly_figures,
        "elsig_node_id": elsig_node_id,
    }
    return sanitize_for_json(response)


def serialize_run_summary(row: SimulationRun) -> Dict[str, Any]:
    """Serialize a persisted SimulationRun ORM record into a list-view dict."""
    return sanitize_for_json(
        {
            "run_id": row.run_id,
            "run_hash": row.run_hash,
            "system_id": row.system_id,
            "label": row.label,
            "method": row.method,
            "rtol": row.rtol,
            "atol": row.atol,
            "epistemic_status": row.epistemic_status,
            "parameters": row.parameters_json,
            "initial_conditions": row.initial_conditions_json,
            "t_span": row.t_span_json,
            "solver_stats": row.solver_stats_json,
            "summary_metrics": row.summary_metrics_json,
            "validation": row.validation_json,
            "elapsed_ms": row.elapsed_ms,
            "elsig_node_id": row.elsig_node_id,
            "created_at": row.created_at.isoformat() if row.created_at else None,
        }
    )


def replay_persisted_run(row: SimulationRun, include_figures: bool = True) -> Dict[str, Any]:
    """Deterministically reconstruct series and Plotly figures for a stored SimulationRun."""
    n_points = int((row.solver_stats_json or {}).get("n_points", 400))
    replayed = run_simulation(
        system_id=row.system_id,
        parameters=dict(row.parameters_json or {}),
        initial_conditions=dict(row.initial_conditions_json or {}),
        t_span=list(row.t_span_json or [0.0, 20.0]),
        n_points=n_points,
        method=row.method,
        rtol=float(row.rtol),
        atol=float(row.atol),
        persist=False,
        label=row.label,
        db=None,
        include_figures=include_figures,
    )
    replayed["elsig_node_id"] = row.elsig_node_id
    replayed["created_at"] = row.created_at.isoformat() if row.created_at else None
    replayed["hash_verified"] = bool(replayed["run_hash"] == row.run_hash)
    return replayed
