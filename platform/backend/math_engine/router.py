"""FastAPI router for Mathematical Computing & Numerical Simulation (/api/v1/simulations/*).

Strictly conforms to docs/API_CONTRACTS.md Section 5 and persists reproducible
runs in SQLAlchemy (`simulation_runs`) with automatic ELSIG (`evidence_nodes`) registration.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

try:
    from db.database import get_db
    from db.models import EvidenceNode, SimulationRun
except ImportError:  # pragma: no cover - package import fallback
    from ..db.database import get_db  # type: ignore
    from ..db.models import EvidenceNode, SimulationRun  # type: ignore

from .sensitivity import run_convergence_analysis, run_sensitivity_analysis
from .solver import (
    SUPPORTED_METHODS,
    compute_run_hash,
    replay_persisted_run,
    run_simulation,
    serialize_run_summary,
)
from .systems import SYSTEM_REGISTRY, list_systems_metadata

router = APIRouter(prefix="/api/v1/simulations", tags=["Mathematical Computing"])


class SimulationRunRequest(BaseModel):
    system_id: str = Field(default="damped_harmonic_oscillator")
    parameters: Dict[str, float] = Field(default_factory=dict)
    initial_conditions: Dict[str, float] = Field(default_factory=dict)
    t_span: Optional[List[float]] = Field(default=None)
    n_points: int = Field(default=400, ge=10, le=5000)
    method: str = Field(default="RK45")
    rtol: float = Field(default=1e-6, gt=0.0, le=1e-1)
    atol: float = Field(default=1e-9, gt=0.0, le=1e-1)
    persist: bool = Field(default=True)
    label: str = Field(default="")


class SensitivityRequest(BaseModel):
    system_id: str = Field(default="damped_harmonic_oscillator")
    base_parameters: Dict[str, float] = Field(default_factory=dict)
    initial_conditions: Dict[str, float] = Field(default_factory=dict)
    t_span: Optional[List[float]] = Field(default=None)
    output_metric: Optional[str] = Field(default=None)
    perturbation_frac: float = Field(default=0.15, ge=0.01, le=0.5)
    n_samples: int = Field(default=128, ge=16, le=512)
    sweep_params: Optional[List[str]] = Field(default=None)
    sweep_grid_size: int = Field(default=12, ge=0, le=25)
    method: str = Field(default="RK45")


class ConvergenceRequest(BaseModel):
    system_id: str = Field(default="damped_harmonic_oscillator")
    parameters: Dict[str, float] = Field(default_factory=dict)
    initial_conditions: Dict[str, float] = Field(default_factory=dict)
    t_span: Optional[List[float]] = Field(default=None)
    methods: List[str] = Field(default_factory=lambda: ["RK23", "RK45", "DOP853", "Radau"])
    tolerances: List[float] = Field(default_factory=lambda: [1e-3, 1e-5, 1e-7, 1e-9])
    n_points: int = Field(default=300, ge=50, le=2000)


@router.get("/systems")
def get_simulation_systems() -> Dict[str, Any]:
    """Return metadata, LaTeX equations, parameter bounds, and validation criteria for all systems."""
    return {
        "systems": list_systems_metadata(),
        "supported_methods": list(SUPPORTED_METHODS),
        "scope_boundary": (
            "Strictly non-biological documented mathematical demonstration systems "
            "for verified numerical computing."
        ),
    }


@router.post("/run")
def execute_simulation_run(
    req: SimulationRunRequest,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Execute a validated SciPy ODE simulation, persist if requested, and link to ELSIG."""
    try:
        return run_simulation(
            system_id=req.system_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            t_span=req.t_span,
            n_points=req.n_points,
            method=req.method,
            rtol=req.rtol,
            atol=req.atol,
            persist=req.persist,
            label=req.label,
            db=db if req.persist else None,
            include_figures=True,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/sensitivity")
def execute_sensitivity_analysis(req: SensitivityRequest) -> Dict[str, Any]:
    """Run OAT local elasticity, Saltelli/Sobol QMC global sensitivity, and 2D sweep."""
    try:
        return run_sensitivity_analysis(
            system_id=req.system_id,
            base_parameters=req.base_parameters,
            initial_conditions=req.initial_conditions,
            t_span=req.t_span,
            output_metric=req.output_metric,
            perturbation_frac=req.perturbation_frac,
            n_samples=req.n_samples,
            sweep_params=req.sweep_params,
            sweep_grid_size=req.sweep_grid_size,
            method=req.method,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/convergence")
def execute_convergence_benchmark(req: ConvergenceRequest) -> Dict[str, Any]:
    """Run multi-method SciPy solver accuracy & NFEV convergence benchmark."""
    try:
        return run_convergence_analysis(
            system_id=req.system_id,
            parameters=req.parameters,
            initial_conditions=req.initial_conditions,
            t_span=req.t_span,
            methods=req.methods,
            tolerances=req.tolerances,
            n_points=req.n_points,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/runs")
def list_persisted_runs(
    system_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List persisted deterministic simulation runs ordered newest-first."""
    stmt = select(SimulationRun).order_by(SimulationRun.created_at.desc())
    if system_id:
        stmt = stmt.where(SimulationRun.system_id == system_id)
    rows = db.execute(stmt.limit(limit)).scalars().all()
    return {
        "total": len(rows),
        "runs": [serialize_run_summary(row) for row in rows],
    }


@router.get("/runs/{run_id}")
def get_persisted_run(
    run_id: str,
    include_figures: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Retrieve a persisted simulation run and deterministically replay series/figures."""
    row = db.get(SimulationRun, run_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Simulation run '{run_id}' not found.")
    return replay_persisted_run(row, include_figures=include_figures)


def seed_baseline_simulations(db: Session) -> List[Dict[str, Any]]:
    """Idempotently persist one verified baseline run per mathematical system and link to ELSIG."""
    seeded: List[Dict[str, Any]] = []
    for system_id, sys_def in SYSTEM_REGISTRY.items():
        params = sys_def.default_parameters_dict()
        ic = sys_def.default_initial_conditions_dict()
        t_span = sys_def.default_t_span
        n_points = 400
        method = "RK45"
        rtol = 1e-6
        atol = 1e-9

        run_hash = compute_run_hash(
            system_id=system_id,
            parameters=params,
            initial_conditions=ic,
            t_span=t_span,
            n_points=n_points,
            method=method,
            rtol=rtol,
            atol=atol,
        )
        run_id = f"sim_{run_hash[:16]}"
        elsig_node_id = f"sim_node_{run_hash[:16]}"

        existing_run = db.get(SimulationRun, run_id)
        existing_node = db.get(EvidenceNode, elsig_node_id)
        if existing_run is not None and existing_node is not None:
            seeded.append(serialize_run_summary(existing_run))
            continue

        result = run_simulation(
            system_id=system_id,
            parameters=params,
            initial_conditions=ic,
            t_span=t_span,
            n_points=n_points,
            method=method,
            rtol=rtol,
            atol=atol,
            persist=True,
            label=sys_def.baseline_label or f"{sys_def.name} Baseline",
            db=db,
            include_figures=False,
        )
        seeded.append(
            {
                "run_id": result["run_id"],
                "run_hash": result["run_hash"],
                "system_id": result["system_id"],
                "epistemic_status": result["epistemic_status"],
                "elsig_node_id": result["elsig_node_id"],
                "validation_passed": result["validation"]["passed"],
            }
        )
    return seeded
