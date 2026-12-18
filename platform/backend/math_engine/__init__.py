"""AegisSci Reusable Mathematical Computing Framework (SciPy ODE, Sensitivity & Verification).

Strictly scoped to non-biological documented mathematical demonstration systems:
  - damped_harmonic_oscillator
  - lorenz_63
  - thermal_network_3node
"""
from .plotly_builders import (
    build_convergence_figures,
    build_sensitivity_figures,
    build_simulation_figures,
)
from .router import router, seed_baseline_simulations
from .sensitivity import run_convergence_analysis, run_sensitivity_analysis
from .solver import (
    SUPPORTED_METHODS,
    compute_run_hash,
    replay_persisted_run,
    run_simulation,
    serialize_run_summary,
    solve_ode_core,
)
from .systems import (
    SYSTEM_REGISTRY,
    MathSystemDefinition,
    dho_exact_solution,
    get_system,
    list_systems_metadata,
    thermal_exact_solution,
    thermal_linear_system,
)

__all__ = [
    "router",
    "seed_baseline_simulations",
    "SYSTEM_REGISTRY",
    "MathSystemDefinition",
    "get_system",
    "list_systems_metadata",
    "dho_exact_solution",
    "thermal_exact_solution",
    "thermal_linear_system",
    "SUPPORTED_METHODS",
    "compute_run_hash",
    "solve_ode_core",
    "run_simulation",
    "serialize_run_summary",
    "replay_persisted_run",
    "run_sensitivity_analysis",
    "run_convergence_analysis",
    "build_simulation_figures",
    "build_sensitivity_figures",
    "build_convergence_figures",
]
