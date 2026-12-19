"""Comprehensive pytest test suite for AegisSci Mathematical Computing Engine.

Verifies:
  1. Exact closed-form analytical agreement (< 1e-5) for Damped Driven Harmonic
     Oscillator across underdamped, critically damped, overdamped, and resonant regimes.
  2. Exact energy conservation (< 1e-8 relative drift) and equilibrium T_eq for
     isolated 3-node thermal network, plus exact matrix-exponential (expm) and
     steady-state (numpy.linalg.solve) agreement for coupled/forced thermal networks.
  3. Lorenz-63 exact phase-space divergence identity tr(J) = -(sigma + 1 + beta),
     short-horizon accuracy vs DOP853, 3D scatter3d figure spec, and deterministic
     SHA-256 run_hash reproducibility.
  4. Sobol (Jansen QMC) S_i / S_Ti sensitivity ordering, OAT elasticity signs,
     2D response surface sweep, and strict monotonic convergence as rtol tightens.
  5. FastAPI router endpoints (/api/v1/simulations/*), SQLAlchemy persistence in
     `simulation_runs`, automatic ELSIG `simulation_run` node creation, and
     idempotent `seed_baseline_simulations`.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Generator

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from db.database import Base, get_db
from db.models import EvidenceNode, SimulationRun
from math_engine import (
    compute_run_hash,
    dho_exact_solution,
    router as simulations_router,
    run_convergence_analysis,
    run_sensitivity_analysis,
    run_simulation,
    seed_baseline_simulations,
    thermal_exact_solution,
)


# ---------------------------------------------------------------------------
# Isolated test DB & FastAPI TestClient fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def test_db_session(tmp_path: Path) -> Generator[Session, None, None]:
    db_file = tmp_path / "test_math_engine.db"
    test_engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        test_engine.dispose()


class _CompatASGITestClient:
    """Thin sync HTTP test client using Starlette TestClient or httpx.ASGITransport.

    Ensures full ASGI FastAPI HTTP routing/validation testing even when
    fastapi==0.104 (starlette 0.27) runs alongside httpx>=0.28.
    """

    def __init__(self, app: FastAPI) -> None:
        self._app = app
        self._native: Any = None
        try:
            self._native = TestClient(app)
        except TypeError:
            self._native = None

    def _request_async(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        async def _call() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(_call())

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        if self._native is not None:
            return self._native.get(url, **kwargs)
        return self._request_async("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        if self._native is not None:
            return self._native.post(url, **kwargs)
        return self._request_async("POST", url, **kwargs)

    def close(self) -> None:
        if self._native is not None:
            self._native.close()


@pytest.fixture()
def api_client(test_db_session: Session) -> Generator[_CompatASGITestClient, None, None]:
    app = FastAPI()
    app.include_router(simulations_router)

    def _override_get_db() -> Generator[Session, None, None]:
        yield test_db_session

    app.dependency_overrides[get_db] = _override_get_db
    client = _CompatASGITestClient(app)
    try:
        yield client
    finally:
        client.close()


# ---------------------------------------------------------------------------
# 1. Damped Driven Harmonic Oscillator — Exact Analytical Verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case_name,params,ic,expected_regime",
    [
        (
            "underdamped_forced",
            {"mass": 1.0, "damping": 0.25, "stiffness": 4.0, "drive_amp": 1.2, "drive_freq": 1.5},
            {"x0": 1.0, "v0": 0.0},
            "underdamped",
        ),
        (
            "critically_damped_forced",
            {"mass": 1.0, "damping": 4.0, "stiffness": 4.0, "drive_amp": 1.0, "drive_freq": 1.5},
            {"x0": 1.0, "v0": 2.0},
            "critically_damped",
        ),
        (
            "overdamped_forced",
            {"mass": 1.0, "damping": 6.0, "stiffness": 4.0, "drive_amp": 1.0, "drive_freq": 1.0},
            {"x0": 1.5, "v0": -0.5},
            "overdamped",
        ),
        (
            "undamped_exact_resonance",
            {"mass": 1.0, "damping": 0.0, "stiffness": 4.0, "drive_amp": 1.0, "drive_freq": 2.0},
            {"x0": 0.0, "v0": 0.0},
            "undamped_resonant",
        ),
    ],
)
def test_dho_analytical_regimes_exact_agreement(case_name, params, ic, expected_regime):
    res = run_simulation(
        system_id="damped_harmonic_oscillator",
        parameters=params,
        initial_conditions=ic,
        t_span=[0.0, 20.0],
        n_points=400,
        method="RK45",
        rtol=1e-7,
        atol=1e-10,
        persist=False,
        include_figures=True,
    )
    val = res["validation"]
    assert res["epistemic_status"] == "COMPUTATIONAL_VERIFIED"
    assert val["passed"] is True
    assert val["validation_type"] == "exact_analytical_solution"
    assert val["regime"] == expected_regime
    assert val["max_abs_error"] < 1e-5, f"{case_name} error too high: {val['max_abs_error']}"
    assert val["l2_rel_error"] < 1e-5
    assert "trajectory" in res["plotly_figures"]
    assert "phase_portrait" in res["plotly_figures"]
    assert "error_or_energy" in res["plotly_figures"]


def test_dho_undamped_unforced_energy_conservation_and_nonzero_t0():
    params = {"mass": 2.0, "damping": 0.0, "stiffness": 8.0, "drive_amp": 0.0, "drive_freq": 1.0}
    ic = {"x0": 1.2, "v0": -0.6}
    res = run_simulation(
        system_id="damped_harmonic_oscillator",
        parameters=params,
        initial_conditions=ic,
        t_span=[2.5, 17.5],
        n_points=300,
        method="DOP853",
        rtol=1e-8,
        atol=1e-11,
        persist=False,
        include_figures=False,
    )
    assert res["validation"]["passed"] is True
    assert res["validation"]["max_abs_error"] < 1e-6
    assert res["validation"]["conservation_drift"] is not None
    assert res["validation"]["conservation_drift"] < 1e-6

    # Also verify exact closed-form initial condition recovery at arbitrary t0
    t_grid = np.linspace(2.5, 17.5, 100)
    x_ex, v_ex, _ = dho_exact_solution(t_grid, params, ic)
    assert abs(x_ex[0] - ic["x0"]) < 1e-13
    assert abs(v_ex[0] - ic["v0"]) < 1e-13


# ---------------------------------------------------------------------------
# 2. 3-Node Thermal Diffusion Network — Conservation & Matrix Exponential
# ---------------------------------------------------------------------------

def test_thermal_isolated_exact_energy_conservation_and_equilibrium():
    params = {
        "C1": 2.0, "C2": 3.0, "C3": 5.0,
        "G12": 0.8, "G23": 0.5,
        "h_env": 0.0, "T_env": 293.15, "Q1": 0.0,
    }
    ic = {"T1_0": 380.0, "T2_0": 320.0, "T3_0": 290.0}
    expected_teq = (2.0 * 380.0 + 3.0 * 320.0 + 5.0 * 290.0) / (2.0 + 3.0 + 5.0)
    assert abs(expected_teq - 317.0) < 1e-12

    res = run_simulation(
        system_id="thermal_network_3node",
        parameters=params,
        initial_conditions=ic,
        t_span=[0.0, 60.0],
        n_points=400,
        method="RK45",
        rtol=1e-7,
        atol=1e-10,
        persist=False,
        include_figures=True,
    )
    val = res["validation"]
    assert res["epistemic_status"] == "COMPUTATIONAL_VERIFIED"
    assert val["passed"] is True
    assert val["validation_type"] == "conservation_law"
    assert val["thermal_mode"] == "isolated_conservative"
    assert val["conservation_drift"] is not None
    assert val["conservation_drift"] < 1e-8
    assert val["max_abs_error"] < 1e-4
    # By t=60s, all nodes should have converged close to exact equilibrium 317.0 K
    assert abs(res["summary_metrics"]["t1_final"] - expected_teq) < 0.05
    assert abs(res["summary_metrics"]["t2_final"] - expected_teq) < 0.05
    assert abs(res["summary_metrics"]["t3_final"] - expected_teq) < 0.05


def test_thermal_coupled_forced_expm_and_steady_state_verification():
    params = {
        "C1": 2.0, "C2": 3.0, "C3": 5.0,
        "G12": 0.8, "G23": 0.5,
        "h_env": 0.3, "T_env": 293.15, "Q1": 35.0,
    }
    ic = {"T1_0": 310.0, "T2_0": 300.0, "T3_0": 295.0}

    res = run_simulation(
        system_id="thermal_network_3node",
        parameters=params,
        initial_conditions=ic,
        t_span=[0.0, 50.0],
        n_points=350,
        method="Radau",
        rtol=1e-7,
        atol=1e-10,
        persist=False,
        include_figures=False,
    )
    val = res["validation"]
    assert res["epistemic_status"] == "COMPUTATIONAL_VERIFIED"
    assert val["passed"] is True
    assert val["validation_type"] == "exact_analytical_solution"
    assert val["thermal_mode"] == "coupled_forced_dissipative"
    assert val["max_abs_error"] < 1e-4
    assert val["l2_rel_error"] < 1e-6

    # Check exact steady-state heat balance: sum(h_env * (T_i* - T_env)) == Q1
    t_star = val["steady_state"]
    assert len(t_star) == 3
    total_heat_loss = sum(params["h_env"] * (ti - params["T_env"]) for ti in t_star)
    assert abs(total_heat_loss - params["Q1"]) < 1e-10

    # Check expm solution directly at t=0 matches initial condition
    t_ex, _, _ = thermal_exact_solution(np.array([0.0, 10.0]), params, ic)
    assert np.allclose(t_ex[:, 0], [ic["T1_0"], ic["T2_0"], ic["T3_0"]], atol=1e-12)


def test_thermal_adiabatic_forced_energy_balance():
    params = {
        "C1": 2.0, "C2": 3.0, "C3": 5.0,
        "G12": 0.8, "G23": 0.5,
        "h_env": 0.0, "T_env": 293.15, "Q1": 20.0,
    }
    ic = {"T1_0": 300.0, "T2_0": 300.0, "T3_0": 300.0}
    res = run_simulation(
        system_id="thermal_network_3node",
        parameters=params,
        initial_conditions=ic,
        t_span=[0.0, 20.0],
        n_points=200,
        method="RK45",
        rtol=1e-7,
        atol=1e-10,
        persist=False,
        include_figures=False,
    )
    val = res["validation"]
    assert val["passed"] is True
    assert val["thermal_mode"] == "adiabatic_forced"
    assert val["conservation_drift"] < 1e-8
    assert val["max_abs_error"] < 1e-4
    # E_th(20) = E_th(0) + Q1 * 20 = 3000 + 400 = 3400 J
    assert abs(res["summary_metrics"]["total_energy_final"] - 3400.0) < 1e-6


# ---------------------------------------------------------------------------
# 3. Lorenz-63 — Phase-Space Divergence, 3D Figure & Determinism
# ---------------------------------------------------------------------------

def test_lorenz63_divergence_identity_and_3d_phase_portrait():
    res = run_simulation(
        system_id="lorenz_63",
        parameters={"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0},
        initial_conditions={"x0": 1.0, "y0": 1.0, "z0": 1.0},
        t_span=[0.0, 25.0],
        n_points=400,
        method="RK45",
        rtol=1e-6,
        atol=1e-9,
        persist=False,
        include_figures=True,
    )
    val = res["validation"]
    expected_div = -(10.0 + 1.0 + 8.0 / 3.0)
    assert res["epistemic_status"] == "COMPUTATIONAL_VERIFIED"
    assert val["passed"] is True
    assert val["validation_type"] == "phase_space_divergence"
    assert abs(val["exact_divergence"] - expected_div) < 1e-12
    assert val["jacobian_trace_error"] < 1e-7
    assert val["l2_rel_error"] < 1e-3
    assert val["ftle_estimate"] > 0.3  # chaotic positive Lyapunov exponent
    assert val["predictability_horizon"] > 5.0
    # Verify 3D scatter3d phase portrait figure for Lorenz-63
    phase_fig = res["plotly_figures"]["phase_portrait"]
    assert phase_fig["data"][0]["type"] == "scatter3d"


def test_deterministic_run_hash_reproducibility():
    r1 = run_simulation(
        system_id="lorenz_63",
        parameters={"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0},
        initial_conditions={"x0": 1.0, "y0": 1.0, "z0": 1.0},
        t_span=[0.0, 10.0],
        n_points=200,
        method="RK45",
        rtol=1e-6,
        atol=1e-9,
        persist=False,
        include_figures=False,
    )
    r2 = run_simulation(
        system_id="lorenz_63",
        parameters={"beta": 8.0 / 3.0, "rho": 28.0, "sigma": 10.0},  # different dict key order
        initial_conditions={"z0": 1.0, "y0": 1.0, "x0": 1.0},
        t_span=[0.0, 10.0],
        n_points=200,
        method="RK45",
        rtol=1e-6,
        atol=1e-9,
        persist=False,
        include_figures=False,
    )
    r3 = run_simulation(
        system_id="lorenz_63",
        parameters={"sigma": 10.0, "rho": 28.01, "beta": 8.0 / 3.0},  # slight parameter change
        initial_conditions={"x0": 1.0, "y0": 1.0, "z0": 1.0},
        t_span=[0.0, 10.0],
        n_points=200,
        method="RK45",
        rtol=1e-6,
        atol=1e-9,
        persist=False,
        include_figures=False,
    )
    assert len(r1["run_hash"]) == 64
    assert r1["run_hash"] == r2["run_hash"]
    assert r1["run_id"] == r2["run_id"]
    assert r1["series"]["x"] == r2["series"]["x"]
    assert r1["run_hash"] != r3["run_hash"]


# ---------------------------------------------------------------------------
# 4. Sensitivity Ordering (Sobol & OAT) & Solver Convergence Monotonicity
# ---------------------------------------------------------------------------

def test_sobol_and_oat_sensitivity_ordering():
    # Damped Harmonic Oscillator (off-resonance rms_displacement):
    # drive_freq & stiffness must dominate damping
    dho_sens = run_sensitivity_analysis(
        system_id="damped_harmonic_oscillator",
        output_metric="rms_displacement",
        perturbation_frac=0.15,
        n_samples=128,
        sweep_params=["stiffness", "drive_freq"],
        sweep_grid_size=6,
    )
    sobol_map = {item["parameter"]: item for item in dho_sens["sobol_indices"]}
    oat_map = {item["parameter"]: item for item in dho_sens["oat_sensitivities"]}

    assert sobol_map["drive_freq"]["ST"] > sobol_map["damping"]["ST"] * 10.0
    assert sobol_map["stiffness"]["ST"] > sobol_map["damping"]["ST"] * 10.0
    assert oat_map["drive_amp"]["elasticity"] > 0.0
    assert oat_map["damping"]["elasticity"] < 0.0
    assert dho_sens["sweep_2d"] is not None
    assert len(dho_sens["sweep_2d"]["z_matrix"]) == 6
    assert len(dho_sens["sweep_2d"]["z_matrix"][0]) == 6
    assert "tornado" in dho_sens["plotly_figures"]
    assert "sobol_bars" in dho_sens["plotly_figures"]
    assert "sweep_heatmap" in dho_sens["plotly_figures"]

    # Lorenz-63: rho dominates mean_z (since mean_z ~ rho - 1 on the attractor)
    lor_sens = run_sensitivity_analysis(
        system_id="lorenz_63",
        output_metric="mean_z",
        perturbation_frac=0.15,
        n_samples=64,
        sweep_grid_size=0,
    )
    lor_sobol = {item["parameter"]: item for item in lor_sens["sobol_indices"]}
    assert lor_sobol["rho"]["S1"] > 0.80
    assert lor_sobol["rho"]["ST"] > lor_sobol["sigma"]["ST"]
    assert lor_sobol["rho"]["ST"] > lor_sobol["beta"]["ST"]

    # Isolated thermal network: T_env has zero sensitivity when h_env=0; G23 dominates final_spread
    th_sens = run_sensitivity_analysis(
        system_id="thermal_network_3node",
        output_metric="final_spread",
        perturbation_frac=0.15,
        n_samples=64,
        sweep_grid_size=0,
    )
    th_sobol = {item["parameter"]: item for item in th_sens["sobol_indices"]}
    assert th_sobol["T_env"]["S1"] == 0.0
    assert th_sobol["T_env"]["ST"] == 0.0
    assert th_sobol["G23"]["ST"] > th_sobol["C2"]["ST"]


def test_convergence_error_strictly_decreases_as_rtol_tightens():
    conv = run_convergence_analysis(
        system_id="damped_harmonic_oscillator",
        methods=["RK23", "RK45", "DOP853", "Radau"],
        tolerances=[1e-3, 1e-5, 1e-7, 1e-9],
        n_points=250,
    )
    assert conv["reference_type"] == "exact_closed_form_analytical"
    assert "convergence_error_vs_tol" in conv["plotly_figures"]
    assert "efficiency_error_vs_nfev" in conv["plotly_figures"]

    for method in ("RK23", "RK45", "DOP853", "Radau"):
        m_recs = sorted(
            [r for r in conv["records"] if r["method"] == method],
            key=lambda r: r["rtol"],
            reverse=True,
        )
        assert len(m_recs) == 4
        errs = [r["max_abs_error"] for r in m_recs]
        # Strictly decreasing error at each 100x tightening of rtol
        for i in range(len(errs) - 1):
            assert errs[i] > errs[i + 1], f"{method} non-monotonic convergence: {errs}"
        assert errs[-1] < 1e-7

    # Also verify implicit Radau beats explicit RK45 in NFEV on stiff thermal network
    stiff_params = {
        "C1": 0.02, "C2": 0.5, "C3": 10.0,
        "G12": 40.0, "G23": 0.25,
        "h_env": 0.05, "T_env": 293.15, "Q1": 25.0,
    }
    stiff_conv = run_convergence_analysis(
        system_id="thermal_network_3node",
        parameters=stiff_params,
        t_span=[0.0, 10.0],
        methods=["RK45", "Radau", "BDF"],
        tolerances=[1e-5, 1e-7],
        n_points=150,
    )
    nfev_rk45 = [r["nfev"] for r in stiff_conv["records"] if r["method"] == "RK45" and r["rtol"] == 1e-7][0]
    nfev_radau = [r["nfev"] for r in stiff_conv["records"] if r["method"] == "Radau" and r["rtol"] == 1e-7][0]
    nfev_bdf = [r["nfev"] for r in stiff_conv["records"] if r["method"] == "BDF" and r["rtol"] == 1e-7][0]
    assert nfev_radau * 10 < nfev_rk45
    assert nfev_bdf * 10 < nfev_rk45


# ---------------------------------------------------------------------------
# 5. FastAPI Router, SQLAlchemy Persistence & ELSIG Auto-Linking
# ---------------------------------------------------------------------------

def test_api_systems_and_run_persistence_and_elsig_linking(api_client: TestClient, test_db_session: Session):
    # GET /systems
    resp_sys = api_client.get("/api/v1/simulations/systems")
    assert resp_sys.status_code == 200
    payload_sys = resp_sys.json()
    system_ids = {s["system_id"] for s in payload_sys["systems"]}
    assert system_ids == {"damped_harmonic_oscillator", "lorenz_63", "thermal_network_3node"}
    for s in payload_sys["systems"]:
        assert s["non_biological_verification_system"] is True
        assert len(s["latex_equations"]) >= 2

    # POST /run (persist=True)
    run_req = {
        "system_id": "damped_harmonic_oscillator",
        "parameters": {"mass": 1.0, "damping": 0.25, "stiffness": 4.0, "drive_amp": 1.2, "drive_freq": 1.5},
        "initial_conditions": {"x0": 1.0, "v0": 0.0},
        "t_span": [0.0, 20.0],
        "n_points": 300,
        "method": "RK45",
        "rtol": 1e-6,
        "atol": 1e-9,
        "persist": True,
        "label": "API Contract Verification Run",
    }
    resp_run = api_client.post("/api/v1/simulations/run", json=run_req)
    assert resp_run.status_code == 200
    data = resp_run.json()
    assert data["epistemic_status"] == "COMPUTATIONAL_VERIFIED"
    assert data["validation"]["passed"] is True
    assert data["elsig_node_id"] is not None
    assert data["elsig_node_id"].startswith("sim_node_")

    # Verify DB SimulationRun row exists
    db_run = test_db_session.get(SimulationRun, data["run_id"])
    assert db_run is not None
    assert db_run.run_hash == data["run_hash"]
    assert db_run.elsig_node_id == data["elsig_node_id"]

    # Verify ELSIG EvidenceNode row exists and links cleanly
    db_node = test_db_session.get(EvidenceNode, data["elsig_node_id"])
    assert db_node is not None
    assert db_node.node_type == "simulation_run"
    assert db_node.epistemic_status == "COMPUTATIONAL_VERIFIED"
    assert db_node.artifact_ref_id == data["run_id"]
    assert 0.0 <= db_node.confidence <= 1.0
    assert 0.0 <= db_node.uncertainty <= 1.0

    # Re-submitting identical run must succeed cleanly with identical run_hash
    resp_run2 = api_client.post("/api/v1/simulations/run", json=run_req)
    assert resp_run2.status_code == 200
    assert resp_run2.json()["run_hash"] == data["run_hash"]

    # GET /runs & GET /runs/{run_id}
    resp_list = api_client.get("/api/v1/simulations/runs")
    assert resp_list.status_code == 200
    assert resp_list.json()["total"] == 1

    resp_detail = api_client.get(f"/api/v1/simulations/runs/{data['run_id']}")
    assert resp_detail.status_code == 200
    detail = resp_detail.json()
    assert detail["hash_verified"] is True
    assert detail["run_hash"] == data["run_hash"]
    assert len(detail["t"]) == 300
    assert "trajectory" in detail["plotly_figures"]


def test_api_sensitivity_convergence_and_error_handling(api_client: TestClient):
    # POST /sensitivity
    resp_sens = api_client.post(
        "/api/v1/simulations/sensitivity",
        json={
            "system_id": "thermal_network_3node",
            "perturbation_frac": 0.15,
            "n_samples": 32,
            "sweep_params": ["G12", "G23"],
            "sweep_grid_size": 5,
        },
    )
    assert resp_sens.status_code == 200
    s_data = resp_sens.json()
    assert len(s_data["oat_sensitivities"]) == 8
    assert len(s_data["sobol_indices"]) == 8
    assert s_data["sweep_2d"]["param_x"] == "G12"
    assert s_data["sweep_2d"]["param_y"] == "G23"
    assert "tornado" in s_data["plotly_figures"]
    assert "sobol_bars" in s_data["plotly_figures"]
    assert "sweep_heatmap" in s_data["plotly_figures"]

    # POST /convergence
    resp_conv = api_client.post(
        "/api/v1/simulations/convergence",
        json={
            "system_id": "damped_harmonic_oscillator",
            "methods": ["RK23", "RK45", "DOP853"],
            "tolerances": [1e-3, 1e-6],
            "n_points": 150,
        },
    )
    assert resp_conv.status_code == 200
    c_data = resp_conv.json()
    assert len(c_data["records"]) == 6
    assert "convergence_error_vs_tol" in c_data["plotly_figures"]
    assert "efficiency_error_vs_nfev" in c_data["plotly_figures"]

    # Error handling checks
    assert api_client.post("/api/v1/simulations/run", json={"system_id": "nonexistent_sys"}).status_code == 404
    assert api_client.post(
        "/api/v1/simulations/run",
        json={"system_id": "damped_harmonic_oscillator", "method": "INVALID_SOLVER"},
    ).status_code == 422
    assert api_client.post(
        "/api/v1/simulations/run",
        json={"system_id": "damped_harmonic_oscillator", "parameters": {"mass": -2.0}},
    ).status_code == 422
    assert api_client.get("/api/v1/simulations/runs/sim_missing_id").status_code == 404


def test_seed_baseline_simulations_is_idempotent(test_db_session: Session):
    first = seed_baseline_simulations(test_db_session)
    assert len(first) == 3

    runs_after_first = test_db_session.execute(select(SimulationRun)).scalars().all()
    nodes_after_first = test_db_session.execute(
        select(EvidenceNode).where(EvidenceNode.node_type == "simulation_run")
    ).scalars().all()
    assert len(runs_after_first) == 3
    assert len(nodes_after_first) == 3
    assert all(r.epistemic_status == "COMPUTATIONAL_VERIFIED" for r in runs_after_first)
    assert all(n.epistemic_status == "COMPUTATIONAL_VERIFIED" for n in nodes_after_first)

    # Calling a second time must not duplicate rows
    second = seed_baseline_simulations(test_db_session)
    assert len(second) == 3
    runs_after_second = test_db_session.execute(select(SimulationRun)).scalars().all()
    nodes_after_second = test_db_session.execute(
        select(EvidenceNode).where(EvidenceNode.node_type == "simulation_run")
    ).scalars().all()
    assert len(runs_after_second) == 3
    assert len(nodes_after_second) == 3


def test_epistemic_status_downgrades_when_validation_fails():
    # Intentionally ultra-coarse tolerance (rtol=0.1) causes error >> 1e-4 threshold
    res = run_simulation(
        system_id="damped_harmonic_oscillator",
        method="RK23",
        rtol=0.1,
        atol=0.1,
        n_points=100,
        persist=False,
        include_figures=False,
    )
    assert res["validation"]["max_abs_error"] > 1e-4
    assert res["validation"]["passed"] is False
    assert res["epistemic_status"] == "REQUIRES_VALIDATION"


@pytest.mark.parametrize("method", ["RK23", "RK45", "DOP853", "Radau", "BDF"])
def test_all_five_scipy_solvers_pass_on_thermal_network(method):
    res = run_simulation(
        system_id="thermal_network_3node",
        method=method,
        rtol=1e-6,
        atol=1e-9,
        n_points=150,
        persist=False,
        include_figures=False,
    )
    assert res["epistemic_status"] == "COMPUTATIONAL_VERIFIED"
    assert res["validation"]["passed"] is True
    assert res["validation"]["conservation_drift"] < 1e-8
    assert res["validation"]["max_abs_error"] < 1e-3

