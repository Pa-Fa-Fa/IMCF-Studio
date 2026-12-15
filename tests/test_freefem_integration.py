"""End-to-end FreeFEM++ integration tests for IMCF Studio and standalone imcf_anisotropo.edp."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.models import AnisoConfig, PlotConfig, RunConfig, ShapeConfig, SolverConfig
from core.presets import builtin_presets
from core.runner import find_freefem, run_simulation


def _require_freefem() -> Path:
    try:
        return find_freefem()
    except FileNotFoundError:
        pytest.skip("FreeFem++.exe not available")


def test_concentric_disks_p2_and_p110(tmp_path: Path) -> None:
    _require_freefem()
    # 1. p_final == 2.0 (tests logarithmic branch without 0/0 NaN)
    cfg_p2 = RunConfig(
        name="Test p=2.0",
        omega=ShapeConfig(kind="disk", r=2.0),
        e0=ShapeConfig(kind="disk", r=0.5),
        aniso=AnisoConfig(kind="isotropic"),
        solver=SolverConfig(p_list=[2.0], nbnd=120, n_inner=80, adapt_passes=1),
        plot=PlotConfig(export_svg=False, export_pdf=False),
    )
    meta_p2 = asyncio.run(run_simulation(cfg_p2, tmp_path))
    assert meta_p2["p_final"] == pytest.approx(2.0)
    assert meta_p2["all_converged"] is True
    assert np.isfinite(meta_p2["errors"]["initial"])
    assert np.isfinite(meta_p2["errors"]["final"])
    assert meta_p2["errors"]["final"] < 0.03

    # 2. p_final == 1.10 with adaptmesh
    cfg_p11 = RunConfig(
        name="Test p=1.10",
        omega=ShapeConfig(kind="disk", r=2.0),
        e0=ShapeConfig(kind="disk", r=0.5),
        aniso=AnisoConfig(kind="isotropic"),
        solver=SolverConfig(p_list=[2.0, 1.5, 1.25, 1.15, 1.10], adapt_passes=1),
        plot=PlotConfig(export_svg=False, export_pdf=False),
    )
    meta_p11 = asyncio.run(run_simulation(cfg_p11, tmp_path))
    assert meta_p11["all_converged"] is True
    assert meta_p11["errors"]["final"] < 0.015
    assert meta_p11["imcf_diagnostics"]["p_phi_e0"] == pytest.approx(2.0 * np.pi * 0.5, rel=1e-3)


def test_square_crystal_labels_and_diagnostics(tmp_path: Path) -> None:
    _require_freefem()
    presets = builtin_presets()
    cfg = RunConfig.from_dict(presets[4].to_dict())  # Ej. 5: Hexagono cristalino L8 (15 deg) en cuadrado
    cfg.plot.export_svg = False
    cfg.plot.export_pdf = False
    meta = asyncio.run(run_simulation(cfg, tmp_path))

    init_diags = [d for d in meta["diagnostics"] if d["phase"] == "initial"]
    adapt_diags = [d for d in meta["diagnostics"] if d["phase"].startswith("adapt_")]
    assert len(init_diags) == 5
    assert all(d["converged"] is True and d["stop_reason"] == "residual_met" for d in init_diags)
    assert all(d["max_res"] < cfg.solver.tol for d in init_diags)
    assert len(adapt_diags) == 1
    d_ad = adapt_diags[0]
    assert d_ad["stop_reason"] in {"residual_met", "small_step_high_res"}
    assert d_ad["converged"] == (d_ad["max_res"] < cfg.solver.tol)
    assert d_ad["max_res"] < 1e-6
    assert meta["reg_stats"]["n_violations"] == 0

    # Verify boundary_label has no 0 or -1 on actual boundary edges
    rdir = Path(meta["run_dir"])
    nodes = np.loadtxt(rdir / "solution_nodes.csv", delimiter=",", skiprows=1)
    tris = np.loadtxt(rdir / "solution_tris.csv", delimiter=",", skiprows=1, dtype=int)
    edges = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    u_edges, counts = np.unique(edges, axis=0, return_counts=True)
    bnd_nodes = np.unique(u_edges[counts == 1])
    labels = nodes[:, 4]
    assert np.all(np.isin(labels[bnd_nodes], [1, 2]))


def test_symbolic_abs_euler_e_and_asymmetric(tmp_path: Path) -> None:
    _require_freefem()
    for name, expr in [
        ("abs_euler", "sqrt((abs(g1)**3 + abs(g2)**3)**(2/3) + 0.05**2 * (g1**2 + g2**2)) + 0.0*E"),
        ("randers_asym", "sqrt(g1**2 + g2**2) + 0.25 * g1"),
    ]:
        cfg = RunConfig(
            name=f"Sym {name}",
            omega=ShapeConfig(kind="disk", r=2.0),
            e0=ShapeConfig(kind="disk", r=0.5),
            aniso=AnisoConfig(kind="symbolic", expr=expr),
            solver=SolverConfig(p_list=[2.0, 1.5, 1.2], nbnd=64, n_inner=40, adapt_passes=0),
            plot=PlotConfig(export_svg=False, export_pdf=False),
        )
        meta = asyncio.run(run_simulation(cfg, tmp_path))
        assert meta["all_converged"] is True
        assert meta["reg_stats"]["n_violations"] == 0


def test_h4_elliptic_wulff_annulus_exact(tmp_path: Path) -> None:
    _require_freefem()
    presets = builtin_presets()
    cfg = RunConfig.from_dict(presets[6].to_dict())  # Ej. 7: Corona de Wulff eliptica H4
    cfg.plot.export_svg = False
    cfg.plot.export_pdf = False
    meta = asyncio.run(run_simulation(cfg, tmp_path))
    assert meta["all_converged"] is True
    assert "final" in meta["errors"]
    assert meta["errors"]["final"] < 0.015


def test_standalone_edp_cli_p2_and_pmin_130() -> None:
    ff = _require_freefem()
    edp_path = Path(__file__).resolve().parents[2] / "imcf_anisotropo.edp"
    for args in (
        ["-case", "1", "-pmin", "2.0", "-adapt", "0", "-plot", "0"],
        ["-case", "1", "-pmin", "1.30", "-adapt", "1", "-plot", "0"],
    ):
        res = subprocess.run(
            [str(ff), "-nw", "-v", "0", str(edp_path), *args],
            cwd=str(edp_path.parent),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert res.returncode == 0, res.stdout + "\n" + res.stderr
        assert "nan" not in res.stdout.lower()
        if "1.30" in args:
            assert "p = 1.3" in res.stdout
