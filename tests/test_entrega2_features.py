"""Tests for Entrega 2 scientific, numerical, and UX features."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.anisotropy import anisotropy_inline_snippets
from core.geometry import validate_geometry_multi
from core.models import AnisoConfig, PlotConfig, RunConfig, ShapeConfig, SolverConfig
from core.plotting import render_convergence_plot, render_solution_plot
from core.presets import builtin_presets
from core.runner import run_simulation
from core.sweep import run_convergence_sweep


def test_anisotropy_inline_snippets_all_kinds() -> None:
    for aniso in [
        AnisoConfig(kind="isotropic"),
        AnisoConfig(kind="elliptic", a=1.5, b=0.8, theta_deg=25.0),
        AnisoConfig(kind="crystal_smooth", n_sides=6, q=8, theta_deg=15.0, sigma=0.05),
        AnisoConfig(kind="symbolic", expr="sqrt(g1**2 + 2.0*g2**2)"),
    ]:
        snips = anisotropy_inline_snippets(aniso)
        assert "body" in snips and "energy_body" in snips
        assert "twoF" in snips["body"]
        assert "hf11" in snips["body"]


def test_multi_e0_validation_and_overlap_rejection() -> None:
    omega = ShapeConfig(kind="rectangle", cx=0.0, cy=0.0, width=4.0, height=4.0)
    c1 = ShapeConfig(kind="disk", cx=-0.55, cy=0.0, r=0.35)
    c2 = ShapeConfig(kind="disk", cx=0.55, cy=0.0, r=0.35)
    ok, msg, clr, _, pts_list = validate_geometry_multi(omega, [c1, c2])
    assert ok, msg
    assert len(pts_list) == 2
    assert clr > 0.35

    c_overlap = ShapeConfig(kind="disk", cx=-0.2, cy=0.0, r=0.45)
    ok_bad, msg_bad, _, _, _ = validate_geometry_multi(omega, [c1, c_overlap])
    assert not ok_bad
    assert ("solap" in msg_bad.lower()) or ("cruz" in msg_bad.lower()) or ("margen" in msg_bad.lower())


def test_solution_plot_long_title_and_convergence_plot(tmp_path: Path) -> None:
    cfg = RunConfig(
        name="Título extremadamente largo para comprobar el wrap automático sin solapar la barra de color",
        omega=ShapeConfig(kind="disk", cx=0.0, cy=0.0, r=2.0),
        e0=ShapeConfig(kind="disk", cx=0.0, cy=0.0, r=0.5),
        plot=PlotConfig(export_svg=False, export_pdf=False),
    )
    # Build tiny synthetic triangular grid
    pts = np.array([[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5], [0.0, 0.0]])
    tris = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    vals_v = np.array([0.1, 0.1, 0.1, 0.1, 0.9])
    vals_u = np.array([1.2, 1.2, 1.2, 1.2, 0.1])
    (tmp_path / "solution_nodes.csv").write_text(
        "x,y,v,u,boundary_label\n"
        + "\n".join(f"{pts[i,0]},{pts[i,1]},{vals_v[i]},{vals_u[i]},0" for i in range(len(pts)))
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "solution_tris.csv").write_text(
        "i0,i1,i2\n" + "\n".join(f"{t[0]},{t[1]},{t[2]}" for t in tris) + "\n",
        encoding="utf-8",
    )
    saved_sol = render_solution_plot(tmp_path, cfg, p_final=1.1)
    assert any(p.endswith("solution_contours.png") for p in saved_sol)
    assert (tmp_path / "solution_contours.png").exists()

    iters = [
        {"phase": "initial", "p": 2.0, "iter": 1, "res_norm": 1e-2, "energy": 2.0, "alpha": 1.0, "step_norm": 0.5},
        {"phase": "initial", "p": 1.1, "iter": 1, "res_norm": 5e-2, "energy": 3.5, "alpha": 0.25, "step_norm": 0.1},
        {"phase": "initial", "p": 1.1, "iter": 2, "res_norm": 1e-12, "energy": 3.4, "alpha": 1.0, "step_norm": 1e-8},
    ]
    saved_conv = render_convergence_plot(tmp_path, iters)
    assert any(p.endswith("convergence.png") for p in saved_conv)
    assert (tmp_path / "convergence.png").exists()


def test_preset8_multi_e0_freefem_e2e(tmp_path: Path) -> None:
    cfg = builtin_presets()[7]
    cfg.solver.adapt_passes = 0
    cfg.solver.p_list = [2.0, 1.5, 1.15]
    cfg.plot.export_svg = False
    cfg.plot.export_pdf = False
    meta = asyncio.run(run_simulation(cfg, tmp_path))
    assert meta["all_converged"] is True
    assert meta["imcf_diagnostics"]["p_phi_e0"] > 4.0  # 2 * 2*pi*0.35 ≈ 4.398
    assert (Path(meta["run_dir"]) / "convergence.png").exists()


def test_u_direct_formulation_p102_e2e(tmp_path: Path) -> None:
    cfg = builtin_presets()[0]
    cfg.solver.formulation = "u_direct"
    cfg.solver.p_list = [2.0, 1.5, 1.25, 1.15, 1.05, 1.02]
    cfg.solver.u_eps = 1e-4
    cfg.solver.u_switch_p = 1.15
    cfg.solver.adapt_passes = 1
    cfg.plot.export_svg = False
    cfg.plot.export_pdf = False
    meta = asyncio.run(run_simulation(cfg, tmp_path))
    assert meta["all_converged"] is True
    assert abs(meta["p_final"] - 1.02) < 1e-9
    assert meta["errors"]["final"] < 0.05
    assert meta["reg_stats"]["frac_phi_le_eps"] < 0.01


def test_convergence_sweep_2_points(tmp_path: Path) -> None:
    cfg = builtin_presets()[0]
    cfg.solver.backend = "cpp_double"
    cfg.solver.adapt_passes = 0
    cfg.solver.p_list = [2.0, 1.5, 1.1]
    cfg.plot.export_svg = False
    cfg.plot.export_pdf = False
    res = asyncio.run(run_convergence_sweep(cfg, "mesh", [48, 80], tmp_path))
    assert len(res["rows"]) == 2
    assert res["rows"][1]["nt"] > res["rows"][0]["nt"]
    assert res["rows"][1]["err_analytic"] < res["rows"][0]["err_analytic"]
    assert Path(res["csv_path"]).exists()
    assert Path(res["plot_png"]).exists()
