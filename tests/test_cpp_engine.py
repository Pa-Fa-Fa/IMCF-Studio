"""Tests for the compiled MSVC AVX2/OpenMP C++ solver engine (double & dd_real)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.models import AnisoConfig
from core.presets import builtin_presets
from core.runner import find_cpp_solver, run_simulation


def test_cpp_binary_exists() -> None:
    exe = find_cpp_solver()
    assert exe is not None and exe.exists(), "imcf_cpp_solver.exe must be built in cpp_engine/"


def test_cpp_double_vs_freefem_agreement(tmp_path: Path) -> None:
    cfg_ff = builtin_presets()[0]
    cfg_ff.solver.adapt_passes = 0
    cfg_ff.solver.backend = "freefem"
    cfg_ff.plot.export_svg = False
    cfg_ff.plot.export_pdf = False

    cfg_cpp = builtin_presets()[0]
    cfg_cpp.solver.adapt_passes = 0
    cfg_cpp.solver.backend = "cpp_double"
    cfg_cpp.plot.export_svg = False
    cfg_cpp.plot.export_pdf = False

    m_ff = asyncio.run(run_simulation(cfg_ff, tmp_path / "ff"))
    m_cpp = asyncio.run(run_simulation(cfg_cpp, tmp_path / "cpp"))

    assert m_cpp["backend_used"] == "cpp_double"
    assert m_ff["all_converged"] is True
    assert m_cpp["all_converged"] is True
    assert abs(m_ff["errors"]["initial"] - m_cpp["errors"]["initial"]) < 1e-4


def test_cpp_dd_breaks_double_precision_floor(tmp_path: Path) -> None:
    cfg = builtin_presets()[0]
    cfg.solver.backend = "cpp_dd"
    cfg.solver.tol = 1e-16
    cfg.solver.adapt_passes = 0
    cfg.plot.export_svg = False
    cfg.plot.export_pdf = False

    meta = asyncio.run(run_simulation(cfg, tmp_path))
    assert meta["backend_used"] == "cpp_dd"
    assert meta["all_converged"] is True
    assert meta["diagnostics"][-1]["max_res"] < 1e-16
    assert (Path(meta["run_dir"]) / "solution.vtu").exists()


def test_cpp_crystal_smooth_hybrid_adapt(tmp_path: Path) -> None:
    cfg = builtin_presets()[4]
    cfg.solver.backend = "cpp_double"
    cfg.solver.adapt_passes = 1
    cfg.plot.export_svg = False
    cfg.plot.export_pdf = False

    meta = asyncio.run(run_simulation(cfg, tmp_path))
    assert meta["backend_used"] == "cpp_double"
    init_diags = [d for d in meta["diagnostics"] if d["phase"] == "initial"]
    adapt_diags = [d for d in meta["diagnostics"] if d["phase"].startswith("adapt_")]
    assert len(init_diags) == 5 and all(d["converged"] for d in init_diags)
    assert len(adapt_diags) == 1 and adapt_diags[0]["max_res"] < 1e-6
    rd = Path(meta["run_dir"])
    assert (rd / "solution.vtu").exists()
    assert (rd / "convergence.png").exists()


def test_cpp_symbolic_auto_fallback_to_freefem(tmp_path: Path) -> None:
    cfg = builtin_presets()[0]
    cfg.aniso = AnisoConfig(kind="symbolic", expr="sqrt(g1**2 + 1.5*g2**2)")
    cfg.solver.backend = "cpp_dd"
    cfg.solver.adapt_passes = 0
    cfg.solver.p_list = [2.0, 1.5]
    cfg.plot.export_svg = False
    cfg.plot.export_pdf = False

    meta = asyncio.run(run_simulation(cfg, tmp_path))
    assert meta["backend_used"] == "freefem"
    assert meta["all_converged"] is True
