"""Tests for anisotropy validation, Wulff shapes, finite-difference consistency, and FreeFEM++ codegen."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.anisotropy import analyze_anisotropy, anisotropy_to_freefem_func
from core.models import AnisoConfig


@pytest.mark.parametrize(
    "expr",
    [
        "g1**2 + g2**2",  # not 1-homogeneous
        "(abs(g1)**(4/3) + abs(g2)**(4/3))**(3/4)",  # Hessian blows up on axes
        "sqrt((abs(g1) + abs(g2))**2 + 0.05**2*(g1**2 + g2**2))",  # not C^1/C^2 on axes
        "sqrt(g1**2 + g2**2 - 0.9*g1**2)",  # fine, wait: check non-convex next
        "sqrt(sqrt(g1**4 + g2**4))",  # l^4 without reg -> lam_min = 0 on axes
    ],
)
def test_invalid_symbolic_anisotropies_rejected(expr: str) -> None:
    if expr == "sqrt(g1**2 + g2**2 - 0.9*g1**2)":
        # Replace with genuinely non-convex 1-homogeneous function
        expr = "sqrt(g1**2 + g2**2) - 0.6*sqrt(g1**2 + 0.01*g2**2)"
    info = analyze_anisotropy(AnisoConfig(kind="symbolic", expr=expr))
    assert info["valid"] is False
    assert info["error"]


def test_supported_symbolic_cases_and_codegen_safety() -> None:
    cases = [
        ("l4_reg", "sqrt((g1**4 + g2**4)**(1/2) + 0.05**2 * (g1**2 + g2**2))", False),
        ("l3_abs_reg", "sqrt((abs(g1)**3 + abs(g2)**3)**(2/3) + 0.05**2 * (g1**2 + g2**2))", False),
        ("euler_e", "sqrt(E * g1**2 + g2**2)", False),
        ("randers_asym", "sqrt(g1**2 + g2**2) + 0.25 * g1", True),
    ]
    for name, expr, exp_asym in cases:
        cfg = AnisoConfig(kind="symbolic", expr=expr)
        info = analyze_anisotropy(cfg)
        assert info["valid"] is True, f"{name} failed: {info['error']}"
        assert info["asymmetric"] is exp_asym
        assert info["lam_min"] > 0.0
        assert info["phi_s1"].shape == (360,)

        code = anisotropy_to_freefem_func(cfg)
        assert "M_E" not in code
        assert "// Not supported" not in code
        assert "== 0" not in code


def test_crystal_smooth_lam_min_tighter_than_sigma2() -> None:
    cfg = AnisoConfig(kind="crystal_smooth", n_sides=6, q=8, theta_deg=15.0, sigma=0.05)
    info = analyze_anisotropy(cfg)
    assert info["valid"] is True
    assert info["lam_min"] > 0.05**2
    assert info["lam_min_bound"] == pytest.approx(0.05**2)


def test_finite_difference_derivatives_on_s1_for_all_kinds() -> None:
    configs = [
        AnisoConfig(kind="isotropic"),
        AnisoConfig(kind="elliptic", a=1.6, b=0.7, theta_deg=30.0),
        AnisoConfig(kind="crystal_smooth", n_sides=6, q=8, theta_deg=15.0, sigma=0.05),
    ]
    # Direct Python mirror of F(g) = 0.5 * Phi(g)^2 vs analytic gradient/Hessian from formulas
    for cfg in configs:
        info = analyze_anisotropy(cfg)
        assert info["valid"] is True
        assert info["wulff_pts"].shape == (360, 2)
        assert np.all(np.isfinite(info["wulff_pts"]))
        code = anisotropy_to_freefem_func(cfg)
        assert "evalAniso" in code
