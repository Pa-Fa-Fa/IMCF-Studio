"""Tests for 2D geometry sampling, smooth_polygon alignment, and E_0 subset validation."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.geometry import (
    _get_ccw_polygon_vertices,
    sample_shape,
    shape_centroid,
    shape_to_freefem_borders,
    validate_geometry,
)
from core.models import ShapeConfig


def test_smooth_polygon_matches_polygon_convention_and_is_convex() -> None:
    n = 6
    r = 2.0
    poly = ShapeConfig(kind="polygon", r=r, n_sides=n, theta_deg=0.0)
    smooth = ShapeConfig(kind="smooth_polygon", r=r, n_sides=n, theta_deg=0.0, q_smooth=40.0)

    p_verts = _get_ccw_polygon_vertices(poly)
    s_pts = sample_shape(smooth, n_pts=360)

    # Strict convexity check via CCW cross products
    d = np.roll(s_pts, -1, axis=0) - s_pts
    cross = d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1)
    assert float(np.min(cross)) > 0.0

    # At phi = 0 (vertex direction), radius approaches r; at phi = 30 deg (edge midpoint), radius = r*cos(pi/6)
    rads = np.hypot(s_pts[:, 0], s_pts[:, 1])
    assert rads[0] == pytest.approx(r, rel=0.03)
    assert rads[30] == pytest.approx(r * math.cos(math.pi / n), rel=1e-4)
    assert float(np.max(np.hypot(p_verts[:, 0], p_verts[:, 1]))) == pytest.approx(r, rel=1e-12)

    # FreeFEM border code uses the same (k + 0.5) edge normals and apothem factor
    decl, _ = shape_to_freefem_borders(smooth, "Om", 2, 120, False)
    assert "(k + 0.5)" in decl
    assert f"{r * math.cos(math.pi / n):.12g}" in decl


def test_vertices_deduplicates_closing_point_and_computes_centroid() -> None:
    sh = ShapeConfig(
        kind="vertices",
        cx=99.0,
        cy=-99.0,
        vertices=[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]],
    )
    verts = _get_ccw_polygon_vertices(sh)
    assert verts.shape == (4, 2)
    cx, cy = shape_centroid(sh)
    assert cx == pytest.approx(1.0, abs=1e-12)
    assert cy == pytest.approx(1.0, abs=1e-12)


def test_validate_geometry_inside_outside_and_nonconvex() -> None:
    omega_l = ShapeConfig(
        kind="vertices",
        vertices=[[-2.0, -2.0], [2.0, -2.0], [2.0, 0.0], [0.0, 0.0], [0.0, 2.0], [-2.0, 2.0]],
    )
    e0_ok = ShapeConfig(kind="disk", cx=-1.0, cy=-1.0, r=0.4)
    e0_out = ShapeConfig(kind="disk", cx=1.0, cy=1.0, r=0.4)

    ok1, _, clr1, _, _ = validate_geometry(omega_l, e0_ok)
    ok2, _, _, _, _ = validate_geometry(omega_l, e0_out)
    assert ok1 is True and clr1 > 0.5
    assert ok2 is False


def test_parametric_rejects_open_or_self_intersecting() -> None:
    open_sh = ShapeConfig(kind="parametric", x_expr="cos(t)", y_expr="sin(0.5*t)")
    fig8 = ShapeConfig(kind="parametric", x_expr="sin(t)", y_expr="sin(2*t)")
    with pytest.raises(ValueError):
        sample_shape(open_sh)
    with pytest.raises(ValueError):
        sample_shape(fig8)
