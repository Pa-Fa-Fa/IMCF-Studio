"""Geometric IMCF diagnostics: anisotropic perimeter P_Phi({u_p < t}) and regularization area."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .anisotropy import eval_aniso_s1
from .geometry import sample_shape
from .models import AnisoConfig, RunConfig


def _eval_phi_vectors(aniso: AnisoConfig, nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
    """Evaluate Phi(nx, ny) using 1-homogeneity on S^1."""
    norms = np.hypot(nx, ny)
    angles = np.arctan2(ny, nx)
    phi_hat = eval_aniso_s1(aniso, angles)
    return norms * phi_hat


def compute_boundary_aniso_perimeter(pts_ccw: np.ndarray, aniso: AnisoConfig) -> float:
    """Compute P_Phi(E) = int_{dE} Phi(nu) ds for a CCW closed polygon approximation."""
    nxt = np.roll(pts_ccw, -1, axis=0)
    edges = nxt - pts_ccw
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    valid = lengths > 1e-14
    if not np.any(valid):
        return 0.0
    # Outward unit normal for CCW boundary: (dy, -dx) / len
    nx = edges[valid, 1] / lengths[valid]
    ny = -edges[valid, 0] / lengths[valid]
    phi_vals = _eval_phi_vectors(aniso, nx, ny)
    return float(np.sum(lengths[valid] * phi_vals))


def _extract_level_perimeter(
    xy: np.ndarray,
    tris: np.ndarray,
    u: np.ndarray,
    t_level: float,
    aniso: AnisoConfig,
) -> float:
    """Extract P1 level set {u = t_level} segments inside triangles and integrate Phi(nu) ds."""
    u_tri = u[tris]
    # Perturb exact nodal hits slightly to avoid degenerate vertex-only intersections
    eps_hit = 1e-12 * max(1.0, abs(t_level))
    u_tri = np.where(np.abs(u_tri - t_level) < eps_hit, t_level + eps_hit, u_tri)
    below = u_tri < t_level
    n_below = np.sum(below, axis=1)
    mask = (n_below == 1) | (n_below == 2)
    if not np.any(mask):
        return 0.0

    t_active = tris[mask]
    u_active = u_tri[mask]
    b_active = below[mask]
    pts_active = xy[t_active]  # (K, 3, 2)

    # Compute P1 gradient of u on each active triangle to orient outward normal nabla u / |nabla u|
    p0, p1, p2 = pts_active[:, 0], pts_active[:, 1], pts_active[:, 2]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    valid_tri = np.abs(det) > 1e-24
    if not np.any(valid_tri):
        return 0.0

    t_active = t_active[valid_tri]
    u_active = u_active[valid_tri]
    b_active = b_active[valid_tri]
    pts_active = pts_active[valid_tri]
    det = det[valid_tri]
    p0, p1, p2 = pts_active[:, 0], pts_active[:, 1], pts_active[:, 2]

    # Outward normal direction of {u < t} points in +grad(u)
    du1 = u_active[:, 1] - u_active[:, 0]
    du2 = u_active[:, 2] - u_active[:, 0]
    gx = ((p2[:, 1] - p0[:, 1]) * du1 - (p1[:, 1] - p0[:, 1]) * du2) / det
    gy = (-(p2[:, 0] - p0[:, 0]) * du1 + (p1[:, 0] - p0[:, 0]) * du2) / det
    gnorm = np.hypot(gx, gy)
    good_g = gnorm > 1e-18
    if not np.any(good_g):
        return 0.0

    u_active = u_active[good_g]
    b_active = b_active[good_g]
    pts_active = pts_active[good_g]
    nx = gx[good_g] / gnorm[good_g]
    ny = gy[good_g] / gnorm[good_g]

    # Each active triangle has exactly one isolated vertex (either the only True or only False)
    iso_is_true = np.sum(b_active, axis=1) == 1
    iso_idx = np.where(iso_is_true, np.argmax(b_active, axis=1), np.argmin(b_active, axis=1))
    k_idx = np.arange(len(iso_idx))
    i_a = iso_idx
    i_b = (iso_idx + 1) % 3
    i_c = (iso_idx + 2) % 3

    ua = u_active[k_idx, i_a]
    ub = u_active[k_idx, i_b]
    uc = u_active[k_idx, i_c]
    pa = pts_active[k_idx, i_a]
    pb = pts_active[k_idx, i_b]
    pc = pts_active[k_idx, i_c]

    sa = np.clip((t_level - ua) / (ub - ua), 0.0, 1.0)[:, None]
    sb = np.clip((t_level - ua) / (uc - ua), 0.0, 1.0)[:, None]
    q1 = pa + sa * (pb - pa)
    q2 = pa + sb * (pc - pa)

    seg_len = np.hypot(q2[:, 0] - q1[:, 0], q2[:, 1] - q1[:, 1])
    phi_vals = _eval_phi_vectors(aniso, nx, ny)
    return float(np.sum(seg_len * phi_vals))


def compute_imcf_diagnostics(
    nodes_path: Path,
    tris_path: Path,
    cfg: RunConfig,
    p_final: float,
    n_levels: int = 12,
) -> dict[str, Any]:
    """Compute P_Phi(E_0), level-set P_Phi({u_p < t}) evolution, and regularization stats."""
    nodes = np.atleast_2d(np.loadtxt(nodes_path, delimiter=",", skiprows=1))
    tris = np.atleast_2d(np.loadtxt(tris_path, delimiter=",", skiprows=1, dtype=int))
    xy = nodes[:, :2]
    v = nodes[:, 2]
    u = nodes[:, 3]
    labels = nodes[:, 4] if nodes.shape[1] >= 5 else np.zeros(len(v))

    p_phi_e0 = 0.0
    for comp in cfg.all_e0():
        comp_pts = sample_shape(comp, n_pts=360)
        p_phi_e0 += compute_boundary_aniso_perimeter(comp_pts, cfg.aniso)

    free_mask = labels == 0
    v_free = v[free_mask] if np.any(free_mask) else v
    pos_free = v_free[v_free > 0.0]
    v_min_pos = float(np.min(pos_free)) if len(pos_free) > 0 else 0.0
    n_violations = int(np.count_nonzero((v_free <= 0.0) | (v_free > 1.0)))

    # Maximum interior u_p before boundary clipping
    u_free_pos = (1.0 - p_final) * np.log(pos_free) if len(pos_free) > 0 else np.array([0.0])
    u_int_max = float(np.max(u_free_pos))
    t_hi = max(0.08, 0.85 * u_int_max)
    t_lo = min(0.05, 0.1 * t_hi)
    t_grid = np.linspace(t_lo, t_hi, max(4, n_levels))

    levels_out: list[dict[str, float]] = []
    ratios: list[float] = []
    for t_val in t_grid:
        perim_int = _extract_level_perimeter(xy, tris, u, float(t_val), cfg.aniso)
        bound = p_phi_e0 * float(np.exp(t_val))
        ratio = perim_int / bound if bound > 1e-15 else 0.0
        if perim_int > 0.0:
            ratios.append(ratio)
        levels_out.append(
            {
                "t": round(float(t_val), 6),
                "p_phi_interior": round(perim_int, 8),
                "exp_bound": round(bound, 8),
                "ratio_to_bound": round(ratio, 6),
            }
        )

    # Regularization area fraction Phi(grad v) <= eps directly on P1 triangles
    pts_t = xy[tris]
    p0, p1, p2 = pts_t[:, 0], pts_t[:, 1], pts_t[:, 2]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    areas = 0.5 * np.abs(det)
    v_t = v[tris]
    dv1 = v_t[:, 1] - v_t[:, 0]
    dv2 = v_t[:, 2] - v_t[:, 0]
    safe_det = np.where(np.abs(det) > 1e-24, det, 1.0)
    gx = ((p2[:, 1] - p0[:, 1]) * dv1 - (p1[:, 1] - p0[:, 1]) * dv2) / safe_det
    gy = (-(p2[:, 0] - p0[:, 0]) * dv1 + (p1[:, 0] - p0[:, 0]) * dv2) / safe_det
    phi_grad_v = _eval_phi_vectors(cfg.aniso, gx, gy)
    tot_area = float(np.sum(areas))
    frac_eps = float(np.sum(areas[phi_grad_v <= cfg.solver.eps]) / tot_area) if tot_area > 0 else 0.0

    return {
        "p_phi_e0": p_phi_e0,
        "max_ratio_to_bound": max(ratios) if ratios else 0.0,
        "min_ratio_to_bound": min(ratios) if ratios else 0.0,
        "levels": levels_out,
        "frac_phi_le_eps": frac_eps,
        "v_min_pos": v_min_pos,
        "n_max_principle_violations": n_violations,
    }
