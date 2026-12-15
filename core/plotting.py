"""High-resolution Matplotlib plotting and CSV/mesh/1D slice rendering."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.patches import Polygon as MplPolygon

from .anisotropy import analyze_anisotropy
from .geometry import sample_shape
from .models import AnisoConfig, PlotConfig, RunConfig


def _load_mesh_csv(nodes_path: Path, tris_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    nodes = np.loadtxt(nodes_path, delimiter=",", skiprows=1)
    tris = np.loadtxt(tris_path, delimiter=",", skiprows=1, dtype=int)
    x = nodes[:, 0]
    y = nodes[:, 1]
    if nodes.shape[1] >= 4:
        v = nodes[:, 2]
        u = nodes[:, 3]
        return np.column_stack([x, y]), tris, v, u
    return np.column_stack([x, y]), tris, None, None


def _save_fig_formats(fig: plt.Figure, base_path: Path, export_svg: bool, export_pdf: bool) -> list[str]:
    saved = []
    png_path = base_path.with_suffix(".png")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    saved.append(str(png_path))
    if export_svg:
        svg_path = base_path.with_suffix(".svg")
        fig.savefig(svg_path, bbox_inches="tight")
        saved.append(str(svg_path))
    if export_pdf:
        pdf_path = base_path.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight")
        saved.append(str(pdf_path))
    return saved


def render_solution_plot(run_dir: Path, cfg: RunConfig) -> list[str]:
    """Render contour + heatmap plot of u_p from solution_nodes.csv & solution_tris.csv."""
    xy, tris, _, u = _load_mesh_csv(run_dir / "solution_nodes.csv", run_dir / "solution_tris.csv")
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], tris)
    plot_cfg: PlotConfig = cfg.plot

    omega_pts = sample_shape(cfg.omega, n_pts=360)
    e0_pts = sample_shape(cfg.e0, n_pts=240)

    u_min = float(np.nanmin(u))
    u_max = float(np.nanmax(u))
    if plot_cfg.auto_levels:
        t_lo = max(0.05, u_min + 0.04 * max(1e-6, u_max - u_min))
        t_hi = max(t_lo + 0.05, u_max * 0.96)
    else:
        t_lo = float(plot_cfg.t_min)
        t_hi = max(t_lo + 1e-3, float(plot_cfg.t_max))
    n_c = max(4, int(plot_cfg.n_contours))
    levels = np.linspace(t_lo, t_hi, n_c)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    cmap = plt.get_cmap(plot_cfg.colormap).copy()
    cf = ax.tricontourf(tri, u, levels=levels, cmap=cmap, extend="both")
    ax.tricontour(tri, u, levels=levels, colors="white", linewidths=0.75, alpha=0.9)

    e0_patch = MplPolygon(e0_pts, closed=True, facecolor="black", edgecolor="red", linewidth=1.8, zorder=4)
    ax.add_patch(e0_patch)
    om_closed = np.vstack([omega_pts, omega_pts[0]])
    ax.plot(om_closed[:, 0], om_closed[:, 1], color="black", linewidth=2.0, zorder=5)

    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$u_p(x, y)$", fontsize=11)

    ax.set_aspect("equal", adjustable="box")
    pad = 0.04 * max(
        float(np.ptp(omega_pts[:, 0])),
        float(np.ptp(omega_pts[:, 1])),
        1.0,
    )
    ax.set_xlim(float(np.min(omega_pts[:, 0])) - pad, float(np.max(omega_pts[:, 0])) + pad)
    ax.set_ylim(float(np.min(omega_pts[:, 1])) - pad, float(np.max(omega_pts[:, 1])) + pad)
    ax.set_title(f"{cfg.name}  (p = {cfg.solver.p_list[-1]:.2f})", fontsize=12, fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()

    saved = _save_fig_formats(fig, run_dir / "solution_contours", plot_cfg.export_svg, plot_cfg.export_pdf)
    plt.close(fig)
    return saved


def render_meshes_plot(run_dir: Path, plot_cfg: PlotConfig) -> list[str]:
    """Render side-by-side initial mesh and final adapted mesh."""
    xy0, tris0, _, _ = _load_mesh_csv(run_dir / "mesh_initial_nodes.csv", run_dir / "mesh_initial_tris.csv")
    xy1, tris1, _, _ = _load_mesh_csv(run_dir / "solution_nodes.csv", run_dir / "solution_tris.csv")
    tri0 = mtri.Triangulation(xy0[:, 0], xy0[:, 1], tris0)
    tri1 = mtri.Triangulation(xy1[:, 0], xy1[:, 1], tris1)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2))
    for ax, tri, n_v, n_t, label in [
        (axes[0], tri0, len(xy0), len(tris0), "Malla inicial"),
        (axes[1], tri1, len(xy1), len(tris1), "Malla final"),
    ]:
        ax.triplot(tri, color="#2563eb", linewidth=0.35, alpha=0.85)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{label}\n(nv = {n_v}, nt = {n_t})", fontsize=11, fontweight="bold")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.tight_layout()

    saved = _save_fig_formats(fig, run_dir / "meshes", plot_cfg.export_svg, plot_cfg.export_pdf)
    plt.close(fig)
    return saved


def render_slice_plot(run_dir: Path, cfg: RunConfig, p_final: float) -> dict[str, Any]:
    """Render 1D profile of u_p along a ray from (e0.cx, e0.cy) at slice_angle_deg."""
    xy, tris, _, u = _load_mesh_csv(run_dir / "solution_nodes.csv", run_dir / "solution_tris.csv")
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], tris)
    interp = mtri.LinearTriInterpolator(tri, u)

    ang = math.radians(cfg.plot.slice_angle_deg)
    dx, dy = math.cos(ang), math.sin(ang)

    # Bounding diameter to cover the full domain
    omega_pts = sample_shape(cfg.omega, n_pts=360)
    max_rad = float(np.max(np.hypot(omega_pts[:, 0] - cfg.e0.cx, omega_pts[:, 1] - cfg.e0.cy)))
    s_grid = np.linspace(0.0, max_rad * 1.02, 500)
    xs = cfg.e0.cx + s_grid * dx
    ys = cfg.e0.cy + s_grid * dy
    u_vals = interp(xs, ys)
    mask = ~np.ma.getmaskarray(u_vals)
    r_valid = s_grid[mask]
    u_valid = np.asarray(u_vals[mask], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(r_valid, u_valid, lw=2.2, color="#1d4ed8", label=f"FreeFEM++ P1 (p = {p_final:.2f})")

    err_max_1d: float | None = None
    is_concentric_iso = (
        cfg.aniso.kind == "isotropic"
        and cfg.omega.kind == "disk"
        and cfg.e0.kind == "disk"
        and abs(cfg.omega.cx - cfg.e0.cx) < 1e-10
        and abs(cfg.omega.cy - cfg.e0.cy) < 1e-10
    )
    if is_concentric_iso and len(r_valid) > 5:
        r0 = cfg.e0.r
        rext = cfg.omega.r
        gamma = (p_final - 2.0) / (p_final - 1.0)
        denom = r0**gamma - rext**gamma
        r_a = r0 + 0.015 * (rext - r0)
        r_b = rext - 0.033 * (rext - r0)
        sub = (r_valid >= r_a) & (r_valid <= r_b)
        r_ex = r_valid[sub]
        v_ex = (r_ex**gamma - rext**gamma) / denom
        u_ex = (1.0 - p_final) * np.log(v_ex)
        err_max_1d = float(np.max(np.abs(u_valid[sub] - u_ex)))
        ax.plot(r_ex, u_ex, "--", lw=2.0, color="#d97706", label=f"Exacta p-armónica (errMax = {err_max_1d:.5f})")
        ax.plot(r_ex, np.log(r_ex / r0), ":", lw=1.8, color="#16a34a", label="Límite IMCF: log(r/r0)")

    ax.set_xlabel("Distancia radial r desde (e0.cx, e0.cy)")
    ax.set_ylabel(r"$u_p(r)$")
    ax.set_title(f"Perfil 1D (ángulo = {cfg.plot.slice_angle_deg:.1f}°)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()

    saved = _save_fig_formats(fig, run_dir / "slice_1d", cfg.plot.export_svg, cfg.plot.export_pdf)
    plt.close(fig)
    return {"files": saved, "err_max_1d": err_max_1d}


def render_wulff_plot(aniso: AnisoConfig, out_base: Path, export_svg: bool = True, export_pdf: bool = False) -> list[str]:
    """Render Wulff shape W for the given anisotropy."""
    info = analyze_anisotropy(aniso)
    if not info["valid"]:
        return []
    pts = info["wulff_pts"]
    closed = np.vstack([pts, pts[0]])
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.fill(closed[:, 0], closed[:, 1], color="#3b82f6", alpha=0.16)
    ax.plot(closed[:, 0], closed[:, 1], color="#1e40af", lw=2.2)
    ax.axhline(0, color="#94a3b8", lw=0.7)
    ax.axvline(0, color="#94a3b8", lw=0.7)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Forma de Wulff $\\mathcal{W}_\\Phi$", fontsize=11, fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    saved = _save_fig_formats(fig, out_base, export_svg, export_pdf)
    plt.close(fig)
    return saved
