"""Thread-safe high-resolution Matplotlib plotting (Figure/FigureCanvasAgg)."""

from __future__ import annotations

import math
import os
import textwrap
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".mplconfig"))
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.tri as mtri
import numpy as np

from .anisotropy import analyze_anisotropy
from .edp_generator import detect_analytic_reference
from .geometry import sample_shape, shape_centroid
from .models import AnisoConfig, PlotConfig, RunConfig


def exact_moser_u(r_dual: np.ndarray, r0_dual: float, r_ext_dual: float, p_val: float) -> np.ndarray:
    """Stable analytic Moser solution u_p = (1-p) log v_p on [r0_dual, r_ext_dual)."""
    gamma = (p_val - 2.0) / (p_val - 1.0)
    if abs(gamma) < 1e-6:
        v_ex = np.log(r_ext_dual / r_dual) / math.log(r_ext_dual / r0_dual)
        return (1.0 - p_val) * np.log(np.maximum(1e-300, v_ex))

    def log_diff(s: np.ndarray | float) -> np.ndarray | float:
        z = gamma * np.log(np.asarray(s, dtype=float) / r_ext_dual)
        return np.maximum(z, 0.0) + np.log(-np.expm1(-np.abs(z)))

    return (1.0 - p_val) * (log_diff(r_dual) - log_diff(r0_dual))


def _load_mesh_csv(nodes_path: Path, tris_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    nodes = np.atleast_2d(np.loadtxt(nodes_path, delimiter=",", skiprows=1))
    tris = np.atleast_2d(np.loadtxt(tris_path, delimiter=",", skiprows=1, dtype=int))
    x = nodes[:, 0]
    y = nodes[:, 1]
    if nodes.shape[1] >= 4:
        v = nodes[:, 2]
        u = nodes[:, 3]
        return np.column_stack([x, y]), tris, v, u
    return np.column_stack([x, y]), tris, None, None


def _save_fig_formats(fig: Figure, base_path: Path, export_svg: bool, export_pdf: bool) -> list[str]:
    FigureCanvasAgg(fig)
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


def render_solution_plot(
    run_dir: Path,
    cfg: RunConfig,
    p_final: float | None = None,
    levels_override: np.ndarray | None = None,
    out_base: Path | None = None,
) -> list[str]:
    """Render contour + heatmap plot of u_p from solution_nodes.csv & solution_tris.csv."""
    xy, tris, _, u = _load_mesh_csv(run_dir / "solution_nodes.csv", run_dir / "solution_tris.csv")
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], tris)
    plot_cfg: PlotConfig = cfg.plot
    p_val = float(p_final) if p_final is not None else float(cfg.solver.validate_and_normalize().p_list[-1])

    omega_pts = sample_shape(cfg.omega, n_pts=360)
    e0_pts_list = [sample_shape(comp, n_pts=240) for comp in cfg.all_e0()]

    if levels_override is not None:
        levels = np.asarray(levels_override, dtype=float)
    else:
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

    fig = Figure(figsize=(6.8, 5.8))
    ax = fig.add_subplot(111)
    cmap = matplotlib.colormaps[plot_cfg.colormap].copy()
    cf = ax.tricontourf(tri, u, levels=levels, cmap=cmap, extend="both")
    ax.tricontour(tri, u, levels=levels, colors="white", linewidths=0.75, alpha=0.9)

    for comp_pts in e0_pts_list:
        e0_patch = MplPolygon(comp_pts, closed=True, facecolor="black", edgecolor="red", linewidth=1.8, zorder=4)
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
    raw_title = f"{cfg.name}  (p = {p_val:.2f})"
    wrapped_title = textwrap.fill(raw_title, width=44)
    title_fs = 10.5 if len(raw_title) > 42 else 12.0
    ax.set_title(wrapped_title, fontsize=title_fs, fontweight="bold", pad=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()

    target = out_base or (run_dir / "solution_contours")
    if out_base is not None:
        return _save_fig_formats(fig, target, False, False)
    return _save_fig_formats(fig, target, plot_cfg.export_svg, plot_cfg.export_pdf)


def render_meshes_plot(run_dir: Path, plot_cfg: PlotConfig) -> list[str]:
    """Render side-by-side initial mesh and final adapted mesh."""
    xy0, tris0, _, _ = _load_mesh_csv(run_dir / "mesh_initial_nodes.csv", run_dir / "mesh_initial_tris.csv")
    xy1, tris1, _, _ = _load_mesh_csv(run_dir / "solution_nodes.csv", run_dir / "solution_tris.csv")
    tri0 = mtri.Triangulation(xy0[:, 0], xy0[:, 1], tris0)
    tri1 = mtri.Triangulation(xy1[:, 0], xy1[:, 1], tris1)

    fig = Figure(figsize=(11.2, 5.2))
    axes = [fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)]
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

    return _save_fig_formats(fig, run_dir / "meshes", plot_cfg.export_svg, plot_cfg.export_pdf)


def render_slice_plot(run_dir: Path, cfg: RunConfig, p_final: float) -> dict[str, Any]:
    """Render 1D profile of u_p along a ray from E_0 centroid at slice_angle_deg."""
    xy, tris, _, u = _load_mesh_csv(run_dir / "solution_nodes.csv", run_dir / "solution_tris.csv")
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1], tris)
    interp = mtri.LinearTriInterpolator(tri, u)

    ang = math.radians(cfg.plot.slice_angle_deg)
    dx, dy = math.cos(ang), math.sin(ang)
    orig_x, orig_y = shape_centroid(cfg.e0)

    omega_pts = sample_shape(cfg.omega, n_pts=360)
    max_rad = float(np.max(np.hypot(omega_pts[:, 0] - orig_x, omega_pts[:, 1] - orig_y)))
    s_grid = np.linspace(0.0, max_rad * 1.02, 500)
    xs = orig_x + s_grid * dx
    ys = orig_y + s_grid * dy
    u_vals = interp(xs, ys)
    mask = ~np.ma.getmaskarray(u_vals)
    # Preserve NaN gaps so disconnected segments across non-convex holes are never bridged
    u_plot = np.where(mask, np.asarray(u_vals, dtype=float), np.nan)
    r_valid = s_grid[mask]
    u_valid = np.asarray(u_vals[mask], dtype=float)

    fig = Figure(figsize=(7.2, 4.4))
    ax = fig.add_subplot(111)
    ax.plot(s_grid, u_plot, lw=2.2, color="#1d4ed8", label=f"FreeFEM++ P1 (p = {p_final:.2f})")

    err_max_1d: float | None = None
    ref = detect_analytic_reference(cfg)
    if ref is not None and len(r_valid) > 5:
        r0d = ref["r0_dual"]
        Rextd = ref["R_dual"]
        th_diff = ang - math.radians(ref["theta_deg"])
        dual_per_s = math.hypot(math.cos(th_diff) / ref["a"], math.sin(th_diff) / ref["b"])
        r_dual = r_valid * dual_per_s
        rd_a = r0d + 0.015 * (Rextd - r0d)
        rd_b = Rextd - 0.033 * (Rextd - r0d)
        sub = (r_dual >= rd_a) & (r_dual <= rd_b)
        if np.any(sub):
            rd_ex = r_dual[sub]
            s_ex = r_valid[sub]
            u_ex = exact_moser_u(rd_ex, r0d, Rextd, p_final)
            err_max_1d = float(np.max(np.abs(u_valid[sub] - u_ex)))
            lbl_ex = "Exacta p-armónica" if ref["kind"] == "isotropic_disks" else "Exacta H4 Wulff"
            ax.plot(s_ex, u_ex, "--", lw=2.0, color="#d97706", label=f"{lbl_ex} (errMax = {err_max_1d:.5f})")
            ax.plot(s_ex, np.log(rd_ex / r0d), ":", lw=1.8, color="#16a34a", label="Límite IMCF: log(r_Φ/r₀)")

    ax.set_xlabel("Distancia s desde el centroide de E₀")
    ax.set_ylabel(r"$u_p(s)$")
    ax.set_title(f"Perfil 1D (ángulo = {cfg.plot.slice_angle_deg:.1f}°)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()

    saved = _save_fig_formats(fig, run_dir / "slice_1d", cfg.plot.export_svg, cfg.plot.export_pdf)
    return {"files": saved, "err_max_1d": err_max_1d}


def render_wulff_plot(aniso: AnisoConfig, out_base: Path, export_svg: bool = True, export_pdf: bool = False) -> list[str]:
    """Render Wulff shape W_Phi and polar Phi(theta) profile side by side."""
    info = analyze_anisotropy(aniso)
    if not info["valid"]:
        return []
    pts = info["wulff_pts"]
    closed = np.vstack([pts, pts[0]])
    theta = np.linspace(0.0, 2.0 * np.pi, len(info["phi_s1"]), endpoint=False)
    phi_closed = np.append(info["phi_s1"], info["phi_s1"][0])
    th_closed = np.append(theta, 2.0 * np.pi)

    fig = Figure(figsize=(8.6, 4.2))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.fill(closed[:, 0], closed[:, 1], color="#3b82f6", alpha=0.16)
    ax1.plot(closed[:, 0], closed[:, 1], color="#1e40af", lw=2.2)
    ax1.axhline(0, color="#94a3b8", lw=0.7)
    ax1.axvline(0, color="#94a3b8", lw=0.7)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_title("Forma de Wulff $\\mathcal{W}_\\Phi$", fontsize=11, fontweight="bold")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.grid(True, alpha=0.2)

    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    ax2.plot(th_closed, phi_closed, color="#0d9488", lw=2.0)
    ax2.fill(th_closed, phi_closed, color="#14b8a6", alpha=0.15)
    ax2.set_title("Perfil polar $\\Phi(\\cos\\theta,\\sin\\theta)$", fontsize=11, fontweight="bold", pad=12)

    fig.tight_layout()
    return _save_fig_formats(fig, out_base, export_svg, export_pdf)


def render_convergence_plot(
    run_dir: Path,
    iter_history: list[dict[str, Any]],
    export_svg: bool = False,
    export_pdf: bool = False,
) -> list[str]:
    """Render semi-log Newton residual & step-alpha convergence history across phases."""
    if not iter_history:
        return []
    xs = np.arange(1, len(iter_history) + 1, dtype=float)
    res_vals = np.array([max(1e-16, float(it["res_norm"])) for it in iter_history], dtype=float)
    alphas = np.array([float(it.get("alpha", 1.0)) for it in iter_history], dtype=float)
    damped = alphas < 0.99

    fig = Figure(figsize=(8.2, 4.4))
    ax = fig.add_subplot(111)
    ax.semilogy(xs, res_vals, color="#1d4ed8", lw=1.7, label=r"$\|g\|_{2}$ (residuo Newton)")
    if np.any(damped):
        ax.scatter(
            xs[damped],
            res_vals[damped],
            color="#dc2626",
            s=28,
            zorder=5,
            label=r"Paso amortiguado ($\alpha < 1$)",
        )

    prev_key = None
    for idx, it in enumerate(iter_history):
        key = (str(it.get("phase", "")), float(it.get("p", 0.0)))
        if key != prev_key:
            if idx > 0:
                ax.axvline(idx + 0.5, color="#94a3b8", linestyle="--", lw=0.9)
            label = f"{key[0]} (p={key[1]:.2f})"
            ax.text(
                idx + 0.7,
                0.96,
                label,
                transform=ax.get_xaxis_transform(),
                fontsize=7.5,
                color="#334155",
                rotation=90,
                va="top",
            )
            prev_key = key

    ax.set_xlabel("Iteración Newton acumulada")
    ax.set_ylabel("Residuo $\\|g\\|_2$ (escala log)")
    ax.set_title("Historial de convergencia Newton–Armijo", fontsize=11.5, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    return _save_fig_formats(fig, run_dir / "convergence", export_svg, export_pdf)
