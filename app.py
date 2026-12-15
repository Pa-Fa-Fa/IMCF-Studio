"""IMCF Anisotropo Studio — NiceGUI desktop/web wrapper for FreeFEM++ v4.17."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from nicegui import app, ui

from core.anisotropy import analyze_anisotropy
from core.geometry import sample_shape, validate_geometry
from core.models import AnisoConfig, PlotConfig, RunConfig, ShapeConfig, SolverConfig
from core.presets import (
    builtin_presets,
    delete_custom_preset,
    list_runs,
    load_custom_presets,
    save_custom_preset,
)
from core.runner import find_freefem, rerender_plots, run_simulation

STUDIO_DIR = Path(__file__).resolve().parent
RUNS_ROOT = STUDIO_DIR / "runs"
PRESETS_FILE = STUDIO_DIR / "presets.json"
RUNS_ROOT.mkdir(parents=True, exist_ok=True)

# Expose generated plots and export files via static route
app.add_static_files("/runs", str(RUNS_ROOT))

SHAPE_LABELS = {
    "disk": "Disco",
    "ellipse": "Elipse",
    "rectangle": "Rectángulo / Cuadrado",
    "polygon": "Polígono regular",
    "smooth_polygon": "Polígono suavizado (C∞)",
    "parametric": "Curva paramétrica",
    "vertices": "Vértices personalizados",
}

ANISO_LABELS = {
    "isotropic": "Isotrópica (|g|)",
    "elliptic": "Elíptica rotada",
    "crystal_smooth": "Cristalina suavizada (L^q)",
    "symbolic": "Simbólica libre Φ(g1, g2) [SymPy]",
}

THEMES = {
    "Midnight Indigo (Oscuro)": {
        "dark": True,
        "primary": "#6366f1",
        "secondary": "#818cf8",
        "accent": "#22d3ee",
        "positive": "#10b981",
        "warning": "#f59e0b",
        "negative": "#ef4444",
    },
    "Academic Paper (Claro)": {
        "dark": False,
        "primary": "#1d4ed8",
        "secondary": "#475569",
        "accent": "#0284c7",
        "positive": "#059669",
        "warning": "#d97706",
        "negative": "#dc2626",
    },
    "Emerald Lab (Oscuro)": {
        "dark": True,
        "primary": "#10b981",
        "secondary": "#34d399",
        "accent": "#38bdf8",
        "positive": "#22c55e",
        "warning": "#fbbf24",
        "negative": "#f87171",
    },
    "Warm Slate (Claro)": {
        "dark": False,
        "primary": "#b45309",
        "secondary": "#64748b",
        "accent": "#0369a1",
        "positive": "#15803d",
        "warning": "#ca8a04",
        "negative": "#b91c1c",
    },
}


def _pts_to_svg_poly(pts: np.ndarray, to_px) -> str:
    coords = [f"{to_px(float(x), float(y))[0]:.2f},{to_px(float(x), float(y))[1]:.2f}" for x, y in pts]
    return " ".join(coords)


def _build_domain_svg(
    omega_pts: np.ndarray,
    e0_pts: np.ndarray,
    e0_cx: float,
    e0_cy: float,
    valid: bool,
    size: int = 440,
) -> tuple[str, dict[str, float]]:
    """Build crisp SVG preview of E_0 inside Omega and return (svg_str, transform_meta)."""
    all_pts = omega_pts if len(e0_pts) == 0 else (np.vstack([omega_pts, e0_pts]) if len(omega_pts) > 0 else e0_pts)
    if len(all_pts) == 0:
        x_min, x_max, y_min, y_max = -2.5, 2.5, -2.5, 2.5
    else:
        cx_m = 0.5 * (float(np.min(all_pts[:, 0])) + float(np.max(all_pts[:, 0])))
        cy_m = 0.5 * (float(np.min(all_pts[:, 1])) + float(np.max(all_pts[:, 1])))
        span = max(
            float(np.ptp(all_pts[:, 0])),
            float(np.ptp(all_pts[:, 1])),
            1.0,
        )
        half = 0.62 * span
        x_min, x_max = cx_m - half, cx_m + half
        y_min, y_max = cy_m - half, cy_m + half

    margin = 28.0
    plot_w = size - 2 * margin
    scale = plot_w / (x_max - x_min)

    def to_px(wx: float, wy: float) -> tuple[float, float]:
        px = margin + (wx - x_min) * scale
        py = size - margin - (wy - y_min) * scale
        return px, py

    grid_lines = []
    step = 1.0 if (x_max - x_min) <= 8.0 else 2.0
    gx0 = math.ceil(x_min / step) * step
    while gx0 <= x_max:
        px, _ = to_px(gx0, 0.0)
        grid_lines.append(f'<line x1="{px:.1f}" y1="{margin}" x2="{px:.1f}" y2="{size-margin}" stroke="#64748b" stroke-opacity="0.2" stroke-width="1"/>')
        grid_lines.append(f'<text x="{px:.1f}" y="{size-10}" font-size="10" fill="#94a3b8" text-anchor="middle">{gx0:g}</text>')
        gx0 += step
    gy0 = math.ceil(y_min / step) * step
    while gy0 <= y_max:
        _, py = to_px(0.0, gy0)
        grid_lines.append(f'<line x1="{margin}" y1="{py:.1f}" x2="{size-margin}" y2="{py:.1f}" stroke="#64748b" stroke-opacity="0.2" stroke-width="1"/>')
        grid_lines.append(f'<text x="14" y="{py+3:.1f}" font-size="10" fill="#94a3b8" text-anchor="middle">{gy0:g}</text>')
        gy0 += step

    ax_x, _ = to_px(0.0, 0.0)
    _, ax_y = to_px(0.0, 0.0)
    axes_svg = ""
    if x_min <= 0 <= x_max:
        axes_svg += f'<line x1="{ax_x:.1f}" y1="{margin}" x2="{ax_x:.1f}" y2="{size-margin}" stroke="#94a3b8" stroke-opacity="0.45" stroke-width="1.2"/>'
    if y_min <= 0 <= y_max:
        axes_svg += f'<line x1="{margin}" y1="{ax_y:.1f}" x2="{size-margin}" y2="{ax_y:.1f}" stroke="#94a3b8" stroke-opacity="0.45" stroke-width="1.2"/>'

    om_poly = ""
    if len(omega_pts) > 2:
        pts_str = _pts_to_svg_poly(omega_pts, to_px)
        stroke = "#38bdf8" if valid else "#ef4444"
        om_poly = f'<polygon points="{pts_str}" fill="#38bdf8" fill-opacity="0.14" stroke="{stroke}" stroke-width="2.5"/>'

    e0_poly = ""
    if len(e0_pts) > 2:
        pts_str = _pts_to_svg_poly(e0_pts, to_px)
        e0_poly = f'<polygon points="{pts_str}" fill="#0f172a" fill-opacity="0.88" stroke="#ef4444" stroke-width="2.4"/>'

    cx_px, cy_px = to_px(e0_cx, e0_cy)
    cross_svg = (
        f'<circle cx="{cx_px:.1f}" cy="{cy_px:.1f}" r="4" fill="#facc15"/>'
        f'<line x1="{cx_px-7:.1f}" y1="{cy_px:.1f}" x2="{cx_px+7:.1f}" y2="{cy_px:.1f}" stroke="#facc15" stroke-width="1.5"/>'
        f'<line x1="{cx_px:.1f}" y1="{cy_px-7:.1f}" x2="{cx_px:.1f}" y2="{cy_px+7:.1f}" stroke="#facc15" stroke-width="1.5"/>'
    )

    svg = (
        f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="0" y="0" width="{size}" height="{size}" rx="12" fill="rgba(15,23,42,0.18)"/>'
        f'{"".join(grid_lines)}{axes_svg}{om_poly}{e0_poly}{cross_svg}'
        f'</svg>'
    )
    meta = {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max, "margin": margin, "size": float(size), "scale": scale}
    return svg, meta


def _build_wulff_svg(wulff_pts: np.ndarray, valid: bool, size: int = 320) -> str:
    if not valid or len(wulff_pts) < 3:
        return (
            f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" xmlns="http://www.w3.org/2000/svg">'
            f'<rect x="0" y="0" width="{size}" height="{size}" rx="12" fill="rgba(239,68,68,0.12)"/>'
            f'<text x="{size/2}" y="{size/2}" fill="#ef4444" font-size="13" text-anchor="middle">Forma de Wulff inválida</text>'
            f'</svg>'
        )
    max_abs = max(float(np.max(np.abs(wulff_pts))), 1.0) * 1.2
    margin = 26.0
    scale = (size - 2 * margin) / (2 * max_abs)

    def to_px(wx: float, wy: float) -> tuple[float, float]:
        return margin + (wx + max_abs) * scale, size - margin - (wy + max_abs) * scale

    ax_x, ax_y = to_px(0.0, 0.0)
    pts_str = _pts_to_svg_poly(wulff_pts, to_px)
    return (
        f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="0" y="0" width="{size}" height="{size}" rx="12" fill="rgba(15,23,42,0.18)"/>'
        f'<line x1="{ax_x:.1f}" y1="{margin}" x2="{ax_x:.1f}" y2="{size-margin}" stroke="#94a3b8" stroke-opacity="0.45"/>'
        f'<line x1="{margin}" y1="{ax_y:.1f}" x2="{size-margin}" y2="{ax_y:.1f}" stroke="#94a3b8" stroke-opacity="0.45"/>'
        f'<polygon points="{pts_str}" fill="#6366f1" fill-opacity="0.24" stroke="#818cf8" stroke-width="2.6"/>'
        f'</svg>'
    )


def _vertices_to_text(verts: list[list[float]]) -> str:
    return "\n".join(f"{p[0]:g}, {p[1]:g}" for p in verts)


def _text_to_vertices(text: str) -> list[list[float]]:
    out: list[list[float]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.replace(";", ",").split(",") if p.strip()]
        if len(parts) >= 2:
            out.append([float(parts[0]), float(parts[1])])
    return out


@ui.page("/")
def main_page() -> None:
    presets_builtin = builtin_presets()
    state: dict[str, Any] = {
        "cfg": RunConfig.from_dict(presets_builtin[0].to_dict()),
        "custom_presets": load_custom_presets(PRESETS_FILE),
        "active_run": None,
        "running": False,
        "cancel_event": None,
        "svg_meta": {},
        "nonce": 0,
    }

    dark_mode = ui.dark_mode(value=True)

    def apply_theme(theme_name: str) -> None:
        th = THEMES[theme_name]
        if th["dark"]:
            dark_mode.enable()
        else:
            dark_mode.disable()
        ui.colors(
            primary=th["primary"],
            secondary=th["secondary"],
            accent=th["accent"],
            positive=th["positive"],
            warning=th["warning"],
            negative=th["negative"],
        )

    apply_theme("Midnight Indigo (Oscuro)")

    def all_presets() -> dict[str, RunConfig]:
        out: dict[str, RunConfig] = {}
        for p in presets_builtin:
            out[p.name] = p
        for p in state["custom_presets"]:
            out[f"★ {p.name}"] = p
        return out

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    with ui.header().classes("items-center justify-between px-5 py-2 shadow-md"):
        with ui.row().classes("items-center gap-3"):
            ui.icon("hub", size="28px")
            with ui.column().classes("gap-0"):
                ui.label("IMCF Anisótropo Studio").classes("text-lg font-bold leading-tight")
                ui.label("FreeFEM++ v4.17 · Newton-Armijo + AdaptMesh").classes("text-xs opacity-75")

        with ui.row().classes("items-center gap-2 flex-wrap"):
            preset_select = ui.select(
                options=list(all_presets().keys()),
                value=presets_builtin[0].name,
                label="Preset",
            ).props("dense outlined options-dense").classes("w-72")

            save_preset_btn = ui.button("Guardar Preset", icon="bookmark_add").props("flat dense")
            export_json_btn = ui.button("Exportar JSON", icon="download").props("flat dense")
            import_json_btn = ui.button("Importar JSON", icon="upload").props("flat dense")

            theme_select = ui.select(
                options=list(THEMES.keys()),
                value="Midnight Indigo (Oscuro)",
                label="Tema",
                on_change=lambda e: apply_theme(e.value),
            ).props("dense outlined options-dense").classes("w-48")

            run_btn = ui.button("Ejecutar FreeFEM++", icon="play_arrow", color="positive").props("unelevated")
            cancel_btn = ui.button("Cancelar", icon="stop", color="negative").props("flat dense")
            cancel_btn.disable()

    # Check FreeFEM availability badge in footer/header info
    try:
        ff_path = str(find_freefem())
        ff_ok = True
    except FileNotFoundError as exc:
        ff_path = str(exc)
        ff_ok = False

    # ------------------------------------------------------------------
    # Main Split Layout
    # ------------------------------------------------------------------
    with ui.row().classes("w-full no-wrap gap-4 p-4 items-start").style("min-height: calc(100vh - 76px);"):
        # ================= LEFT SIDEBAR (CONTROLS) =================
        with ui.card().classes("w-[430px] shrink-0 p-3 shadow-lg"):
            ui.input(
                label="Nombre de la ejecución",
                value=state["cfg"].name,
                on_change=lambda e: setattr(state["cfg"], "name", e.value or "Simulacion"),
            ).props("dense outlined").classes("w-full mb-2")

            with ui.tabs().classes("w-full text-xs") as cfg_tabs:
                tab_geom = ui.tab("Geometría", icon="category")
                tab_aniso = ui.tab("Anisotropía", icon="hexagon")
                tab_solver = ui.tab("Solver", icon="tune")
                tab_plot = ui.tab("Gráficas", icon="palette")

            # Keep references to UI controls for preset loading
            ui_refs: dict[str, Any] = {}

            def build_shape_controls(prefix: str, title: str, shape: ShapeConfig) -> None:
                ui.label(title).classes("text-sm font-semibold mt-1")
                kind_sel = ui.select(
                    options=SHAPE_LABELS,
                    value=shape.kind,
                    label="Tipo de figura",
                ).props("dense outlined").classes("w-full")

                with ui.row().classes("w-full gap-2"):
                    cx_in = ui.number("cx", value=shape.cx, step=0.1, format="%.3f").props("dense outlined").classes("flex-1")
                    cy_in = ui.number("cy", value=shape.cy, step=0.1, format="%.3f").props("dense outlined").classes("flex-1")

                r_in = ui.number("Radio (r)", value=shape.r, min=0.05, step=0.1, format="%.3f").props("dense outlined").classes("w-full")

                with ui.row().classes("w-full gap-2") as ell_row:
                    rx_in = ui.number("Semieje rx", value=shape.rx, min=0.05, step=0.1, format="%.3f").props("dense outlined").classes("flex-1")
                    ry_in = ui.number("Semieje ry", value=shape.ry, min=0.05, step=0.1, format="%.3f").props("dense outlined").classes("flex-1")

                with ui.row().classes("w-full gap-2") as rect_row:
                    w_in = ui.number("Ancho", value=shape.width, min=0.1, step=0.2, format="%.3f").props("dense outlined").classes("flex-1")
                    h_in = ui.number("Alto", value=shape.height, min=0.1, step=0.2, format="%.3f").props("dense outlined").classes("flex-1")

                with ui.row().classes("w-full gap-2") as poly_row:
                    ns_in = ui.number("Lados N", value=shape.n_sides, min=3, max=24, step=1, format="%d").props("dense outlined").classes("flex-1")
                    qs_in = ui.number("Suavizado q", value=shape.q_smooth, min=2.0, max=80.0, step=1.0, format="%.1f").props("dense outlined").classes("flex-1")

                th_in = ui.number("Rotación θ (°)", value=shape.theta_deg, step=5.0, format="%.1f").props("dense outlined").classes("w-full")

                with ui.column().classes("w-full gap-1") as param_col:
                    xe_in = ui.input("x(t) [t ∈ 0..2π]", value=shape.x_expr).props("dense outlined").classes("w-full")
                    ye_in = ui.input("y(t) [t ∈ 0..2π]", value=shape.y_expr).props("dense outlined").classes("w-full")

                verts_in = ui.textarea(
                    "Vértices (x, y por línea)",
                    value=_vertices_to_text(shape.vertices),
                ).props("dense outlined rows=4").classes("w-full font-mono text-xs")

                def sync_visibility() -> None:
                    k = kind_sel.value
                    r_in.set_visibility(k in {"disk", "polygon", "smooth_polygon"})
                    ell_row.set_visibility(k == "ellipse")
                    rect_row.set_visibility(k == "rectangle")
                    poly_row.set_visibility(k in {"polygon", "smooth_polygon"})
                    qs_in.set_visibility(k == "smooth_polygon")
                    th_in.set_visibility(k in {"ellipse", "rectangle", "polygon", "smooth_polygon"})
                    param_col.set_visibility(k == "parametric")
                    verts_in.set_visibility(k == "vertices")

                def on_any_change(_=None) -> None:
                    sh: ShapeConfig = getattr(state["cfg"], prefix)
                    sh.kind = str(kind_sel.value)
                    sh.cx = float(cx_in.value or 0.0)
                    sh.cy = float(cy_in.value or 0.0)
                    sh.r = float(r_in.value or 0.5)
                    sh.rx = float(rx_in.value or 0.5)
                    sh.ry = float(ry_in.value or 0.4)
                    sh.width = float(w_in.value or 1.0)
                    sh.height = float(h_in.value or 1.0)
                    sh.n_sides = max(3, int(ns_in.value or 6))
                    sh.q_smooth = max(1.0, float(qs_in.value or 10.0))
                    sh.theta_deg = float(th_in.value or 0.0)
                    sh.x_expr = str(xe_in.value or "cos(t)")
                    sh.y_expr = str(ye_in.value or "sin(t)")
                    try:
                        parsed_v = _text_to_vertices(str(verts_in.value or ""))
                        if len(parsed_v) >= 3:
                            sh.vertices = parsed_v
                    except ValueError:
                        pass
                    sync_visibility()
                    refresh_previews()

                for ctrl in (kind_sel, cx_in, cy_in, r_in, rx_in, ry_in, w_in, h_in, ns_in, qs_in, th_in, xe_in, ye_in, verts_in):
                    ctrl.on_value_change(on_any_change)

                sync_visibility()
                ui_refs[prefix] = {
                    "kind": kind_sel,
                    "cx": cx_in,
                    "cy": cy_in,
                    "r": r_in,
                    "rx": rx_in,
                    "ry": ry_in,
                    "width": w_in,
                    "height": h_in,
                    "n_sides": ns_in,
                    "q_smooth": qs_in,
                    "theta_deg": th_in,
                    "x_expr": xe_in,
                    "y_expr": ye_in,
                    "vertices": verts_in,
                    "sync": sync_visibility,
                }

            with ui.tab_panels(cfg_tabs, value=tab_geom).classes("w-full"):
                with ui.tab_panel(tab_geom).classes("p-1 gap-2"):
                    build_shape_controls("omega", "Dominio exterior Ω (obstáculo)", state["cfg"].omega)
                    ui.separator().classes("my-2")
                    build_shape_controls("e0", "Conjunto inicial interior E₀", state["cfg"].e0)

                with ui.tab_panel(tab_aniso).classes("p-1 gap-2"):
                    an: AnisoConfig = state["cfg"].aniso
                    an_kind = ui.select(options=ANISO_LABELS, value=an.kind, label="Tipo de anisotropía Φ").props("dense outlined").classes("w-full")

                    with ui.row().classes("w-full gap-2") as an_ell_row:
                        an_a = ui.number("Semieje a", value=an.a, min=0.05, step=0.1, format="%.3f").props("dense outlined").classes("flex-1")
                        an_b = ui.number("Semieje b", value=an.b, min=0.05, step=0.1, format="%.3f").props("dense outlined").classes("flex-1")

                    with ui.row().classes("w-full gap-2") as an_crys_row:
                        an_ns = ui.number("Caras (par ≥ 4)", value=an.n_sides, min=4, max=20, step=2, format="%d").props("dense outlined").classes("flex-1")
                        an_q = ui.number("Exponente q (par)", value=an.q, min=2, max=24, step=2, format="%d").props("dense outlined").classes("flex-1")
                        an_sig = ui.number("Regularización σ", value=an.sigma, min=1e-4, step=0.01, format="%.4f").props("dense outlined").classes("flex-1")

                    an_th = ui.number("Rotación θ (°)", value=an.theta_deg, step=5.0, format="%.1f").props("dense outlined").classes("w-full")
                    an_expr = ui.textarea(
                        "Expresión Φ(g1, g2) (sintaxis Python/SymPy)",
                        value=an.expr,
                    ).props("dense outlined rows=3").classes("w-full font-mono text-xs")
                    an_status = ui.label("").classes("text-xs whitespace-pre-wrap")

                    def sync_aniso_vis() -> None:
                        k = an_kind.value
                        an_ell_row.set_visibility(k == "elliptic")
                        an_crys_row.set_visibility(k == "crystal_smooth")
                        an_th.set_visibility(k in {"elliptic", "crystal_smooth"})
                        an_expr.set_visibility(k == "symbolic")

                    def on_aniso_change(_=None) -> None:
                        a_cfg = state["cfg"].aniso
                        a_cfg.kind = str(an_kind.value)
                        a_cfg.a = float(an_a.value or 1.0)
                        a_cfg.b = float(an_b.value or 1.0)
                        a_cfg.n_sides = max(4, int(an_ns.value or 6))
                        a_cfg.q = max(2, int(an_q.value or 8))
                        a_cfg.sigma = float(an_sig.value or 0.05)
                        a_cfg.theta_deg = float(an_th.value or 0.0)
                        a_cfg.expr = str(an_expr.value or "sqrt(g1**2 + g2**2)")
                        sync_aniso_vis()
                        refresh_previews()

                    for ctrl in (an_kind, an_a, an_b, an_ns, an_q, an_sig, an_th, an_expr):
                        ctrl.on_value_change(on_aniso_change)

                    sync_aniso_vis()
                    ui_refs["aniso"] = {
                        "kind": an_kind,
                        "a": an_a,
                        "b": an_b,
                        "n_sides": an_ns,
                        "q": an_q,
                        "sigma": an_sig,
                        "theta_deg": an_th,
                        "expr": an_expr,
                        "status": an_status,
                        "sync": sync_aniso_vis,
                    }

                with ui.tab_panel(tab_solver).classes("p-1 gap-2"):
                    sv: SolverConfig = state["cfg"].solver
                    p_str_in = ui.input(
                        "Lista de continuación pList",
                        value=", ".join(str(x) for x in sv.p_list),
                    ).props("dense outlined").classes("w-full")

                    with ui.row().classes("w-full gap-2"):
                        eps_in = ui.number("Regularización ε", value=sv.eps, format="%.2e").props("dense outlined").classes("flex-1")
                        tol_in = ui.number("Tolerancia tol", value=sv.tol, format="%.2e").props("dense outlined").classes("flex-1")

                    with ui.row().classes("w-full gap-2"):
                        max_it_in = ui.number("Max iter Newton", value=sv.max_iter, min=5, max=200, step=5, format="%d").props("dense outlined").classes("flex-1")
                        nbnd_in = ui.number("Nodos ∂Ω", value=sv.nbnd, min=24, max=600, step=10, format="%d").props("dense outlined").classes("flex-1")
                        ninn_in = ui.number("Nodos ∂E₀", value=sv.n_inner, min=24, max=400, step=10, format="%d").props("dense outlined").classes("flex-1")

                    ui.separator().classes("my-1")
                    ui.label("Adaptación anisótropa (adaptmesh)").classes("text-xs font-semibold")

                    with ui.row().classes("w-full gap-2"):
                        ad_pass_in = ui.number("Pasadas adaptmesh (0–3)", value=sv.adapt_passes, min=0, max=3, step=1, format="%d").props("dense outlined").classes("flex-1")
                        ad_err_in = ui.number("Error objetivo", value=sv.adapt_err, min=0.0005, step=0.002, format="%.4f").props("dense outlined").classes("flex-1")

                    with ui.row().classes("w-full gap-2"):
                        ad_hmin_in = ui.number("h_min", value=sv.adapt_hmin, min=0.0005, step=0.001, format="%.4f").props("dense outlined").classes("flex-1")
                        ad_hmax_in = ui.number("h_max", value=sv.adapt_hmax, min=0.01, step=0.02, format="%.3f").props("dense outlined").classes("flex-1")
                        ad_nbvx_in = ui.number("Max vértices", value=sv.adapt_nbvx, min=2000, max=200000, step=5000, format="%d").props("dense outlined").classes("flex-1")

                    def on_solver_change(_=None) -> None:
                        s_cfg = state["cfg"].solver
                        try:
                            plist = [float(x.strip()) for x in str(p_str_in.value or "").split(",") if x.strip()]
                            plist = [p for p in plist if p > 1.0]
                            if plist:
                                s_cfg.p_list = plist
                        except ValueError:
                            pass
                        s_cfg.eps = float(eps_in.value or 5e-10)
                        s_cfg.tol = float(tol_in.value or 1e-11)
                        s_cfg.max_iter = max(5, int(max_it_in.value or 40))
                        s_cfg.nbnd = max(24, int(nbnd_in.value or 120))
                        s_cfg.n_inner = max(24, int(ninn_in.value or 80))
                        s_cfg.adapt_passes = max(0, min(3, int(ad_pass_in.value or 0)))
                        s_cfg.adapt_err = max(1e-4, float(ad_err_in.value or 0.008))
                        s_cfg.adapt_hmin = max(1e-4, float(ad_hmin_in.value or 0.003))
                        s_cfg.adapt_hmax = max(0.01, float(ad_hmax_in.value or 0.10))
                        s_cfg.adapt_nbvx = max(1000, int(ad_nbvx_in.value or 25000))

                    for ctrl in (p_str_in, eps_in, tol_in, max_it_in, nbnd_in, ninn_in, ad_pass_in, ad_err_in, ad_hmin_in, ad_hmax_in, ad_nbvx_in):
                        ctrl.on_value_change(on_solver_change)

                    ui_refs["solver"] = {
                        "p_list": p_str_in,
                        "eps": eps_in,
                        "tol": tol_in,
                        "max_iter": max_it_in,
                        "nbnd": nbnd_in,
                        "n_inner": ninn_in,
                        "adapt_passes": ad_pass_in,
                        "adapt_err": ad_err_in,
                        "adapt_hmin": ad_hmin_in,
                        "adapt_hmax": ad_hmax_in,
                        "adapt_nbvx": ad_nbvx_in,
                    }

                with ui.tab_panel(tab_plot).classes("p-1 gap-2"):
                    pl: PlotConfig = state["cfg"].plot
                    cmap_in = ui.select(
                        options=["turbo", "viridis", "plasma", "inferno", "magma", "coolwarm", "RdYlBu_r"],
                        value=pl.colormap,
                        label="Paleta de colores",
                    ).props("dense outlined").classes("w-full")
                    auto_lvl_sw = ui.switch("Niveles automáticos", value=pl.auto_levels)
                    with ui.row().classes("w-full gap-2") as lvl_row:
                        tmin_in = ui.number("u mín", value=pl.t_min, step=0.05, format="%.2f").props("dense outlined").classes("flex-1")
                        tmax_in = ui.number("u máx", value=pl.t_max, step=0.1, format="%.2f").props("dense outlined").classes("flex-1")
                    nc_in = ui.number("Nº curvas de nivel", value=pl.n_contours, min=4, max=50, step=1, format="%d").props("dense outlined").classes("w-full")
                    slice_ang_in = ui.number("Ángulo corte 1D (°)", value=pl.slice_angle_deg, step=15.0, format="%.1f").props("dense outlined").classes("w-full")
                    with ui.row().classes("w-full gap-4"):
                        svg_sw = ui.switch("Exportar SVG", value=pl.export_svg)
                        pdf_sw = ui.switch("Exportar PDF", value=pl.export_pdf)
                    replot_btn = ui.button("Actualizar gráficas desde CSV", icon="refresh").props("outline").classes("w-full mt-2")

                    def sync_plot_vis() -> None:
                        lvl_row.set_visibility(not bool(auto_lvl_sw.value))

                    def on_plot_change(_=None) -> None:
                        pc = state["cfg"].plot
                        pc.colormap = str(cmap_in.value or "turbo")
                        pc.auto_levels = bool(auto_lvl_sw.value)
                        pc.t_min = float(tmin_in.value or 0.1)
                        pc.t_max = float(tmax_in.value or 2.2)
                        pc.n_contours = max(4, int(nc_in.value or 16))
                        pc.slice_angle_deg = float(slice_ang_in.value or 0.0)
                        pc.export_svg = bool(svg_sw.value)
                        pc.export_pdf = bool(pdf_sw.value)
                        sync_plot_vis()

                    for ctrl in (cmap_in, auto_lvl_sw, tmin_in, tmax_in, nc_in, slice_ang_in, svg_sw, pdf_sw):
                        ctrl.on_value_change(on_plot_change)

                    sync_plot_vis()
                    ui_refs["plot"] = {
                        "colormap": cmap_in,
                        "auto_levels": auto_lvl_sw,
                        "t_min": tmin_in,
                        "t_max": tmax_in,
                        "n_contours": nc_in,
                        "slice_angle_deg": slice_ang_in,
                        "export_svg": svg_sw,
                        "export_pdf": pdf_sw,
                        "sync": sync_plot_vis,
                    }

        # ================= RIGHT WORKSPACE (6 TABS) =================
        with ui.card().classes("flex-1 min-w-0 p-3 shadow-lg"):
            with ui.row().classes("w-full items-center justify-between mb-1"):
                ff_badge = ui.badge(
                    f"FreeFEM++ listo" if ff_ok else "FreeFEM++ no detectado",
                    color="positive" if ff_ok else "negative",
                )
                geom_badge = ui.label("").classes("text-xs font-medium")

            with ui.tabs().classes("w-full") as main_tabs:
                t_prev = ui.tab("Previsualización", icon="visibility")
                t_sol = ui.tab("Solución (u_p)", icon="layers")
                t_mesh = ui.tab("Mallas", icon="grid_on")
                t_slice = ui.tab("Corte 1D", icon="show_chart")
                t_log = ui.tab("Consola y Diagnósticos", icon="terminal")
                t_hist = ui.tab("Historial y Comparador", icon="history")

            with ui.tab_panels(main_tabs, value=t_prev).classes("w-full"):
                # --- TAB 1: PREVISUALIZACION ---
                with ui.tab_panel(t_prev).classes("p-2"):
                    with ui.row().classes("w-full gap-6 items-start flex-wrap"):
                        with ui.column().classes("items-center"):
                            ui.label("Dominio Ω (azul) y Obstáculo inicial E₀ (negro/rojo)").classes("text-sm font-semibold")
                            ui.label("Haz clic en el lienzo para mover el centro (cx, cy) de E₀").classes("text-xs opacity-70 mb-1")
                            domain_img = ui.interactive_image(
                                on_mouse=lambda e: on_domain_click(e),
                                events=["click"],
                            ).classes("rounded-xl border border-slate-600/30 cursor-crosshair")
                        with ui.column().classes("items-center"):
                            ui.label("Forma de Wulff 𝒲_Φ (dual Cahn–Hoffman)").classes("text-sm font-semibold mb-5")
                            wulff_html = ui.html("")

                # --- TAB 2: SOLUCION ---
                with ui.tab_panel(t_sol).classes("p-2 gap-3"):
                    sol_status = ui.label("Ejecuta una simulación o selecciona una del historial.").classes("text-sm opacity-75")
                    sol_img = ui.image("").classes("max-w-[700px] rounded-lg border border-slate-600/20")
                    sol_img.set_visibility(False)
                    with ui.row().classes("gap-2 flex-wrap") as dl_row:
                        dl_csv_n = ui.button("CSV Nodos", icon="table_view").props("outline dense")
                        dl_csv_t = ui.button("CSV Triángulos", icon="grid_4x4").props("outline dense")
                        dl_vtk = ui.button("VTK (.vtu ParaView)", icon="view_in_ar").props("outline dense")
                        dl_edp = ui.button("Script .edp", icon="code").props("outline dense")
                        dl_cfg = ui.button("Config .json", icon="data_object").props("outline dense")
                        dl_png = ui.button("PNG", icon="image").props("outline dense")
                        dl_svg = ui.button("SVG", icon="polyline").props("outline dense")
                        dl_pdf = ui.button("PDF", icon="picture_as_pdf").props("outline dense")
                    dl_row.set_visibility(False)

                # --- TAB 3: MALLAS ---
                with ui.tab_panel(t_mesh).classes("p-2 gap-3"):
                    mesh_summary = ui.label("Sin resultados aún.").classes("text-sm font-medium")
                    mesh_img = ui.image("").classes("max-w-[920px] rounded-lg border border-slate-600/20")
                    mesh_img.set_visibility(False)

                # --- TAB 4: CORTE 1D ---
                with ui.tab_panel(t_slice).classes("p-2 gap-3"):
                    slice_summary = ui.label("Sin resultados aún.").classes("text-sm font-medium")
                    slice_img = ui.image("").classes("max-w-[760px] rounded-lg border border-slate-600/20")
                    slice_img.set_visibility(False)

                # --- TAB 5: CONSOLA Y DIAGNOSTICOS ---
                with ui.tab_panel(t_log).classes("p-2 gap-3"):
                    with ui.row().classes("w-full items-center gap-3"):
                        run_spinner = ui.spinner(size="sm")
                        run_spinner.set_visibility(False)
                        run_progress_lbl = ui.label("Listo para ejecutar.").classes("text-sm font-medium")
                    console_log = ui.log(max_lines=600).classes("w-full h-64 font-mono text-xs")
                    diag_table = ui.table(
                        columns=[
                            {"name": "phase", "label": "Fase", "field": "phase", "align": "left"},
                            {"name": "p", "label": "p", "field": "p"},
                            {"name": "iters", "label": "Iters", "field": "iters"},
                            {"name": "max_res", "label": "max |res|", "field": "max_res"},
                            {"name": "converged", "label": "Convergió", "field": "converged"},
                            {"name": "nt", "label": "Triángulos", "field": "nt"},
                        ],
                        rows=[],
                    ).props("dense flat bordered").classes("w-full")

                # --- TAB 6: HISTORIAL Y COMPARADOR ---
                with ui.tab_panel(t_hist).classes("p-2 gap-3"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Ejecuciones guardadas en imcf_studio/runs/").classes("text-sm font-semibold")
                        ui.button("Refrescar", icon="refresh", on_click=lambda: refresh_history()).props("flat dense")
                    hist_container = ui.column().classes("w-full gap-1 max-h-60 overflow-y-auto")

                    ui.separator().classes("my-2")
                    ui.label("Comparador lado a lado (Run A vs Run B)").classes("text-sm font-semibold")
                    with ui.row().classes("w-full gap-3 items-center"):
                        cmp_a_sel = ui.select(options={}, label="Run A").props("dense outlined").classes("flex-1")
                        cmp_b_sel = ui.select(options={}, label="Run B").props("dense outlined").classes("flex-1")
                        ui.button("Comparar", icon="compare", on_click=lambda: render_comparison()).props("outline dense")
                    cmp_container = ui.column().classes("w-full gap-2")

    # ------------------------------------------------------------------
    # Reactive logic & callbacks
    # ------------------------------------------------------------------
    def refresh_previews() -> None:
        ok, msg, _, om_pts, e0_pts = validate_geometry(state["cfg"].omega, state["cfg"].e0)
        geom_badge.set_text(msg)
        geom_badge.classes(
            replace="text-xs font-medium " + ("text-emerald-400" if ok else "text-rose-400")
        )
        svg_str, meta = _build_domain_svg(
            om_pts, e0_pts, state["cfg"].e0.cx, state["cfg"].e0.cy, ok
        )
        state["svg_meta"] = meta
        domain_img.set_content(svg_str)

        an_info = analyze_anisotropy(state["cfg"].aniso)
        wulff_html.set_content(_build_wulff_svg(an_info["wulff_pts"], an_info["valid"]))
        st_lbl: ui.label = ui_refs["aniso"]["status"]
        if not an_info["valid"]:
            st_lbl.set_text(f"Error: {an_info['error']}")
            st_lbl.classes(replace="text-xs whitespace-pre-wrap text-rose-400")
        else:
            lines = [f"Válida · λ_min(D²F) ≈ {an_info['lam_min']:.3e}"]
            lines.extend(f"⚠ {w}" for w in an_info.get("warnings", []))
            st_lbl.set_text("\n".join(lines))
            st_lbl.classes(
                replace="text-xs whitespace-pre-wrap "
                + ("text-amber-400" if an_info.get("warnings") else "text-emerald-400")
            )

    def on_domain_click(e) -> None:
        meta = state.get("svg_meta")
        if not meta:
            return
        wx = meta["x_min"] + (float(e.image_x) - meta["margin"]) / meta["scale"]
        wy = meta["y_min"] + (meta["size"] - meta["margin"] - float(e.image_y)) / meta["scale"]
        wx = round(wx, 3)
        wy = round(wy, 3)
        state["cfg"].e0.cx = wx
        state["cfg"].e0.cy = wy
        ui_refs["e0"]["cx"].set_value(wx)
        ui_refs["e0"]["cy"].set_value(wy)
        refresh_previews()

    def load_config_into_ui(cfg: RunConfig) -> None:
        state["cfg"] = RunConfig.from_dict(cfg.to_dict())
        c = state["cfg"]
        for prefix in ("omega", "e0"):
            sh: ShapeConfig = getattr(c, prefix)
            r = ui_refs[prefix]
            r["kind"].value = sh.kind
            r["cx"].value = sh.cx
            r["cy"].value = sh.cy
            r["r"].value = sh.r
            r["rx"].value = sh.rx
            r["ry"].value = sh.ry
            r["width"].value = sh.width
            r["height"].value = sh.height
            r["n_sides"].value = sh.n_sides
            r["q_smooth"].value = sh.q_smooth
            r["theta_deg"].value = sh.theta_deg
            r["x_expr"].value = sh.x_expr
            r["y_expr"].value = sh.y_expr
            r["vertices"].value = _vertices_to_text(sh.vertices)
            r["sync"]()

        ra = ui_refs["aniso"]
        ra["kind"].value = c.aniso.kind
        ra["a"].value = c.aniso.a
        ra["b"].value = c.aniso.b
        ra["n_sides"].value = c.aniso.n_sides
        ra["q"].value = c.aniso.q
        ra["sigma"].value = c.aniso.sigma
        ra["theta_deg"].value = c.aniso.theta_deg
        ra["expr"].value = c.aniso.expr
        ra["sync"]()

        rs = ui_refs["solver"]
        rs["p_list"].value = ", ".join(str(x) for x in c.solver.p_list)
        rs["eps"].value = c.solver.eps
        rs["tol"].value = c.solver.tol
        rs["max_iter"].value = c.solver.max_iter
        rs["nbnd"].value = c.solver.nbnd
        rs["n_inner"].value = c.solver.n_inner
        rs["adapt_passes"].value = c.solver.adapt_passes
        rs["adapt_err"].value = c.solver.adapt_err
        rs["adapt_hmin"].value = c.solver.adapt_hmin
        rs["adapt_hmax"].value = c.solver.adapt_hmax
        rs["adapt_nbvx"].value = c.solver.adapt_nbvx

        rp = ui_refs["plot"]
        rp["colormap"].value = c.plot.colormap
        rp["auto_levels"].value = c.plot.auto_levels
        rp["t_min"].value = c.plot.t_min
        rp["t_max"].value = c.plot.t_max
        rp["n_contours"].value = c.plot.n_contours
        rp["slice_angle_deg"].value = c.plot.slice_angle_deg
        rp["export_svg"].value = c.plot.export_svg
        rp["export_pdf"].value = c.plot.export_pdf
        rp["sync"]()

        refresh_previews()

    def on_preset_change(e) -> None:
        pmap = all_presets()
        if e.value in pmap:
            load_config_into_ui(pmap[e.value])

    preset_select.on_value_change(on_preset_change)

    def display_run(meta: dict[str, Any]) -> None:
        state["active_run"] = meta
        state["nonce"] += 1
        v = state["nonce"]
        rid = meta["run_id"]
        rdir = Path(meta["run_dir"])

        sol_status.set_text(
            f"Ejecución: {meta['name']}  |  p_final = {meta['p_final']}  |  Tiempo = {meta['elapsed_s']:.2f} s"
        )
        sol_img.set_source(f"/runs/{rid}/solution_contours.png?v={v}")
        sol_img.set_visibility(True)
        dl_row.set_visibility(True)

        # Wire downloads cleanly via onclick
        dl_csv_n.on("click", lambda: ui.download(str(rdir / "solution_nodes.csv")))
        dl_csv_t.on("click", lambda: ui.download(str(rdir / "solution_tris.csv")))
        dl_vtk.on("click", lambda: ui.download(str(rdir / "solution.vtu")))
        dl_edp.on("click", lambda: ui.download(str(rdir / "solver.edp")))
        dl_cfg.on("click", lambda: ui.download(str(rdir / "config.json")))
        dl_png.on("click", lambda: ui.download(str(rdir / "solution_contours.png")))
        dl_svg.set_visibility((rdir / "solution_contours.svg").exists())
        dl_pdf.set_visibility((rdir / "solution_contours.pdf").exists())
        if (rdir / "solution_contours.svg").exists():
            dl_svg.on("click", lambda: ui.download(str(rdir / "solution_contours.svg")))
        if (rdir / "solution_contours.pdf").exists():
            dl_pdf.on("click", lambda: ui.download(str(rdir / "solution_contours.pdf")))

        m0 = meta.get("meshes", {}).get("initial", {})
        mf = meta.get("meshes", {}).get("final", {})
        mesh_summary.set_text(
            f"Inicial: nv={m0.get('nv', '?')}, nt={m0.get('nt', '?')}   →   Final: nv={mf.get('nv', '?')}, nt={mf.get('nt', '?')}"
        )
        mesh_img.set_source(f"/runs/{rid}/meshes.png?v={v}")
        mesh_img.set_visibility(True)

        errs = meta.get("errors", {})
        if errs:
            err_parts = [f"{k}: {val:.6f}" for k, val in errs.items()]
            slice_summary.set_text("Error exacto radial (" + " | ".join(err_parts) + ")")
        else:
            slice_summary.set_text(f"Perfil 1D a {meta['config']['plot']['slice_angle_deg']:.1f}°")
        slice_img.set_source(f"/runs/{rid}/slice_1d.png?v={v}")
        slice_img.set_visibility(True)

        rows = []
        for d in meta.get("diagnostics", []):
            rows.append(
                {
                    "phase": d["phase"],
                    "p": f"{d['p']:.4g}",
                    "iters": d["iters"],
                    "max_res": f"{d['max_res']:.2e}",
                    "converged": "Sí" if d["converged"] else "No",
                    "nt": d["nt"],
                }
            )
        diag_table.rows = rows
        diag_table.update()

    async def on_run_click() -> None:
        if state["running"]:
            return
        state["running"] = True
        cancel_ev = asyncio.Event()
        state["cancel_event"] = cancel_ev
        run_btn.disable()
        cancel_btn.enable()
        run_spinner.set_visibility(True)
        run_progress_lbl.set_text("Ejecutando FreeFEM++...")
        console_log.clear()
        main_tabs.set_value(t_log)

        def log_cb(line: str) -> None:
            console_log.push(line)

        try:
            meta = await run_simulation(state["cfg"], RUNS_ROOT, on_log=log_cb, cancel_event=cancel_ev)
            display_run(meta)
            refresh_history()
            run_progress_lbl.set_text(f"Completado en {meta['elapsed_s']:.2f} s.")
            main_tabs.set_value(t_sol)
            ui.notify("Simulación completada con éxito.", type="positive")
        except Exception as exc:
            run_progress_lbl.set_text(f"Error: {exc}")
            console_log.push(f"[ERROR] {exc}")
            ui.notify(str(exc), type="negative")
        finally:
            state["running"] = False
            state["cancel_event"] = None
            run_btn.enable()
            cancel_btn.disable()
            run_spinner.set_visibility(False)

    def on_cancel_click() -> None:
        ev = state.get("cancel_event")
        if ev is not None:
            ev.set()

    run_btn.on("click", on_run_click)
    cancel_btn.on("click", on_cancel_click)

    async def on_replot_click() -> None:
        meta = state.get("active_run")
        if not meta:
            ui.notify("Primero ejecuta o carga una simulación.", type="warning")
            return
        rdir = Path(meta["run_dir"])
        if not (rdir / "solution_nodes.csv").exists():
            ui.notify("Faltan archivos CSV en esta ejecución.", type="negative")
            return
        await asyncio.to_thread(rerender_plots, rdir, state["cfg"], float(meta["p_final"]))
        meta["config"]["plot"] = state["cfg"].plot.to_dict()
        display_run(meta)
        ui.notify("Gráficas actualizadas desde CSV.", type="positive")

    replot_btn.on("click", on_replot_click)

    # Save preset dialog
    with ui.dialog() as save_dlg, ui.card().classes("w-96 p-4"):
        ui.label("Guardar configuración como Preset").classes("text-base font-bold mb-2")
        p_name_in = ui.input("Nombre del preset", value=state["cfg"].name).props("dense outlined").classes("w-full")

        def do_save_preset() -> None:
            pname = (p_name_in.value or "").strip()
            if not pname:
                ui.notify("Escribe un nombre válido.", type="warning")
                return
            cfg_copy = RunConfig.from_dict(state["cfg"].to_dict())
            cfg_copy.name = pname
            state["custom_presets"] = save_custom_preset(PRESETS_FILE, cfg_copy)
            preset_select.options = list(all_presets().keys())
            preset_select.value = f"★ {pname}"
            preset_select.update()
            save_dlg.close()
            ui.notify(f"Preset '{pname}' guardado.", type="positive")

        with ui.row().classes("w-full justify-end gap-2 mt-3"):
            ui.button("Cancelar", on_click=save_dlg.close).props("flat")
            ui.button("Guardar", on_click=do_save_preset, color="primary")

    save_preset_btn.on("click", lambda: (p_name_in.set_value(state["cfg"].name), save_dlg.open()))

    # Export / Import JSON config
    def do_export_json() -> None:
        payload = json.dumps(state["cfg"].to_dict(), indent=2, ensure_ascii=False).encode("utf-8")
        ui.download(payload, filename="imcf_config.json")

    export_json_btn.on("click", do_export_json)

    with ui.dialog() as imp_dlg, ui.card().classes("w-96 p-4"):
        ui.label("Importar configuración JSON").classes("text-base font-bold mb-2")

        async def handle_upload(e) -> None:
            raw = await e.file.read()
            data = json.loads(raw.decode("utf-8"))
            load_config_into_ui(RunConfig.from_dict(data))
            imp_dlg.close()
            ui.notify("Configuración importada.", type="positive")

        ui.upload(on_upload=handle_upload, auto_upload=True).props("accept=.json")
        ui.button("Cerrar", on_click=imp_dlg.close).props("flat").classes("mt-2")

    import_json_btn.on("click", imp_dlg.open)

    # History & Comparator
    def refresh_history() -> None:
        runs = list_runs(RUNS_ROOT)
        hist_container.clear()
        opts = {}
        with hist_container:
            if not runs:
                ui.label("Todavía no hay ejecuciones guardadas.").classes("text-xs opacity-70")
            for m in runs:
                rid = m["run_id"]
                opts[rid] = f"{m['name']} ({m['timestamp']}, {m['elapsed_s']:.1f}s)"
                with ui.row().classes("w-full items-center justify-between px-2 py-1 rounded border border-slate-600/20"):
                    with ui.column().classes("gap-0"):
                        ui.label(m["name"]).classes("text-xs font-semibold")
                        mf = m.get("meshes", {}).get("final", {})
                        ui.label(
                            f"{m['timestamp']} · p={m['p_final']} · nt={mf.get('nt', '?')} · {m['elapsed_s']:.2f}s"
                        ).classes("text-[11px] opacity-70")
                    with ui.row().classes("gap-1"):
                        ui.button("Cargar config", on_click=lambda _, cfg_d=m["config"]: load_config_into_ui(RunConfig.from_dict(cfg_d))).props("flat dense size=sm")
                        ui.button("Ver", on_click=lambda _, mm=m: (display_run(mm), main_tabs.set_value(t_sol))).props("outline dense size=sm")

        cmp_a_sel.options = opts
        cmp_b_sel.options = opts
        keys = list(opts.keys())
        if keys:
            if cmp_a_sel.value not in opts:
                cmp_a_sel.value = keys[0]
            if cmp_b_sel.value not in opts:
                cmp_b_sel.value = keys[1] if len(keys) > 1 else keys[0]
        cmp_a_sel.update()
        cmp_b_sel.update()

    def render_comparison() -> None:
        runs = {m["run_id"]: m for m in list_runs(RUNS_ROOT)}
        ma = runs.get(cmp_a_sel.value)
        mb = runs.get(cmp_b_sel.value)
        cmp_container.clear()
        if not ma or not mb:
            with cmp_container:
                ui.label("Selecciona dos ejecuciones válidas.").classes("text-xs text-amber-400")
            return
        nonce = int(time.time())
        with cmp_container:
            with ui.row().classes("w-full gap-4"):
                for tag, m in [("Run A", ma), ("Run B", mb)]:
                    with ui.column().classes("flex-1 items-center"):
                        ui.label(f"{tag}: {m['name']} ({m['elapsed_s']:.2f}s)").classes("text-xs font-bold")
                        ui.image(f"/runs/{m['run_id']}/solution_contours.png?v={nonce}").classes("w-full max-w-[440px] rounded")
                        ui.image(f"/runs/{m['run_id']}/meshes.png?v={nonce}").classes("w-full max-w-[440px] rounded")
            rows = []
            for label, m in [("Run A", ma), ("Run B", mb)]:
                m0 = m.get("meshes", {}).get("initial", {})
                mf = m.get("meshes", {}).get("final", {})
                last_d = m.get("diagnostics", [{}])[-1]
                rows.append(
                    {
                        "run": label,
                        "name": m["name"],
                        "p_final": m["p_final"],
                        "nt_init": m0.get("nt", "?"),
                        "nt_final": mf.get("nt", "?"),
                        "last_res": f"{last_d.get('max_res', float('nan')):.2e}" if "max_res" in last_d else "-",
                        "err_final": f"{m.get('errors', {}).get('final', float('nan')):.5f}" if "final" in m.get("errors", {}) else "-",
                        "time_s": f"{m['elapsed_s']:.2f}",
                    }
                )
            ui.table(
                columns=[
                    {"name": "run", "label": "", "field": "run"},
                    {"name": "name", "label": "Nombre", "field": "name"},
                    {"name": "p_final", "label": "p", "field": "p_final"},
                    {"name": "nt_init", "label": "nt inicial", "field": "nt_init"},
                    {"name": "nt_final", "label": "nt final", "field": "nt_final"},
                    {"name": "last_res", "label": "max|res|", "field": "last_res"},
                    {"name": "err_final", "label": "errMax", "field": "err_final"},
                    {"name": "time_s", "label": "Tiempo (s)", "field": "time_s"},
                ],
                rows=rows,
            ).props("dense flat bordered").classes("w-full")

    refresh_previews()
    refresh_history()


def main() -> None:
    parser = argparse.ArgumentParser(description="IMCF Anisotropo Studio (NiceGUI + FreeFEM++)")
    parser.add_argument("--native", action="store_true", help="Abrir en ventana nativa de escritorio")
    parser.add_argument("--port", type=int, default=8080, help="Puerto HTTP local")
    parser.add_argument("--no-browser", action="store_true", help="No abrir navegador automáticamente")
    args = parser.parse_args()

    ui.run(
        title="IMCF Anisótropo Studio",
        port=args.port,
        native=args.native,
        show=not args.no_browser and not args.native,
        reload=False,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
