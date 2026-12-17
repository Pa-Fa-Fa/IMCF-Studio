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
from core.geometry import sample_shape, shape_centroid, validate_geometry_multi
from core.models import AnisoConfig, PlotConfig, RunConfig, ShapeConfig, SolverConfig
from core.plotting import _load_mesh_csv, render_solution_plot
from core.presets import (
    builtin_presets,
    delete_custom_preset,
    list_runs,
    load_custom_presets_safe,
    save_custom_preset,
)
from core.runner import find_cpp_solver, find_freefem, rerender_plots, run_simulation
from core.sweep import run_convergence_sweep

STUDIO_DIR = Path(__file__).resolve().parent
RUNS_ROOT = STUDIO_DIR / "runs"
PRESETS_FILE = STUDIO_DIR / "presets.json"
CMP_CACHE_DIR = RUNS_ROOT / "_cmp_cache"
RUNS_ROOT.mkdir(parents=True, exist_ok=True)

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


def _num_val(ctrl: Any, default: float) -> float:
    return default if ctrl.value is None else float(ctrl.value)


def _int_val(ctrl: Any, default: int) -> int:
    return default if ctrl.value is None else int(ctrl.value)


def _pts_to_svg_poly(pts: np.ndarray, to_px) -> str:
    coords = [f"{to_px(float(x), float(y))[0]:.2f},{to_px(float(x), float(y))[1]:.2f}" for x, y in pts]
    return " ".join(coords)


def _build_domain_svg(
    omega_pts: np.ndarray,
    e0_pts_list: list[np.ndarray] | np.ndarray,
    e0_centers: list[tuple[float, float]] | float,
    e0_cy_legacy: float | bool = 0.0,
    valid: bool = True,
    active_idx: int = 0,
    size: int = 440,
) -> tuple[str, dict[str, float]]:
    """Build inner SVG markup (for ui.interactive_image) of E_0 component(s) inside Omega."""
    if isinstance(e0_pts_list, np.ndarray):
        comps_pts = [e0_pts_list] if len(e0_pts_list) > 0 else []
        centers = [(float(e0_centers), float(e0_cy_legacy))]
        is_valid = bool(valid)
        sel_idx = 0
    else:
        comps_pts = list(e0_pts_list)
        centers = list(e0_centers)  # type: ignore[arg-type]
        is_valid = bool(e0_cy_legacy)
        sel_idx = int(valid) if isinstance(valid, int) and not isinstance(valid, bool) else int(active_idx)

    parts_pts = [omega_pts] if len(omega_pts) > 0 else []
    parts_pts.extend(p for p in comps_pts if len(p) > 0)
    all_pts = np.vstack(parts_pts) if parts_pts else np.empty((0, 2))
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

    ax_x, ax_y = to_px(0.0, 0.0)
    axes_svg = ""
    if x_min <= 0 <= x_max:
        axes_svg += f'<line x1="{ax_x:.1f}" y1="{margin}" x2="{ax_x:.1f}" y2="{size-margin}" stroke="#94a3b8" stroke-opacity="0.45" stroke-width="1.2"/>'
    if y_min <= 0 <= y_max:
        axes_svg += f'<line x1="{margin}" y1="{ax_y:.1f}" x2="{size-margin}" y2="{ax_y:.1f}" stroke="#94a3b8" stroke-opacity="0.45" stroke-width="1.2"/>'

    om_poly = ""
    if len(omega_pts) > 2:
        pts_str = _pts_to_svg_poly(omega_pts, to_px)
        stroke = "#38bdf8" if is_valid else "#ef4444"
        om_poly = f'<polygon points="{pts_str}" fill="#38bdf8" fill-opacity="0.14" stroke="{stroke}" stroke-width="2.5"/>'

    e0_polys = []
    cross_svgs = []
    for idx, c_pts in enumerate(comps_pts):
        if len(c_pts) > 2:
            pts_str = _pts_to_svg_poly(c_pts, to_px)
            stroke_c = "#facc15" if (idx == sel_idx and len(comps_pts) > 1) else "#ef4444"
            e0_polys.append(
                f'<polygon points="{pts_str}" fill="#0f172a" fill-opacity="0.88" stroke="{stroke_c}" stroke-width="2.4"/>'
            )
        if idx < len(centers):
            cx_px, cy_px = to_px(centers[idx][0], centers[idx][1])
            col = "#facc15" if idx == sel_idx else "#94a3b8"
            cross_svgs.append(
                f'<circle cx="{cx_px:.1f}" cy="{cy_px:.1f}" r="4" fill="{col}"/>'
                f'<line x1="{cx_px-7:.1f}" y1="{cy_px:.1f}" x2="{cx_px+7:.1f}" y2="{cy_px:.1f}" stroke="{col}" stroke-width="1.5"/>'
                f'<line x1="{cx_px:.1f}" y1="{cy_px-7:.1f}" x2="{cx_px:.1f}" y2="{cy_px+7:.1f}" stroke="{col}" stroke-width="1.5"/>'
            )

    inner_svg = (
        f'<rect x="0" y="0" width="{size}" height="{size}" rx="12" fill="rgba(15,23,42,0.18)"/>'
        f'{"".join(grid_lines)}{axes_svg}{om_poly}{"".join(e0_polys)}{"".join(cross_svgs)}'
    )
    meta = {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max, "margin": margin, "size": float(size), "scale": scale}
    return inner_svg, meta


def _build_wulff_svg(wulff_pts: np.ndarray, valid: bool, size: int = 260) -> str:
    if not valid or len(wulff_pts) < 3:
        return (
            f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" xmlns="http://www.w3.org/2000/svg">'
            f'<rect x="0" y="0" width="{size}" height="{size}" rx="12" fill="rgba(239,68,68,0.12)"/>'
            f'<text x="{size/2}" y="{size/2}" fill="#ef4444" font-size="12" text-anchor="middle">Forma de Wulff inválida</text>'
            f'</svg>'
        )
    max_abs = max(float(np.max(np.abs(wulff_pts))), 1.0) * 1.2
    margin = 22.0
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
        f'<polygon points="{pts_str}" fill="#6366f1" fill-opacity="0.24" stroke="#818cf8" stroke-width="2.4"/>'
        f'</svg>'
    )


def _build_polar_phi_svg(phi_s1: np.ndarray, valid: bool, size: int = 260) -> str:
    if not valid or len(phi_s1) < 3:
        return (
            f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" xmlns="http://www.w3.org/2000/svg">'
            f'<rect x="0" y="0" width="{size}" height="{size}" rx="12" fill="rgba(239,68,68,0.12)"/>'
            f'<text x="{size/2}" y="{size/2}" fill="#ef4444" font-size="12" text-anchor="middle">Perfil Φ(θ) inválido</text>'
            f'</svg>'
        )
    th = np.linspace(0.0, 2.0 * np.pi, len(phi_s1), endpoint=False)
    pts = np.column_stack([phi_s1 * np.cos(th), phi_s1 * np.sin(th)])
    max_abs = max(float(np.max(np.abs(pts))), 1.0) * 1.2
    margin = 22.0
    scale = (size - 2 * margin) / (2 * max_abs)

    def to_px(wx: float, wy: float) -> tuple[float, float]:
        return margin + (wx + max_abs) * scale, size - margin - (wy + max_abs) * scale

    ax_x, ax_y = to_px(0.0, 0.0)
    unit_r = 1.0 * scale
    pts_str = _pts_to_svg_poly(pts, to_px)
    return (
        f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="0" y="0" width="{size}" height="{size}" rx="12" fill="rgba(15,23,42,0.18)"/>'
        f'<circle cx="{ax_x:.1f}" cy="{ax_y:.1f}" r="{unit_r:.1f}" fill="none" stroke="#94a3b8" stroke-dasharray="4 3" stroke-opacity="0.45"/>'
        f'<line x1="{ax_x:.1f}" y1="{margin}" x2="{ax_x:.1f}" y2="{size-margin}" stroke="#94a3b8" stroke-opacity="0.45"/>'
        f'<line x1="{margin}" y1="{ax_y:.1f}" x2="{size-margin}" y2="{ax_y:.1f}" stroke="#94a3b8" stroke-opacity="0.45"/>'
        f'<polygon points="{pts_str}" fill="#14b8a6" fill-opacity="0.22" stroke="#2dd4bf" stroke-width="2.4"/>'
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
        if len(parts) != 2:
            raise ValueError(f"Fila de vértice inválida: {line!r}")
        x, y = float(parts[0]), float(parts[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Coordenada no finita en vértices.")
        out.append([x, y])
    return out


def _describe_config_diffs(cfg_a: dict[str, Any], cfg_b: dict[str, Any]) -> str:
    diffs: list[str] = []
    if cfg_a.get("omega") != cfg_b.get("omega"):
        diffs.append(f"Ω ({cfg_a.get('omega', {}).get('kind')} vs {cfg_b.get('omega', {}).get('kind')})")
    if cfg_a.get("e0") != cfg_b.get("e0") or cfg_a.get("e0_extra") != cfg_b.get("e0_extra"):
        diffs.append(f"E₀ ({cfg_a.get('e0', {}).get('kind')} vs {cfg_b.get('e0', {}).get('kind')})")
    if cfg_a.get("aniso") != cfg_b.get("aniso"):
        diffs.append(f"Φ ({cfg_a.get('aniso', {}).get('kind')} vs {cfg_b.get('aniso', {}).get('kind')})")
    sv_a, sv_b = cfg_a.get("solver", {}), cfg_b.get("solver", {})
    sv_keys = [k for k in sv_a if sv_a.get(k) != sv_b.get(k)]
    if sv_keys:
        diffs.append("Solver: " + ", ".join(sv_keys))
    return " · ".join(diffs) if diffs else "Configuraciones idénticas (solo difiere nombre/gráfica)"


def _auto_run_name(cfg: RunConfig) -> str:
    n_e0 = len(cfg.all_e0())
    e0_lbl = f"{n_e0}×{SHAPE_LABELS.get(cfg.e0.kind, cfg.e0.kind)}" if n_e0 > 1 else SHAPE_LABELS.get(cfg.e0.kind, cfg.e0.kind)
    om_lbl = SHAPE_LABELS.get(cfg.omega.kind, cfg.omega.kind)
    an_lbl = {
        "isotropic": "Isotrópica",
        "elliptic": f"Elíp({cfg.aniso.a:g},{cfg.aniso.b:g} θ{cfg.aniso.theta_deg:g}°)",
        "crystal_smooth": f"Cristal({cfg.aniso.n_sides}L q{cfg.aniso.q})",
        "symbolic": "Simbólica",
    }.get(cfg.aniso.kind, cfg.aniso.kind)
    p_fin = cfg.solver.p_list[-1] if cfg.solver.p_list else 1.1
    tag = f"{cfg.solver.backend}"
    if cfg.solver.formulation == "u_direct":
        tag += "+u_p"
    return f"{e0_lbl} en {om_lbl} · {an_lbl} · p={p_fin:g} [{tag}]"


@ui.page("/")
def main_page() -> None:
    presets_builtin = builtin_presets()
    custom_presets, presets_warn = load_custom_presets_safe(PRESETS_FILE)
    state: dict[str, Any] = {
        "cfg": RunConfig.from_dict(presets_builtin[0].to_dict()),
        "custom_presets": custom_presets,
        "active_run": None,
        "running": False,
        "loading": False,
        "cancel_event": None,
        "svg_meta": {},
        "nonce": 0,
        "e0_idx": 0,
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
            del_preset_btn = ui.button("Borrar Preset", icon="delete_outline", color="negative").props("flat dense")
            del_preset_btn.disable()
            export_json_btn = ui.button("Exportar JSON", icon="download").props("flat dense")
            import_json_btn = ui.button("Importar JSON", icon="upload").props("flat dense")

            theme_select = ui.select(
                options=list(THEMES.keys()),
                value="Midnight Indigo (Oscuro)",
                label="Tema",
                on_change=lambda e: apply_theme(e.value),
            ).props("dense outlined options-dense").classes("w-48")

            run_btn = ui.button("Ejecutar Solver", icon="play_arrow", color="positive").props("unelevated")
            cancel_btn = ui.button("Cancelar", icon="stop", color="negative").props("flat dense")
            cancel_btn.disable()
            shutdown_btn = ui.button("Apagar", icon="power_settings_new", color="negative").props("flat dense")

            def do_shutdown() -> None:
                ev = state.get("cancel_event")
                if ev is not None:
                    ev.set()
                ui.notify("Apagando servidor IMCF Studio...", type="warning")
                ui.timer(0.25, app.shutdown, once=True)

            shutdown_btn.on("click", do_shutdown)

    try:
        find_freefem()
        ff_ok = True
    except FileNotFoundError:
        ff_ok = False

    # ------------------------------------------------------------------
    # Main Split Layout
    # ------------------------------------------------------------------
    with ui.row().classes("w-full no-wrap gap-4 p-4 items-start").style("min-height: calc(100vh - 76px);"):
        # ================= LEFT SIDEBAR (CONTROLS) =================
        with ui.card().classes("w-[430px] shrink-0 p-3 shadow-lg"):
            ui_refs: dict[str, Any] = {}

            def on_name_change(e) -> None:
                if state["loading"]:
                    return
                state["cfg"].name = e.value or "Simulacion"

            with ui.row().classes("w-full items-center gap-1 mb-2"):
                name_in = ui.input(
                    label="Nombre de la ejecución",
                    value=state["cfg"].name,
                    on_change=on_name_change,
                ).props("dense outlined").classes("flex-1")

                def do_autoname() -> None:
                    nm = _auto_run_name(state["cfg"])
                    state["cfg"].name = nm
                    name_in.set_value(nm)

                ui.button(icon="auto_fix_high", on_click=do_autoname).props("flat dense").tooltip("Auto-nombrar según parámetros")
            ui_refs["name"] = name_in

            with ui.tabs().classes("w-full text-xs") as cfg_tabs:
                tab_geom = ui.tab("Geometría", icon="category")
                tab_aniso = ui.tab("Anisotropía", icon="hexagon")
                tab_solver = ui.tab("Solver", icon="tune")
                tab_plot = ui.tab("Gráficas", icon="palette")

            def build_shape_controls(prefix: str, title: str, shape: ShapeConfig) -> None:
                ui.label(title).classes("text-sm font-semibold mt-1")
                kind_sel = ui.select(
                    options=SHAPE_LABELS,
                    value=shape.kind,
                    label="Tipo de figura",
                ).props("dense outlined").classes("w-full")

                with ui.row().classes("w-full gap-2") as center_row:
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
                    xe_in = ui.input("x(t) [t ∈ 0..2π]", value=shape.x_expr).props("dense outlined debounce=400").classes("w-full")
                    ye_in = ui.input("y(t) [t ∈ 0..2π]", value=shape.y_expr).props("dense outlined debounce=400").classes("w-full")

                verts_in = ui.textarea(
                    "Vértices (x, y por línea)",
                    value=_vertices_to_text(shape.vertices),
                ).props("dense outlined rows=4 debounce=400").classes("w-full font-mono text-xs")

                def sync_visibility() -> None:
                    k = kind_sel.value
                    center_row.set_visibility(k != "vertices")
                    r_in.set_visibility(k in {"disk", "polygon", "smooth_polygon"})
                    ell_row.set_visibility(k == "ellipse")
                    rect_row.set_visibility(k == "rectangle")
                    poly_row.set_visibility(k in {"polygon", "smooth_polygon"})
                    qs_in.set_visibility(k == "smooth_polygon")
                    th_in.set_visibility(k in {"ellipse", "rectangle", "polygon", "smooth_polygon"})
                    param_col.set_visibility(k == "parametric")
                    verts_in.set_visibility(k == "vertices")

                def on_any_change(_=None) -> None:
                    if state["loading"]:
                        return
                    e0_idx = int(state.get("e0_idx", 0))
                    if prefix == "e0" and e0_idx > 0 and (e0_idx - 1) < len(state["cfg"].e0_extra):
                        sh: ShapeConfig = state["cfg"].e0_extra[e0_idx - 1]
                    else:
                        sh = getattr(state["cfg"], prefix)
                    sh.kind = str(kind_sel.value)
                    sh.cx = _num_val(cx_in, 0.0)
                    sh.cy = _num_val(cy_in, 0.0)
                    sh.r = max(1e-4, _num_val(r_in, 0.5))
                    sh.rx = max(1e-4, _num_val(rx_in, 0.5))
                    sh.ry = max(1e-4, _num_val(ry_in, 0.4))
                    sh.width = max(1e-4, _num_val(w_in, 1.0))
                    sh.height = max(1e-4, _num_val(h_in, 1.0))
                    sh.n_sides = max(3, _int_val(ns_in, 6))
                    sh.q_smooth = max(1.0, _num_val(qs_in, 10.0))
                    sh.theta_deg = _num_val(th_in, 0.0)
                    sh.x_expr = str(xe_in.value) if xe_in.value is not None else "cos(t)"
                    sh.y_expr = str(ye_in.value) if ye_in.value is not None else "sin(t)"
                    if sh.kind == "vertices":
                        try:
                            parsed_v = _text_to_vertices(str(verts_in.value or ""))
                            sh.vertices = parsed_v
                        except ValueError as exc:
                            geom_badge.set_text(f"Vértices inválidos: {exc}")
                            geom_badge.classes(replace="text-xs font-medium text-rose-400")
                            return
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

            def _load_shape_into_refs(prefix: str, sh: ShapeConfig) -> None:
                state["loading"] = True
                try:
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
                finally:
                    state["loading"] = False

            with ui.tab_panels(cfg_tabs, value=tab_geom).classes("w-full"):
                with ui.tab_panel(tab_geom).classes("p-1 gap-2"):
                    build_shape_controls("omega", "Dominio exterior Ω (obstáculo)", state["cfg"].omega)
                    ui.separator().classes("my-2")
                    with ui.row().classes("w-full items-center gap-1"):
                        e0_comp_sel = ui.select(
                            options={0: "E₀ #1 (principal)"},
                            value=0,
                            label="Obstáculo E₀ activo",
                        ).props("dense outlined options-dense").classes("flex-1")
                        add_e0_btn = ui.button("+ Añadir", icon="add").props("flat dense")
                        rem_e0_btn = ui.button("- Quitar", icon="remove", color="negative").props("flat dense")
                        rem_e0_btn.disable()

                    def _sync_e0_selector() -> None:
                        comps = state["cfg"].all_e0()
                        opts = {0: "E₀ #1 (principal)"}
                        for k in range(1, len(comps)):
                            opts[k] = f"E₀ #{k + 1} (extra)"
                        cur = min(int(state.get("e0_idx", 0)), len(comps) - 1)
                        state["e0_idx"] = cur
                        state["loading"] = True
                        try:
                            e0_comp_sel.options = opts
                            e0_comp_sel.value = cur
                            e0_comp_sel.update()
                        finally:
                            state["loading"] = False
                        if len(comps) > 1 and cur > 0:
                            rem_e0_btn.enable()
                        else:
                            rem_e0_btn.disable()

                    def on_e0_comp_select(e) -> None:
                        if state["loading"]:
                            return
                        idx = int(e.value or 0)
                        comps = state["cfg"].all_e0()
                        idx = max(0, min(idx, len(comps) - 1))
                        state["e0_idx"] = idx
                        _load_shape_into_refs("e0", comps[idx])
                        _sync_e0_selector()
                        refresh_previews()

                    def on_add_e0() -> None:
                        idx_new = len(state["cfg"].all_e0())
                        offset = 0.55 if idx_new % 2 == 1 else -0.55
                        new_sh = ShapeConfig(kind="disk", cx=round(offset, 2), cy=0.0, r=0.35)
                        state["cfg"].e0_extra.append(new_sh)
                        state["e0_idx"] = idx_new
                        _sync_e0_selector()
                        _load_shape_into_refs("e0", new_sh)
                        refresh_previews()

                    def on_rem_e0() -> None:
                        idx = int(state.get("e0_idx", 0))
                        if idx <= 0 or (idx - 1) >= len(state["cfg"].e0_extra):
                            return
                        state["cfg"].e0_extra.pop(idx - 1)
                        state["e0_idx"] = 0
                        _sync_e0_selector()
                        _load_shape_into_refs("e0", state["cfg"].e0)
                        refresh_previews()

                    e0_comp_sel.on_value_change(on_e0_comp_select)
                    add_e0_btn.on("click", on_add_e0)
                    rem_e0_btn.on("click", on_rem_e0)
                    ui_refs["sync_e0_sel"] = _sync_e0_selector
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
                    ).props("dense outlined rows=3 debounce=450").classes("w-full font-mono text-xs")
                    an_status = ui.label("").classes("text-xs whitespace-pre-wrap")

                    def sync_aniso_vis() -> None:
                        k = an_kind.value
                        an_ell_row.set_visibility(k == "elliptic")
                        an_crys_row.set_visibility(k == "crystal_smooth")
                        an_th.set_visibility(k in {"elliptic", "crystal_smooth"})
                        an_expr.set_visibility(k == "symbolic")

                    def on_aniso_change(_=None) -> None:
                        if state["loading"]:
                            return
                        a_cfg = state["cfg"].aniso
                        a_cfg.kind = str(an_kind.value)
                        a_cfg.a = max(1e-4, _num_val(an_a, 1.0))
                        a_cfg.b = max(1e-4, _num_val(an_b, 1.0))
                        a_cfg.n_sides = max(4, _int_val(an_ns, 6))
                        a_cfg.q = max(2, _int_val(an_q, 8))
                        a_cfg.sigma = max(1e-6, _num_val(an_sig, 0.05))
                        a_cfg.theta_deg = _num_val(an_th, 0.0)
                        a_cfg.expr = str(an_expr.value) if an_expr.value is not None else "sqrt(g1**2 + g2**2)"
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
                        eps_in = ui.number("Regularización ε", value=sv.eps, min=1e-16, format="%.2e").props("dense outlined").classes("flex-1")
                        tol_in = ui.number("Tolerancia tol", value=sv.tol, min=1e-16, format="%.2e").props("dense outlined").classes("flex-1")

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
                        ad_hmax_in = ui.number("h_max", value=sv.adapt_hmax, min=0.002, step=0.02, format="%.3f").props("dense outlined").classes("flex-1")
                        ad_nbvx_in = ui.number("Max vértices", value=sv.adapt_nbvx, min=2000, max=200000, step=5000, format="%d").props("dense outlined").classes("flex-1")

                    ui.separator().classes("my-1")
                    ui.label("Motor numérico y formulación p → 1+").classes("text-xs font-semibold")
                    backend_sel = ui.select(
                        options={
                            "freefem": "FreeFEM++ v4.17 (UMFPACK)",
                            "cpp_double": "C++ Nativo AVX2/OpenMP (double 64-bit)",
                            "cpp_dd": "C++ Nativo AVX2/OpenMP (dd_real 106-bit)",
                        },
                        value=sv.backend,
                        label="Motor de resolución",
                    ).props("dense outlined options-dense").classes("w-full")
                    form_sel = ui.select(
                        options={
                            "v_p": "Estándar en v_p = e^{-u/(p-1)}",
                            "u_direct": "Directa logarítmica en u_p (p → 1+)",
                        },
                        value=sv.formulation,
                        label="Formulación PDE",
                    ).props("dense outlined options-dense").classes("w-full")
                    with ui.row().classes("w-full gap-2") as u_mode_row:
                        u_eps_in = ui.number("Regularización ε_u", value=sv.u_eps, min=1e-12, format="%.2e").props("dense outlined").classes("flex-1")
                        u_swp_in = ui.number("p conmutación u_p", value=sv.u_switch_p, min=1.01, max=2.0, step=0.05, format="%.2f").props("dense outlined").classes("flex-1")
                    solver_warn_lbl = ui.label("").classes("text-xs text-rose-400")

                    def sync_solver_vis() -> None:
                        u_mode_row.set_visibility(str(form_sel.value) == "u_direct")

                    def on_solver_change(_=None) -> None:
                        if state["loading"]:
                            return
                        s_cfg = state["cfg"].solver
                        try:
                            plist = [float(x.strip()) for x in str(p_str_in.value or "").split(",") if x.strip()]
                            plist = sorted({p for p in plist if math.isfinite(p) and p > 1.0}, reverse=True)
                            if plist:
                                s_cfg.p_list = plist
                                solver_warn_lbl.set_text("")
                            else:
                                solver_warn_lbl.set_text("pList debe contener al menos un valor > 1.0.")
                        except ValueError:
                            solver_warn_lbl.set_text("Formato inválido en pList (usa comas, ej. 2.0, 1.5, 1.1).")
                        s_cfg.eps = max(1e-16, _num_val(eps_in, 5e-10))
                        s_cfg.tol = max(1e-16, _num_val(tol_in, 1e-11))
                        s_cfg.max_iter = max(5, _int_val(max_it_in, 40))
                        s_cfg.nbnd = max(24, _int_val(nbnd_in, 120))
                        s_cfg.n_inner = max(24, _int_val(ninn_in, 80))
                        s_cfg.adapt_passes = max(0, min(3, _int_val(ad_pass_in, 0)))
                        s_cfg.adapt_err = max(1e-4, _num_val(ad_err_in, 0.008))
                        s_cfg.adapt_hmin = max(1e-4, _num_val(ad_hmin_in, 0.003))
                        s_cfg.adapt_hmax = max(1e-3, _num_val(ad_hmax_in, 0.10))
                        if s_cfg.adapt_hmax <= s_cfg.adapt_hmin:
                            solver_warn_lbl.set_text("Advertencia: h_max debe ser mayor que h_min.")
                        s_cfg.adapt_nbvx = max(1000, _int_val(ad_nbvx_in, 25000))
                        s_cfg.backend = str(backend_sel.value or "freefem")
                        s_cfg.formulation = str(form_sel.value or "v_p")
                        s_cfg.u_eps = max(1e-12, _num_val(u_eps_in, 1e-4))
                        s_cfg.u_switch_p = min(2.0, max(1.01, _num_val(u_swp_in, 1.15)))
                        sync_solver_vis()

                    for ctrl in (
                        p_str_in, eps_in, tol_in, max_it_in, nbnd_in, ninn_in,
                        ad_pass_in, ad_err_in, ad_hmin_in, ad_hmax_in, ad_nbvx_in,
                        backend_sel, form_sel, u_eps_in, u_swp_in,
                    ):
                        ctrl.on_value_change(on_solver_change)

                    sync_solver_vis()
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
                        "backend": backend_sel,
                        "formulation": form_sel,
                        "u_eps": u_eps_in,
                        "u_switch_p": u_swp_in,
                        "sync": sync_solver_vis,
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
                        if state["loading"]:
                            return
                        pc = state["cfg"].plot
                        pc.colormap = str(cmap_in.value) if cmap_in.value is not None else "turbo"
                        pc.auto_levels = bool(auto_lvl_sw.value)
                        pc.t_min = _num_val(tmin_in, 0.1)
                        pc.t_max = _num_val(tmax_in, 2.2)
                        pc.n_contours = max(4, _int_val(nc_in, 16))
                        pc.slice_angle_deg = _num_val(slice_ang_in, 0.0)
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

        # ================= RIGHT WORKSPACE (7 TABS) =================
        cpp_ok = find_cpp_solver() is not None
        with ui.card().classes("flex-1 min-w-0 p-3 shadow-lg"):
            with ui.row().classes("w-full items-center justify-between mb-1"):
                with ui.row().classes("items-center gap-2"):
                    ui.badge(
                        "FreeFEM++ listo" if ff_ok else "FreeFEM++ no detectado",
                        color="positive" if ff_ok else "negative",
                    )
                    ui.badge(
                        "C++ AVX2/dd_real listo" if cpp_ok else "C++ no compilado",
                        color="info" if cpp_ok else "warning",
                    )
                geom_badge = ui.label("").classes("text-xs font-medium")

            with ui.tabs().classes("w-full") as main_tabs:
                t_prev = ui.tab("Previsualización", icon="visibility")
                t_sol = ui.tab("Solución (u_p)", icon="layers")
                t_mesh = ui.tab("Mallas", icon="grid_on")
                t_slice = ui.tab("Corte 1D", icon="show_chart")
                t_log = ui.tab("Consola y Diagnósticos", icon="terminal")
                t_hist = ui.tab("Historial y Comparador", icon="history")
                t_sweep = ui.tab("Barridos", icon="trending_down")

            with ui.tab_panels(main_tabs, value=t_prev).classes("w-full"):
                # --- TAB 1: PREVISUALIZACION ---
                with ui.tab_panel(t_prev).classes("p-2"):
                    with ui.row().classes("w-full gap-6 items-start flex-wrap"):
                        with ui.column().classes("items-center"):
                            ui.label("Dominio Ω (azul) y Obstáculo inicial E₀ (negro/rojo)").classes("text-sm font-semibold")
                            ui.label("Haz clic en el lienzo para mover el centro (cx, cy) de E₀").classes("text-xs opacity-70 mb-1")
                            domain_img = ui.interactive_image(
                                size=(440, 440),
                                on_mouse=lambda e: on_domain_click(e),
                                events=["click"],
                            ).classes("w-[440px] h-[440px] rounded-xl border border-slate-600/30 cursor-crosshair")
                        with ui.column().classes("items-center gap-3"):
                            with ui.column().classes("items-center"):
                                ui.label("Forma de Wulff 𝒲_Φ (dual Cahn–Hoffman)").classes("text-sm font-semibold")
                                wulff_html = ui.html("")
                            with ui.column().classes("items-center"):
                                ui.label("Perfil polar de la anisotropía Φ(cos θ, sin θ)").classes("text-sm font-semibold")
                                polar_html = ui.html("")

                # --- TAB 2: SOLUCION ---
                with ui.tab_panel(t_sol).classes("p-2 gap-3"):
                    sol_status = ui.label("Ejecuta una simulación o selecciona una del historial.").classes("text-sm opacity-75")
                    sol_reg_banner = ui.label("").classes("text-xs font-semibold text-amber-300 bg-amber-900/40 px-3 py-1.5 rounded border border-amber-500/40")
                    sol_reg_banner.set_visibility(False)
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

                    def _download_active(filename: str) -> None:
                        meta = state.get("active_run")
                        if not meta:
                            return
                        fpath = RUNS_ROOT / meta["run_id"] / filename
                        if not fpath.exists():
                            fpath = Path(meta["run_dir"]) / filename
                        if fpath.exists():
                            ui.download(str(fpath))
                        else:
                            ui.notify(f"Archivo no encontrado: {filename}", type="warning")

                    dl_csv_n.on("click", lambda: _download_active("solution_nodes.csv"))
                    dl_csv_t.on("click", lambda: _download_active("solution_tris.csv"))
                    dl_vtk.on("click", lambda: _download_active("solution.vtu"))
                    dl_edp.on("click", lambda: _download_active("solver.edp"))
                    dl_cfg.on("click", lambda: _download_active("config.json"))
                    dl_png.on("click", lambda: _download_active("solution_contours.png"))
                    dl_svg.on("click", lambda: _download_active("solution_contours.svg"))
                    dl_pdf.on("click", lambda: _download_active("solution_contours.pdf"))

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
                    diag_warn_lbl = ui.label("").classes("text-xs text-amber-400 font-medium")
                    log_reg_banner = ui.label("").classes("text-xs font-semibold text-amber-300 bg-amber-900/40 px-3 py-1.5 rounded border border-amber-500/40")
                    log_reg_banner.set_visibility(False)
                    imcf_summary_lbl = ui.label("").classes("text-xs text-cyan-300 font-mono whitespace-pre-wrap")
                    console_log = ui.log(max_lines=600).classes("w-full h-60 font-mono text-xs")
                    diag_table = ui.table(
                        columns=[
                            {"name": "phase", "label": "Fase", "field": "phase", "align": "left"},
                            {"name": "p", "label": "p", "field": "p"},
                            {"name": "iters", "label": "Iters", "field": "iters"},
                            {"name": "max_res", "label": "max |res|", "field": "max_res"},
                            {"name": "converged", "label": "Convergió", "field": "converged"},
                            {"name": "stop_reason", "label": "Motivo parada", "field": "stop_reason"},
                            {"name": "nt", "label": "Triángulos", "field": "nt"},
                        ],
                        rows=[],
                    ).props("dense flat bordered").classes("w-full")
                    conv_img = ui.image("").classes("max-w-[760px] rounded-lg border border-slate-600/20")
                    conv_img.set_visibility(False)

                # --- TAB 6: HISTORIAL Y COMPARADOR ---
                with ui.tab_panel(t_hist).classes("p-2 gap-3"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Ejecuciones guardadas en imcf_studio/runs/").classes("text-sm font-semibold")
                        ui.button("Refrescar", icon="refresh", on_click=lambda: refresh_history()).props("flat dense")
                    hist_container = ui.column().classes("w-full gap-1 max-h-60 overflow-y-auto")

                    ui.separator().classes("my-2")
                    ui.label("Comparador lado a lado (Run A vs Run B)").classes("text-sm font-semibold")
                    with ui.row().classes("w-full gap-3 items-center flex-wrap"):
                        cmp_a_sel = ui.select(options={}, label="Run A").props("dense outlined").classes("flex-1 min-w-[200px]")
                        cmp_b_sel = ui.select(options={}, label="Run B").props("dense outlined").classes("flex-1 min-w-[200px]")
                        cmp_common_sw = ui.switch("Escala común de niveles", value=False)
                        ui.button("Comparar", icon="compare", on_click=lambda: render_comparison()).props("outline dense")
                    cmp_container = ui.column().classes("w-full gap-2")

                # --- TAB 7: BARRIDOS ---
                with ui.tab_panel(t_sweep).classes("p-2 gap-3"):
                    ui.label("Barrido automático de convergencia (h / p / ε) usando la configuración activa").classes("text-sm font-semibold")
                    with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                        sweep_param_sel = ui.select(
                            options={
                                "mesh": "Refinamiento de malla (nodos ∂Ω)",
                                "p": "Exponente de Moser (p)",
                                "eps": "Regularización (ε)",
                            },
                            value="mesh",
                            label="Parámetro a barrer",
                        ).props("dense outlined options-dense").classes("w-64")
                        sweep_vals_in = ui.input(
                            "Valores (separados por comas)",
                            value="60, 120, 200",
                        ).props("dense outlined").classes("flex-1 min-w-[200px]")

                        def on_sweep_param_change(e) -> None:
                            defaults = {"mesh": "60, 120, 200", "p": "1.5, 1.25, 1.15, 1.1", "eps": "1e-4, 1e-6, 1e-8, 5e-10"}
                            if e.value in defaults:
                                sweep_vals_in.set_value(defaults[e.value])

                        sweep_param_sel.on_value_change(on_sweep_param_change)
                        sweep_run_btn = ui.button("Ejecutar Barrido", icon="play_circle", color="primary").props("unelevated dense")
                    sweep_status_lbl = ui.label("").classes("text-xs font-medium")
                    sweep_log = ui.log(max_lines=200).classes("w-full h-36 font-mono text-xs")
                    sweep_table = ui.table(
                        columns=[
                            {"name": "param_value", "label": "Valor", "field": "param_value"},
                            {"name": "nv", "label": "Vértices", "field": "nv"},
                            {"name": "nt", "label": "Triángulos", "field": "nt"},
                            {"name": "err_analytic", "label": "Error analítico", "field": "err_analytic"},
                            {"name": "max_ratio_to_bound", "label": "Ratio P_Φ", "field": "max_ratio_to_bound"},
                            {"name": "frac_phi_le_eps", "label": "Área ≤ ε (%)", "field": "frac_phi_le_eps"},
                            {"name": "wall_time_s", "label": "Tiempo (s)", "field": "wall_time_s"},
                        ],
                        rows=[],
                    ).props("dense flat bordered").classes("w-full")
                    sweep_img = ui.image("").classes("max-w-[760px] rounded-lg border border-slate-600/20")
                    sweep_img.set_visibility(False)

                    async def on_run_sweep_click() -> None:
                        if state["running"]:
                            ui.notify("Ya hay un cálculo en curso.", type="warning")
                            return
                        try:
                            vals = [float(x.strip()) for x in str(sweep_vals_in.value or "").split(",") if x.strip()]
                            cfg_snap = RunConfig.from_dict(state["cfg"].to_dict())
                            cfg_snap.solver = cfg_snap.solver.validate_and_normalize()
                        except Exception as exc:
                            ui.notify(f"Parámetros de barrido inválidos: {exc}", type="negative")
                            return
                        state["running"] = True
                        cancel_ev = asyncio.Event()
                        state["cancel_event"] = cancel_ev
                        run_btn.disable()
                        sweep_run_btn.disable()
                        cancel_btn.enable()
                        sweep_log.clear()
                        sweep_status_lbl.set_text("Ejecutando barrido de convergencia...")
                        try:
                            res = await run_convergence_sweep(
                                cfg_snap,
                                str(sweep_param_sel.value),
                                vals,
                                RUNS_ROOT,
                                on_log=lambda ln: sweep_log.push(ln),
                                cancel_event=cancel_ev,
                            )
                            tbl_rows = []
                            for r in res["rows"]:
                                tbl_rows.append(
                                    {
                                        "param_value": f"{r['param_value']:g}",
                                        "nv": r["nv"],
                                        "nt": r["nt"],
                                        "err_analytic": f"{r['err_analytic']:.5f}" if r["err_analytic"] is not None else "—",
                                        "max_ratio_to_bound": f"{r['max_ratio_to_bound']:.4f}",
                                        "frac_phi_le_eps": f"{100.0 * r['frac_phi_le_eps']:.2f}%",
                                        "wall_time_s": f"{r['wall_time_s']:.2f}",
                                    }
                                )
                            sweep_table.rows = tbl_rows
                            sweep_table.update()
                            state["nonce"] += 1
                            if res.get("plot_png"):
                                sp = Path(res["sweep_dir"]).name
                                sweep_img.set_source(f"/runs/{sp}/sweep_convergence.png?v={state['nonce']}")
                                sweep_img.set_visibility(True)
                            sweep_status_lbl.set_text(f"Barrido completado · CSV en {res['csv_path']}")
                            refresh_history()
                            ui.notify("Barrido completado.", type="positive")
                        except Exception as exc:
                            sweep_status_lbl.set_text(f"Error en barrido: {exc}")
                            ui.notify(str(exc), type="negative")
                        finally:
                            state["running"] = False
                            state["cancel_event"] = None
                            run_btn.enable()
                            sweep_run_btn.enable()
                            cancel_btn.disable()

                    sweep_run_btn.on("click", on_run_sweep_click)

    # ------------------------------------------------------------------
    # Reactive logic & callbacks
    # ------------------------------------------------------------------
    def refresh_previews() -> None:
        comps = state["cfg"].all_e0()
        ok, msg, _, om_pts, e0_pts_list = validate_geometry_multi(state["cfg"].omega, comps)
        geom_badge.set_text(msg)
        geom_badge.classes(
            replace="text-xs font-medium " + ("text-emerald-400" if ok else "text-rose-400")
        )
        centers = [shape_centroid(sh) for sh in comps]
        active_idx = min(int(state.get("e0_idx", 0)), max(0, len(comps) - 1))
        svg_str, meta = _build_domain_svg(om_pts, e0_pts_list, centers, ok, active_idx=active_idx)
        state["svg_meta"] = meta
        domain_img.set_content(svg_str)

        an_info = analyze_anisotropy(state["cfg"].aniso)
        wulff_html.set_content(_build_wulff_svg(an_info["wulff_pts"], an_info["valid"]))
        polar_html.set_content(_build_polar_phi_svg(an_info.get("phi_s1", np.empty((0,))), an_info["valid"]))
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
        e0_idx = int(state.get("e0_idx", 0))
        comps = state["cfg"].all_e0()
        target_e0 = comps[e0_idx] if 0 <= e0_idx < len(comps) else state["cfg"].e0
        if target_e0.kind == "vertices":
            ui.notify("El obstáculo por vértices usa coordenadas absolutas.", type="info")
            return
        meta = state.get("svg_meta")
        if not meta:
            return
        wx = round(meta["x_min"] + (float(e.image_x) - meta["margin"]) / meta["scale"], 3)
        wy = round(meta["y_min"] + (meta["size"] - meta["margin"] - float(e.image_y)) / meta["scale"], 3)
        state["loading"] = True
        try:
            target_e0.cx = wx
            target_e0.cy = wy
            ui_refs["e0"]["cx"].set_value(wx)
            ui_refs["e0"]["cy"].set_value(wy)
        finally:
            state["loading"] = False
        refresh_previews()

    def load_config_into_ui(cfg: RunConfig) -> None:
        state["loading"] = True
        try:
            state["cfg"] = RunConfig.from_dict(cfg.to_dict())
            state["e0_idx"] = 0
            c = state["cfg"]
            ui_refs["name"].value = c.name
            if "sync_e0_sel" in ui_refs:
                ui_refs["sync_e0_sel"]()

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
            rs["backend"].value = c.solver.backend
            rs["formulation"].value = c.solver.formulation
            rs["u_eps"].value = c.solver.u_eps
            rs["u_switch_p"].value = c.solver.u_switch_p
            if "sync" in rs:
                rs["sync"]()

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
        finally:
            state["loading"] = False

        refresh_previews()

    def _sync_preset_delete_btn() -> None:
        val = str(preset_select.value or "")
        if val.startswith("★ "):
            del_preset_btn.enable()
        else:
            del_preset_btn.disable()

    def on_preset_change(e) -> None:
        if state["loading"]:
            return
        _sync_preset_delete_btn()
        pmap = all_presets()
        if e.value in pmap:
            load_config_into_ui(pmap[e.value])

    preset_select.on_value_change(on_preset_change)

    def do_delete_preset() -> None:
        val = str(preset_select.value or "")
        if not val.startswith("★ "):
            return
        pname = val[2:]
        state["custom_presets"] = delete_custom_preset(PRESETS_FILE, pname)
        opts = list(all_presets().keys())
        preset_select.options = opts
        state["loading"] = True
        try:
            preset_select.value = presets_builtin[0].name
            preset_select.update()
        finally:
            state["loading"] = False
        _sync_preset_delete_btn()
        load_config_into_ui(presets_builtin[0])
        ui.notify(f"Preset '{pname}' eliminado.", type="info")

    del_preset_btn.on("click", do_delete_preset)

    def display_run(meta: dict[str, Any]) -> None:
        state["active_run"] = meta
        state["nonce"] += 1
        v = state["nonce"]
        rid = meta["run_id"]
        rdir = RUNS_ROOT / rid
        if not rdir.exists():
            rdir = Path(meta["run_dir"])

        wall_s = float(meta.get("wall_time_s", meta.get("elapsed_s", 0.0)))
        cpu_s = float(meta.get("solver_cpu_s", wall_s))
        bk_tag = meta.get("backend_used", "freefem")
        sol_status.set_text(
            f"Ejecución: {meta['name']} [{bk_tag}]  |  p_final = {meta['p_final']}  |  Pared = {wall_s:.2f} s (CPU = {cpu_s:.2f} s)"
        )
        sol_img.set_source(f"/runs/{rid}/solution_contours.png?v={v}")
        sol_img.set_visibility(True)
        dl_row.set_visibility(True)
        dl_svg.set_visibility((rdir / "solution_contours.svg").exists())
        dl_pdf.set_visibility((rdir / "solution_contours.pdf").exists())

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
            slice_summary.set_text("Error exacto radial/Wulff (" + " | ".join(err_parts) + ")")
        else:
            slice_summary.set_text(f"Perfil 1D a {meta['config']['plot']['slice_angle_deg']:.1f}°")
        slice_img.set_source(f"/runs/{rid}/slice_1d.png?v={v}")
        slice_img.set_visibility(True)

        rows = []
        non_conv_msgs = []
        for d in meta.get("diagnostics", []):
            sr = d.get("stop_reason", "residual_met" if d.get("converged") else "unknown")
            if not d.get("converged"):
                non_conv_msgs.append(f"{d['phase']} p={d['p']}: {sr} (res={d['max_res']:.2e})")
            rows.append(
                {
                    "phase": d["phase"],
                    "p": f"{d['p']:.4g}",
                    "iters": d["iters"],
                    "max_res": f"{d['max_res']:.2e}",
                    "converged": "Sí" if d["converged"] else "No",
                    "stop_reason": sr,
                    "nt": d["nt"],
                }
            )
        diag_table.rows = rows
        diag_table.update()

        if non_conv_msgs:
            diag_warn_lbl.set_text("⚠ Fases sin convergencia plena a tol: " + " | ".join(non_conv_msgs))
        else:
            diag_warn_lbl.set_text("")

        imcf_d = meta.get("imcf_diagnostics", {})
        reg_d = meta.get("reg_stats", {})
        if imcf_d:
            frac_eps = reg_d.get("frac_phi_le_eps", imcf_d.get("frac_phi_le_eps", 0.0))
            v_min_p = reg_d.get("v_min_pos", imcf_d.get("v_min_pos", 0.0))
            n_viol = reg_d.get("n_violations", imcf_d.get("n_max_principle_violations", 0))
            imcf_summary_lbl.set_text(
                f"IMCF P_Φ(E₀) = {imcf_d.get('p_phi_e0', 0.0):.5f}  |  "
                f"max e^(-t) P_Φ({{u<t}})/P_Φ(E₀) = {imcf_d.get('max_ratio_to_bound', 0.0):.4f}  |  "
                f"Área(Φ(∇v)≤ε) = {100.0 * frac_eps:.3f}%  |  "
                f"min v⁺ = {v_min_p:.2e}  |  violaciones P.M. = {n_viol}"
            )
            if frac_eps >= 0.10:
                warn_msg = (
                    f"⚠ Sesgo por regularización: {100.0 * frac_eps:.1f}% del dominio tiene Φ(∇v) ≤ ε. "
                    "Considera reducir ε, usar motor C++ dd_real (106-bit) o formulación directa u_p."
                )
                sol_reg_banner.set_text(warn_msg)
                log_reg_banner.set_text(warn_msg)
                sol_reg_banner.set_visibility(True)
                log_reg_banner.set_visibility(True)
            else:
                sol_reg_banner.set_visibility(False)
                log_reg_banner.set_visibility(False)
        else:
            imcf_summary_lbl.set_text("")
            sol_reg_banner.set_visibility(False)
            log_reg_banner.set_visibility(False)

        if (rdir / "convergence.png").exists():
            conv_img.set_source(f"/runs/{rid}/convergence.png?v={v}")
            conv_img.set_visibility(True)
        else:
            conv_img.set_visibility(False)

    async def on_run_click() -> None:
        if state["running"]:
            return
        try:
            cfg_snapshot = RunConfig.from_dict(state["cfg"].to_dict())
            cfg_snapshot.solver = cfg_snapshot.solver.validate_and_normalize()
        except Exception as exc:
            ui.notify(f"Configuración inválida: {exc}", type="negative")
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
            meta = await run_simulation(cfg_snapshot, RUNS_ROOT, on_log=log_cb, cancel_event=cancel_ev)
            display_run(meta)
            refresh_history()
            run_progress_lbl.set_text(f"Completado en {meta['elapsed_s']:.2f} s.")
            if meta.get("status") == "completed_with_warnings":
                ui.notify("Simulación completada con avisos de convergencia (revisa Diagnósticos).", type="warning")
                main_tabs.set_value(t_log)
            else:
                ui.notify("Simulación completada con éxito.", type="positive")
                main_tabs.set_value(t_sol)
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
        rdir = RUNS_ROOT / meta["run_id"]
        if not rdir.exists():
            rdir = Path(meta["run_dir"])
        if not (rdir / "solution_nodes.csv").exists():
            ui.notify("Faltan archivos CSV en esta ejecución.", type="negative")
            return
        # Use historical geometry/anisotropy/solver from meta["config"], applying ONLY current plot settings
        hist_cfg = RunConfig.from_dict(meta["config"])
        hist_cfg.plot = PlotConfig.from_dict(state["cfg"].plot.to_dict())
        plot_res = await asyncio.to_thread(rerender_plots, rdir, hist_cfg, float(meta["p_final"]))
        meta["config"]["plot"] = hist_cfg.plot.to_dict()
        if plot_res.get("err_max_1d") is not None:
            meta.setdefault("errors", {})["slice_1d"] = float(plot_res["err_max_1d"])
        meta_file = rdir / "metadata.json"
        if meta_file.exists():
            meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        display_run(meta)
        ui.notify("Gráficas actualizadas desde CSV (conservando geometría histórica).", type="positive")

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
            state["loading"] = True
            try:
                preset_select.value = f"★ {pname}"
                preset_select.update()
            finally:
                state["loading"] = False
            _sync_preset_delete_btn()
            save_dlg.close()
            ui.notify(f"Preset '{pname}' guardado.", type="positive")

        with ui.row().classes("w-full justify-end gap-2 mt-3"):
            ui.button("Cancelar", on_click=save_dlg.close).props("flat")
            ui.button("Guardar", on_click=do_save_preset, color="primary")

    save_preset_btn.on("click", lambda: (p_name_in.set_value(state["cfg"].name), save_dlg.open()))

    def do_export_json() -> None:
        payload = json.dumps(state["cfg"].to_dict(), indent=2, ensure_ascii=False).encode("utf-8")
        ui.download(payload, filename="imcf_config.json")

    export_json_btn.on("click", do_export_json)

    with ui.dialog() as imp_dlg, ui.card().classes("w-96 p-4"):
        ui.label("Importar configuración JSON").classes("text-base font-bold mb-2")

        async def handle_upload(e) -> None:
            try:
                raw = await e.file.read()
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("El archivo JSON debe representar un objeto de configuración.")
                cfg_imp = RunConfig.from_dict(data)
                load_config_into_ui(cfg_imp)
                imp_dlg.close()
                ui.notify("Configuración importada correctamente.", type="positive")
            except Exception as exc:
                ui.notify(f"Error al importar JSON: {exc}", type="negative")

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
                        st_txt = " · ⚠ aviso" if m.get("status") == "completed_with_warnings" else ""
                        ui.label(
                            f"{m['timestamp']} · p={m['p_final']} · nt={mf.get('nt', '?')} · {m['elapsed_s']:.2f}s{st_txt}"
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

    async def render_comparison() -> None:
        runs = {m["run_id"]: m for m in list_runs(RUNS_ROOT)}
        ma = runs.get(cmp_a_sel.value)
        mb = runs.get(cmp_b_sel.value)
        cmp_container.clear()
        if not ma or not mb:
            with cmp_container:
                ui.label("Selecciona dos ejecuciones válidas.").classes("text-xs text-amber-400")
            return
        nonce = int(time.time() * 1000)
        img_a_url = f"/runs/{ma['run_id']}/solution_contours.png?v={nonce}"
        img_b_url = f"/runs/{mb['run_id']}/solution_contours.png?v={nonce}"

        if cmp_common_sw.value:
            rdir_a = RUNS_ROOT / ma["run_id"]
            rdir_b = RUNS_ROOT / mb["run_id"]
            if (rdir_a / "solution_nodes.csv").exists() and (rdir_b / "solution_nodes.csv").exists():
                def _render_common() -> tuple[str, str]:
                    _, _, _, ua = _load_mesh_csv(rdir_a / "solution_nodes.csv", rdir_a / "solution_tris.csv")
                    _, _, _, ub = _load_mesh_csv(rdir_b / "solution_nodes.csv", rdir_b / "solution_tris.csv")
                    u_all_min = min(float(np.nanmin(ua)), float(np.nanmin(ub)))
                    u_all_max = max(float(np.nanmax(ua)), float(np.nanmax(ub)))
                    t_lo = max(0.05, u_all_min + 0.04 * max(1e-6, u_all_max - u_all_min))
                    t_hi = max(t_lo + 0.05, u_all_max * 0.96)
                    levels = np.linspace(t_lo, t_hi, 16)
                    CMP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    ca = RunConfig.from_dict(ma["config"])
                    cb = RunConfig.from_dict(mb["config"])
                    render_solution_plot(rdir_a, ca, p_final=float(ma["p_final"]), levels_override=levels, out_base=CMP_CACHE_DIR / "cmp_a")
                    render_solution_plot(rdir_b, cb, p_final=float(mb["p_final"]), levels_override=levels, out_base=CMP_CACHE_DIR / "cmp_b")
                    return f"/runs/_cmp_cache/cmp_a.png?v={nonce}", f"/runs/_cmp_cache/cmp_b.png?v={nonce}"

                img_a_url, img_b_url = await asyncio.to_thread(_render_common)

        with cmp_container:
            diff_summary = _describe_config_diffs(ma.get("config", {}), mb.get("config", {}))
            ui.label(f"Diferencias de configuración: {diff_summary}").classes("text-xs text-cyan-300")
            with ui.row().classes("w-full gap-4"):
                for tag, m, img_u in [("Run A", ma, img_a_url), ("Run B", mb, img_b_url)]:
                    with ui.column().classes("flex-1 items-center"):
                        ui.label(f"{tag}: {m['name']} ({m['elapsed_s']:.2f}s)").classes("text-xs font-bold")
                        ui.image(img_u).classes("w-full max-w-[440px] rounded")
                        ui.image(f"/runs/{m['run_id']}/meshes.png?v={nonce}").classes("w-full max-w-[440px] rounded")

            rows = []
            for label, m in [("Run A", ma), ("Run B", mb)]:
                m0 = m.get("meshes", {}).get("initial", {})
                mf = m.get("meshes", {}).get("final", {})
                diags = m.get("diagnostics") or []
                last_d = diags[-1] if diags else {}
                rows.append(
                    {
                        "run": label,
                        "name": m["name"],
                        "p_final": m["p_final"],
                        "nt_init": m0.get("nt", "?"),
                        "nt_final": mf.get("nt", "?"),
                        "last_res": f"{last_d['max_res']:.2e}" if "max_res" in last_d else "-",
                        "err_final": f"{m['errors']['final']:.5f}" if "final" in m.get("errors", {}) else "-",
                        "time_s": f"{m['elapsed_s']:.2f}",
                    }
                )
            nt_a = ma.get("meshes", {}).get("final", {}).get("nt")
            nt_b = mb.get("meshes", {}).get("final", {}).get("nt")
            err_a = ma.get("errors", {}).get("final")
            err_b = mb.get("errors", {}).get("final")
            res_a = (ma.get("diagnostics") or [{}])[-1].get("max_res")
            res_b = (mb.get("diagnostics") or [{}])[-1].get("max_res")
            rows.append(
                {
                    "run": "Δ (B − A)",
                    "name": "Diferencia numérica",
                    "p_final": f"{float(mb['p_final']) - float(ma['p_final']):+.3g}",
                    "nt_init": "-",
                    "nt_final": f"{int(nt_b) - int(nt_a):+d}" if (nt_a is not None and nt_b is not None) else "-",
                    "last_res": f"{float(res_b) - float(res_a):+.2e}" if (res_a is not None and res_b is not None) else "-",
                    "err_final": f"{float(err_b) - float(err_a):+.5f}" if (err_a is not None and err_b is not None) else "-",
                    "time_s": f"{float(mb['elapsed_s']) - float(ma['elapsed_s']):+.2f}",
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

    if presets_warn:
        ui.notify(presets_warn, type="warning")
    refresh_previews()
    refresh_history()


def main() -> None:
    parser = argparse.ArgumentParser(description="IMCF Anisotropo Studio (NiceGUI + FreeFEM++)")
    parser.add_argument("--native", action="store_true", help="Abrir en ventana nativa de escritorio")
    parser.add_argument("--host", default="127.0.0.1", help="Interfaz de escucha HTTP (por defecto 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Puerto HTTP local")
    parser.add_argument("--no-browser", action="store_true", help="No abrir navegador automáticamente")
    args = parser.parse_args()

    ui.run(
        title="IMCF Anisótropo Studio",
        host=args.host,
        port=args.port,
        native=args.native,
        show=not args.no_browser and not args.native,
        reload=False,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
