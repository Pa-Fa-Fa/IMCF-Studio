"""Built-in benchmark presets, custom user preset storage, and run history loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import AnisoConfig, PlotConfig, RunConfig, ShapeConfig, SolverConfig


def builtin_presets() -> list[RunConfig]:
    """Return built-in presets matching Segunda_prueba.nb + smooth hexagon showcase."""
    return [
        RunConfig(
            name="Ej. 1: Discos concéntricos (validación)",
            omega=ShapeConfig(kind="disk", cx=0.0, cy=0.0, r=2.0),
            e0=ShapeConfig(kind="disk", cx=0.0, cy=0.0, r=0.5),
            aniso=AnisoConfig(kind="isotropic"),
            solver=SolverConfig(adapt_passes=1),
            plot=PlotConfig(colormap="turbo", auto_levels=True),
        ),
        RunConfig(
            name="Ej. 2: Disco descentrado en cuadrado",
            omega=ShapeConfig(kind="rectangle", cx=0.0, cy=0.0, width=4.0, height=4.0),
            e0=ShapeConfig(kind="disk", cx=0.6, cy=0.3, r=0.4),
            aniso=AnisoConfig(kind="isotropic"),
            solver=SolverConfig(adapt_passes=1),
            plot=PlotConfig(colormap="turbo", auto_levels=False, t_min=0.12, t_max=2.2, n_contours=17),
        ),
        RunConfig(
            name="Ej. 3: Disco descentrado en disco",
            omega=ShapeConfig(kind="disk", cx=0.0, cy=0.0, r=1.5),
            e0=ShapeConfig(kind="disk", cx=0.6, cy=0.3, r=0.4),
            aniso=AnisoConfig(kind="isotropic"),
            solver=SolverConfig(adapt_passes=1),
            plot=PlotConfig(colormap="turbo", auto_levels=False, t_min=0.10, t_max=1.8, n_contours=15),
        ),
        RunConfig(
            name="Ej. 4: Anisotropía elíptica (θ = 30°) en cuadrado",
            omega=ShapeConfig(kind="rectangle", cx=0.0, cy=0.0, width=4.0, height=4.0),
            e0=ShapeConfig(kind="disk", cx=0.0, cy=0.0, r=0.4),
            aniso=AnisoConfig(kind="elliptic", a=1.6, b=0.7, theta_deg=30.0),
            solver=SolverConfig(adapt_passes=1),
            plot=PlotConfig(colormap="turbo", auto_levels=False, t_min=0.12, t_max=2.35, n_contours=17),
        ),
        RunConfig(
            name="Ej. 5: Hexágono cristalino L8 (θ = 15°) en cuadrado",
            omega=ShapeConfig(kind="rectangle", cx=0.0, cy=0.0, width=4.0, height=4.0),
            e0=ShapeConfig(kind="disk", cx=0.0, cy=0.0, r=0.4),
            aniso=AnisoConfig(kind="crystal_smooth", n_sides=6, q=8, theta_deg=15.0, sigma=0.05),
            solver=SolverConfig(adapt_passes=1),
            plot=PlotConfig(colormap="turbo", auto_levels=False, t_min=0.12, t_max=2.1, n_contours=16),
        ),
        RunConfig(
            name="Ej. 6: Obstáculo hexágono suave + elipse en hexágono",
            omega=ShapeConfig(kind="smooth_polygon", cx=0.0, cy=0.0, r=2.0, n_sides=6, theta_deg=0.0, q_smooth=12.0),
            e0=ShapeConfig(kind="ellipse", cx=0.2, cy=-0.1, rx=0.55, ry=0.35, theta_deg=20.0),
            aniso=AnisoConfig(kind="crystal_smooth", n_sides=6, q=8, theta_deg=15.0, sigma=0.05),
            solver=SolverConfig(adapt_passes=1),
            plot=PlotConfig(colormap="viridis", auto_levels=True),
        ),
    ]


def load_custom_presets(presets_file: Path) -> list[RunConfig]:
    if not presets_file.exists():
        return []
    try:
        raw = json.loads(presets_file.read_text(encoding="utf-8"))
        return [RunConfig.from_dict(item) for item in raw if isinstance(item, dict)]
    except Exception:
        return []


def save_custom_preset(presets_file: Path, cfg: RunConfig) -> list[RunConfig]:
    custom = [c for c in load_custom_presets(presets_file) if c.name != cfg.name]
    custom.append(cfg)
    presets_file.write_text(
        json.dumps([c.to_dict() for c in custom], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return custom


def delete_custom_preset(presets_file: Path, name: str) -> list[RunConfig]:
    custom = [c for c in load_custom_presets(presets_file) if c.name != name]
    presets_file.write_text(
        json.dumps([c.to_dict() for c in custom], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return custom


def list_runs(runs_root: Path) -> list[dict[str, Any]]:
    """Scan runs directory newest-first and load metadata.json entries."""
    if not runs_root.exists():
        return []
    items: list[dict[str, Any]] = []
    for d in sorted(runs_root.iterdir(), key=lambda p: p.name, reverse=True):
        meta_path = d / "metadata.json"
        if d.is_dir() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta.setdefault("run_dir", str(d))
                items.append(meta)
            except Exception:
                continue
    return items
