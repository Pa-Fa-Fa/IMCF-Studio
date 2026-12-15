"""Async FreeFEM++ subprocess runner, structured log parser, and artifact manager."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .anisotropy import analyze_anisotropy
from .edp_generator import generate_edp
from .geometry import validate_geometry
from .models import RunConfig
from .plotting import (
    render_meshes_plot,
    render_slice_plot,
    render_solution_plot,
    render_wulff_plot,
)


def find_freefem() -> Path:
    """Locate FreeFem++.exe on PATH or standard Windows installation directories."""
    for name in ("FreeFem++.exe", "FreeFem++"):
        found = shutil.which(name)
        if found:
            return Path(found)
    candidates = [
        Path(r"C:\Program Files (x86)\FreeFem++\FreeFem++.exe"),
        Path(r"C:\Program Files\FreeFem++\FreeFem++.exe"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "No se encontró FreeFem++.exe en PATH ni en C:\\Program Files (x86)\\FreeFem++."
    )


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return (s[:40] or "run").lower()


def rerender_plots(run_dir: Path, cfg: RunConfig, p_final: float) -> dict[str, Any]:
    """Re-generate PNG/SVG/PDF plots from existing CSV outputs without re-running FreeFEM++."""
    sol_files = render_solution_plot(run_dir, cfg)
    mesh_files = render_meshes_plot(run_dir, cfg.plot)
    slice_res = render_slice_plot(run_dir, cfg, p_final)
    wulff_files = render_wulff_plot(
        cfg.aniso,
        run_dir / "wulff_shape",
        export_svg=cfg.plot.export_svg,
        export_pdf=cfg.plot.export_pdf,
    )
    return {
        "solution_files": sol_files,
        "mesh_files": mesh_files,
        "slice_files": slice_res["files"],
        "err_max_1d": slice_res["err_max_1d"],
        "wulff_files": wulff_files,
    }


async def run_simulation(
    cfg: RunConfig,
    runs_root: Path,
    on_log: Callable[[str], None] | None = None,
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Any]:
    """Run FreeFEM++ asynchronously in a dedicated run folder and export CSV/VTK/plots."""
    ok_geom, geom_msg, clearance, _, _ = validate_geometry(cfg.omega, cfg.e0)
    if not ok_geom:
        raise ValueError(f"Geometría inválida: {geom_msg}")

    aniso_info = analyze_anisotropy(cfg.aniso)
    if not aniso_info["valid"]:
        raise ValueError(f"Anisotropía inválida: {aniso_info['error']}")

    ff_exe = find_freefem()
    runs_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{ts}_{_slugify(cfg.name)}"
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "config.json").write_text(
        json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    edp_code = generate_edp(cfg)
    (run_dir / "solver.edp").write_text(edp_code, encoding="utf-8")

    def emit(msg: str) -> None:
        if on_log is not None:
            on_log(msg)

    emit(f"[INFO] Ejecutando {ff_exe.name} en {run_dir.name} ...")
    proc = await asyncio.create_subprocess_exec(
        str(ff_exe),
        "-nw",
        "-v",
        "0",
        "solver.edp",
        cwd=str(run_dir),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )

    diagnostics: list[dict[str, Any]] = []
    meshes: dict[str, dict[str, int]] = {}
    times: dict[str, float] = {}
    errors: dict[str, float] = {}
    log_lines: list[str] = []
    p_final = float(sorted({float(p) for p in cfg.solver.p_list if float(p) > 1.0}, reverse=True)[-1])
    total_time = 0.0

    async def watch_cancel() -> None:
        if cancel_event is None:
            return
        await cancel_event.wait()
        if proc.returncode is None:
            emit("[WARN] Cancelación solicitada; deteniendo FreeFem++.exe ...")
            proc.kill()

    cancel_task = asyncio.create_task(watch_cancel()) if cancel_event is not None else None

    try:
        assert proc.stdout is not None
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue
            log_lines.append(line)
            emit(line)
            parts = line.split("|")
            tag = parts[0]
            if tag == "[MESH]" and len(parts) >= 4:
                meshes[parts[1]] = {"nv": int(parts[2]), "nt": int(parts[3])}
            elif tag == "[DIAG]" and len(parts) >= 7:
                diagnostics.append(
                    {
                        "phase": parts[1],
                        "p": float(parts[2]),
                        "iters": int(parts[3]),
                        "max_res": float(parts[4]),
                        "converged": parts[5] in {"1", "true", "True"},
                        "nt": int(parts[6]),
                    }
                )
            elif tag == "[TIME]" and len(parts) >= 3:
                times[parts[1]] = float(parts[2])
            elif tag == "[ERR]" and len(parts) >= 3:
                errors[parts[1]] = float(parts[2])
            elif tag == "[DONE]" and len(parts) >= 5:
                p_final = float(parts[1])
                meshes["final"] = {"nv": int(parts[2]), "nt": int(parts[3])}
                total_time = float(parts[4])

        rc = await proc.wait()
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()

    (run_dir / "solver.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Simulación cancelada por el usuario.")
    if rc != 0:
        tail = "\n".join(log_lines[-15:])
        raise RuntimeError(f"FreeFem++.exe terminó con código {rc}.\n{tail}")

    emit("[INFO] Generando gráficas PNG / SVG / PDF ...")
    plot_info = await asyncio.to_thread(rerender_plots, run_dir, cfg, p_final)
    if plot_info["err_max_1d"] is not None:
        errors.setdefault("slice_1d", float(plot_info["err_max_1d"]))

    metadata: dict[str, Any] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "name": cfg.name,
        "timestamp": ts,
        "p_final": p_final,
        "elapsed_s": total_time or sum(times.values()),
        "clearance": clearance,
        "meshes": meshes,
        "times": times,
        "errors": errors,
        "diagnostics": diagnostics,
        "aniso_warnings": aniso_info.get("warnings", []),
        "files": {
            "edp": "solver.edp",
            "config": "config.json",
            "csv_nodes": "solution_nodes.csv",
            "csv_tris": "solution_tris.csv",
            "vtk": "solution.vtu",
            "solution_png": "solution_contours.png",
            "meshes_png": "meshes.png",
            "slice_png": "slice_1d.png",
            "wulff_png": "wulff_shape.png",
        },
        "config": cfg.to_dict(),
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    emit(f"[OK] Completado en {metadata['elapsed_s']:.2f} s ({run_dir.name}).")
    return metadata
