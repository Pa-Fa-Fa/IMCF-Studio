"""Async FreeFEM++ subprocess runner, structured log parser, and artifact manager."""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import matplotlib.tri as mtri
import numpy as np

from .anisotropy import analyze_anisotropy
from .diagnostics import compute_imcf_diagnostics
from .edp_generator import (
    detect_analytic_reference,
    generate_adapt_only_edp,
    generate_edp,
    generate_mesh_only_edp,
)
from .geometry import validate_geometry_multi
from .models import AnisoConfig, RunConfig
from .plotting import (
    exact_moser_u,
    render_convergence_plot,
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


def find_cpp_solver() -> Path | None:
    """Locate compiled native C++ IMCF solver binary if built."""
    exe = Path(__file__).resolve().parent.parent / "cpp_engine" / "imcf_cpp_solver.exe"
    return exe if exe.exists() else None


def _cpp_aniso_args(aniso: AnisoConfig) -> list[str]:
    if aniso.kind == "elliptic":
        return [
            "--aniso", "elliptic",
            "--a", f"{aniso.a:.15g}",
            "--b", f"{aniso.b:.15g}",
            "--theta", f"{aniso.theta_deg:.15g}",
        ]
    if aniso.kind == "crystal_smooth":
        return [
            "--aniso", "crystal_smooth",
            "--n-sides", str(int(aniso.n_sides)),
            "--q", str(int(aniso.q)),
            "--theta", f"{aniso.theta_deg:.15g}",
            "--sigma", f"{aniso.sigma:.15g}",
        ]
    return ["--aniso", "isotropic"]


def _write_vtu_ascii(nodes_csv: Path, tris_csv: Path, vtu_path: Path) -> None:
    """Write standard VTK XML UnstructuredGrid (.vtu) from CSV solution arrays."""
    nodes = np.atleast_2d(np.loadtxt(nodes_csv, delimiter=",", skiprows=1))
    tris = np.atleast_2d(np.loadtxt(tris_csv, delimiter=",", skiprows=1, dtype=int))
    nv = len(nodes)
    nt = len(tris)
    pts_str = "\n".join(f"{r[0]:.15g} {r[1]:.15g} 0" for r in nodes)
    conn_str = "\n".join(f"{t[0]} {t[1]} {t[2]}" for t in tris)
    offsets_str = "\n".join(str(3 * (i + 1)) for i in range(nt))
    types_str = "\n".join("5" for _ in range(nt))
    u_str = "\n".join(f"{r[3]:.15g}" for r in nodes)
    v_str = "\n".join(f"{r[2]:.15g}" for r in nodes)
    vtu_xml = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="{nv}" NumberOfCells="{nt}">
      <PointData Scalars="u">
        <DataArray type="Float64" Name="u" format="ascii">
{u_str}
        </DataArray>
        <DataArray type="Float64" Name="v" format="ascii">
{v_str}
        </DataArray>
      </PointData>
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
{pts_str}
        </DataArray>
      </Points>
      <Cells>
        <DataArray type="Int32" Name="connectivity" format="ascii">
{conn_str}
        </DataArray>
        <DataArray type="Int32" Name="offsets" format="ascii">
{offsets_str}
        </DataArray>
        <DataArray type="UInt8" Name="types" format="ascii">
{types_str}
        </DataArray>
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"""
    vtu_path.write_text(vtu_xml, encoding="utf-8")


def _prepare_adapt_input_dat(nodes_csv: Path, dat_path: Path, p_final: float) -> None:
    """Export space-separated (v, uAdapt) values for FreeFEM++ adapt_only.edp."""
    nodes = np.atleast_2d(np.loadtxt(nodes_csv, delimiter=",", skiprows=1))
    v = nodes[:, 2]
    labels = nodes[:, 4] if nodes.shape[1] >= 5 else np.zeros(len(v))
    free = (labels == 0) & (v > 0.0)
    pos_min = float(np.min(v[free])) if np.any(free) else 1e-12
    pos_min = max(1e-300, pos_min)
    u_cap = (1.0 - p_final) * math.log(pos_min)
    lines: list[str] = []
    for i in range(len(v)):
        lab = int(round(labels[i]))
        if lab == 1:
            vi, uai = 1.0, 0.0
        elif lab == 2:
            vi, uai = 0.0, u_cap
        else:
            vi = min(1.0, max(0.0, float(v[i])))
            uai = min(u_cap, (1.0 - p_final) * math.log(vi)) if vi > 0.0 else u_cap
        lines.append(f"{vi:.15g} {uai:.15g}")
    dat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compute_analytic_max_err(nodes_csv: Path, tris_csv: Path, cfg: RunConfig, p_final: float) -> float | None:
    ref = detect_analytic_reference(cfg)
    if ref is None:
        return None
    nodes = np.atleast_2d(np.loadtxt(nodes_csv, delimiter=",", skiprows=1))
    tris = np.atleast_2d(np.loadtxt(tris_csv, delimiter=",", skiprows=1, dtype=int))
    tri = mtri.Triangulation(nodes[:, 0], nodes[:, 1], tris)
    interp = mtri.LinearTriInterpolator(tri, nodes[:, 3])
    r0d, Rextd = ref["r0_dual"], ref["R_dual"]
    th_rad = math.radians(ref["theta_deg"])
    dx_ax, dy_ax = ref["a"] * math.cos(th_rad), ref["a"] * math.sin(th_rad)
    rd_a = r0d + 0.015 * (Rextd - r0d)
    rd_b = Rextd - 0.033 * (Rextd - r0d)
    rd_grid = np.linspace(rd_a, rd_b, 301)
    u_num = interp(ref["cx"] + rd_grid * dx_ax, ref["cy"] + rd_grid * dy_ax)
    mask = ~np.ma.getmaskarray(u_num)
    if not np.any(mask):
        return None
    u_ex = exact_moser_u(rd_grid[mask], r0d, Rextd, p_final)
    return float(np.max(np.abs(np.asarray(u_num[mask], dtype=float) - u_ex)))


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return (s[:40] or "run").lower()


def rerender_plots(
    run_dir: Path,
    cfg: RunConfig,
    p_final: float,
    iter_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Re-generate PNG/SVG/PDF plots from existing CSV outputs without re-running FreeFEM++."""
    sol_files = render_solution_plot(run_dir, cfg, p_final=p_final)
    mesh_files = render_meshes_plot(run_dir, cfg.plot)
    slice_res = render_slice_plot(run_dir, cfg, p_final)
    wulff_files = render_wulff_plot(
        cfg.aniso,
        run_dir / "wulff_shape",
        export_svg=cfg.plot.export_svg,
        export_pdf=cfg.plot.export_pdf,
    )
    if iter_history is None:
        meta_p = run_dir / "metadata.json"
        if meta_p.exists():
            try:
                iter_history = json.loads(meta_p.read_text(encoding="utf-8")).get("iter_history", [])
            except Exception:
                iter_history = []
    conv_files = render_convergence_plot(
        run_dir,
        iter_history or [],
        export_svg=cfg.plot.export_svg,
        export_pdf=cfg.plot.export_pdf,
    )
    return {
        "solution_files": sol_files,
        "mesh_files": mesh_files,
        "slice_files": slice_res["files"],
        "err_max_1d": slice_res["err_max_1d"],
        "wulff_files": wulff_files,
        "convergence_files": conv_files,
    }


async def run_simulation(
    cfg_input: RunConfig,
    runs_root: Path,
    on_log: Callable[[str], None] | None = None,
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Any]:
    """Run FreeFEM++ asynchronously in a dedicated run folder and export CSV/VTK/plots."""
    # Deep copy and normalize config up front so mid-run UI edits cannot mutate it
    cfg = RunConfig.from_dict(cfg_input.to_dict())
    cfg.solver = cfg.solver.validate_and_normalize()

    ok_geom, geom_msg, clearance, _, _ = validate_geometry_multi(cfg.omega, cfg.all_e0())
    if not ok_geom:
        raise ValueError(f"Geometría inválida: {geom_msg}")

    aniso_info = analyze_anisotropy(cfg.aniso)
    if not aniso_info["valid"]:
        raise ValueError(f"Anisotropía inválida: {aniso_info['error']}")

    ff_exe = find_freefem()
    runs_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_id = f"{ts}_{_slugify(cfg.name)}"
    run_id = base_id
    run_dir = runs_root / run_id
    if run_dir.exists():
        run_id = f"{base_id}_{uuid.uuid4().hex[:6]}"
        run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "config.json").write_text(
        json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    def emit(msg: str) -> None:
        if on_log is not None:
            on_log(msg)

    cpp_exe = find_cpp_solver()
    sv = cfg.solver
    use_u_mode = (sv.formulation == "u_direct") and (sv.p_list[-1] < sv.u_switch_p - 1e-12)
    use_cpp = False
    backend_used = "freefem"
    if sv.backend in {"cpp_double", "cpp_dd"}:
        if cfg.aniso.kind == "symbolic":
            emit("[WARN] Anisotropía simbólica usa FreeFEM++ automáticamente (C++ soporta isotropic/elliptic/crystal_smooth).")
        elif use_u_mode:
            emit("[WARN] Formulación directa u_p usa FreeFEM++ (UMFPACK no simétrico).")
        elif cpp_exe is None:
            emit("[WARN] No se encontró imcf_cpp_solver.exe; ejecutando con FreeFEM++.")
        else:
            use_cpp = True
            backend_used = sv.backend

    diagnostics: list[dict[str, Any]] = []
    iter_history: list[dict[str, Any]] = []
    meshes: dict[str, dict[str, int]] = {}
    times: dict[str, float] = {}
    errors: dict[str, float] = {}
    reg_stats: dict[str, Any] = {}
    log_lines: list[str] = []
    p_final = float(sv.p_list[-1])
    total_cpu_time = 0.0
    saw_done = False

    def parse_structured_line(line: str) -> None:
        nonlocal p_final, total_cpu_time, saw_done, reg_stats
        parts = line.split("|")
        tag = parts[0]
        try:
            if tag == "[MESH]" and len(parts) >= 4:
                meshes[parts[1]] = {"nv": int(parts[2]), "nt": int(parts[3])}
            elif tag == "[ITER]" and len(parts) >= 8:
                iter_history.append(
                    {
                        "phase": parts[1],
                        "p": float(parts[2]),
                        "iter": int(parts[3]),
                        "res_norm": float(parts[4]),
                        "energy": float(parts[5]),
                        "alpha": float(parts[6]),
                        "step_norm": float(parts[7]),
                    }
                )
            elif tag == "[DIAG]" and len(parts) >= 7:
                d_entry: dict[str, Any] = {
                    "phase": parts[1],
                    "p": float(parts[2]),
                    "iters": int(parts[3]),
                    "max_res": float(parts[4]),
                    "converged": parts[5] in {"1", "true", "True"},
                    "nt": int(parts[6]),
                    "stop_reason": parts[7] if len(parts) >= 8 else ("residual_met" if parts[5] in {"1", "true", "True"} else "unknown"),
                }
                if len(parts) >= 9:
                    d_entry["step_norm"] = float(parts[8])
                if len(parts) >= 10:
                    d_entry["energy"] = float(parts[9])
                diagnostics.append(d_entry)
                if d_entry["stop_reason"] == "small_step_high_res":
                    emit(
                        f"[WARN] Fase '{d_entry['phase']}' (p={d_entry['p']}) detuvo por paso pequeño "
                        f"con residuo alto ({d_entry['max_res']:.2e} ≥ {sv.tol:.2e})."
                    )
            elif tag == "[REG]" and len(parts) >= 4:
                reg_stats = {
                    "frac_phi_le_eps": float(parts[1]),
                    "v_min_pos": float(parts[2]),
                    "n_violations": int(parts[3]),
                }
            elif tag == "[TIME]" and len(parts) >= 3:
                times[parts[1]] = float(parts[2])
            elif tag == "[ERR]" and len(parts) >= 3:
                errors[parts[1]] = float(parts[2])
            elif tag == "[DONE]" and len(parts) >= 5:
                saw_done = True
                p_final = float(parts[1])
                meshes["final"] = {"nv": int(parts[2]), "nt": int(parts[3])}
                total_cpu_time += float(parts[4])
        except ValueError as exc:
            emit(f"[WARN] Línea de diagnóstico no parseable ({exc}): {line}")

    async def stream_subproc(cmd: list[str], step_label: str) -> int:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(run_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

        async def watch_cancel() -> None:
            if cancel_event is None:
                return
            await cancel_event.wait()
            if proc.returncode is None:
                emit(f"[WARN] Cancelación solicitada; deteniendo {step_label} ...")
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
                parse_structured_line(line)
            return await proc.wait()
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()

    t_wall0 = time.perf_counter()
    try:
        if not use_cpp:
            edp_code = generate_edp(cfg)
            (run_dir / "solver.edp").write_text(edp_code, encoding="utf-8")
            emit(f"[INFO] Ejecutando {ff_exe.name} en {run_dir.name} ...")
            rc = await stream_subproc([str(ff_exe), "-nw", "-v", "0", "solver.edp"], ff_exe.name)
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Simulación cancelada por el usuario.")
            if rc != 0:
                tail = "\n".join(log_lines[-15:])
                raise RuntimeError(f"FreeFem++.exe terminó con código {rc}.\n{tail}")
            if not saw_done:
                raise RuntimeError("FreeFem++.exe finalizó sin emitir la marca [DONE] completa.")
        else:
            assert cpp_exe is not None
            prec_flag = "dd" if backend_used == "cpp_dd" else "double"
            aniso_args = _cpp_aniso_args(cfg.aniso)
            p_csv_arg = ",".join(f"{p:.12g}" for p in sv.p_list)

            mesh_edp = generate_mesh_only_edp(cfg)
            (run_dir / "mesh_only.edp").write_text(mesh_edp, encoding="utf-8")
            emit(f"[INFO] Generando malla inicial con {ff_exe.name} para motor C++ ({prec_flag}) ...")
            rc = await stream_subproc([str(ff_exe), "-nw", "-v", "0", "mesh_only.edp"], ff_exe.name)
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Simulación cancelada por el usuario.")
            if rc != 0:
                raise RuntimeError(f"FreeFem++.exe (mesh_only) falló con código {rc}.")

            t_init0 = time.perf_counter()
            cpp_init_cmd = [
                str(cpp_exe),
                "--mesh-nodes", "mesh_initial_nodes.csv",
                "--mesh-tris", "mesh_initial_tris.csv",
                "--out-nodes", "solution_nodes.csv",
                "--out-tris", "solution_tris.csv",
                "--phase", "initial",
                "--precision", prec_flag,
                "--p-list", p_csv_arg,
                "--eps", f"{sv.eps:.15g}",
                "--tol", f"{sv.tol:.15g}",
                "--max-iter", str(int(sv.max_iter)),
                "--homotopy", "0",
                *aniso_args,
            ]
            emit(f"[INFO] Resolviendo fase inicial con {cpp_exe.name} (--precision {prec_flag}) ...")
            rc = await stream_subproc(cpp_init_cmd, cpp_exe.name)
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Simulación cancelada por el usuario.")
            if rc != 0:
                raise RuntimeError(f"imcf_cpp_solver.exe falló con código {rc}.")
            times["initial"] = time.perf_counter() - t_init0

            nodes_csv = run_dir / "solution_nodes.csv"
            tris_csv = run_dir / "solution_tris.csv"
            err0 = await asyncio.to_thread(_compute_analytic_max_err, nodes_csv, tris_csv, cfg, p_final)
            if err0 is not None:
                errors["initial"] = err0
                emit(f"[ERR]|initial|{err0:.15g}")

            for ipass in range(1, sv.adapt_passes + 1):
                t_ad0 = time.perf_counter()
                await asyncio.to_thread(_prepare_adapt_input_dat, nodes_csv, run_dir / "adapt_input.dat", p_final)
                adapt_name = f"adapt_{ipass}.edp"
                (run_dir / adapt_name).write_text(generate_adapt_only_edp(cfg, p_final, ipass), encoding="utf-8")
                rc = await stream_subproc([str(ff_exe), "-nw", "-v", "0", adapt_name], ff_exe.name)
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Simulación cancelada por el usuario.")
                if rc != 0:
                    raise RuntimeError(f"FreeFem++.exe ({adapt_name}) falló con código {rc}.")

                cpp_ad_cmd = [
                    str(cpp_exe),
                    "--mesh-nodes", "adapted_nodes.csv",
                    "--mesh-tris", "adapted_tris.csv",
                    "--seed-nodes", "adapted_seed.csv",
                    "--out-nodes", "solution_nodes.csv",
                    "--out-tris", "solution_tris.csv",
                    "--phase", f"adapt_{ipass}",
                    "--precision", prec_flag,
                    "--p-list", f"{p_final:.12g}",
                    "--eps", f"{sv.eps:.15g}",
                    "--tol", f"{sv.tol:.15g}",
                    "--max-iter", str(int(sv.max_iter)),
                    "--homotopy", "1",
                    *aniso_args,
                ]
                emit(f"[INFO] Resolviendo adapt_{ipass} con {cpp_exe.name} (--precision {prec_flag}) ...")
                rc = await stream_subproc(cpp_ad_cmd, cpp_exe.name)
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Simulación cancelada por el usuario.")
                if rc != 0:
                    raise RuntimeError(f"imcf_cpp_solver.exe (adapt_{ipass}) falló con código {rc}.")
                times[f"adapt_{ipass}"] = time.perf_counter() - t_ad0

            if sv.adapt_passes > 0:
                err_f = await asyncio.to_thread(_compute_analytic_max_err, nodes_csv, tris_csv, cfg, p_final)
                if err_f is not None:
                    errors["final"] = err_f
                    emit(f"[ERR]|final|{err_f:.15g}")

            await asyncio.to_thread(_write_vtu_ascii, nodes_csv, tris_csv, run_dir / "solution.vtu")
    finally:
        (run_dir / "solver.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    wall_time_s = time.perf_counter() - t_wall0

    nodes_csv = run_dir / "solution_nodes.csv"
    tris_csv = run_dir / "solution_tris.csv"
    if not nodes_csv.exists() or not tris_csv.exists():
        raise RuntimeError("Faltan los archivos solution_nodes.csv o solution_tris.csv tras ejecutar el solver.")

    emit("[INFO] Calculando diagnósticos geométricos IMCF y generando gráficas ...")
    imcf_diag = await asyncio.to_thread(compute_imcf_diagnostics, nodes_csv, tris_csv, cfg, p_final)
    plot_info = await asyncio.to_thread(rerender_plots, run_dir, cfg, p_final, iter_history)
    if plot_info["err_max_1d"] is not None:
        errors.setdefault("slice_1d", float(plot_info["err_max_1d"]))

    all_converged = bool(diagnostics) and all(bool(d.get("converged", False)) for d in diagnostics)
    solver_cpu_s = total_cpu_time or sum(times.values())

    metadata: dict[str, Any] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "name": cfg.name,
        "timestamp": ts,
        "backend_used": backend_used,
        "p_final": p_final,
        "status": "completed" if all_converged else "completed_with_warnings",
        "all_converged": all_converged,
        "elapsed_s": wall_time_s,
        "wall_time_s": wall_time_s,
        "solver_cpu_s": solver_cpu_s,
        "clearance": clearance,
        "meshes": meshes,
        "times": times,
        "errors": errors,
        "diagnostics": diagnostics,
        "iter_history": iter_history,
        "reg_stats": reg_stats,
        "imcf_diagnostics": imcf_diag,
        "aniso_warnings": aniso_info.get("warnings", []),
        "files": {
            "edp": "solver.edp" if not use_cpp else "mesh_only.edp",
            "config": "config.json",
            "csv_nodes": "solution_nodes.csv",
            "csv_tris": "solution_tris.csv",
            "vtk": "solution.vtu",
            "solution_png": "solution_contours.png",
            "meshes_png": "meshes.png",
            "slice_png": "slice_1d.png",
            "wulff_png": "wulff_shape.png",
            "convergence_png": "convergence.png",
        },
        "config": cfg.to_dict(),
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    status_tag = "[OK]" if all_converged else "[WARN]"
    emit(
        f"{status_tag} Completado en {wall_time_s:.2f} s pared / {solver_cpu_s:.2f} s CPU "
        f"({run_dir.name})."
    )
    return metadata
