"""Automated convergence sweeps over mesh resolution (h), Moser exponent (p), and regularization (eps)."""

from __future__ import annotations

import asyncio
import csv
import json
import math
from pathlib import Path
from typing import Any, Callable

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from .models import RunConfig, normalize_p_list
from .runner import run_simulation


def _render_sweep_plot(
    out_base: Path,
    sweep_param: str,
    rows: list[dict[str, Any]],
    export_pdf: bool = False,
) -> list[str]:
    if not rows:
        return []
    fig = Figure(figsize=(8.0, 4.6))
    ax = fig.add_subplot(111)

    if sweep_param == "mesh":
        xs = [1.0 / math.sqrt(max(1, int(r["nt"]))) for r in rows]
        errs = [r["err_analytic"] for r in rows]
        valid = [(x, e) for x, e in zip(xs, errs) if e is not None and e > 0]
        if valid:
            vx, vy = zip(*valid)
            ax.loglog(vx, vy, "o-", lw=2.0, color="#1d4ed8", label="Error máximo analítico $L^\\infty$")
            if len(valid) >= 2:
                slope = float(np.polyfit(np.log(vx), np.log(vy), 1)[0])
                ax.set_title(f"Barrido de malla $h$ — orden empírico $\\approx {slope:.2f}$", fontsize=11, fontweight="bold")
            else:
                ax.set_title("Barrido de malla $h$", fontsize=11, fontweight="bold")
            ax.set_xlabel("$h_{\\mathrm{eff}} = N_T^{-1/2}$ (log)")
            ax.set_ylabel("Error máximo $|u_h - u_{\\mathrm{ex}}|$ (log)")
        else:
            p_vals = [r["max_ratio_to_bound"] for r in rows]
            ax.semilogx(xs, p_vals, "s-", lw=2.0, color="#0d9488", label="$\\max_t P_\\Phi(\\{u_p < t\\}) / (e^t P_\\Phi(E_0))$")
            ax.axhline(1.0, color="#64748b", ls="--", lw=1.0)
            ax.set_title("Barrido de malla $h$ — cota isoperimétrica $P_\\Phi$", fontsize=11, fontweight="bold")
            ax.set_xlabel("$h_{\\mathrm{eff}} = N_T^{-1/2}$")
            ax.set_ylabel("Ratio $P_\\Phi / (e^t P_\\Phi(E_0))$")
    else:
        xs = [float(r["param_value"]) for r in rows]
        errs = [r["err_analytic"] for r in rows]
        valid = [(x, e) for x, e in zip(xs, errs) if e is not None and e > 0]
        if valid:
            vx, vy = zip(*valid)
            if sweep_param == "eps":
                ax.loglog(vx, vy, "o-", lw=2.0, color="#1d4ed8", label="Error analítico $L^\\infty$")
            else:
                ax.plot(vx, vy, "o-", lw=2.0, color="#1d4ed8", label="Error analítico $L^\\infty$")
            ax.set_ylabel("Error máximo")
        else:
            fracs = [100.0 * float(r["frac_phi_le_eps"]) for r in rows]
            if sweep_param == "eps":
                ax.semilogx(xs, fracs, "o-", lw=2.0, color="#dc2626", label="Área $\\Phi(\\nabla v) \\le \\varepsilon$ (%)")
            else:
                ax.plot(xs, fracs, "o-", lw=2.0, color="#dc2626", label="Área $\\Phi(\\nabla v) \\le \\varepsilon$ (%)")
            ax.set_ylabel("Área regularizada (%)")
        ax.set_xlabel(f"Parámetro '{sweep_param}'")
        ax.set_title(f"Barrido en '{sweep_param}'", fontsize=11, fontweight="bold")

    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    saved: list[str] = []
    FigureCanvasAgg(fig)
    png_p = out_base.with_suffix(".png")
    fig.savefig(png_p, dpi=180, bbox_inches="tight")
    saved.append(png_p.name)
    if export_pdf:
        pdf_p = out_base.with_suffix(".pdf")
        fig.savefig(pdf_p, bbox_inches="tight")
        saved.append(pdf_p.name)
    return saved


async def run_convergence_sweep(
    base_cfg: RunConfig,
    sweep_param: str,
    values: list[float],
    runs_root: Path,
    on_log: Callable[[str], None] | None = None,
    cancel_event: asyncio.Event | None = None,
) -> dict[str, Any]:
    """Execute a parameter sweep in ('mesh', 'p', 'eps') and return CSV/plot/rates."""
    if sweep_param not in {"mesh", "p", "eps"}:
        raise ValueError(f"Parámetro de barrido no válido: {sweep_param}")
    clean_vals = [float(v) for v in values]
    if not clean_vals:
        raise ValueError("La lista de valores del barrido está vacía.")

    sweep_dir = runs_root / f"sweep_{sweep_param}"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    sub_runs_dir = sweep_dir / "cases"
    sub_runs_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    base_sv = base_cfg.solver.validate_and_normalize()

    for idx, val in enumerate(clean_vals):
        if cancel_event is not None and cancel_event.is_set():
            break
        cfg_k = RunConfig.from_dict(base_cfg.to_dict())
        cfg_k.name = f"{base_cfg.name} [{sweep_param}={val:g}]"
        sv = cfg_k.solver
        if sweep_param == "mesh":
            scale = max(0.25, float(val) / max(12.0, float(base_sv.nbnd)))
            sv.nbnd = max(16, int(round(val)))
            sv.n_inner = max(16, int(round(base_sv.n_inner * scale)))
            sv.adapt_hmax = max(1e-4, base_sv.adapt_hmax / scale)
            sv.adapt_hmin = max(1e-5, min(sv.adapt_hmax * 0.5, base_sv.adapt_hmin / scale))
            sv.adapt_nbvx = max(1500, int(round(base_sv.adapt_nbvx * scale * scale)))
        elif sweep_param == "p":
            if val <= 1.0 or val > 2.0:
                raise ValueError(f"Valor de p fuera de (1, 2]: {val}")
            chain = [p for p in [2.0, 1.5, 1.25, 1.15] if p > val + 1e-6] + [val]
            sv.p_list = normalize_p_list(chain)
        elif sweep_param == "eps":
            if val <= 0.0:
                raise ValueError(f"Valor de ε debe ser > 0: {val}")
            sv.eps = val

        if on_log is not None:
            on_log(f"[SWEEP {idx + 1}/{len(clean_vals)}] {sweep_param}={val:g} ...")

        meta = await run_simulation(cfg_k, sub_runs_dir, on_log=on_log, cancel_event=cancel_event)
        m_fin = meta["meshes"].get("final", {})
        errs = meta.get("errors", {})
        err_ana = errs.get("final", errs.get("initial"))
        imcf_d = meta.get("imcf_diagnostics", {})
        reg_s = meta.get("reg_stats", {})
        rows.append(
            {
                "param": sweep_param,
                "param_value": float(val),
                "run_id": meta["run_id"],
                "nv": int(m_fin.get("nv", 0)),
                "nt": int(m_fin.get("nt", 0)),
                "p_final": float(meta["p_final"]),
                "err_analytic": float(err_ana) if err_ana is not None else None,
                "err_1d": float(errs["slice_1d"]) if "slice_1d" in errs else None,
                "p_phi_e0": float(imcf_d.get("p_phi_e0", 0.0)),
                "max_ratio_to_bound": float(imcf_d.get("max_ratio_to_bound", 0.0)),
                "frac_phi_le_eps": float(reg_s.get("frac_phi_le_eps", 0.0)),
                "all_converged": bool(meta.get("all_converged", False)),
                "wall_time_s": float(meta.get("wall_time_s", 0.0)),
            }
        )

    csv_path = sweep_dir / "sweep_results.csv"
    fieldnames = [
        "param",
        "param_value",
        "run_id",
        "nv",
        "nt",
        "p_final",
        "err_analytic",
        "err_1d",
        "p_phi_e0",
        "max_ratio_to_bound",
        "frac_phi_le_eps",
        "all_converged",
        "wall_time_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    plot_files = await asyncio.to_thread(
        _render_sweep_plot,
        sweep_dir / "sweep_convergence",
        sweep_param,
        rows,
        base_cfg.plot.export_pdf,
    )
    summary = {
        "sweep_dir": str(sweep_dir),
        "sweep_param": sweep_param,
        "csv_path": str(csv_path),
        "plot_png": str(sweep_dir / "sweep_convergence.png") if plot_files else "",
        "rows": rows,
    }
    (sweep_dir / "sweep_metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary
