"""Regression tests for preset transitions, falsy-zero handling, replot isolation, and p=2 slice."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.models import AnisoConfig, PlotConfig, RunConfig, ShapeConfig, SolverConfig
from core.plotting import exact_moser_u, render_slice_plot, render_solution_plot
from core.presets import builtin_presets, list_runs


def _load_app_ast():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    return app_path, {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


class _FakeControl:
    def __init__(self, value):
        self._value = value
        self.change = lambda *_: None
        self.visible = True

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        if self._value != v:
            self._value = v
            self.change()

    def set_visibility(self, vis: bool) -> None:
        self.visible = vis


def test_all_builtin_preset_transitions_are_exact() -> None:
    app_path, funcs = _load_app_ast()

    def compile_fn(name: str, ctx: dict):
        mod = ast.Module([funcs[name]], type_ignores=[])
        exec(compile(mod, str(app_path), "exec"), ctx)
        return ctx[name]

    presets = builtin_presets()
    assert len(presets) == 8

    shape_keys = (
        "kind_sel cx_in cy_in r_in rx_in ry_in w_in h_in "
        "ns_in th_in qs_in xe_in ye_in verts_in"
    )
    groups = {
        "omega": ("on_any_change", shape_keys),
        "e0": ("on_any_change", shape_keys),
        "aniso": ("on_aniso_change", "an_kind an_a an_b an_th an_ns an_q an_sig an_expr"),
        "solver": (
            "on_solver_change",
            "p_str_in eps_in tol_in max_it_in nbnd_in ninn_in "
            "ad_pass_in ad_err_in ad_hmin_in ad_hmax_in ad_nbvx_in "
            "backend_sel form_sel u_eps_in u_swp_in",
        ),
        "plot": ("on_plot_change", "cmap_in auto_lvl_sw tmin_in tmax_in nc_in slice_ang_in svg_sw pdf_sw"),
    }

    for src in presets:
        for dst in presets:
            state = {"cfg": RunConfig.from_dict(src.to_dict()), "loading": False}
            refs = {}
            env = {
                "RunConfig": RunConfig,
                "ShapeConfig": ShapeConfig,
                "state": state,
                "ui_refs": refs,
                "refresh_previews": lambda: None,
                "math": __import__("math"),
            }
            for helper in ("_num_val", "_int_val", "_vertices_to_text", "_text_to_vertices", "load_config_into_ui"):
                compile_fn(helper, env)

            refs["name"] = _FakeControl(src.name)
            name_cb = compile_fn("on_name_change", env)
            refs["name"].change = lambda: name_cb(type("E", (), {"value": refs["name"].value})())

            for gname, (handler, keys) in groups.items():
                data = getattr(src, gname).to_dict()
                if "vertices" in data:
                    data["vertices"] = env["_vertices_to_text"](data["vertices"])
                if "p_list" in data:
                    data["p_list"] = ", ".join(map(str, data["p_list"]))
                widgets = refs[gname] = {k: _FakeControl(v) for k, v in data.items()}
                ctx = dict(
                    env,
                    prefix=gname,
                    sync_visibility=lambda: None,
                    sync_aniso_vis=lambda: None,
                    sync_plot_vis=lambda: None,
                    center_row=_FakeControl(None),
                    r_in=_FakeControl(None),
                    ell_row=_FakeControl(None),
                    rect_row=_FakeControl(None),
                    poly_row=_FakeControl(None),
                    qs_in=_FakeControl(None),
                    th_in=_FakeControl(None),
                    param_col=_FakeControl(None),
                    verts_in=_FakeControl(None),
                    an_ell_row=_FakeControl(None),
                    an_crys_row=_FakeControl(None),
                    an_th=_FakeControl(None),
                    an_expr=_FakeControl(None),
                    lvl_row=_FakeControl(None),
                    u_mode_row=_FakeControl(None),
                    sync_solver_vis=lambda: None,
                    solver_warn_lbl=type("L", (), {"set_text": lambda *_: None})(),
                    geom_badge=type("L", (), {"set_text": lambda *_: None, "classes": lambda *_, **__: None})(),
                )
                ctx.update(zip(keys.split(), widgets.values(), strict=True))
                cb = compile_fn(handler, ctx)
                for w in widgets.values():
                    w.change = cb
                widgets["sync"] = lambda: None

            env["load_config_into_ui"](dst)
            assert state["cfg"].to_dict() == dst.to_dict(), f"Mismatch in {src.name} -> {dst.name}"


def test_falsy_zero_helper_preserves_zero() -> None:
    app_path, funcs = _load_app_ast()
    ctx: dict = {}
    exec(compile(ast.Module([funcs["_num_val"], funcs["_int_val"]], type_ignores=[]), str(app_path), "exec"), ctx)
    assert ctx["_num_val"](_FakeControl(0.0), 0.1) == 0.0
    assert ctx["_num_val"](_FakeControl(None), 0.1) == 0.1
    assert ctx["_int_val"](_FakeControl(0), 5) == 0
    assert ctx["_int_val"](_FakeControl(None), 5) == 5


def test_p2_analytic_slice_and_p_final_title(tmp_path: Path) -> None:
    # Build minimal synthetic annular mesh for p = 2.0
    r = np.linspace(0.5, 2.0, 81)
    th = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    pts = []
    for rv in r:
        for tv in th:
            pts.append([rv * np.cos(tv), rv * np.sin(tv)])
    xy = np.array(pts)
    n_th = len(th)
    tris = []
    for ir in range(len(r) - 1):
        for it in range(n_th):
            it2 = (it + 1) % n_th
            a = ir * n_th + it
            b = ir * n_th + it2
            c = (ir + 1) * n_th + it
            d = (ir + 1) * n_th + it2
            tris.append([a, b, d])
            tris.append([a, d, c])
    tris_arr = np.array(tris)

    rad = np.hypot(xy[:, 0], xy[:, 1])
    v = np.log(2.0 / rad) / np.log(2.0 / 0.5)
    pos_min = float(np.min(v[v > 0.0]))
    u = -np.log(np.maximum(0.5 * pos_min, v))

    nodes_data = np.column_stack([xy, v, u, np.zeros(len(xy))])
    np.savetxt(tmp_path / "solution_nodes.csv", nodes_data, delimiter=",", header="x,y,v,u,boundary_label", comments="")
    np.savetxt(tmp_path / "solution_tris.csv", tris_arr, delimiter=",", fmt="%d", header="i0,i1,i2", comments="")

    cfg = RunConfig(
        name="Synthetic p=2",
        omega=ShapeConfig(kind="disk", r=2.0),
        e0=ShapeConfig(kind="disk", r=0.5),
        aniso=AnisoConfig(kind="isotropic"),
        solver=SolverConfig(p_list=[2.0]),
        plot=PlotConfig(export_svg=False, export_pdf=False),
    )
    sol = render_solution_plot(tmp_path, cfg, p_final=2.0)
    assert Path(sol[0]).exists()

    sl = render_slice_plot(tmp_path, cfg, p_final=2.0)
    assert sl["err_max_1d"] is not None
    assert np.isfinite(sl["err_max_1d"])
    assert sl["err_max_1d"] < 0.05

    # Check exact_moser_u stability for p -> 1+ (no overflow at p=1.0005)
    val_extreme = exact_moser_u(np.array([0.8, 1.5]), 0.5, 2.0, 1.0005)
    assert np.all(np.isfinite(val_extreme))


def test_list_runs_overrides_stale_run_dir(tmp_path: Path) -> None:
    rdir = tmp_path / "20261215_000001_test"
    rdir.mkdir()
    (rdir / "metadata.json").write_text(
        json.dumps({"run_id": "20261215_000001_test", "run_dir": "C:/nonexistent/old/path"}),
        encoding="utf-8",
    )
    items = list_runs(tmp_path)
    assert len(items) == 1
    assert items[0]["run_dir"] == str(rdir)
