"""2D geometry sampling, validation, and FreeFEM++ border generation."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import sympy as sp

from .models import ShapeConfig

_T_SYM = sp.Symbol("t", real=True)
_SAFE_PARAM_LOCALS: dict[str, object] = {
    "t": _T_SYM,
    "pi": sp.pi,
    "E": sp.E,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "Abs": sp.Abs,
}


def _signed_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _compile_parametric(x_expr: str, y_expr: str) -> tuple[sp.Expr, sp.Expr, Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]]:
    try:
        ex = sp.sympify(x_expr, locals=_SAFE_PARAM_LOCALS)
        ey = sp.sympify(y_expr, locals=_SAFE_PARAM_LOCALS)
    except Exception as exc:
        raise ValueError(f"Error al parsear curva paramétrica: {exc}") from exc

    allowed_syms = {_T_SYM}
    if not ex.free_symbols.issubset(allowed_syms) or not ey.free_symbols.issubset(allowed_syms):
        bad = (ex.free_symbols | ey.free_symbols) - allowed_syms
        raise ValueError(f"Variables no permitidas en curva paramétrica (solo 't'): {sorted(str(s) for s in bad)}")

    fx = sp.lambdify(_T_SYM, ex, modules=["numpy"])
    fy = sp.lambdify(_T_SYM, ey, modules=["numpy"])

    def evaluator(t_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xv = np.broadcast_to(np.asarray(fx(t_arr), dtype=float), t_arr.shape).copy()
        yv = np.broadcast_to(np.asarray(fy(t_arr), dtype=float), t_arr.shape).copy()
        return xv, yv

    return ex, ey, evaluator


def _segments_intersect(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> bool:
    """Strict/improper segment intersection test for 2D segments p1-p2 and q1-q2."""
    def orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    # Fast bounding box reject
    if (
        max(p1[0], p2[0]) < min(q1[0], q2[0]) - 1e-12
        or max(q1[0], q2[0]) < min(p1[0], p2[0]) - 1e-12
        or max(p1[1], p2[1]) < min(q1[1], q2[1]) - 1e-12
        or max(q1[1], q2[1]) < min(p1[1], p2[1]) - 1e-12
    ):
        return False

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)

    if (o1 * o2 < -1e-12) and (o3 * o4 < -1e-12):
        return True

    def on_seg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        return (
            min(a[0], b[0]) - 1e-12 <= c[0] <= max(a[0], b[0]) + 1e-12
            and min(a[1], b[1]) - 1e-12 <= c[1] <= max(a[1], b[1]) + 1e-12
        )

    if abs(o1) <= 1e-12 and on_seg(p1, p2, q1):
        return True
    if abs(o2) <= 1e-12 and on_seg(p1, p2, q2):
        return True
    if abs(o3) <= 1e-12 and on_seg(q1, q2, p1):
        return True
    if abs(o4) <= 1e-12 and on_seg(q1, q2, p2):
        return True
    return False


def _has_self_intersection(pts: np.ndarray) -> bool:
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            q1 = pts[j]
            q2 = pts[(j + 1) % n]
            if _segments_intersect(p1, p2, q1, q2):
                return True
    return False


def _sample_polygon_edges(verts: np.ndarray, n_pts: int) -> np.ndarray:
    """Distribute n_pts samples along a closed polygon's edges."""
    m = len(verts)
    nxt = np.roll(verts, -1, axis=0)
    lengths = np.linalg.norm(nxt - verts, axis=1)
    total_len = float(np.sum(lengths))
    if total_len <= 1e-12:
        raise ValueError("Polígono degenerado con perímetro nulo.")
    counts = np.maximum(1, np.round(lengths / total_len * n_pts).astype(int))
    chunks = []
    for k in range(m):
        c = int(counts[k])
        s = np.linspace(0.0, 1.0, c, endpoint=False)[:, None]
        chunks.append(verts[k] * (1.0 - s) + nxt[k] * s)
    return np.vstack(chunks)


def _points_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting check for points strictly inside a closed polygon."""
    x = pts[:, 0][:, None]
    y = pts[:, 1][:, None]
    px1 = poly[:, 0][None, :]
    py1 = poly[:, 1][None, :]
    poly2 = np.roll(poly, -1, axis=0)
    px2 = poly2[:, 0][None, :]
    py2 = poly2[:, 1][None, :]

    cond_y = (py1 > y) != (py2 > y)
    denom = np.where(np.abs(py2 - py1) > 1e-15, py2 - py1, 1e-15)
    x_int = px1 + (y - py1) * (px2 - px1) / denom
    crossings = cond_y & (x < x_int)
    return (np.sum(crossings, axis=1) % 2) == 1


def _min_point_to_polygon_distance(pts: np.ndarray, poly: np.ndarray) -> float:
    """Minimum Euclidean distance from all points in pts to all segments of poly."""
    a = poly[None, :, :]  # (1, M, 2)
    b = np.roll(poly, -1, axis=0)[None, :, :]  # (1, M, 2)
    ab = b - a  # (1, M, 2)
    ab2 = np.sum(ab * ab, axis=2)  # (1, M)
    ab2_safe = np.where(ab2 > 1e-24, ab2, 1.0)
    p = pts[:, None, :]  # (N, 1, 2)
    t = np.sum((p - a) * ab, axis=2) / ab2_safe
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, :, None] * ab
    d2 = np.sum((p - proj) ** 2, axis=2)
    return float(np.sqrt(np.min(d2)))


def _get_ccw_polygon_vertices(shape: ShapeConfig) -> np.ndarray:
    """Return CCW ordered vertices for discrete polygonal shapes."""
    theta = math.radians(shape.theta_deg)
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=float)

    if shape.kind == "rectangle":
        if shape.width <= 0 or shape.height <= 0:
            raise ValueError("El ancho y alto del rectángulo deben ser positivos.")
        hw, hh = 0.5 * shape.width, 0.5 * shape.height
        local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=float)
        return (local @ rot.T) + np.array([shape.cx, shape.cy])

    if shape.kind == "polygon":
        n = int(shape.n_sides)
        if n < 3:
            raise ValueError("Un polígono regular debe tener al menos 3 lados.")
        if shape.r <= 0:
            raise ValueError("El radio del polígono debe ser positivo.")
        ang = theta + 2.0 * np.pi * np.arange(n) / n
        return np.column_stack([shape.cx + shape.r * np.cos(ang), shape.cy + shape.r * np.sin(ang)])

    if shape.kind == "vertices":
        pts = np.asarray(shape.vertices, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            raise ValueError("Se necesitan al menos 3 vértices (x, y) válidos.")
        if not np.all(np.isfinite(pts)):
            raise ValueError("Los vértices contienen valores no finitos.")
        area = _signed_area(pts)
        if abs(area) <= 1e-10:
            raise ValueError("El polígono de vértices tiene área nula (colineal).")
        if area < 0:
            pts = pts[::-1].copy()
        if _has_self_intersection(pts):
            raise ValueError("El polígono definido por vértices se auto-intersecta.")
        return pts

    raise ValueError(f"Tipo no poligonal: {shape.kind}")


def sample_shape(shape: ShapeConfig, n_pts: int = 360) -> np.ndarray:
    """Sample a closed 2D shape boundary as an (N, 2) array oriented counterclockwise."""
    kind = shape.kind
    theta = math.radians(shape.theta_deg)
    c, s = math.cos(theta), math.sin(theta)

    if kind == "disk":
        if shape.r <= 0:
            raise ValueError("El radio del disco debe ser positivo.")
        t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        return np.column_stack([shape.cx + shape.r * np.cos(t), shape.cy + shape.r * np.sin(t)])

    if kind == "ellipse":
        if shape.rx <= 0 or shape.ry <= 0:
            raise ValueError("Los semiejes de la elipse deben ser positivos.")
        t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        lx = shape.rx * np.cos(t)
        ly = shape.ry * np.sin(t)
        return np.column_stack([shape.cx + lx * c - ly * s, shape.cy + lx * s + ly * c])

    if kind in {"rectangle", "polygon", "vertices"}:
        verts = _get_ccw_polygon_vertices(shape)
        return _sample_polygon_edges(verts, n_pts)

    if kind == "smooth_polygon":
        n = int(shape.n_sides)
        if n < 3:
            raise ValueError("El polígono suavizado debe tener al menos 3 lados.")
        if shape.r <= 0:
            raise ValueError("El radio del polígono suavizado debe ser positivo.")
        q = float(shape.q_smooth)
        if q <= 0:
            raise ValueError("La nitidez q_smooth debe ser > 0.")
        phi = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        ang_k = 2.0 * np.pi * np.arange(n)[None, :] / n
        cos_diff = np.cos(phi[:, None] - ang_k)
        mx = np.max(cos_diff, axis=1)
        lse = mx + np.log(np.sum(np.exp(q * (cos_diff - mx[:, None])), axis=1)) / q
        rad = shape.r / lse
        lx = rad * np.cos(phi)
        ly = rad * np.sin(phi)
        return np.column_stack([shape.cx + lx * c - ly * s, shape.cy + lx * s + ly * c])

    if kind == "parametric":
        _, _, evaluator = _compile_parametric(shape.x_expr, shape.y_expr)
        t_end = np.array([0.0, 2.0 * np.pi], dtype=float)
        x_end, y_end = evaluator(t_end)
        if not np.all(np.isfinite(x_end)) or not np.all(np.isfinite(y_end)):
            raise ValueError("La curva paramétrica produce valores no finitos en t=0 o 2*pi.")
        if math.hypot(float(x_end[0] - x_end[1]), float(y_end[0] - y_end[1])) > 1e-3:
            raise ValueError("La curva paramétrica no es cerrada entre t=0 y t=2*pi.")

        t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        xv, yv = evaluator(t)
        if not np.all(np.isfinite(xv)) or not np.all(np.isfinite(yv)):
            raise ValueError("La curva paramétrica produce valores no finitos.")
        pts = np.column_stack([shape.cx + xv, shape.cy + yv])
        area = _signed_area(pts)
        if abs(area) <= 1e-8:
            raise ValueError("La curva paramétrica tiene área nula.")
        if area < 0:
            pts = pts[::-1].copy()
        if _has_self_intersection(pts):
            raise ValueError("La curva paramétrica se auto-intersecta.")
        return pts

    raise ValueError(f"Tipo de forma desconocido: {kind}")


def validate_geometry(
    omega: ShapeConfig,
    e0: ShapeConfig,
    min_clearance_req: float = 0.02,
) -> tuple[bool, str, float, np.ndarray, np.ndarray]:
    """Validate that E_0 and Omega are well-defined and E_0 is strictly inside Omega."""
    try:
        omega_pts = sample_shape(omega, n_pts=360)
    except Exception as exc:
        return False, f"Dominio exterior Ω inválido: {exc}", 0.0, np.empty((0, 2)), np.empty((0, 2))

    try:
        e0_pts = sample_shape(e0, n_pts=240)
    except Exception as exc:
        return False, f"Obstáculo interior E₀ inválido: {exc}", 0.0, omega_pts, np.empty((0, 2))

    # For polygon-like shapes, use exact vertices as well for containment checks
    omega_poly = _get_ccw_polygon_vertices(omega) if omega.kind in {"rectangle", "polygon", "vertices"} else omega_pts
    e0_poly = _get_ccw_polygon_vertices(e0) if e0.kind in {"rectangle", "polygon", "vertices"} else e0_pts

    inside = _points_in_polygon(e0_poly, omega_poly)
    if not bool(np.all(inside)):
        return False, "E₀ sobresale o toca el exterior de Ω (E₀ ⊄ Ω).", 0.0, omega_pts, e0_pts

    # Check if Omega is somehow inside E0 (impossible if all e0_poly inside omega_poly unless overlapping)
    d1 = _min_point_to_polygon_distance(e0_poly, omega_poly)
    d2 = _min_point_to_polygon_distance(omega_poly, e0_poly)
    clearance = min(d1, d2)

    # Check boundary intersections on sampled polylines
    for i in range(len(e0_poly)):
        p1 = e0_poly[i]
        p2 = e0_poly[(i + 1) % len(e0_poly)]
        for j in range(len(omega_poly)):
            q1 = omega_poly[j]
            q2 = omega_poly[(j + 1) % len(omega_poly)]
            if _segments_intersect(p1, p2, q1, q2):
                return False, "Las fronteras ∂E₀ y ∂Ω se cruzan.", 0.0, omega_pts, e0_pts

    if clearance <= min_clearance_req:
        return (
            False,
            f"Margen insuficiente entre ∂E₀ y ∂Ω ({clearance:.4f} ≤ {min_clearance_req:.2f}).",
            clearance,
            omega_pts,
            e0_pts,
        )

    return True, f"Geometría válida (margen mínimo ∂E₀–∂Ω = {clearance:.4f}).", clearance, omega_pts, e0_pts


def _ff_ccode(expr: sp.Expr) -> str:
    code = sp.ccode(expr)
    code = code.replace("fabs(", "abs(").replace("M_PI", "pi")
    return code


def shape_to_freefem_borders(
    shape: ShapeConfig,
    prefix: str,
    label: int,
    total_pts: int,
    is_hole: bool,
) -> tuple[str, str]:
    """Generate FreeFEM++ border declarations and buildmesh expression terms."""
    sign = -1 if is_hole else 1
    kind = shape.kind
    theta = math.radians(shape.theta_deg)
    c, s = math.cos(theta), math.sin(theta)

    if kind == "disk":
        n_seg = max(32, int(total_pts))
        decl = (
            f"border {prefix}Disk(t = 0, 2*pi) {{\n"
            f"    x = ({shape.cx:.12g}) + ({shape.r:.12g})*cos(t);\n"
            f"    y = ({shape.cy:.12g}) + ({shape.r:.12g})*sin(t);\n"
            f"    label = {label};\n"
            f"}}"
        )
        return decl, f"{prefix}Disk({sign * n_seg})"

    if kind == "ellipse":
        n_seg = max(36, int(total_pts))
        decl = (
            f"border {prefix}Ell(t = 0, 2*pi) {{\n"
            f"    real lx = ({shape.rx:.12g})*cos(t);\n"
            f"    real ly = ({shape.ry:.12g})*sin(t);\n"
            f"    x = ({shape.cx:.12g}) + lx*({c:.12g}) - ly*({s:.12g});\n"
            f"    y = ({shape.cy:.12g}) + lx*({s:.12g}) + ly*({c:.12g});\n"
            f"    label = {label};\n"
            f"}}"
        )
        return decl, f"{prefix}Ell({sign * n_seg})"

    if kind == "smooth_polygon":
        n_seg = max(48, int(total_pts))
        n_s = int(shape.n_sides)
        q = float(shape.q_smooth)
        decl = (
            f"border {prefix}SmoothPoly(t = 0, 2*pi) {{\n"
            f"    real mx = -2.0;\n"
            f"    for (int k = 0; k < {n_s}; ++k) {{\n"
            f"        real cd = cos(t - 2.0*pi*k/{n_s}.0);\n"
            f"        if (cd > mx) mx = cd;\n"
            f"    }}\n"
            f"    real sm = 0.0;\n"
            f"    for (int k = 0; k < {n_s}; ++k) {{\n"
            f"        real cd = cos(t - 2.0*pi*k/{n_s}.0);\n"
            f"        sm += exp(({q:.12g})*(cd - mx));\n"
            f"    }}\n"
            f"    real lse = mx + log(sm)/({q:.12g});\n"
            f"    real rad = ({shape.r:.12g}) / lse;\n"
            f"    real lx = rad*cos(t);\n"
            f"    real ly = rad*sin(t);\n"
            f"    x = ({shape.cx:.12g}) + lx*({c:.12g}) - ly*({s:.12g});\n"
            f"    y = ({shape.cy:.12g}) + lx*({s:.12g}) + ly*({c:.12g});\n"
            f"    label = {label};\n"
            f"}}"
        )
        return decl, f"{prefix}SmoothPoly({sign * n_seg})"

    if kind == "parametric":
        n_seg = max(60, int(total_pts))
        ex, ey, evaluator = _compile_parametric(shape.x_expr, shape.y_expr)
        t_chk = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
        xv, yv = evaluator(t_chk)
        area = _signed_area(np.column_stack([xv, yv]))
        if area < 0:
            ex = ex.subs(_T_SYM, 2 * sp.pi - _T_SYM)
            ey = ey.subs(_T_SYM, 2 * sp.pi - _T_SYM)
        cx_expr = _ff_ccode(ex)
        cy_expr = _ff_ccode(ey)
        decl = (
            f"border {prefix}Param(t = 0, 2*pi) {{\n"
            f"    x = ({shape.cx:.12g}) + ({cx_expr});\n"
            f"    y = ({shape.cy:.12g}) + ({cy_expr});\n"
            f"    label = {label};\n"
            f"}}"
        )
        return decl, f"{prefix}Param({sign * n_seg})"

    if kind in {"rectangle", "polygon", "vertices"}:
        verts = _get_ccw_polygon_vertices(shape)
        m = len(verts)
        nxt = np.roll(verts, -1, axis=0)
        lengths = np.linalg.norm(nxt - verts, axis=1)
        tot = float(np.sum(lengths))
        counts = np.maximum(4, np.round(lengths / tot * max(16, int(total_pts))).astype(int))
        decls = []
        terms = []
        for k in range(m):
            x0, y0 = float(verts[k, 0]), float(verts[k, 1])
            dx, dy = float(nxt[k, 0] - x0), float(nxt[k, 1] - y0)
            bname = f"{prefix}E{k}"
            decls.append(
                f"border {bname}(t = 0, 1) {{ x = ({x0:.12g}) + ({dx:.12g})*t; "
                f"y = ({y0:.12g}) + ({dy:.12g})*t; label = {label}; }}"
            )
            terms.append(f"{bname}({sign * int(counts[k])})")
        return "\n".join(decls), " + ".join(terms)

    raise ValueError(f"Tipo de forma desconocido: {kind}")
