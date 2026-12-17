"""Anisotropy validation, Wulff shape computation, and SymPy -> FreeFEM++ codegen."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
import sympy as sp

from .models import AnisoConfig
from .safe_expr import ff_ccode, safe_parse_expr

_G1 = sp.Symbol("g1", real=True)
_G2 = sp.Symbol("g2", real=True)


def _is_polygon_convex(pts: np.ndarray) -> bool:
    if len(pts) < 3:
        return False
    d = np.roll(pts, -1, axis=0) - pts
    cross = d[:, 0] * np.roll(d[:, 1], -1) - d[:, 1] * np.roll(d[:, 0], -1)
    scale = max(float(np.max(np.sum(d * d, axis=1))), 1e-12)
    return bool(np.min(cross) >= -1e-7 * scale)


@lru_cache(maxsize=64)
def _compile_symbolic_anisotropy_cached(expr_str: str) -> dict[str, Any]:
    phi = safe_parse_expr(expr_str, {"g1": _G1, "g2": _G2})

    # Rewrite Abs(u) -> Piecewise((u, u >= 0), (-u, True)) before differentiating
    # so SymPy avoids 1/Abs(g) singularities and incorrect Eq(g, 0) second-derivative branches.
    phi_work = phi.replace(sp.Abs, lambda a: sp.Piecewise((a, a >= 0), (-a, True)))
    f_expr = sp.Rational(1, 2) * phi_work**2
    phi2_expr = sp.simplify(phi_work**2)
    gf1 = sp.simplify(sp.diff(f_expr, _G1))
    gf2 = sp.simplify(sp.diff(f_expr, _G2))
    h11 = sp.simplify(sp.diff(gf1, _G1))
    h12 = sp.simplify(sp.diff(gf1, _G2))
    h22 = sp.simplify(sp.diff(gf2, _G2))

    has_piecewise = any(
        e.has(sp.Piecewise)
        for e in (phi2_expr, gf1, gf2, h11, h12, h22)
    )

    try:
        phi_fn = sp.lambdify((_G1, _G2), phi, modules=["numpy"])
        gf_fn = sp.lambdify((_G1, _G2), (gf1, gf2), modules=["numpy"])
        hess_fn = sp.lambdify((_G1, _G2), (h11, h12, h22), modules=["numpy"])
    except Exception as exc:
        raise ValueError(
            "La expresión Φ o su Hessiana presenta una singularidad o no es evaluable en S¹; "
            "añade regularización suave + σ²*(g1**2 + g2**2)."
        ) from exc

    # 144 angles (2.5° steps) include exact coordinate axes 0, 90, 180, 270 deg
    ang = np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False)
    u1 = np.cos(ang)
    u2 = np.sin(ang)

    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = np.broadcast_to(np.asarray(phi_fn(u1, u2), dtype=float), ang.shape).copy()
            vals2 = np.broadcast_to(np.asarray(phi_fn(2.0 * u1, 2.0 * u2), dtype=float), ang.shape).copy()
            vals_half = np.broadcast_to(np.asarray(phi_fn(0.5 * u1, 0.5 * u2), dtype=float), ang.shape).copy()
            vals_neg = np.broadcast_to(np.asarray(phi_fn(-u1, -u2), dtype=float), ang.shape).copy()
            g1v, g2v = gf_fn(u1, u2)
            g1v = np.broadcast_to(np.asarray(g1v, dtype=float), ang.shape).copy()
            g2v = np.broadcast_to(np.asarray(g2v, dtype=float), ang.shape).copy()
            e11, e12, e22 = hess_fn(u1, u2)
            e11 = np.broadcast_to(np.asarray(e11, dtype=float), ang.shape).copy()
            e12 = np.broadcast_to(np.asarray(e12, dtype=float), ang.shape).copy()
            e22 = np.broadcast_to(np.asarray(e22, dtype=float), ang.shape).copy()
    except (KeyError, ZeroDivisionError, TypeError, ValueError) as exc:
        raise ValueError(
            "La expresión Φ o sus derivadas producen una singularidad (división por cero o ∞) sobre S¹; "
            "añade regularización suave + σ²*(g1**2 + g2**2)."
        ) from exc

    if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
        raise ValueError("Φ(g1, g2) debe ser finita y estrictamente positiva sobre S¹.")

    if not (np.all(np.isfinite(g1v)) and np.all(np.isfinite(g2v))):
        raise ValueError("El gradiente ∇(Φ²/2) produce valores no finitos sobre S¹.")

    if not (np.all(np.isfinite(e11)) and np.all(np.isfinite(e12)) and np.all(np.isfinite(e22))):
        raise ValueError("La Hessiana D²(Φ²/2) produce valores no finitos sobre S¹ (falta regularidad C²).")

    hom_err_2 = float(np.max(np.abs(vals2 - 2.0 * vals) / np.maximum(1.0, vals)))
    hom_err_h = float(np.max(np.abs(vals_half - 0.5 * vals) / np.maximum(1.0, vals)))
    hom_err = max(hom_err_2, hom_err_h)
    if hom_err > 1e-6:
        raise ValueError(
            f"Φ no es positivamente 1-homogénea (error relativo {hom_err:.2e} > 1e-6). "
            "El flujo anisótropo y la homogeneidad de Euler exigen Φ(λg) = λΦ(g) para λ > 0."
        )

    # Check C^1 / C^2 consistency on S^1 via centered finite differences (catches |g1|+|g2| kinks)
    h_fd = 1e-5
    with np.errstate(divide="ignore", invalid="ignore"):
        f_px = 0.5 * np.asarray(phi_fn(u1 + h_fd, u2), dtype=float) ** 2
        f_mx = 0.5 * np.asarray(phi_fn(u1 - h_fd, u2), dtype=float) ** 2
        f_py = 0.5 * np.asarray(phi_fn(u1, u2 + h_fd), dtype=float) ** 2
        f_my = 0.5 * np.asarray(phi_fn(u1, u2 - h_fd), dtype=float) ** 2
        gf_px = gf_fn(u1 + h_fd, u2)
        gf_mx = gf_fn(u1 - h_fd, u2)
        gf_py = gf_fn(u1, u2 + h_fd)
        gf_my = gf_fn(u1, u2 - h_fd)
    fd_g1 = (f_px - f_mx) / (2.0 * h_fd)
    fd_g2 = (f_py - f_my) / (2.0 * h_fd)
    fd_h11 = (np.asarray(gf_px[0], dtype=float) - np.asarray(gf_mx[0], dtype=float)) / (2.0 * h_fd)
    fd_h12 = (np.asarray(gf_py[0], dtype=float) - np.asarray(gf_my[0], dtype=float)) / (2.0 * h_fd)
    fd_h22 = (np.asarray(gf_py[1], dtype=float) - np.asarray(gf_my[1], dtype=float)) / (2.0 * h_fd)

    grad_scale = max(float(np.max(np.hypot(g1v, g2v))), 1.0)
    hess_scale = max(float(np.max(np.abs(e11) + np.abs(e22))), 1.0)
    grad_fd_err = max(float(np.max(np.abs(g1v - fd_g1))), float(np.max(np.abs(g2v - fd_g2)))) / grad_scale
    hess_fd_err = max(
        float(np.max(np.abs(e11 - fd_h11))),
        float(np.max(np.abs(e12 - fd_h12))),
        float(np.max(np.abs(e22 - fd_h22))),
    ) / hess_scale
    if grad_fd_err > 1e-3 or hess_fd_err > 1e-2:
        raise ValueError(
            "Φ no es suficientemente diferenciable (C²) sobre S¹ (discontinuidad o salto en derivadas); "
            "suaviza las esquinas añadiendo + σ²*(g1**2 + g2**2)."
        )

    # Check Euler identities on S^1: g . DF = Phi^2 and D^2 F g = DF
    euler1_err = float(np.max(np.abs(u1 * g1v + u2 * g2v - vals**2)) / max(float(np.max(vals**2)), 1.0))
    euler2_err = max(
        float(np.max(np.abs(e11 * u1 + e12 * u2 - g1v))),
        float(np.max(np.abs(e12 * u1 + e22 * u2 - g2v))),
    ) / grad_scale
    if euler1_err > 1e-5 or euler2_err > 1e-5:
        raise ValueError(
            f"La expresión incumple las identidades de homogeneidad de Euler en S¹ "
            f"(err1={euler1_err:.2e}, err2={euler2_err:.2e})."
        )

    tr = e11 + e22
    disc = np.sqrt(np.maximum(0.0, (e11 - e22) ** 2 + 4.0 * e12**2))
    lam_min = float(np.min(0.5 * (tr - disc)))
    if lam_min <= 0.0:
        raise ValueError(
            f"D²(Φ²/2) no es uniformemente definida positiva (λ_min = {lam_min:.2e} ≤ 0). "
            "Añade regularización + σ²*(g1**2 + g2**2) para satisfacer (H3)."
        )

    sym_err = float(np.max(np.abs(vals_neg - vals) / np.maximum(1.0, vals)))
    asymmetric = sym_err > 1e-6

    warnings: list[str] = []
    if asymmetric:
        warnings.append(
            f"Φ es asimétrica (diferencia Φ(-g) vs Φ(g): {sym_err:.2e}); "
            "el solver evaluará Φ(-∇v) conforme a la orientación exterior del flujo."
        )
    if lam_min < 1e-4:
        warnings.append(f"Elipticidad débil detectada (λ_min = {lam_min:.2e}); considera aumentar σ.")

    # Wulff shape boundary via Cahn-Hoffman: grad(Phi) = grad(F) / Phi on S^1
    ang_w = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    wu1 = np.cos(ang_w)
    wu2 = np.sin(ang_w)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_phi = np.broadcast_to(np.asarray(phi_fn(wu1, wu2), dtype=float), ang_w.shape).copy()
        wg1, wg2 = gf_fn(wu1, wu2)
        wg1 = np.broadcast_to(np.asarray(wg1, dtype=float), ang_w.shape).copy()
        wg2 = np.broadcast_to(np.asarray(wg2, dtype=float), ang_w.shape).copy()
    wulff = np.column_stack([wg1 / w_phi, wg2 / w_phi])
    if not np.all(np.isfinite(wulff)) or not _is_polygon_convex(wulff):
        raise ValueError("La Forma de Wulff resultante no es finita o no es convexa.")

    # Prepare C++ expressions (avoid CSE when Piecewise is present so branches never evaluate invalid domains)
    exprs = [phi2_expr, gf1, gf2, h11, h12, h22]
    if has_piecewise:
        cse_repl_code: list[tuple[str, str]] = []
        red_code = [ff_ccode(e) for e in exprs]
    else:
        cse_repl, cse_red = sp.cse(exprs, symbols=sp.numbered_symbols("cs"))
        cse_repl_code = [(str(sym), ff_ccode(sub)) for sym, sub in cse_repl]
        red_code = [ff_ccode(e) for e in cse_red]
        for sym, code in cse_repl_code:
            if "==" in code or "&&" in code or "||" in code:
                raise ValueError("Subexpresión booleana incompatible generada en CSE.")

    return {
        "valid": True,
        "error": "",
        "warnings": warnings,
        "lam_min": lam_min,
        "hom_err": hom_err,
        "sym_err": sym_err,
        "asymmetric": asymmetric,
        "wulff_pts": wulff,
        "phi_s1": w_phi,
        "cse_repl_code": cse_repl_code,
        "red_code": red_code,
    }


def _compile_symbolic_anisotropy(expr_str: str) -> dict[str, Any]:
    res = _compile_symbolic_anisotropy_cached((expr_str or "").strip())
    out = dict(res)
    out["warnings"] = list(res["warnings"])
    out["wulff_pts"] = res["wulff_pts"].copy()
    out["phi_s1"] = res["phi_s1"].copy()
    return out


def eval_aniso_s1(aniso: AnisoConfig, theta_rad: np.ndarray) -> np.ndarray:
    """Evaluate Phi(cos(theta), sin(theta)) on an arbitrary angular grid."""
    u1 = np.cos(theta_rad)
    u2 = np.sin(theta_rad)
    if aniso.kind == "isotropic":
        return np.ones_like(theta_rad, dtype=float)
    if aniso.kind == "elliptic":
        th = math.radians(aniso.theta_deg)
        c, s = math.cos(th), math.sin(th)
        a2, b2 = aniso.a**2, aniso.b**2
        a11 = a2 * c * c + b2 * s * s
        a12 = (a2 - b2) * c * s
        a22 = a2 * s * s + b2 * c * c
        return np.sqrt(a11 * u1**2 + 2.0 * a12 * u1 * u2 + a22 * u2**2)
    if aniso.kind == "crystal_smooth":
        m = int(aniso.n_sides) // 2
        q = int(aniso.q)
        sig2 = float(aniso.sigma) ** 2
        th = math.radians(aniso.theta_deg)
        ang_k = th + np.pi * np.arange(m) / m
        lk = u1[:, None] * np.cos(ang_k)[None, :] + u2[:, None] * np.sin(ang_k)[None, :]
        G = np.sum(lk**q, axis=1)
        return np.sqrt(G ** (2.0 / q) + sig2)
    if aniso.kind == "symbolic":
        phi = safe_parse_expr(aniso.expr, {"g1": _G1, "g2": _G2})
        phi_fn = sp.lambdify((_G1, _G2), phi, modules=["numpy"])
        return np.broadcast_to(np.asarray(phi_fn(u1, u2), dtype=float), theta_rad.shape).copy()
    raise ValueError(f"Tipo de anisotropía desconocido: {aniso.kind}")


def anisotropy_inline_snippets(aniso: AnisoConfig) -> dict[str, str]:
    """Return high-speed inlined FreeFEM++ code snippets for element loops.

    Requires local scalar variables ``gx, gy`` (input) and ``twoF, g2F1, g2F2,
    hf11, hf12, hf22`` (output) to already exist in the caller's scope.
    ``energy_body`` only computes ``twoF``.
    """
    if aniso.kind == "isotropic":
        return {
            "pre_decl": "",
            "body": (
                "twoF = gx*gx + gy*gy;\n"
                "        g2F1 = 2.0 * gx; g2F2 = 2.0 * gy;\n"
                "        hf11 = 1.0; hf12 = 0.0; hf22 = 1.0;"
            ),
            "energy_body": "twoF = gx*gx + gy*gy;",
        }

    if aniso.kind == "elliptic":
        th = math.radians(aniso.theta_deg)
        c, s = math.cos(th), math.sin(th)
        a2, b2 = aniso.a**2, aniso.b**2
        a11 = a2 * c * c + b2 * s * s
        a12 = (a2 - b2) * c * s
        a22 = a2 * s * s + b2 * c * c
        pre = f"real anisoA11 = {a11:.15g}, anisoA12 = {a12:.15g}, anisoA22 = {a22:.15g};"
        return {
            "pre_decl": pre,
            "body": (
                "twoF = anisoA11*gx*gx + 2.0*anisoA12*gx*gy + anisoA22*gy*gy;\n"
                "        g2F1 = 2.0 * (anisoA11*gx + anisoA12*gy);\n"
                "        g2F2 = 2.0 * (anisoA12*gx + anisoA22*gy);\n"
                "        hf11 = anisoA11; hf12 = anisoA12; hf22 = anisoA22;"
            ),
            "energy_body": "twoF = anisoA11*gx*gx + 2.0*anisoA12*gx*gy + anisoA22*gy*gy;",
        }

    if aniso.kind == "crystal_smooth":
        m = int(aniso.n_sides) // 2
        q = int(aniso.q)
        sig2 = float(aniso.sigma) ** 2
        th = math.radians(aniso.theta_deg)
        cks = ", ".join(f"{math.cos(th + math.pi * k / m):.15g}" for k in range(m))
        sks = ", ".join(f"{math.sin(th + math.pi * k / m):.15g}" for k in range(m))
        pre = f"real[int] hexC = [{cks}];\nreal[int] hexS = [{sks}];"
        body = f"""{{
            real scale = max(abs(gx), abs(gy));
            real r2 = 0.0, rho = 0.0, gh1 = 1.0, gh2 = 0.0;
            if (scale > 1e-150) {{
                real sx = gx / scale, sy = gy / scale;
                real nrm = sqrt(sx*sx + sy*sy);
                rho = scale * nrm; r2 = rho * rho;
                gh1 = sx / nrm; gh2 = sy / nrm;
            }}
            real G = 0.0, d1 = 0.0, d2 = 0.0, h011 = 0.0, h012 = 0.0, h022 = 0.0;
            for (int k = 0; k < {m}; ++k) {{
                real ck = hexC[k], sk = hexS[k];
                real l = ck*gh1 + sk*gh2;
                real lm2 = pow(abs(l), {q - 2});
                real lm1 = lm2 * l;
                real lq  = lm1 * l;
                G += lq; d1 += lm1 * ck; d2 += lm1 * sk;
                h011 += lm2 * ck * ck; h012 += lm2 * ck * sk; h022 += lm2 * sk * sk;
            }}
            real exp2 = 2.0 / {q}.0;
            real powG2 = pow(G, exp2), powGA = pow(G, exp2 - 1.0), powGB = pow(G, exp2 - 2.0);
            real sig2 = {sig2:.15g};
            twoF = r2 * (powG2 + sig2);
            g2F1 = 2.0 * rho * (powGA * d1 + sig2 * gh1);
            g2F2 = 2.0 * rho * (powGA * d2 + sig2 * gh2);
            hf11 = ({q} - 1.0) * powGA * h011 + (2.0 - {q}.0) * powGB * d1 * d1 + sig2;
            hf12 = ({q} - 1.0) * powGA * h012 + (2.0 - {q}.0) * powGB * d1 * d2;
            hf22 = ({q} - 1.0) * powGA * h022 + (2.0 - {q}.0) * powGB * d2 * d2 + sig2;
        }}"""
        ebody = f"""{{
            real scale = max(abs(gx), abs(gy));
            real r2 = 0.0, gh1 = 1.0, gh2 = 0.0;
            if (scale > 1e-150) {{
                real sx = gx / scale, sy = gy / scale;
                real nrm = sqrt(sx*sx + sy*sy);
                real rho = scale * nrm; r2 = rho * rho;
                gh1 = sx / nrm; gh2 = sy / nrm;
            }}
            real G = 0.0;
            for (int k = 0; k < {m}; ++k) {{
                real l = hexC[k]*gh1 + hexS[k]*gh2;
                G += pow(abs(l), {q});
            }}
            twoF = r2 * (pow(G, 2.0 / {q}.0) + {sig2:.15g});
        }}"""
        return {"pre_decl": pre, "body": body, "energy_body": ebody}

    if aniso.kind == "symbolic":
        info = _compile_symbolic_anisotropy(aniso.expr)
        cse_lines = "\n            ".join(
            f"real {sym} = {code};" for sym, code in info["cse_repl_code"]
        )
        red = info["red_code"]
        asym_sign = "-" if info.get("asymmetric", False) else ""
        g1_assign = f"{asym_sign}(sx / nrm)"
        g2_assign = f"{asym_sign}(sy / nrm)"
        g_zero1 = f"{asym_sign}1.0"
        grad_sign = -2.0 if info.get("asymmetric", False) else 2.0
        body = f"""{{
            real scale = max(abs(gx), abs(gy));
            real r2 = 0.0, rho = 0.0, g1 = {g_zero1}, g2 = 0.0;
            if (scale > 1e-150) {{
                real sx = gx / scale, sy = gy / scale;
                real nrm = sqrt(sx*sx + sy*sy);
                rho = scale * nrm; r2 = rho * rho;
                g1 = {g1_assign}; g2 = {g2_assign};
            }}
            {cse_lines}
            real phi2Hat = {red[0]};
            real gf1Hat  = {red[1]};
            real gf2Hat  = {red[2]};
            twoF = r2 * phi2Hat;
            g2F1 = ({grad_sign}) * rho * gf1Hat;
            g2F2 = ({grad_sign}) * rho * gf2Hat;
            hf11 = {red[3]}; hf12 = {red[4]}; hf22 = {red[5]};
        }}"""
        return {"pre_decl": "", "body": body, "energy_body": body}

    raise ValueError(f"Tipo de anisotropía desconocido: {aniso.kind}")


def analyze_anisotropy(aniso: AnisoConfig) -> dict[str, Any]:
    """Validate anisotropy config, compute Wulff shape (360, 2) and Phi(S^1), and return diagnostics."""
    t = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    u1, u2 = np.cos(t), np.sin(t)

    if aniso.kind == "isotropic":
        wulff = np.column_stack([u1, u2])
        return {
            "valid": True,
            "error": "",
            "warnings": [],
            "lam_min": 1.0,
            "asymmetric": False,
            "wulff_pts": wulff,
            "phi_s1": np.ones_like(t),
        }

    if aniso.kind == "elliptic":
        if aniso.a <= 0 or aniso.b <= 0:
            return {
                "valid": False,
                "error": "Los parámetros a y b deben ser > 0.",
                "warnings": [],
                "asymmetric": False,
                "wulff_pts": np.empty((0, 2)),
                "phi_s1": np.empty((0,)),
            }
        th = math.radians(aniso.theta_deg)
        c, s = math.cos(th), math.sin(th)
        a2, b2 = aniso.a**2, aniso.b**2
        a11 = a2 * c * c + b2 * s * s
        a12 = (a2 - b2) * c * s
        a22 = a2 * s * s + b2 * c * c
        phi = np.sqrt(a11 * u1**2 + 2.0 * a12 * u1 * u2 + a22 * u2**2)
        wx = (a11 * u1 + a12 * u2) / phi
        wy = (a12 * u1 + a22 * u2) / phi
        return {
            "valid": True,
            "error": "",
            "warnings": [],
            "lam_min": min(a2, b2),
            "asymmetric": False,
            "wulff_pts": np.column_stack([wx, wy]),
            "phi_s1": phi,
        }

    if aniso.kind == "crystal_smooth":
        n_sides = int(aniso.n_sides)
        q = int(aniso.q)
        sig = float(aniso.sigma)
        if n_sides < 4 or n_sides % 2 != 0:
            return {
                "valid": False,
                "error": "El cristal simétrico requiere un número par de caras >= 4 (ej. 4, 6, 8).",
                "warnings": [],
                "asymmetric": False,
                "wulff_pts": np.empty((0, 2)),
                "phi_s1": np.empty((0,)),
            }
        if q < 2 or q % 2 != 0:
            return {
                "valid": False,
                "error": "El exponente q debe ser un entero par >= 2 (ej. 4, 6, 8, 12).",
                "warnings": [],
                "asymmetric": False,
                "wulff_pts": np.empty((0, 2)),
                "phi_s1": np.empty((0,)),
            }
        if sig <= 0:
            return {
                "valid": False,
                "error": "La regularización σ debe ser > 0 para asegurar elipticidad fuerte (H3).",
                "warnings": [],
                "asymmetric": False,
                "wulff_pts": np.empty((0, 2)),
                "phi_s1": np.empty((0,)),
            }
        m = n_sides // 2
        th = math.radians(aniso.theta_deg)
        ang_k = th + np.pi * np.arange(m) / m
        ck = np.cos(ang_k)[None, :]
        sk = np.sin(ang_k)[None, :]
        lk = u1[:, None] * ck + u2[:, None] * sk
        G = np.sum(lk**q, axis=1)
        d1 = np.sum((lk ** (q - 1)) * ck, axis=1)
        d2 = np.sum((lk ** (q - 1)) * sk, axis=1)
        h011 = np.sum((lk ** (q - 2)) * (ck * ck), axis=1)
        h012 = np.sum((lk ** (q - 2)) * (ck * sk), axis=1)
        h022 = np.sum((lk ** (q - 2)) * (sk * sk), axis=1)
        sig2 = sig * sig
        phi = np.sqrt(G ** (2.0 / q) + sig2)
        pow_ga = G ** (2.0 / q - 1.0)
        pow_gb = G ** (2.0 / q - 2.0)
        wx = (pow_ga * d1 + sig2 * u1) / phi
        wy = (pow_ga * d2 + sig2 * u2) / phi

        hf11 = (q - 1.0) * pow_ga * h011 + (2.0 - q) * pow_gb * (d1 * d1) + sig2
        hf12 = (q - 1.0) * pow_ga * h012 + (2.0 - q) * pow_gb * (d1 * d2)
        hf22 = (q - 1.0) * pow_ga * h022 + (2.0 - q) * pow_gb * (d2 * d2) + sig2
        tr = hf11 + hf22
        disc = np.sqrt(np.maximum(0.0, (hf11 - hf22) ** 2 + 4.0 * hf12**2))
        lam_min = float(np.min(0.5 * (tr - disc)))

        return {
            "valid": True,
            "error": "",
            "warnings": [],
            "lam_min": lam_min,
            "lam_min_bound": sig2,
            "asymmetric": False,
            "wulff_pts": np.column_stack([wx, wy]),
            "phi_s1": phi,
        }

    if aniso.kind == "symbolic":
        try:
            return _compile_symbolic_anisotropy(aniso.expr)
        except Exception as exc:
            return {
                "valid": False,
                "error": str(exc),
                "warnings": [],
                "asymmetric": False,
                "wulff_pts": np.empty((0, 2)),
                "phi_s1": np.empty((0,)),
            }

    return {
        "valid": False,
        "error": f"Tipo de anisotropía desconocido: {aniso.kind}",
        "warnings": [],
        "asymmetric": False,
        "wulff_pts": np.empty((0, 2)),
        "phi_s1": np.empty((0,)),
    }


def anisotropy_to_freefem_func(aniso: AnisoConfig) -> str:
    """Emit the zero-gradient-safe FreeFEM++ evalAniso(...) function."""
    if aniso.kind == "isotropic":
        return """func int evalAniso(real gx, real gy,
                   real &twoF, real &g2F1, real &g2F2,
                   real &hf11, real &hf12, real &hf22) {
    twoF = gx*gx + gy*gy;
    g2F1 = 2.0 * gx;
    g2F2 = 2.0 * gy;
    hf11 = 1.0; hf12 = 0.0; hf22 = 1.0;
    return 0;
}"""

    if aniso.kind == "elliptic":
        th = math.radians(aniso.theta_deg)
        c, s = math.cos(th), math.sin(th)
        a2, b2 = aniso.a**2, aniso.b**2
        a11 = a2 * c * c + b2 * s * s
        a12 = (a2 - b2) * c * s
        a22 = a2 * s * s + b2 * c * c
        return f"""func int evalAniso(real gx, real gy,
                   real &twoF, real &g2F1, real &g2F2,
                   real &hf11, real &hf12, real &hf22) {{
    real a11 = {a11:.15g}, a12 = {a12:.15g}, a22 = {a22:.15g};
    twoF = a11*gx*gx + 2.0*a12*gx*gy + a22*gy*gy;
    g2F1 = 2.0 * (a11*gx + a12*gy);
    g2F2 = 2.0 * (a12*gx + a22*gy);
    hf11 = a11; hf12 = a12; hf22 = a22;
    return 0;
}}"""

    if aniso.kind == "crystal_smooth":
        m = int(aniso.n_sides) // 2
        q = int(aniso.q)
        sig2 = float(aniso.sigma) ** 2
        th = math.radians(aniso.theta_deg)
        cks = ", ".join(f"{math.cos(th + math.pi * k / m):.15g}" for k in range(m))
        sks = ", ".join(f"{math.sin(th + math.pi * k / m):.15g}" for k in range(m))
        return f"""real[int] hexC = [{cks}];
real[int] hexS = [{sks}];

func int evalAniso(real gx, real gy,
                   real &twoF, real &g2F1, real &g2F2,
                   real &hf11, real &hf12, real &hf22) {{
    real scale = max(abs(gx), abs(gy));
    real r2 = 0.0, rho = 0.0, gh1 = 1.0, gh2 = 0.0;
    if (scale > 1e-150) {{
        real sx = gx / scale, sy = gy / scale;
        real nrm = sqrt(sx*sx + sy*sy);
        rho = scale * nrm;
        r2 = rho * rho;
        gh1 = sx / nrm;
        gh2 = sy / nrm;
    }}
    real G = 0.0, d1 = 0.0, d2 = 0.0, h011 = 0.0, h012 = 0.0, h022 = 0.0;
    for (int k = 0; k < {m}; ++k) {{
        real ck = hexC[k], sk = hexS[k];
        real l   = ck*gh1 + sk*gh2;
        real lm2 = pow(abs(l), {q - 2});
        real lm1 = lm2 * l;
        real lq  = lm1 * l;
        G    += lq;
        d1   += lm1 * ck;
        d2   += lm1 * sk;
        h011 += lm2 * ck * ck;
        h012 += lm2 * ck * sk;
        h022 += lm2 * sk * sk;
    }}
    real exp2 = 2.0 / {q}.0;
    real powG2 = pow(G, exp2);
    real powGA = pow(G, exp2 - 1.0);
    real powGB = pow(G, exp2 - 2.0);
    real sig2  = {sig2:.15g};

    twoF = r2 * (powG2 + sig2);
    g2F1 = 2.0 * rho * (powGA * d1 + sig2 * gh1);
    g2F2 = 2.0 * rho * (powGA * d2 + sig2 * gh2);
    hf11 = ({q} - 1.0) * powGA * h011 + (2.0 - {q}.0) * powGB * d1 * d1 + sig2;
    hf12 = ({q} - 1.0) * powGA * h012 + (2.0 - {q}.0) * powGB * d1 * d2;
    hf22 = ({q} - 1.0) * powGA * h022 + (2.0 - {q}.0) * powGB * d2 * d2 + sig2;
    return 0;
}}"""

    if aniso.kind == "symbolic":
        info = _compile_symbolic_anisotropy(aniso.expr)
        cse_lines = "\n    ".join(
            f"real {sym} = {code};" for sym, code in info["cse_repl_code"]
        )
        red = info["red_code"]
        asym_sign = "-" if info.get("asymmetric", False) else ""
        # For asymmetric Phi, p-capacitary formulation uses F_cap(g) = F(-g),
        # so g_eval = -g / |g|, grad F_cap(g) = -grad F(-g), and D^2 F_cap(g) = D^2 F(-g).
        g1_assign = f"{asym_sign}(sx / nrm)"
        g2_assign = f"{asym_sign}(sy / nrm)"
        g_zero1 = f"{asym_sign}1.0"
        grad_sign = -2.0 if info.get("asymmetric", False) else 2.0
        return f"""func int evalAniso(real gx, real gy,
                   real &twoF, real &g2F1, real &g2F2,
                   real &hf11, real &hf12, real &hf22) {{
    real scale = max(abs(gx), abs(gy));
    real r2 = 0.0, rho = 0.0, g1 = {g_zero1}, g2 = 0.0;
    if (scale > 1e-150) {{
        real sx = gx / scale, sy = gy / scale;
        real nrm = sqrt(sx*sx + sy*sy);
        rho = scale * nrm;
        r2 = rho * rho;
        g1 = {g1_assign};
        g2 = {g2_assign};
    }}
    {cse_lines}
    real phi2Hat = {red[0]};
    real gf1Hat  = {red[1]};
    real gf2Hat  = {red[2]};
    twoF = r2 * phi2Hat;
    g2F1 = ({grad_sign}) * rho * gf1Hat;
    g2F2 = ({grad_sign}) * rho * gf2Hat;
    hf11 = {red[3]};
    hf12 = {red[4]};
    hf22 = {red[5]};
    return 0;
}}"""

    raise ValueError(f"Tipo de anisotropía desconocido: {aniso.kind}")


def anisotropy_inline_snippets(aniso: AnisoConfig) -> dict[str, str]:
    """Return high-speed inlined FreeFEM++ code snippets for element loops.

    Requires local scalar variables ``gx, gy`` (input) and ``twoF, g2F1, g2F2,
    hf11, hf12, hf22`` (output) to already exist in the caller's scope.
    ``energy_body`` only computes ``twoF``.
    """
    if aniso.kind == "isotropic":
        return {
            "pre_decl": "",
            "body": (
                "twoF = gx*gx + gy*gy;\n"
                "        g2F1 = 2.0 * gx; g2F2 = 2.0 * gy;\n"
                "        hf11 = 1.0; hf12 = 0.0; hf22 = 1.0;"
            ),
            "energy_body": "twoF = gx*gx + gy*gy;",
        }

    if aniso.kind == "elliptic":
        th = math.radians(aniso.theta_deg)
        c, s = math.cos(th), math.sin(th)
        a2, b2 = aniso.a**2, aniso.b**2
        a11 = a2 * c * c + b2 * s * s
        a12 = (a2 - b2) * c * s
        a22 = a2 * s * s + b2 * c * c
        pre = f"real anisoA11 = {a11:.15g}, anisoA12 = {a12:.15g}, anisoA22 = {a22:.15g};"
        return {
            "pre_decl": pre,
            "body": (
                "twoF = anisoA11*gx*gx + 2.0*anisoA12*gx*gy + anisoA22*gy*gy;\n"
                "        g2F1 = 2.0 * (anisoA11*gx + anisoA12*gy);\n"
                "        g2F2 = 2.0 * (anisoA12*gx + anisoA22*gy);\n"
                "        hf11 = anisoA11; hf12 = anisoA12; hf22 = anisoA22;"
            ),
            "energy_body": "twoF = anisoA11*gx*gx + 2.0*anisoA12*gx*gy + anisoA22*gy*gy;",
        }

    if aniso.kind == "crystal_smooth":
        m = int(aniso.n_sides) // 2
        q = int(aniso.q)
        sig2 = float(aniso.sigma) ** 2
        th = math.radians(aniso.theta_deg)
        cks = ", ".join(f"{math.cos(th + math.pi * k / m):.15g}" for k in range(m))
        sks = ", ".join(f"{math.sin(th + math.pi * k / m):.15g}" for k in range(m))
        pre = f"real[int] hexC = [{cks}];\nreal[int] hexS = [{sks}];"
        body = f"""{{
            real scale = max(abs(gx), abs(gy));
            real r2 = 0.0, rho = 0.0, gh1 = 1.0, gh2 = 0.0;
            if (scale > 1e-150) {{
                real sx = gx / scale, sy = gy / scale;
                real nrm = sqrt(sx*sx + sy*sy);
                rho = scale * nrm; r2 = rho * rho;
                gh1 = sx / nrm; gh2 = sy / nrm;
            }}
            real G = 0.0, d1 = 0.0, d2 = 0.0, h011 = 0.0, h012 = 0.0, h022 = 0.0;
            for (int k = 0; k < {m}; ++k) {{
                real ck = hexC[k], sk = hexS[k];
                real l = ck*gh1 + sk*gh2;
                real lm2 = pow(abs(l), {q - 2});
                real lm1 = lm2 * l;
                real lq  = lm1 * l;
                G += lq; d1 += lm1 * ck; d2 += lm1 * sk;
                h011 += lm2 * ck * ck; h012 += lm2 * ck * sk; h022 += lm2 * sk * sk;
            }}
            real exp2 = 2.0 / {q}.0;
            real powG2 = pow(G, exp2), powGA = pow(G, exp2 - 1.0), powGB = pow(G, exp2 - 2.0);
            real sig2 = {sig2:.15g};
            twoF = r2 * (powG2 + sig2);
            g2F1 = 2.0 * rho * (powGA * d1 + sig2 * gh1);
            g2F2 = 2.0 * rho * (powGA * d2 + sig2 * gh2);
            hf11 = ({q} - 1.0) * powGA * h011 + (2.0 - {q}.0) * powGB * d1 * d1 + sig2;
            hf12 = ({q} - 1.0) * powGA * h012 + (2.0 - {q}.0) * powGB * d1 * d2;
            hf22 = ({q} - 1.0) * powGA * h022 + (2.0 - {q}.0) * powGB * d2 * d2 + sig2;
        }}"""
        ebody = f"""{{
            real scale = max(abs(gx), abs(gy));
            real r2 = 0.0, gh1 = 1.0, gh2 = 0.0;
            if (scale > 1e-150) {{
                real sx = gx / scale, sy = gy / scale;
                real nrm = sqrt(sx*sx + sy*sy);
                real rho = scale * nrm; r2 = rho * rho;
                gh1 = sx / nrm; gh2 = sy / nrm;
            }}
            real G = 0.0;
            for (int k = 0; k < {m}; ++k) {{
                real l = hexC[k]*gh1 + hexS[k]*gh2;
                G += pow(abs(l), {q});
            }}
            twoF = r2 * (pow(G, 2.0 / {q}.0) + {sig2:.15g});
        }}"""
        return {"pre_decl": pre, "body": body, "energy_body": ebody}

    if aniso.kind == "symbolic":
        info = _compile_symbolic_anisotropy(aniso.expr)
        cse_lines = "\n            ".join(
            f"real {sym} = {code};" for sym, code in info["cse_repl_code"]
        )
        red = info["red_code"]
        asym_sign = "-" if info.get("asymmetric", False) else ""
        g1_assign = f"{asym_sign}(sx / nrm)"
        g2_assign = f"{asym_sign}(sy / nrm)"
        g_zero1 = f"{asym_sign}1.0"
        grad_sign = -2.0 if info.get("asymmetric", False) else 2.0
        body = f"""{{
            real scale = max(abs(gx), abs(gy));
            real r2 = 0.0, rho = 0.0, g1 = {g_zero1}, g2 = 0.0;
            if (scale > 1e-150) {{
                real sx = gx / scale, sy = gy / scale;
                real nrm = sqrt(sx*sx + sy*sy);
                rho = scale * nrm; r2 = rho * rho;
                g1 = {g1_assign}; g2 = {g2_assign};
            }}
            {cse_lines}
            real phi2Hat = {red[0]};
            real gf1Hat  = {red[1]};
            real gf2Hat  = {red[2]};
            twoF = r2 * phi2Hat;
            g2F1 = ({grad_sign}) * rho * gf1Hat;
            g2F2 = ({grad_sign}) * rho * gf2Hat;
            hf11 = {red[3]}; hf12 = {red[4]}; hf22 = {red[5]};
        }}"""
        return {"pre_decl": "", "body": body, "energy_body": body}

    raise ValueError(f"Tipo de anisotropía desconocido: {aniso.kind}")
