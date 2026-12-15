"""Anisotropy validation, Wulff shape computation, and SymPy -> FreeFEM++ codegen."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import sympy as sp

from .models import AnisoConfig

_G1 = sp.Symbol("g1", real=True)
_G2 = sp.Symbol("g2", real=True)
_SAFE_ANISO_LOCALS: dict[str, object] = {
    "g1": _G1,
    "g2": _G2,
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


def _ff_ccode(expr: sp.Expr) -> str:
    return sp.ccode(expr).replace("fabs(", "abs(").replace("M_PI", "pi")


def _compile_symbolic_anisotropy(expr_str: str) -> dict[str, Any]:
    try:
        phi = sp.sympify(expr_str, locals=_SAFE_ANISO_LOCALS)
    except Exception as exc:
        raise ValueError(f"Error al parsear Φ(g1, g2): {exc}") from exc

    allowed = {_G1, _G2}
    if not phi.free_symbols.issubset(allowed):
        bad = phi.free_symbols - allowed
        raise ValueError(f"Solo se permiten 'g1' y 'g2' en Φ: {sorted(str(s) for s in bad)}")

    f_expr = sp.Rational(1, 2) * phi**2
    phi2_expr = sp.simplify(phi**2)
    gf1 = sp.simplify(sp.diff(f_expr, _G1))
    gf2 = sp.simplify(sp.diff(f_expr, _G2))
    h11 = sp.simplify(sp.diff(gf1, _G1))
    h12 = sp.simplify(sp.diff(gf1, _G2))
    h22 = sp.simplify(sp.diff(gf2, _G2))

    # Numerical validation on S^1
    phi_fn = sp.lambdify((_G1, _G2), phi, modules=["numpy"])
    gf_fn = sp.lambdify((_G1, _G2), (gf1, gf2), modules=["numpy"])
    hess_fn = sp.lambdify((_G1, _G2), (h11, h12, h22), modules=["numpy"])

    ang = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    u1 = np.cos(ang)
    u2 = np.sin(ang)

    vals = np.asarray(phi_fn(u1, u2), dtype=float)
    if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
        raise ValueError("Φ(g1, g2) debe ser finita y estrictamente positiva sobre S¹.")

    vals2 = np.asarray(phi_fn(2.0 * u1, 2.0 * u2), dtype=float)
    hom_err = float(np.max(np.abs(vals2 - 2.0 * vals) / np.maximum(1.0, vals)))

    vals_neg = np.asarray(phi_fn(-u1, -u2), dtype=float)
    sym_err = float(np.max(np.abs(vals_neg - vals) / np.maximum(1.0, vals)))

    e11, e12, e22 = hess_fn(u1, u2)
    e11 = np.broadcast_to(np.asarray(e11, dtype=float), ang.shape)
    e12 = np.broadcast_to(np.asarray(e12, dtype=float), ang.shape)
    e22 = np.broadcast_to(np.asarray(e22, dtype=float), ang.shape)
    if not (np.all(np.isfinite(e11)) and np.all(np.isfinite(e12)) and np.all(np.isfinite(e22))):
        raise ValueError("La Hessiana D²(Φ²/2) produce valores no finitos sobre S¹.")

    tr = e11 + e22
    disc = np.sqrt(np.maximum(0.0, (e11 - e22) ** 2 + 4.0 * e12**2))
    lam_min = float(np.min(0.5 * (tr - disc)))

    warnings: list[str] = []
    if hom_err > 1e-6:
        warnings.append(f"Φ no parece positivamente 1-homogénea (error relativo {hom_err:.2e}).")
    if sym_err > 1e-6:
        warnings.append(f"Φ es asimétrica (diferencia Φ(-g) vs Φ(g): {sym_err:.2e}); el solver asume simetría.")
    if lam_min <= 0.0:
        warnings.append(
            f"D²(Φ²/2) no es uniformemente definida positiva (λ_min = {lam_min:.2e}); Newton puede perder estabilidad."
        )
    elif lam_min < 1e-4:
        warnings.append(f"Elipticidad débil detectada (λ_min = {lam_min:.2e}); considera añadir + sigma^2*(g1^2+g2^2).")

    # Wulff shape boundary via Cahn-Hoffman: grad(Phi) = grad(F) / Phi on S^1
    ang_w = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    wu1 = np.cos(ang_w)
    wu2 = np.sin(ang_w)
    w_phi = np.asarray(phi_fn(wu1, wu2), dtype=float)
    wg1, wg2 = gf_fn(wu1, wu2)
    wg1 = np.broadcast_to(np.asarray(wg1, dtype=float), ang_w.shape)
    wg2 = np.broadcast_to(np.asarray(wg2, dtype=float), ang_w.shape)
    wulff = np.column_stack([wg1 / w_phi, wg2 / w_phi])

    cse_repl, cse_red = sp.cse([phi2_expr, gf1, gf2, h11, h12, h22], symbols=sp.numbered_symbols("cs"))

    return {
        "valid": True,
        "error": "",
        "warnings": warnings,
        "lam_min": lam_min,
        "hom_err": hom_err,
        "sym_err": sym_err,
        "wulff_pts": wulff,
        "cse_repl": cse_repl,
        "cse_red": cse_red,
    }


def analyze_anisotropy(aniso: AnisoConfig) -> dict[str, Any]:
    """Validate anisotropy config, compute Wulff shape (360, 2), and return diagnostics."""
    t = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    u1, u2 = np.cos(t), np.sin(t)

    if aniso.kind == "isotropic":
        wulff = np.column_stack([u1, u2])
        return {"valid": True, "error": "", "warnings": [], "lam_min": 1.0, "wulff_pts": wulff}

    if aniso.kind == "elliptic":
        if aniso.a <= 0 or aniso.b <= 0:
            return {"valid": False, "error": "Los parámetros a y b deben ser > 0.", "warnings": [], "wulff_pts": np.empty((0, 2))}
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
            "wulff_pts": np.column_stack([wx, wy]),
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
                "wulff_pts": np.empty((0, 2)),
            }
        if q < 2 or q % 2 != 0:
            return {
                "valid": False,
                "error": "El exponente q debe ser un entero par >= 2 (ej. 4, 6, 8, 12).",
                "warnings": [],
                "wulff_pts": np.empty((0, 2)),
            }
        if sig <= 0:
            return {
                "valid": False,
                "error": "La regularización σ debe ser > 0 para asegurar elipticidad fuerte (H3).",
                "warnings": [],
                "wulff_pts": np.empty((0, 2)),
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
        sig2 = sig * sig
        phi = np.sqrt(G ** (2.0 / q) + sig2)
        g_factor = G ** (2.0 / q - 1.0)
        wx = (g_factor * d1 + sig2 * u1) / phi
        wy = (g_factor * d2 + sig2 * u2) / phi
        return {
            "valid": True,
            "error": "",
            "warnings": [],
            "lam_min": sig2,
            "wulff_pts": np.column_stack([wx, wy]),
        }

    if aniso.kind == "symbolic":
        try:
            return _compile_symbolic_anisotropy(aniso.expr)
        except Exception as exc:
            return {"valid": False, "error": str(exc), "warnings": [], "wulff_pts": np.empty((0, 2))}

    return {"valid": False, "error": f"Tipo de anisotropía desconocido: {aniso.kind}", "warnings": [], "wulff_pts": np.empty((0, 2))}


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
    real r2 = gx*gx + gy*gy;
    real rho = 0.0, gh1 = 1.0, gh2 = 0.0;
    if (r2 >= 1e-30) {{
        rho = sqrt(r2);
        gh1 = gx / rho;
        gh2 = gy / rho;
    }}
    real G = 0.0, d1 = 0.0, d2 = 0.0, h011 = 0.0, h012 = 0.0, h022 = 0.0;
    for (int k = 0; k < {m}; ++k) {{
        real ck = hexC[k], sk = hexS[k];
        real l   = ck*gh1 + sk*gh2;
        real lm2 = pow(l, {q - 2});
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
            f"real {sym} = {_ff_ccode(sub)};" for sym, sub in info["cse_repl"]
        )
        red = info["cse_red"]
        return f"""func int evalAniso(real gx, real gy,
                   real &twoF, real &g2F1, real &g2F2,
                   real &hf11, real &hf12, real &hf22) {{
    real r2 = gx*gx + gy*gy;
    real rho = 0.0, g1 = 1.0, g2 = 0.0;
    if (r2 >= 1e-30) {{
        rho = sqrt(r2);
        g1 = gx / rho;
        g2 = gy / rho;
    }}
    {cse_lines}
    real phi2Hat = {_ff_ccode(red[0])};
    real gf1Hat  = {_ff_ccode(red[1])};
    real gf2Hat  = {_ff_ccode(red[2])};
    twoF = r2 * phi2Hat;
    g2F1 = 2.0 * rho * gf1Hat;
    g2F2 = 2.0 * rho * gf2Hat;
    hf11 = {_ff_ccode(red[3])};
    hf12 = {_ff_ccode(red[4])};
    hf22 = {_ff_ccode(red[5])};
    return 0;
}}"""

    raise ValueError(f"Tipo de anisotropía desconocido: {aniso.kind}")
