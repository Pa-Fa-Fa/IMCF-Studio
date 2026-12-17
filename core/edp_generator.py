"""FreeFEM++ .edp code generator for arbitrary E_0, Omega, anisotropies, and adaptmesh."""

from __future__ import annotations

import math
from typing import Any

from .anisotropy import anisotropy_inline_snippets, anisotropy_to_freefem_func
from .geometry import shape_to_freefem_borders
from .models import RunConfig


def detect_analytic_reference(cfg: RunConfig) -> dict[str, Any] | None:
    """Detect if RunConfig admits an exact closed-form radial/Wulff-annulus solution.

    Covers:
    1. Concentric isotropic disks.
    2. Concentric elliptic Wulff annuli under (H4) quadratic anisotropy.
    """
    if cfg.e0_extra:
        return None
    if abs(cfg.omega.cx - cfg.e0.cx) >= 1e-9 or abs(cfg.omega.cy - cfg.e0.cy) >= 1e-9:
        return None

    cx0 = float(cfg.e0.cx)
    cy0 = float(cfg.e0.cy)

    if cfg.aniso.kind == "isotropic" and cfg.omega.kind == "disk" and cfg.e0.kind == "disk":
        return {
            "kind": "isotropic_disks",
            "cx": cx0,
            "cy": cy0,
            "r0_dual": float(cfg.e0.r),
            "R_dual": float(cfg.omega.r),
            "a": 1.0,
            "b": 1.0,
            "theta_deg": 0.0,
        }

    if cfg.aniso.kind == "elliptic" and cfg.omega.kind == "ellipse" and cfg.e0.kind == "ellipse":
        a = float(cfg.aniso.a)
        b = float(cfg.aniso.b)
        if a <= 0 or b <= 0:
            return None
        th_a = math.radians(cfg.aniso.theta_deg)

        def dual_radii(rx: float, ry: float, th_deg: float) -> tuple[float, float] | None:
            dth = math.radians(th_deg) - th_a
            # Aligned mod 180 deg
            if abs(math.sin(dth)) < 1e-6:
                r1, r2 = rx / a, ry / b
            # Rotated 90 deg mod 180 deg
            elif abs(math.cos(dth)) < 1e-6:
                r1, r2 = ry / a, rx / b
            else:
                return None
            if abs(r1 - r2) <= 1e-6 * max(r1, r2, 1.0):
                return 0.5 * (r1 + r2), 0.5 * (r1 + r2)
            return None

        in_d = dual_radii(float(cfg.e0.rx), float(cfg.e0.ry), float(cfg.e0.theta_deg))
        out_d = dual_radii(float(cfg.omega.rx), float(cfg.omega.ry), float(cfg.omega.theta_deg))
        if in_d is not None and out_d is not None:
            return {
                "kind": "elliptic_wulff_h4",
                "cx": cx0,
                "cy": cy0,
                "r0_dual": in_d[0],
                "R_dual": out_d[0],
                "a": a,
                "b": b,
                "theta_deg": float(cfg.aniso.theta_deg),
            }

    return None


def generate_edp(cfg: RunConfig) -> str:
    """Generate a self-contained solver.edp script for the given RunConfig."""
    sv = cfg.solver.validate_and_normalize()
    omega_decls, omega_terms = shape_to_freefem_borders(
        cfg.omega, prefix="Om", label=2, total_pts=sv.nbnd, is_hole=False
    )
    e0_comps = cfg.all_e0()
    pts_per_hole = max(32, sv.n_inner if len(e0_comps) == 1 else max(28, sv.n_inner // len(e0_comps)))
    e0_decls_parts: list[str] = []
    e0_terms_parts: list[str] = []
    for k_idx, comp in enumerate(e0_comps):
        pfx = "E0" if len(e0_comps) == 1 else f"E0c{k_idx}"
        d_str, t_str = shape_to_freefem_borders(
            comp, prefix=pfx, label=1, total_pts=pts_per_hole, is_hole=True
        )
        e0_decls_parts.append(d_str)
        e0_terms_parts.append(t_str)
    e0_decls = "\n".join(e0_decls_parts)
    e0_terms = " + ".join(e0_terms_parts)

    aniso_snips = anisotropy_inline_snippets(cfg.aniso)
    aniso_pre = aniso_snips["pre_decl"]
    aniso_body = aniso_snips["body"]
    aniso_ebody = aniso_snips["energy_body"]

    use_u_mode = (sv.formulation == "u_direct") and (sv.p_list[-1] < sv.u_switch_p - 1e-12)
    if use_u_mode:
        p_v_list = [p for p in sv.p_list if p >= sv.u_switch_p - 1e-12]
        if not p_v_list or p_v_list[-1] > sv.u_switch_p + 1e-9:
            p_v_list.append(sv.u_switch_p)
        p_u_list = [p for p in sv.p_list if p < sv.u_switch_p - 1e-12]
    else:
        p_v_list = list(sv.p_list)
        p_u_list = []

    p_str = ", ".join(f"{p:.12g}" for p in p_v_list)
    pu_str = ", ".join(f"{p:.12g}" for p in p_u_list) if p_u_list else "1.1"
    ref = detect_analytic_reference(cfg)

    analytic_block_init = ""
    analytic_block_final = ""
    if ref is not None:
        r0d = ref["r0_dual"]
        Rextd = ref["R_dual"]
        cx0 = ref["cx"]
        cy0 = ref["cy"]
        # Sample along principal axis a * (cos(theta), sin(theta)), where r_dual = s / a
        th_rad = math.radians(ref["theta_deg"])
        dx_ax = ref["a"] * math.cos(th_rad)
        dy_ax = ref["a"] * math.sin(th_rad)
        rd_a = r0d + 0.015 * (Rextd - r0d)
        rd_b = Rextd - 0.033 * (Rextd - r0d)
        step = max(0.002, (rd_b - rd_a) / 300.0)
        analytic_block_init = f"""
    real errMax0 = 0.0;
    for (real rd = {rd_a:.12g}; rd <= {rd_b:.12g} + 1e-9; rd += {step:.12g}) {{
        real uEx = exactMoserU(rd, {r0d:.12g}, {Rextd:.12g}, pFinal);
        real px = ({cx0:.12g}) + rd * ({dx_ax:.12g});
        real py = ({cy0:.12g}) + rd * ({dy_ax:.12g});
        errMax0 = max(errMax0, abs(u(px, py) - uEx));
    }}
    cout << "[ERR]|initial|" << errMax0 << endl;"""
        analytic_block_final = f"""
    real errMaxF = 0.0;
    for (real rd = {rd_a:.12g}; rd <= {rd_b:.12g} + 1e-9; rd += {step:.12g}) {{
        real uEx = exactMoserU(rd, {r0d:.12g}, {Rextd:.12g}, pFinal);
        real px = ({cx0:.12g}) + rd * ({dx_ax:.12g});
        real py = ({cy0:.12g}) + rd * ({dy_ax:.12g});
        errMaxF = max(errMaxF, abs(u(px, py) - uEx));
    }}
    cout << "[ERR]|final|" << errMaxF << endl;"""

    return f"""// Auto-generated by IMCF Anisotropo Studio
load "iovtk"

real eps         = {sv.eps:.15g};
real uEps        = {sv.u_eps:.15g};
real tol         = {sv.tol:.15g};
int  maxIter     = {sv.max_iter};
int  adaptPasses = {sv.adapt_passes};
real adaptErr    = {sv.adapt_err:.15g};
real adaptHmin   = {sv.adapt_hmin:.15g};
real adaptHmax   = {sv.adapt_hmax:.15g};
int  adaptNbvx   = {sv.adapt_nbvx};

{aniso_pre}

bool lastNewtonConv = false;

// Solucion analitica radial / corona de Wulff H4 (estable en p=2 y p->1+)
func real exactMoserU(real rd, real r0d, real Rextd, real pv) {{
    real gamma = (pv - 2.0) / (pv - 1.0);
    if (abs(gamma) < 1e-6) {{
        real vEx = log(Rextd / rd) / log(Rextd / r0d);
        return (1.0 - pv) * log(max(1e-300, vEx));
    }}
    real z  = gamma * log(rd / Rextd);
    real z0 = gamma * log(r0d / Rextd);
    real ld  = max(z, 0.0)  + log(max(1e-300, abs(1.0 - exp(-abs(z)))));
    real ld0 = max(z0, 0.0) + log(max(1e-300, abs(1.0 - exp(-abs(z0)))));
    return (1.0 - pv) * (ld - ld0);
}}

// Fronteras: label = 1 en dE0, label = 2 en dOmega
{omega_decls}
{e0_decls}

real tStart = clock();
mesh Th = buildmesh({omega_terms} + {e0_terms});
cout << "[MESH]|initial|" << Th.nv << "|" << Th.nt << endl;

func real evalEnergy(real[int] &vecArr, real pCurr, real epsLoc) {{
    fespace VhE(Th, P1);
    fespace PhE(Th, P0);
    VhE tmp; tmp[] = vecArr;
    PhE lgx = dx(tmp), lgy = dy(tmp);
    real en = 0.0;
    real eps2Loc = epsLoc * epsLoc;
    for (int e = 0; e < Th.nt; ++e) {{
        real gx = lgx[][e], gy = lgy[][e];
        real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
        {aniso_ebody}
        en += Th[e].area * pow(twoF + eps2Loc, 0.5 * pCurr);
    }}
    return en / pCurr;
}}

macro runNewtonPhase(phaseTag, pCurr, vSol, freeM, epsVal, stopOnDamped, diagOnFail)
{{
    fespace VhL(Th, P1);
    fespace PhL(Th, P0);
    PhL gxL, gyL, q1L, q2L, k11L, k12L, k22L;
    varf vResL(uu, ww) = int2d(Th)(q1L*dx(ww) + q2L*dy(ww));
    varf vHessL(ddu, ww) =
        int2d(Th)((k11L*dx(ddu) + k12L*dy(ddu))*dx(ww) + (k12L*dx(ddu) + k22L*dy(ddu))*dy(ww))
      + on(1, 2, ddu = 0);

    real[int] resL(VhL.ndof), resTrialL(VhL.ndof), rhsL(VhL.ndof), vSaveL(VhL.ndof);
    VhL duL, tmpL;
    int itL = 0;
    int consecDampedL = 0;
    bool convL = false;
    real resNormL = 1e30, stepNormL = 0.0, enCurrL = 0.0;
    string stopReasonL = "max_iter";
    real sp2ExpL = 0.5 * (pCurr - 2.0);
    real eps2L = epsVal * epsVal;

    for (int iter = 1; iter <= maxIter; ++iter) {{
        itL = iter;
        tmpL[] = vSol[];
        gxL = dx(tmpL);
        gyL = dy(tmpL);
        enCurrL = 0.0;
        for (int e = 0; e < Th.nt; ++e) {{
            real gx = gxL[][e], gy = gyL[][e];
            real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
            {aniso_body}
            real S   = twoF + eps2L;
            real sp2 = pow(S, sp2ExpL);
            q1L[][e]  = 0.5 * sp2 * g2F1;
            q2L[][e]  = 0.5 * sp2 * g2F2;
            enCurrL  += Th[e].area * pow(S, 0.5 * pCurr);
            real c    = (pCurr - 2.0) / (4.0 * S);
            k11L[][e] = sp2 * (hf11 + c * g2F1 * g2F1);
            k12L[][e] = sp2 * (hf12 + c * g2F1 * g2F2);
            k22L[][e] = sp2 * (hf22 + c * g2F2 * g2F2);
        }}
        enCurrL /= pCurr;

        resL = vResL(0, VhL);
        resL = resL .* freeM;
        resNormL = resL.linfty;
        if (!(resNormL == resNormL) || resNormL > 1e200 || !(enCurrL == enCurrL)) {{
            stopReasonL = "nonfinite";
            convL = false;
            break;
        }}
        if (resNormL < tol) {{
            convL = true;
            stopReasonL = "residual_met";
            cout << "[ITER]|" << phaseTag << "|" << pCurr << "|" << iter << "|" << resNormL
                 << "|" << enCurrL << "|1|0" << endl;
            break;
        }}

        matrix HL = vHessL(VhL, VhL, solver = UMFPACK, tgv = -1);
        rhsL = -resL;
        duL[] = HL^-1 * rhsL;
        duL[] = duL[] .* freeM;

        stepNormL = duL[].linfty;
        if (!(stepNormL == stepNormL)) {{
            stopReasonL = "nonfinite";
            convL = false;
            break;
        }}
        real slope = (resL' * duL[]);
        if (slope >= 0.0) {{
            duL[] = -resL;
            duL[] = duL[] .* freeM;
            real gMax = duL[].linfty;
            if (gMax > 0.0) {{
                real gScale = min(1.0, 0.25 / gMax);
                duL[] *= gScale;
            }}
            stepNormL = duL[].linfty;
            slope = (resL' * duL[]);
            if (slope >= 0.0) {{
                stopReasonL = "line_search_failed";
                convL = false;
                break;
            }}
        }}

        real enTol = 1e-13 * max(1.0, abs(enCurrL));
        real alpha = 1.0;
        bool accepted = false;
        vSaveL = vSol[];

        if (-slope <= enTol) {{
            vSol[] = vSaveL + duL[];
            tmpL[] = vSol[];
            gxL = dx(tmpL); gyL = dy(tmpL);
            for (int e = 0; e < Th.nt; ++e) {{
                real gx = gxL[][e], gy = gyL[][e];
                real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
                {aniso_body}
                real sp2 = pow(twoF + eps2L, sp2ExpL);
                q1L[][e] = 0.5 * sp2 * g2F1;
                q2L[][e] = 0.5 * sp2 * g2F2;
            }}
            resTrialL = vResL(0, VhL);
            resTrialL = resTrialL .* freeM;
            real rtNorm = resTrialL.linfty;
            if ((rtNorm == rtNorm) && rtNorm <= resNormL) {{
                accepted = true;
            }}
        }}

        if (!accepted) {{
            while (alpha > 1e-6) {{
                vSol[] = vSaveL + alpha * duL[];
                real enT = evalEnergy(vSol[], pCurr, epsVal);
                if ((enT == enT) && enT <= enCurrL + 1e-4 * alpha * slope) {{
                    accepted = true;
                    break;
                }}
                real denomQ = (enT == enT) ? 2.0 * (enT - enCurrL - slope * alpha) : -1.0;
                real alphaNext = 0.5 * alpha;
                if (denomQ > 0.0) {{
                    real alphaQ = -slope * alpha * alpha / denomQ;
                    if (alphaQ == alphaQ) {{
                        alphaNext = max(0.1 * alpha, min(0.5 * alpha, alphaQ));
                    }}
                }}
                alpha = alphaNext;
            }}
        }}

        if (!accepted) {{
            vSol[] = vSaveL;
            stopReasonL = "line_search_failed";
            convL = false;
            break;
        }}

        cout << "[ITER]|" << phaseTag << "|" << pCurr << "|" << iter << "|" << resNormL
             << "|" << enCurrL << "|" << alpha << "|" << stepNormL << endl;

        if (alpha <= 0.25) {{
            consecDampedL += 1;
        }} else {{
            consecDampedL = 0;
        }}

        if (alpha >= 0.5 && stepNormL < tol) {{
            tmpL[] = vSol[];
            gxL = dx(tmpL); gyL = dy(tmpL);
            enCurrL = 0.0;
            for (int e = 0; e < Th.nt; ++e) {{
                real gx = gxL[][e], gy = gyL[][e];
                real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
                {aniso_body}
                real S = twoF + eps2L;
                real sp2 = pow(S, sp2ExpL);
                q1L[][e] = 0.5 * sp2 * g2F1;
                q2L[][e] = 0.5 * sp2 * g2F2;
                enCurrL += Th[e].area * pow(S, 0.5 * pCurr);
            }}
            enCurrL /= pCurr;
            resL = vResL(0, VhL);
            resL = resL .* freeM;
            resNormL = resL.linfty;
            if (resNormL < tol) {{
                convL = true;
                stopReasonL = "residual_met";
            }} else {{
                convL = false;
                stopReasonL = "small_step_high_res";
            }}
            break;
        }}

        if (stopOnDamped > 0 && consecDampedL >= 6) {{
            stopReasonL = "stalled_damped";
            convL = false;
            break;
        }}
    }}

    if (!convL && (stopReasonL == "max_iter" || stopReasonL == "stalled_damped")) {{
        tmpL[] = vSol[];
        gxL = dx(tmpL); gyL = dy(tmpL);
        enCurrL = 0.0;
        for (int e = 0; e < Th.nt; ++e) {{
            real gx = gxL[][e], gy = gyL[][e];
            real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
            {aniso_body}
            real S = twoF + eps2L;
            real sp2 = pow(S, sp2ExpL);
            q1L[][e] = 0.5 * sp2 * g2F1;
            q2L[][e] = 0.5 * sp2 * g2F2;
            enCurrL += Th[e].area * pow(S, 0.5 * pCurr);
        }}
        enCurrL /= pCurr;
        resL = vResL(0, VhL);
        resL = resL .* freeM;
        resNormL = resL.linfty;
        if (resNormL < tol) {{
            convL = true;
            stopReasonL = "residual_met";
        }}
    }}

    lastNewtonConv = convL;
    if (convL || diagOnFail > 0) {{
        cout << "[DIAG]|" << phaseTag << "|" << pCurr << "|" << itL << "|" << resNormL
             << "|" << convL << "|" << Th.nt << "|" << stopReasonL
             << "|" << stepNormL << "|" << enCurrL << endl;
    }}
}} // EOM

macro runNewtonUPhase(phaseTag, pCurr, uSol, freeM, epsUVal, uCapBound)
{{
    fespace VhU(Th, P1);
    fespace PhU(Th, P0);
    PhU gxU, gyU, q01U, q02U, k011U, k012U, k022U;
    VhU uWorkU, duU;
    varf vResU(uu, ww) = int2d(Th)(exp(-min(200.0, max(-20.0, uWorkU))) * (q01U*dx(ww) + q02U*dy(ww)));
    varf vJacU(ddu, ww) =
        int2d(Th)(exp(-min(200.0, max(-20.0, uWorkU))) * (
            (k011U*dx(ddu) + k012U*dy(ddu))*dx(ww)
          + (k012U*dx(ddu) + k022U*dy(ddu))*dy(ww)
          - ddu * (q01U*dx(ww) + q02U*dy(ww))
        ))
      + on(1, 2, ddu = 0);
    varf vJacUSym(ddu, ww) =
        int2d(Th)(exp(-min(200.0, max(-20.0, uWorkU))) * (
            (k011U*dx(ddu) + k012U*dy(ddu))*dx(ww)
          + (k012U*dx(ddu) + k022U*dy(ddu))*dy(ww)
        ))
      + on(1, 2, ddu = 0);

    real[int] resU(VhU.ndof), resTU(VhU.ndof), rhsU(VhU.ndof), uSaveU(VhU.ndof);
    int itU = 0;
    bool convU = false;
    real resNormU = 1e30, stepNormU = 0.0, phiCurrU = 0.0;
    string stopReasonU = "max_iter";
    real sp2ExpU = 0.5 * (pCurr - 2.0);
    real epsU2 = epsUVal * epsUVal;
    real uLimMax = max(1.0, uCapBound) + 0.5;

    for (int iter = 1; iter <= maxIter; ++iter) {{
        itU = iter;
        uWorkU[] = uSol[];
        gxU = dx(uWorkU); gyU = dy(uWorkU);
        for (int e = 0; e < Th.nt; ++e) {{
            real gx = -gxU[][e], gy = -gyU[][e];
            real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
            {aniso_body}
            real S = twoF + epsU2;
            real sp2 = pow(S, sp2ExpU);
            real f1 = -0.5 * g2F1;
            real f2 = -0.5 * g2F2;
            q01U[][e] = sp2 * f1;
            q02U[][e] = sp2 * f2;
            real c = (pCurr - 2.0) / S;
            k011U[][e] = sp2 * (hf11 + c * f1 * f1);
            k012U[][e] = sp2 * (hf12 + c * f1 * f2);
            k022U[][e] = sp2 * (hf22 + c * f2 * f2);
        }}

        resU = vResU(0, VhU);
        resU = resU .* freeM;
        resNormU = resU.linfty;
        phiCurrU = 0.5 * (resU' * resU);
        if (!(resNormU == resNormU) || resNormU > 1e200) {{
            stopReasonU = "nonfinite";
            convU = false;
            break;
        }}
        if (resNormU < tol) {{
            convU = true;
            stopReasonU = "residual_met";
            cout << "[ITER]|" << phaseTag << "|" << pCurr << "|" << iter << "|" << resNormU
                 << "|" << phiCurrU << "|1|0" << endl;
            break;
        }}

        matrix JU = vJacU(VhU, VhU, solver = UMFPACK, tgv = -1);
        rhsU = -resU;
        duU[] = JU^-1 * rhsU;
        duU[] = duU[] .* freeM;
        stepNormU = duU[].linfty;

        bool symFallback = false;
        if (!(stepNormU == stepNormU) || stepNormU > 4.0 * max(1.0, uCapBound)) {{
            matrix JS = vJacUSym(VhU, VhU, solver = UMFPACK, tgv = -1);
            duU[] = JS^-1 * rhsU;
            duU[] = duU[] .* freeM;
            stepNormU = duU[].linfty;
            symFallback = true;
        }}
        if (!(stepNormU == stepNormU)) {{
            stopReasonU = "nonfinite";
            convU = false;
            break;
        }}

        real alphaU = (stepNormU > 0.5) ? min(1.0, 0.5 / stepNormU) : 1.0;
        bool accU = false;
        uSaveU = uSol[];
        for (int ls = 0; ls < 20; ++ls) {{
            uWorkU[] = uSaveU + alphaU * duU[];
            if (uWorkU[].min >= -0.5 && uWorkU[].max <= uLimMax) {{
                gxU = dx(uWorkU); gyU = dy(uWorkU);
                for (int e = 0; e < Th.nt; ++e) {{
                    real gx = -gxU[][e], gy = -gyU[][e];
                    real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
                    {aniso_body}
                    real sp2 = pow(twoF + epsU2, sp2ExpU);
                    q01U[][e] = sp2 * (-0.5 * g2F1);
                    q02U[][e] = sp2 * (-0.5 * g2F2);
                }}
                resTU = vResU(0, VhU);
                resTU = resTU .* freeM;
                real phiT = 0.5 * (resTU' * resTU);
                if ((phiT == phiT) && phiT <= (1.0 - 1e-4 * alphaU) * phiCurrU) {{
                    uSol[] = uWorkU[];
                    accU = true;
                    break;
                }}
            }}
            alphaU *= 0.5;
            if (alphaU < 1e-6) break;
        }}
        if (!accU && !symFallback) {{
            matrix JS2 = vJacUSym(VhU, VhU, solver = UMFPACK, tgv = -1);
            duU[] = JS2^-1 * rhsU;
            duU[] = duU[] .* freeM;
            stepNormU = duU[].linfty;
            alphaU = (stepNormU > 0.5) ? min(1.0, 0.5 / stepNormU) : 1.0;
            for (int ls = 0; ls < 16; ++ls) {{
                uWorkU[] = uSaveU + alphaU * duU[];
                if (uWorkU[].min >= -0.5 && uWorkU[].max <= uLimMax) {{
                    gxU = dx(uWorkU); gyU = dy(uWorkU);
                    for (int e = 0; e < Th.nt; ++e) {{
                        real gx = -gxU[][e], gy = -gyU[][e];
                        real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
                        {aniso_body}
                        real sp2 = pow(twoF + epsU2, sp2ExpU);
                        q01U[][e] = sp2 * (-0.5 * g2F1);
                        q02U[][e] = sp2 * (-0.5 * g2F2);
                    }}
                    resTU = vResU(0, VhU);
                    resTU = resTU .* freeM;
                    real phiT = 0.5 * (resTU' * resTU);
                    if ((phiT == phiT) && phiT <= (1.0 - 1e-4 * alphaU) * phiCurrU) {{
                        uSol[] = uWorkU[];
                        accU = true;
                        break;
                    }}
                }}
                alphaU *= 0.5;
            }}
        }}
        if (!accU) {{
            uSol[] = uSaveU;
            stopReasonU = "line_search_failed";
            convU = false;
            break;
        }}

        cout << "[ITER]|" << phaseTag << "|" << pCurr << "|" << iter << "|" << resNormU
             << "|" << phiCurrU << "|" << alphaU << "|" << stepNormU << endl;

        if (alphaU >= 0.5 && stepNormU < tol) {{
            uWorkU[] = uSol[];
            gxU = dx(uWorkU); gyU = dy(uWorkU);
            for (int e = 0; e < Th.nt; ++e) {{
                real gx = -gxU[][e], gy = -gyU[][e];
                real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
                {aniso_body}
                real sp2 = pow(twoF + epsU2, sp2ExpU);
                q01U[][e] = sp2 * (-0.5 * g2F1);
                q02U[][e] = sp2 * (-0.5 * g2F2);
            }}
            resU = vResU(0, VhU);
            resU = resU .* freeM;
            resNormU = resU.linfty;
            if (resNormU < tol) {{
                convU = true;
                stopReasonU = "residual_met";
            }} else {{
                convU = false;
                stopReasonU = "small_step_high_res";
            }}
            break;
        }}
    }}

    if (!convU && stopReasonU == "max_iter") {{
        uWorkU[] = uSol[];
        gxU = dx(uWorkU); gyU = dy(uWorkU);
        for (int e = 0; e < Th.nt; ++e) {{
            real gx = -gxU[][e], gy = -gyU[][e];
            real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
            {aniso_body}
            real sp2 = pow(twoF + epsU2, sp2ExpU);
            q01U[][e] = sp2 * (-0.5 * g2F1);
            q02U[][e] = sp2 * (-0.5 * g2F2);
        }}
        resU = vResU(0, VhU);
        resU = resU .* freeM;
        resNormU = resU.linfty;
        phiCurrU = 0.5 * (resU' * resU);
        if (resNormU < tol) {{
            convU = true;
            stopReasonU = "residual_met";
        }}
    }}

    lastNewtonConv = convU;
    cout << "[DIAG]|" << phaseTag << "|" << pCurr << "|" << itU << "|" << resNormU
         << "|" << convU << "|" << Th.nt << "|" << stopReasonU
         << "|" << stepNormU << "|" << phiCurrU << endl;
}} // EOM

fespace Vh(Th, P1);
Vh v, u, uAdapt, w;

varf vInMask(uu, ww)  = on(1, uu = 1);
varf vOutMask(uu, ww) = on(2, uu = 1);
varf vBndMask(uu, ww) = on(1, 2, uu = 1);
real[int] inMask   = vInMask(0, Vh, tgv = 1);
real[int] outMask  = vOutMask(0, Vh, tgv = 1);
real[int] bndMask  = vBndMask(0, Vh, tgv = 1);
real[int] freeMask(Vh.ndof);
freeMask = 1.0;
freeMask -= bndMask;

// Exportar malla inicial con etiquetas exactas de mascara
{{
    ofstream fn("mesh_initial_nodes.csv");
    fn.precision(15);
    fn << "x,y,label\\n";
    for (int i = 0; i < Th.nv; ++i) {{
        int blab = (inMask[i] > 0.5) ? 1 : ((outMask[i] > 0.5) ? 2 : 0);
        fn << Th(i).x << "," << Th(i).y << "," << blab << "\\n";
    }}
    ofstream ft("mesh_initial_tris.csv");
    ft << "i0,i1,i2\\n";
    for (int e = 0; e < Th.nt; ++e) {{
        ft << Th[e][0] << "," << Th[e][1] << "," << Th[e][2] << "\\n";
    }}
}}

// Semilla inicial armonica (p = 2 isotropico)
solve HarmonicSeed(v, w, solver = UMFPACK) =
    int2d(Th)(dx(v)*dx(w) + dy(v)*dy(w))
  + on(1, v = 1)
  + on(2, v = 0);

real[int] pList = [{p_str}];
real pPrev = 2.0;

for (int kp = 0; kp < pList.n; ++kp) {{
    real p = pList[kp];
    if (kp > 0 && p >= pPrev) continue;

    if (abs(p - pPrev) > 1e-12 && p > 1.0 && pPrev > 1.0) {{
        real enOld = evalEnergy(v[], p, eps);
        Vh vPred = v;
        real expo = (pPrev - 1.0) / (p - 1.0);
        for (int i = 0; i < Vh.ndof; ++i) {{
            if (freeMask[i] > 0.5) {{
                real val = max(0.0, min(1.0, v[][i]));
                vPred[][i] = pow(val, expo);
            }}
        }}
        if (evalEnergy(vPred[], p, eps) < enOld) {{
            v = vPred;
        }}
    }}

    runNewtonPhase("initial", p, v, freeMask, eps, 0, 1)
    pPrev = p;
}}

real pFinal = pPrev;
real uOutCap = 1.0;

// Transformacion de Moser nodal (u visual) + campo recortado para adaptmesh (uAdapt)
{{
    real posMin = 1.0;
    for (int i = 0; i < Vh.ndof; ++i) {{
        if (freeMask[i] > 0.5 && v[][i] > 0.0 && v[][i] < posMin) posMin = v[][i];
    }}
    posMin = max(1e-300, posMin);
    real clipLow = 0.5 * posMin;
    real uCap = (1.0 - pFinal) * log(posMin);
    uOutCap = uCap;
    for (int i = 0; i < Vh.ndof; ++i) {{
        if (inMask[i] > 0.5) {{
            u[][i] = 0.0;
            uAdapt[][i] = 0.0;
        }} else if (outMask[i] > 0.5) {{
            u[][i] = (1.0 - pFinal) * log(clipLow);
            uAdapt[][i] = uCap;
        }} else {{
            real vVal = min(1.0, v[][i]);
            u[][i] = (1.0 - pFinal) * log(max(clipLow, vVal));
            uAdapt[][i] = (vVal > 0.0) ? min(uCap, (1.0 - pFinal) * log(vVal)) : uCap;
        }}
    }}
}}

int useUMode = {1 if use_u_mode else 0};
if (useUMode > 0) {{
    u = uAdapt;
    real[int] puList = [{pu_str}];
    for (int kpu = 0; kpu < puList.n; ++kpu) {{
        real pu = puList[kpu];
        runNewtonUPhase("initial_u", pu, u, freeMask, uEps, uOutCap)
        pFinal = pu;
    }}
    uAdapt = u;
    for (int i = 0; i < Vh.ndof; ++i) {{
        if (inMask[i] > 0.5) v[][i] = 1.0;
        else if (outMask[i] > 0.5) v[][i] = 0.0;
        else v[][i] = exp(max(-700.0, u[][i] / (1.0 - pFinal)));
    }}
}}
cout << "[TIME]|initial|" << (clock() - tStart) << endl;
{analytic_block_init}

// Pasadas de adaptmesh anisotropo guiadas por [uAdapt, v] (o u en modo logaritmico)
real[int] inMaskFinal = inMask;
real[int] outMaskFinal = outMask;
real[int] freeMaskFinal = freeMask;

for (int ipass = 1; ipass <= adaptPasses; ++ipass) {{
    real tPass = clock();
    if (useUMode > 0) {{
        Th = adaptmesh(Th, u, err = adaptErr, hmin = adaptHmin, hmax = adaptHmax, nbvx = adaptNbvx);
    }} else {{
        Th = adaptmesh(Th, [uAdapt, v], err = adaptErr, hmin = adaptHmin, hmax = adaptHmax, nbvx = adaptNbvx);
    }}
    cout << "[MESH]|adapt_" << ipass << "|" << Th.nv << "|" << Th.nt << endl;

    Vh vLin = v;
    Vh uAdaptInterp = uAdapt;
    Vh vExp, uA, uAdaptA, vA;

    varf vInA(uu, ww)  = on(1, uu = 1);
    varf vOutA(uu, ww) = on(2, uu = 1);
    varf vBndA(uu, ww) = on(1, 2, uu = 1);
    real[int] inMaskA   = vInA(0, Vh, tgv = 1);
    real[int] outMaskA  = vOutA(0, Vh, tgv = 1);
    real[int] bndMaskA  = vBndA(0, Vh, tgv = 1);
    real[int] freeMaskA(Vh.ndof);
    freeMaskA = 1.0;
    freeMaskA -= bndMaskA;

    string tagA = "adapt_" + ipass;
    if (useUMode > 0) {{
        uA = u;
        for (int i = 0; i < Vh.ndof; ++i) {{
            if (inMaskA[i] > 0.5) uA[][i] = 0.0;
            else if (outMaskA[i] > 0.5) uA[][i] = uOutCap;
            else uA[][i] = max(0.0, min(uOutCap, uA[][i]));
        }}
        runNewtonUPhase(tagA, pFinal, uA, freeMaskA, uEps, uOutCap)
        uAdaptA = uA;
        for (int i = 0; i < Vh.ndof; ++i) {{
            if (inMaskA[i] > 0.5) vA[][i] = 1.0;
            else if (outMaskA[i] > 0.5) vA[][i] = 0.0;
            else vA[][i] = exp(max(-700.0, uA[][i] / (1.0 - pFinal)));
        }}
    }} else {{
        for (int i = 0; i < Vh.ndof; ++i) {{
            if (inMaskA[i] > 0.5) {{
                vLin[][i] = 1.0;
                vExp[][i] = 1.0;
            }} else if (outMaskA[i] > 0.5) {{
                vLin[][i] = 0.0;
                vExp[][i] = 0.0;
            }} else {{
                vLin[][i] = max(0.0, min(1.0, vLin[][i]));
                vExp[][i] = max(0.0, min(1.0, exp(uAdaptInterp[][i] / (1.0 - pFinal))));
            }}
        }}

        real enLin = evalEnergy(vLin[], pFinal, eps);
        real enExp = evalEnergy(vExp[], pFinal, eps);
        vA = (enExp < enLin) ? vExp : vLin;

        if (eps < 1e-4) {{
            runNewtonPhase(tagA, pFinal, vA, freeMaskA, eps, 1, 0)
            if (!lastNewtonConv) {{
                real epsH1 = min(1e-3, max(eps * 100.0, 1e-4));
                real epsH2 = sqrt(epsH1 * eps);
                runNewtonPhase("homotopy_" + tagA + "_h1", pFinal, vA, freeMaskA, epsH1, 0, 1)
                if (epsH2 > eps * 1.5 && epsH2 < epsH1 * 0.7) {{
                    runNewtonPhase("homotopy_" + tagA + "_h2", pFinal, vA, freeMaskA, epsH2, 0, 1)
                }}
                runNewtonPhase(tagA, pFinal, vA, freeMaskA, eps, 0, 1)
            }}
        }} else {{
            runNewtonPhase(tagA, pFinal, vA, freeMaskA, eps, 0, 1)
        }}

        real posMinA = 1.0;
        for (int i = 0; i < Vh.ndof; ++i) {{
            if (freeMaskA[i] > 0.5 && vA[][i] > 0.0 && vA[][i] < posMinA) posMinA = vA[][i];
        }}
        posMinA = max(1e-300, posMinA);
        real clipLowA = 0.5 * posMinA;
        real uCapA = (1.0 - pFinal) * log(posMinA);
        for (int i = 0; i < Vh.ndof; ++i) {{
            if (inMaskA[i] > 0.5) {{
                uA[][i] = 0.0;
                uAdaptA[][i] = 0.0;
            }} else if (outMaskA[i] > 0.5) {{
                uA[][i] = (1.0 - pFinal) * log(clipLowA);
                uAdaptA[][i] = uCapA;
            }} else {{
                real vVal = min(1.0, vA[][i]);
                uA[][i] = (1.0 - pFinal) * log(max(clipLowA, vVal));
                uAdaptA[][i] = (vVal > 0.0) ? min(uCapA, (1.0 - pFinal) * log(vVal)) : uCapA;
            }}
        }}
    }}

    v = vA;
    u = uA;
    uAdapt = uAdaptA;
    inMaskFinal.resize(Vh.ndof); inMaskFinal = inMaskA;
    outMaskFinal.resize(Vh.ndof); outMaskFinal = outMaskA;
    freeMaskFinal.resize(Vh.ndof); freeMaskFinal = freeMaskA;

    cout << "[TIME]|adapt_" << ipass << "|" << (clock() - tPass) << endl;
}}
{analytic_block_final}

// Diagnostico de regularizacion y principio del maximo discreto en malla final
{{
    fespace PhF(Th, P0);
    PhF gxF = (useUMode > 0) ? dx(u) : dx(v), gyF = (useUMode > 0) ? dy(u) : dy(v);
    real epsChk = (useUMode > 0) ? uEps : eps;
    real areaTot = 0.0, areaReg = 0.0;
    for (int e = 0; e < Th.nt; ++e) {{
        real gx = (useUMode > 0) ? -gxF[][e] : gxF[][e];
        real gy = (useUMode > 0) ? -gyF[][e] : gyF[][e];
        real twoF = 0.0, g2F1 = 0.0, g2F2 = 0.0, hf11 = 0.0, hf12 = 0.0, hf22 = 0.0;
        {aniso_ebody}
        areaTot += Th[e].area;
        if (sqrt(max(0.0, twoF)) <= epsChk) areaReg += Th[e].area;
    }}
    real fracReg = (areaTot > 0.0) ? (areaReg / areaTot) : 0.0;
    real vMinPos = 1.0;
    int nViol = 0;
    for (int i = 0; i < Vh.ndof; ++i) {{
        if (freeMaskFinal[i] > 0.5) {{
            if (v[][i] <= 0.0 || v[][i] > 1.0) nViol += 1;
            if (v[][i] > 0.0 && v[][i] < vMinPos) vMinPos = v[][i];
        }}
    }}
    cout << "[REG]|" << fracReg << "|" << vMinPos << "|" << nViol << endl;
}}

// Exportar solucion final (CSV con etiquetas exactas de mascara + VTK)
{{
    ofstream fs("solution_nodes.csv");
    fs.precision(15);
    fs << "x,y,v,u,boundary_label\\n";
    for (int i = 0; i < Th.nv; ++i) {{
        int blab = (inMaskFinal[i] > 0.5) ? 1 : ((outMaskFinal[i] > 0.5) ? 2 : 0);
        fs << Th(i).x << "," << Th(i).y << "," << v[][i] << "," << u[][i] << "," << blab << "\\n";
    }}
    ofstream ft("solution_tris.csv");
    ft << "i0,i1,i2\\n";
    for (int e = 0; e < Th.nt; ++e) {{
        ft << Th[e][0] << "," << Th[e][1] << "," << Th[e][2] << "\\n";
    }}
}}

int[int] vtkOrder = [1, 1];
savevtk("solution.vtu", Th, u, v, dataname = "u v", order = vtkOrder);
cout << "[DONE]|" << pFinal << "|" << Th.nv << "|" << Th.nt << "|" << (clock() - tStart) << endl;
"""


def generate_mesh_only_edp(cfg: RunConfig) -> str:
    """Generate a minimal FreeFEM++ script that builds Th and exports CSV + .msh for C++."""
    sv = cfg.solver.validate_and_normalize()
    omega_decls, omega_terms = shape_to_freefem_borders(
        cfg.omega, prefix="Om", label=2, total_pts=sv.nbnd, is_hole=False
    )
    e0_comps = cfg.all_e0()
    pts_per_hole = max(32, sv.n_inner if len(e0_comps) == 1 else max(28, sv.n_inner // len(e0_comps)))
    e0_decls_parts: list[str] = []
    e0_terms_parts: list[str] = []
    for k_idx, comp in enumerate(e0_comps):
        pfx = "E0" if len(e0_comps) == 1 else f"E0c{k_idx}"
        d_str, t_str = shape_to_freefem_borders(
            comp, prefix=pfx, label=1, total_pts=pts_per_hole, is_hole=True
        )
        e0_decls_parts.append(d_str)
        e0_terms_parts.append(t_str)
    e0_decls = "\n".join(e0_decls_parts)
    e0_terms = " + ".join(e0_terms_parts)

    return f"""// Auto-generated mesh-only script for C++ hybrid backend
{omega_decls}
{e0_decls}

mesh Th = buildmesh({omega_terms} + {e0_terms});
savemesh(Th, "mesh_current.msh");
cout << "[MESH]|initial|" << Th.nv << "|" << Th.nt << endl;

fespace Vh(Th, P1);
varf vInMask(uu, ww)  = on(1, uu = 1);
varf vOutMask(uu, ww) = on(2, uu = 1);
real[int] inMask  = vInMask(0, Vh, tgv = 1);
real[int] outMask = vOutMask(0, Vh, tgv = 1);

{{
    ofstream fn("mesh_initial_nodes.csv");
    fn.precision(15);
    fn << "x,y,label\\n";
    for (int i = 0; i < Th.nv; ++i) {{
        int blab = (inMask[i] > 0.5) ? 1 : ((outMask[i] > 0.5) ? 2 : 0);
        fn << Th(i).x << "," << Th(i).y << "," << blab << "\\n";
    }}
    ofstream ft("mesh_initial_tris.csv");
    ft << "i0,i1,i2\\n";
    for (int e = 0; e < Th.nt; ++e) {{
        ft << Th[e][0] << "," << Th[e][1] << "," << Th[e][2] << "\\n";
    }}
}}
"""


def generate_adapt_only_edp(cfg: RunConfig, p_final: float, ipass: int) -> str:
    """Generate a FreeFEM++ adaptmesh script taking adapt_input.dat -> adapted CSVs."""
    sv = cfg.solver.validate_and_normalize()
    return f"""// Auto-generated adaptmesh-only script for C++ hybrid backend
mesh Th = readmesh("mesh_current.msh");
fespace Vh(Th, P1);
Vh v, uAdapt;
{{
    ifstream fin("adapt_input.dat");
    for (int i = 0; i < Vh.ndof; ++i) {{
        fin >> v[][i] >> uAdapt[][i];
    }}
}}

Th = adaptmesh(Th, [uAdapt, v], err = {sv.adapt_err:.15g}, hmin = {sv.adapt_hmin:.15g}, hmax = {sv.adapt_hmax:.15g}, nbvx = {sv.adapt_nbvx});
savemesh(Th, "mesh_current.msh");
cout << "[MESH]|adapt_{ipass}|" << Th.nv << "|" << Th.nt << endl;

Vh vLin = v;
Vh uAdaptInterp = uAdapt;
varf vInA(uu, ww)  = on(1, uu = 1);
varf vOutA(uu, ww) = on(2, uu = 1);
real[int] inMaskA  = vInA(0, Vh, tgv = 1);
real[int] outMaskA = vOutA(0, Vh, tgv = 1);
real pFin = {p_final:.15g};

{{
    ofstream fn("adapted_nodes.csv");
    fn.precision(15);
    fn << "x,y,label\\n";
    ofstream fs("adapted_seed.csv");
    fs.precision(15);
    fs << "x,y,v_lin,v_exp,label\\n";
    for (int i = 0; i < Th.nv; ++i) {{
        int blab = (inMaskA[i] > 0.5) ? 1 : ((outMaskA[i] > 0.5) ? 2 : 0);
        real vl = (blab == 1) ? 1.0 : ((blab == 2) ? 0.0 : max(0.0, min(1.0, vLin[][i])));
        real ve = (blab == 1) ? 1.0 : ((blab == 2) ? 0.0 : max(0.0, min(1.0, exp(uAdaptInterp[][i] / (1.0 - pFin)))));
        fn << Th(i).x << "," << Th(i).y << "," << blab << "\\n";
        fs << Th(i).x << "," << Th(i).y << "," << vl << "," << ve << "," << blab << "\\n";
    }}
    ofstream ft("adapted_tris.csv");
    ft << "i0,i1,i2\\n";
    for (int e = 0; e < Th.nt; ++e) {{
        ft << Th[e][0] << "," << Th[e][1] << "," << Th[e][2] << "\\n";
    }}
}}
"""
