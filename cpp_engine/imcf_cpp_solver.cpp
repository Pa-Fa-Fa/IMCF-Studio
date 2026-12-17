#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dd_real.hpp"
#include "sparse_ldlt.hpp"
#include "anisotropy.hpp"

namespace imcf {

struct MeshData {
    int nv = 0;
    int nt = 0;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<int> label; // 1 = E0, 2 = dOmega, 0 = interior
    std::vector<int> tri;   // 3 * nt
};

struct ElemGeom {
    double area = 0.0;
    double det = 0.0;
    double gx[3]{};
    double gy[3]{};
};

inline bool load_mesh_nodes(const std::string& path, MeshData& m) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    if (!std::getline(in, line)) return false; // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        double xx = 0.0, yy = 0.0;
        int lab = 0;
        if (!(ss >> xx >> yy >> lab)) continue;
        m.x.push_back(xx);
        m.y.push_back(yy);
        m.label.push_back(lab);
    }
    m.nv = static_cast<int>(m.x.size());
    return m.nv > 0;
}

inline bool load_mesh_tris(const std::string& path, MeshData& m) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    if (!std::getline(in, line)) return false;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        int i0 = 0, i1 = 0, i2 = 0;
        if (!(ss >> i0 >> i1 >> i2)) continue;
        m.tri.push_back(i0);
        m.tri.push_back(i1);
        m.tri.push_back(i2);
    }
    m.nt = static_cast<int>(m.tri.size() / 3);
    return m.nt > 0;
}

// Optional seed CSV: either 3 cols (v_lin, v_exp, label via x,y,v_lin,v_exp,label) or x,y,v,u,label
inline bool load_seed_csv(
    const std::string& path,
    int nv,
    std::vector<double>& v_lin,
    std::vector<double>& v_exp,
    bool& has_dual_seed
) {
    std::ifstream in(path);
    if (!in) return false;
    std::string header;
    if (!std::getline(in, header)) return false;
    has_dual_seed = (header.find("v_lin") != std::string::npos);

    v_lin.assign(nv, 0.0);
    v_exp.assign(nv, 0.0);
    std::string line;
    int idx = 0;
    while (std::getline(in, line) && idx < nv) {
        if (line.empty()) continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream ss(line);
        double xx = 0.0, yy = 0.0, c3 = 0.0, c4 = 0.0;
        int lab = 0;
        if (!(ss >> xx >> yy >> c3 >> c4 >> lab)) return false;
        v_lin[idx] = c3;
        v_exp[idx] = c4;
        ++idx;
    }
    return idx == nv;
}

template <typename Scalar>
struct ElemWork {
    Scalar r[3]{};
    Scalar k[6]{}; // symmetric upper: (0,0),(0,1),(0,2),(1,1),(1,2),(2,2)
    Scalar en_term = Scalar(0.0);
};

struct SolverOptions {
    std::string mesh_nodes;
    std::string mesh_tris;
    std::string seed_nodes;
    std::string out_nodes = "solution_nodes.csv";
    std::string out_tris = "solution_tris.csv";
    std::string phase = "initial";
    std::string precision = "double";
    std::string aniso_kind = "isotropic";
    std::vector<double> p_list = {2.0, 1.5, 1.25, 1.15, 1.1};
    double eps = 5e-10;
    double tol = 1e-11;
    int max_iter = 40;
    double a = 1.5;
    double b = 0.8;
    double theta = 0.0;
    int n_sides = 6;
    int q = 8;
    double sigma = 0.05;
    bool allow_homotopy = false;
};

template <typename Scalar>
Scalar eval_energy(
    const MeshData& mesh,
    const std::vector<ElemGeom>& geom,
    const AnisoSpec<Scalar>& aniso,
    const std::vector<Scalar>& v,
    double p_curr,
    double eps_val,
    bool is_isotropic_p2
) {
    using ST = ScalarTraits<Scalar>;
    const Scalar eps2 = ST::from_double(eps_val) * ST::from_double(eps_val);
    const Scalar half_p = ST::from_double(0.5 * p_curr);
    const int nt = mesh.nt;
    std::vector<double> elem_en(nt, 0.0);

    if (sizeof(Scalar) == sizeof(double)) {
        // Direct summation in double precision via element scratch buffer (reproducible order)
    }
    std::vector<Scalar> en_vec(nt, Scalar(0.0));

    #pragma omp parallel for schedule(static)
    for (int e = 0; e < nt; ++e) {
        const int i0 = mesh.tri[3 * e];
        const int i1 = mesh.tri[3 * e + 1];
        const int i2 = mesh.tri[3 * e + 2];
        const ElemGeom& eg = geom[e];
        const Scalar& v0 = v[i0];
        const Scalar& v1 = v[i1];
        const Scalar& v2 = v[i2];
        Scalar gx = v0 * ST::from_double(eg.gx[0]) + v1 * ST::from_double(eg.gx[1]) + v2 * ST::from_double(eg.gx[2]);
        Scalar gy = v0 * ST::from_double(eg.gy[0]) + v1 * ST::from_double(eg.gy[1]) + v2 * ST::from_double(eg.gy[2]);
        Scalar twoF, g1, g2, h11, h12, h22;
        if (is_isotropic_p2) {
            twoF = gx * gx + gy * gy;
        } else {
            eval_aniso<Scalar>(aniso, gx, gy, twoF, g1, g2, h11, h12, h22);
        }
        Scalar S = twoF + eps2;
        Scalar term = is_isotropic_p2 ? S : ST::pow(S, half_p);
        en_vec[e] = ST::from_double(eg.area) * term;
    }

    Scalar tot(0.0);
    for (int e = 0; e < nt; ++e) tot += en_vec[e];
    return tot / ST::from_double(p_curr);
}

template <typename Scalar>
bool run_newton_phase(
    const SolverOptions& opt,
    const MeshData& mesh,
    const std::vector<ElemGeom>& geom,
    const AnisoSpec<Scalar>& aniso,
    const std::vector<int>& free_of_vert,
    const std::vector<int>& vert_of_free,
    const RCMOrdering& rcm,
    SkylineLDLT<Scalar>& H,
    std::vector<Scalar>& v,
    const std::string& phase_tag,
    double p_curr,
    double eps_val,
    bool force_isotropic,
    bool stop_on_damped,
    bool diag_on_fail
) {
    using ST = ScalarTraits<Scalar>;
    const int nt = mesh.nt;
    const int n_free = static_cast<int>(vert_of_free.size());
    const Scalar eps2 = ST::from_double(eps_val) * ST::from_double(eps_val);
    const Scalar sp2_exp = ST::from_double(0.5 * (p_curr - 2.0));
    const Scalar half_p = ST::from_double(0.5 * p_curr);
    const Scalar tol_s = ST::from_double(opt.tol);
    const Scalar eps_mach = (sizeof(Scalar) > sizeof(double)) ? ST::from_double(1e-28) : ST::from_double(1e-13);

    std::vector<ElemWork<Scalar>> ework(nt);
    std::vector<Scalar> res(n_free, Scalar(0.0)), rhs(n_free, Scalar(0.0)), du_free(n_free, Scalar(0.0));
    std::vector<Scalar> v_save(mesh.nv, Scalar(0.0)), v_trial(mesh.nv, Scalar(0.0));

    int iters = 0;
    int consec_damped = 0;
    bool conv = false;
    std::string stop_reason = "max_iter";
    Scalar res_norm = ST::from_double(1e30);
    Scalar step_norm = Scalar(0.0);
    Scalar en_curr = Scalar(0.0);

    auto assemble_res_hess = [&](bool need_hess, Scalar& out_en, Scalar& out_res_norm) {
        #pragma omp parallel for schedule(static)
        for (int e = 0; e < nt; ++e) {
            const int i0 = mesh.tri[3 * e];
            const int i1 = mesh.tri[3 * e + 1];
            const int i2 = mesh.tri[3 * e + 2];
            const ElemGeom& eg = geom[e];
            Scalar gx = v[i0] * ST::from_double(eg.gx[0]) + v[i1] * ST::from_double(eg.gx[1]) + v[i2] * ST::from_double(eg.gx[2]);
            Scalar gy = v[i0] * ST::from_double(eg.gy[0]) + v[i1] * ST::from_double(eg.gy[1]) + v[i2] * ST::from_double(eg.gy[2]);

            Scalar twoF, g2F1, g2F2, hf11, hf12, hf22;
            if (force_isotropic) {
                twoF = gx * gx + gy * gy;
                g2F1 = Scalar(2.0) * gx;
                g2F2 = Scalar(2.0) * gy;
                hf11 = Scalar(1.0);
                hf12 = Scalar(0.0);
                hf22 = Scalar(1.0);
            } else {
                eval_aniso<Scalar>(aniso, gx, gy, twoF, g2F1, g2F2, hf11, hf12, hf22);
            }

            Scalar S = twoF + eps2;
            Scalar sp2 = (force_isotropic && std::abs(p_curr - 2.0) < 1e-12) ? Scalar(1.0) : ST::pow(S, sp2_exp);
            Scalar q1 = Scalar(0.5) * sp2 * g2F1;
            Scalar q2 = Scalar(0.5) * sp2 * g2F2;
            Scalar area_s = ST::from_double(eg.area);
            Scalar en_t = (force_isotropic && std::abs(p_curr - 2.0) < 1e-12) ? (area_s * S) : (area_s * ST::pow(S, half_p));

            ElemWork<Scalar>& w = ework[e];
            w.en_term = en_t;
            Scalar pgx[3] = {ST::from_double(eg.gx[0]), ST::from_double(eg.gx[1]), ST::from_double(eg.gx[2])};
            Scalar pgy[3] = {ST::from_double(eg.gy[0]), ST::from_double(eg.gy[1]), ST::from_double(eg.gy[2])};
            for (int a = 0; a < 3; ++a) {
                w.r[a] = area_s * (q1 * pgx[a] + q2 * pgy[a]);
            }

            if (need_hess) {
                Scalar c = ST::from_double((p_curr - 2.0) * 0.25) / S;
                Scalar k11 = sp2 * (hf11 + c * g2F1 * g2F1);
                Scalar k12 = sp2 * (hf12 + c * g2F1 * g2F2);
                Scalar k22 = sp2 * (hf22 + c * g2F2 * g2F2);
                int ptr = 0;
                for (int a = 0; a < 3; ++a) {
                    Scalar kx = k11 * pgx[a] + k12 * pgy[a];
                    Scalar ky = k12 * pgx[a] + k22 * pgy[a];
                    for (int b = a; b < 3; ++b) {
                        w.k[ptr++] = area_s * (kx * pgx[b] + ky * pgy[b]);
                    }
                }
            }
        }

        std::fill(res.begin(), res.end(), Scalar(0.0));
        if (need_hess) H.zero();
        out_en = Scalar(0.0);

        for (int e = 0; e < nt; ++e) {
            const ElemWork<Scalar>& w = ework[e];
            out_en += w.en_term;
            int nf[3] = {-1, -1, -1};
            for (int a = 0; a < 3; ++a) {
                int f_old = free_of_vert[mesh.tri[3 * e + a]];
                if (f_old >= 0) {
                    int f_new = rcm.inv_perm[f_old];
                    nf[a] = f_new;
                    res[f_new] += w.r[a];
                }
            }
            if (need_hess) {
                int ptr = 0;
                for (int a = 0; a < 3; ++a) {
                    for (int b = a; b < 3; ++b) {
                        const Scalar& val = w.k[ptr++];
                        if (nf[a] >= 0 && nf[b] >= 0) {
                            H.add_entry(nf[a], nf[b], val);
                        }
                    }
                }
            }
        }

        out_en = out_en / ST::from_double(p_curr);
        out_res_norm = Scalar(0.0);
        for (int i = 0; i < n_free; ++i) {
            Scalar av = ST::abs(res[i]);
            if (av > out_res_norm) out_res_norm = av;
        }
    };

    for (int iter = 1; iter <= opt.max_iter; ++iter) {
        iters = iter;
        assemble_res_hess(true, en_curr, res_norm);
        if (!ST::isfinite(res_norm) || !ST::isfinite(en_curr) || ST::to_double(res_norm) > 1e200) {
            stop_reason = "nonfinite";
            conv = false;
            break;
        }
        if (res_norm < tol_s) {
            conv = true;
            stop_reason = "residual_met";
            if (phase_tag != "_harmonic_seed") {
                std::cout << "[ITER]|" << phase_tag << "|" << p_curr << "|" << iter << "|"
                          << std::setprecision(15) << ST::to_double(res_norm) << "|"
                          << ST::to_double(en_curr) << "|1|0\n";
            }
            break;
        }

        for (int i = 0; i < n_free; ++i) rhs[i] = -res[i];
        bool ok_fac = H.factorize();
        if (ok_fac) {
            H.solve(rhs, du_free);
        }

        step_norm = Scalar(0.0);
        Scalar slope(0.0);
        bool valid_dir = ok_fac;
        if (valid_dir) {
            for (int i = 0; i < n_free; ++i) {
                if (!ST::isfinite(du_free[i])) {
                    valid_dir = false;
                    break;
                }
                Scalar ad = ST::abs(du_free[i]);
                if (ad > step_norm) step_norm = ad;
                slope += res[i] * du_free[i];
            }
            if (!(slope < Scalar(0.0))) valid_dir = false;
        }

        if (!valid_dir) {
            // Steepest-descent safeguard
            step_norm = Scalar(0.0);
            slope = Scalar(0.0);
            double gscale = (ST::to_double(res_norm) > 0.0)
                ? std::min(1.0, 0.25 / ST::to_double(res_norm))
                : 1.0;
            Scalar gs = ST::from_double(gscale);
            for (int i = 0; i < n_free; ++i) {
                du_free[i] = -gs * res[i];
                Scalar ad = ST::abs(du_free[i]);
                if (ad > step_norm) step_norm = ad;
                slope += res[i] * du_free[i];
            }
            if (!(slope < Scalar(0.0))) {
                stop_reason = "line_search_failed";
                conv = false;
                break;
            }
        }

        Scalar en_scale = (ST::abs(en_curr) > Scalar(1.0)) ? ST::abs(en_curr) : Scalar(1.0);
        Scalar en_tol = eps_mach * en_scale;
        v_save = v;
        double alpha = 1.0;
        bool accepted = false;

        if (-slope <= en_tol) {
            v = v_save;
            for (int i = 0; i < n_free; ++i) v[vert_of_free[rcm.perm[i]]] += du_free[i];
            Scalar en_t, rt_norm;
            assemble_res_hess(false, en_t, rt_norm);
            if (ST::isfinite(rt_norm) && rt_norm <= res_norm) {
                accepted = true;
            }
        }

        if (!accepted) {
            while (alpha > 1e-6) {
                Scalar a_s = ST::from_double(alpha);
                v = v_save;
                for (int i = 0; i < n_free; ++i) {
                    v[vert_of_free[rcm.perm[i]]] += a_s * du_free[i];
                }
                Scalar en_t = eval_energy<Scalar>(mesh, geom, aniso, v, p_curr, eps_val, force_isotropic);
                if (ST::isfinite(en_t) && en_t <= en_curr + ST::from_double(1e-4) * a_s * slope) {
                    accepted = true;
                    break;
                }
                double alpha_next = 0.5 * alpha;
                if (ST::isfinite(en_t)) {
                    double denom_q = 2.0 * ST::to_double(en_t - en_curr - slope * a_s);
                    if (denom_q > 0.0) {
                        double alpha_q = -ST::to_double(slope) * alpha * alpha / denom_q;
                        if (std::isfinite(alpha_q)) {
                            alpha_next = std::max(0.1 * alpha, std::min(0.5 * alpha, alpha_q));
                        }
                    }
                }
                alpha = alpha_next;
            }
        }

        if (!accepted) {
            v = v_save;
            stop_reason = "line_search_failed";
            conv = false;
            break;
        }

        if (phase_tag != "_harmonic_seed") {
            std::cout << "[ITER]|" << phase_tag << "|" << p_curr << "|" << iter << "|"
                      << std::setprecision(15) << ST::to_double(res_norm) << "|"
                      << ST::to_double(en_curr) << "|" << alpha << "|"
                      << ST::to_double(step_norm) << "\n";
        }

        if (alpha <= 0.25) consec_damped += 1;
        else consec_damped = 0;

        if (alpha >= 0.5 && step_norm < tol_s) {
            assemble_res_hess(false, en_curr, res_norm);
            if (res_norm < tol_s) {
                conv = true;
                stop_reason = "residual_met";
            } else {
                conv = false;
                stop_reason = "small_step_high_res";
            }
            break;
        }

        if (stop_on_damped && consec_damped >= 6) {
            stop_reason = "stalled_damped";
            conv = false;
            break;
        }
    }

    if (!conv && (stop_reason == "max_iter" || stop_reason == "stalled_damped")) {
        assemble_res_hess(false, en_curr, res_norm);
        if (res_norm < tol_s) {
            conv = true;
            stop_reason = "residual_met";
        }
    }

    if ((phase_tag != "_harmonic_seed") && (conv || diag_on_fail)) {
        std::cout << "[DIAG]|" << phase_tag << "|" << p_curr << "|" << iters << "|"
                  << std::setprecision(15) << ST::to_double(res_norm) << "|"
                  << (conv ? 1 : 0) << "|" << nt << "|" << stop_reason << "|"
                  << ST::to_double(step_norm) << "|" << ST::to_double(en_curr) << "\n";
    }
    return conv;
}

template <typename Scalar>
int run_solver(const SolverOptions& opt) {
    using ST = ScalarTraits<Scalar>;
    auto t0 = std::chrono::steady_clock::now();

    MeshData mesh;
    if (!load_mesh_nodes(opt.mesh_nodes, mesh)) {
        std::cerr << "Failed to load nodes: " << opt.mesh_nodes << "\n";
        return 2;
    }
    if (!load_mesh_tris(opt.mesh_tris, mesh)) {
        std::cerr << "Failed to load tris: " << opt.mesh_tris << "\n";
        return 2;
    }

    std::vector<ElemGeom> geom(mesh.nt);
    for (int e = 0; e < mesh.nt; ++e) {
        int i0 = mesh.tri[3 * e], i1 = mesh.tri[3 * e + 1], i2 = mesh.tri[3 * e + 2];
        double x0 = mesh.x[i0], y0 = mesh.y[i0];
        double x1 = mesh.x[i1], y1 = mesh.y[i1];
        double x2 = mesh.x[i2], y2 = mesh.y[i2];
        double det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        ElemGeom& g = geom[e];
        g.det = det;
        g.area = 0.5 * std::abs(det);
        g.gx[0] = (y1 - y2) / det; g.gy[0] = (x2 - x1) / det;
        g.gx[1] = (y2 - y0) / det; g.gy[1] = (x0 - x2) / det;
        g.gx[2] = (y0 - y1) / det; g.gy[2] = (x1 - x0) / det;
    }

    std::vector<int> free_of_vert(mesh.nv, -1);
    std::vector<int> vert_of_free;
    for (int i = 0; i < mesh.nv; ++i) {
        if (mesh.label[i] == 0) {
            free_of_vert[i] = static_cast<int>(vert_of_free.size());
            vert_of_free.push_back(i);
        }
    }
    const int n_free = static_cast<int>(vert_of_free.size());
    std::vector<int> tri_free(3 * mesh.nt, -1);
    for (size_t k = 0; k < tri_free.size(); ++k) {
        tri_free[k] = free_of_vert[mesh.tri[k]];
    }
    RCMOrdering rcm = build_rcm_skyline_profile(n_free, tri_free);
    SkylineLDLT<Scalar> H(rcm.first_col);
    AnisoSpec<Scalar> aniso = make_aniso_spec<Scalar>(
        opt.aniso_kind, opt.a, opt.b, opt.theta, opt.n_sides, opt.q, opt.sigma
    );

    std::vector<Scalar> v(mesh.nv, Scalar(0.0));
    for (int i = 0; i < mesh.nv; ++i) {
        v[i] = (mesh.label[i] == 1) ? Scalar(1.0) : Scalar(0.0);
    }

    bool have_seed = false;
    if (!opt.seed_nodes.empty()) {
        std::vector<double> v_lin, v_exp;
        bool dual_seed = false;
        if (load_seed_csv(opt.seed_nodes, mesh.nv, v_lin, v_exp, dual_seed)) {
            have_seed = true;
            std::vector<Scalar> va(mesh.nv, Scalar(0.0)), vb(mesh.nv, Scalar(0.0));
            for (int i = 0; i < mesh.nv; ++i) {
                if (mesh.label[i] == 1) {
                    va[i] = Scalar(1.0);
                    vb[i] = Scalar(1.0);
                } else if (mesh.label[i] == 2) {
                    va[i] = Scalar(0.0);
                    vb[i] = Scalar(0.0);
                } else {
                    va[i] = ST::from_double(std::max(0.0, std::min(1.0, v_lin[i])));
                    vb[i] = ST::from_double(std::max(0.0, std::min(1.0, v_exp[i])));
                }
            }
            if (dual_seed) {
                double p_eval = opt.p_list.back();
                Scalar en_a = eval_energy<Scalar>(mesh, geom, aniso, va, p_eval, opt.eps, false);
                Scalar en_b = eval_energy<Scalar>(mesh, geom, aniso, vb, p_eval, opt.eps, false);
                v = (en_b < en_a) ? vb : va;
            } else {
                v = va;
            }
        }
    }

    if (!have_seed) {
        // Initial harmonic seed (isotropic p = 2)
        run_newton_phase<Scalar>(
            opt, mesh, geom, aniso, free_of_vert, vert_of_free, rcm, H, v,
            "_harmonic_seed", 2.0, opt.eps, true, false, false
        );
    }

    double p_prev = 2.0;
    double p_final = opt.p_list.back();

    for (size_t kp = 0; kp < opt.p_list.size(); ++kp) {
        double p = opt.p_list[kp];
        if (!have_seed && kp > 0 && p >= p_prev) continue;

        if (!have_seed && std::abs(p - p_prev) > 1e-12 && p > 1.0 && p_prev > 1.0) {
            Scalar en_old = eval_energy<Scalar>(mesh, geom, aniso, v, p, opt.eps, false);
            std::vector<Scalar> v_pred = v;
            double expo = (p_prev - 1.0) / (p - 1.0);
            for (int f = 0; f < n_free; ++f) {
                int idx = vert_of_free[f];
                double val = std::max(0.0, std::min(1.0, ST::to_double(v[idx])));
                v_pred[idx] = ST::from_double(std::pow(val, expo));
            }
            if (eval_energy<Scalar>(mesh, geom, aniso, v_pred, p, opt.eps, false) < en_old) {
                v = std::move(v_pred);
            }
        }

        if (opt.allow_homotopy && opt.eps < 1e-4) {
            bool ok = run_newton_phase<Scalar>(
                opt, mesh, geom, aniso, free_of_vert, vert_of_free, rcm, H, v,
                opt.phase, p, opt.eps, false, true, false
            );
            if (!ok) {
                double eps_h1 = std::min(1e-3, std::max(opt.eps * 100.0, 1e-4));
                double eps_h2 = std::sqrt(eps_h1 * opt.eps);
                run_newton_phase<Scalar>(
                    opt, mesh, geom, aniso, free_of_vert, vert_of_free, rcm, H, v,
                    "homotopy_" + opt.phase + "_h1", p, eps_h1, false, false, true
                );
                if (eps_h2 > opt.eps * 1.5 && eps_h2 < eps_h1 * 0.7) {
                    run_newton_phase<Scalar>(
                        opt, mesh, geom, aniso, free_of_vert, vert_of_free, rcm, H, v,
                        "homotopy_" + opt.phase + "_h2", p, eps_h2, false, false, true
                    );
                }
                run_newton_phase<Scalar>(
                    opt, mesh, geom, aniso, free_of_vert, vert_of_free, rcm, H, v,
                    opt.phase, p, opt.eps, false, false, true
                );
            }
        } else {
            run_newton_phase<Scalar>(
                opt, mesh, geom, aniso, free_of_vert, vert_of_free, rcm, H, v,
                opt.phase, p, opt.eps, false, false, true
            );
        }
        p_prev = p;
        p_final = p;
    }

    // Moser u = (1 - pFinal) log(v) and regularization stats
    Scalar pos_min(1.0);
    int n_viol = 0;
    for (int f = 0; f < n_free; ++f) {
        const Scalar& val = v[vert_of_free[f]];
        if (val <= Scalar(0.0) || val > Scalar(1.0)) n_viol += 1;
        if (val > Scalar(0.0) && val < pos_min) pos_min = val;
    }
    if (!(pos_min > ST::from_double(1e-300))) pos_min = ST::from_double(1e-300);
    Scalar clip_low = Scalar(0.5) * pos_min;
    Scalar one_mp = ST::from_double(1.0 - p_final);
    std::vector<double> u_out(mesh.nv, 0.0);
    Scalar u_out_val = one_mp * ST::log(clip_low);
    for (int i = 0; i < mesh.nv; ++i) {
        if (mesh.label[i] == 1) {
            u_out[i] = 0.0;
        } else if (mesh.label[i] == 2) {
            u_out[i] = ST::to_double(u_out_val);
        } else {
            Scalar clamped = (v[i] > Scalar(1.0)) ? Scalar(1.0) : v[i];
            if (clamped < clip_low) clamped = clip_low;
            u_out[i] = ST::to_double(one_mp * ST::log(clamped));
        }
    }

    double area_tot = 0.0, area_reg = 0.0;
    for (int e = 0; e < mesh.nt; ++e) {
        int i0 = mesh.tri[3 * e], i1 = mesh.tri[3 * e + 1], i2 = mesh.tri[3 * e + 2];
        const ElemGeom& eg = geom[e];
        Scalar gx = v[i0] * ST::from_double(eg.gx[0]) + v[i1] * ST::from_double(eg.gx[1]) + v[i2] * ST::from_double(eg.gx[2]);
        Scalar gy = v[i0] * ST::from_double(eg.gy[0]) + v[i1] * ST::from_double(eg.gy[1]) + v[i2] * ST::from_double(eg.gy[2]);
        Scalar twoF, g1, g2, h11, h12, h22;
        eval_aniso<Scalar>(aniso, gx, gy, twoF, g1, g2, h11, h12, h22);
        area_tot += eg.area;
        double phi_val = (ST::to_double(twoF) > 0.0) ? std::sqrt(ST::to_double(twoF)) : 0.0;
        if (phi_val <= opt.eps) area_reg += eg.area;
    }
    double frac_reg = (area_tot > 0.0) ? (area_reg / area_tot) : 0.0;

    {
        std::ofstream fn(opt.out_nodes);
        fn << std::setprecision(15);
        fn << "x,y,v,u,boundary_label\n";
        for (int i = 0; i < mesh.nv; ++i) {
            fn << mesh.x[i] << "," << mesh.y[i] << "," << ST::to_double(v[i])
               << "," << u_out[i] << "," << mesh.label[i] << "\n";
        }
        std::ofstream ft(opt.out_tris);
        ft << "i0,i1,i2\n";
        for (int e = 0; e < mesh.nt; ++e) {
            ft << mesh.tri[3 * e] << "," << mesh.tri[3 * e + 1] << "," << mesh.tri[3 * e + 2] << "\n";
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double cpu_s = std::chrono::duration<double>(t1 - t0).count();
    std::cout << std::setprecision(12);
    std::cout << "[REG]|" << frac_reg << "|" << ST::to_double(pos_min) << "|" << n_viol << "\n";
    std::cout << "[DONE]|" << p_final << "|" << mesh.nv << "|" << mesh.nt << "|" << cpu_s << "\n";
    return 0;
}

}  // namespace imcf

static std::vector<double> parse_p_list(const std::string& s) {
    std::vector<double> out;
    std::string copy = s;
    std::replace(copy.begin(), copy.end(), ',', ' ');
    std::istringstream ss(copy);
    double val = 0.0;
    while (ss >> val) out.push_back(val);
    if (out.empty()) out.push_back(1.1);
    return out;
}

int main(int argc, char** argv) {
    imcf::SolverOptions opt;
    for (int i = 1; i + 1 < argc; ++i) {
        std::string key = argv[i];
        std::string val = argv[i + 1];
        if (key == "--mesh-nodes") { opt.mesh_nodes = val; ++i; }
        else if (key == "--mesh-tris") { opt.mesh_tris = val; ++i; }
        else if (key == "--seed-nodes") { opt.seed_nodes = val; ++i; }
        else if (key == "--out-nodes") { opt.out_nodes = val; ++i; }
        else if (key == "--out-tris") { opt.out_tris = val; ++i; }
        else if (key == "--phase") { opt.phase = val; ++i; }
        else if (key == "--precision") { opt.precision = val; ++i; }
        else if (key == "--aniso") { opt.aniso_kind = val; ++i; }
        else if (key == "--p-list") { opt.p_list = parse_p_list(val); ++i; }
        else if (key == "--eps") { opt.eps = std::stod(val); ++i; }
        else if (key == "--tol") { opt.tol = std::stod(val); ++i; }
        else if (key == "--max-iter") { opt.max_iter = std::stoi(val); ++i; }
        else if (key == "--a") { opt.a = std::stod(val); ++i; }
        else if (key == "--b") { opt.b = std::stod(val); ++i; }
        else if (key == "--theta") { opt.theta = std::stod(val); ++i; }
        else if (key == "--n-sides") { opt.n_sides = std::stoi(val); ++i; }
        else if (key == "--q") { opt.q = std::stoi(val); ++i; }
        else if (key == "--sigma") { opt.sigma = std::stod(val); ++i; }
        else if (key == "--homotopy") { opt.allow_homotopy = (std::stoi(val) != 0); ++i; }
    }

    if (opt.mesh_nodes.empty() || opt.mesh_tris.empty()) {
        std::cerr << "Usage: imcf_cpp_solver --mesh-nodes <csv> --mesh-tris <csv> [options]\n";
        return 1;
    }

    if (opt.precision == "dd") {
        return imcf::run_solver<imcf::dd_real>(opt);
    }
    return imcf::run_solver<double>(opt);
}
