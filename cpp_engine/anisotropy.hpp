#pragma once

#include <cmath>
#include <string>
#include <vector>
#include "dd_real.hpp"

namespace imcf {

enum class AnisoKind {
    Isotropic,
    Elliptic,
    CrystalSmooth
};

template <typename Scalar>
struct AnisoSpec {
    AnisoKind kind = AnisoKind::Isotropic;
    Scalar a11 = Scalar(1.0);
    Scalar a12 = Scalar(0.0);
    Scalar a22 = Scalar(1.0);
    int m_half = 3;
    int q = 8;
    Scalar sig2 = Scalar(0.0025);
    std::vector<Scalar> hexC;
    std::vector<Scalar> hexS;
};

template <typename Scalar>
inline AnisoSpec<Scalar> make_aniso_spec(
    const std::string& kind_str,
    double a,
    double b,
    double theta_deg,
    int n_sides,
    int q,
    double sigma
) {
    AnisoSpec<Scalar> sp;
    constexpr double kPi = 3.14159265358979323846;
    double th = theta_deg * (kPi / 180.0);
    if (kind_str == "elliptic") {
        sp.kind = AnisoKind::Elliptic;
        double c = std::cos(th), s = std::sin(th);
        double a2 = a * a, b2 = b * b;
        sp.a11 = ScalarTraits<Scalar>::from_double(a2 * c * c + b2 * s * s);
        sp.a12 = ScalarTraits<Scalar>::from_double((a2 - b2) * c * s);
        sp.a22 = ScalarTraits<Scalar>::from_double(a2 * s * s + b2 * c * c);
    } else if (kind_str == "crystal_smooth") {
        sp.kind = AnisoKind::CrystalSmooth;
        sp.m_half = std::max(2, n_sides / 2);
        sp.q = q;
        sp.sig2 = ScalarTraits<Scalar>::from_double(sigma * sigma);
        sp.hexC.resize(sp.m_half);
        sp.hexS.resize(sp.m_half);
        for (int k = 0; k < sp.m_half; ++k) {
            double ang = th + kPi * static_cast<double>(k) / static_cast<double>(sp.m_half);
            sp.hexC[k] = ScalarTraits<Scalar>::from_double(std::cos(ang));
            sp.hexS[k] = ScalarTraits<Scalar>::from_double(std::sin(ang));
        }
    } else {
        sp.kind = AnisoKind::Isotropic;
    }
    return sp;
}

template <typename Scalar>
inline void eval_aniso(
    const AnisoSpec<Scalar>& sp,
    const Scalar& gx,
    const Scalar& gy,
    Scalar& twoF,
    Scalar& g2F1,
    Scalar& g2F2,
    Scalar& hf11,
    Scalar& hf12,
    Scalar& hf22
) {
    using ST = ScalarTraits<Scalar>;
    if (sp.kind == AnisoKind::Isotropic) {
        twoF = gx * gx + gy * gy;
        g2F1 = Scalar(2.0) * gx;
        g2F2 = Scalar(2.0) * gy;
        hf11 = Scalar(1.0);
        hf12 = Scalar(0.0);
        hf22 = Scalar(1.0);
        return;
    }

    if (sp.kind == AnisoKind::Elliptic) {
        twoF = sp.a11 * gx * gx + Scalar(2.0) * sp.a12 * gx * gy + sp.a22 * gy * gy;
        g2F1 = Scalar(2.0) * (sp.a11 * gx + sp.a12 * gy);
        g2F2 = Scalar(2.0) * (sp.a12 * gx + sp.a22 * gy);
        hf11 = sp.a11;
        hf12 = sp.a12;
        hf22 = sp.a22;
        return;
    }

    // CrystalSmooth: scale-normalized to eliminate overflow/underflow at tiny gradients
    Scalar ax = ST::abs(gx), ay = ST::abs(gy);
    Scalar scale = (ax > ay) ? ax : ay;
    Scalar r2(0.0), rho(0.0), gh1(1.0), gh2(0.0);
    if (ST::to_double(scale) > 1e-150) {
        Scalar sx = gx / scale;
        Scalar sy = gy / scale;
        Scalar nrm = ST::sqrt(sx * sx + sy * sy);
        rho = scale * nrm;
        r2 = rho * rho;
        gh1 = sx / nrm;
        gh2 = sy / nrm;
    }
    Scalar G(0.0), d1(0.0), d2(0.0), h011(0.0), h012(0.0), h022(0.0);
    const int qm2 = sp.q - 2;
    for (int k = 0; k < sp.m_half; ++k) {
        const Scalar& ck = sp.hexC[k];
        const Scalar& sk = sp.hexS[k];
        Scalar l = ck * gh1 + sk * gh2;
        Scalar al = ST::abs(l);
        Scalar lm2 = (qm2 == 0) ? Scalar(1.0) : Scalar(1.0);
        if (qm2 > 0) {
            // Integer power via squaring
            Scalar base = al;
            int e = qm2;
            while (e > 0) {
                if (e & 1) lm2 *= base;
                base *= base;
                e >>= 1;
            }
        }
        Scalar lm1 = lm2 * l;
        Scalar lq = lm1 * l;
        G += lq;
        d1 += lm1 * ck;
        d2 += lm1 * sk;
        h011 += lm2 * ck * ck;
        h012 += lm2 * ck * sk;
        h022 += lm2 * sk * sk;
    }
    Scalar exp2 = Scalar(2.0) / static_cast<double>(sp.q);
    Scalar powG2 = ST::pow(G, exp2);
    Scalar powGA = ST::pow(G, exp2 - Scalar(1.0));
    Scalar powGB = ST::pow(G, exp2 - Scalar(2.0));
    Scalar qm1 = Scalar(static_cast<double>(sp.q - 1));
    Scalar tmq = Scalar(static_cast<double>(2 - sp.q));

    twoF = r2 * (powG2 + sp.sig2);
    g2F1 = Scalar(2.0) * rho * (powGA * d1 + sp.sig2 * gh1);
    g2F2 = Scalar(2.0) * rho * (powGA * d2 + sp.sig2 * gh2);
    hf11 = qm1 * powGA * h011 + tmq * powGB * d1 * d1 + sp.sig2;
    hf12 = qm1 * powGA * h012 + tmq * powGB * d1 * d2;
    hf22 = qm1 * powGA * h022 + tmq * powGB * d2 * d2 + sp.sig2;
}

}  // namespace imcf
