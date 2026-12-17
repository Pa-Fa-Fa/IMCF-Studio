#pragma once

#include <cmath>
#include <limits>
#include <algorithm>

namespace imcf {

// IEEE-754 Double-Double (~106-bit significand, ~31 decimal digits) with hardware FMA.
struct dd_real {
    double hi = 0.0;
    double lo = 0.0;

    dd_real() = default;
    constexpr dd_real(double h) : hi(h), lo(0.0) {}
    constexpr dd_real(double h, double l) : hi(h), lo(l) {}

    explicit operator double() const { return hi + lo; }
};

inline dd_real quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    return {s, e};
}

inline dd_real two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return {s, e};
}

inline dd_real two_diff(double a, double b) {
    double s = a - b;
    double v = s - a;
    double e = (a - (s - v)) - (b + v);
    return {s, e};
}

inline dd_real two_prod(double a, double b) {
    double p = a * b;
    double e = std::fma(a, b, -p);
    return {p, e};
}

inline dd_real operator-(const dd_real& a) { return {-a.hi, -a.lo}; }

inline dd_real operator+(const dd_real& a, const dd_real& b) {
    dd_real s = two_sum(a.hi, b.hi);
    dd_real t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}

inline dd_real operator+(const dd_real& a, double b) {
    dd_real s = two_sum(a.hi, b);
    s.lo += a.lo;
    return quick_two_sum(s.hi, s.lo);
}

inline dd_real operator+(double a, const dd_real& b) { return b + a; }

inline dd_real operator-(const dd_real& a, const dd_real& b) { return a + (-b); }
inline dd_real operator-(const dd_real& a, double b) { return a + (-b); }
inline dd_real operator-(double a, const dd_real& b) { return dd_real(a) - b; }

inline dd_real operator*(const dd_real& a, const dd_real& b) {
    dd_real p = two_prod(a.hi, b.hi);
    p.lo += std::fma(a.hi, b.lo, a.lo * b.hi);
    return quick_two_sum(p.hi, p.lo);
}

inline dd_real operator*(const dd_real& a, double b) {
    dd_real p = two_prod(a.hi, b);
    p.lo += a.lo * b;
    return quick_two_sum(p.hi, p.lo);
}

inline dd_real operator*(double a, const dd_real& b) { return b * a; }

inline dd_real operator/(const dd_real& a, const dd_real& b) {
    double q1 = a.hi / b.hi;
    dd_real r = a - q1 * b;
    double q2 = r.hi / b.hi;
    r = r - q2 * b;
    double q3 = r.hi / b.hi;
    dd_real out = quick_two_sum(q1, q2);
    return out + q3;
}

inline dd_real operator/(const dd_real& a, double b) { return a / dd_real(b); }
inline dd_real operator/(double a, const dd_real& b) { return dd_real(a) / b; }

inline dd_real& operator+=(dd_real& a, const dd_real& b) { a = a + b; return a; }
inline dd_real& operator-=(dd_real& a, const dd_real& b) { a = a - b; return a; }
inline dd_real& operator*=(dd_real& a, const dd_real& b) { a = a * b; return a; }
inline dd_real& operator/=(dd_real& a, const dd_real& b) { a = a / b; return a; }

inline bool operator==(const dd_real& a, const dd_real& b) { return a.hi == b.hi && a.lo == b.lo; }
inline bool operator<(const dd_real& a, const dd_real& b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}
inline bool operator>(const dd_real& a, const dd_real& b) { return b < a; }
inline bool operator<=(const dd_real& a, const dd_real& b) { return !(b < a); }
inline bool operator>=(const dd_real& a, const dd_real& b) { return !(a < b); }

inline dd_real abs(const dd_real& a) { return (a.hi < 0.0) ? -a : a; }
inline bool isfinite(const dd_real& a) { return std::isfinite(a.hi) && std::isfinite(a.lo); }

inline dd_real sqrt(const dd_real& a) {
    if (a.hi <= 0.0) return dd_real(0.0);
    double xh = 1.0 / std::sqrt(a.hi);
    dd_real r = dd_real(a.hi * xh);
    // One Newton step on x = sqrt(a): x_{1} = 0.5 * (r + a / r)
    return 0.5 * (r + a / r);
}

namespace detail {
inline dd_real dd_ln2() {
    return {6.93147180559945286227e-01, 2.31904681384629955842e-17};
}
}  // namespace detail

inline dd_real exp(const dd_real& a) {
    if (a.hi > 709.0) return dd_real(std::numeric_limits<double>::infinity());
    if (a.hi < -745.0) return dd_real(0.0);
    const dd_real ln2 = detail::dd_ln2();
    double k_real = std::round(a.hi / ln2.hi);
    int k = static_cast<int>(k_real);
    dd_real r = a - k_real * ln2;
    // Scale by 1/16 so |s| <= 0.022; 16-term Taylor hits < 1e-34.
    dd_real s = r * 0.0625;
    dd_real sum(1.0);
    dd_real term(1.0);
    for (int n = 1; n <= 16; ++n) {
        term = (term * s) / static_cast<double>(n);
        sum += term;
        if (std::abs(term.hi) < 1e-35) break;
    }
    for (int j = 0; j < 4; ++j) sum = sum * sum;
    return {std::ldexp(sum.hi, k), std::ldexp(sum.lo, k)};
}

inline dd_real log(const dd_real& a) {
    if (a.hi <= 0.0) return dd_real(-std::numeric_limits<double>::infinity());
    dd_real y(std::log(a.hi));
    // Two Newton steps for safety near unity
    for (int it = 0; it < 2; ++it) {
        dd_real ey = exp(y);
        y += (a - ey) / ey;
    }
    return y;
}

inline dd_real pow(const dd_real& a, const dd_real& b) {
    if (a.hi <= 0.0) return dd_real(0.0);
    return exp(b * log(a));
}

inline dd_real pow(const dd_real& a, double b) {
    return pow(a, dd_real(b));
}

template <typename T> struct ScalarTraits;

template <> struct ScalarTraits<double> {
    static inline double from_double(double x) { return x; }
    static inline double to_double(double x) { return x; }
    static inline double abs(double x) { return std::abs(x); }
    static inline double sqrt(double x) { return std::sqrt(x); }
    static inline double pow(double a, double b) { return std::pow(a, b); }
    static inline double exp(double x) { return std::exp(x); }
    static inline double log(double x) { return std::log(x); }
    static inline bool isfinite(double x) { return std::isfinite(x); }
};

template <> struct ScalarTraits<dd_real> {
    static inline dd_real from_double(double x) { return dd_real(x); }
    static inline double to_double(const dd_real& x) { return static_cast<double>(x); }
    static inline dd_real abs(const dd_real& x) { return imcf::abs(x); }
    static inline dd_real sqrt(const dd_real& x) { return imcf::sqrt(x); }
    static inline dd_real pow(const dd_real& a, double b) { return imcf::pow(a, b); }
    static inline dd_real pow(const dd_real& a, const dd_real& b) { return imcf::pow(a, b); }
    static inline dd_real exp(const dd_real& x) { return imcf::exp(x); }
    static inline dd_real log(const dd_real& x) { return imcf::log(x); }
    static inline bool isfinite(const dd_real& x) { return imcf::isfinite(x); }
};

}  // namespace imcf
