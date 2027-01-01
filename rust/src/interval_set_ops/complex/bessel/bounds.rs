//! Upper bounds of the Bessel functions for complex orders and arguments.
//!
//! They are obtained from integral representations. The integrals over (0, ∞) are bounded by
//! ∫₀^∞ e^(ν t - g(t)) dt ≤ sup { e^(c t - g(t)) | t ≥ 0 } ∫₀^∞ e^(-ε t) dt for any ε > 0
//! and c ≥ ν + ε, where the last integral is 1/ε.
//!
//! The logarithms of the bounds are calculated since the bounds can overflow.

use crate::{
    arb_interval_set_ops::{asinh, atan2, exp, ln},
    ast::QuaternaryComplexOp,
    interval_set_ops::{
        complex::{
            arithmetic::{supremum, Complex},
            bessel::large_order::large_order,
            I_ONE_HALF,
        },
        i, I_ONE, I_TWO, I_ZERO,
    },
};
use inari::Interval;

/// Returns two bounds that are the same as that of [`ln_bound`] for I if t is Re(z), or J
/// if t is Im(z). The bounds are the suprema of the results.
fn around_zero(n: Complex, z: Complex, t: Interval) -> [Option<Interval>; 2] {
    // By Bessel's integral, |Jₙ(z)| ≤ e^|Im(z)| for n ∈ ℤ.
    let by_integral = n.is_real_integer().then(|| t.abs());
    // Let n = ν + i τ and w = z/2. By Poisson's integral (DLMF 10.9.4), for ν > -1/2,
    //   |Jₙ(z)| ≤ |wⁿ| e^|Im(z)| Γ(ν + 1/2) / (|Γ(n + 1/2)| Γ(ν + 1)).
    let by_power = (n.re.inf() >= 0.0).then(|| {
        let w = z * I_ONE_HALF;
        ln_power_over_gamma(w.abs(), n.re) - n.im * w.ln().im + t.abs() + ln_gamma_ratio(n)
    });
    [by_integral, by_power]
}

/// Returns an upper bound of log|fₙ(z)| over `n` × `z`. It is +∞ if no bound is found.
pub(super) fn ln_bound(f: QuaternaryComplexOp, n: Complex, z: Complex) -> f64 {
    use QuaternaryComplexOp::*;
    let [by_integral, by_power] = match f {
        BesselI => around_zero(n, z, z.re),
        BesselJ => around_zero(n, z, z.im),
        _ => [None; 2],
    };
    let bounds = [
        by_integral,
        by_power,
        right_half_plane(f, n, z),
        upper_half_plane(f, n, z),
        // f_conj(n)(conj(z)) = conj(fₙ(z)).
        upper_half_plane(f, n.conj(), z.conj()),
    ];
    bounds
        .into_iter()
        .flatten()
        .filter(|x| !x.is_empty())
        .map(Interval::sup)
        .fold(f64::INFINITY, f64::min)
}

/// Does the same as [`ln_bound`], but the bound is tighter for Y if |Im(n)| is large.
pub(in crate::interval_set_ops::complex) fn ln_bound_for_expansion(
    f: QuaternaryComplexOp,
    n: Complex,
    z: Complex,
) -> f64 {
    let bound = ln_bound(f, n, z);
    if f != QuaternaryComplexOp::BesselY {
        // `ln_bound` is not tight for K either, but using `large_order` makes graphs slower.
        return bound;
    }
    large_order(f, n, z).map_or(bound, |y| bound.min(ln(y).sup()))
}

/// Returns an upper bound of log(∫₀^∞ e^(ν t - p cosh(t)) dt) for p > 0.
fn ln_cosh_integral(nu: Interval, p: Interval) -> Interval {
    // c t - p cosh(t) is maximized where p sinh(t) = c.
    let nu = nu.max(I_ZERO);
    let ln_epsilon = ln_epsilon(nu, p);
    let c = nu + exp(ln_epsilon);
    c * asinh(c / p) - (p.sqr() + c.sqr()).sqrt() - ln_epsilon
}

/// Returns log ε for which the bounds of the integrals are nearly the least.
fn ln_epsilon(nu: Interval, p: Interval) -> Interval {
    // If ν / p is large, the bounds are proportional to about (2ν / p)^ε / ε.
    let x = i((I_TWO * nu / p).sup().min(f64::MAX));
    -ln(ln(x.max(Interval::E)))
}

/// Returns an upper bound of log(Γ(ν + 1/2) / |Γ(ν + 1/2 + i τ)|) for ν + i τ ∈ `n`, where ν ≥ 0.
fn ln_gamma_ratio(n: Complex) -> Interval {
    // By DLMF 5.8.3, it is ∑ₖ log(1 + τ² / (ν + k + 1/2)²) / 2 for k = 0, 1, …, which is at most
    // ∫_ν^∞ log(1 + τ² / x²) dx / 2 since the integrand is convex. Both of them increase with |τ|
    // and decrease with ν.
    let nu = i(n.re.inf());
    let tau = supremum(n.im.abs());
    if nu == I_ZERO {
        return Interval::FRAC_PI_2 * tau;
    }
    tau * atan2(tau, nu) - nu * ln(I_ONE + (tau / nu).sqr()) * I_ONE_HALF
}

/// Returns an upper bound of x cos(θ) + |τ| θ for 0 ≤ θ ≤ π and x ∈ `x`, where x > 0.
fn ln_max_exp_cos(x: Interval, tau: Interval) -> Interval {
    // It is maximized at θ = π, or where x sin(θ) = |τ| and cos(θ) ≥ 0 if |τ| ≤ x.
    // Its value at the latter increases with x.
    let tau = supremum(tau.abs());
    let at_pi = Interval::PI * tau - i(x.inf());
    let x = supremum(x);
    if tau.inf() > x.sup() {
        return at_pi;
    }
    let c = ((x - tau) * (x + tau)).max(I_ZERO).sqrt();
    at_pi.max(c + tau * atan2(tau, c))
}

/// Returns an upper bound of log(wᵛ / Γ(ν + 1)) for ν ≥ 0.
fn ln_power_over_gamma(w: Interval, nu: Interval) -> Interval {
    // By DLMF 5.6.1, it is at most
    //   g(ν) = ν log(w) - (ν + 1/2) log(ν + 1) + ν + 1 - log(2π) / 2,
    // which is concave. Hence g(ν) ≤ g(x) + g'(x) (ν - x) for any x ≥ 0. g is maximized around w.
    let x = i(w.sup().clamp(nu.inf(), nu.sup()).min(f64::MAX));
    let ln_w = ln(supremum(w));
    let ln_x = ln(x + I_ONE);
    let g = x * (ln_w - ln_x + I_ONE) - ln_x * I_ONE_HALF + I_ONE - ln(Interval::TAU) * I_ONE_HALF;
    let dg = ln_w - ln_x + I_ONE_HALF / (x + I_ONE);
    g + dg * (nu - x)
}

/// Returns an upper bound of log(∫₀^∞ e^(ν t - p sinh(t)) dt) for p > 0.
fn ln_sinh_integral(nu: Interval, p: Interval) -> Interval {
    // c t - p sinh(t) is maximized where p cosh(t) = c for c ≥ p.
    let ln_epsilon = ln_epsilon(nu, p);
    let c = (nu + exp(ln_epsilon)).max(p);
    let t = {
        let x = (c / p).max(I_ONE);
        ln(x + (x.sqr() - I_ONE).max(I_ZERO).sqrt())
    };
    c * t - (c.sqr() - p.sqr()).max(I_ZERO).sqrt() - ln_epsilon
}

/// Does the same as [`ln_bound`] if Re(z) > 0. The bound is the supremum of the result.
fn right_half_plane(f: QuaternaryComplexOp, n: Complex, z: Complex) -> Option<Interval> {
    use QuaternaryComplexOp::*;
    if z.re.inf() <= 0.0 {
        return None;
    }
    let p = i(z.re.inf());
    let nu = supremum(n.re.abs());
    let neg_nu = supremum(-n.re);
    let pi_tau = Interval::PI * supremum(n.im.abs());
    let q = supremum(z.im.abs());
    Some(match f {
        // DLMF 10.32.4, where |cos(n θ)| ≤ e^(|τ| θ) and |sin(n π)| ≤ e^(π |τ|).
        BesselI => {
            let first = ln_max_exp_cos(z.re, n.im);
            Interval::LN_2 + first.max(pi_tau + ln_cosh_integral(neg_nu, p))
        }
        // DLMF 10.9.6
        BesselJ => Interval::LN_2 + pi_tau + q.max(ln_sinh_integral(neg_nu, p)),
        // DLMF 10.32.9
        BesselK => ln_cosh_integral(nu, p),
        // DLMF 10.9.7
        BesselY => Interval::LN_2 + pi_tau + q.max(ln_sinh_integral(nu, p)),
        _ => unreachable!(),
    })
}

/// Does the same as [`ln_bound`] if Im(z) > 0. The bound is the supremum of the result.
fn upper_half_plane(f: QuaternaryComplexOp, n: Complex, z: Complex) -> Option<Interval> {
    use QuaternaryComplexOp::*;
    // K₋ₙ(z) = Kₙ(z) (DLMF 10.27.3). The bound is better if Im(n) ≤ 0.
    let n = if f == BesselK && n.im.mid() > 0.0 {
        -n
    } else {
        n
    };
    // z = i w, where Re(w) > 0.
    let w = -Complex::I * z;
    // |e^(-i π n / 2)| = e^t.
    let t = Interval::FRAC_PI_2 * n.im;
    let g = |f| right_half_plane(f, n, w);
    Some(match f {
        // Iₙ(z) = e^(i π n / 2) Jₙ(w) (DLMF 10.27.6).
        BesselI => g(BesselJ)? - t,
        // Jₙ(z) = e^(i π n / 2) Iₙ(w) (DLMF 10.27.6).
        BesselJ => g(BesselI)? - t,
        // Kₙ(z) = -(i π / 2) e^(-i π n / 2) (Jₙ(w) - i Yₙ(w)) (DLMF 10.27.8).
        BesselK => ln(Interval::PI) + g(BesselJ)?.max(g(BesselY)?) + t,
        // Yₙ(z) = i e^(i π n / 2) Iₙ(w) - (2/π) e^(-i π n / 2) Kₙ(w) (DLMF 10.27.11).
        BesselY => ln(I_TWO) + (g(BesselI)? - t).max(g(BesselK)? + t),
        _ => unreachable!(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::{
        bessel::bessel,
        tests::{rect, samples},
    };
    use itertools::Itertools;
    use QuaternaryComplexOp::*;

    #[test]
    fn bessel_ln_bound() {
        for (f, n, z, r, max_error) in [
            // `right_half_plane`.
            (BesselI, [0.5, 1.0], [8.0, 1.0], 0.5, 3.0),
            (BesselI, [-9.0, 3.0], [2.0, 0.5], 0.5, 6.0),
            (BesselI, [1.0, 20.0], [6.0, 1.0], 0.5, 12.0),
            (BesselJ, [1.0, 2.0], [3.0, 2.0], 0.5, 5.0),
            (BesselJ, [-9.0, 2.0], [2.0, 1.0], 0.5, 7.0),
            (BesselK, [1.0, 2.0], [3.0, 2.0], 0.5, 1.5),
            (BesselK, [-9.0, 0.0], [0.5, 0.0], 0.25, 4.0),
            (BesselY, [1.0, 2.0], [3.0, 2.0], 0.5, 6.0),
            (BesselY, [9.0, -2.0], [2.0, 1.0], 0.5, 14.0),
            (BesselK, [0.01, 0.0], [1e-100, 0.0], 0.0, 3.0),
            (BesselY, [0.01, 0.0], [1e-100, 0.0], 0.0, 4.0),
            // `upper_half_plane`.
            (BesselI, [-5.0, -2.0], [-1.0, 8.0], 0.5, 8.0),
            (BesselJ, [1.0, 2.0], [-1.0, -8.0], 0.5, 3.0),
            (BesselK, [1.0, 2.0], [-1.0, 8.0], 0.5, 9.0),
            (BesselY, [-5.0, 2.0], [-1.0, -3.0], 0.5, 5.0),
            (BesselY, [8.0, 3.0], [-0.5, 1.0], 0.25, 8.0),
            // `around_zero`.
            (BesselI, [12.0, 1.0], [0.75, 0.75], 0.5, 4.0),
            (BesselJ, [0.5, 1.0], [0.25, 0.25], 0.125, 1.5),
            (BesselJ, [3.0, 0.0], [1.0, 8.0], 0.0, 3.0),
            (BesselI, [0.5, 30.0], [1.0, 1.0], 0.5, 6.0),
            (BesselJ, [300.5, 40.0], [20.0, 2.0], 0.5, 6.0),
        ] {
            let bound = ln_bound(f, rect(n, [r; 2]), rect(z, [r; 2]));
            let max = samples(n, r)
                .into_iter()
                .cartesian_product(samples(z, r))
                .map(|(n, z)| bessel(f, n, z).1.sup().ln())
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                max <= bound && bound <= max + max_error,
                "{f:?}, {n:?}, {z:?}: {bound}, {max}"
            );
        }
    }
}
