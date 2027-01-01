//! The evaluation of Liₛ(z) by its power series ∑ₖ zᵏ k⁻ˢ for k = 1, 2, … (DLMF 25.12.10).
//!
//! It converges for |z| < 1. For |z| ≥ 1, the sum of the first terms is still close to Liₛ(z)
//! if Re(s) is large; see [`ln_error_bound`].

use crate::{
    arb_interval_set_ops::{atan2, cached, exp, ln, Cache},
    interval_set_ops::{
        complex::{
            arithmetic::Complex, disk::Disk, polylog::log_series, taylor_model::TaylorModel,
        },
        i, I_ONE, I_ZERO,
    },
};
use inari::{const_interval, Interval};
use std::{cell::RefCell, f64::consts::PI};

/// The number of the coefficients calculated at a time.
const CHUNK_LEN: usize = 8;

/// The maximum number of terms used in [`fn@power_series`].
const MAX_TERMS: u32 = 64;

/// Returns an upper bound of |Liₛ(z) - ∑ₖ zᵏ k⁻ˢ| for k = 1, …, `n`, or [`None`] if it is not found.
/// `a` is the range of a number a such that z = e^(2πi a).
pub(super) fn error_bound(s: Complex, abs_z: Interval, a: Complex, n: u32) -> Option<Interval> {
    if abs_z.sup() <= 1.0 {
        tail_bound(ln(abs_z), s, n)
    } else if s.re.inf() >= 2.0 && a.re.subset(const_interval!(0.0, 1.0)) {
        Some(exp(ln_error_bound(s, a, n)))
    } else {
        None
    }
}

/// Returns an upper bound of log|Liₛ(z) - ∑ₖ zᵏ k⁻ˢ| for z = e^(2πi a) and k = 1, …, `n`,
/// where Re(`s`) ≥ 2 and 0 ≤ Re(`a`) ≤ 1. If z is on the branch cut, Liₛ(z) is the limit
/// from above for Re(a) = 0, and that from below for Re(a) = 1.
pub(in crate::interval_set_ops::complex) fn ln_error_bound(
    s: Complex,
    a: Complex,
    n: u32,
) -> Interval {
    // By DLMF 25.11.30, ζ(1 - s, a) = Γ(s) / (2πi) ∫ e^(a w) w⁻ˢ / (1 - eʷ) dw for Re(a) > 0, where
    // the contour is a loop around (-∞, 0]. Since Re(s) > 1, it also holds for Re(a) = 0
    // by continuity. If the contour is moved to the lines Im(w) = ±h, where h = (2n + 1) π,
    // the residues at w = ±2πi k for k = 1, …, n give the first terms of Liₛ(e^(±2πi a))
    // in Hurwitz's formula (DLMF 25.13.3), and the integral over the line w = x + i h gives
    // the error e of Liₛ(z). Let s = σ + i t and θ = tan⁻¹(x / h). Since arg(w) = π/2 - θ
    // and eʷ = -eˣ on the line,
    //   |e| ≤ (2π)^(σ-1) e^(-h Im(a)) ∫ |w|^(-σ) e^(-t θ + Re(a) x) / (1 + eˣ) dx,
    // where the integral of |w|^(-σ) is at most π h^(1-σ).
    let h = Interval::PI * i(f64::from(2 * n + 1));
    // It remains to bound e^(-t θ + Re(a) x) / (1 + eˣ). It is at most 1 if t x ≥ 0. Otherwise,
    // it is at most e^(|t| tan⁻¹(u) - β h u), where u = |x| / h, β = Re(a) for t > 0,
    // and β = 1 - Re(a) for t < 0. Since tan⁻¹(u) ≤ tan⁻¹(c) + (u - c) / (1 + c²) for any c ≥ 0,
    // the exponent is at most |t| (tan⁻¹(c) - c / (1 + c²)) if |t| / (1 + c²) ≤ β h.
    let growth = |t: Interval, beta: Interval| {
        let t = t.max(I_ZERO);
        if beta.inf() <= 0.0 || t.sup() == f64::INFINITY {
            return t * Interval::FRAC_PI_2;
        }
        let [t, beta] = [t.sup(), beta.inf()].map(i);
        let c = (t / (beta * h) - I_ONE).max(I_ZERO).sqrt();
        t * (atan2(c, I_ONE) - c / (I_ONE + c.sqr()))
    };
    let growth = growth(s.im, a.re).max(growth(-s.im, I_ONE - a.re));
    ln(Interval::PI) + (I_ONE - s.re) * ln(i(f64::from(n) + 0.5)) - h * a.im + growth
}

/// Returns the model of ∑ₖ zᵏ k⁻ˢ for k = 1, …, `n`.
pub(in crate::interval_set_ops::complex) fn partial_sum(
    s: TaylorModel<2>,
    z: TaylorModel<2>,
    n: u32,
) -> Option<TaylorModel<2>> {
    let n = n as usize;
    let mut sum = TaylorModel::from(0.0);
    for j in (0..n.div_ceil(CHUNK_LEN)).rev() {
        let c = coefficients(s, j)?;
        let len = (n - j * CHUNK_LEN).min(CHUNK_LEN);
        sum = c[..len].iter().rev().fold(sum, |sum, &c| (sum + c) * z);
    }
    Some(sum)
}

/// Returns the model of Liₛ(z), or [`None`] if the terms do not decrease rapidly. The truncation
/// error is about `target` relative to one of the first two terms. `s_range` and `abs_z` are
/// the ranges of s and |z|, and `a` is that of a number a such that z = e^(2πi a).
pub(super) fn power_series(
    s: TaylorModel<2>,
    z: TaylorModel<2>,
    s_range: Complex,
    abs_z: Interval,
    a: Complex,
    target: f64,
) -> Option<TaylorModel<2>> {
    let [sigma, _] = s.center();
    let ln_abs_z = abs_z.sup().ln();
    // If -Re(s) is large, the terms increase at first, and can cancel.
    if -sigma > (-ln_abs_z).max(1.0) {
        return None;
    }
    let ln_term = |k: f64| k * ln_abs_z - sigma * k.ln();
    // If Re(s) is large, the variation of Liₛ(z) with s comes mostly from the second term.
    // An error relative to the first term is accepted only if no other formula is better.
    let ks = if log_series::is_tightest(s_range, abs_z) {
        2..=2
    } else {
        1..=2
    };
    // The logarithm of `error_bound` is not less than this, which takes less time.
    let min_ln_error = |n: u32| {
        let m = f64::from(n) + 1.0;
        if ln_abs_z <= 0.0 {
            let by_integral = 1.0 + m / (sigma - 1.0).max(0.0);
            let by_ratio = (1.0 - abs_z.sup()).recip();
            ln_term(m) + by_integral.min(by_ratio).ln()
        } else {
            ln_term(m - 0.5) + (PI * (m - 0.5)).ln()
        }
    };
    let (n, rest) = ks.rev().find_map(|k| {
        let max_ln_error = target.ln() + ln_term(f64::from(k)) + 1.0;
        (1..=MAX_TERMS)
            .filter(|&n| min_ln_error(n) <= max_ln_error)
            .find_map(|n| {
                let rest = error_bound(s_range, abs_z, a, n)?;
                (rest.sup().ln() <= max_ln_error).then_some((n, rest))
            })
    })?;
    Some(partial_sum(s, z, n)? + Disk::disk(rest))
}

/// Returns an upper bound of ∑ₖ |zᵏ k⁻ˢ| for k > `n` over the points with |z| ≤ 1,
/// or [`None`] if it is not found.
pub(in crate::interval_set_ops::complex) fn tail_bound(
    ln_abs_z: Interval,
    s: Complex,
    n: u32,
) -> Option<Interval> {
    // Let q = |z| ≤ 1, σ = Re(s), and m = n + 1. The first term is qᵐ m^(-σ).
    let m = i(f64::from(n) + 1.0);
    let ln_q = ln_abs_z.min(I_ZERO);
    let first = exp(m * ln_q - s.re * ln(m));
    // If c = σ - 1 > 0, the sum is at most qᵐ (m^(-σ) + ∫ₘ^∞ t^(-σ) dt) = qᵐ m^(-σ) (1 + m / c).
    let c = s.re - I_ONE;
    let by_integral = (c.inf() > 0.0).then(|| first * (I_ONE + m / c));
    // The ratios of the successive terms are at most r = q (1 + 1/m)^max(-σ, 0). If r < 1,
    // the sum is at most qᵐ m^(-σ) / (1 - r).
    let r = exp(ln_q + (-s.re).max(I_ZERO) * ln(I_ONE + m.recip()));
    let by_ratio = (r.sup() < 1.0).then(|| first / (I_ONE - r));
    by_integral
        .into_iter()
        .chain(by_ratio)
        .min_by(|x, y| x.sup().total_cmp(&y.sup()))
}

/// Returns the models of k⁻ˢ for the `j`-th `CHUNK_LEN` values of k.
fn coefficients(s: TaylorModel<2>, j: usize) -> Option<[TaylorModel<2>; CHUNK_LEN]> {
    type Coefficients = [TaylorModel<2>; CHUNK_LEN];
    thread_local! {
        static CACHE: Cache<(TaylorModel<2>, usize), Option<Coefficients>> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (s, j), || {
        let mut c = [TaylorModel::from(1.0); CHUNK_LEN];
        for (k, c) in (j * CHUNK_LEN + 1..).zip(&mut c) {
            if k > 1 {
                *c = TaylorModel::from(k as f64).power(s)?;
            }
        }
        Some(c)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::{
        polylog::exponent,
        tests::{number, rect},
    };
    use itertools::Itertools;
    use std::f64::consts::{PI, TAU};

    #[test]
    fn error_bound_outside_domain() {
        for (s, a) in [
            (number(1.9, 0.0), number(0.5, -0.1)),
            (number(2.5, 0.0), number(-0.1, -0.1)),
            (number(2.5, 0.0), number(1.1, -0.1)),
        ] {
            assert!(error_bound(s, i(2.0), a, 1).is_none());
        }
    }

    #[test]
    fn ln_error_bounds() {
        for ([sigma, t], [x0, y0], n) in [
            ([2.5, 0.0], [0.5, 0.25], 1),
            ([2.5, 0.0], [0.5, -0.25], 1),
            ([2.5, 0.0], [1.0, 0.0], 0),
            // e^(-t θ) is large for x > 0.
            ([3.5, -30.0], [0.9, 0.125], 1),
            ([3.5, -30.0], [1.0, 0.0], 2),
            // e^(-t θ) is large for x < 0.
            ([3.5, 30.0], [0.1, -0.125], 1),
        ] {
            let h = PI * f64::from(2 * n + 1);
            // The logarithm of the integrand with respect to u = x / h.
            let ln_f = |u: f64| {
                let ln_abs_w = h.hypot(h * u).ln();
                -sigma * ln_abs_w - t * u.atan() + x0 * h * u - (h * u).exp().ln_1p() + h.ln()
            };
            let du = 0.001;
            let integral = (-40000..=40000)
                .map(|i| du * ln_f(du * f64::from(i)).exp())
                .sum::<f64>();
            let expected = integral.ln() + (sigma - 1.0) * TAU.ln() - h * y0;
            let bound = ln_error_bound(number(sigma, t), number(x0, y0), n).sup();
            assert!(bound > expected, "{bound}, {expected}");
        }

        let [s, a] = [
            rect([3.5, 0.0], [0.5, 30.0]),
            rect([0.5, 0.0], [0.4, 0.125]),
        ];
        let bound = ln_error_bound(s, a, 1).sup();
        let corners = |z: Complex| {
            let [x, y] = [z.re, z.im].map(|x| [x.inf(), x.sup()]);
            x.into_iter()
                .cartesian_product(y)
                .map(|(x, y)| number(x, y))
        };
        for (s, a) in corners(s).cartesian_product(corners(a).collect_vec()) {
            assert!(ln_error_bound(s, a, 1).inf() <= bound, "{s:?}, {a:?}");
        }
    }

    #[test]
    fn power_series_truncation() {
        for ([sigma, t], [x, y], re, im) in [
            (
                [2.5, 3.0],
                [0.25, 0.5],
                0.3196184887063951,
                0.5096255454061303,
            ),
            // |z| > 1.
            (
                [3.5, 0.0],
                [-1.0, -0.5],
                -0.940218365805523,
                -0.43269760409924233,
            ),
        ] {
            let [s, z] = [number(sigma, t), number(x, y)];
            let [s_model, z_model] = TaylorModel::variables([s, z]);
            let a = Complex::ONE - exponent(z);
            let w = power_series(s_model, z_model, s, z.abs(), a, 1e-2).unwrap();
            let w = w.range();
            assert!((1e-4..0.1).contains(&w.rad()), "{w:?}");
            let w = Complex::from(w);
            assert!(w.re.contains(re) && w.im.contains(im), "{w:?}");
        }
    }
}
