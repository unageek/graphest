//! The evaluation of ζ(s, a) by the Euler–Maclaurin formula.
//!
//! By DLMF 2.10.1, for Re(s) > 1 - 2m and any integer n ≥ 0,
//!
//!   ζ(s, a) = ∑ₖ (a + k)⁻ˢ + w¹⁻ˢ / (s - 1) + w⁻ˢ (1/2 + ∑ⱼ Cⱼ (s)₂ⱼ₋₁ / w²ʲ⁻¹ + e),
//!
//! where w = a + n, k = 0, …, n - 1, j = 1, …, m, Cⱼ = B₂ⱼ / (2j)!, and
//! (s)ᵢ = s (s + 1) ⋯ (s + i - 1). The term for j = m is taken out of the remainder
//! in DLMF 2.10.1, so that e contains only the periodic Bernoulli function B̃₂ₘ.
//! Since |B̃₂ₘ(x)| ≤ |B₂ₘ| (DLMF 24.9.1),
//! |e| ≤ |Cₘ (s)₂ₘ| ∫₀^∞ |wˢ (w + x)^(-s-2m)| dx. DLMF 2.10.1 gives the formula for Re(s) > 1.
//! Both sides are analytic in s for Re(s) > 1 - 2m except at s = 1.

use crate::{
    arb_interval_set_ops::exp,
    interval_set_ops::{
        complex::{
            arithmetic::Complex,
            disk::Disk,
            taylor_model::TaylorModel,
            zeta::{power, power_sum},
        },
        point, I_ONE, I_TWO, I_ZERO,
    },
};
use inari::Interval;
use std::f64::consts::TAU;

/// B₂ⱼ / (2j)! for j = 1, …, m.
pub(super) const C: [f64; 24] = [
    0.08333333333333333,
    -0.001388888888888889,
    3.306878306878307e-05,
    -8.267195767195768e-07,
    2.08767569878681e-08,
    -5.284190138687493e-10,
    1.3382536530684679e-11,
    -3.3896802963225827e-13,
    8.586062056277845e-15,
    -2.174868698558062e-16,
    5.5090028283602295e-18,
    -1.3954464685812522e-19,
    3.534707039629467e-21,
    -8.953517427037546e-23,
    2.267952452337683e-24,
    -5.744790668872202e-26,
    1.455172475614865e-27,
    -3.6859949406653103e-29,
    9.336734257095045e-31,
    -2.36502241570063e-32,
    5.990671762482134e-34,
    -1.5174548844682903e-35,
    3.843758125454189e-37,
    -9.736353072646691e-39,
];

/// The number m of the terms in the sum over j.
const M: f64 = C.len() as f64;

/// The maximum n for which ζ(s, a) is reduced to ζ(s, a + n) in [`fn@euler_maclaurin`].
const MAX_TERMS: f64 = 10000.0;

/// Returns enclosures of ζ(s, a) and |ζ(s, a)|, or [`None`] unless Re(`s`) > 2 - 2m, Re(`a`) ≥ 0,
/// |`a`| is large, and `s` does not contain 1. `a` can be unbounded.
pub(super) fn asymptotic(s: Complex, a: Complex) -> Option<(Complex, Interval)> {
    if a.abs().inf() < (4.0 * s.abs().sup()).max(8.0) {
        return None;
    }
    // For n = 0, the formula is ζ(s, a) = a¹⁻ˢ g / (s - 1), where g = 1 + (s - 1) u (1/2 + ⋯)
    // is close to 1. The range of u = 1/a is bounded.
    let u = a.recip_hull();
    let [s_model, u_model] = TaylorModel::variables([s, u]);
    let g = (s_model - 1.0) * u_model * last_factor(s_model, u_model, a)? + 1.0;
    let g = g.eval([s, u]);
    let w = s - Complex::ONE;
    let (a_pow, a_pow_abs) = power(a, w);
    Some((a_pow * (w.recip()? * g), a_pow_abs * g.abs() / w.abs()))
}

/// Returns the model of (w¹⁻ˢ - 1) / (s - 1), or [`None`] if |(s - 1) log(w)| is too large.
fn deflated_integral(s: TaylorModel<2>, w: TaylorModel<2>) -> Option<TaylorModel<2>> {
    const N: i32 = 24;
    // It equals -log(w) ∑ᵢ zⁱ / (i + 1)! for i = 0, 1, …, where z = (1 - s) log(w).
    let ln_w = w.ln()?;
    let z = -(s - 1.0) * ln_w;
    let mut sum = TaylorModel::from(1.0);
    for i in (1..N).rev() {
        sum = sum * z * Disk::rounded(1.0 / f64::from(i + 1), 0.0, 0.0) + 1.0;
    }
    // The sum of the terms for i ≥ N is at most twice the first one of them if |z| ≤ N / 2.
    let z = z.range();
    if z.mag() > f64::from(N) / 2.0 {
        return None;
    }
    let rest = (1..=N).fold(Disk::from(2.0), |t, i| t * z / f64::from(i + 1));
    Some(-ln_w * (sum + rest.centered()))
}

/// Returns the model of ζ(s, a), or that of ζ(s, a) - 1/(s - 1) if `deflate` is `true`.
/// Returns [`None`] if the box is too wide or |s| is too large. `re` is the range of Re(a),
/// which must be positive at the center of the box. The truncation error is about `target`
/// relative to |w⁻ˢ|.
pub(super) fn euler_maclaurin(
    s: TaylorModel<2>,
    a: TaylorModel<2>,
    re: Interval,
    deflate: bool,
    target: f64,
) -> Option<TaylorModel<2>> {
    let n = number_of_terms(s, a, target)?;
    // Re(w) must not be negative on the box for `remainder_bound`.
    let min = (-re.inf()).ceil();
    if min > MAX_TERMS {
        return None;
    }
    let n = n.max(min);
    let w = a + n;
    let w_pow = w.power(s)?;
    let mut w_range = Complex::from(w.range());
    // The disk of w can contain points with Re(w) < 0 even if the box does not.
    w_range.re = w_range.re.intersection(re + point(n));
    // It can be `None`, so it is calculated before the sum, which can take much more time.
    let last_factor = last_factor(s, w.recip()?, w_range)?;
    let rest = if deflate {
        deflated_integral(s, w)? + w_pow * last_factor
    } else {
        w_pow * (w * (s - 1.0).recip()? + last_factor)
    };
    Some(power_sum(s, a, n)? + rest)
}

/// Returns the model of 1/2 + ∑ⱼ Cⱼ (s)₂ⱼ₋₁ / w²ʲ⁻¹ + e, or [`None`] if [`remainder_bound`]
/// does not exist. `u` is the model of 1/w, and `w_range` is the range of w.
fn last_factor(s: TaylorModel<2>, u: TaylorModel<2>, w_range: Complex) -> Option<TaylorModel<2>> {
    let remainder_bound = remainder_bound(s.range().into(), w_range)?;
    let c = C.map(|c| Disk::rounded(c, 0.0, 0.0));
    let [s2, u2] = [s, u].map(|f| f * f);
    // (s)₂ⱼ₋₁ / w²ʲ⁻¹.
    let mut r = s * u;
    let mut factor = r * c[0] + 0.5;
    for (j, &c) in (2..).zip(&c[1..]) {
        let j = f64::from(j);
        // The factor (s + 2j - 3) (s + 2j - 2) is expanded, since s² is the same for all j.
        r = r * (s2 + s * (4.0 * j - 5.0) + (2.0 * j - 3.0) * (2.0 * j - 2.0)) * u2;
        factor = factor + r * c;
    }
    // (s)₂ₘ / w²ᵐ⁻¹.
    let r = r.range() * (s + (2.0 * M - 1.0)).range();
    Some(factor + c[C.len() - 1] * r * Disk::error(remainder_bound))
}

/// Returns log|(a + n)⁻ˢ| at the center of the box.
fn ln_abs_term(s: TaylorModel<2>, a: TaylorModel<2>, n: f64) -> f64 {
    let [[sigma, t], [x, y]] = [s, a].map(TaylorModel::center);
    t * y.atan2(x + n) - sigma * (x + n).hypot(y).ln()
}

/// Returns the least n for which the bound of |e| given by [`remainder_bound`] is about `target`
/// on the box, or [`None`] if the bound does not exist or n is too large. The enclosure of ζ
/// is correct for any n.
fn number_of_terms(s: TaylorModel<2>, a: TaylorModel<2>, target: f64) -> Option<f64> {
    let [[sigma, t], [x, y]] = [s, a].map(TaylorModel::center);
    let [s_rad, a_rad] = [s, a].map(|f| f.linear().rad());
    // The factors of (s)₂ₘ are regarded as 1 if they are smaller. The rounding errors would be
    // large for small n otherwise.
    let ln_p = (0..2 * C.len())
        .map(|j| ((sigma + j as f64).hypot(t) + s_rad).max(1.0))
        .product::<f64>()
        .ln();
    let k = sigma - s_rad + 2.0 * M - 2.0;
    if k <= 0.0 {
        return None;
    }
    let ln_e = |x: f64| {
        // The exponent in `remainder_bound`.
        let growth = if t * y < 0.0 {
            (t.abs() - k * x / y.abs()).max(0.0).powi(2) / (2.0 * k)
        } else {
            0.0
        };
        let r = (x.hypot(y) - a_rad).max(0.0);
        // |Cₘ| is about 2 / (2π)²ᵐ.
        ln_p - 2.0 * M * TAU.ln() - (2.0 * M - 1.0) * r.ln() + growth
    };
    let ln_target = target.ln();
    let mut n = 0.0;
    while ln_e(x + n) > ln_target {
        n += 1.0;
        if n > MAX_TERMS {
            return None;
        }
    }
    Some(n)
}

/// Returns an upper bound of |w|²ᵐ⁻¹ ∫₀^∞ |wˢ (w + x)^(-s-2m)| dx, or [`None`] if Re(s) + 2m - 2
/// can be 0 or less, or Re(w) can be negative.
fn remainder_bound(s: Complex, w: Complex) -> Option<Interval> {
    // Let s = σ + i t, K = σ + 2m - 2, and u = |w| / |w + x|. The integrand is
    // |w|⁻²ᵐ u² uᴷ e^(t (ph(w + x) - ph(w))), and the integral of u² is at most π/2 |w|.
    // It remains to bound uᴷ e^(t (ph(w + x) - ph(w))), where ph(w + x) is between 0 and ph(w).
    let k = s.re + point(2.0 * M - 2.0);
    if k.inf() <= 0.0 || w.re.inf() < 0.0 {
        return None;
    }
    let max = if (s.im * w.im).inf() >= 0.0 {
        I_ONE
    } else {
        // Let φ = |ph(w)| and δ = φ - |ph(w + x)|. Since u = sin(φ - δ) / sin(φ) and
        // (log sin)″ ≤ -1, uᴷ is at most exp(K (-δ cot(φ) - δ²/2)), where cot(φ) = Re(w) / |Im(w)|.
        // Therefore, the maximum is at most that of exp((|t| - K cot(φ)) δ - K δ²/2) for δ ≥ 0.
        let d = s.im.abs() - k * w.re / w.im.abs();
        exp(d.max(I_ZERO).sqr() / (I_TWO * k))
    };
    Some(Interval::FRAC_PI_2 * max)
}

/// Returns `true` if |ζ(s, a)|, where `zeta` is a model of ζ(s, a), is much smaller than the terms
/// in [`fn@euler_maclaurin`] at the center of the box, or the formula is not applicable.
pub(super) fn terms_cancel(
    zeta: TaylorModel<2>,
    s: TaylorModel<2>,
    a: TaylorModel<2>,
    target: f64,
) -> bool {
    let ln_abs = |f: TaylorModel<2>| {
        let [x, y] = f.center();
        x.hypot(y).ln()
    };
    number_of_terms(s, a, target).is_none_or(|n| {
        // |w¹⁻ˢ / (s - 1)| can be larger than |w⁻ˢ|.
        let last = ln_abs_term(s, a, n) + (ln_abs(a + n) - ln_abs(s - 1.0)).max(0.0);
        ln_abs(zeta) < last.max(ln_abs_term(s, a, 0.0)) + 0.1_f64.ln()
    })
}

/// Returns `true` if |(a + n)⁻ˢ| > |a⁻ˢ| at the center of the box, where n is the number of
/// the terms in [`fn@euler_maclaurin`], or the formula is not applicable.
pub(super) fn terms_increase(s: TaylorModel<2>, a: TaylorModel<2>, target: f64) -> bool {
    number_of_terms(s, a, target).is_none_or(|n| ln_abs_term(s, a, n) > ln_abs_term(s, a, 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::number;

    #[test]
    fn deflated_integral_truncation() {
        let (s, w) = (0.0625, 1e5_f64);
        let [s_model, w_model] = [s, w].map(TaylorModel::from);
        let y = Complex::from(deflated_integral(s_model, w_model).unwrap().range()).re;
        assert!(y.contains((w.powf(1.0 - s) - 1.0) / (s - 1.0)));
        // |(s - 1) log(w)| is too large.
        assert!(deflated_integral(s_model, TaylorModel::from(1e20)).is_none());
    }

    #[test]
    fn remainder_bounds() {
        for ([sigma, t], [x0, y]) in [
            ([2.5, 3.0], [4.0, 1.0]),
            ([-40.0, 1.0], [2.0, 3.0]),
            ([-1.0, 40.0], [0.5, 10.0]),
            ([-1.0, 40.0], [0.5, -10.0]),
            ([0.5, -100.0], [5.0, 20.0]),
            ([-45.9, 0.0], [0.0, 3.0]),
        ] {
            let ln_abs = |x: f64| x.hypot(y).ln() * (sigma + 2.0 * M) - t * y.atan2(x);
            let r = x0.hypot(y);
            let h = r / 1000.0;
            let integral = (0..20000)
                .map(|i| h / r * (ln_abs(x0) - ln_abs(x0 + h * (f64::from(i) + 0.5))).exp())
                .sum::<f64>();
            let bound = remainder_bound(number(sigma, t), number(x0, y)).unwrap();
            assert!(bound.sup() > integral, "{bound:?}, {integral}");
        }
        for (s, w) in [
            (number(-46.0, 1.0), number(2.0, 3.0)),
            (number(0.5, 1.0), number(-0.1, 3.0)),
        ] {
            assert!(remainder_bound(s, w).is_none());
        }
    }
}
