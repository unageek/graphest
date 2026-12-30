//! The evaluation of ζ(s, a) by Fourier series in a.
//!
//! Let F(x, w) = ∑ₖ e^(2πi k x) k⁻ʷ for k = 1, 2, … (the periodic zeta function, DLMF 25.13.1),
//! and let w = 1 - s. For real a with 0 ≤ a ≤ 1 and Re(s) < 0,
//!
//!   ζ(s, a) = Γ(w) ((2πi)⁻ʷ F(a, w) + (-2πi)⁻ʷ F(-a, w))
//!
//! (Hurwitz's formula, DLMF 25.13.3). For complex a with 0 ≤ Re(a) ≤ 1, it holds if F(±a, w) is
//! replaced with Fₙ(±a, w) + e±, where Fₙ is the sum of the first n terms of F; for the errors e±,
//! see [`ln_error_bound`]. For Im(a) > 0,
//!
//!   ζ(s, a) = (-2πi)ˢ / Γ(s) F(a, w) - e^(-πi s) ζ(s, 1 - a)
//!
//! (Lipschitz's formula), which is the analytic continuation of DLMF 25.13.2 in a.

use crate::{
    arb_interval_set_ops::{atan2, exp, ln},
    interval_set_ops::{
        complex::{
            arithmetic::Complex,
            disk::Disk,
            taylor_model::TaylorModel,
            zeta::{add, euler_maclaurin::asymptotic, power_sum, right_half, target_error},
        },
        point, I_ONE, I_ZERO,
    },
};
use inari::{const_interval, interval, Interval};
use std::f64::consts::{FRAC_PI_2, TAU};

/// The maximum number of terms of F used in [`fn@fourier`].
const MAX_FOURIER_TERMS: f64 = 25.0;

/// The maximum integer m for which ζ(s, a) is reduced to ζ(s, a - m).
const MAX_SHIFT: f64 = 50.0;

/// Returns the model of f and a number l for which ζ(s, a) = f eˡ, or [`None`] if the box is
/// too wide, Re(a) can be negative, or Re(a) is too large. Unless the box is wide or |Im(a)| is
/// large, |f| is moderate even if ζ(s, a) overflows. `a_range` is the range of a. Re(s) must be
/// negative at the center of the box. The truncation error is about `target` relative to the first
/// terms, unless too many terms are required. If a is not real, the result is also [`None`]
/// if the error cannot be that small, if Re(s) can be greater than -1, or if Re(a) can be on both
/// sides of an integer.
pub(super) fn fourier(
    s: TaylorModel<2>,
    a: TaylorModel<2>,
    a_range: Complex,
    target: f64,
) -> Option<(TaylorModel<2>, f64)> {
    // Let S(a) be the right-hand side of Hurwitz's formula, and let b = a - m, where Re(b) ≤ 1.
    // If a is real, ζ(s, a) = S(b) - ∑ₖ (b + k)⁻ˢ for k = 0, …, m - 1 such that b + k > 0, since
    // S has period 1. Otherwise, Re(b) must be nonnegative.
    let m = (a_range.re.sup().ceil() - 1.0).max(0.0);
    if a_range.re.inf() < 0.0 || m > MAX_SHIFT {
        return None;
    }
    let b = a - m;
    let b_range = a_range - Complex::ONE * point(m);
    let w = -s + 1.0;
    let [f0, f1] = if a_range.im == I_ZERO {
        let n = number_of_terms(s, target);
        [periodic_zeta(b, w, n)?, periodic_zeta(-b, w, n)?]
    } else {
        partial_sums(s, b, b_range, target)?
    };
    let (gamma, ln_gamma) = w.ln_gamma()?;
    let [e0, e1] =
        [Complex::I, -Complex::I].map(|i| ln_gamma - w * Disk::from((i * Interval::TAU).ln()));
    let l = e0.center()[0].max(e1.center()[0]);
    let [f0, f1] = [(e0, f0), (e1, f1)].map(|(e, f)| (e - l).exp() * gamma * f);
    let sum = f0 + f1;
    let s_range = Complex::from(s.range());
    let sum = (0..m as u32).map(f64::from).fold(sum, |sum, k| {
        // The model of (b + k)⁻ˢ is useless if its first-order terms are large compared with
        // the constant term, since its error grows exponentially with the ratio.
        let term = (b + k)
            .ln()
            .map(|ln_b| (-s * ln_b - l).exp())
            .filter(|w| w.linear().rad() <= w.c.mig())
            .unwrap_or_else(|| {
                let b = Complex::new((b_range.re + point(k)).max(I_ZERO), b_range.im);
                Disk::from((-(s_range * b.ln()) - Complex::ONE * point(l)).exp()).into()
            });
        sum - term
    });
    Some((sum, l))
}

/// Returns the model of ζ(s, a), or [`None`] if the box is too wide, the terms of F do not decrease
/// rapidly, s can be 1, or Re(a) is too large. `a_range` is the range of a. Im(a) must be
/// nonnegative on the box.
pub(super) fn lipschitz(
    s: TaylorModel<2>,
    a: TaylorModel<2>,
    a_range: Complex,
) -> Option<TaylorModel<2>> {
    const MAX_TERMS: u32 = 50;
    // Let b = a - m, where Re(b) ≤ 1/2. Then ζ(s, a) = ζ(s, b) - ∑ₖ (b + k)⁻ˢ for k = 0, …, m - 1.
    let m = (a.center()[0] - 0.5).ceil().max(0.0);
    // |e^(2πi k a) k⁻ʷ| ≤ e^(k ln_q) k^c.
    let ln_q = -TAU * a_range.im.inf();
    let c = s.center()[0] - 1.0;
    if ln_q > -2.0 || c > -ln_q || m > MAX_SHIFT {
        return None;
    }
    let b = a - m;
    let b_range = a_range - Complex::ONE * point(m);
    let ln_target = target_error(s, a).ln();
    let n = (1..=MAX_TERMS).find(|&n| {
        let n = f64::from(n);
        n * ln_q + c * (n + 1.0).ln() <= ln_target
    })?;
    let f = periodic_zeta(b, -s + 1.0, n)?;
    let z = right_half(s, -b + 1.0, Complex::ONE - b_range, false)?;
    let i_pi = Disk::from(Complex::I * Interval::PI);
    let w = lipschitz_coefficient(s)? * f - (s * -i_pi).exp() * z - power_sum(s, b, m)?;
    // The terms can overflow even if ζ(s, a) does not.
    w.is_bounded().then_some(w)
}

/// Returns the model of (-2πi)ˢ / Γ(s), or [`None`] if the box is too wide.
fn lipschitz_coefficient(s: TaylorModel<2>) -> Option<TaylorModel<2>> {
    let [ln_i_tau, ln_neg_i_tau] =
        [Complex::I, -Complex::I].map(|i| Disk::from((i * Interval::TAU).ln()));
    if s.center()[0] >= 0.0 {
        // 1 / Γ(s) = s / Γ(s + 1).
        let (gamma, ln_gamma) = (s + 1.0).ln_gamma()?;
        return Some((s * ln_neg_i_tau - ln_gamma).exp() * s * gamma.recip()?);
    }
    // 1 / Γ(s) = Γ(w) sin(π s) / π, where w = 1 - s (DLMF 5.5.3). Therefore, the coefficient is
    // Γ(w) ((2πi)⁻ʷ + e^(-πi s) (-2πi)⁻ʷ).
    let w = -s + 1.0;
    let i_pi = Disk::from(Complex::I * Interval::PI);
    let (gamma, ln_gamma) = w.ln_gamma()?;
    let e0 = (ln_gamma - w * ln_i_tau).exp();
    let e1 = (ln_gamma - w * ln_neg_i_tau - s * i_pi).exp();
    Some((e0 + e1) * gamma)
}

/// Returns enclosures of ζ(s, a) and |ζ(s, a)|, or [`None`] unless Im(`a`) ≥ 0
/// and [`asymptotic`] is applicable to 1 - `a`. `a` can be unbounded.
pub(super) fn lipschitz_on_wide_box(s: Complex, a: Complex) -> Option<(Complex, Interval)> {
    // If Re(s) < 0, the formula also holds for Im(a) = 0, since both sides are continuous
    // from above there. Otherwise, the bound of F below exists only if Im(a) > 0.
    if a.im.inf() < 0.0 {
        return None;
    }
    let (z, z_abs) = asymptotic(s, Complex::ONE - a)?;
    let [s_model, _] = TaylorModel::variables([s, a]);
    let c = lipschitz_coefficient(s_model)?.range().abs();
    let f = periodic_zeta_tail_bound(a, Complex::ONE - s, 0)?;
    let abs = interval!(0.0, (c * f).sup()).unwrap();
    let t = -(Complex::I * Interval::PI * s);
    Some(add(
        (-(t.exp() * z), exp(t.re) * z_abs),
        (Complex::square(abs), abs),
    ))
}

/// Returns an upper bound of log|e₊| for `n` terms, where Re(`s`) ≤ -1 and 0 ≤ Re(`a`) ≤ 1.
/// The bound of log|e₋| is that of log|e₊| for conj(s) and conj(a).
fn ln_error_bound(s: Complex, a: Complex, n: u32) -> Interval {
    // By DLMF 25.11.30, ζ(s, a) = Γ(w) / (2πi) ∫ e^(a z) zˢ⁻¹ / (1 - eᶻ) dz for Re(a) > 0, where
    // the contour is a loop around (-∞, 0]. Since Re(s) < 0, it also holds for Re(a) = 0
    // by continuity. If the contour is moved to the lines Im(z) = ±h, where h = (2n + 1) π,
    // the residues at z = ±2πi k for k = 1, …, n give Fₙ(±a, w), and the integral over the line
    // z = x + i h gives e₊. Let s = σ + i t and θ = tan⁻¹(x / h). Since ph(z) = π/2 - θ
    // and eᶻ = -eˣ on the line,
    //   |e₊| ≤ (2π)^(-σ) e^(-h Im(a)) ∫ |z|^(σ-1) e^(t θ + Re(a) x) / (1 + eˣ) dx,
    // where the integral of |z|^(σ-1) is at most π h^σ.
    let h = Interval::PI * point(f64::from(2 * n + 1));
    // It remains to bound e^(t θ + Re(a) x) / (1 + eˣ). It is at most 1 if t x ≤ 0. Otherwise, it is
    // at most e^(|t| tan⁻¹(u) - β h u), where u = |x| / h, β = 1 - Re(a) for t > 0, and β = Re(a)
    // for t < 0. Since tan⁻¹(u) ≤ tan⁻¹(c) + (u - c) / (1 + c²) for any c ≥ 0, the exponent is
    // at most |t| (tan⁻¹(c) - c / (1 + c²)) if |t| / (1 + c²) ≤ β h.
    let growth = |t: Interval, beta: Interval| {
        let [t, beta] = [t.sup().max(0.0), beta.inf()].map(point);
        if beta.inf() <= 0.0 {
            return t * Interval::FRAC_PI_2;
        }
        let c = (t / (beta * h) - I_ONE).max(I_ZERO).sqrt();
        t * (atan2(c, I_ONE) - c / (I_ONE + c.sqr()))
    };
    let growth = growth(s.im, I_ONE - a.re).max(growth(-s.im, a.re));
    ln(Interval::PI) + s.re * ln(point(f64::from(n) + 0.5)) - h * a.im + growth
}

/// Returns the maximum n for which the models of e^(2πi n x) are useful.
fn max_number_of_terms(x: TaylorModel<2>) -> u32 {
    // The radius of 2π n x must not be large.
    (0.75 / (TAU * x.linear().rad())) as u32
}

/// Returns the number of terms for which the truncation error is about `target` relative to
/// the first ones, or a smaller number if it is too large. The enclosure of ζ is correct
/// for any number of terms.
fn number_of_terms(s: TaylorModel<2>, target: f64) -> u32 {
    // The least n for which n^(-c) / c, which is close to the truncation error, is at most `target`,
    // where c = Re(w) - 1.
    let c = -s.center()[0];
    (target * c).powf(-1.0 / c).min(MAX_FOURIER_TERMS).ceil() as u32
}

/// Returns the least n for which e₊ and e₋ are about `target` relative to the first terms at the center
/// of the box, or [`None`] if it does not exist or is too large.
fn number_of_terms_of_partial_sums(
    s: TaylorModel<2>,
    a: TaylorModel<2>,
    target: f64,
) -> Option<u32> {
    let [[sigma, t], [x, y]] = [s, a].map(TaylorModel::center);
    // The errors decrease at least until n + 1/2 ≈ -σ / |2π y|.
    let max = (-sigma / (TAU * y.abs())).min(MAX_FOURIER_TERMS) as u32;
    let max = max.min(max_number_of_terms(a));
    if max == 0 {
        return None;
    }
    let [s_mid, a_mid] = [[sigma, t], [x, y]].map(|[x, y]| Complex::new(point(x), point(y)));
    // The logarithm of the larger error, where the common factor |Γ(w) (2π)⁻ʷ| is left out.
    let ln_error = |n: u32| {
        let [e0, e1] = [(s_mid, a_mid), (s_mid.conj(), a_mid.conj())]
            .map(|(s, a)| (ln_error_bound(s, a, n) - s.im * Interval::FRAC_PI_2).sup());
        e0.max(e1)
    };
    // If |Im(a)| is large, the first terms are much larger than ζ(s, a), which is at most
    // the sum of the errors for n = 0.
    let ln_first = (FRAC_PI_2 * t + TAU * y).abs();
    let ln_target = ln_first.min(ln_error(0)) + target.ln();
    if ln_error(max) > ln_target {
        return None;
    }
    (1..=max).find(|&n| ln_error(n) <= ln_target)
}

/// Returns the model of Fₙ(`x`, `w`).
fn partial_sum(x: TaylorModel<2>, w: TaylorModel<2>, n: u32) -> Option<TaylorModel<2>> {
    if n == 0 {
        return Some(0.0.into());
    }
    let q = (x * Disk::from(Complex::I * Interval::TAU)).exp();
    let mut q_pow = q;
    let mut sum = q;
    for k in 2..=n {
        q_pow = q_pow * q;
        sum = sum + q_pow * TaylorModel::from(f64::from(k)).power(w)?;
    }
    Some(sum)
}

/// Returns the models of Fₙ(a, w) + e₊ and Fₙ(-a, w) + e₋ for some n, or [`None`] if the errors
/// cannot be about `target` relative to the first terms, Re(s) can be greater than -1, or Re(a)
/// can be outside [0, 1]. `a_range` is the range of a.
fn partial_sums(
    s: TaylorModel<2>,
    a: TaylorModel<2>,
    a_range: Complex,
    target: f64,
) -> Option<[TaylorModel<2>; 2]> {
    let s_range = Complex::from(s.range());
    if s_range.re.sup() > -1.0 || !a_range.re.subset(const_interval!(0.0, 1.0)) {
        return None;
    }
    let n = number_of_terms_of_partial_sums(s, a, target)?;
    let w = -s + 1.0;
    let f = |x, s, a| Some(partial_sum(x, w, n)? + Disk::error(exp(ln_error_bound(s, a, n))));
    Some([
        f(a, s_range, a_range)?,
        f(-a, s_range.conj(), a_range.conj())?,
    ])
}

/// Returns the model of F(`x`, `w`) given by at most `n` terms of the series, or [`None`]
/// if no bound of the rest is found. Im(x) must be nonnegative on the box.
fn periodic_zeta(x: TaylorModel<2>, w: TaylorModel<2>, n: u32) -> Option<TaylorModel<2>> {
    let n = n.min(max_number_of_terms(x));
    let rest = periodic_zeta_tail_bound(x.range().into(), w.range().into(), n)?;
    Some(partial_sum(x, w, n)? + Disk::error(rest))
}

/// Returns an upper bound of ∑ₖ |e^(2πi k x) k⁻ʷ| for k > `n` over the points with Im(x) ≥ 0,
/// or [`None`] if it is not found.
fn periodic_zeta_tail_bound(x: Complex, w: Complex, n: u32) -> Option<Interval> {
    // Let q = |e^(2πi x)| ≤ 1, σ = Re(w), and m = n + 1. The first term is qᵐ m^(-σ).
    let m = point(f64::from(n) + 1.0);
    let ln_q = -Interval::TAU * x.im.max(I_ZERO);
    let first = exp(m * ln_q - w.re * ln(m));
    // If c = σ - 1 > 0, the sum is at most qᵐ (m^(-σ) + ∫ₘ^∞ t^(-σ) dt) = qᵐ m^(-σ) (1 + m / c).
    let c = w.re - I_ONE;
    let by_integral = (c.inf() > 0.0).then(|| first * (I_ONE + m / c));
    // The ratios of the successive terms are at most r = q (1 + 1/m)^max(-σ, 0). If r < 1,
    // the sum is at most qᵐ m^(-σ) / (1 - r).
    let r = exp(ln_q + (-w.re).max(I_ZERO) * ln(I_ONE + m.recip()));
    let by_ratio = (r.sup() < 1.0).then(|| first / (I_ONE - r));
    by_integral
        .into_iter()
        .chain(by_ratio)
        .min_by(|x, y| x.sup().total_cmp(&y.sup()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::{
        tests::{number, rect, samples},
        zeta::hurwitz_zeta,
    };
    use itertools::Itertools;
    use std::f64::consts::PI;

    #[test]
    fn fourier_bounds() {
        let grid = |[x0, x1]: [f64; 2]| {
            (0..=8)
                .map(|i| x0 + (x1 - x0) * f64::from(i) / 8.0)
                .unique_by(|x| x.to_bits())
                .collect_vec()
        };
        for (s, r, a, max_ratio) in [
            ([-2.5, 1.0], 0.02, [[0.73, 0.77], [0.0; 2]], 2.0),
            ([-5.5, 2.0], 0.02, [[2.60, 2.64], [0.0; 2]], 1.5),
            // The interval contains an integer.
            ([-5.5, 2.0], 0.02, [[0.98, 1.02], [0.0; 2]], 1.5),
            ([-2.5, 1.0], 0.02, [[2.98, 3.02], [0.0; 2]], 1.5),
            ([-1.5, 0.25], 0.0, [[1.0, 1.125], [0.0; 2]], 20.0),
            // The interval is wide compared with its distance to 1.
            ([-10.5, 2.0], 0.0, [[1.06, 1.25], [0.0; 2]], 10.0),
            ([-10.5, 2.0], 0.02, [[0.38, 0.42], [0.08, 0.12]], 1.5),
            ([-10.5, 2.0], 0.02, [[2.38, 2.42], [-0.12, -0.08]], 1.5),
            // Some models of (b + k)⁻ˢ are useless.
            ([-27.5, 0.0], 0.0, [[3.625, 3.75], [0.0, 0.125]], 2.0),
        ] {
            let s_range = rect(s, [r; 2]);
            let [a_re, a_im] = a.map(|[x0, x1]| interval!(x0, x1).unwrap());
            let a_range = Complex::new(a_re, a_im);
            let [s_model, a_model] = TaylorModel::variables([s_range, a_range]);
            let target = target_error(s_model, a_model);
            let (f, l) = fourier(s_model, a_model, a_range, target).unwrap();
            let w = f.eval([s_range, a_range]) * (Complex::ONE * exp(point(l)));
            let range = samples(s, r)
                .into_iter()
                .cartesian_product(grid(a[0]))
                .cartesian_product(grid(a[1]))
                .map(|((s, x), y)| hurwitz_zeta(s, number(x, y)).0.mid())
                .fold(Complex::EMPTY, Complex::convex_hull);
            for (w, range) in [(w.re, range.re), (w.im, range.im)] {
                assert!(range.subset(w), "{s:?}, {a:?}: {w:?}, {range:?}");
                let ratio = w.wid() / range.wid();
                assert!(ratio < max_ratio, "{s:?}, {a:?}: {ratio}");
            }
        }
        assert!(fourier((-9.5).into(), (-0.5).into(), number(-0.5, 0.0), 1e-6).is_none());
    }

    #[test]
    fn fourier_truncation() {
        // |e₋| is much larger than |e₊|, and is about 1/14 of its bound.
        let a = number(2.125, 0.0625);
        let [s, a_model] = [number(-4.5, 10.0), a].map(|z| Disk::from(z).into());
        let (f, l) = fourier(s, a_model, a, 1e-2).unwrap();
        let w = Complex::from((f * l.exp()).range());
        let (re, im) = (16.45450247956571, 7.330582155040021);
        assert!(w.re.contains(re) && w.im.contains(im), "{w:?}");
    }

    #[test]
    fn ln_error_bounds() {
        for ([sigma, t], [x0, y0], n) in [
            ([-1.5, 0.0], [0.5, 0.25], 1),
            ([-1.5, 0.0], [0.5, -0.25], 1),
            ([-1.5, 0.0], [1.0, 0.0], 0),
            // e^(t θ) is large for x > 0.
            ([-2.5, 30.0], [0.9, 0.125], 1),
            ([-2.5, 30.0], [1.0, 0.0], 2),
            // e^(t θ) is large for x < 0.
            ([-2.5, -30.0], [0.1, -0.125], 1),
        ] {
            let h = PI * f64::from(2 * n + 1);
            // The logarithm of the integrand with respect to u = x / h.
            let ln_f = |u: f64| {
                let ln_abs_z = h.hypot(h * u).ln();
                (sigma - 1.0) * ln_abs_z + t * u.atan() + x0 * h * u - (h * u).exp().ln_1p()
                    + h.ln()
            };
            let du = 0.001;
            let integral = (-40000..=40000)
                .map(|i| du * ln_f(du * f64::from(i)).exp())
                .sum::<f64>();
            let expected = integral.ln() - sigma * TAU.ln() - h * y0;
            let bound = ln_error_bound(number(sigma, t), number(x0, y0), n).sup();
            assert!(bound > expected, "{bound}, {expected}");
        }

        let [s, a] = [
            rect([-2.5, 0.0], [0.5, 30.0]),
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
    fn partial_sums_domain() {
        for (s, a, is_some) in [
            (-1.5, 0.5, true),
            (-0.5, 0.5, false),
            (-1.5, -0.5, false),
            (-1.5, 1.5, false),
        ] {
            let a = number(a, 0.002);
            let f = partial_sums(s.into(), Disk::from(a).into(), a, 1.0);
            assert_eq!(f.is_some(), is_some, "{s}, {a:?}");
        }
    }

    #[test]
    fn partial_sums_symmetry() {
        let (s, a) = (number(-4.5, 10.0), number(0.125, 0.0625));
        let f = |s: Complex, a: Complex| {
            let [s_model, a_model] = [s, a].map(|z| Disk::from(z).into());
            let f = partial_sums(s_model, a_model, a, 1e-2).unwrap();
            f.map(TaylorModel::range)
        };
        // Taking the complex conjugates exchanges the sums.
        let [f0, f1] = f(s, a);
        let [g1, g0] = f(s.conj(), a.conj());
        for (f, g) in [(f0, g0), (f1, g1)] {
            assert!((f.rad() - g.rad()).abs() < 1e-9 * f.rad(), "{f:?}, {g:?}");
        }
    }

    #[test]
    fn periodic_zeta_truncation() {
        for ([x, y], w, n, re, im, rad) in [
            // Li₂(i) = -π²/48 + i G, where G is Catalan's constant.
            (
                [0.25, 0.0],
                2.0,
                20,
                -0.2056167583560283,
                0.915965594177219,
                0.06,
            ),
            // ζ(5/4). The bound of the truncation error is nearly attained.
            ([0.0, 0.0], 1.25, 100, 4.595111825842943, 0.0, 1.265),
            // The bound is attained.
            ([0.0, 0.25], 0.0, 0, 0.262434309411032, 0.0, 0.2625),
            ([0.0, 0.25], -3.0, 1, 0.9898883727984286, 0.0, 1.16),
        ] {
            let x = Disk::from(number(x, y)).into();
            let y = periodic_zeta(x, w.into(), n).unwrap().range();
            assert!(y.rad() < rad);
            let y = Complex::from(y);
            assert!(y.re.contains(re) && y.im.contains(im), "{y:?}");
        }
        assert!(periodic_zeta(0.25.into(), 1.0.into(), 20).is_none());
    }
}
