//! The evaluation of Liₛ(z) by its expansion in powers of μ = log(z).
//!
//! For s ≠ 1, 2, 3, … and |μ| < 2π,
//!
//!   Liₛ(z) = Γ(1 - s) (-μ)ˢ⁻¹ + ∑ₖ ζ(s - k) μᵏ / k!,
//!
//! where k = 0, 1, … (DLMF 25.12.12). Let s = n + ε for an integer n ≥ 1. As ε → 0, the first term
//! approaches the negative of the term for k = n - 1, and both of them tend to infinity.
//! Therefore, μⁿ⁻¹ / ((n - 1)! ε) is moved from the latter to the former if |ε| is small.
//! Since Γ(1 - s) = (-1)ⁿ Γ(1 - ε) / (ε (1 + ε) ⋯ (n - 1 + ε)), the first term becomes
//!
//!   -μⁿ⁻¹ / (n - 1)! (h φ(ε h) + e^(ε h) q),
//!
//! where φ(x) = (eˣ - 1) / x, h = log(-μ) + log(Γ(1 - ε)) / ε,
//! and 1 + ε q = ∏ⱼ (1 + ε / j)⁻¹ for j = 1, …, n - 1.

use crate::{
    arb_interval_set_ops::{cached_with_capacity, cosh, exp, ln, Cache},
    interval_set_ops::{
        complex::{
            arithmetic::Complex,
            disk::Disk,
            gamma::reflected_gamma,
            polylog::{gamma_power, is_nearly_point},
            taylor_model::{target_error, TaylorModel},
            zeta::{bernoulli::bernoulli, fourier::fourier, right_half},
        },
        hypot, i, I_ONE, I_TWO, I_ZERO,
    },
};
use inari::{interval, Interval};
use std::{cell::RefCell, f64::consts::TAU};

type Coefficients = [TaylorModel<2>; CHUNK_LEN];

/// The maximum number of the cached results of [`coefficients`]. If s depends on an integer
/// parameter, those for many values of s are needed by turns.
const CACHE_CAPACITY: usize = 256;

/// The number of the coefficients calculated at a time.
const CHUNK_LEN: usize = 16;

/// The coefficients of log(Γ(1 - x)) / x: γ and ζ(k) / k for k = 2, 3, … (DLMF 5.7.3).
const LN_GAMMA_COEFFICIENTS: [f64; 24] = [
    0.5772156649015329,
    0.8224670334241132,
    0.40068563438653143,
    0.27058080842778454,
    0.20738555102867398,
    0.1695571769974082,
    0.1440498967688461,
    0.12550966952474304,
    0.11133426586956469,
    0.1000994575127818,
    0.09095401714582904,
    0.083353840546109,
    0.0769325164113522,
    0.07143294629536133,
    0.06666870588242046,
    0.06250095514121304,
    0.058823978658684585,
    0.055555767627403614,
    0.05263167937961666,
    0.05000004769810169,
    0.047619070330142226,
    0.04545455629320467,
    0.04347826605304026,
    0.04166666915034121,
];

/// The approximate upper limit of Re(s) for which the expansion is used. If Re(s) is larger,
/// the power series converges rapidly.
pub(in crate::interval_set_ops::complex) const MAX_N: f64 = 32.0;

/// The maximum number of the terms with Re(s) < k.
const MAX_TERMS: u32 = 64;

thread_local! {
    static COEFFICIENTS: Cache<(Complex, usize), Option<Coefficients>> =
        const { RefCell::new(Vec::new()) };
}

/// Returns `true` if s is likely to be a constant, for which the coefficients are calculated
/// only once.
pub(super) fn is_constant(s: Complex, z: Complex) -> bool {
    // If both s and z are nearly points, s can be a sample of a variable, for which
    // the coefficients have not been calculated.
    let is_cached = || COEFFICIENTS.with_borrow(|c| c.iter().any(|(k, _)| *k == (s, 0)));
    is_nearly_point(s) && (!is_nearly_point(z) || is_cached())
}

/// Returns `true` if the expansion is suitable for `s` and `z`.
pub(super) fn is_suitable(s: Complex, z: Complex) -> bool {
    let is_constant = is_constant(s, z);
    // Calculating the coefficients takes the most time. If s is nearly a point,
    // the other formulas are accurate even this close to n.
    let max_distance = if is_nearly_point(s) && !is_constant {
        0.01
    } else {
        0.125
    };
    let n = s.re.mid().round().clamp(0.0, MAX_N);
    is_tightest(s, z.abs())
        || is_near(s, n, max_distance)
        // The terms can cancel if |Im(s)| is large.
        || is_constant && (-1.0..=MAX_N).contains(&s.re.inf()) && s.im.mag() <= 4.0
}

/// Returns `true` if the expansion gives tighter enclosures than [`fn@inversion`]
/// and [`hurwitz_formula`], whose terms cancel if Re(s) is large.
///
/// [`fn@inversion`]: crate::interval_set_ops::complex::polylog::inversion
/// [`hurwitz_formula`]: crate::interval_set_ops::complex::polylog::hurwitz_formula
pub(super) fn is_tightest(s: Complex, abs_z: Interval) -> bool {
    s.re.inf() >= 6.0
        && s.re.sup() <= MAX_N
        && s.im.mag() <= 2.0 * s.re.inf()
        // |μ| must be sufficiently less than 2π.
        && abs_z.sup() <= 50.0
}

/// Returns the model of the sum over k, or [`None`] if the box is too wide. The truncation error
/// is about `target`.
pub(super) fn regular_part(s: Complex, mu: TaylorModel<2>, target: f64) -> Option<TaylorModel<2>> {
    let (n, rest) = truncation(s, mu.range().mag(), target)?;
    let mut sum = TaylorModel::from(0.0);
    for j in (0..n.div_ceil(CHUNK_LEN)).rev() {
        let c = coefficients(s, j)?;
        let len = (n - j * CHUNK_LEN).min(CHUNK_LEN);
        sum = c[..len].iter().rev().fold(sum, |sum, &c| sum * mu + c);
    }
    Some(sum + Disk::disk(rest))
}

/// Returns the model of the first term, or [`None`] if the box is too wide. `s_range` is the range
/// of s.
pub(in crate::interval_set_ops::complex) fn singular_part(
    s: TaylorModel<2>,
    mu: TaylorModel<2>,
    s_range: Complex,
) -> Option<TaylorModel<2>> {
    let l = (-mu).ln()?;
    let Some(n) = nearby_pole(s_range) else {
        let (f, g) = reflected_gamma(s)?;
        return Some(f * (g + (s - 1.0) * l).exp());
    };
    let e = s - n;
    let h = l + ln_gamma_over_e(e)?;
    let w = e * h;
    // μⁿ⁻¹ / (n - 1)!
    let c = (1..n as u32).fold(TaylorModel::from(1.0), |c, j| {
        c * mu * (Disk::from(1.0) / f64::from(j))
    });
    Some(-c * (h * w.exprel()? + w.exp() * product_quotient(e, n)?))
}

/// Returns enclosures of the first term and its absolute value, or [`None`] if they are
/// not found. `mu` can contain 0.
pub(in crate::interval_set_ops::complex) fn singular_part_on_wide_box(
    s: Complex,
    mu: Complex,
) -> Option<(Complex, Interval)> {
    let Some(n) = nearby_pole(s) else {
        return gamma_power(s, mu);
    };
    let [s_model, _] = TaylorModel::variables([s, mu]);
    let e = s - Complex::ONE * i(n);
    let e_model = s_model - n;
    let g = ln_gamma_over_e(e_model)?.range();
    if n == 1.0 {
        // The term is (1 - e^(ε h)) / ε.
        let h = (-mu).ln() + Complex::from(g);
        let w = (Complex::ONE - (e * h).exp()) * e.recip()?;
        return Some((w, w.abs()));
    }
    // Let x = |μ| and δ = Re(ε). Since |φ(ε h)| ≤ max(1, |exp(ε h)|) and |arg(-μ)| ≤ π,
    // the absolute value is at most
    //   xⁿ⁻¹ max(1, x^δ) exp(|ε g| + π |Im(ε)|) (|log(x)| + c) / (n - 1)!,
    // where g = log(Γ(1 - ε)) / ε and c = π + |g| + |q|. For x ≤ 1, max(1, x^δ) = x^min(δ, 0).
    // Since xᵖ (c - log(x)) increases with x ≤ 1 if p c ≥ 1, where p = n - 1 + min(δ, 0),
    // the upper bound of x gives that of the absolute value.
    let c = Interval::PI + g.abs() + product_quotient(e_model, n)?.range().abs();
    let p = i(n) - I_ONE + e.re.min(I_ZERO);
    let x = mu.abs().sup();
    if x > 1.0 || (p * c).inf() < 1.0 {
        return None;
    }
    let x = i(x);
    let factorial = (1..n as u32).fold(I_ONE, |c, j| c * i(f64::from(j)));
    let l = ln(x);
    let growth = exp(e.abs() * g.abs() + Interval::PI * e.im.abs());
    let bound = exp(p * l) * growth * (l.abs() + c) / factorial;
    let abs = interval!(0.0, bound.sup()).unwrap();
    Some((Complex::square(abs), abs))
}

/// Returns the models of the coefficients of μᵏ for the j-th `CHUNK_LEN` values of k.
fn coefficients(s: Complex, j: usize) -> Option<Coefficients> {
    cached_with_capacity(&COEFFICIENTS, CACHE_CAPACITY, (s, j), || {
        let [s_model, _] = TaylorModel::variables([s, Complex::ONE]);
        let pole = nearby_pole(s);
        let start = j * CHUNK_LEN;
        let mut recip_factorial = (1..start).fold(Disk::from(1.0), |c, k| c / k as f64);
        let mut c = [TaylorModel::from(0.0); CHUNK_LEN];
        for (k, c) in (start..).zip(&mut c) {
            let k = k as f64;
            recip_factorial = recip_factorial / k.max(1.0);
            let deflate = pole == Some(k + 1.0);
            *c = zeta(s_model - k, s - Complex::ONE * i(k), deflate)? * recip_factorial;
        }
        Some(c)
    })
}

/// Returns `true` if |s - n| ≤ `max_distance`, or if |s - n| is small compared with the width of s.
pub(in crate::interval_set_ops::complex) fn is_near(s: Complex, n: f64, max_distance: f64) -> bool {
    let d = (s - Complex::ONE * i(n)).abs();
    d.sup() <= max_distance || d.sup() < 0.75 && d.inf() < 0.5 * d.sup()
}

/// Returns the model of log(Γ(1 - ε)) / ε, or [`None`] if |ε| can be 1 or greater.
fn ln_gamma_over_e(e: TaylorModel<2>) -> Option<TaylorModel<2>> {
    let r = i(e.range().mag().min(1.0));
    if r == I_ONE {
        return None;
    }
    let c = LN_GAMMA_COEFFICIENTS;
    let sum = c.into_iter().rev().fold(TaylorModel::from(0.0), |sum, c| {
        sum * e + Disk::rounded(c, 0.0, 0.0)
    });
    // The coefficients decrease for k ≥ 2.
    let rest = i(c[c.len() - 1]) * r.powi(c.len() as i32) / (I_ONE - r);
    Some(sum + Disk::disk(rest))
}

/// Returns n in the module documentation if |ε| is small and n ≤ `MAX_N`.
pub(in crate::interval_set_ops::complex) fn nearby_pole(s: Complex) -> Option<f64> {
    let n = s.re.mid().round();
    ((1.0..=MAX_N).contains(&n) && is_near(s, n, 0.125)).then_some(n)
}

/// Returns the model of q in the module documentation, or [`None`] if the box is too wide.
fn product_quotient(e: TaylorModel<2>, n: f64) -> Option<TaylorModel<2>> {
    // If 1 + ε q' = (1 + ε q) / (1 + ε / j), then q' = (q - 1 / j) / (1 + ε / j).
    (1..n as u32).try_fold(TaylorModel::from(0.0), |q, j| {
        let c = Disk::from(1.0) / f64::from(j);
        Some((q + -c) * (e * c + 1.0).recip()?)
    })
}

/// Returns the number of terms for which the sum of the rest is about `target` if |μ| ≤ `r`,
/// and a bound of the sum, or [`None`] if it is not found.
fn truncation(s: Complex, r: f64, target: f64) -> Option<(usize, Interval)> {
    let sigma = s.re;
    if sigma.inf() < -1.0 || sigma.wid() > 1.0 || r >= TAU {
        return None;
    }
    // By the functional equation (DLMF 25.4.1),
    //   |ζ(s - k) μᵏ / k!| ≤ 2 (2π)^(σ-1) cosh(π t / 2) ζ(k + 1 - σ) uₖ,
    // where s = σ + i t and uₖ = |Γ(k + 1 - s)| (r / 2π)ᵏ / k!. For k = ⌈σ⌉, uₖ is at most
    // 2 (r / 2π)ᵏ / k!, since Γ(x) ≤ 2 for 1 ≤ x ≤ 3. For k > ⌈σ⌉, ζ(k + 1 - σ) ≤ ζ(2) < 2.
    let q = i(r) / Interval::TAU;
    let k0 = sigma.sup().ceil().max(0.0) as u32;
    let u0 = (1..=k0).fold(I_TWO, |u, k| u * q / i(f64::from(k)));
    let c = i(4.0) * exp((sigma - I_ONE) * ln(Interval::TAU)) * cosh(Interval::FRAC_PI_2 * s.im);
    let mut u = u0;
    for k in k0 + 1..=k0 + MAX_TERMS {
        // uₖ / uₖ₋₁ = |k - s| r / (2π k), which is at most `ratio` for this and larger k.
        let k_inv = i(f64::from(k)).recip();
        u = u * q * hypot(I_ONE - sigma * k_inv, s.im * k_inv);
        let ratio = q * hypot(I_ONE + (-sigma).max(I_ZERO) * k_inv, s.im * k_inv);
        if ratio.sup() >= 1.0 {
            continue;
        }
        let rest = c * u / (I_ONE - ratio);
        if rest.sup() <= target || k == k0 + MAX_TERMS {
            return Some((k as usize, rest));
        }
    }
    None
}

/// Returns the model of ζ(s), or that of ζ(s) - 1/(s - 1) if `deflate` is `true`. `s_range` is
/// the range of s.
fn zeta(s: TaylorModel<2>, s_range: Complex, deflate: bool) -> Option<TaylorModel<2>> {
    let one = TaylorModel::from(1.0);
    if let Some(w) = bernoulli(s_range, one) {
        return Some(w);
    }
    if s_range.re.sup() < -8.0 {
        if let Some((f, l)) = fourier(s, one, Complex::ONE, target_error(s, one)) {
            return Some(f * Disk::from(Complex::ONE * exp(i(l))));
        }
    }
    right_half(s, one, Complex::ONE, deflate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{number, rect, samples};
    use itertools::Itertools;

    const INF: f64 = f64::INFINITY;

    #[test]
    fn ln_gamma_over_e_values() {
        for (e, expected) in [(0.7, 1.565425706882965), (-0.7, 0.13686813915295125)] {
            let y = ln_gamma_over_e(e.into()).unwrap().range();
            // The truncation error is significant.
            assert!((1e-6..1e-4).contains(&y.rad()), "{y:?}");
            assert!(y.abs().contains(expected), "{y:?}");
        }
        assert!(ln_gamma_over_e(1.0.into()).is_none());
    }

    #[test]
    fn regular_part_truncation() {
        let [s, z] = [number(1.5, 2.0), number(0.75, 0.5)];
        let [s_model, z_model] = TaylorModel::variables([s, z]);
        let mu = z_model.ln().unwrap();
        let singular = singular_part(s_model, mu, s).unwrap();
        let w = (regular_part(s, mu, 1e-2).unwrap() + singular).range();
        assert!((1e-4..0.1).contains(&w.rad()), "{w:?}");
        let w = Complex::from(w);
        let (re, im) = (1.3599556406926818, 0.37989673555982373);
        assert!(w.re.contains(re) && w.im.contains(im), "{w:?}");
    }

    #[test]
    fn singular_part_on_wide_box_bounds() {
        for (s, mu, [r_s, r_mu], sup) in [
            ([1.1, 0.0], [0.0, -0.1], [0.02, 0.1], INF),
            ([2.0, 0.0], [0.0, -0.1], [0.02, 0.1], 2.0),
            ([3.0, 0.0], [0.0, -0.1], [0.02, 0.1], 0.3),
            ([1.5, 2.0], [0.0, -0.1], [0.02, 0.1], 1.0),
            // log(-μ) is nearly ±πi.
            ([2.0, 0.0], [0.3, -0.3], [0.02, 0.35], 6.0),
            // |μ|ˢ⁻¹ is much larger than |μ|.
            ([1.9, 0.0], [0.0, 0.0], [0.02, 1e-6], 1e-3),
            // |q| is large.
            ([7.7, 0.0], [0.95, -0.04], [0.3, 0.04], 0.02),
        ] {
            let s_range = rect(s, [r_s; 2]);
            let (w, abs) = singular_part_on_wide_box(s_range, rect(mu, [r_mu; 2])).unwrap();
            assert!(abs.sup() <= sup, "{s:?}: {abs:?}");
            for (s, mu) in samples(s, r_s)
                .into_iter()
                .cartesian_product(samples(mu, r_mu))
            {
                let [s_model, mu_model] = TaylorModel::variables([s, mu]);
                if let Some(v) = singular_part(s_model, mu_model, s_range) {
                    let v = v.range();
                    let abs_v = i(v.abs().mid());
                    assert!(abs_v.subset(abs), "{s:?}, {mu:?}: {v:?}, {abs:?}");
                    let v = Complex::from(v).mid();
                    assert!(
                        v.re.subset(w.re) && v.im.subset(w.im),
                        "{s:?}, {mu:?}: {v:?}, {w:?}"
                    );
                }
            }
        }
        // |μ| can be greater than 1.
        let mu = rect([0.75, 0.0], [0.5; 2]);
        assert!(singular_part_on_wide_box(number(2.0, 0.0), mu).is_none());
    }
}
