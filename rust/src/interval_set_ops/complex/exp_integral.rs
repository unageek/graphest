//! The generalized exponential integral Eₛ(z) for complex s and z.
//!
//! For narrow boxes, it is evaluated by [`series`] if |z| is small and Re(s) is not large,
//! and by [`fn@expansion`] otherwise. For wide boxes, the results are intersected with
//! the enclosures obtained from upper bounds of |Eₛ(z)| (see [`ln_bound`]) and those obtained
//! by [`near_zero`] and [`leading_term`]. If s and z are real, and the value is real, the function
//! for real arguments is used.

use crate::{
    arb::Acb,
    arb_interval_set_ops::{
        cached, complex_exp_at, complex_exp_integral_e_at, exp,
        exp_integral_e as real_exp_integral_e, ln, rgamma_over, Cache,
    },
    ast::{ComplexPart, QuaternaryComplexOp},
    interval_set::{Site, TupperIntervalSet},
    interval_set_ops::{
        complex::{
            arithmetic::{
                add, infimum, intersection, part_of, recip_min, split_interval, supremum, Complex,
            },
            disk::Disk,
            expansion::expansion,
            gamma::reflected_gamma,
            polylog::log_series::{self, nearby_pole, singular_part, singular_part_on_wide_box},
            scaled::Scaled,
            taylor_model::{target_error, TaylorModel},
            I_ONE_HALF,
        },
        hypot, i, I_ONE, I_ZERO,
    },
};
use inari::{const_interval, interval, Decoration, Interval};
use std::cell::RefCell;

impl TupperIntervalSet {
    /// Evaluates Eₙ(x) for real n and x, where n is `self`. It is undefined for x < 0.
    pub fn exp_integral_e(&self, x: &Self) -> Self {
        Self::map_n([self, x], None, |[n, x]| {
            let domain = x.intersection(const_interval!(0.0, f64::INFINITY));
            let [n, domain] = [n, domain].map(|x| Complex::new(x, I_ZERO));
            let (ys, dec) = pieces(n, domain, ComplexPart::Re);
            (ys, if x.inf() < 0.0 { Decoration::Trv } else { dec })
        })
    }

    /// Evaluates `part` of Eₛ(z) for s = x + i y and z = a + i b, where x is `self`.
    ///
    /// For a fixed s ≠ 0, -1, -2, …, the branch cut in z is (-∞, 0), on which Eₛ(z) is continuous
    /// from above.
    pub fn exp_integral_e_part(
        &self,
        y: &Self,
        a: &Self,
        b: &Self,
        site: Option<Site>,
        part: ComplexPart,
    ) -> Self {
        Self::map_n([self, y, a, b], site, |[x, y, a, b]| {
            pieces(Complex::new(x, y), Complex::new(a, b), part)
        })
    }
}

/// The maximum value of |s| for which [`series`], [`fn@expansion`], and [`near_zero`] are used.
/// For larger ones, they can take too much time.
pub(super) const MAX_ABS_S: f64 = 1e3;

/// The maximum number of terms of [`series`].
const MAX_TERMS: u32 = 64;

/// Returns [-∞, sup(x)].
fn at_most(x: Interval) -> Interval {
    interval!(f64::NEG_INFINITY, x.sup()).unwrap()
}

/// Returns the decoration of a function of z whose branch cut is (-∞, 0), on which it is continuous
/// from above, if `is_single_valued` is `false`. `is_defined_at_zero` must be `true` only if
/// it is defined and continuous at z = 0 except for the branch cut.
pub(super) fn decoration(
    z: Complex,
    is_defined_at_zero: bool,
    is_single_valued: bool,
) -> Decoration {
    if z.contains(0.0) && !is_defined_at_zero {
        Decoration::Trv
    } else if !z.im.contains(0.0) || z.re.inf() >= 0.0 || is_single_valued {
        Decoration::Com
    } else if z.im.inf() == 0.0 {
        Decoration::Dac
    } else {
        Decoration::Def
    }
}

/// Returns enclosures of Eₛ(z) and |Eₛ(z)|. Eₛ(z) must be defined at some point in `s` × `z`.
/// `z` must not intersect both sides of the branch cut. If it intersects the cut, the values
/// on the cut are the limits from the side of `z`, or from above if `z` is on the cut.
pub(super) fn exp_integral_e(s: Complex, z: Complex) -> (Complex, Interval) {
    thread_local! {
        static CACHE: Cache<[Complex; 2], (Complex, Interval)> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, [s, z], || exp_integral_e_impl(s, z))
}

fn exp_integral_e_impl(s: Complex, z: Complex) -> (Complex, Interval) {
    if z.im.inf() < 0.0 && z.im.sup() <= 0.0 {
        // E_conj(s)(conj(z)) = conj(Eₛ(z)).
        let (w, abs) = exp_integral_e(s.conj(), z.conj());
        return (w.conj(), abs);
    }
    if s.im == I_ZERO && z.im == I_ZERO && (z.re.inf() >= 0.0 || is_meromorphic(s)) {
        let re = real_exp_integral_e(s.re, z.re);
        return (Complex::new(re, I_ZERO), re.abs());
    }

    let xs = [s, z];
    let [s_model, z_model] = TaylorModel::variables(xs);
    // |z|², which appears in the calculation, must not overflow.
    let w = if s.abs().sup() > MAX_ABS_S || z.abs().sup() > 1e100 {
        None
    } else if is_suitable_for_series(s, z) {
        series(s_model, z_model, s)
    } else {
        expansion(QuaternaryComplexOp::ExpIntegralE, s_model, z_model)
    };
    let is_tight = w.is_some_and(|w| w.model.is_tight());
    let (mut w, mut abs) = w.map_or((Complex::ENTIRE, Interval::ENTIRE), |w| w.eval(xs));
    if !is_tight {
        let bound = exp(interval!(f64::NEG_INFINITY, ln_bound(s, z)).unwrap());
        (w, abs) = intersection((w, abs), (Complex::square(bound), bound));
        for v in [near_zero(s, z), leading_term(s, z)].into_iter().flatten() {
            (w, abs) = intersection((w, abs), v);
        }
        abs = abs.intersection(w.abs());
    }
    if s.im == I_ZERO && z.im == I_ZERO && z.re.sup() <= 0.0 {
        // On the branch cut, Im(Eₛ(x)) = -π |x|ˢ⁻¹ / Γ(s) for real s (DLMF 5.5.3, 8.19.10),
        // which can be much smaller than Re(Eₛ(x)).
        let im = -Interval::PI * exp((s.re - I_ONE) * ln(-z.re)) * rgamma_over(s.re);
        w.im = w.im.intersection(im);
    }
    (w, abs)
}

/// Returns Eₛ(z₀) and exp(-z₀).
pub(super) fn initial_values(s: &Acb, z0: [f64; 2]) -> [Acb; 2] {
    [
        complex_exp_integral_e_at(s, z0),
        complex_exp_at(-z0[0], -z0[1]),
    ]
}

/// Returns `true` if `s` is a constant for which the only singularity of Eₛ(z) is a pole at z = 0.
fn is_meromorphic(s: Complex) -> bool {
    s.is_real_integer() && s.re.sup() <= 0.0
}

/// Returns `true` if [`series`] is used for `s` and `z`. Otherwise, [`fn@expansion`] is used.
pub(super) fn is_suitable_for_series(s: Complex, z: Complex) -> bool {
    // If Re(s) > 0, the terms of the series can nearly cancel unless |z| is small.
    // Their poles at s = 1, 2, … are removed only up to `MAX_N`.
    let max_abs_z = if s.re.sup() <= 0.0 { 1.0 } else { 0.5 };
    z.abs().sup() <= max_abs_z && s.re.sup() <= log_series::MAX_N
}

/// Returns enclosures of p and 1 - δ for which Eₛ(z) = (e⁻ᶻ / p) (1 - δ), or [`None`] if |δ| can be
/// 1 or greater. p is z if |z| is larger than |s - 1|, which is indicated by the last value,
/// and s - 1 otherwise.
pub(super) fn leading_factors(s: Complex, z: Complex) -> Option<(Complex, Complex, bool)> {
    // By DLMF 8.19.12, Eₛ(z) = (e⁻ᶻ / p) (1 - δ) for δ = q eᶻ Eᵣ(z), where (p, q, r) is
    // (z, s, s + 1) or (s - 1, z, s - 1).
    let is_z_large = z.abs().mid() >= (s - Complex::ONE).abs().mid();
    let terms = |s: Complex| {
        if is_z_large {
            (z, s, s + Complex::ONE)
        } else {
            let s1 = s - Complex::ONE;
            (s1, z, s1)
        }
    };
    let scaled_abs = |s: Complex| {
        exp(ln_scaled_abs_by_rays(s, z, I_ZERO).intersection(ln_abs_by_arc(s, z) + z.re))
    };
    let (p, q, r) = terms(s);
    // The same formula gives another bound of |eᶻ Eᵣ(z)|, which is smaller if |Im(s)| is large.
    let bound = {
        let (p, q, r) = terms(r);
        (I_ONE + q.abs() * scaled_abs(r)) * recip_min(p.abs())
    };
    let abs_delta = (q.abs() * scaled_abs(r).min(bound)).sup();
    (abs_delta < 1.0).then(|| {
        let delta = Complex::square(i(abs_delta));
        (p, Complex::ONE + delta, is_z_large)
    })
}

/// Returns enclosures of Eₛ(z) and |Eₛ(z)|, or [`None`] if they are not found. They are narrow
/// relative to the ranges if |s| is much smaller than |z|, or |z| is much smaller than |s|.
fn leading_term(s: Complex, z: Complex) -> Option<(Complex, Interval)> {
    let (p, factor, is_z_large) = leading_factors(s, z)?;
    // log|e⁻ᶻ / p|.
    let ln_term = if is_z_large && z.abs().inf() >= 1.0 {
        // |e⁻ᶻ / z| decreases with Re(z) and |Im(z)| if |z| ≥ 1.
        let f = |x: Interval, y: Interval| -x - ln(hypot(x, y));
        let (x, y) = (z.re, z.im.abs());
        let min = f(supremum(x), supremum(y)).inf();
        let max = f(infimum(x), infimum(y)).sup();
        interval!(min, max).unwrap()
    } else {
        -z.re - ln(p.abs())
    };
    let ln_abs = ln_term + ln(factor.re);
    let arg = factor.ln().im - z.im - p.ln().im;
    Some((Complex::new(ln_abs, arg).exp(), exp(ln_abs)))
}

/// Returns an enclosure of log|Eₛ(z)|, which has an upper bound only if Re(s) > 1.
/// See [`ln_bound`] for Im(z) < 0 and Re(z) < 0.
fn ln_abs_by_arc(s: Complex, z: Complex) -> Interval {
    let (sigma, u) = (s.re, (-s.im).max(I_ZERO));
    if sigma.inf() <= 1.0 {
        return Interval::ENTIRE;
    }
    // In the integral in `ln_scaled_abs_by_rays`, let the path go from 1 to r along the real axis,
    // then to r e^(-iθ) along the circle of radius r, and then to ∞ e^(-iθ) along a ray,
    // where r ≥ 1, θ = max(arg(z) - π/2, 0), and arg(z) is taken from [-π/2, 3π/2].
    // Since 0 ≤ θ ≤ π and Re(z e^(-iθ)) ≥ 0,
    // |Eₛ(z)| ≤ e^(|z| r) (1 - r⁻ᵖ) / p + e^(π u) r⁻ᵖ (π e^(|z| r) + 1 / p) for p = σ - 1.
    let p = sigma - I_ONE;
    let abs_z = supremum(z.abs()).max(i(f64::MIN_POSITIVE));
    let r = abs_z.sqrt().recip().max(I_ONE);
    let growth = exp(abs_z * r);
    let power = exp(-p * ln(r));
    let segment = growth * (I_ONE - power) / p;
    let rest = power * (Interval::PI * growth + p.recip());
    let ln_factor = Interval::PI * u;
    at_most(ln_factor + ln(segment * exp(-ln_factor) + rest))
}

/// Returns an upper bound of log|Eₛ(z)|, or ∞ if it is not found. Where Im(z) < 0 and Re(z) < 0,
/// it is a bound of the analytic continuation of Eₛ(z) from above the branch cut.
pub(super) fn ln_bound(s: Complex, z: Complex) -> f64 {
    (ln_scaled_abs_by_rays(s, z, I_ZERO) - z.re)
        .intersection(ln_abs_by_arc(s, z))
        .sup()
}

/// Returns an enclosure of log|eᶻ Eₛ(z)| + θ Im(s), where θ is in `theta`.
/// See [`ln_bound`] for Im(z) < 0 and Re(z) < 0.
pub(super) fn ln_scaled_abs_by_rays(s: Complex, z: Complex, theta: Interval) -> Interval {
    // Eₛ(z) = ∫ e^(-z t) t⁻ˢ dt along t = 1 + r e^(-iφ) for r ≥ 0 and 0 ≤ φ < π
    // if c = Re(z e^(-iφ)) > 0. Since -φ ≤ arg(t) ≤ 0, |t⁻ˢ| ≤ |t|^(-σ) e^(φ max(-v, 0)),
    // where σ = Re(s) and v = Im(s).
    let (sigma, v) = (s.re, s.im);
    let k = (-sigma.inf()).max(0.0);
    let half_sqrt_3 = i(3.0).sqrt() * I_ONE_HALF;
    // sin(φ) and cos(φ) for φ = j π/6.
    let directions = [
        (I_ZERO, I_ONE),
        (I_ONE_HALF, half_sqrt_3),
        (half_sqrt_3, I_ONE_HALF),
        (I_ONE, I_ZERO),
        (half_sqrt_3, -I_ONE_HALF),
        (I_ONE_HALF, -half_sqrt_3),
    ];
    let bound = |(j, (sin, cos)): (usize, (Interval, Interval))| {
        let phi = Interval::FRAC_PI_6 * i(j as f64);
        let c = (z.re * cos + z.im * sin).inf();
        if j == 0 && c >= 0.0 && sigma.inf() > 1.0 {
            // |Eₛ(z)| ≤ E_σ(x) ≤ e⁻ˣ / (x + σ - 1) for x = Re(z), since
            // (σ - 1) E_σ(x) + x E_σ₋₁(x) = e⁻ˣ (DLMF 8.19.12) and E_σ₋₁(x) ≥ E_σ(x).
            return theta * v - ln(i(c) + sigma - I_ONE);
        }
        if c <= 0.0 || k == f64::INFINITY {
            return Interval::ENTIRE;
        }
        let c = i(c);
        // |t| ≥ sin(φ) if φ > π/2; otherwise, |t| ≥ 1.
        let ln_power = if j > 3 {
            -sigma.max(I_ZERO) * ln(sin)
        } else {
            I_ZERO
        };
        // Since |t| ≤ 1 + r, the rest is the logarithm of a bound of ∫ e^(-c r) (1 + r)ᵏ dr.
        let ln_integral = if k <= 0.5 * c.inf() {
            // (1 + r)ᵏ ≤ e^(k r).
            -ln(c - i(k))
        } else {
            // (1 + r)ᵏ ≤ (k / (q c))ᵏ e^(q c (1 + r) - k) for any q.
            let q_c = c * (I_ONE - I_ONE_HALF / i(k + 1.0).sqrt());
            i(k) * (ln(i(k) / q_c) - I_ONE) + q_c - ln(c - q_c)
        };
        // φ max(-v, 0) + θ v.
        let [neg, pos] = split_interval(v, 0.0);
        let ln_factor = ((theta - phi) * neg).convex_hull(theta * pos);
        ln_factor + ln_power + ln_integral
    };
    directions
        .into_iter()
        .enumerate()
        .map(|x| at_most(bound(x)))
        .fold(Interval::ENTIRE, Interval::intersection)
}

/// Returns enclosures of Eₛ(z) and |Eₛ(z)| for a box of z that can contain 0, or [`None`] if they
/// are not found.
fn near_zero(s: Complex, z: Complex) -> Option<(Complex, Interval)> {
    let is_z_large = z.abs().sup() > 1.0;
    // For |z| > 1, the integral below must converge, and the singular part must be
    // Γ(1 - s) zˢ⁻¹, from which no pole is removed.
    let is_applicable = !is_z_large || s.re.sup() < 1.0 && nearby_pole(s).is_none();
    if s.abs().sup() > MAX_ABS_S || !is_applicable {
        return None;
    }
    let singular = if s == Complex::ONE {
        // Γ(1 - s) zˢ⁻¹ + 1 / (s - 1) → -(log(z) + γ) as s → 1.
        let w = -(z.ln() + Complex::ONE * const_interval!(0.5772156649015328, 0.5772156649015329));
        (w, w.abs())
    } else {
        singular_part_on_wide_box(s, -z)?
    };
    if is_z_large {
        // For Re(s) < 1, Eₛ(z) = Γ(1 - s) zˢ⁻¹ - ∫ e^(-z t) t⁻ˢ dt for 0 ≤ t ≤ 1
        // (DLMF 8.2.1, 8.2.3, 8.19.1), where the absolute value of the integral is at most
        // max(1, e⁻ˣ) / (1 - Re(s)) for x = Re(z).
        let bound = exp((-z.re).max(I_ZERO)) / (I_ONE - s.re);
        let abs = interval!(0.0, bound.sup()).unwrap();
        return Some(add(singular, (Complex::square(bound), abs)));
    }
    let [s_model, z_model] = TaylorModel::variables([s, z]);
    let target = target_error(s_model, z_model);
    let regular = regular_part(s_model, z_model, s, target)?.eval([s, z]);
    Some(add(singular, (regular, regular.abs())))
}

/// Returns `part` of Eₛ(z) and its decoration in the form for [`TupperIntervalSet::map_n`].
fn pieces(s: Complex, z: Complex, part: ComplexPart) -> ([Interval; 3], Decoration) {
    let is_undefined = [s.re, s.im, z.re, z.im].iter().any(|x| x.is_empty())
        || z == Complex::ZERO && s.re.sup() <= 1.0;
    if is_undefined {
        return ([Interval::EMPTY; 3], Decoration::Trv);
    }
    let [y0, y1] = if z == Complex::ZERO {
        // Eₛ(0) = 1 / (s - 1) for Re(s) > 1.
        let re = (s.re - I_ONE).intersection(const_interval!(0.0, f64::INFINITY));
        let w = Complex::new(re, s.im).recip_hull();
        [part_of((w, w.abs()), part), Interval::EMPTY]
    } else {
        split(z, is_meromorphic(s)).map(|z| {
            if z.is_empty() {
                Interval::EMPTY
            } else {
                part_of(exp_integral_e(s, z), part)
            }
        })
    };
    let dec = decoration(z, s.re.inf() > 1.0, is_meromorphic(s));
    ([y0, y1, Interval::EMPTY], dec)
}

/// Returns the model of the sum over k in [`series`], or [`None`] if the box is too wide.
/// The truncation error is at most `target`.
pub(super) fn regular_part(
    s: TaylorModel<2>,
    z: TaylorModel<2>,
    s_range: Complex,
    target: f64,
) -> Option<TaylorModel<2>> {
    let pole = nearby_pole(s_range);
    let r = i(z.range().mag());
    // `c` is (-z)ᵏ / k!, and `abs_c` is rᵏ / k!.
    let (mut c, mut abs_c) = (TaylorModel::from(1.0), I_ONE);
    let mut sum = TaylorModel::from(0.0);
    for k in 0..MAX_TERMS {
        let k1 = f64::from(k + 1);
        let ratio = r / i(k1);
        // |s - 1 - j| ≥ 1 for j ≥ k if k ≥ Re(s).
        if f64::from(k) >= s_range.re.sup() && ratio.sup() <= 0.5 {
            let rest = abs_c / (I_ONE - ratio);
            if rest.sup() <= target {
                return Some(sum + Disk::disk(rest));
            }
        }
        if pole != Some(k1) {
            sum = sum + c * (s - k1).recip()?;
        }
        c = c * -z * (Disk::from(1.0) / k1);
        abs_c *= ratio;
    }
    None
}

/// Returns the model of Eₛ(z), or [`None`] if the box is too wide. At the center of the box, Im(z)
/// must be nonnegative if Re(z) is negative, unless s = 0, -1, -2, …. `s_range` is the range of s.
///
/// For s ≠ 1, 2, 3, …, Eₛ(z) = Γ(1 - s) zˢ⁻¹ + ∑ₖ (-z)ᵏ / (k! (s - 1 - k)) for k = 0, 1, …
/// (DLMF 8.19.10). If s is near a positive integer n, the pole at s = n of the term for k = n - 1
/// is moved to the first term, where it is removed; see the module documentation of
/// [`polylog::log_series`], in which μ = -z.
///
/// [`polylog::log_series`]: crate::interval_set_ops::complex::polylog::log_series
pub(super) fn series(s: TaylorModel<2>, z: TaylorModel<2>, s_range: Complex) -> Option<Scaled<2>> {
    let singular = if nearby_pole(s_range).is_some() {
        singular_part(s, -z, s_range)?.into()
    } else {
        let (f, g) = reflected_gamma(s)?;
        Scaled::exp(g + (s - 1.0) * z.ln()?)? * f
    };
    Some(singular + regular_part(s, z, s_range, target_error(s, z))?.into())
}

/// Splits z at the branch cut (-∞, 0) if it intersects both sides of it, unless
/// `is_single_valued` is `true`, or at 0 if it is on the real or imaginary axis, since the parts
/// of the function can tend to ∞ with different signs on both sides of 0. One of the results can be
/// empty.
pub(super) fn split(z: Complex, is_single_valued: bool) -> [Complex; 2] {
    let contains_zero = |x: Interval| x.inf() < 0.0 && x.sup() > 0.0;
    let intersects_both_sides = z.re.inf() < 0.0 && z.im.inf() < 0.0 && z.im.sup() >= 0.0;
    if intersects_both_sides && !is_single_valued || z.re == I_ZERO && contains_zero(z.im) {
        split_interval(z.im, 0.0).map(|y| Complex::new(z.re, y))
    } else if z.im == I_ZERO && contains_zero(z.re) {
        split_interval(z.re, 0.0).map(|x| Complex::new(x, z.im))
    } else {
        [z, Complex::EMPTY]
    }
}

/// Returns bₖ for k < `terms`, where Eₛ(z₀ + h t) = ∑ₖ bₖ tᵏ, or [`None`] if z₀ is too close to 0.
/// `values` are those given by [`initial_values`].
pub(super) fn taylor_coefficients(
    s: Disk,
    z0: Disk,
    h: f64,
    values: [Disk; 2],
    terms: usize,
) -> Option<Vec<Disk>> {
    // bₖ = (-h)ᵏ Eₛ₋ₖ(z₀) / k! since Eₛ'(z) = -Eₛ₋₁(z) (DLMF 8.19.13).
    // By z Eₛ₋₁(z) = exp(-z) - (s - 1) Eₛ(z) (DLMF 8.19.12),
    // (k + 1) bₖ₊₁ = -q (eₖ - (s - k - 1) bₖ), where q = h / z₀ and exp(-(z₀ + h t)) = ∑ₖ eₖ tᵏ.
    let q = z0.recip()? * h;
    let [v, mut e] = values;
    let mut b = vec![v];
    for k in 1..terms {
        let k = k as f64;
        b.push(q * ((s + -Disk::from(k)) * b[b.len() - 1] - e) / k);
        e = -e * h / k;
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{hull, number, rect, samples, set};
    use itertools::{iproduct, Itertools};
    use std::array::from_fn;
    use Decoration::*;

    const INF: f64 = f64::INFINITY;

    /// Evaluates the real part, the imaginary part, and the absolute value of Eₛ(z).
    fn eval(s: Complex, z: Complex) -> [TupperIntervalSet; 3] {
        let [x, y, a, b] = [s.re, s.im, z.re, z.im].map(set);
        [ComplexPart::Re, ComplexPart::Im, ComplexPart::Abs]
            .map(|part| x.exp_integral_e_part(&y, &a, &b, None, part))
    }

    #[test]
    fn exp_integral_e_bounds() {
        for (s, z, [r_s, r_z], max_ratio) in [
            // `series`.
            ([0.5, 2.0], [0.125, 0.25], [0.05, 0.02], 2.0),
            ([2.05, 0.05], [-0.25, 0.125], [0.05; 2], 2.5),
            // `expansion`.
            ([0.5, 2.0], [3.0, 4.0], [0.05; 2], 1.5),
            ([-7.0, 0.5], [-7.0, 0.5], [0.05; 2], 2.0),
            ([5.0, -8.0], [-12.0, 3.0], [0.01; 2], 2.0),
            // `ln_bound`.
            ([2.0, 1.0], [5.0, 0.0], [1.0, 2.0], 4.0),
            ([2.0, 0.0], [0.0, 6.0], [1.0, 2.0], 6.0),
            ([0.0, 0.0], [-6.0, 3.0], [1.0, 2.0], 45.0),
            ([2.0, 0.0], [-0.5, 0.5], [0.5, 0.7], 80.0),
            ([2.0, 3.0], [-3.0, -0.25], [0.1, 0.25], 300.0),
            // `near_zero`, where |Γ(1 - s) zˢ⁻¹| is much smaller than |Eₛ(z)|.
            ([-50.0, 0.0], [-4.0, 32.5], [0.0, 0.5], 100.0),
            // `near_zero`, where |∫ e^(-z t) t⁻ˢ dt| is nearly 1 / (1 - s).
            ([0.8, 0.0], [3.0, 0.0], [0.0, 1.0], 4.0),
        ] {
            let bounds = |s: Complex, z: Complex| eval(s, z).map(|x| hull(&x));
            let ys = bounds(rect(s, [r_s; 2]), rect(z, [r_z; 2]));
            let ranges = samples(s, r_s)
                .into_iter()
                .cartesian_product(samples(z, r_z))
                .map(|(s, z)| bounds(s, z).map(|x| i(x.mid())))
                .reduce(|x, y| from_fn(|k| x[k].convex_hull(y[k])))
                .unwrap();
            for (y, range) in ys.into_iter().zip(ranges) {
                assert!(range.subset(y), "{s:?}, {z:?}: {y:?}, {range:?}");
                let ratio = y.wid() / range.wid();
                assert!(ratio < max_ratio, "{s:?}, {z:?}: {ratio}");
            }
        }
    }

    #[test]
    fn exp_integral_e_branches() {
        let unit = const_interval!(-1.0, 1.0);
        let left = const_interval!(-2.0, -1.0);
        // Returns the number of the pieces of Re(Eₛ(z)) and the decoration.
        let f = |s: f64, z: Complex| {
            let (ys, dec) = pieces(number(s, 0.0), z, ComplexPart::Re);
            (ys.iter().filter(|y| !y.is_empty()).count(), dec)
        };
        // z intersects the branch cut.
        assert_eq!(f(0.5, Complex::new(left, unit)), (2, Def));
        assert_eq!(
            f(0.5, Complex::new(left, const_interval!(0.0, 1.0))),
            (1, Dac)
        );
        assert_eq!(f(-2.0, Complex::new(left, unit)), (1, Com));
        // The pieces contain the values below, on, and above the branch cut.
        for (s, y1) in iproduct!([-2.0, 0.5], [0.0, 0.05]) {
            let s = number(s, 0.0);
            let z = Complex::new(const_interval!(-1.05, -1.0), interval!(-0.05, y1).unwrap());
            let ys = eval(s, z);
            for (x, y) in iproduct!([-1.05, -1.0], [-0.05, -0.02, 0.0, y1]) {
                for (ys, v) in ys.iter().zip(eval(s, number(x, y))) {
                    let v = i(hull(&v).mid());
                    assert!(ys.iter().any(|y| v.subset(y.x)), "{s:?}, {x}, {y}: {ys:?}");
                }
            }
        }
        // Im(Eₛ(z)) = 0 for z > 0.
        let (w, _) = exp_integral_e(number(0.5, 0.0), Complex::new(unit, I_ZERO));
        assert!(w.im.contains(0.0));
        // |Im(Eₛ(z))| is much smaller than |Re(Eₛ(z))| ≈ 4e11.
        let y = hull(&eval(number(0.5, 0.0), number(-30.0, 0.0))[1]);
        assert!(y.contains(-0.3236043187592832) && y.wid() < 1e-15, "{y:?}");
        // z = 0.
        assert_eq!(f(1.0, Complex::ZERO), (0, Trv));
        assert_eq!(f(3.0, Complex::ZERO), (1, Com));
        assert_eq!(hull(&eval(number(3.0, 0.0), Complex::ZERO)[0]), i(0.5));
        // The parts tend to ∞ and -∞ on both sides of z = 0.
        for (s, z, part) in [
            (-2.0, Complex::new(I_ZERO, unit), ComplexPart::Im),
            (0.0, Complex::new(I_ZERO, unit), ComplexPart::Im),
            (0.0, Complex::new(unit, I_ZERO), ComplexPart::Re),
            (1.0 / 3.0, Complex::new(unit, I_ZERO), ComplexPart::Re),
            (1.0, Complex::new(I_ZERO, unit), ComplexPart::Im),
        ] {
            let (ys, dec) = pieces(number(s, 0.0), z, part);
            assert_eq!(dec, Trv, "{s}, {z:?}");
            let [y0, y1, _] = ys;
            assert!(y0.disjoint(y1) && !y1.is_empty(), "{s}, {z:?}: {ys:?}");
        }
    }

    #[test]
    fn exp_integral_e_extreme_arguments() {
        let xs = [-f64::MAX, -1e-310, 0.0, 1.0, f64::MAX].map(i);
        let wide = [
            const_interval!(f64::NEG_INFINITY, -1.0),
            const_interval!(f64::MAX, f64::INFINITY),
            Interval::ENTIRE,
        ];
        let xs = xs.into_iter().chain(wide).collect::<Vec<_>>();
        for (&x, &y, &a, &b) in iproduct!(&xs, &xs, &xs, &xs) {
            eval(Complex::new(x, y), Complex::new(a, b));
        }
    }

    #[test]
    fn exp_integral_e_ln_bound() {
        for (s, z, r, max_error) in [
            // φ = 0.
            ([5.0, 0.0], [1.0, 0.0], 0.0, 0.1),
            ([1.0, -4.0], [2.0, 6.0], 0.25, 1.0),
            ([-2.0, 1.0], [6.0, 1.0], 0.0, 0.5),
            ([-20.0, 0.0], [5.0, 0.0], 1.0, 2.0),
            // φ = π/6, π/3, …, 5π/6.
            ([0.5, 0.0], [4.0, 4.0], 0.0, 0.2),
            ([1.0, -6.0], [-1.0, 8.0], 0.25, 4.0),
            ([2.0, -3.0], [-3.0, 3.0], 0.25, 4.0),
            ([6.0, 0.0], [-2.0, 2.0], 0.25, 1.5),
            ([5.0, 0.0], [-6.0, 0.5], 0.0, 0.5),
            ([0.5, -10.0], [-1.0, 0.0], 0.0, 7.0),
            ([-2.0, 0.0], [-6.0, -3.0], 0.0, 2.5),
            // The arc and the ray.
            ([1.01, 0.0], [-1e-100, 0.0], 0.0, 0.5),
            ([2.0, -10.0], [-0.5, 0.0], 0.0, 11.0),
        ] {
            let bound = ln_bound(rect(s, [r; 2]), rect(z, [r; 2]));
            let max = samples(s, r)
                .into_iter()
                .cartesian_product(samples(z, r))
                .map(|(s, z)| exp_integral_e(s, z).1.sup().ln())
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                max <= bound && bound <= max + max_error,
                "{s:?}, {z:?}: {bound}, {max}"
            );
        }
    }

    #[test]
    fn exp_integral_e_leading_term() {
        // |Eₛ(z)| ranges over [min, max].
        for (s, re, im, [min, max]) in [
            // |s| is smaller than |z|.
            (
                [0.25, 0.5],
                [2.0, 9.0],
                [-4.0, 3.0],
                [1.246525914626369e-5, 0.06194959805787687],
            ),
            (
                [0.25, 0.5],
                [-9.0, -6.0],
                [1.0, 5.0],
                [50.2164957484942, 912.7358487761616],
            ),
            (
                [0.25, 0.5],
                [6.0, INF],
                [-1.0, 1.0],
                [0.0, 0.0003985859559711166],
            ),
            (
                [0.25, 0.5],
                [-INF, -6.0],
                [1.0, 5.0],
                [50.2164957484942, INF],
            ),
            // |z| is smaller than |s|.
            (
                [40.0, 9.0],
                [1.0, 3.0],
                [-2.0, 1.0],
                [0.0011512023093117625, 0.009057850033511562],
            ),
            (
                [40.0, 0.0],
                [-0.03125, 0.03125],
                [0.0, 0.03125],
                [0.02483170501905292, 0.02647673328037316],
            ),
            // The same, where |Im(s)| is large.
            (
                [0.25, -300.0],
                [1.0, 2.0],
                [-1.0, 0.5],
                [0.00044962490492478563, 0.0012283252450088712],
            ),
            (
                [100.0, -10.0],
                [-0.03125, 0.03125],
                [0.0, 0.03125],
                [0.009737595486092317, 0.010372494822602338],
            ),
        ] {
            let [re, im] = [re, im].map(|[x, y]: [f64; 2]| interval!(x, y).unwrap());
            let abs = hull(&eval(number(s[0], s[1]), Complex::new(re, im))[2]);
            assert!(
                abs.inf() <= min && max <= abs.sup(),
                "{s:?}, {re:?}: {abs:?}"
            );
            assert!(
                min <= 1.5 * abs.inf() && abs.sup() <= 1.5 * max,
                "{s:?}, {re:?}: {abs:?}"
            );
        }
        for (s, z, re, im) in [
            // The bound of |δ| is nearly attained.
            ([3.0, 0.0], [1.0, 0.0], 0.10969196719776014, 0.0),
            // The real part of the leading term is positive.
            (
                [0.25, 0.5],
                [6.0, 1.34],
                -1.9002021033776844e-05,
                -0.0003832997484405434,
            ),
        ] {
            let (w, abs) = leading_term(number(s[0], s[1]), number(z[0], z[1])).unwrap();
            assert!(
                w.re.contains(re) && w.im.contains(im),
                "{s:?}, {z:?}: {w:?}"
            );
            assert!(abs.contains(f64::hypot(re, im)), "{s:?}, {z:?}: {abs:?}");
        }
        // arg(Eₛ(z)) → -Im(z) - π as Re(z) → -∞.
        for x in [i(-6.0), const_interval!(f64::NEG_INFINITY, -6.0)] {
            let (w, _) = leading_term(number(0.25, 0.0), Complex::new(x, I_ONE)).unwrap();
            assert!(
                w.re.contains(-47.54384385655112) && w.re.sup() < 0.0,
                "{w:?}"
            );
            assert!(
                w.im.contains(51.05458240632622) && w.im.inf() > 0.0,
                "{w:?}"
            );
        }
    }

    #[test]
    fn exp_integral_e_near_zero() {
        // z is a box around 0, on which |Eₛ(z)| is nearly the smallest at a corner.
        for (s, r) in [
            ([-2.0, 0.0], 0.1),
            ([-0.5, 0.25], 0.01),
            ([0.5, 0.0], 0.01),
            ([1.0, 0.0], 0.01),
            ([-50.0, 0.0], 3.0),
        ] {
            let s = number(s[0], s[1]);
            let y = hull(&eval(s, rect([0.0; 2], [r; 2]))[2]);
            let min = iproduct!([-r, r], [-r, r])
                .map(|(x, y)| hull(&eval(s, number(x, y))[2]).inf())
                .fold(INF, f64::min);
            assert!(y.sup() == INF && y.inf() <= min, "{s:?}: {y:?}, {min}");
            assert!(y.inf() > 0.7 * min, "{s:?}: {y:?}, {min}");
        }
    }

    #[test]
    fn exp_integral_e_real() {
        let f = |n: Interval, x: Interval| {
            let y = set(n).exp_integral_e(&set(x));
            (hull(&y), y.decoration())
        };
        // Checks that `y` contains [y0, y1] and is at most `tol` wider.
        let check = |y: Interval, y0: f64, y1: f64, tol: f64| {
            assert!(
                y.inf() <= y0 && y1 <= y.sup() && y.wid() <= y1 - y0 + tol,
                "{y:?}"
            );
        };

        let (y, d) = f(i(3.0), const_interval!(0.0, 1.0));
        check(y, 0.10969196719776013, 0.5, 1e-15);
        assert_eq!(d, Com);
        // Eₙ(x) decreases with n and x.
        let (y, d) = f(const_interval!(-2.0, 3.0), const_interval!(0.5, 1.0));
        check(y, 0.10969196719776013, 15.769797152528469, 1e-13);
        assert_eq!(d, Com);
        // Eₙ(x) → +∞ as x → 0⁺ for n ≤ 1.
        assert_eq!(f(I_ONE, const_interval!(0.0, 1.0)).0.sup(), INF);
        // Arb fails to compute this one.
        let (y, _) = f(i(1e6), i(1e-300));
        check(y, 1.000001000001e-6, 1.0000010000010001e-6, 2e-12);
        // An enclosure of 1 + 10^-20, for which Eₙ(0) = 1/(n - 1) = 10^20, unlike for n = 1.
        let (y, d) = f(const_interval!(1.0, 1.0000000000000002), I_ZERO);
        assert!(y.sup() == INF && d == Trv);
        // A huge order.
        let (y, _) = f(const_interval!(1e20, 1.0000000000000002e20), I_ONE);
        check(y, 3.678794411714423e-21, 3.678794411714424e-21, 1e-35);

        // Eₙ(x) is defined for x < 0 only as a complex function.
        assert!(set(I_ZERO).exp_integral_e(&set(i(-1.0))).is_empty());
        let f = |n: f64, x: Interval| hull(&eval(number(n, 0.0), Complex::new(x, I_ZERO))[0]);
        // For n = -1, -3, -5, …, Eₙ(x) increases on (-∞, 0).
        let y = f(-1.0, const_interval!(-2.0, -0.5));
        check(y, -1.8472640247326626, 3.2974425414002564, 1e-14);
        // For n = 0, -2, -4, …, Eₙ(x) has a single maximum on (-∞, 0),
        // E₀(-1) = -e and E₋₂(-1.5960…) = -1.6445….
        let y = f(0.0, const_interval!(-2.0, -0.5));
        assert!(y.inf() <= -3.694528049465325 && -2.718281828459045 <= y.sup());
        let y = f(-2.0, const_interval!(-1.6, -1.59));
        assert!(-1.6445377625414788 <= y.sup() && y.sup() < -1.63, "{y:?}");
    }

    #[test]
    fn exp_integral_e_values() {
        for (s, z, re, im) in [
            // `series`.
            (
                [2.5, 1.0],
                [0.25, 0.25],
                0.22815794389924485,
                -0.24582634939472645,
            ),
            (
                [3.0, 0.0],
                [0.125, -0.25],
                0.3545525249709399,
                0.15591135641778353,
            ),
            (
                [3.0625, 0.03125],
                [-0.25, 0.125],
                0.6893827844510714,
                -0.24587586941331308,
            ),
            // `expansion`.
            (
                [-2.5, 1.5],
                [4.0, 3.0],
                -0.0021599592014224507,
                0.003698118788821564,
            ),
            (
                [0.5, -1.0],
                [-6.0, 2.0],
                20.63449601570438,
                73.96460503744278,
            ),
            (
                [-3.0, 2.0],
                [-5.0, -1.0],
                -5.403614619892993,
                -16.018563948363777,
            ),
            (
                [12.0, 5.0],
                [-20.0, 1.0],
                -44396875.03122799,
                11307980.838516155,
            ),
            (
                [-2.0, 0.0],
                [1.0, 2.0],
                -0.19707629553097955,
                0.17758175869954834,
            ),
            (
                [33.0, 0.0],
                [0.25, 0.25],
                0.023343032086480576,
                -0.006159675329424434,
            ),
            // On the branch cut.
            (
                [0.5, 0.0],
                [-4.0, 0.0],
                -16.45262776550723,
                -0.886226925452758,
            ),
            (
                [1.0, 0.0],
                [-2.0, 0.0],
                -4.95423435600189,
                -3.141592653589793,
            ),
            (
                [0.5, -1.0],
                [-4.0, 0.0],
                -17.4900954962945,
                9.131686518160118,
            ),
        ] {
            let ys = eval(number(s[0], s[1]), number(z[0], z[1]));
            let abs = f64::hypot(re, im);
            for (y, expected) in ys.iter().zip([re, im, abs]) {
                let y = hull(y);
                let error = (y - i(expected)).mag();
                assert!(error < 2e-14 * abs, "{s:?}, {z:?}: {y:?}");
            }
        }
    }

    #[test]
    fn regular_part_truncation() {
        let [s, z] = [number(4.75, 0.0), number(0.5, 0.25)];
        let [s_model, z_model] = TaylorModel::variables([s, z]);
        let singular = singular_part(s_model, -z_model, s).unwrap();
        let w = (regular_part(s_model, z_model, s, 1e-2).unwrap() + singular).range();
        assert!((1e-4..1e-2).contains(&w.rad()), "{w:?}");
        let w = Complex::from(w);
        let (re, im) = (0.1307469704380872, -0.04321255053769013);
        assert!(w.re.contains(re) && w.im.contains(im), "{w:?}");
    }
}
