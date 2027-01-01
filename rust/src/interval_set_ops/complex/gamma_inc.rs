//! The incomplete gamma functions Γ(a, z), γ(a, z), P(a, z), and Q(a, z) for complex a and z.
//!
//! Each of them is obtained from γ(a, z) or Γ(a, z), whichever can be evaluated more accurately,
//! since γ(a, z) + Γ(a, z) = Γ(a), P(a, z) = γ(a, z) / Γ(a), and Q(a, z) = Γ(a, z) / Γ(a)
//! (DLMF 8.2.3, 8.2.4). γ(a, z) is given by its power series, and Γ(a, z) = zᵃ E₁₋ₐ(z)
//! (DLMF 8.19.1) by the exponential integral; see [`by_models`]. For wide boxes, the results are
//! intersected with those of [`on_wide_box`]. Where the functions are real for real a and z,
//! [`real_gamma_inc`] is used instead.

use crate::{
    arb_interval_set_ops::{
        cached, exp, gamma_inc as gamma_inc_upper, gamma_inc_lower, gamma_inc_lower_regularized,
        gamma_inc_regularized, ln, rgamma_over, Cache,
    },
    ast::{ComplexPart, QuaternaryComplexOp},
    interval_set::{Site, TupperIntervalSet},
    interval_set_ops::{
        complex::{
            arithmetic::{
                add, infimum, intersection, mul, neg, part_of, power, re_by_mean_value, supremum,
                Complex,
            },
            disk::Disk,
            exp_integral::{
                self, exp_integral_e, is_suitable_for_series, leading_factors,
                ln_scaled_abs_by_rays, regular_part, series, split,
            },
            expansion::expansion,
            gamma::{gamma, is_gamma_pole, outside_poles, recip_gamma, reflected_gamma_factors},
            ln_hypot,
            polygamma::{ln_gamma_over_power, polygamma},
            polylog::log_series::nearby_pole,
            scaled::Scaled,
            taylor_model::{linearization_error, target_error, TaylorModel},
            I_ONE_HALF,
        },
        hypot, i, I_ONE, I_ZERO,
    },
};
use inari::{const_interval, interval, Decoration, Interval};
use std::cell::RefCell;

impl TupperIntervalSet {
    /// Evaluates Γ(a, x) for real a and x, where a is `self`. It is undefined for x < 0.
    pub fn gamma_inc(&self, x: &Self) -> Self {
        self.gamma_inc_real(x, QuaternaryComplexOp::GammaInc)
    }

    /// Evaluates γ(a, x) for real a and x, where a is `self`. It is undefined for x < 0.
    pub fn gamma_inc_lower(&self, x: &Self) -> Self {
        self.gamma_inc_real(x, QuaternaryComplexOp::GammaIncLower)
    }

    /// Evaluates P(a, x) for real a and x, where a is `self`. It is undefined for x < 0.
    pub fn gamma_inc_lower_regularized(&self, x: &Self) -> Self {
        self.gamma_inc_real(x, QuaternaryComplexOp::GammaIncLowerRegularized)
    }

    /// Evaluates `part` of f(a, z) for a = x + i y and z = u + i v, where x is `self`, and f is
    /// one of the incomplete gamma functions.
    ///
    /// For a fixed a, the branch cut in z is (-∞, 0), on which f(a, z) is continuous from above,
    /// unless [`is_single_valued`] holds.
    pub fn gamma_inc_part(
        &self,
        y: &Self,
        u: &Self,
        v: &Self,
        f: QuaternaryComplexOp,
        site: Option<Site>,
        part: ComplexPart,
    ) -> Self {
        Self::map_n([self, y, u, v], site, |[x, y, u, v]| {
            pieces(f, Complex::new(x, y), Complex::new(u, v), part)
        })
    }

    /// Evaluates Q(a, x) for real a and x, where a is `self`. It is undefined for x < 0.
    pub fn gamma_inc_regularized(&self, x: &Self) -> Self {
        self.gamma_inc_real(x, QuaternaryComplexOp::GammaIncRegularized)
    }

    fn gamma_inc_real(&self, x: &Self, f: QuaternaryComplexOp) -> Self {
        Self::map_n([self, x], None, |[a, x]| {
            let domain = x.intersection(const_interval!(0.0, f64::INFINITY));
            let [a, domain] = [a, domain].map(|x| Complex::new(x, I_ZERO));
            let (ys, dec) = pieces(f, a, domain, ComplexPart::Re);
            (ys, if x.inf() < 0.0 { Decoration::Trv } else { dec })
        })
    }
}

/// The maximum number of terms of [`lower_series`].
const MAX_TERMS: u32 = 256;

/// Returns enclosures of f(a, z) and |f(a, z)|, and whether they are tight, or [`None`]
/// if the box is too wide. a and z must satisfy the conditions of [`gamma_inc`].
fn by_models(
    f: QuaternaryComplexOp,
    a: Complex,
    z: Complex,
) -> Option<((Complex, Interval), bool)> {
    use QuaternaryComplexOp::*;
    let [a_model, z_model] = TaylorModel::variables([a, z]);
    let (s, s_model) = (Complex::ONE - a, -a_model + 1.0);
    let z0 = z.mid();
    let z0_model = TaylorModel::from(Disk::from(z0));
    // ∂γ(a, z)/∂z = -∂Γ(a, z)/∂z = zᵃ⁻¹ e⁻ᶻ (DLMF 8.8.13), whose logarithmic derivative is
    // (a - 1 - z) / z.
    let error = linearization_error(
        (a - Complex::ONE - z).abs() / z.abs(),
        i(Disk::from(z).rad()),
    )?;
    // Γ(a) = p eᵍ / q.
    let (p, q, g) = reflected_gamma_factors(s_model)?;
    let ln_power = a_model * Disk::from(z0).ln()?;
    // c z₀ᵃ, where c is 1/Γ(a) if f is P or Q, and 1 otherwise.
    let power = if is_regularized(f) {
        Scaled::exp(ln_power - g)? * q * p.recip()?
    } else {
        Scaled::exp(ln_power)?
    };
    // c z₀ᵃ e^(-z₀).
    let product = power * Scaled::exp(-z0_model)?;
    let is_lower = matches!(f, GammaIncLower | GammaIncLowerRegularized);

    // Returns the model of f(a, z₀) and its term that depends on z₀.
    let value = |by_lower_series: bool| {
        // c γ(a, z₀) if `is_w_lower` is `true`, and c Γ(a, z₀) otherwise, is w.
        let (is_w_lower, w) = if by_lower_series {
            (true, product * lower_series(a_model, z0_model, a)?)
        } else if !is_suitable_for_series(s, z0) {
            (false, power * expansion(ExpIntegralE, s_model, z0_model)?)
        } else if nearby_pole(s).is_some() {
            (false, power * series(s_model, z0_model, s)?)
        } else {
            // γ(a, z) = zᵃ ∑ₖ (-z)ᵏ / (k! (a + k)) for k = 0, 1, … (DLMF 8.7.1).
            let target = target_error(s_model, z0_model);
            (true, -power * regular_part(s_model, z0_model, s, target)?)
        };
        if is_w_lower == is_lower {
            return Some((w, w));
        }
        let total = if is_regularized(f) {
            TaylorModel::from(1.0).into()
        } else {
            Scaled::exp(g)? * p * q.recip()?
        };
        Some((total - w, -w))
    };
    // The terms of `lower_series` decrease if |z₀| ≤ |a + k| for k = 1, 2, …. Otherwise,
    // they can be much larger than the sum.
    let min = if a.re.inf() > 0.0 {
        a.abs().inf().max(1.0)
    } else {
        a.im.mig()
    };
    let is_lower_first = z0.abs().sup() <= min;
    let first = value(is_lower_first);
    let (v, term) = first.filter(|(v, _)| v.model.is_tight()).or_else(|| {
        let error = |v: &Scaled<2>| v.model.c.rad() / v.model.c.mag();
        [first, value(!is_lower_first)]
            .into_iter()
            .flatten()
            .min_by(|(v, _), (w, _)| error(v).total_cmp(&error(w)))
    })?;

    let mut change = product * Disk::from(z0).recip()? * (z_model - z0_model + error);
    if !is_lower {
        change = -change;
    }
    let v = v + change;
    let (mut v_range, abs) = v.eval([a, z]);
    if is_regularized(f) || a.im == I_ZERO {
        // f(a, z₀) - `term` is real, and Im(`term`) can be much smaller than the rounding errors
        // of Re(f(a, z₀)).
        v_range.im = v_range.im.intersection((term + change).eval([a, z]).0.im);
    }
    Some(((v_range, abs), v.model.is_tight()))
}

/// Returns enclosures of f(a, z) and |f(a, z)|. f(a, z) must be defined at some point
/// in the box. z must not intersect both sides of the branch cut. If it intersects the cut,
/// the values on the cut are the limits from the side of z, or from above if z is on the cut.
fn gamma_inc(f: QuaternaryComplexOp, a: Complex, z: Complex) -> (Complex, Interval) {
    type Key = (QuaternaryComplexOp, [Complex; 2]);
    thread_local! {
        static CACHE: Cache<Key, (Complex, Interval)> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (f, [a, z]), || gamma_inc_impl(f, a, z))
}

fn gamma_inc_impl(f: QuaternaryComplexOp, a: Complex, z: Complex) -> (Complex, Interval) {
    if z.im.inf() < 0.0 && z.im.sup() <= 0.0 {
        // f(conj(a), conj(z)) = conj(f(a, z)).
        let (w, abs) = gamma_inc(f, a.conj(), z.conj());
        return (w.conj(), abs);
    }
    if is_gamma_pole(a) {
        // 1/Γ(a) = 0.
        match f {
            QuaternaryComplexOp::GammaIncLowerRegularized => return (Complex::ONE, I_ONE),
            QuaternaryComplexOp::GammaIncRegularized => return (Complex::ZERO, I_ZERO),
            _ => (),
        }
    }
    let is_value_real = z.re.inf() >= 0.0 || is_single_valued(f, a);
    if a.im == I_ZERO && z.im == I_ZERO && is_value_real {
        let re = real_gamma_inc(f, a.re, z.re);
        return (Complex::new(re, I_ZERO), re.abs());
    }

    // |z|², which appears in the calculation, must not overflow.
    let w = if a.abs().sup() > exp_integral::MAX_ABS_S || z.abs().sup() > 1e100 {
        None
    } else {
        by_models(f, a, z)
    };
    let ((w, abs), is_tight) = w.unwrap_or(((Complex::ENTIRE, Interval::ENTIRE), false));
    let (w, abs) = if is_tight {
        (w, abs)
    } else {
        intersection((w, abs), on_wide_box(f, a, z))
    };
    (w, abs.intersection(w.abs()))
}

/// Returns `true` if f is P or Q.
fn is_regularized(f: QuaternaryComplexOp) -> bool {
    use QuaternaryComplexOp::*;
    matches!(f, GammaIncLowerRegularized | GammaIncRegularized)
}

/// Returns `true` if a is a constant for which f(a, z) has no branch cut in z.
fn is_single_valued(f: QuaternaryComplexOp, a: Complex) -> bool {
    a.is_real_integer() && (is_regularized(f) || a.re.inf() > 0.0)
}

/// Returns an enclosure of c log(z) - z, whose real part is the exact range if c is real.
fn ln_power_exp(c: Complex, z: Complex) -> Complex {
    let ln_z = z.ln();
    // For fixed σ = Re(c) and y = Im(z), the real part σ log|z| - x is stationary at the zeros
    // of x² - σ x + y². It is monotone in |y| and linear in σ.
    let y = z.im.abs();
    let mut re = Interval::EMPTY;
    for sigma in [infimum(c.re), supremum(c.re)] {
        for y in [infimum(y), supremum(y)] {
            let root = (sigma.sqr() - i(4.0) * y.sqr()).sqrt();
            let mut add = |x: Interval| {
                if x.is_empty() {
                    return;
                }
                let ln_abs = if x == I_ZERO && y == I_ZERO {
                    interval!(f64::NEG_INFINITY, f64::MIN).unwrap()
                } else {
                    ln_hypot(x, y)
                };
                re = re.convex_hull(sigma * ln_abs - x);
            };
            add(z.re.intersection((sigma - root) * I_ONE_HALF));
            add(z.re.intersection((sigma + root) * I_ONE_HALF));
            for x in [z.re.inf(), z.re.sup()] {
                if x.is_finite() {
                    add(i(x));
                }
            }
        }
    }
    // -x dominates σ log|z| as x → ±∞.
    if z.re.inf() == f64::NEG_INFINITY {
        re = re.convex_hull(interval!(f64::MAX, f64::INFINITY).unwrap());
    }
    if z.re.sup() == f64::INFINITY {
        re = re.convex_hull(interval!(f64::NEG_INFINITY, f64::MIN).unwrap());
    }
    Complex::new(re - c.im * ln_z.im, c.im * ln_z.re + c.re * ln_z.im - z.im)
}

/// Returns enclosures of f(a, z) and |f(a, z)|, which are tighter than those given by
/// [`by_models`] if the box is wide. They are unbounded if no bound is found.
fn on_wide_box(f: QuaternaryComplexOp, a: Complex, z: Complex) -> (Complex, Interval) {
    use QuaternaryComplexOp::*;
    let one = (Complex::ONE, I_ONE);
    let upper = upper_on_wide_box(a, z, is_regularized(f));
    match f {
        GammaInc if is_gamma_pole(a) => upper,
        GammaInc | GammaIncLower => {
            let gamma = gamma(a);
            let lower = lower_on_wide_box(a, z, false);
            if f == GammaIncLower {
                return intersection(lower, add(gamma, neg(upper)));
            }
            let w = intersection(upper, add(gamma, neg(lower)));
            // Γ(a, z) = Γ(a) (1 - P(a, z)).
            let lower = lower_on_wide_box(a, z, true);
            if lower.1.sup() >= 1.0 {
                return w;
            }
            intersection(w, mul(gamma, add(one, neg(lower))))
        }
        GammaIncLowerRegularized | GammaIncRegularized => {
            let lower = lower_on_wide_box(a, z, true);
            if f == GammaIncRegularized {
                intersection(upper, add(one, neg(lower)))
            } else {
                intersection(lower, add(one, neg(upper)))
            }
        }
        _ => unreachable!(),
    }
}

/// Returns enclosures of γ(a, z), or P(a, z) if `is_regularized` is `true`, and its absolute value,
/// which are narrow if |a| is much larger than |z|. They are unbounded if no bound is found.
fn lower_on_wide_box(a: Complex, z: Complex, is_regularized: bool) -> (Complex, Interval) {
    let mut abs = interval!(0.0, f64::INFINITY).unwrap();
    if !is_regularized && a.contains(0.0) {
        return (Complex::ENTIRE, abs);
    }
    let ln_z = z.ln();
    let arg_over_i = z.ln_over_i().im;
    // Let d be Γ(a + 1) for P(a, z), or a for γ(a, z), and let g be a function of z. If `ln_abs`
    // returns enclosures of Re(a) log|z| + log|g| for intervals of Re(a), `bound` returns
    // an enclosure of |zᵃ g / d|.
    let derivative = |a: Complex| {
        if is_regularized {
            ln_z - polygamma(0.0, a + Complex::ONE)
        } else {
            ln_z - a.recip_hull()
        }
    };
    let rest = |a: Complex| {
        if is_regularized {
            ln_gamma_over_power(1.0, 0.0, a, Complex::new(I_ZERO, arg_over_i))
        } else {
            a.im * ln_z.im + ln(a.abs())
        }
    };
    let bound = |ln_abs: &dyn Fn(Interval) -> Interval| {
        exp(re_by_mean_value(a, |a| ln_abs(a.re) - rest(a), derivative))
    };
    // By DLMF 8.7.1, γ(a, z) = (zᵃ e⁻ᶻ / a) (1 + δ), where |δ| ≤ r + r² + ⋯ if |z| / |a + k| ≤ r
    // for k = 1, 2, ….
    let min = infimum((a.re + I_ONE).max(a.im.abs()));
    if z.abs().sup() < min.inf() {
        let r = supremum(z.abs()) / min;
        let delta = r / (I_ONE - r) * const_interval!(-1.0, 1.0);
        let factor = (I_ONE + delta).intersection(abs);
        abs = bound(&|sigma| ln_power_exp(Complex::new(sigma, I_ZERO), z).re) * factor;
    }
    // γ(a, z) is zᵃ times the integral of uᵃ⁻¹ e^(-z u) for 0 ≤ u ≤ 1, whose absolute value is
    // at most max(1, e^(-Re(z))) / Re(a).
    if a.re.inf() > 0.0 {
        let ln_max = (-z.re).max(I_ZERO);
        let max = if is_regularized {
            bound(&|sigma| sigma * ln_z.re + ln_max) * hypot(I_ONE, a.im / a.re)
        } else {
            exp((a * ln_z).re + ln_max) / a.re
        };
        abs = abs.intersection(interval!(0.0, max.sup()).unwrap());
    }
    (Complex::square(abs), abs)
}

/// Returns the model of eᶻ z⁻ᵃ γ(a, z) = ∑ₖ zᵏ / (a (a + 1) ⋯ (a + k)) for k = 0, 1, …
/// (DLMF 8.7.1), or [`None`] if the terms do not decrease rapidly. `a_range` is the range of a,
/// which must not contain 0, -1, -2, ….
fn lower_series(a: TaylorModel<2>, z: TaylorModel<2>, a_range: Complex) -> Option<TaylorModel<2>> {
    let target = target_error(a, z * z.range().mag().max(f64::MIN_POSITIVE).recip());
    let r = i(z.range().mag());
    let mut term = a.recip()?;
    let mut sum = TaylorModel::from(0.0);
    let mut max = 0.0f64;
    for k in 1..=MAX_TERMS {
        sum = sum + term;
        max = max.max(term.range().mag());
        let k = f64::from(k);
        term = term * z * (a + k).recip()?;
        // The ratios of the successive terms are at most |z| / max(Re(a) + k + 1, |Im(a)|).
        let min = (a_range.re + i(k + 1.0)).max(a_range.im.abs());
        let ratio = r / min;
        if min.inf() > 0.0 && ratio.sup() <= 0.9 {
            let rest = term.range().abs() / (I_ONE - ratio);
            if rest.sup() <= target * max {
                return Some(sum + Disk::disk(rest));
            }
        }
    }
    None
}

/// Returns `part` of f(a, z) and its decoration in the form for [`TupperIntervalSet::map_n`].
fn pieces(
    f: QuaternaryComplexOp,
    a: Complex,
    z: Complex,
    part: ComplexPart,
) -> ([Interval; 3], Decoration) {
    use QuaternaryComplexOp::*;
    let is_undefined = [a.re, a.im, z.re, z.im].iter().any(|x| x.is_empty())
        || z == Complex::ZERO && a.re.sup() <= 0.0;
    if is_undefined {
        return ([Interval::EMPTY; 3], Decoration::Trv);
    }
    let dec = exp_integral::decoration(z, a.re.inf() > 0.0, is_single_valued(f, a));
    if z == Complex::ZERO {
        // γ(a, 0) = 0 for Re(a) > 0.
        let re = a.re.intersection(const_interval!(0.0, f64::INFINITY));
        let w = match f {
            GammaInc if a.im == I_ZERO => Complex::new(gamma_inc_upper(re, I_ZERO), I_ZERO),
            GammaInc => {
                let gamma = |[a]: [Complex; 1]| part_of(gamma(a), part);
                let (ys, _) = outside_poles([Complex::new(re, a.im)], gamma);
                return (ys, dec);
            }
            GammaIncRegularized => Complex::ONE,
            _ => Complex::ZERO,
        };
        return ([w.part(part), Interval::EMPTY, Interval::EMPTY], dec);
    }
    let value = |a: Complex, z: Complex| part_of(gamma_inc(f, a, z), part);
    let values = |z: Complex| match f {
        // The poles in a are those of Γ(a).
        GammaIncLower => outside_poles([a], |[a]| value(a, z)),
        _ => (
            [value(a, z), Interval::EMPTY, Interval::EMPTY],
            Decoration::Com,
        ),
    };
    let [z0, z1] = split(z, is_single_valued(f, a));
    if z1.is_empty() {
        let (ys, d) = values(z0);
        return (ys, dec.min(d));
    }
    let [(y0, d0), (y1, d1)] = [z0, z1].map(|z| {
        let (ys, d) = values(z);
        let y = ys.into_iter().fold(Interval::EMPTY, Interval::convex_hull);
        (y, d)
    });
    ([y0, y1, Interval::EMPTY], dec.min(d0).min(d1))
}

/// Returns an enclosure of f(a, x). x must be nonnegative unless [`is_single_valued`] holds.
fn real_gamma_inc(f: QuaternaryComplexOp, a: Interval, x: Interval) -> Interval {
    use QuaternaryComplexOp::*;
    let is_monotone = a.inf() >= 0.0;
    match f {
        GammaInc => gamma_inc_upper(a, x),
        GammaIncLower if is_monotone => gamma_inc_lower(a, x),
        GammaIncLowerRegularized if is_monotone => gamma_inc_lower_regularized(a, x),
        GammaIncRegularized if is_monotone => gamma_inc_regularized(a, x),
        GammaIncLower => rgamma_over(a).recip() - gamma_inc_upper(a, x),
        GammaIncLowerRegularized => I_ONE - rgamma_over(a) * gamma_inc_upper(a, x),
        GammaIncRegularized => rgamma_over(a) * gamma_inc_upper(a, x),
        _ => unreachable!(),
    }
}

/// Returns enclosures of c Γ(a, z) and |c Γ(a, z)| given by those of E₁₋ₐ(z), where c is 1/Γ(a)
/// if `is_regularized` is `true`, and 1 otherwise.
fn upper_on_wide_box(a: Complex, z: Complex, is_regularized: bool) -> (Complex, Interval) {
    let s = Complex::ONE - a;
    let w = mul(power(z, -a), exp_integral_e(s, z));
    // zᵃ can overflow where E₁₋ₐ(z) underflows, but their product is moderate.
    let ln_scaled = ln_scaled_abs_by_rays(s, z, z.ln().im);
    let bound = exp(ln_power_exp(Complex::new(a.re, I_ZERO), z).re + ln_scaled);
    let abs = interval!(0.0, bound.sup()).unwrap();
    let w = intersection(w, (Complex::square(abs), abs));
    let regularize = |w| {
        if is_regularized {
            mul(w, recip_gamma(a))
        } else {
            w
        }
    };
    let Some((p, factor, is_z_large)) = leading_factors(s, z) else {
        return regularize(w);
    };
    let leading = |t: Complex| {
        let t = t + factor.ln();
        (t.exp(), exp(t.re))
    };
    if is_z_large {
        // Γ(a, z) = z⁻ˢ e⁻ᶻ (1 - δ); see `leading_factors`.
        return regularize(intersection(w, leading(ln_power_exp(-s, z))));
    }
    // p = -a, and Γ(a, z) / Γ(a) = -zᵃ e⁻ᶻ (1 - δ) / Γ(a + 1).
    let t = ln_power_exp(a, z);
    if is_regularized {
        let v = mul(neg(leading(t)), recip_gamma(a + Complex::ONE));
        return intersection(regularize(w), v);
    }
    intersection(w, leading(t - p.ln()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{hull, number, rect, samples, set, Random};
    use itertools::{iproduct, Itertools};
    use std::array::from_fn;
    use Decoration::*;
    use QuaternaryComplexOp::*;

    const FS: [QuaternaryComplexOp; 4] = [
        GammaInc,
        GammaIncLower,
        GammaIncLowerRegularized,
        GammaIncRegularized,
    ];
    const INF: f64 = f64::INFINITY;

    /// Evaluates the real part, the imaginary part, and the absolute value of f(a, z).
    fn eval(f: QuaternaryComplexOp, a: Complex, z: Complex) -> [TupperIntervalSet; 3] {
        let [x, y, u, v] = [a.re, a.im, z.re, z.im].map(set);
        [ComplexPart::Re, ComplexPart::Im, ComplexPart::Abs]
            .map(|part| x.gamma_inc_part(&y, &u, &v, f, None, part))
    }

    #[test]
    fn gamma_inc_bounds() {
        for (f, a, z, [r_a, r_z], max_ratio) in [
            // `lower_series`.
            (GammaIncLower, [3.0, 4.0], [2.0, 1.0], [0.05, 0.05], 1.5),
            (GammaInc, [3.0, 4.0], [2.0, 1.0], [0.05, 0.05], 1.5),
            (GammaIncLower, [-20.5, 0.0], [-3.75, 0.0], [0.0, 0.25], 4.0),
            // `regular_part`.
            (
                GammaIncRegularized,
                [-1.5, 0.25],
                [0.25, 0.5],
                [0.05, 0.05],
                3.0,
            ),
            // `series`.
            (GammaInc, [-1.0, 0.0], [0.25, 0.5], [0.05, 0.05], 2.0),
            // `expansion`.
            (GammaIncLower, [1.0, 2.0], [3.0, 4.0], [0.05, 0.05], 1.5),
            (
                GammaIncLowerRegularized,
                [-3.5, 1.0],
                [-4.0, 3.0],
                [0.05, 0.05],
                2.0,
            ),
            // `on_wide_box`.
            (GammaIncLower, [3.0, 1.0], [-1.0, 1.5], [0.5, 1.0], 8.0),
            (
                GammaIncLower,
                [-0.5, 0.0],
                [0.375, 0.375],
                [0.25, 0.25],
                8.0,
            ),
            (GammaInc, [0.5, 0.0], [0.0, 0.0], [0.25, 0.25], 12.0),
            // `lower_on_wide_box`.
            (
                GammaIncLowerRegularized,
                [12.0, 0.0],
                [2.0, 1.0],
                [2.0, 1.0],
                120.0,
            ),
            (
                GammaIncRegularized,
                [6.0, 0.0],
                [2.0, 1.0],
                [2.0, 1.0],
                50.0,
            ),
            (GammaInc, [6.0, 0.0], [2.0, 1.0], [2.0, 1.0], 20.0),
            // `upper_on_wide_box`.
            (GammaInc, [1.0, 1.0], [8.0, 3.0], [0.5, 2.0], 2.0),
            (GammaInc, [1.0, 1.0], [-3.0, 3.0], [0.5, 2.0], 35.0),
            (
                GammaIncRegularized,
                [-20.0, 1.0],
                [1.0, 1.0],
                [1.0, 0.5],
                20.0,
            ),
        ] {
            let bounds = |a: Complex, z: Complex| eval(f, a, z).map(|x| hull(&x));
            let ys = bounds(rect(a, [r_a; 2]), rect(z, [r_z; 2]));
            let ranges = samples(a, r_a)
                .into_iter()
                .cartesian_product(samples(z, r_z))
                .filter(|(_, z)| *z != Complex::ZERO)
                .map(|(a, z)| bounds(a, z).map(|x| i(x.mid())))
                .reduce(|x, y| from_fn(|k| x[k].convex_hull(y[k])))
                .unwrap();
            for (y, range) in ys.into_iter().zip(ranges) {
                assert!(range.subset(y), "{f:?}, {a:?}, {z:?}: {y:?}, {range:?}");
                let ratio = y.wid() / range.wid();
                assert!(ratio < max_ratio, "{f:?}, {a:?}, {z:?}: {ratio}");
            }
        }
        // Unbounded boxes.
        let large = const_interval!(30.0, INF);
        let z = rect([2.0, 1.0], [1.0; 2]);
        let n = Complex::new(large, I_ZERO);
        let abs = |f, a, z| hull(&eval(f, a, z)[2]);
        assert!(abs(GammaIncLowerRegularized, n, z).sup() < 1e-12);
        assert!((abs(GammaIncRegularized, n, z) - I_ONE).mag() < 1e-12);
        assert!(abs(GammaInc, n, z).inf() > 1e30);
        let t = Complex::new(I_ZERO, large);
        assert!(abs(GammaInc, t, number(0.0, 2.0)).sup() < 1e-12);
        assert!(abs(GammaIncRegularized, t, number(2.0, 0.0)).inf() > 1e18);
        // |zᵃ / Γ(a + 1)| decreases slowly as Im(a) → ∞, and increases rapidly as Im(a) → -∞.
        let (t, z) = (Complex::new(I_ONE_HALF, large), number(0.0, 2.0));
        assert!(abs(GammaIncLowerRegularized, t, z).sup() < 0.025);
        assert!(abs(GammaIncLowerRegularized, t.conj(), z).inf() > 1e38);
        assert!(abs(GammaIncLower, t.conj(), z).inf() > 1e18);
        let t = Complex::new(i(-2.0), large);
        assert!(abs(GammaIncLowerRegularized, t, number(1.0, 1.0)).inf() > 1e10);
        assert!(abs(GammaIncLower, t, z).sup() < 1e-20);
    }

    #[test]
    fn gamma_inc_branches() {
        let unit = const_interval!(-1.0, 1.0);
        let left = const_interval!(-2.0, -1.0);
        // Returns the number of the pieces of Re(f(a, z)) and the decoration.
        let count = |f: QuaternaryComplexOp, a: f64, z: Complex| {
            let (ys, dec) = pieces(f, number(a, 0.0), z, ComplexPart::Re);
            (ys.iter().filter(|y| !y.is_empty()).count(), dec)
        };
        let z = Complex::new(left, unit);
        for f in FS {
            // z intersects the branch cut.
            assert_eq!(count(f, 0.5, z), (2, Def));
            assert_eq!(count(f, 2.0, z), (1, Com));
            // The pieces contain the values below, on, and above the branch cut.
            for (a, y1) in iproduct!([-1.5, 0.5, 2.0], [0.0, 0.05]) {
                let a = number(a, 0.0);
                let z = Complex::new(const_interval!(-1.05, -1.0), interval!(-0.05, y1).unwrap());
                let ys = eval(f, a, z);
                for (x, y) in iproduct!([-1.05, -1.0], [-0.05, -0.02, 0.0, y1]) {
                    for (ys, v) in ys.iter().zip(eval(f, a, number(x, y))) {
                        let v = i(hull(&v).mid());
                        assert!(
                            ys.iter().any(|y| v.subset(y.x)),
                            "{f:?}, {a:?}, {x}, {y}: {ys:?}"
                        );
                    }
                }
            }
        }
        assert_eq!(count(GammaInc, -2.0, z), (2, Def));
        assert_eq!(count(GammaIncLower, -2.0, z), (0, Trv));
        assert_eq!(count(GammaIncLowerRegularized, -2.0, z), (1, Com));
        // z = 0.
        for (f, value) in FS.into_iter().zip([1.0, 0.0, 0.0, 1.0]) {
            assert_eq!(hull(&eval(f, number(2.0, 0.0), Complex::ZERO)[0]), i(value));
            assert_eq!(count(f, 2.0, Complex::ZERO), (1, Com));
            assert_eq!(count(f, -2.0, Complex::ZERO), (0, Trv));
            assert_eq!(count(f, -1.5, rect([0.0; 2], [1.0; 2])).1, Trv);
            let n = Complex::new(const_interval!(0.0, 1.0), I_ZERO);
            assert_eq!(
                pieces(f, n, rect([0.0; 2], [1.0; 2]), ComplexPart::Re).1,
                Trv
            );
        }
        // γ(a, z) tends to ∞ and -∞ on both sides of a = -1.
        let a = Complex::new(const_interval!(-1.25, -0.75), I_ZERO);
        let (ys, dec) = pieces(GammaIncLower, a, number(1.0, 1.0), ComplexPart::Re);
        assert!(
            ys[0].disjoint(ys[1]) && !ys[1].is_empty() && dec == Trv,
            "{ys:?}"
        );
        // |Im(Q(a, z))| is much smaller than |Q(a, z)|.
        let [_, y, _] = eval(GammaIncRegularized, number(30.0, 0.0), number(2.0, 1.0));
        assert!(
            (hull(&y) - i(-6.128809188998565e-24)).mag() < 1e-35,
            "{y:?}"
        );
    }

    #[test]
    fn gamma_inc_extreme_arguments() {
        let xs = [-f64::MAX, -1e-310, 0.0, 1.0, f64::MAX].map(i);
        let wide = [
            const_interval!(f64::NEG_INFINITY, -1.0),
            const_interval!(f64::MAX, f64::INFINITY),
            Interval::ENTIRE,
        ];
        let xs = xs.into_iter().chain(wide).collect::<Vec<_>>();
        for (f, &x, &y, &u, &v) in iproduct!(FS, &xs, &xs, &xs, &xs) {
            eval(f, Complex::new(x, y), Complex::new(u, v));
        }
    }

    #[test]
    fn gamma_inc_random_arguments() {
        let mut random = Random::new();
        for (_, f) in iproduct!(0..1000, FS) {
            let [r_a, r_z] = [(); 2].map(|_| 10.0f64.powf(random.number(-0.5, 1.5)));
            let a = random.rect(0.0, r_a);
            let z = random.rect(0.0, r_z);
            let mut z_ext = z;
            match random.number(0.0, 8.0) as u32 {
                0 => z_ext.re = z.re.convex_hull(const_interval!(-INF, -f64::MAX)),
                1 => z_ext.re = z.re.convex_hull(const_interval!(f64::MAX, INF)),
                _ => (),
            }
            let ys = eval(f, a, z_ext).map(|y| hull(&y));
            let exponent = ln_power_exp(a, z_ext).re;
            for _ in 0..4 {
                let [a, z] = [a, z].map(|x| random.point(x));
                let vs = eval(f, a, z).map(|v| hull(&v));
                for (v, y) in vs.iter().zip(ys) {
                    let is_consistent = v.is_empty() || !v.disjoint(y);
                    assert!(is_consistent, "{f:?}, {a:?}, {z:?}: {v:?}, {y:?}");
                }
                let t = ln_power_exp(a, z).re;
                let is_consistent = z == Complex::ZERO || !t.disjoint(exponent);
                assert!(is_consistent, "{a:?}, {z:?}: {t:?}, {exponent:?}");
                // The bounds by `on_wide_box` contain the values.
                let v = by_models(f, a, z).filter(|_| z.im.inf() >= 0.0 && !is_gamma_pole(a));
                if let Some(((v, abs), _)) = v {
                    let (w, w_abs) = on_wide_box(f, a, z);
                    for (v, w) in [(v.re, w.re), (v.im, w.im), (abs, w_abs)] {
                        assert!(!v.disjoint(w), "{f:?}, {a:?}, {z:?}: {v:?}, {w:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn gamma_inc_real() {
        let f = |f: QuaternaryComplexOp, a: Interval, x: Interval| {
            let (ys, dec) = {
                let y = set(a).gamma_inc_real(&set(x), f);
                (y.iter().map(|y| y.x).collect::<Vec<_>>(), y.decoration())
            };
            (ys, dec)
        };
        let unit = const_interval!(0.0, 1.0);
        // The functions are undefined for x < 0.
        let x = const_interval!(-1.0, 0.0);
        for (g, value) in FS.into_iter().zip([1.772453850905516, 0.0, 0.0, 1.0]) {
            let (ys, dec) = f(g, i(0.5), x);
            assert!(ys.len() == 1 && ys[0].contains(value) && ys[0].wid() < 1e-15);
            assert_eq!(dec, Trv);
            assert!(f(g, i(2.0), i(-1.0)).0.is_empty());
        }
        for (g, a, x, [min, max], dec) in [
            // The functions tend to ±∞ as x → 0⁺ for a < 0.
            (GammaInc, i(-1.0), unit, [0.14849550677592205, INF], Trv),
            (
                GammaIncLower,
                i(-0.5),
                unit,
                [-INF, -3.7230554135925926],
                Trv,
            ),
            (
                GammaIncLowerRegularized,
                i(-1.5),
                unit,
                [-INF, 0.9464776673048635],
                Trv,
            ),
            (
                GammaIncRegularized,
                i(-0.5),
                unit,
                [-INF, -0.050254541660012225],
                Trv,
            ),
            // 1/Γ(a) = 0.
            (GammaIncLowerRegularized, i(-1.0), i(2.0), [1.0; 2], Com),
            (GammaIncRegularized, i(-1.0), i(2.0), [0.0; 2], Com),
        ] {
            let (ys, d) = f(g, a, x);
            let y = ys.into_iter().exactly_one().unwrap();
            assert!(y.inf() <= min && max <= y.sup(), "{g:?}: {y:?}");
            assert!(
                y.inf() >= min - 1e-14 && y.sup() <= max + 1e-14,
                "{g:?}: {y:?}"
            );
            assert_eq!(d, dec, "{g:?}");
        }
        // a is an interval that contains a pole of Γ.
        let a = const_interval!(-1.0009765625, -0.9990234375);
        for (g, value) in [(GammaIncLowerRegularized, 1.0), (GammaIncRegularized, 0.0)] {
            let (ys, dec) = f(g, a, I_ONE);
            assert!(ys[0].contains(value) && ys[0].wid() < 4e-4, "{g:?}: {ys:?}");
            assert_eq!(dec, Com);
        }
        let (ys, dec) = f(GammaIncLower, a, I_ONE);
        assert!(
            ys.len() == 2 && ys.iter().all(|y| y.mig() > 1000.0),
            "{ys:?}"
        );
        assert_eq!(dec, Trv);
    }

    #[test]
    fn gamma_inc_values() {
        for (f, a, z, re, im) in [
            // `lower_series`.
            (
                GammaIncLower,
                [2.5, 1.0],
                [0.25, -0.5],
                -0.20293281895033638,
                0.05024261276485933,
            ),
            (
                GammaInc,
                [12.0, -5.0],
                [9.0, 4.0],
                109918618.2763659,
                21274131.233363334,
            ),
            (
                GammaIncRegularized,
                [-0.25, 3.0],
                [-1.0, 1.5],
                0.8539588991857365,
                0.07149860447034372,
            ),
            // The same, where the expansion of the exponential integral fails.
            (
                GammaIncRegularized,
                [-15.0, 45.5],
                [-54.5, 31.5],
                1.601995483109538,
                0.2276061936250273,
            ),
            // The same, where it is inaccurate.
            (
                GammaIncLower,
                [2.0, 20.0],
                [-20.0, 5.0],
                -2.916332684938343e-16,
                -4.513814765274337e-16,
            ),
            // `regular_part`.
            (
                GammaIncLowerRegularized,
                [-1.5, 0.25],
                [0.25, 0.5],
                1.342375597387586,
                0.15703496411820275,
            ),
            // `series`.
            (
                GammaIncLower,
                [-2.0625, 0.03125],
                [-0.25, 0.125],
                -14.65547844968916,
                -6.932126416921265,
            ),
            (
                GammaInc,
                [-2.0, 0.0],
                [0.25, 0.5],
                -0.9627136777918167,
                -0.15550512287121182,
            ),
            // `expansion`.
            (
                GammaIncLower,
                [1.5, -2.0],
                [-4.0, 3.0],
                -1131.2549726271186,
                -12819.598289980548,
            ),
            (
                GammaIncLowerRegularized,
                [-7.5, 0.5],
                [6.0, -5.0],
                1.0000002082018573,
                4.736058326936059e-07,
            ),
            (
                GammaIncRegularized,
                [-7.5, 0.5],
                [6.0, -5.0],
                -2.0820185727392978e-07,
                -4.736058326936059e-07,
            ),
        ] {
            let ys = eval(f, number(a[0], a[1]), number(z[0], z[1]));
            let abs = f64::hypot(re, im);
            for (y, expected) in ys.iter().zip([re, im, abs]) {
                let y = hull(y);
                let error = (y - i(expected)).mag();
                assert!(error < 5e-13 * abs, "{f:?}, {a:?}, {z:?}: {y:?}");
            }
        }
    }
}
