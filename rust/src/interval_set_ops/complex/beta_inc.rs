//! The incomplete beta functions B_z(a, b) and I_z(a, b) for complex z, a, and b.
//!
//! They are evaluated by the expansions in [`expansions`]. For wide boxes, the results are
//! intersected with those of [`on_wide_box`]. Where the functions are real, [`real_beta_inc`]
//! is used instead if it is applicable.

mod expansions;

use crate::{
    arb_interval_set_ops::{
        beta_inc as arb_beta_inc, beta_inc_domain, beta_inc_regularized,
        beta_inc_regularized_domain, cached, exp, is_beta_inc_monotone, ln, Cache,
    },
    ast::{ComplexPart, SenaryComplexOp},
    interval_set::{Site, TupperIntervalSet},
    interval_set_ops::{
        complex::{
            arithmetic::{
                add, infimum, intersection, mul, neg, part_of, power, re_by_mean_value,
                split_interval, supremum, Complex,
            },
            beta_inc::expansions::{
                by_models, deflated_constant, nearby_pole, pole_coefficient, recip_beta,
                regular_part,
            },
            exp_integral::{self, decoration},
            gamma::{beta, gamma, is_gamma_pole, outside_poles, recip_gamma},
            polygamma::{ln_gamma, polygamma},
            polylog::is_nearly_point,
            I_ONE_HALF,
        },
        hypot, i, I_ONE, I_ZERO,
    },
    Ternary,
};
use inari::{const_interval, interval, Decoration, Interval};
use std::cell::RefCell;

impl TupperIntervalSet {
    /// Evaluates Bₓ(a, b) for real x, a, and b, where x is `self`. It is undefined for x < 0
    /// unless a is an integer, and for x > 1 unless b is a positive integer.
    pub fn beta_inc(&self, a: &Self, b: &Self) -> Self {
        self.beta_inc_real(a, b, SenaryComplexOp::BetaInc)
    }

    /// Evaluates `part` of f_z(a, b), where (Re(z), Im(z), Re(a), Im(a), Re(b), Im(b)) is
    /// `self` followed by `xs`, and f is one of the incomplete beta functions.
    ///
    /// For fixed a and b, the branch cuts in z are (-∞, 0), on which f_z(a, b) is continuous
    /// from above, and (1, ∞), on which it is continuous from below, unless [`has_cuts`] excludes
    /// them.
    pub fn beta_inc_part(
        &self,
        xs: [&Self; 5],
        f: SenaryComplexOp,
        site: Option<Site>,
        part: ComplexPart,
    ) -> Self {
        let [y, a_re, a_im, b_re, b_im] = xs;
        Self::map_n([self, y, a_re, a_im, b_re, b_im], site, |xs| {
            let [x, y, a_re, a_im, b_re, b_im] = xs;
            let [z, a, b] = [(x, y), (a_re, a_im), (b_re, b_im)].map(|(x, y)| Complex::new(x, y));
            pieces(f, a, b, z, part)
        })
    }

    /// Evaluates Iₓ(a, b) for real x, a, and b, where x is `self`. It is undefined for x < 0
    /// unless a is an integer or b is a nonpositive integer, and for x > 1 unless b is
    /// an integer or a is a nonpositive integer.
    pub fn beta_inc_regularized(&self, a: &Self, b: &Self) -> Self {
        self.beta_inc_real(a, b, SenaryComplexOp::BetaIncRegularized)
    }

    fn beta_inc_real(&self, a: &Self, b: &Self, f: SenaryComplexOp) -> Self {
        Self::map_n([self, a, b], None, |[x, a, b]| {
            let is_regularized = f == SenaryComplexOp::BetaIncRegularized;
            let [a_complex, b_complex] = [a, b].map(|x| Complex::new(x, I_ZERO));
            if [a_complex, b_complex].into_iter().all(is_nearly_point) {
                let (y, domain) = if is_regularized {
                    (
                        beta_inc_regularized(x, a, b),
                        beta_inc_regularized_domain(x, a, b),
                    )
                } else {
                    (arb_beta_inc(x, a, b), beta_inc_domain(x, a, b))
                };
                let dec = match domain {
                    Ternary::True => Decoration::Dac,
                    _ => Decoration::Trv,
                };
                return ([y, Interval::EMPTY, Interval::EMPTY], dec);
            }

            let domain = |[below_0, above_1]: [bool; 2]| {
                let inf = if below_0 { f64::NEG_INFINITY } else { 0.0 };
                let sup = if above_1 { f64::INFINITY } else { 1.0 };
                interval!(inf, sup).unwrap()
            };
            let z = Complex::new(x.intersection(domain(can_lack_cuts(f, a, b))), I_ZERO);
            let (ys, dec) = pieces(f, a_complex, b_complex, z, ComplexPart::Re);
            let has_no_cuts = has_cuts(f, a_complex, b_complex).map(|x| !x);
            let is_certain = x.subset(domain(has_no_cuts));
            (ys, if is_certain { dec } else { Decoration::Trv })
        })
    }
}

/// A side of the real axis.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    Lower,
    Upper,
}

/// Returns an enclosure of |(1 - z u)ˢ| for 0 ≤ u ≤ 1.
fn abs_power_on_segment(z: Complex, s: Complex) -> Interval {
    let t = Complex::ONE.convex_hull(Complex::ONE - z);
    let mut abs = t.abs();
    if z.re.inf() > 0.0 && z.im != I_ZERO {
        // The distance between 0 and the line through 1 and 1 - z is |Im(z)| / |z|.
        let min = (I_ONE + (z.re / z.im).sqr()).sqrt().recip();
        abs = abs.intersection(interval!(min.inf(), f64::INFINITY).unwrap());
    }
    let arg = I_ZERO.convex_hull((Complex::ONE - z).conj().ln().im);
    exp(s.re * ln(abs) + s.im * arg)
}

/// Returns enclosures of f_z(a, b) and |f_z(a, b)|. s must be the range of a + b.
/// f_z(a, b) must be defined at some point in the box. z must be in the closed upper half-plane.
/// The values on the branch cuts are the limits from above.
fn beta_inc(
    f: SenaryComplexOp,
    a: Complex,
    b: Complex,
    s: Complex,
    z: Complex,
) -> (Complex, Interval) {
    type Key = (SenaryComplexOp, [Complex; 4]);
    thread_local! {
        static CACHE: Cache<Key, (Complex, Interval)> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (f, [a, b, s, z]), || beta_inc_impl(f, a, b, s, z))
}

fn beta_inc_impl(
    f: SenaryComplexOp,
    a: Complex,
    b: Complex,
    s: Complex,
    z: Complex,
) -> (Complex, Interval) {
    let is_regularized = f == SenaryComplexOp::BetaIncRegularized;
    if is_regularized && is_gamma_pole(a) {
        return (Complex::ONE, I_ONE);
    }
    if is_regularized && is_gamma_pole(b) {
        return (Complex::ZERO, I_ZERO);
    }
    let [cut0, cut1] = has_cuts(f, a, b);
    let is_real = [a.im, b.im, z.im] == [I_ZERO; 3]
        && (z.re.inf() >= 0.0 || !cut0)
        && (z.re.sup() <= 1.0 || !cut1);
    if is_real {
        if let Some(y) = real_beta_inc(f, a.re, b.re, z.re) {
            return (Complex::new(y, I_ZERO), y.abs());
        }
    }

    let is_moderate = [a, b]
        .iter()
        .all(|x| x.abs().sup() <= exp_integral::MAX_ABS_S);
    // |z|², which appears in the calculation, must not overflow.
    let w = if is_moderate && z.abs().sup() <= 1e100 {
        by_models(a, b, z, is_regularized)
    } else {
        None
    };
    let (w, is_tight) = w.unwrap_or(((Complex::ENTIRE, Interval::ENTIRE), false));
    let (mut w, abs) = if is_tight {
        w
    } else {
        intersection(w, on_wide_box(a, b, s, z, is_regularized, is_moderate))
    };
    if is_real {
        w.im = I_ZERO;
    }
    (w, abs.intersection(w.abs()))
}

/// Returns whether f_z(a, b) has no branch cuts (-∞, 0) and (1, ∞) in z, respectively, for some
/// a ∈ `a` and b ∈ `b`.
fn can_lack_cuts(f: SenaryComplexOp, a: Interval, b: Interval) -> [bool; 2] {
    let contains_pole = |a: Interval| a.sup().min(0.0).floor() >= a.inf();
    if f == SenaryComplexOp::BetaIncRegularized && (contains_pole(a) || contains_pole(b)) {
        return [true; 2];
    }
    // The interval contains a positive integer.
    [a, b].map(|a| a.sup().floor() >= a.inf().max(1.0))
}

/// Returns enclosures of conj(z) and |z| from those of (z, |z|).
fn conj((z, abs): (Complex, Interval)) -> (Complex, Interval) {
    (z.conj(), abs)
}

/// Returns enclosures of zˢ and |zˢ| for z in the closed lower half-plane. The values
/// on (-∞, 0) are the limits from below.
fn conj_power(z: Complex, s: Complex) -> (Complex, Interval) {
    conj(power(z.conj(), -s.conj()))
}

/// Returns enclosures of B(a, p) and its absolute value, or those of B(a, p) - cₙ 2⁻ⁿ / (p + n)
/// if `pole` is Some(n); see [`expansions`].
fn constant_term(
    a: Complex,
    p: Complex,
    pole: Option<f64>,
    is_moderate: bool,
) -> Option<(Complex, Interval)> {
    match pole {
        Some(n) if is_moderate => deflated_constant(a, p, n),
        Some(_) => None,
        None if is_gamma_pole(a) => None,
        None => Some(beta([a, p])),
    }
}

/// Returns an enclosure of ψ(p + q) - ψ(p + 1), which is narrow for large |p|.
fn digamma_difference(p: Complex, q: Complex) -> Complex {
    let difference = polygamma(0.0, p + q) - polygamma(0.0, p + Complex::ONE);
    // It is also q - 1 times the sum of 1 / ((p + 1 + k) (p + q + k)) for k = 0, 1, …
    // (DLMF 5.7.6). By the Cauchy–Schwarz inequality, the absolute value of the sum is at most
    // √(ψ'(x + 1) ψ'(x + Re(q))) for x ≤ Re(p) (DLMF 5.15.1).
    let x = i(p.re.inf());
    let [x1, x2] = [x + I_ONE, x + q.re].map(infimum);
    if x1.inf() <= 0.0 || x2.inf() <= 0.0 {
        return difference;
    }
    let trigamma = |x: Interval| polygamma(1.0, Complex::new(x, I_ZERO)).re;
    let bound = (trigamma(x1) * trigamma(x2)).sqrt();
    let sum = if p.im == I_ZERO && q.im == I_ZERO {
        Complex::new(interval!(0.0, bound.sup()).unwrap(), I_ZERO)
    } else {
        Complex::square(bound)
    };
    difference.intersection((q - Complex::ONE) * sum)
}

/// Returns whether f_z(a, b) has the branch cuts (-∞, 0) and (1, ∞) in z.
fn has_cuts(f: SenaryComplexOp, a: Complex, b: Complex) -> [bool; 2] {
    if f == SenaryComplexOp::BetaIncRegularized && (is_gamma_pole(a) || is_gamma_pole(b)) {
        return [false; 2];
    }
    [a, b].map(|x| !x.is_real_integer() || x.re.inf() <= 0.0)
}

/// Returns enclosures of B_z(p, q) and its absolute value, or those of
/// B_z(p, q) - cₙ 2⁻ⁿ / (p + n) if `pole` is Some(n); see [`expansions`]. Returns [`None`]
/// if no bound is found. z must satisfy the condition of [`fn@beta_inc`]. It can contain 0.
fn near_zero(
    p: Complex,
    q: Complex,
    z: Complex,
    pole: Option<f64>,
    is_moderate: bool,
) -> Option<(Complex, Interval)> {
    let by_series = || {
        let regular = regular_part(p, q, z, pole)?;
        let v = mul(power(z, -p), regular);
        let Some(n) = pole else {
            return Some(v);
        };
        // cₙ 2⁻ⁿ ((2 x)^ε - 1) / ε, where ε = p + n.
        let e = p + Complex::ONE * i(n);
        // log(2 x), where x = z / (2 - z).
        let ln_ratio = -(Complex::ONE - z * I_ONE_HALF).ln();
        let l = z.ln() + ln_ratio;
        let quotient = if e == Complex::ZERO {
            l
        } else {
            // |(eᵗ - 1) / t| ≤ max(1, |eᵗ|).
            let t = e * l;
            let bound = Complex::square(l.abs() * exp(t.re).max(I_ONE));
            e.recip()
                .map_or(bound, |r| bound.intersection((t.exp() - Complex::ONE) * r))
        };
        let c = pole_coefficient(p, q, n);
        let c = (c, c.abs());
        let w = add(v, mul(c, (quotient, quotient.abs())));
        let delta = supremum(e.abs());
        let m = i(n) + delta * const_interval!(-1.0, 1.0);
        if m.inf() < 0.5 {
            return Some(w);
        }
        // The quotient is also zᵖ times a number whose absolute value is at most
        // |z^(n-ε)| |l| max(1, |eᵗ|) ≤ r^(n±δ) e^(δ k) (|log(r)| + k), where r = |z|, δ = |ε|, and
        // k = π + |log(2 x / z)|. This is increasing in r since k > 1 / (n - δ).
        let k = Interval::PI + supremum(ln_ratio.abs());
        let ln_r = ln(supremum(z.abs()));
        let bound = exp(m * ln_r + delta * k) * (ln_r.abs() + k);
        let bound = interval!(0.0, bound.sup()).unwrap();
        let sum = add(regular, mul(c, (Complex::square(bound), bound)));
        Some(intersection(w, mul(power(z, -p), sum)))
    };
    let v = is_moderate.then(by_series).flatten();
    if pole.is_some() || p.re.inf() <= 0.0 {
        return v;
    }
    // B_z(p, q) is zᵖ times the integral of uᵖ⁻¹ (1 - z u)^(q-1) for 0 ≤ u ≤ 1.
    let max = abs_power_on_segment(z, q - Complex::ONE);
    let bound = interval!(0.0, (max / p.re).sup()).unwrap();
    let w = mul(power(z, -p), (Complex::square(bound), bound));
    Some(v.map_or(w, |v| intersection(v, w)))
}

/// Returns enclosures of B_z(p, q), or I_z(p, q) if `is_regularized` is `true`, and its absolute
/// value, which are narrow if |p| is large, and bounded for z in the interior of the unit disk
/// even if p is not. Returns [`None`] if no bound is found.
fn near_zero_for_large_p(
    p: Complex,
    q: Complex,
    z: Complex,
    is_regularized: bool,
) -> Option<(Complex, Interval)> {
    if p.re.inf() <= -1.0 || !is_regularized && p.contains(0.0) {
        return None;
    }
    // B_z(p, q) is zᵖ times the integral of uᵖ⁻¹ f(u) for 0 ≤ u ≤ 1, where f(u) = (1 - z u)^(q-1).
    // Integration by parts shows that it is (zᵖ / p) (f(1) - d₁) and that
    // d₁ = (f'(1) - d₂) / (p + 1), where dₖ is the integral of u^(p+k-1) f⁽ᵏ⁾(u). By analytic
    // continuation, these hold for Re(p) > -1. |dₖ| is at most max |f⁽ᵏ⁾(u)| / (Re(p) + k).
    let one = Complex::ONE;
    let r = q - one;
    let c1 = z * r;
    let c2 = c1 * z * (r - one);
    let last = |s: Complex| conj_power(one - z, s).1;
    let max = |s: Complex| supremum(abs_power_on_segment(z, s));
    let p1 = p + one;
    let d2 = supremum(c2.abs()) * max(r - one - one) / (p1.re + I_ONE);
    let d1 = (c1.abs() * last(r - one) + d2) / p1.abs();
    let d1 = d1.min(supremum(c1.abs()) * max(r - one) / p1.re);
    let mut factor = (last(r) - d1)
        .convex_hull(last(r) + d1)
        .intersection(const_interval!(0.0, f64::INFINITY));
    if factor.inf() == 0.0 && (p.im != I_ZERO || p.re.is_singleton()) {
        // |p| is so small that the bound below is rarely better than that by `near_zero`,
        // except for a real interval of p.
        return None;
    }
    if p.re.inf() > 0.0 {
        // f(1) - d₁ = p d₀.
        let bound = max(r) * hypot(I_ONE, p.im / p.re);
        factor = factor.intersection(interval!(0.0, bound.sup()).unwrap());
    }

    // zᵖ / (p B(p, q)) = zᵖ Γ(p + q) / (Γ(p + 1) Γ(q)).
    let ln_z = z.ln();
    let (ln_abs, recip) = if is_regularized {
        let ln_abs_gamma = |z: Complex| ln_gamma(z.re, z.im.abs()).re;
        let re = |p: Complex| {
            let ln_ratio = ln_abs_gamma(p + q) - ln_abs_gamma(p + one);
            // log Γ(p + q) - log Γ(p + 1) is the integral of ψ from p + 1 to p + q.
            let psi = polygamma(0.0, (p + q).convex_hull(p + one));
            (p * ln_z).re + ln_ratio.intersection((r * psi).re)
        };
        let derivative = |p: Complex| ln_z + digamma_difference(p, q);
        (re_by_mean_value(p, re, derivative), recip_gamma(q))
    } else {
        let re = |p: Complex| (p * ln_z).re - ln(p.abs());
        let derivative = |p: Complex| ln_z - p.recip_hull();
        (re_by_mean_value(p, re, derivative), (one, I_ONE))
    };
    let abs = exp(ln_abs) * factor;
    let is_positive = [p.im, q.im, z.im] == [I_ZERO; 3]
        && p.re.inf() > 0.0
        && (p + q).re.inf() > 0.0
        && z.re.inf() >= 0.0
        && z.re.sup() <= 1.0;
    let w = if is_positive {
        Complex::new(abs, I_ZERO)
    } else {
        Complex::square(abs)
    };
    Some(mul((w, abs), recip))
}

/// Returns enclosures of B_z(a, b), or I_z(a, b) if `is_regularized` is `true`,
/// and its absolute value, which are tighter than those given by [`by_models`] if the box is wide.
/// They are unbounded if no bound is found. The expansions are used only if `is_moderate` is
/// `true`, which means that |a| and |b| are not too large for them. The other arguments are those
/// of [`beta_inc`].
fn on_wide_box(
    a: Complex,
    b: Complex,
    s: Complex,
    z: Complex,
    is_regularized: bool,
    is_moderate: bool,
) -> (Complex, Interval) {
    let w = Complex::ONE - z;
    let d = Complex::ONE - a - b;
    let entire = (Complex::ENTIRE, Interval::ENTIRE);
    let recip = if is_regularized {
        let product = mul(mul(recip_gamma(a), recip_gamma(b)), gamma(s));
        let by_model = is_moderate.then(|| recip_beta([a, b])).flatten();
        by_model.map_or(product, |r| {
            intersection(product, r.eval([a, b, Complex::ONE]))
        })
    } else {
        (Complex::ONE, I_ONE)
    };

    let mut value = entire;
    let mut insert = |v| value = intersection(value, v);
    if let Some(v) = near_zero(a, b, z, None, is_moderate) {
        insert(mul(v, recip));
    }
    if let Some(v) = near_zero_for_large_p(a, b, z, is_regularized) {
        insert(v);
    }
    // B_z(a, b) = B(a, b) - B₁₋_z(b, a) (DLMF 8.17.4).
    let pole = nearby_pole(b);
    if let Some(v) = near_zero(b.conj(), a.conj(), w.conj(), pole, is_moderate) {
        let v = neg(mul(conj(v), recip));
        if is_regularized && pole.is_none() {
            insert(add((Complex::ONE, I_ONE), v));
        } else if let Some(c) = constant_term(a, b, pole, is_moderate) {
            insert(add(mul(c, recip), v));
        }
    }
    if let Some(v) = near_zero_for_large_p(b.conj(), a.conj(), w.conj(), is_regularized) {
        let c = if is_regularized {
            (Complex::ONE, I_ONE)
        } else {
            beta([a, b])
        };
        insert(add(c, neg(conj(v))));
    }
    // B_z(a, b) = e^(i π a) (B(a, d) - B_(1/(1-z))(d, a)) for Im(z) ≥ 0.
    if let Some(zeta) = w.recip() {
        let pole = nearby_pole(d);
        if let (Some(v), Some(c)) = (
            near_zero(d, a, zeta, pole, is_moderate),
            constant_term(a, d, pole, is_moderate),
        ) {
            let t = a * (Complex::I * Interval::PI);
            let phase = (t.exp(), exp(t.re));
            insert(mul(mul(add(c, neg(v)), phase), recip));
        }
    }
    // The mean value theorem for the integral of zᵃ⁻¹ (1 - z)ᵇ⁻¹.
    if is_moderate && z.re.is_common_interval() && z.im.is_common_interval() {
        let z0 = z.mid();
        if let Some((v, _)) = by_models(a, b, z0, is_regularized) {
            let slope = mul(power(z, Complex::ONE - a), conj_power(w, b - Complex::ONE));
            let slope = mul(slope, recip);
            let dz = z - z0;
            insert(add(v, mul(slope, (dz, dz.abs()))));
        }
    }
    value
}

/// Returns `part` of f_z(a, b) and its decoration in the form for [`TupperIntervalSet::map_n`].
fn pieces(
    f: SenaryComplexOp,
    a: Complex,
    b: Complex,
    z: Complex,
    part: ComplexPart,
) -> ([Interval; 3], Decoration) {
    let empty = ([Interval::EMPTY; 3], Decoration::Trv);
    if [a.re, a.im, b.re, b.im, z.re, z.im]
        .iter()
        .any(|x| x.is_empty())
    {
        return empty;
    }
    if z == Complex::ZERO && a.re.sup() <= 0.0 || z == Complex::ONE && b.re.sup() <= 0.0 {
        return empty;
    }
    let is_regularized = f == SenaryComplexOp::BetaIncRegularized;
    let is_defined_at_zero = a.re.inf() > 0.0;
    let is_defined_at_one = b.re.inf() > 0.0;
    let cuts = has_cuts(f, a, b);
    let dec = decoration(z, is_defined_at_zero, !cuts[0]).min(decoration(
        Complex::ONE - z,
        is_defined_at_one,
        !cuts[1],
    ));

    let values = |z: Complex, side: Side| {
        let value = |a: Complex, b: Complex, s: Complex| {
            let w = if z == Complex::ZERO {
                (Complex::ZERO, I_ZERO)
            } else if z == Complex::ONE {
                if is_regularized {
                    (Complex::ONE, I_ONE)
                } else {
                    beta([a, b])
                }
            } else if side == Side::Lower {
                // f_conj(z)(conj(a), conj(b)) = conj(f_z(a, b)).
                conj(beta_inc(f, a.conj(), b.conj(), s.conj(), z.conj()))
            } else {
                beta_inc(f, a, b, s, z)
            };
            part_of(w, part)
        };
        if is_regularized {
            // The poles are those of Γ(a + b).
            outside_poles([a + b], |[s]| value(a, b, s))
        } else {
            outside_poles([a], |[a]| value(a, b, a + b))
        }
    };
    let (first, second) = split(z, cuts, [!is_defined_at_zero, !is_defined_at_one]);
    let (ys, d) = values(first.0, first.1);
    let Some((z, side)) = second else {
        return (ys, dec.min(d));
    };
    let hull = |ys: [Interval; 3]| ys.into_iter().fold(Interval::EMPTY, Interval::convex_hull);
    let (zs, d1) = values(z, side);
    let dec = dec.min(d).min(d1);
    let [y0, y1] = [ys, zs].map(hull);
    let ys = if dec >= Decoration::Dac {
        [y0.convex_hull(y1), Interval::EMPTY]
    } else {
        [y0, y1]
    };
    ([ys[0], ys[1], Interval::EMPTY], dec)
}

/// Returns an enclosure of fₓ(a, b) for real x, a, and b, at which the function must be real,
/// or [`None`] unless a and b are constants or [`is_beta_inc_monotone`] returns `true`.
fn real_beta_inc(f: SenaryComplexOp, a: Interval, b: Interval, x: Interval) -> Option<Interval> {
    let is_regularized = f == SenaryComplexOp::BetaIncRegularized;
    let is_constant = [a, b]
        .into_iter()
        .all(|x| is_nearly_point(Complex::new(x, I_ZERO)));
    (is_constant || is_beta_inc_monotone(x, a, b, is_regularized)).then(|| {
        if is_regularized {
            beta_inc_regularized(x, a, b)
        } else {
            arb_beta_inc(x, a, b)
        }
    })
}

/// Divides z into one or two rectangles for each of which [`beta_inc`] can be used, and returns
/// them with the sides of the real axis they belong to. `has_cuts` is the result of [`has_cuts`].
/// If `is_singular` is `true` for 0 or 1, in this order, a segment of the real axis is divided
/// there, since the parts of the function can tend to ∞ with different signs on both sides of it.
/// For the same reason, a segment of the line Re(z) = 0 or Re(z) = 1 is divided at the real axis.
fn split(
    z: Complex,
    has_cuts: [bool; 2],
    is_singular: [bool; 2],
) -> ((Complex, Side), Option<(Complex, Side)>) {
    use Side::*;
    let Complex { re, im } = z;
    let on_axis = |domain: Interval| Complex::new(re.intersection(domain), I_ZERO);
    if im == I_ZERO {
        let side = |x: Interval| if x.sup() > 1.0 { Lower } else { Upper };
        let is_interior = |x: f64| re.inf() < x && x < re.sup();
        let point = if is_singular[0] && is_interior(0.0) {
            0.0
        } else if is_singular[1] && is_interior(1.0) {
            1.0
        } else if re.inf() < 0.0 && re.sup() > 1.0 {
            0.5
        } else {
            return ((z, side(re)), None);
        };
        let [x0, x1] = split_interval(re, point);
        let piece = |x| (Complex::new(x, im), side(x));
        return (piece(x0), Some(piece(x1)));
    }
    if im.inf() >= 0.0 {
        // The function is continuous from below on (1, ∞).
        let is_on_cut = has_cuts[1] && im.inf() == 0.0 && re.sup() > 1.0;
        let cut = is_on_cut.then(|| (on_axis(const_interval!(1.0, f64::INFINITY)), Lower));
        return ((z, Upper), cut);
    }
    if im.sup() <= 0.0 {
        let is_on_cut = has_cuts[0] && im.sup() == 0.0 && re.inf() < 0.0;
        let cut = is_on_cut.then(|| (on_axis(const_interval!(f64::NEG_INFINITY, 0.0)), Upper));
        return ((z, Lower), cut);
    }
    let [y0, y1] = split_interval(im, 0.0);
    let half = |y| Complex::new(re, y);
    ((half(y0), Lower), Some((half(y1), Upper)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{hull, number, rect, samples, set, Random};
    use itertools::{iproduct, Itertools};
    use std::array::from_fn;
    use Decoration::*;
    use SenaryComplexOp::{BetaInc, BetaIncRegularized};

    const FS: [SenaryComplexOp; 2] = [BetaInc, BetaIncRegularized];

    /// Evaluates the real part, the imaginary part, and the absolute value of f_z(a, b).
    fn eval(f: SenaryComplexOp, a: Complex, b: Complex, z: Complex) -> [TupperIntervalSet; 3] {
        let [x, y, a_re, a_im, b_re, b_im] = [z.re, z.im, a.re, a.im, b.re, b.im].map(set);
        [ComplexPart::Re, ComplexPart::Im, ComplexPart::Abs]
            .map(|part| x.beta_inc_part([&y, &a_re, &a_im, &b_re, &b_im], f, None, part))
    }

    #[test]
    fn beta_inc_bounds() {
        for (f, a, b, z, [r, r_z], max_ratio) in [
            // `by_models`.
            (
                BetaInc,
                [1.5, 1.0],
                [2.5, -1.0],
                [0.5, 0.25],
                [0.05, 0.05],
                1.6,
            ),
            (
                BetaInc,
                [2.0, -1.0],
                [-1.0, 0.0],
                [1.5, 0.5],
                [0.05, 0.05],
                1.8,
            ),
            (
                BetaInc,
                [3.5, 1.0],
                [-1.5, -1.0],
                [-1.5, 2.5],
                [0.05, 0.05],
                4.5,
            ),
            (
                BetaIncRegularized,
                [-2.0, 0.0],
                [1.5, 0.5],
                [0.5, 0.5],
                [0.05, 0.05],
                3.5,
            ),
            (
                BetaIncRegularized,
                [900.0, 1.0],
                [900.0, -1.0],
                [0.5, 0.03125],
                [0.05, 0.0005],
                2.0,
            ),
            // The same, where a or b is close to a pole of Γ, and the other is large.
            (
                BetaInc,
                [100.0, 0.0],
                [0.1, 0.0],
                [1.0, 0.02],
                [0.0, 0.001],
                1.5,
            ),
            (
                BetaIncRegularized,
                [0.1, 0.0],
                [700.0, 0.0],
                [0.003, 0.002],
                [0.0, 0.0001],
                1.5,
            ),
            // `on_wide_box`.
            (BetaInc, [2.5, 0.0], [1.5, 0.0], [0.0, 0.0], [0.0, 0.5], 2.0),
            (BetaInc, [2.5, 0.0], [1.5, 0.0], [1.0, 0.0], [0.0, 0.5], 2.5),
            (
                BetaInc,
                [0.0, 20.0],
                [5.0, 0.0],
                [0.25, 0.0],
                [1.0, 0.0],
                2.0,
            ),
            (
                BetaInc,
                [1.5, 0.0],
                [-1.0, 0.0],
                [6.0, 6.0],
                [0.0, 4.0],
                6.0,
            ),
            (
                BetaInc,
                [0.5, 2.0],
                [0.5, -2.0],
                [0.5, 1.0],
                [0.0, 0.5],
                30.0,
            ),
            (
                BetaIncRegularized,
                [2.5, 0.0],
                [3.5, 0.0],
                [0.25, 0.25],
                [0.25, 0.25],
                16.0,
            ),
        ] {
            let bounds = |a: Complex, b: Complex, z: Complex| eval(f, a, b, z).map(|x| hull(&x));
            let ys = bounds(rect(a, [r; 2]), rect(b, [r; 2]), rect(z, [r_z; 2]));
            let ranges = samples(a, r)
                .into_iter()
                .cartesian_product(samples(b, r))
                .step_by(if r == 0.0 { 1 } else { 7 })
                .cartesian_product(samples(z, r_z))
                .map(|((a, b), z)| bounds(a, b, z).map(|x| i(x.mid())))
                .reduce(|x, y| from_fn(|k| x[k].convex_hull(y[k])))
                .unwrap();
            for (y, range) in ys.into_iter().zip(ranges) {
                assert!(
                    range.subset(y),
                    "{f:?}, {a:?}, {b:?}, {z:?}: {y:?}, {range:?}"
                );
                let ratio = y.wid() / range.wid();
                assert!(ratio < max_ratio, "{f:?}, {a:?}, {b:?}, {z:?}: {ratio}");
            }
        }
        let real = |min, max| Complex::new(interval!(min, max).unwrap(), I_ZERO);
        let abs = |f, a, b, z| hull(&eval(f, a, b, z)[2]);
        // `near_zero_for_large_p`.
        let large = real(30.0, f64::INFINITY);
        let b = number(2.5, 1.0);
        let z = rect([0.25, 0.25], [0.125; 2]);
        for f in FS {
            assert!(abs(f, large, b, z).sup() < 1e-5);
        }
        let y = abs(BetaIncRegularized, b, large, Complex::ONE - z);
        assert!((y - I_ONE).mag() < 1e-5, "{y:?}");
        let (b, z) = (number(4.0, 0.0), number(0.125, 0.0625));
        let y = abs(BetaIncRegularized, real(10.0, 30.0), b, z);
        for a in [10.0, 30.0] {
            let v = abs(BetaIncRegularized, number(a, 0.0), b, z);
            assert!(v.subset(y), "{v:?}, {y:?}");
        }
        let (t, z) = (Complex::new(I_ONE_HALF, large.re), number(0.5, 0.0));
        assert!(abs(BetaIncRegularized, t, z, z).sup() < 0.12);
        for (a, b) in [(t, number(2.0, 1.0)), (number(2.0, -1.0), t.conj())] {
            assert!(abs(BetaIncRegularized, a, b, z).inf() > 1.0);
        }
        // `near_zero` close to a pole.
        let far = Complex::new(I_ONE_HALF, const_interval!(8.0, f64::INFINITY));
        assert!(abs(BetaIncRegularized, number(2.0, 0.0), number(3.0, 0.0), far).inf() > 1000.0);
        let near = Complex::new(I_ONE, const_interval!(0.03125, 0.125));
        assert!(abs(BetaInc, number(3.0, 0.0), number(-2.0, 0.0), near).inf() > 1.0);
    }

    #[test]
    fn beta_inc_branches() {
        let unit = const_interval!(-1.0, 1.0);
        // Returns the number of the pieces of Re(f_z(a, b)) and the decoration.
        let count = |f: SenaryComplexOp, a: f64, b: f64, z: Complex| {
            let (ys, dec) = pieces(f, number(a, 0.0), number(b, 0.0), z, ComplexPart::Re);
            (ys.iter().filter(|y| !y.is_empty()).count(), dec)
        };
        let below_0 = Complex::new(const_interval!(-2.0, -1.0), unit);
        let above_1 = Complex::new(const_interval!(2.0, 3.0), unit);
        for f in FS {
            assert_eq!(count(f, 0.5, 2.0, below_0), (2, Def));
            assert_eq!(count(f, 0.5, 2.0, above_1), (1, Com));
            assert_eq!(count(f, 2.0, 0.5, below_0), (1, Com));
            assert_eq!(count(f, 2.0, 0.5, above_1), (2, Def));
            // The pieces contain the values below, on, and above the real axis.
            for (x, a, b, [y0, y1]) in iproduct!(
                [-1.05, 0.5, 1.5],
                [-1.5, 0.5, 2.0],
                [-1.25, 0.75, 2.0],
                [[-0.05, 0.0], [0.0, 0.05], [-0.05, 0.05]]
            ) {
                let [a, b] = [a, b].map(|a| number(a, 0.0));
                let x1 = x + 0.05;
                let z = Complex::new(interval!(x, x1).unwrap(), interval!(y0, y1).unwrap());
                let ys = eval(f, a, b, z);
                for (x, y) in iproduct!([x, x1], [y0, 0.4 * y0, 0.0, y1]) {
                    for (ys, v) in ys.iter().zip(eval(f, a, b, number(x, y))) {
                        let v = i(hull(&v).mid());
                        assert!(
                            ys.iter().any(|y| v.subset(y.x)),
                            "{f:?}, {a:?}, {b:?}, {x}, {y}: {ys:?}"
                        );
                    }
                }
            }
            // The values on the cuts are the limits from above on (-∞, 0) and from below on (1, ∞).
            let half = number(0.5, 0.0);
            for (x, sign) in [(-2.0, 1.0), (2.0, -1.0)] {
                let [_, y, _] = eval(f, half, half, number(x, 0.0));
                let [_, y1, _] = eval(f, half, half, number(x, sign * 1e-15));
                assert!((hull(&y) - hull(&y1)).mag() < 1e-13, "{f:?}, {x}");
            }
        }
        // I_z(a, b) is 1 for a ∈ ℤ_{≤ 0}, and 0 for b ∈ ℤ_{≤ 0}.
        for (a, b, z, value) in [(-2.0, 0.5, below_0, 1.0), (0.5, -2.0, above_1, 0.0)] {
            assert_eq!(count(BetaIncRegularized, a, b, z), (1, Com));
            let [y, _, _] = eval(BetaIncRegularized, number(a, 0.0), number(b, 0.0), z);
            assert_eq!(hull(&y), i(value));
        }
        assert_eq!(count(BetaInc, -2.0, 0.5, below_0), (0, Trv));
        assert_eq!(count(BetaIncRegularized, -2.0, 2.0, below_0), (0, Trv));
        // z = 0 and z = 1.
        for (f, z, [a, b], value) in [
            (BetaInc, 0.0, [0.5, -0.5], Some(0.0)),
            (BetaInc, 0.0, [-0.5, 2.0], None),
            (BetaInc, 1.0, [-0.5, 2.0], Some(-4.0)),
            (BetaInc, 1.0, [0.5, -0.5], None),
            (BetaIncRegularized, 0.0, [0.5, -0.25], Some(0.0)),
            (BetaIncRegularized, 0.0, [-0.5, 2.0], None),
            (BetaIncRegularized, 0.0, [0.5, -1.0], Some(0.0)),
            (BetaIncRegularized, 0.0, [-0.5, -1.0], None),
            (BetaIncRegularized, 1.0, [-0.5, 2.0], Some(1.0)),
            (BetaIncRegularized, 1.0, [0.5, -0.25], None),
            (BetaIncRegularized, 1.0, [-1.0, 0.5], Some(1.0)),
            (BetaIncRegularized, 1.0, [-1.0, -0.5], None),
        ] {
            let [y, _, _] = eval(f, number(a, 0.0), number(b, 0.0), number(z, 0.0));
            match value {
                Some(v) => assert!(
                    (hull(&y) - i(v)).mag() < 1e-12,
                    "{f:?}, {z}, {a}, {b}: {y:?}"
                ),
                None => assert!(y.is_empty(), "{f:?}, {z}, {a}, {b}: {y:?}"),
            }
        }
        // Re(B_z(a, b)) tends to ∞ and -∞ on both sides of z = 0 or z = 1.
        let on_real_axis = Complex::new(unit * I_ONE_HALF, I_ZERO);
        let on_line = Complex::new(I_ONE, unit);
        assert_eq!(count(BetaInc, -2.5, 2.0, on_real_axis), (2, Trv));
        assert_eq!(count(BetaInc, 3.0, -2.0, on_line), (2, Trv));
        // B_z(a, b) tends to ∞ and -∞ on both sides of a = -1.
        let a = Complex::new(const_interval!(-1.25, -0.75), I_ZERO);
        let (ys, dec) = pieces(
            BetaInc,
            a,
            number(2.5, 0.0),
            number(0.5, 0.5),
            ComplexPart::Re,
        );
        assert!(
            ys[0].disjoint(ys[1]) && !ys[1].is_empty() && dec == Trv,
            "{ys:?}"
        );
        // I_z(a, b) is undefined at a = -3 for b = 2, but bounded around it.
        let a = Complex::new(const_interval!(-3.0009765625, -2.9990234375), I_ZERO);
        let (ys, dec) = pieces(
            BetaIncRegularized,
            a,
            number(2.0, 0.0),
            number(0.5, 0.5),
            ComplexPart::Abs,
        );
        assert!(ys[0].sup() < 10.0 && dec == Trv, "{ys:?}");
        // |Im(f_z(a, b))| is much smaller than |f_z(a, b)|.
        let [_, y, _] = eval(
            BetaIncRegularized,
            number(2.0, 0.0),
            number(30.0, 0.0),
            number(0.75, 0.125),
        );
        assert!((hull(&y) - i(5.434896628766757e-16)).mag() < 1e-28, "{y:?}");
        // I_z(a, b) is real, but `real_beta_inc` returns `None`.
        let [a, b] = [-1.5, -0.5].map(|x| rect([x, 0.0], [0.25, 0.0]));
        let [_, y, _] = eval(BetaIncRegularized, a, b, number(0.5, 0.0));
        assert_eq!(hull(&y), I_ZERO);
    }

    #[test]
    fn beta_inc_extreme_arguments() {
        let xs = [
            i(-f64::MAX),
            i(-1e-310),
            i(1.0),
            const_interval!(f64::MAX, f64::INFINITY),
            Interval::ENTIRE,
        ];
        for (f, x, y, a_re, a_im, b_re, b_im) in iproduct!(FS, xs, xs, xs, xs, xs, xs) {
            let [a, b, z] = [(a_re, a_im), (b_re, b_im), (x, y)].map(|(x, y)| Complex::new(x, y));
            pieces(f, a, b, z, ComplexPart::Abs);
        }
    }

    #[test]
    fn beta_inc_random_arguments() {
        let mut random = Random::new();
        for (_, f) in iproduct!(0..2000, FS) {
            let r = 10.0f64.powf(random.number(-0.5, 1.0));
            let [a, b] = [(); 2].map(|_| random.rect(0.0, r));
            let z = random.rect(0.5, 2.0);
            let ys = eval(f, a, b, z).map(|y| hull(&y));
            for _ in 0..4 {
                let [a, b, z] = [a, b, z].map(|x| random.point(x));
                let vs = eval(f, a, b, z).map(|v| hull(&v));
                for (v, y) in vs.iter().zip(ys) {
                    let is_consistent = v.is_empty() || !v.disjoint(y);
                    assert!(is_consistent, "{f:?}, {a:?}, {b:?}, {z:?}: {v:?}, {y:?}");
                }
                // The bounds by `on_wide_box` contain the values.
                let is_regularized = f == BetaIncRegularized;
                let v = by_models(a, b, z, is_regularized).filter(|_| z.im.inf() >= 0.0);
                if let Some(((v, abs), _)) = v {
                    let (w, w_abs) = on_wide_box(a, b, a + b, z, is_regularized, true);
                    for (v, w) in [(v.re, w.re), (v.im, w.im), (abs, w_abs)] {
                        assert!(!v.disjoint(w), "{f:?}, {a:?}, {b:?}, {z:?}: {v:?}, {w:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn beta_inc_real() {
        let eval = |f: SenaryComplexOp, x: [f64; 2], a: [f64; 2], b: [f64; 2]| {
            let [x, a, b] = [x, a, b].map(|[x, y]| set(interval!(x, y).unwrap()));
            let y = x.beta_inc_real(&a, &b, f);
            (y.iter().map(|y| y.x).collect::<Vec<_>>(), y.decoration())
        };
        // The functions are undefined for x < 0 unless a ∈ ℤ, and for x > 1 unless b ∈ ℤ.
        for (f, x, a, b, [min, max]) in [
            (BetaInc, [-1.0, 0.5], 0.5, 2.0, [0.0, 1.1785113019775793]),
            (
                BetaInc,
                [0.5, 2.0],
                2.0,
                0.5,
                [0.154822031355754, 4.0 / 3.0],
            ),
            (BetaIncRegularized, [-1.0, 1.0], 0.5, 2.0, [0.0, 1.0]),
            (BetaIncRegularized, [0.0, 2.0], 2.0, 0.5, [0.0, 1.0]),
        ] {
            let (ys, dec) = eval(f, x, [a; 2], [b; 2]);
            let y = ys.into_iter().exactly_one().unwrap();
            assert!(
                (y.inf() - min).abs() < 1e-14 && (y.sup() - max).abs() < 1e-14,
                "{f:?}: {y:?}"
            );
            assert_eq!(dec, Trv);
        }
        // a or b is an interval that contains an integer, for which alone f is defined.
        for (f, x, a, b, y) in [
            (BetaInc, -1.0, [1.9999, 2.0001], [2.0; 2], 5.0 / 6.0),
            (BetaInc, 2.0, [2.0; 2], [1.9999, 2.0001], -2.0 / 3.0),
            (BetaIncRegularized, -1.0, [-1e-4, 1e-4], [0.5; 2], 1.0),
            (BetaIncRegularized, -1.0, [0.5; 2], [-1e-4, 1e-4], 0.0),
            (BetaIncRegularized, 2.0, [-1e-4, 1e-4], [0.5; 2], 1.0),
            (BetaIncRegularized, 2.0, [0.5; 2], [-1e-4, 1e-4], 0.0),
        ] {
            let (ys, dec) = eval(f, [x; 2], a, b);
            let z = ys.into_iter().exactly_one().unwrap();
            assert!(z.contains(y) && z.wid() < 0.01, "{f:?}: {z:?}");
            assert_eq!(dec, Trv);
        }
        for (a, b) in [([1.25, 1.75], [2.0; 2]), ([-1e-4, 1e-4], [0.5; 2])] {
            let (ys, dec) = eval(BetaInc, [-1.0, -0.5], a, b);
            assert_eq!((&ys[..], dec), (&[][..], Trv));
        }
        // a is an interval that contains a pole of Γ.
        let a = [-1.0009765625, -0.9990234375];
        let (ys, dec) = eval(BetaIncRegularized, [0.5; 2], a, [2.5; 2]);
        assert!(ys[0].contains(1.0) && ys[0].wid() < 1e-2, "{ys:?}");
        assert_eq!(dec, Com);
        let (ys, dec) = eval(BetaInc, [0.5; 2], a, [2.5; 2]);
        assert!(
            ys.len() == 2 && ys.iter().all(|y| y.mig() > 1000.0),
            "{ys:?}"
        );
        assert_eq!(dec, Trv);
    }

    #[test]
    fn beta_inc_values() {
        for (f, a, b, z, re, im) in [
            // The expansions about 0.
            (
                BetaInc,
                [2.0, 2.0],
                [-2.5, 2.0],
                [-0.5, 0.5],
                2.8262190376866467e-05,
                -0.000521535787163637,
            ),
            (
                BetaInc,
                [-2.5, -3.0],
                [3.0, 3.0],
                [0.5, 2.5],
                734.1030240445663,
                1007.8520034191953,
            ),
            (
                BetaIncRegularized,
                [2.0, 2.0],
                [-2.5, 2.0],
                [-0.5, -0.5],
                0.7866602910417136,
                -1.675042626125964,
            ),
            // The expansions about 1.
            (
                BetaInc,
                [1.5, -2.0],
                [-2.5, 2.0],
                [1.5, 0.5],
                150.52977253675982,
                -301.52392543705935,
            ),
            (
                BetaInc,
                [3.5, -1.0],
                [-1.0, 1.0],
                [1.0, 2.0],
                22.41891015985716,
                5.610490787471204,
            ),
            (
                BetaIncRegularized,
                [4.0, 2.0],
                [-3.0, 1.0],
                [1.5, 0.5],
                1.4100716074341673,
                -3.5207163027645327,
            ),
            // The same, where b is a pole of Γ.
            (
                BetaInc,
                [4.0, -1.0],
                [-1.0, 0.0],
                [1.5, 0.5],
                -0.11116543683771084,
                -7.462515105698226,
            ),
            // The expansions about ∞.
            (
                BetaInc,
                [3.5, -2.0],
                [2.0, -1.0],
                [0.0, 1.5],
                -10.311372893445636,
                -8.735013916922583,
            ),
            (
                BetaInc,
                [2.0, 3.0],
                [1.5, -2.0],
                [-0.5, -1.0],
                347.7503599895107,
                553.7238333914433,
            ),
            // The same, where 1 - a - b is a pole of Γ.
            (
                BetaInc,
                [3.5, 1.0],
                [-1.5, -1.0],
                [-1.5, 2.5],
                -0.041579126501385316,
                0.036343507428744176,
            ),
            // 1 - I₁₋_z(b, a) is evaluated.
            (
                BetaIncRegularized,
                [-0.5, -1.0],
                [2.0, 0.0],
                [0.5, 0.5],
                0.6213063246649994,
                -0.6814387317562351,
            ),
            (
                BetaIncRegularized,
                [4.0, -2.0],
                [1.5, -1.0],
                [1.0, 1.5],
                42.52902799904189,
                4.212389437942629,
            ),
            // The same, where a is close to a pole of Γ.
            (
                BetaIncRegularized,
                [-2.0, 0.03125],
                [1.5, 0.5],
                [0.5, 0.5],
                1.0101095146693015,
                -0.1367846655372541,
            ),
        ] {
            let [p, q, t] = [a, b, z].map(|[x, y]| number(x, y));
            let ys = eval(f, p, q, t);
            let abs = f64::hypot(re, im);
            for (y, expected) in ys.iter().zip([re, im, abs]) {
                let y = hull(y);
                let error = (y - i(expected)).mag();
                assert!(error < 2e-12 * abs, "{f:?}, {a:?}, {b:?}, {z:?}: {y:?}");
            }
        }
        // B_z(a, b) is sensitive to the rounding error of a + b.
        let a = number(-1.0000685369479418, 0.0);
        let b = number(0.9997204486267842, 0.0);
        let [y, _, _] = eval(BetaInc, a, b, number(0.5, -2.6041435756300155e-6));
        assert!(hull(&y).contains(-6.078907775713912), "{y:?}");
    }
}
