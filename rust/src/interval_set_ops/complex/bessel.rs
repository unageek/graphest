//! The Bessel functions Jₙ(z), Yₙ(z), Iₙ(z), and Kₙ(z) for complex n and z.
//!
//! For narrow boxes, they are evaluated by [`fn@power_series`] or [`fn@expansion`]. The latter
//! is used for Re(z) ≥ 0, to which the other case is reduced by [`by_models`]. For wide boxes,
//! the results are intersected with the enclosures obtained from upper bounds of |fₙ(z)|
//! (see [`bounds`]) and those obtained by [`fn@large_argument`], [`fn@large_order`], and
//! [`fn@near_zero`]. If n and z are real, the functions for real arguments are used instead
//! for wide boxes if 2 n is an integer. Otherwise, [`monotone_range`] is used if it is applicable,
//! and [`real_range`] is used for the other wide boxes.

use crate::{
    arb_interval_set_ops::{
        bessel_envelope_elementary, bessel_i, bessel_j, bessel_k, bessel_y, cached, cos, exp, sin,
        Cache,
    },
    ast::{ComplexPart, QuaternaryComplexOp},
    interval_set::{Site, TupperIntervalSet},
    interval_set_ops::{
        complex::{
            arithmetic::{intersection, part_of, split_interval, Complex},
            disk::Disk,
            expansion::expansion,
            scaled::Scaled,
            taylor_model::TaylorModel,
            I_ONE_HALF,
        },
        i, I_ONE, I_TWO, I_ZERO,
    },
};
use bounds::ln_bound;
use inari::{const_interval, interval, Decoration, Interval};
use large_argument::large_argument;
use large_order::large_order;
use near_zero::near_zero;
use power_series::power_series;
use std::cell::RefCell;

pub(super) mod bounds;
mod large_argument;
mod large_order;
mod near_zero;
mod power_series;
pub(super) mod recurrence;

impl TupperIntervalSet {
    /// Evaluates Iₙ(x) for real n and x, where n is `self`. It is undefined for x < 0.
    pub fn bessel_i(&self, x: &Self) -> Self {
        self.bessel_real(x, QuaternaryComplexOp::BesselI)
    }

    /// Evaluates Jₙ(x) for real n and x, where n is `self`. It is undefined for x < 0.
    pub fn bessel_j(&self, x: &Self) -> Self {
        self.bessel_real(x, QuaternaryComplexOp::BesselJ)
    }

    /// Evaluates Kₙ(x) for real n and x, where n is `self`. It is undefined for x < 0.
    pub fn bessel_k(&self, x: &Self) -> Self {
        self.bessel_real(x, QuaternaryComplexOp::BesselK)
    }

    /// Evaluates Yₙ(x) for real n and x, where n is `self`. It is undefined for x < 0.
    pub fn bessel_y(&self, x: &Self) -> Self {
        self.bessel_real(x, QuaternaryComplexOp::BesselY)
    }

    /// Evaluates `part` of fₙ(z) for n = x + i y and z = a + i b, where x is `self`, and `f` is
    /// one of the Bessel functions.
    ///
    /// The branch cut in z is (-∞, 0), on which fₙ(z) is continuous from above. Jₙ(z) and Iₙ(z)
    /// have no branch cut for a fixed n ∈ ℤ.
    pub fn bessel_part(
        &self,
        y: &Self,
        a: &Self,
        b: &Self,
        f: QuaternaryComplexOp,
        site: Option<Site>,
        part: ComplexPart,
    ) -> Self {
        Self::map_n([self, y, a, b], site, |[x, y, a, b]| {
            pieces(f, Complex::new(x, y), Complex::new(a, b), part)
        })
    }

    fn bessel_real(&self, x: &Self, f: QuaternaryComplexOp) -> Self {
        Self::map_n([self, x], None, |[n, x]| {
            let domain = x.intersection(const_interval!(0.0, f64::INFINITY));
            let [n, domain] = [n, domain].map(|x| Complex::new(x, I_ZERO));
            let (ys, dec) = pieces(f, n, domain, ComplexPart::Re);
            (ys, if x.inf() < 0.0 { Decoration::Trv } else { dec })
        })
    }
}

/// The maximum absolute value of the orders at which the functions are evaluated by [`by_models`].
/// For larger ones, the evaluation with Arb can take too much time.
const MAX_ABS_N: f64 = 1e3;

/// The first positive zero of Y₀′(x), rounded down.
const Y_PRIME_0_1_RD: f64 = 2.1971413260310166;

/// Returns enclosures of fₙ(z) and |fₙ(z)|. fₙ(z) must be defined at some point in `n` × `z`.
/// `z` must not intersect both sides of the branch cut. If it intersects the cut, the values
/// on the cut are the limits from the side of `z`, or from above if `z` is on the cut.
fn bessel(f: QuaternaryComplexOp, n: Complex, z: Complex) -> (Complex, Interval) {
    thread_local! {
        static CACHE: Cache<(QuaternaryComplexOp, [Complex; 2]), (Complex, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (f, [n, z]), || bessel_impl(f, n, z))
}

fn bessel_impl(f: QuaternaryComplexOp, n: Complex, z: Complex) -> (Complex, Interval) {
    if let Some((g, sign)) = reflection(f, n) {
        let (w, abs) = bessel(g, -n, z);
        return (w * i(sign), abs);
    }
    if z.im.inf() < 0.0 && z.im.sup() <= 0.0 {
        // f_conj(n)(conj(z)) = conj(fₙ(z)).
        let (w, abs) = bessel(f, n.conj(), z.conj());
        return (w.conj(), abs);
    }
    // Im(z) ≥ 0 hereafter if Re(z) can be negative, unless fₙ(z) is an entire function of z.

    let is_real = n.im == I_ZERO && z.im == I_ZERO && (z.re.inf() >= 0.0 || is_entire(f, n));
    let is_half_integer = is_half_integer(n);
    if is_real && !is_half_integer && z.re.inf() >= 0.0 {
        if let Some(re) = monotone_range(f, n.re, z.re) {
            return (Complex::new(re, I_ZERO), re.abs());
        }
    }

    let xs = [n, z];
    let [n_model, z_model] = TaylorModel::variables(xs);
    // |z|², which appears in the calculation, must not overflow.
    let w = if n.abs().sup() <= MAX_ABS_N && z.abs().sup() <= 1e100 {
        by_models(f, n_model, z_model)
    } else {
        None
    };
    let is_tight = w.is_some_and(|w| w.model.is_tight());
    if is_real && is_half_integer {
        let re = match (f, w) {
            (_, Some(w)) if is_tight => w.eval(xs).0.re,
            (QuaternaryComplexOp::BesselI, _) => bessel_i(n.re, z.re),
            (QuaternaryComplexOp::BesselJ, _) => bessel_j(n.re, z.re),
            (QuaternaryComplexOp::BesselK, _) => bessel_k(n.re, z.re),
            (QuaternaryComplexOp::BesselY, _) => bessel_y(n.re, z.re),
            _ => unreachable!(),
        };
        return (Complex::new(re, I_ZERO), re.abs());
    }
    let (mut w, mut abs) = w.map_or((Complex::ENTIRE, Interval::ENTIRE), |w| w.eval(xs));
    if !is_tight {
        (w, abs) = intersection((w, abs), on_wide_box(f, n, z));
        abs = abs.intersection(w.abs());
    }
    if is_real {
        w.im = I_ZERO;
        // If the relative change of f is small, `w` is already tight.
        if z.re.inf() >= 0.0 && !(is_tight && w.re.wid() <= 0.1 * w.re.mig()) {
            w.re = w.re.intersection(real_range(f, n.re, z.re));
        }
        abs = abs.intersection(w.re.abs());
    }
    match vanishing_part(f, n, z) {
        Some(ComplexPart::Im) => w.im = I_ZERO,
        Some(ComplexPart::Re) => w.re = I_ZERO,
        _ => (),
    }
    (w, abs)
}

/// Returns the model of fₙ(z), or [`None`] if the box is too wide. If Re(z) can be negative
/// and n is not an integer, Im(z) must be nonnegative.
fn by_models(f: QuaternaryComplexOp, n: TaylorModel<2>, z: TaylorModel<2>) -> Option<Scaled<2>> {
    use QuaternaryComplexOp::*;
    if matches!(f, BesselI | BesselJ) {
        if let Some(w) = power_series(f, n, z) {
            return Some(w);
        }
    }
    if z.center()[0] >= 0.0 {
        return expansion(f, n, z);
    }

    // By DLMF 10.11.1, 10.34.1, and 10.34.2 for m = 1,
    //   Jₙ(z) = e^(i π n) Jₙ(-z),
    //   Iₙ(z) = e^(i π n) Iₙ(-z),
    //   Kₙ(z) = e^(-i π n) Kₙ(-z) - i π Iₙ(-z).
    // By DLMF 10.4.3 and 10.27.8,
    //   Yₙ(z) = i Jₙ(z) - (2/π) e^(-i π n / 2) Kₙ(-i z).
    Some(match f {
        BesselI | BesselJ => exp_i_pi(n)? * expansion(f, n, -z)?,
        BesselK => {
            // K₋ₙ(z) = Kₙ(z) (DLMF 10.27.3). The terms do not cancel if |e^(-i π n)| ≤ 1.
            // If n is real, Iₙ(-z) is easier to evaluate for n ≥ 0.
            let [nu, tau] = n.center();
            let n = if tau > 0.0 || tau == 0.0 && nu < 0.0 {
                -n
            } else {
                n
            };
            let i_pi = Disk::from(Complex::I * Interval::PI);
            exp_i_pi(-n)? * expansion(f, n, -z)? + by_models(BesselI, n, -z)? * -i_pi
        }
        BesselY => {
            let frac_2_pi = Disk::from(Complex::ONE * Interval::FRAC_2_PI);
            by_models(BesselJ, n, z)? * Disk::new(0.0, 1.0, 0.0)
                + exp_i_pi(-n * 0.5)? * expansion(BesselK, n, -z.mul_i())? * -frac_2_pi
        }
        _ => unreachable!(),
    })
}

fn decoration(f: QuaternaryComplexOp, n: Complex, z: Complex) -> Decoration {
    if z.contains(0.0) && !is_defined_at_zero(f, n) {
        Decoration::Trv
    } else if !z.im.contains(0.0) || z.re.inf() >= 0.0 || is_entire(f, n) {
        Decoration::Com
    } else if z.im.inf() == 0.0 {
        Decoration::Dac
    } else {
        Decoration::Def
    }
}

/// Returns the model of e^(i π x), or [`None`] if |Im(x)| is too large.
fn exp_i_pi(x: TaylorModel<2>) -> Option<Scaled<2>> {
    // e^(i π x) = (-1)ᵏ e^(i π (x - k)) for k ∈ ℤ.
    let [re, _] = x.center();
    let k = re.round();
    let w = Scaled::exp((x - k) * Disk::from(Complex::I * Interval::PI))?;
    Some(if k % 2.0 == 0.0 {
        w
    } else {
        w * -Disk::from(1.0)
    })
}

/// Returns `true` if fₙ(0) is defined for all points in `n`.
fn is_defined_at_zero(f: QuaternaryComplexOp, n: Complex) -> bool {
    use QuaternaryComplexOp::*;
    match f {
        BesselI | BesselJ => n.re.inf() > 0.0 || n.is_real_integer(),
        BesselK => false,
        BesselY => is_half_integer(n) && n.re.inf() % 1.0 == -0.5,
        _ => unreachable!(),
    }
}

/// Returns `true` if `n` is a constant for which fₙ(z) is an entire function of z.
fn is_entire(f: QuaternaryComplexOp, n: Complex) -> bool {
    use QuaternaryComplexOp::*;
    matches!(f, BesselI | BesselJ) && n.is_real_integer()
}

/// Returns `true` if `n` is half an integer, i.e., 2 n is a real integer.
fn is_half_integer(n: Complex) -> bool {
    (n * I_TWO).is_real_integer()
}

/// Returns an enclosure of fₙ(x) for x ≥ 0 if it is known to be monotone in both n and x.
/// Returns [`None`] if `f` is J or Y, and both `n` and `x` are points, since [`fn@bessel`],
/// by which fₙ(x) is evaluated at points, calls this function.
fn monotone_range(f: QuaternaryComplexOp, n: Interval, x: Interval) -> Option<Interval> {
    use QuaternaryComplexOp::*;
    let at = |n: f64, x: f64| match f {
        BesselI => bessel_i(i(n), i(x)),
        BesselK => bessel_k(i(n), i(x)),
        _ => {
            let [n, x] = [n, x].map(|x| Complex::new(i(x), I_ZERO));
            bessel(f, n, x).0.re
        }
    };
    if f == BesselK {
        // Kₙ(x) is positive, decreases with x, and increases with |n| (DLMF 10.37).
        let n = n.abs();
        let lower = if x.sup() == f64::INFINITY {
            0.0
        } else {
            at(n.inf(), x.sup()).inf()
        };
        let upper = if n.sup() == f64::INFINITY || x.inf() == 0.0 {
            f64::INFINITY
        } else {
            at(n.sup(), x.inf()).sup()
        };
        return Some(interval!(lower, upper).unwrap());
    }

    // Iₙ(x) is positive, increases with x, and decreases with n for n ≥ 0 (DLMF 10.37).
    // For 0 < x ≤ n, Jₙ(x) is positive, Yₙ(x) is negative, and both of them increase with x
    // (DLMF §10.21(i), (iv)). They also decrease with n. Jₙ(x) does since
    // Jₙ(n s) = (1/π) ∫₀^π e^(-n F(θ, s)) dθ for 0 < s ≤ 1, where F ≥ 0, decreases with n
    // for a fixed s (Watson, §8.5) and increases with s. Yₙ(x) does since Jₙ(x)² + Yₙ(x)²
    // increases with n (DLMF 10.9.30).
    let is_monotone = if f == BesselI {
        n.inf() >= 0.0
    } else {
        x.sup() <= n.inf() && !(n.is_singleton() && x.is_singleton())
    };
    if !is_monotone {
        return None;
    }
    let infimum = if f == BesselY { f64::NEG_INFINITY } else { 0.0 };
    let lower = if n.sup() == f64::INFINITY || x.inf() == 0.0 {
        infimum
    } else {
        at(n.sup(), x.inf()).inf().max(infimum)
    };
    let upper = if x.sup() == f64::INFINITY {
        f64::INFINITY
    } else {
        at(n.inf(), x.sup()).sup()
    };
    Some(interval!(lower, upper).unwrap())
}

/// Returns enclosures of fₙ(z) and |fₙ(z)| for wide or unbounded boxes. They are unbounded
/// if no bound is found.
fn on_wide_box(f: QuaternaryComplexOp, n: Complex, z: Complex) -> (Complex, Interval) {
    use QuaternaryComplexOp::*;
    let bound = |f: QuaternaryComplexOp, n: Complex, z: Complex, ln_factor: Interval| {
        let ln_bound = interval!(f64::NEG_INFINITY, ln_bound(f, n, z)).unwrap();
        exp(ln_factor + ln_bound)
    };
    let mut abs = bound(f, n, z, I_ZERO);
    if z.re.sup() < 0.0 {
        // See `by_models`. |e^(±i π n)| = e^(∓t).
        let t = n.im * Interval::PI;
        let y = match f {
            BesselI | BesselJ => bound(f, n, -z, -t),
            BesselK => {
                let y = |n: Complex, t: Interval| {
                    bound(f, n, -z, t) + bound(BesselI, n, -z, I_ZERO) * Interval::PI
                };
                y(n, t).intersection(y(-n, -t))
            }
            BesselY => {
                let w = -Complex::I * z;
                bound(BesselJ, n, -z, -t)
                    + bound(BesselK, n, w, t * I_ONE_HALF) * Interval::FRAC_2_PI
            }
            _ => unreachable!(),
        };
        abs = abs.intersection(y);
    }
    for y in [large_argument(f, n, z), large_order(f, n, z)]
        .into_iter()
        .flatten()
    {
        abs = abs.intersection(y);
    }
    let w = (Complex::square(abs), abs);
    near_zero(f, n, z).map_or(w, |v| intersection(w, v))
}

/// Returns `part` of fₙ(z) and its decoration in the form for [`TupperIntervalSet::map_n`].
fn pieces(
    f: QuaternaryComplexOp,
    n: Complex,
    z: Complex,
    part: ComplexPart,
) -> ([Interval; 3], Decoration) {
    if [n.re, n.im, z.re, z.im].iter().any(|x| x.is_empty()) {
        return ([Interval::EMPTY; 3], Decoration::Trv);
    }
    if z == Complex::ZERO {
        let [y0, y1] = values_at_zero(f, n);
        let [y0, y1] = match part {
            ComplexPart::Im => [y0.convex_hull(y1) * I_ZERO, Interval::EMPTY],
            _ => [y0, y1],
        };
        return ([y0, y1, Interval::EMPTY], decoration(f, n, z));
    }
    let [y0, y1] = split(f, n, z).map(|z| {
        if z.is_empty() {
            Interval::EMPTY
        } else {
            part_of(bessel(f, n, z), part)
        }
    });
    ([y0, y1, Interval::EMPTY], decoration(f, n, z))
}

/// Returns an enclosure of fₙ(x) for x ≥ 0 if [`monotone_range`] is not applicable. It is
/// unbounded if nothing is known.
fn real_range(f: QuaternaryComplexOp, n: Interval, x: Interval) -> Interval {
    use QuaternaryComplexOp::*;
    // |Jₙ(x)| and |Yₙ(x)| are at most √(Jₙ(x)² + Yₙ(x)²), which increases with |n|
    // and decreases with x (Nicholson's formula, DLMF 10.9.30).
    let envelope = |x: Interval| {
        if x.is_empty() {
            return x;
        }
        let r = bessel_envelope_elementary(n.mag(), x.inf());
        interval!(-r, r).unwrap()
    };
    match f {
        BesselI => Interval::ENTIRE,
        // |Jₙ(x)| ≤ 1 for n ≥ 0 (DLMF 10.14.1).
        BesselJ if n.inf() >= 0.0 => envelope(x).intersection(const_interval!(-1.0, 1.0)),
        BesselJ => envelope(x),
        BesselY if n.sup() <= 0.0 => {
            // DLMF 10.4.5
            let t = -Interval::PI * n;
            let [j, y] = [BesselJ, BesselY].map(|f| {
                let (w, _) = bessel(f, Complex::new(-n, I_ZERO), Complex::new(x, I_ZERO));
                w.re
            });
            envelope(x).intersection(sin(t) * j + cos(t) * y)
        }
        BesselY if n.inf() < 0.0 => {
            let [n0, n1] = split_interval(n, 0.0);
            real_range(f, n0, x).convex_hull(real_range(f, n1, x))
        }
        BesselY => {
            // For n ≥ 0, Yₙ(x) increases with x up to the first positive zero of Yₙ′(x), which is
            // greater than n and increases with n (DLMF §10.21(i), (iv)).
            let s = n.inf().max(Y_PRIME_0_1_RD);
            let [x0, x1] = split_interval(x, s);
            let at = |x: f64| bessel(f, Complex::new(n, I_ZERO), Complex::ONE * i(x)).0.re;
            if x0.is_empty() || x0.is_singleton() {
                return envelope(x);
            }
            let lower = if x0.inf() == 0.0 {
                f64::NEG_INFINITY
            } else {
                at(x0.inf()).inf()
            };
            let y0 = interval!(lower, at(x0.sup()).sup()).unwrap();
            y0.convex_hull(envelope(x1)).intersection(envelope(x))
        }
        _ => unreachable!(),
    }
}

/// Returns g and σ such that fₙ(z) = σ g₋ₙ(z), or [`None`] if `n` need not be negated.
fn reflection(f: QuaternaryComplexOp, n: Complex) -> Option<(QuaternaryComplexOp, f64)> {
    use QuaternaryComplexOp::*;
    let x = n.re.inf();
    if !is_half_integer(n) || x >= 0.0 {
        return None;
    }
    let sign = |x: f64| if x % 2.0 == 0.0 { 1.0 } else { -1.0 };
    match (f, x % 1.0 == 0.0) {
        // DLMF 10.27.1
        (BesselI, true) => Some((f, 1.0)),
        // DLMF 10.4.1
        (BesselJ | BesselY, true) => Some((f, sign(x))),
        // DLMF 10.27.3
        (BesselK, _) => Some((f, 1.0)),
        // DLMF 10.2.3
        (BesselY, false) => Some((BesselJ, sign(x + 0.5))),
        _ => None,
    }
}

/// Splits `z` at the branch cut if it intersects both sides of it, or at 0 if it is on the real
/// or imaginary axis, where the parts of fₙ(z) can have different limits on both sides of 0.
/// One of the results can be empty.
fn split(f: QuaternaryComplexOp, n: Complex, z: Complex) -> [Complex; 2] {
    let intersects_both_sides = z.re.inf() < 0.0 && z.im.inf() < 0.0 && z.im.sup() >= 0.0;
    if is_entire(f, n) {
        [z, Complex::EMPTY]
    } else if intersects_both_sides || z.re == I_ZERO && I_ZERO.interior(z.im) {
        split_interval(z.im, 0.0).map(|im| Complex::new(z.re, im))
    } else if z.im == I_ZERO && I_ZERO.interior(z.re) {
        split_interval(z.re, 0.0).map(|re| Complex::new(re, z.im))
    } else {
        [z, Complex::EMPTY]
    }
}

/// Returns {0} and {1}, each of which is replaced with the empty set if fₙ(0) is not the number
/// for any point in `n`. fₙ(0) is either of them if it is defined.
fn values_at_zero(f: QuaternaryComplexOp, n: Complex) -> [Interval; 2] {
    use QuaternaryComplexOp::*;
    let is_zero = match f {
        // Jₙ(0) = Iₙ(0) = 0 for Re(n) > 0 and n = -1, -2, …, and J₀(0) = I₀(0) = 1.
        BesselI | BesselJ => {
            n.re.sup() > 0.0 || n.im.contains(0.0) && n.re.inf() <= n.re.sup().min(-1.0).floor()
        }
        BesselK => false,
        // Yₙ(0) is defined as its limit 0 for n = -1/2, -3/2, ….
        BesselY => n.im.contains(0.0) && n.re.inf() <= (n.re.sup().min(-0.5) - 0.5).floor() + 0.5,
        _ => unreachable!(),
    };
    let is_one = matches!(f, BesselI | BesselJ) && n.contains(0.0);
    [(is_zero, I_ZERO), (is_one, I_ONE)].map(|(c, y)| if c { y } else { Interval::EMPTY })
}

/// Returns the part of fₙ(z) that is 0 on the whole box if it is known. Im(z) must be nonnegative
/// if Re(z) can be negative, unless fₙ(z) is an entire function of z.
fn vanishing_part(f: QuaternaryComplexOp, n: Complex, z: Complex) -> Option<ComplexPart> {
    use QuaternaryComplexOp::*;
    let is_real_integer = n.is_real_integer();
    if f == BesselK && n.re == I_ZERO && z.im == I_ZERO && z.re.inf() >= 0.0 {
        // conj(Kₙ(x)) = K₋ₙ(x) = Kₙ(x).
        Some(ComplexPart::Im)
    } else if is_half_integer(n) && !is_real_integer && z.im == I_ZERO && z.re.sup() <= 0.0 {
        // fₙ(z) is the sum of products of z^(±n) and real functions of z².
        Some(ComplexPart::Re)
    } else if matches!(f, BesselI | BesselJ) && is_real_integer && z.re == I_ZERO {
        // fₙ(z) is the product of zⁿ and a real function of z².
        Some(if n.re.inf() % 2.0 == 0.0 {
            ComplexPart::Im
        } else {
            ComplexPart::Re
        })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{number, rect, samples, set};
    use itertools::Itertools;
    use std::{
        array::from_fn,
        f64::consts::{FRAC_PI_2, PI},
    };
    use QuaternaryComplexOp::*;

    const INF: f64 = f64::INFINITY;

    /// Evaluates the real part, the imaginary part, and the absolute value of fₙ(z).
    fn eval(f: QuaternaryComplexOp, n: Complex, z: Complex) -> [TupperIntervalSet; 3] {
        let [x, y, a, b] = [n.re, n.im, z.re, z.im].map(set);
        [ComplexPart::Re, ComplexPart::Im, ComplexPart::Abs]
            .map(|part| x.bessel_part(&y, &a, &b, f, None, part))
    }

    fn eval_real(f: QuaternaryComplexOp, n: Interval, x: Interval) -> TupperIntervalSet {
        set(n).bessel_real(&set(x), f)
    }

    fn hull(x: &TupperIntervalSet) -> Interval {
        x.iter().fold(Interval::EMPTY, |x, y| x.convex_hull(y.x))
    }

    #[test]
    fn bessel_at_zero() {
        // fₙ(0) is defined.
        for (f, n, expected) in [
            (BesselI, 0.0, 1.0),
            (BesselI, 0.25, 0.0),
            (BesselI, -2.0, 0.0),
            (BesselJ, 0.0, 1.0),
            (BesselJ, 1.5, 0.0),
            (BesselJ, -1.0, 0.0),
            (BesselY, -0.5, 0.0),
            (BesselY, -1.5, 0.0),
        ] {
            let n = i(n);
            for (x, dec) in [
                (I_ZERO, Decoration::Com),
                (const_interval!(-1.0, 0.0), Decoration::Trv),
            ] {
                let y = eval_real(f, n, x);
                assert_eq!(hull(&y), i(expected), "{f:?}, {n:?}");
                assert_eq!(y.decoration(), dec, "{f:?}, {n:?}");
            }
            let y = eval_real(f, n, const_interval!(0.0, 1.0));
            assert_eq!(y.decoration(), Decoration::Com, "{f:?}, {n:?}");
            let ys = eval(f, Complex::new(n, I_ZERO), Complex::ZERO);
            assert_eq!(ys.map(|y| hull(&y)), [expected, 0.0, expected].map(i));
        }

        // fₙ(0) is 0 or 1.
        let y = eval_real(BesselJ, const_interval!(-0.5, 0.5), I_ZERO);
        assert_eq!(y.iter().map(|y| y.x).collect_vec(), [I_ZERO, I_ONE]);

        // fₙ(0) is undefined.
        for (f, n) in [
            (BesselI, number(-0.5, 0.0)),
            (BesselJ, number(0.0, 1.0)),
            (BesselJ, number(-0.25, 0.0)),
            (BesselK, number(0.5, 0.0)),
            (BesselY, number(0.0, 0.0)),
            (BesselY, number(0.5, 0.0)),
            (BesselY, number(-0.25, 0.0)),
        ] {
            for y in eval(f, n, Complex::ZERO) {
                assert!(y.is_empty(), "{f:?}, {n:?}");
            }
            let [y, _, _] = eval(f, n, rect([0.0; 2], [0.25; 2]));
            assert_eq!(y.decoration(), Decoration::Trv, "{f:?}, {n:?}");
        }
    }

    #[test]
    fn bessel_bounds() {
        for (f, n, z, [r_n, r_z], max_ratio) in [
            // `power_series`.
            (BesselJ, [1.5, 2.0], [0.5, -1.0], [0.05; 2], 2.0),
            (BesselI, [-3.0, 0.5], [-1.0, 0.25], [0.05; 2], 3.0),
            // `expansion`.
            (BesselJ, [0.5, 1.0], [8.0, -3.0], [0.05; 2], 6.0),
            (BesselI, [-3.25, 2.0], [6.0, 7.0], [0.05; 2], 3.0),
            (BesselK, [2.0, 30.0], [5.0, 1.0], [0.05; 2], 2.0),
            (BesselY, [-1.5, -2.0], [9.0, 0.5], [0.05; 2], 3.0),
            (BesselY, [0.25, 0.0], [90.0, 0.5], [0.0, 0.2], 2.0),
            (BesselJ, [20.5, 0.0], [5.0, 0.0], [0.05; 2], 2.0),
            // The left half-plane.
            (BesselJ, [0.25, 1.0], [-9.0, 2.0], [0.05; 2], 8.0),
            (BesselI, [2.75, -1.0], [-4.0, -5.0], [0.05; 2], 3.0),
            (BesselK, [0.25, 1.0], [-4.0, 0.5], [0.05; 2], 3.5),
            (BesselK, [0.25, 6.0], [-8.0, 2.0], [0.05; 2], 3.5),
            (BesselY, [1.0, -2.0], [-7.0, -0.5], [0.05; 2], 3.0),
            // `near_zero`.
            (BesselJ, [0.25, 0.5], [0.05, 0.05], [0.0, 0.05], 3.5),
            (BesselK, [0.25, 0.0], [0.05, 0.051], [0.0, 0.05], 2.0),
            (BesselK, [0.0, 0.0], [0.05, 0.051], [0.0, 0.05], 2.0),
            (BesselY, [0.0, 0.0], [0.05, 0.051], [0.0, 0.05], 2.0),
            (BesselY, [2.0, 0.0], [0.06, 0.06], [0.0, 0.05], 6.0),
            (BesselK, [0.25, 0.0], [0.05, -0.051], [0.0, 0.05], 2.0),
            (BesselK, [0.25, 6.0], [0.05, 0.051], [0.0, 0.05], 20.0),
            (BesselJ, [0.5, 0.0], [8.0, -3.0], [0.05; 2], 6.0),
            // `bounds`.
            (BesselJ, [0.25, 0.5], [5.0, 5.0], [0.0, 2.0], 20.0),
            (BesselJ, [0.25, -3.0], [-5.0, 4.0], [0.0, 2.0], 50.0),
            (BesselY, [0.25, 3.0], [-5.0, 4.0], [0.0, 2.0], 50.0),
            (BesselY, [0.25, -3.0], [-5.0, 4.0], [0.0, 2.0], 50.0),
            (BesselK, [3.0, 3.0], [5.0, 5.0], [1.0, 2.0], 15.0),
            (BesselK, [9.0, 1.0], [-3.0, 1.5], [0.0, 1.0], 100.0),
            (BesselK, [-9.0, 1.0], [-3.0, 1.5], [0.0, 1.0], 100.0),
            (BesselY, [3.0, 3.0], [-5.0, 5.0], [0.0, 2.0], 20.0),
            (BesselY, [1.0, 4.0], [-3.0, 0.75], [0.0, 0.5], 100.0),
        ] {
            let bounds = |n: Complex, z: Complex| eval(f, n, z).map(|x| hull(&x));
            let ys = bounds(rect(n, [r_n; 2]), rect(z, [r_z; 2]));
            let ranges = samples(n, r_n)
                .into_iter()
                .cartesian_product(samples(z, r_z))
                .map(|(n, z)| bounds(n, z).map(|x| i(x.mid())))
                .reduce(|x, y| from_fn(|k| x[k].convex_hull(y[k])))
                .unwrap();
            for (y, range) in ys.into_iter().zip(ranges) {
                assert!(range.subset(y), "{f:?}, {n:?}, {z:?}: {y:?}, {range:?}");
                let ratio = y.wid() / range.wid();
                assert!(ratio < max_ratio, "{f:?}, {n:?}, {z:?}: {ratio}");
            }
        }
    }

    #[test]
    fn bessel_extreme_arguments() {
        let xs = [
            i(0.0),
            i(1.0),
            i(5e-324),
            i(-2.5),
            i(1e6),
            i(f64::MAX),
            const_interval!(-5e-324, 0.0),
            const_interval!(-3.0, 1e8),
            const_interval!(f64::MAX, f64::INFINITY),
            const_interval!(f64::NEG_INFINITY, f64::MIN),
            Interval::ENTIRE,
        ];
        let zs = xs
            .into_iter()
            .cartesian_product(xs)
            .map(|(x, y)| Complex::new(x, y))
            .collect_vec();
        for f in [BesselI, BesselJ, BesselK, BesselY] {
            for (&n, &z) in zs.iter().cartesian_product(&zs) {
                let is_defined =
                    z != Complex::ZERO || values_at_zero(f, n).iter().any(|y| !y.is_empty());
                for w in eval(f, n, z) {
                    assert_eq!(!w.is_empty(), is_defined, "{f:?}, {n:?}, {z:?}: {w:?}");
                }
            }
        }

        // `ln_bound` does not find a bound around z.
        for (f, z) in [
            (BesselK, number(1.2e-153, 4.8e-153)),
            (BesselY, number(4.8e-153, 1.2e-153)),
        ] {
            let [_, _, abs] = eval(f, number(18.25, 0.0), z);
            assert!(hull(&abs).inf() > 1e308, "{f:?}: {abs:?}");
        }
    }

    #[test]
    fn bessel_real() {
        for (f, n, x, expected, tol) in [
            (
                BesselI,
                const_interval!(-0.75, -0.25),
                const_interval!(0.5, 1.0),
                const_interval!(0.9173659905881458, 1.3177528951478926),
                10.0,
            ),
            (
                BesselI,
                const_interval!(0.25, 0.5),
                const_interval!(0.5, 1.0),
                const_interval!(0.5879930867904163, 1.123851871670946),
                1e-12,
            ),
            (
                BesselI,
                const_interval!(0.25, INF),
                const_interval!(0.0, 1.0),
                const_interval!(0.0, 1.123851871670946),
                1e-12,
            ),
            (
                BesselK,
                const_interval!(-0.5, 0.25),
                const_interval!(1.0, INF),
                const_interval!(0.0, 0.46106850444789454),
                1e-12,
            ),
            (
                BesselJ,
                const_interval!(0.25, 300.0),
                const_interval!(0.0, INF),
                const_interval!(-1.0, 1.0),
                0.0,
            ),
            // Jₙ(x) and Yₙ(x) are monotone for x ≤ n.
            (
                BesselJ,
                const_interval!(5.25, 8.25),
                const_interval!(1.0, 4.0),
                const_interval!(4.626282410744713e-8, 0.10516652147142447),
                1e-12,
            ),
            (
                BesselY,
                const_interval!(5.25, 8.25),
                const_interval!(1.0, 4.0),
                const_interval!(-840288.0279388799, -0.9108141367998776),
                1e-6,
            ),
            // Yₙ(x) increases with x if it is small, and tends to -∞ as x → 0.
            (
                BesselY,
                i(0.75),
                const_interval!(0.0, 0.5),
                const_interval!(-INF, -1.2053843597735228),
                1e-12,
            ),
            (
                BesselY,
                const_interval!(0.25, 0.75),
                const_interval!(0.0, 0.5),
                const_interval!(-INF, -0.756843545694496),
                0.1,
            ),
            (
                BesselY,
                const_interval!(-0.8, -0.75),
                const_interval!(5.0, 5.5),
                const_interval!(-0.2711720489227962, -0.0933290631280364),
                0.2,
            ),
            // Yₙ(x) has a local maximum.
            (
                BesselY,
                i(0.25),
                const_interval!(0.5, 10.0),
                const_interval!(-0.756843545694496, 0.4837176297076389),
                0.1,
            ),
            // Yₙ(x) tends to +∞ or -∞ as x → 0 for n < 0.
            (
                BesselY,
                const_interval!(-1.49, -1.4),
                const_interval!(0.0, 0.01),
                const_interval!(23.7622232292365, INF),
                10.0,
            ),
            (
                BesselY,
                const_interval!(-1.6, -1.51),
                const_interval!(0.0, 0.01),
                const_interval!(-INF, -26.4382625171359),
                1.0,
            ),
        ] {
            let y = hull(&eval_real(f, n, x));
            let wid = (expected.inf() - y.inf()).max(y.sup() - expected.sup());
            assert!(
                expected.subset(y) && wid <= tol,
                "{f:?}, {n:?}, {x:?}: {y:?}"
            );
        }
        for f in [BesselI, BesselJ, BesselK, BesselY] {
            let [_, im, _] = eval(f, number(0.25, 0.0), number(2.0, 0.0));
            assert_eq!(hull(&im), I_ZERO, "{f:?}");
        }
        // Yₙ(x) is undefined for x < 0.
        for (x, is_empty) in [
            (const_interval!(-2.0, -1.0), true),
            (const_interval!(-2.0, 1.0), false),
        ] {
            let y = eval_real(BesselY, i(0.25), x);
            assert_eq!(y.is_empty(), is_empty);
            assert_eq!(y.decoration(), Decoration::Trv);
        }
    }

    #[test]
    fn bessel_singular_points() {
        // The branch cut.
        let around = |x: f64| interval!(x - 0.001, x + 0.001).unwrap();
        let [third, one] = [1.0 / 3.0, 1.0].map(|n| number(n, 0.0));
        for (f, n, z, dec) in [
            (BesselJ, third, [around(-2.0), around(0.0)], Decoration::Def),
            (BesselJ, third, [around(-2.0), i(0.0)], Decoration::Dac),
            (BesselJ, one, [around(-2.0), around(0.0)], Decoration::Com),
            (BesselJ, third, [around(2.0), around(0.0)], Decoration::Com),
            (BesselK, one, [around(-2.0), around(0.0)], Decoration::Def),
        ] {
            for w in eval(f, n, Complex::new(z[0], z[1])) {
                assert_eq!(w.decoration(), dec, "{f:?}, {n:?}, {z:?}");
            }
        }

        // The limits from below and above the branch cut are separated.
        for im in [around(0.0), const_interval!(-5e-324, 5e-324)] {
            let [_, w, _] = eval(BesselK, number(0.0, 0.0), Complex::new(i(-2.0), im));
            assert_eq!(w.len(), 2);
            for x in [-7.161528439050256, 7.161528439050256] {
                assert!(
                    w.iter().any(|w| w.x.contains(x) && w.x.wid() < 0.1),
                    "{w:?}"
                );
            }
        }

        // So are the limits from both sides of 0 on the real and imaginary axes.
        for (z, limits) in [
            (Complex::new(around(0.0), I_ZERO), [-PI, 0.0]),
            (Complex::new(I_ZERO, around(0.0)), [-FRAC_PI_2, FRAC_PI_2]),
        ] {
            let [_, w, _] = eval(BesselK, number(0.0, 0.0), z);
            for x in limits {
                let is_separated = w.iter().any(|w| w.x.contains(x) && w.x.wid() < 0.1);
                assert!(is_separated, "{z:?}: {w:?}");
            }
        }

        // |fₙ(z)| → ∞ as z → 0.
        let z = rect([0.0; 2], [0.001; 2]);
        for (f, n, min) in [
            (BesselI, [-0.5, 1.0], 3.1),
            (BesselJ, [-1.25, 0.0], 1700.0),
            (BesselK, [0.0, 0.0], 6.6),
            (BesselK, [0.25, 0.0], 9.5),
            (BesselK, [3.0, 0.0], 2.8e9),
            (BesselY, [0.0, 0.0], 4.2),
            (BesselY, [2.0, 0.0], 6.3e5),
        ] {
            let [_, _, abs] = eval(f, number(n[0], n[1]), z);
            assert!(hull(&abs).inf() > min, "{f:?}, {n:?}: {abs:?}");
        }
        // |K₁⸝₃(z) - c z⁻¹ᐟ³| is small for some c > 0.
        let [re, _, _] = eval(BesselK, third, z);
        assert!(hull(&re).inf() > 7.0, "{re:?}");
    }

    #[test]
    fn bessel_unbounded() {
        for (f, n, z, sup) in [
            (
                BesselK,
                number(0.5, 1.0),
                Complex::new(const_interval!(10.0, INF), Interval::ENTIRE),
                1e-4,
            ),
            (
                BesselJ,
                number(0.25, 0.0),
                Complex::new(const_interval!(100.0, INF), i(0.0)),
                0.08,
            ),
            (
                BesselY,
                number(0.25, 0.0),
                Complex::new(const_interval!(100.0, INF), i(0.0)),
                0.08,
            ),
            (
                BesselI,
                number(0.25, 0.0),
                Complex::new(i(0.0), const_interval!(10.0, INF)),
                2.1,
            ),
        ] {
            let [_, _, abs] = eval(f, n, z);
            assert!(hull(&abs).sup() < sup, "{f:?}, {n:?}, {z:?}: {abs:?}");
        }

        let y = const_interval!(1.0, 2.0);
        for (f, n, z) in [
            // `large_argument`.
            (
                BesselI,
                number(0.5, 1.0),
                Complex::new(const_interval!(100.0, INF), y),
            ),
            // `large_order`.
            (
                BesselJ,
                Complex::new(const_interval!(-INF, -200.0), y),
                number(5.0, 0.0),
            ),
            (
                BesselK,
                Complex::new(const_interval!(200.0, INF), i(0.0)),
                rect([0.0; 2], [5.0; 2]),
            ),
        ] {
            let [_, _, abs] = eval(f, n, z);
            assert!(hull(&abs).inf() > 1e40, "{f:?}, {n:?}, {z:?}: {abs:?}");
        }
    }

    #[test]
    fn bessel_values() {
        for (f, n, z, re, im) in [
            // `power_series`.
            (
                BesselJ,
                [1.5, 2.0],
                [0.5, -1.0],
                -1.878718844686389,
                7.286466160735526,
            ),
            (
                BesselI,
                [-2.25, 1.0],
                [-0.75, 0.5],
                -0.039125560797639666,
                -1.3469264255054942,
            ),
            (
                BesselJ,
                [0.3333333333333333, 0.0],
                [-1.0, 0.0],
                0.3654382010847241,
                0.632957531305314,
            ),
            (
                BesselI,
                [200.5, -50.0],
                [12.0, 9.0],
                5.226373723704348e-185,
                -1.0031329133938282e-184,
            ),
            // `expansion`.
            (
                BesselJ,
                [0.5, 1.0],
                [8.0, -3.0],
                12.286077466634438,
                3.150937130123517,
            ),
            (
                BesselI,
                [-3.25, 2.0],
                [6.0, 7.0],
                39.42917454927366,
                65.18721312191752,
            ),
            (
                BesselK,
                [0.0, 0.0],
                [3.0, 4.0],
                -0.007239051213570155,
                0.026510418350267677,
            ),
            (
                BesselK,
                [2.0, 30.0],
                [5.0, 1.0],
                -1.8650018047957562e-17,
                3.193159481442635e-17,
            ),
            (
                BesselY,
                [-1.5, -2.0],
                [9.0, 0.5],
                -6.163999918826269,
                -3.43888705357549,
            ),
            (
                BesselY,
                [40.0, 0.0],
                [20.0, 10.0],
                48019.24871277607,
                -6794.456704477479,
            ),
            // The left half-plane.
            (
                BesselJ,
                [0.25, 1.0],
                [-9.0, 2.0],
                -0.1415028225685074,
                0.13906408461451866,
            ),
            (
                BesselI,
                [2.75, -1.0],
                [-4.0, -5.0],
                -0.3887107740169761,
                0.10262959525270236,
            ),
            (
                BesselK,
                [0.25, 1.0],
                [-4.0, 0.5],
                -19.007365439516708,
                -36.322307123594435,
            ),
            (
                BesselK,
                [0.25, 8.0],
                [-1.0, 15.0],
                0.4196862299494821,
                -0.9856736813935519,
            ),
            (
                BesselK,
                [-2.0, 3.0],
                [-3.0, -6.0],
                20.5010206547731,
                16.794325146401764,
            ),
            (
                BesselY,
                [0.25, 1.0],
                [-4.0, 5.0],
                3.7098608649910134,
                -3.49228837477591,
            ),
            (
                BesselY,
                [1.0, -2.0],
                [-7.0, -0.5],
                5.02624449103244,
                -1.9486514306349743,
            ),
            (
                BesselY,
                [0.25, 0.0],
                [-1e6, 1.0],
                0.0004319100937599071,
                0.0009079255346638157,
            ),
            // On the branch cut.
            (
                BesselK,
                [0.0, 0.0],
                [-2.0, 0.0],
                0.11389387274953344,
                -7.161528439050256,
            ),
            (
                BesselY,
                [0.25, 0.0],
                [-9.0, 0.0],
                0.18778723377945455,
                -0.1718414318590245,
            ),
            (BesselJ, [0.5, 0.0], [-5.0, 0.0], 0.0, -0.3421679847981618),
            // fₙ(z) is entire.
            (BesselJ, [-3.0, 0.0], [-9.0, 0.0], -0.18093519033665684, 0.0),
            (
                BesselI,
                [2.0, 0.0],
                [-3.0, 4.0],
                -2.1661684556487817,
                1.9383611827951788,
            ),
            // n is a negative half-integer.
            (
                BesselY,
                [-2.5, 0.0],
                [1.0, 2.0],
                -0.39451722589398724,
                0.2976282299029387,
            ),
            (
                BesselJ,
                [-1.5, 0.0],
                [0.5, -2.0],
                -1.088951974973114,
                0.15414234262851,
            ),
        ] {
            let ys = eval(f, number(n[0], n[1]), number(z[0], z[1]));
            let abs = f64::hypot(re, im);
            for (y, expected) in ys.iter().zip([re, im, abs]) {
                let y = hull(y);
                assert!(y.contains(expected), "{f:?}, {n:?}, {z:?}: {y:?}");
                assert!(y.wid() < 1e-11 * abs, "{f:?}, {n:?}, {z:?}: {y:?}");
            }
        }
    }

    #[test]
    fn bessel_vanishing_parts() {
        let [left, right, both] =
            [(-2.0, -1.0), (1.0, 2.0), (-1.0, 2.0)].map(|(a, b)| interval!(a, b).unwrap());
        for (f, n, z, part) in [
            (BesselI, [1.5, 0.0], [left, I_ZERO], ComplexPart::Re),
            (BesselI, [2.0, 0.0], [I_ZERO, both], ComplexPart::Im),
            (BesselJ, [-3.0, 0.0], [I_ZERO, both], ComplexPart::Re),
            (BesselK, [0.0, 3.0], [right, I_ZERO], ComplexPart::Im),
            (BesselY, [-0.5, 0.0], [left, I_ZERO], ComplexPart::Re),
        ] {
            let [re, im, _] = eval(f, number(n[0], n[1]), Complex::new(z[0], z[1]));
            let (x, y) = if part == ComplexPart::Re {
                (re, im)
            } else {
                (im, re)
            };
            assert_eq!(hull(&x), I_ZERO, "{f:?}, {n:?}, {z:?}");
            assert_ne!(hull(&y), I_ZERO, "{f:?}, {n:?}, {z:?}");
        }
        // Re(J₋₁⸝₂(z)) is undefined at z = 0.
        let [re, _, _] = eval(
            BesselJ,
            number(-0.5, 0.0),
            Complex::new(const_interval!(-1.0, 0.0), I_ZERO),
        );
        assert_eq!((hull(&re), re.decoration()), (I_ZERO, Decoration::Trv));
        // Im(Y₂(z)) → 0 as z → 0 on the imaginary axis, whereas Re(Y₂(z)) → ∞.
        let z = Complex::new(I_ZERO, const_interval!(0.0, 0.001));
        let [_, im, _] = eval(BesselY, number(2.0, 0.0), z);
        assert!(hull(&im).mag() < 1e-3, "{im:?}");
    }
}
