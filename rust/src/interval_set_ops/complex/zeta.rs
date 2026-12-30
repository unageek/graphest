//! The Hurwitz zeta function ζ(s, a) for complex s and a.
//!
//! It is evaluated over a box in four steps. For s = 0, -1, -2, …, [`fn@bernoulli`] replaces
//! steps 2 to 4 unless |s| is large.
//!
//! 1. [`split`] divides the box at the discontinuities of ζ.
//! 2. [`hurwitz_zeta`] separates the terms that are unbounded near the singular points:
//!    ζ(s, a) = z⁻ˢ + 1 / (s - 1) + r, where z is the one of a, a + 1, … closest to 0.
//! 3. [`regular_part`] reduces r to ζ(s, a + n), where Re(a) + n ≥ 1/2, and a sum of powers.
//! 4. [`right_half`] evaluates ζ(s, a) for Re(a) ≥ 1/2 by [`fn@euler_maclaurin`]. If Re(s) is
//!    negative and the result is not tight, [`fn@fourier`], [`fn@quadrature`],
//!    and [`hurwitz_zeta_on_tiny_box`] are also used. The last one uses the value of ζ given
//!    by Arb. The others calculate a finite sum and a bound of its error.
//!
//! If the sums in steps 3 and 4 can be much larger than ζ(s, a), [`lipschitz`], which reduces
//! ζ(s, a) to ζ(s, 1 - a), is used instead. If Re(s) is less than -8, [`fn@fourier`] is used
//! directly if possible. For wide or unbounded boxes, [`hurwitz_zeta_on_wide_box`]
//! is also used. If a is 1 and |Im(s)| is large, [`fn@riemann_siegel`] is used.
//!
//! The dependency problem is severe for rectangles and disks, so [`TaylorModel`]s are used
//! in [`fn@bernoulli`], in [`lipschitz`], and in steps 3 and 4.

use crate::{
    arb_interval_set_ops::{cached, complex_hurwitz_zeta_at, exp, is_pole_free, Cache},
    ast::ComplexPart,
    interval_set::{Site, TupperIntervalSet},
    interval_set_ops::{
        complex::{
            arithmetic::{part_of, Complex},
            disk::Disk,
            taylor_model::TaylorModel,
            POSITIVE,
        },
        point, I_ONE, I_TWO, I_ZERO,
    },
};
use bernoulli::bernoulli;
use euler_maclaurin::{asymptotic, euler_maclaurin, terms_cancel, terms_increase};
use fourier::{fourier, lipschitz, lipschitz_on_wide_box};
use inari::{interval, Decoration, Interval};
use quadrature::quadrature;
use riemann_siegel::riemann_siegel;
use std::cell::RefCell;

mod bernoulli;
mod euler_maclaurin;
mod fourier;
mod quadrature;
mod riemann_siegel;

impl TupperIntervalSet {
    /// Evaluates ζ(s, a) for real s and a, where s is `self`. It is undefined for a < 0.
    pub fn hurwitz_zeta(&self, a: &Self, site: Option<Site>) -> Self {
        Self::map_n([self, a], site, |[s, a]| {
            let domain = a.intersection(POSITIVE);
            if domain.is_empty() {
                return ([Interval::EMPTY; 3], Decoration::Trv);
            }
            let eval = |a: Interval| {
                let [s, a] = [s, a].map(|x| Complex::new(x, I_ZERO));
                pieces(s, a, ComplexPart::Re)
            };
            let (mut ys, dec) = eval(domain);
            // ∂ζ(s, a)/∂a = -s ζ(s + 1, a) ≤ 0 for s ≥ 0. If the relative change of ζ, which is
            // about max(s, 1) wid(a) / a, is small, `ys` is already tight.
            if s.inf() >= 0.0 && s.sup().max(1.0) * domain.wid() > 0.2 * domain.inf() {
                let [upper, lower] = [domain.inf(), domain.sup()].map(|a| {
                    if a > 0.0 && a < f64::INFINITY {
                        eval(point(a)).0
                    } else {
                        ys
                    }
                });
                for i in 0..3 {
                    let y = interval!(lower[i].inf(), upper[i].sup());
                    ys[i] = ys[i].intersection(y.unwrap_or(ys[i]));
                }
            }
            (ys, if a.inf() < 0.0 { Decoration::Trv } else { dec })
        })
    }

    /// Evaluates `part` of ζ(x + i y, a + i b), where x is `self`.
    ///
    /// For a fixed s ∉ ℤ, the branch cut in a is (-∞, 0), on which ζ(s, a) is continuous from above.
    pub fn hurwitz_zeta_part(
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

/// The maximum number of the terms calculated by [`power_sum`] in [`regular_part`]. For more terms,
/// two evaluations of ζ take less time than the sum.
const MAX_POWER_SUM_TERMS: f64 = 32.0;

/// Returns enclosures of z + w and |z + w| from those of (z, |z|) and (w, |w|).
fn add((z, z_abs): (Complex, Interval), (w, w_abs): (Complex, Interval)) -> (Complex, Interval) {
    // ||z| - |w|| ≤ |z + w| ≤ |z| + |w|.
    let abs = (z_abs - w_abs).abs().convex_hull(z_abs + w_abs);
    (z + w, abs)
}

/// Returns `true` if `s` × `a` contains a singular point with a = 0, -1, -2, ….
fn contains_singular_a(s: Complex, a: Complex) -> bool {
    a.im.contains(0.0) && !is_pole_free(a.re) && s.re.sup() >= 0.0
}

fn decoration(s: Complex, a: Complex) -> Decoration {
    let is_on_cut = a.im.contains(0.0) && a.re.inf() < 0.0 && !is_real_integer(s);
    if s.contains(1.0) || contains_singular_a(s, a) {
        Decoration::Trv
    } else if !is_on_cut {
        Decoration::Com
    } else if a.im.inf() == 0.0 {
        Decoration::Dac
    } else {
        Decoration::Def
    }
}

/// Returns enclosures of ζ(s, a) = ∑ₖ (a + k)⁻ˢ and |ζ(s, a)|, or [`None`] unless Re(`s`) > 1
/// and Re(`a`) ≥ -1. `s` and `a` can be unbounded.
fn dirichlet_series(s: Complex, a: Complex) -> Option<(Complex, Interval)> {
    // ζ(s, a) = a⁻ˢ + ζ(s, b), where b = a + 1.
    let b = a + Complex::ONE;
    if s.re.inf() <= 1.0 || b.re.inf() < 0.0 {
        return None;
    }
    // Let s = σ + i t, and let g(x) = max(|b|, x)^(-σ) max(1, e^(t ph(b))) for x ≥ 0.
    // Since |(b + x)⁻ˢ| ≤ g(x) and g is nonincreasing, |ζ(s, b)| ≤ |b⁻ˢ| + ∫₀^∞ g(x) dx
    //   ≤ (|b|^(-σ) + |b|^(1-σ) (1 + 1 / (σ - 1))) max(1, e^(t ph(b))).
    let ln_b = b.ln();
    let c = s.re - I_ONE;
    let bound = (exp(-s.re * ln_b.re) + exp(-c * ln_b.re) * (I_ONE + c.recip()))
        * exp((s.im * ln_b.im).max(I_ZERO));
    let abs = interval!(0.0, bound.sup()).unwrap();
    Some(add(power(a, s), (Complex::square(abs), abs)))
}

/// Returns `true` if the terms of [`fn@fourier`] for real a decrease rapidly enough for the width
/// of the box.
fn fourier_converges(s: TaylorModel<2>, a: TaylorModel<2>) -> bool {
    // They decrease slowly if Re(s) is close to 0, but the truncation error does not matter much
    // for wide boxes.
    s.center()[0] <= if is_wide(s, a) { -2.0 } else { -8.0 }
}

/// Returns enclosures of ζ(s, a) and |ζ(s, a)|. ζ must be defined at some point in `s` × `a`.
/// Either Re(a) or Im(a) must be nonnegative on it.
fn hurwitz_zeta(s: Complex, a: Complex) -> (Complex, Interval) {
    thread_local! {
        static CACHE: Cache<[Complex; 2], (Complex, Interval)> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, [s, a], || hurwitz_zeta_impl(s, a))
}

fn hurwitz_zeta_impl(s: Complex, a: Complex) -> (Complex, Interval) {
    let [s_model, a_model] = TaylorModel::variables([s, a]);
    // |a|², which appears in the radii of disks, must not overflow.
    let is_a_moderate = a.abs().sup() <= 1e100;
    if is_a_moderate {
        // If the polynomial overflows, `hurwitz_zeta_on_wide_box` can still bound |ζ| from below.
        if let Some(w) = bernoulli(s, a_model).filter(TaylorModel::is_bounded) {
            let w = w.eval([s, a]);
            return (w, w.abs());
        }
    }

    // ζ(s, a) = z⁻ˢ + 1 / (s - 1) + r, where z = a + n - 1. If Re(a) ≥ 1/2 at the center, n is 0,
    // and z⁻ˢ is included in r. 1 / (s - 1) is also included in r unless s is near 1.
    // If |(s - 1) log(a)| is large, |r| can be much larger than |ζ(s, a)|, so 1 / (s - 1) is separated
    // only if the box is too close to s = 1 for its width.
    let n = (0.5 - a.re.mid()).ceil().max(0.0);
    let w = s - Complex::ONE;
    let (min, max) = (w.abs().inf(), w.abs().sup());
    let deflate = max <= 1.0 && (min < 0.5 * max || max * a.abs().sup().ln() <= 4.0);

    // n must be at most 2^52, since 1/2 - Re(a) can be rounded to a wrong integer otherwise.
    // |s|⁴⁸, which appears in `euler_maclaurin`, must not overflow.
    let has_models = is_a_moderate && s.abs().sup() <= 1e6 && n <= 4503599627370496.0;

    let mut bounds = hurwitz_zeta_on_wide_box(s, a);
    let target = target_error(s_model, a_model);
    // A few terms of the Fourier series are enough if Re(s) is this small. If Re(a) is large,
    // the Euler–Maclaurin formula takes less time, but it is not applicable for Re(s) ≤ -46.
    let max_sigma = if a_model.center()[0] <= 4.0 {
        -8.0
    } else {
        -45.0
    };
    if has_models && s.re.sup() < max_sigma {
        // The factor eˡ is multiplied last, so that the signs are known even if it overflows.
        let f = fourier(s_model, a_model, a, target);
        if let Some((f, l)) = f.filter(|(f, _)| f.is_bounded()) {
            let f = f.eval([s, a]);
            let scale = exp(point(l));
            let w = Complex::new(f.re * scale, f.im * scale);
            let (w, abs) = intersection(bounds, (w, f.abs() * scale));
            return (w, abs.intersection(w.abs()));
        }
    }
    // `fourier` takes much less time than `riemann_siegel`.
    if a == Complex::ONE && !(has_models && fourier_converges(s_model, a_model)) {
        if let Some(w) = riemann_siegel(s) {
            let (w, abs) = intersection(bounds, (w, w.abs()));
            return (w, abs.intersection(w.abs()));
        }
    }

    // Unless Im(s) and Im(a) have the same sign, |ζ(s, a)| can be much smaller than the terms
    // of `regular_part` if n > 0 or the terms of `euler_maclaurin` increase. In the latter case,
    // `lipschitz` does not help if Im(s) = 0, since the terms for 1 - a increase as much.
    // If n is large, `regular_part` takes more time than `lipschitz`.
    let cancels = || {
        let [_, t] = s_model.center();
        n > 0.0 && t <= 0.0 || t < 0.0 && terms_increase(s_model, a_model, target)
    };
    if has_models && !deflate && (n > MAX_POWER_SUM_TERMS + 1.0 || cancels()) {
        if let Some(f) = lipschitz(s_model, a_model, a) {
            let w = f.eval([s, a]);
            bounds = intersection(bounds, (w, w.abs()));
            // `regular_part` is rarely much tighter if n > 0.
            if n > 0.0 || is_tight(f) {
                let (w, abs) = bounds;
                return (w, abs.intersection(w.abs()));
            }
        }
    }

    let zero = (Complex::ZERO, I_ZERO);
    let z_pow = if n > 0.0 {
        power(Complex::new(a.re + point(n - 1.0), a.im), s)
    } else {
        zero
    };
    let pole = if deflate {
        (w.recip_hull(), w.abs().recip())
    } else {
        zero
    };

    // The models of z⁻ˢ + r and ζ(s, a) give tighter enclosures than the sums of those
    // of the terms, but they do not exist if the box contains a singular point or is wide
    // compared with the distance to it.
    let r = has_models
        .then(|| regular_part(s_model, a_model, a, n, deflate))
        .flatten();
    let sum = if n > 0.0 {
        let z_pow = (a_model + (n - 1.0)).power(s_model);
        r.zip(z_pow).map(|(r, z_pow)| r + z_pow)
    } else {
        r
    };
    let total = deflate
        .then(|| Some(sum? + (s_model - 1.0).recip()?))
        .flatten();
    let [r, sum, total] = [r, sum, total].map(|f| {
        let w = f.map_or(Complex::ENTIRE, |f| f.eval([s, a]));
        (w, w.abs())
    });

    let (w, abs) = [add(add(r, z_pow), pole), add(sum, pole), total, bounds]
        .into_iter()
        .reduce(intersection)
        .unwrap();
    (w, abs.intersection(w.abs()))
}

/// Returns the model of ζ(s, a) given by its value at the center of the box, or [`None`] if the box
/// is wider than about 10⁻¹³ or |Im(s)| is large. It takes less time than [`fn@quadrature`].
/// Re(s) must be negative and Re(a) must be at least 1/2 at the center of the box.
fn hurwitz_zeta_on_tiny_box(s: TaylorModel<2>, a: TaylorModel<2>) -> Option<TaylorModel<2>> {
    const R: f64 = 0.0078125;
    let [[x, y], [u, v]] = [s, a].map(TaylorModel::center);
    let distance = |f: TaylorModel<2>, x: f64, y: f64| (f.range() - Disk::new(x, y, 0.0)).mag();
    let r = distance(s, x, y).max(distance(a, u, v));
    if r > 1e-13 || y.abs() > 1000.0 {
        return None;
    }
    // By the Schwarz lemma, |ζ(s, a) - ζ(s₀, a₀)| ≤ 2 M r / R, where s₀ = x + i y and
    // a₀ = u + i v, if |ζ| ≤ M for |s - s₀| ≤ R and |a - a₀| ≤ R.
    let around = |x: f64, y: f64| Complex::new(point(x), point(y)) + Complex::square(point(R));
    let a_range = around(u, v);
    let [s, a] = TaylorModel::variables([around(x, y), a_range]);
    let m = euler_maclaurin(s, a, a_range.re, false, 1e-6)?
        .range()
        .abs();
    let (re, im) = complex_hurwitz_zeta_at(x, y, u, v);
    let w = Disk::from(Complex::new(re, im)) + Disk::error(I_TWO * m * point(r) / point(R));
    Some(w.into())
}

/// Does the same as [`hurwitz_zeta`] for wide or unbounded boxes. The enclosures are unbounded
/// unless [`asymptotic`], [`dirichlet_series`], or [`lipschitz_on_wide_box`] is applicable.
fn hurwitz_zeta_on_wide_box(s: Complex, a: Complex) -> (Complex, Interval) {
    let w = asymptotic(s, a);
    if let Some(w) = w.filter(|(_, abs)| abs.inf() > 0.0) {
        return w;
    }
    // If |Im(s)| is large, `w` can be much wider than the other enclosures.
    [w, lipschitz_on_wide_box(s, a), dirichlet_series(s, a)]
        .into_iter()
        .flatten()
        .reduce(intersection)
        .unwrap_or((Complex::ENTIRE, Interval::ENTIRE))
}

/// Returns the intersections of the enclosures of z and of those of |z|.
fn intersection(
    (z, z_abs): (Complex, Interval),
    (w, w_abs): (Complex, Interval),
) -> (Complex, Interval) {
    (z.intersection(w), z_abs.intersection(w_abs))
}

fn is_real_integer(z: Complex) -> bool {
    z.im == I_ZERO && z.re.is_singleton() && z.re.inf() % 1.0 == 0.0
}

/// Returns `true` if the error of the model is small compared with its first-order terms
/// or with the function.
fn is_tight(f: TaylorModel<2>) -> bool {
    f.c.rad() < (0.5 * f.linear().rad()).max(1e-12 * f.c.mag())
}

/// Returns `true` if ζ is not defined at any point in `s` × `a`.
fn is_undefined(s: Complex, a: Complex) -> bool {
    [s.re, s.im, a.re, a.im].iter().any(|x| x.is_empty())
        || s == Complex::ONE
        || is_real_integer(a) && a.re.inf() <= 0.0 && s.re.inf() >= 0.0
}

/// Returns `true` if the box is so wide that a truncation error of about 1e-6 does not matter.
fn is_wide(s: TaylorModel<2>, a: TaylorModel<2>) -> bool {
    (s.linear() + a.linear()).rad() > 1e-6
}

/// Returns `part` of ζ(s, a) and its decoration in the form for [`TupperIntervalSet::map_n`].
fn pieces(s: Complex, a: Complex, part: ComplexPart) -> ([Interval; 3], Decoration) {
    if is_undefined(s, a) {
        return ([Interval::EMPTY; 3], Decoration::Trv);
    }
    let [y0, y1] = split(s, a).map(|(s, a)| {
        if is_undefined(s, a) {
            return Interval::EMPTY;
        }
        // ζ(conj(s), conj(a)) = conj(ζ(s, a)) unless a is on the branch cut.
        let is_reflected = a.im.inf() < 0.0;
        let (mut w, mut abs) = if is_reflected {
            hurwitz_zeta(s.conj(), a.conj())
        } else {
            hurwitz_zeta(s, a)
        };
        if s.im == I_ZERO && a.im == I_ZERO && (a.re.inf() >= 0.0 || is_real_integer(s)) {
            w.im = I_ZERO;
            abs = abs.intersection(w.re.abs());
        }
        if is_reflected {
            w = w.conj();
        }
        part_of((w, abs), part)
    });
    ([y0, y1, Interval::EMPTY], decoration(s, a))
}

/// Returns enclosures of z⁻ˢ and |z⁻ˢ|, where 0⁻ˢ = 0.
fn power(z: Complex, s: Complex) -> (Complex, Interval) {
    if z == Complex::ZERO {
        return (Complex::ZERO, I_ZERO);
    }
    let t = -(s * z.ln());
    (t.exp(), exp(t.re))
}

/// Returns the model of ∑ₖ (a + k)⁻ˢ for k = 0, …, `n` - 1.
fn power_sum(s: TaylorModel<2>, a: TaylorModel<2>, n: f64) -> Option<TaylorModel<2>> {
    (0..n as u32).try_fold(TaylorModel::from(0.0), |sum, k| {
        Some(sum + (a + f64::from(k)).power(s)?)
    })
}

/// Returns the model of ζ(s, a) if `n` is 0, or that of ζ(s, a) - (a + n - 1)⁻ˢ otherwise.
/// If `deflate` is `true`, 1 / (s - 1) is subtracted from it. Returns [`None`] if the box is
/// too wide. `a_range` is the range of a, and Re(a) + n must be at least 1/2 at the center
/// of the box. Either Re(a) or Im(a) must be nonnegative on the box.
fn regular_part(
    s: TaylorModel<2>,
    a: TaylorModel<2>,
    a_range: Complex,
    n: f64,
    deflate: bool,
) -> Option<TaylorModel<2>> {
    let shift = |n: f64| Complex::ONE * point(n);

    // ζ(s, a) = ∑ₖ (a + k)⁻ˢ + ζ(s, a + n) for k = 0, …, n - 1. The term for k = n - 1 is omitted.
    let w = right_half(s, a + n, a_range + shift(n), deflate)?;
    let sum = if n - 1.0 <= MAX_POWER_SUM_TERMS {
        power_sum(s, a, (n - 1.0).max(0.0))?
    } else {
        // Im(a) ≥ 0 since Re(a) can be negative. Therefore, (a + k)⁻ˢ = e^(-πi s) (-a - k)⁻ˢ, and
        // the sum is e^(-πi s) (ζ(s, 2 - a - n) - ζ(s, 1 - a)).
        let b = -a + 1.0;
        let b_range = Complex::ONE - a_range;
        let z0 = right_half(s, b + (1.0 - n), b_range + shift(1.0 - n), deflate)?;
        let z1 = right_half(s, b, b_range, deflate)?;
        let i_pi = Disk::from(Complex::I * Interval::PI);
        (s * -i_pi).exp() * (z0 - z1)
    };
    Some(sum + w)
}

/// Returns an enclosure of ζ over `x`, which must not contain 1.
pub(crate) fn riemann_zeta(x: Interval) -> Interval {
    hurwitz_zeta(Complex::new(x, I_ZERO), Complex::ONE).0.re
}

/// Returns the model of ζ(s, a), or that of ζ(s, a) - 1/(s - 1) if `deflate` is `true`.
/// Returns [`None`] if the box is too wide or |s| is too large. `a_range` is the range of a,
/// whose real part must be at least 1/2 at the center of the box.
fn right_half(
    s: TaylorModel<2>,
    a: TaylorModel<2>,
    a_range: Complex,
    deflate: bool,
) -> Option<TaylorModel<2>> {
    let target = target_error(s, a);
    let w = euler_maclaurin(s, a, a_range.re, deflate, target);
    let [sigma, _] = s.center();
    if deflate || sigma >= -1.0 {
        return w;
    }

    // If Re(s) is negative, the cancellation in the Euler–Maclaurin formula can be severe.
    if w.is_some_and(is_tight) {
        return w;
    }
    let tighter = |v: Option<TaylorModel<2>>, w: Option<TaylorModel<2>>| {
        [v, w]
            .into_iter()
            .flatten()
            .filter(TaylorModel::is_bounded)
            .min_by(|v, w| v.range().rad().total_cmp(&w.range().rad()))
    };
    let v = (a_range.im != I_ZERO || fourier_converges(s, a))
        .then(|| fourier(s, a, a_range, target))
        .flatten()
        .map(|(f, l)| f * Disk::from(Complex::ONE * exp(point(l))))
        .or_else(|| hurwitz_zeta_on_tiny_box(s, a));
    let w = tighter(w, v);
    // The integral takes the most time. It is rarely tighter than the Fourier series for wide boxes
    // or than the Euler–Maclaurin formula if its terms do not cancel.
    if is_wide(s, a) && v.is_some()
        || w.is_some_and(|w| is_tight(w) || !terms_cancel(w, s, a, target))
    {
        return w;
    }
    tighter(w, quadrature(s, a, target))
}

/// Divides `s` × `a` into two boxes at the branch cut in a or at a singular point.
/// One of them can be empty.
fn split(s: Complex, a: Complex) -> [(Complex, Complex); 2] {
    let split = |x: Interval, p: f64| {
        [(f64::NEG_INFINITY, p), (p, f64::INFINITY)]
            .map(|(a, b)| x.intersection(interval!(a, b).unwrap()))
    };
    // On the lines through s = 1 and on the real axis in a, the parts of ζ(s, a) can approach -∞
    // on one side of a singular point and +∞ on the other.
    if a.re.inf() < 0.0 && a.im.inf() < 0.0 {
        split(a.im, 0.0).map(|y| (s, Complex::new(a.re, y)))
    } else if s.contains(1.0) && s.im == I_ZERO {
        split(s.re, 1.0).map(|x| (Complex::new(x, s.im), a))
    } else if s.contains(1.0) && s.re == I_ONE {
        split(s.im, 0.0).map(|y| (Complex::new(s.re, y), a))
    } else if a.im == I_ZERO && a.re.inf() < 0.0 && contains_singular_a(s, a) {
        let pole = a.re.sup().min(0.0).floor();
        split(a.re, pole).map(|x| (s, Complex::new(x, a.im)))
    } else {
        [(s, a), (Complex::EMPTY, Complex::EMPTY)]
    }
}

/// Returns the truncation error of a sum to aim for over the box of `s` and `a`,
/// relative to its terms.
fn target_error(s: TaylorModel<2>, a: TaylorModel<2>) -> f64 {
    let rad = (s.linear() + a.linear()).rad();
    // The error need not be much smaller than that of the models, which is proportional to `rad`²,
    // or the linear terms, which are proportional to `rad`.
    (rad * rad.max(1e-3)).clamp(1e-17, 1e-2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{im, number, re, rect, samples, set};
    use inari::const_interval;
    use itertools::Itertools;

    const INF: f64 = f64::INFINITY;

    /// Evaluates the real part, the imaginary part, and the absolute value of ζ(s, a).
    fn eval(s: Complex, a: Complex) -> [TupperIntervalSet; 3] {
        let [x, y, a, b] = [s.re, s.im, a.re, a.im].map(set);
        [ComplexPart::Re, ComplexPart::Im, ComplexPart::Abs]
            .map(|part| x.hurwitz_zeta_part(&y, &a, &b, None, part))
    }

    #[test]
    fn hurwitz_zeta_bounds() {
        for (s, a, r, max_ratio) in [
            ([2.5, 3.0], [0.75, 1.0], 0.05, 1.5),
            ([0.5, 30.0], [0.25, 0.0], 0.01, 1.5),
            // Near the pole.
            ([1.1, 0.05], [0.75, 0.5], 0.05, 1.5),
            ([1.4375, 0.625], [5.25, 0.5], 0.01, 1.5),
            // |(s - 1) log(a)| is large.
            ([0.8, 0.0], [1e6, 1.0], 0.15, 5.0),
            ([1.25, 0.5], [-99999.5, 0.5], 0.01, 2.0),
            ([-5.5, 2.0], [0.375, 0.5], 0.01, 1.5),
            ([-5.5, 40.0], [0.375, 0.5], 0.01, 3.0),
            // As narrow as a few ulps.
            ([-5.5, 2.0], [0.375, 0.5], 2e-15, 30.0),
            ([0.5, 1.0], [-1.0, 0.125], 0.05, 4.0),
            ([0.5, 1.0], [-40.25, 0.375], 0.05, 2.5),
            // Im(a) < 0, |a| < 8, and |1 - a| > 8.
            ([-0.5, 1.0], [0.0625, -7.97], 0.01, 1.5),
            // Lipschitz's formula is tight only for the first two of these.
            ([-2.5, -5.0], [-4.5, 0.75], 0.02, 1.5),
            ([12.5, 0.0], [-9.875, 7.25], 0.01, 1.5),
            ([1.1, -0.05], [-2.5, 0.5], 0.05, 1.5),
            ([20.5, -5.0], [-2.5, 0.5], 0.01, 1.5),
            ([-29.0, 90.425], [-35.5, 34.61], 0.001, 1.5),
            // Re(s) + 2m - 2 is close to 0 in the Euler–Maclaurin formula.
            ([-45.64, -11.45], [20.0, 21.0], 0.01, 1.5),
            // The terms increase in the Euler–Maclaurin formula.
            ([11.94, -24.35], [1.53, 6.04], 0.01, 2.5),
            ([0.5, -53.0], [2.25, 14.0], 0.01, 2.5),
        ] {
            let (w, abs) = hurwitz_zeta(rect(s, [r; 2]), rect(a, [r; 2]));
            let (w_range, abs_range) = samples(s, r)
                .into_iter()
                .cartesian_product(samples(a, r))
                .map(|(s, a)| hurwitz_zeta(s, a))
                .fold((Complex::EMPTY, Interval::EMPTY), |(v, r), (w, abs)| {
                    (v.convex_hull(w.mid()), r.convex_hull(point(abs.mid())))
                });
            for (w, range) in [(w.re, w_range.re), (w.im, w_range.im), (abs, abs_range)] {
                assert!(range.subset(w), "{s:?}, {a:?}: {w:?}, {range:?}");
                let ratio = w.wid() / range.wid();
                assert!(ratio < max_ratio, "{s:?}, {a:?}: {ratio}");
            }
        }
    }

    #[test]
    fn hurwitz_zeta_extreme_arguments() {
        let xs = [
            point(0.0),
            point(5e-324),
            point(-2.0),
            point(171.5),
            point(-1e160),
            point(f64::MAX),
            const_interval!(-1e-20, 1e-300),
            const_interval!(-3.0, 1e8),
            const_interval!(-1e200, 1e200),
            const_interval!(f64::MAX, f64::INFINITY),
            const_interval!(f64::NEG_INFINITY, f64::MIN),
            Interval::ENTIRE,
        ];
        let zs = xs
            .into_iter()
            .cartesian_product(xs)
            .map(|(x, y)| Complex::new(x, y))
            .collect_vec();
        for (&s, &a) in zs
            .iter()
            .cartesian_product(zs.iter().chain([&Complex::ONE]))
        {
            let is_defined =
                a.im != I_ZERO || !a.re.is_singleton() || is_pole_free(a.re) || s.re.inf() < 0.0;
            for w in eval(s, a) {
                assert_eq!(!w.is_empty(), is_defined, "{s:?}, {a:?}: {w:?}");
            }
        }

        // The integers near Re(a) + 1 are not representable.
        let [re, _, _] = eval(number(8.0, 0.0), number(-9007199254741054.0, 0.5));
        assert!(re.iter().any(|x| x.x.contains(255.30701333656105)));
    }

    #[test]
    fn hurwitz_zeta_real() {
        let test = |s: Interval, a: Interval, expected: Interval, tol: f64| {
            let y = set(s).hurwitz_zeta(&set(a), None);
            let y = y.iter().fold(Interval::EMPTY, |x, y| x.convex_hull(y.x));
            let wid = (expected.inf() - y.inf()).max(y.sup() - expected.sup());
            assert!(expected.subset(y) && wid <= tol, "{s:?}, {a:?}: {y:?}");
        };
        let half = point(0.5);
        test(half, point(0.25), point(0.23996352449563096), 1e-12);
        test(
            point(-2.5),
            point(0.25),
            point(-0.008038096082003843),
            1e-12,
        );
        // ζ(-5/2, a) is not monotonic in a.
        test(
            point(-2.5),
            const_interval!(0.75, 1.25),
            const_interval!(-0.0392880960820, 0.0114372604),
            0.5,
        );
        // The polynomial for s = 0, -1, -2, … is tight.
        test(
            point(-1.0),
            const_interval!(2.0, 3.0),
            const_interval!(-3.0833333333333333, -1.0833333333333335),
            0.3,
        );
        // ζ(s, a) decreases in a for s > 0.
        test(
            point(2.5),
            const_interval!(0.25, 3.0),
            const_interval!(0.1647105619542803, 32.84745195469),
            0.01,
        );
        test(
            half,
            const_interval!(0.25, INF),
            const_interval!(-INF, 0.2399635244),
            0.01,
        );

        let y = set(half).hurwitz_zeta(&set(const_interval!(-2.0, -1.0)), None);
        assert!(y.is_empty());
        let y = set(point(-2.5)).hurwitz_zeta(&set(const_interval!(-1.0, 1.0)), None);
        assert_eq!(y.decoration(), Decoration::Trv);
        let [_, im, _] = eval(number(2.0, 0.0), rect([-1.0, 0.0], [0.1, 0.0]));
        assert!(im.iter().all(|y| y.x == I_ZERO));
        // The sides of the pole are separated.
        let y = set(const_interval!(0.999, 1.001)).hurwitz_zeta(&set(half), None);
        assert!(y.len() == 2 && y.iter().all(|y| y.x.mig() > 900.0));
    }

    #[test]
    fn hurwitz_zeta_singular_points() {
        let around = |x: f64| interval!(x - 0.001, x + 0.001).unwrap();
        let [half, one] = [0.5, 1.0].map(point);
        let s = Complex::new(half, one);

        for (s, a, dec) in [
            (Complex::new(around(1.0), around(0.0)), s, Decoration::Trv),
            (Complex::new(around(1.0), around(0.1)), s, Decoration::Com),
            (s, Complex::new(around(-1.0), around(0.0)), Decoration::Trv),
            (s, Complex::new(around(-1.0), around(0.1)), Decoration::Com),
            (
                Complex::new(const_interval!(-0.001, 0.0), one),
                number(-1.0, 0.0),
                Decoration::Trv,
            ),
            // On the branch cut.
            (s, Complex::new(around(-1.5), around(0.0)), Decoration::Def),
            (s, Complex::new(around(-1.5), I_ZERO), Decoration::Dac),
            // ζ(s, a) is entire in a for s = -2.
            (
                number(-2.0, 0.0),
                rect([-1.0, 0.0], [0.1; 2]),
                Decoration::Com,
            ),
        ] {
            for w in eval(s, a) {
                assert!(!w.is_empty());
                assert_eq!(w.decoration(), dec, "{s:?}, {a:?}");
            }
        }
        for (s, a) in [(Complex::ONE, s), (s, number(-1.0, 0.0))] {
            assert!(eval(s, a).iter().all(|w| w.is_empty()));
        }

        // The limits from above and below the branch cut are separated.
        let [re, im, _] = eval(s, Complex::new(point(-2.5), around(0.0)));
        for (w, above, below) in [
            (re, 2.511917402436712, 0.6617080311786746),
            (im, -51.37931997436407, 0.16268775797861432),
        ] {
            assert_eq!(w.len(), 2);
            for x in [above, below] {
                assert!(w.iter().any(|w| w.x.contains(x) && w.x.wid() < 1.0));
            }
        }

        // |ζ(s, a)| tends to ∞ around the singular points.
        for (s, a) in [
            (Complex::new(around(1.0), around(0.0)), s),
            (number(2.5, 0.0), Complex::new(around(-1.0), around(0.0))),
        ] {
            let [_, _, abs] = eval(s, a);
            assert!(abs.iter().all(|w| w.x.inf() > 100.0));
        }

        // ζ(3, a) approaches -∞ on the left side of a = -1 and +∞ on the right side.
        let [x, zero] = [around(-1.0), I_ZERO].map(set);
        let y = re!(hurwitz_zeta(set(point(3.0)), &zero, &x, &zero, None));
        assert!(y.len() == 2 && y.iter().all(|y| y.x.mig() > 1e8));
        // 1 / (s - 1) approaches ∓i ∞ on the line Re(s) = 1.
        let [y, a, one] = [around(0.0), half, one].map(set);
        let y = im!(hurwitz_zeta(one, &y, &a, &zero, None));
        assert!(y.len() == 2 && y.iter().all(|y| y.x.mig() > 900.0));
    }

    #[test]
    fn hurwitz_zeta_unbounded() {
        let above = |x: f64| interval!(x, INF).unwrap();
        let one = point(1.0);
        for (s, a, sup) in [
            (Complex::new(above(30.0), one), number(2.0, 1.0), 1e-8),
            (number(3.0, 1.0), Complex::new(above(1e3), one), 1e-5),
            (number(3.0, 1.0), Complex::new(one, above(1e3)), 1e-5),
            // The disk of a contains points with Re(a) < 0.
            (
                number(0.5, 3.0),
                Complex::new(point(0.5), const_interval!(8.0, 10.0)),
                200.0,
            ),
            // Im(s) and Im(a) have opposite signs.
            (number(3.0, -1000.0), Complex::new(one, above(1e5)), 1e-9),
            // The box is too wide for Lipschitz's formula.
            (
                Complex::new(const_interval!(-4.0, -2.0), point(-3.75)),
                rect([3.25, 1.5], [0.875, 1.125]),
                1e5,
            ),
            // Re(a) is negative and |Im(a)| is large.
            (number(-3.5, 0.0), rect([0.0, 320.0], [20.0, 20.0]), 1e11),
        ] {
            assert!(hurwitz_zeta(s, a).1.sup() < sup, "{s:?}, {a:?}");
        }
        let s = Complex::new(above(30.0), one);
        assert!(hurwitz_zeta(s, number(0.5, 0.0)).1.inf() > 1e8);
        // The polynomial overflows.
        let a = Complex::new(const_interval!(1e7, 2e7), I_ZERO);
        assert!(hurwitz_zeta(number(-45.0, 0.0), a).1.inf() > 1e300);
        // ζ(s, a) overflows.
        let s = number(-300.5, 0.0);
        assert!(hurwitz_zeta(s, number(0.375, 0.0)).0.re.inf() > 1e308);
        assert!(hurwitz_zeta(s, number(40.375, 0.0)).0.re.sup() < -1e308);
        assert!(hurwitz_zeta(s, number(0.375, 0.25)).0.re.inf() > 1e308);

        // The boxes have one corner at which ζ(s, a) = `re` + i `im`, and |ζ(s, a)| tends to ∞
        // as |a| → ∞.
        let half = point(0.5);
        for (s, a, re, im) in [
            (
                number(-1.5, 0.0),
                Complex::new(above(1e3), I_ZERO),
                -12633303.205219767,
                0.0,
            ),
            (
                number(0.5, 3.0),
                Complex::new(above(1e3), half),
                -9.299015334758632,
                4.680520970885139,
            ),
            (
                number(0.5, 3.0),
                Complex::new(-above(1e3), half),
                -58395.60414782401,
                -115247.65792833272,
            ),
        ] {
            let (w, abs) = hurwitz_zeta(s, a);
            assert!(w.re.contains(re) && w.im.contains(im), "{s:?}, {a:?}");
            let x = f64::hypot(re, im);
            assert!(
                abs.contains(x) && abs.inf() > 0.9 * x,
                "{s:?}, {a:?}: {abs:?}"
            );
        }
    }

    #[test]
    fn hurwitz_zeta_values() {
        for (s, a, re, im) in [
            (
                [2.5, 3.0],
                [0.75, 1.0],
                -9.982427464328964,
                -0.950458382169641,
            ),
            // Near the pole.
            (
                [1.0, 0.0009765625],
                [0.375, 0.0],
                2.7539978253161156,
                -1023.9974827011697,
            ),
            // |(s - 1) log(a)| is large.
            ([0.125, 0.0], [1e6, 0.0], -203231.84366190454, 0.0),
            (
                [0.5, 100.0],
                [1.5, 0.0],
                -0.3407382005808441,
                0.4669371179481085,
            ),
            // The cancellation in the Euler–Maclaurin formula is severe.
            (
                [-5.5, 2.0],
                [0.5, 0.5],
                0.5108896631556656,
                0.4388073708482951,
            ),
            (
                [-5.5, 2.0],
                [0.375, 0.0],
                -0.001402814032893161,
                0.03124118525617353,
            ),
            (
                [-1.5, 1.0],
                [1.0, 0.0],
                0.02783755981481986,
                -0.05278834217306993,
            ),
            (
                [-20.0, 5.0],
                [0.75, 0.0],
                -56270.49373617111,
                -18726.46861447783,
            ),
            (
                [-3.5, 40.0],
                [0.75, 0.0],
                1592.586583035076,
                -173.6308967835629,
            ),
            (
                [-98.7, 3.0],
                [0.5, 0.25],
                2.4760722575327423e78,
                1.9830850763634716e78,
            ),
            // |ζ(s, a)|² overflows.
            (
                [-160.5, 300.0],
                [0.375, 0.0],
                -2.5672098482850427e273,
                1.3197059374306536e272,
            ),
            // Near and on the branch cut.
            (
                [0.5, 1.0],
                [-2.5, 0.5],
                -2.245843121327122,
                -31.544251502544952,
            ),
            (
                [0.5, 1.0],
                [-2.5, -0.5],
                0.03259859043499902,
                0.09684400916149676,
            ),
            (
                [0.5, 1.0],
                [-2.5, 0.0],
                2.511917402436712,
                -51.37931997436407,
            ),
            // The reflection formula.
            (
                [0.5, 1.0],
                [-40.25, 0.25],
                -62.33781111472582,
                114.37050143180973,
            ),
            (
                [-2.5, 1.0],
                [-40.25, 0.25],
                -829643.8754145069,
                -2599770.571254307,
            ),
            // Lipschitz's formula.
            (
                [0.5, 1.0],
                [-40.25, 0.375],
                -64.81312885432632,
                113.37216157052958,
            ),
            // Im(a) < 0.
            (
                [0.5, 1.0],
                [-40.25, -0.25],
                0.22479673341155418,
                -0.3738912400394869,
            ),
            (
                [0.5, -5.0],
                [-2.5, 0.5],
                -0.0355659365509582,
                0.026743417317815748,
            ),
            (
                [-2.5, -5.0],
                [-2.5, 0.5],
                -0.002015677999810861,
                0.02555747648667808,
            ),
            (
                [0.5, -5.0],
                [1.25, 0.5],
                0.0314423227567446,
                0.031977871877612606,
            ),
            // The Riemann–Siegel formula.
            (
                [0.5, 1e5],
                [1.0, 0.0],
                1.0730320148577532,
                5.780848544363504,
            ),
            (
                [0.5, 1e7],
                [1.0, 0.0],
                11.458040610577093,
                -8.643437226836022,
            ),
            // The formula is only for a = 1.
            (
                [3.0, 13000.0],
                [0.5, 0.0],
                5.748811005052681,
                6.099440632450833,
            ),
            // 0⁻ˢ = 0 for Re(s) < 0.
            ([-2.5, 0.0], [-1.0, 0.0], 0.00851692877785033, 1.0),
        ] {
            let [s, a] = [s, a].map(|[x, y]| number(x, y));
            let abs = f64::hypot(re, im);
            for (w, x) in eval(s, a).iter().zip([re, im, abs]) {
                let w = w.iter().next().unwrap().x;
                assert!(
                    w.wid() < 1e-10 * abs && w.contains(x),
                    "{s:?}, {a:?}: {w:?}, {x}"
                );
            }
        }
    }

    #[test]
    fn right_half_deflated() {
        let [s, a] = [-1.5, 1.3].map(TaylorModel::from);
        let w = right_half(s, a, number(1.3, 0.0), true).unwrap().range();
        assert!(w.rad() < 1e-8);
        assert!(Complex::from(w).re.contains(0.2274976722626141));
    }

    #[test]
    fn truncation_errors() {
        let (s, a) = (number(-1.5, 1.0), number(1.0, 0.0));
        let (re, im) = (0.02783755981481986, -0.05278834217306993);
        let [s, a_model] = TaylorModel::variables([s, a]);
        // With such a large target, the truncation errors are much larger than the rounding errors.
        for w in [
            euler_maclaurin(s, a_model, a.re, false, 1.0),
            fourier(s, a_model, a, 1.0).map(|(f, l)| f * l.exp()),
            quadrature(s, a_model, 1.0),
        ] {
            let w = Complex::from(w.unwrap().range());
            assert!(w.re.contains(re) && w.im.contains(im), "{w:?}");
        }
    }
}
