//! The polylogarithm Liₛ(z) for complex s and z.
//!
//! Let μ = log(z) and b = i μ / (2π), so that z = e^(-2πi b); for the branch of the logarithm,
//! see [`exponent`]. Liₛ(z) is evaluated over a box by one of the following:
//!
//! - [`fn@power_series`] if its terms decrease rapidly, i.e., if |z| is small or Re(s) is large.
//! - [`fn@inversion`] if |z| is large. It reduces Liₛ(z) to Liₛ(1/z) and ζ(1 - s, a),
//!   where a = b or 1 - b.
//! - The sum of Γ(1 - s) (-μ)ˢ⁻¹, which is singular at z = 1, and the rest, which is regular there,
//!   otherwise. The rest is given by [`hurwitz_formula`] or [`log_series`]. The latter is used
//!   if s is a constant, if s is near 0, 1, 2, …, where the terms of the former have poles,
//!   or if Re(s) ≥ 6, for which they cancel.
//!
//! These give [`TaylorModel`]s. If the box is wide, [`polylog_on_wide_box`] is also used,
//! and so is [`polylog_by_monotonicity`] for real s and z.

use crate::{
    arb_interval_set_ops::{cached, exp, Cache},
    ast::ComplexPart,
    interval_set::{Site, TupperIntervalSet},
    interval_set_ops::{
        complex::{
            arithmetic::{add, intersection, mul, mul_power, part_of, split_interval, Complex},
            disk::Disk,
            taylor_model::{target_error, TaylorModel},
            zeta::{
                bernoulli::bernoulli,
                fourier::{lipschitz_coefficient, lipschitz_coefficient_over_s},
                hurwitz_zeta, right_half,
            },
            I_ONE_HALF,
        },
        i, I_ONE, I_ZERO,
    },
};
use inari::{const_interval, interval, Decoration, Interval};
use power_series::{error_bound, power_series};
use std::cell::RefCell;

pub(super) mod log_series;
pub(super) mod power_series;

impl TupperIntervalSet {
    /// Evaluates Liₛ(x) for real s and x, where s is `self`. It is undefined for x > 1.
    pub fn polylog(&self, x: &Self) -> Self {
        Self::map_n([self, x], None, |[s, x]| {
            let domain = x.intersection(const_interval!(f64::NEG_INFINITY, 1.0));
            let [s, domain] = [s, domain].map(|x| Complex::new(x, I_ZERO));
            let (ys, dec) = pieces(s, domain, ComplexPart::Re);
            (ys, if x.sup() > 1.0 { Decoration::Trv } else { dec })
        })
    }

    /// Evaluates `part` of Liₛ(z) for s = x + i y and z = a + i b, where x is `self`.
    ///
    /// For a fixed s ≠ 0, -1, -2, …, the branch cut in z is (1, ∞), on which Liₛ(z) is continuous
    /// from below.
    pub fn polylog_part(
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

fn decoration(s: Complex, z: Complex) -> Decoration {
    let is_on_cut = z.im.contains(0.0) && z.re.sup() > 1.0 && !is_nonpositive_integer(s);
    if z.contains(1.0) && s.re.inf() <= 1.0 {
        Decoration::Trv
    } else if !is_on_cut {
        Decoration::Com
    } else if z.im.sup() == 0.0 {
        Decoration::Dac
    } else {
        Decoration::Def
    }
}

/// Returns an enclosure of b in the module documentation. If Re(`z`) < 0, the branch of log(z)
/// that is continuous on the negative real axis is used, whose imaginary part is in [-3π/2, -π/2].
/// The principal branch is used otherwise.
fn exponent(z: Complex) -> Complex {
    let c = Complex::I * Interval::TAU.recip();
    if is_left(z) {
        (-z).ln() * c + Complex::ONE * I_ONE_HALF
    } else {
        z.ln() * c
    }
}

/// Returns enclosures of f eᵍ and its absolute value.
fn exp_product(f: TaylorModel<2>, g: TaylorModel<2>) -> (Complex, Interval) {
    let (f, g) = (f.range(), Complex::from(g.range()));
    (Complex::from(f) * g.exp(), f.abs() * exp(g.re))
}

/// Returns enclosures of Γ(1 - s) (-μ)ˢ⁻¹ and its absolute value, or [`None`] if `s` is too wide.
/// `mu` can contain 0.
fn gamma_power(s: Complex, mu: Complex) -> Option<(Complex, Interval)> {
    let [s_model, _] = TaylorModel::variables([s, mu]);
    let (f, g) = reflected_gamma(s_model)?;
    let (mut c, abs) = exp_product(f, g);
    if s.im == I_ZERO {
        c.im = I_ZERO;
    }
    Some(mul_power((c, abs), -mu, s - Complex::ONE))
}

/// Returns the models of Liₛ(z) - Γ(1 - s) (-μ)ˢ⁻¹ and Liₛ(z), or [`None`] if the box is too wide.
/// The latter is also [`None`] if the box can contain z = 1. `b_range` is the range of b.
fn hurwitz_formula(
    s: TaylorModel<2>,
    b: TaylorModel<2>,
    b_range: Complex,
) -> Option<(TaylorModel<2>, Option<TaylorModel<2>>)> {
    // By DLMF 25.13.2 and analytic continuation,
    // Liₛ(z) = Γ(w) (∑ₖ (2πi (k + b))⁻ʷ + ∑ₖ (-2πi (k + 1 - b))⁻ʷ)
    // for k = 0, 1, …, where w = 1 - s. The term for k = 0 of the first sum is Γ(1 - s) (-μ)ˢ⁻¹.
    let w = -s + 1.0;
    let i_tau = Complex::I * Interval::TAU;
    let (f, g) = reflected_gamma(s)?;
    let term = |c: Complex, a: TaylorModel<2>, a_range: Complex| {
        Some((g - w * Disk::from(c.ln())).exp() * right_half(w, a, a_range, false)?)
    };
    let regular = term(i_tau, b + 1.0, Complex::ONE + b_range)?
        + term(-i_tau, -b + 1.0, Complex::ONE - b_range)?;
    // The terms can cancel. The common factor f is multiplied last, so that its error is relative
    // to the sum.
    let singular = (b * Disk::from(i_tau)).ln().map(|l| (g - w * l).exp());
    Some((f * regular, singular.map(|x| f * (x + regular))))
}

/// Returns the model of Liₛ(z), or [`None`] if the box is too wide, Re(b) can be negative,
/// or [`fn@power_series`] is not applicable to 1/z. `s_range`, `abs_z`, and `b_range` are
/// the ranges of s, |z|, and b.
fn inversion(
    s: TaylorModel<2>,
    z: TaylorModel<2>,
    b: TaylorModel<2>,
    s_range: Complex,
    abs_z: Interval,
    b_range: Complex,
    target: f64,
) -> Option<TaylorModel<2>> {
    // By DLMF 25.12.13 and continuity, Liₛ(z) = cˢ / Γ(s) ζ(1 - s, a) - e^(c s / 2) Liₛ(1/z)
    // for 0 ≤ Re(b) < 1, where c = -2πi and a = b, or c = 2πi and a = 1 - b. The one for which
    // |e^(c s / 2)| ≤ 1 is used.
    if b_range.re.inf() < 0.0 {
        return None;
    }
    let sum = power_series(s, z.recip()?, s_range, abs_z.recip(), b_range, target)?;
    let [_, t] = s.center();
    let i_tau = Complex::I * Interval::TAU;
    let (c, a, a_range) = if t <= 0.0 {
        (-i_tau, b, b_range)
    } else {
        (i_tau, -b + 1.0, Complex::ONE - b_range)
    };
    let zeta = |deflate: bool| {
        let w = -s + 1.0;
        if a.center()[0] < 0.5 {
            // ζ(w, a) = a⁻ʷ + ζ(w, a + 1).
            Some(a.power(w)? + right_half(w, a + 1.0, a_range + Complex::ONE, deflate)?)
        } else {
            right_half(w, a, a_range, deflate)
        }
    };
    let first = if is_nonpositive_integer(s_range) && s_range.re.sup() < 0.0 {
        // 1 / Γ(s) = 0.
        TaylorModel::from(0.0)
    } else if s_range.abs().sup() < 0.5 {
        // ζ(1 - s, a) = r - 1/s for a function r which is regular at s = 0.
        lipschitz_coefficient_over_s(s, c)? * (s * zeta(true)? - 1.0)
    } else {
        lipschitz_coefficient(s, c)?
            * bernoulli(Complex::ONE - s_range, a).or_else(|| zeta(false))?
    };
    Some(first - (s * Disk::from(c) * 0.5).exp() * sum)
}

/// Returns `true` if `z` is on the left side of the imaginary axis.
fn is_left(z: Complex) -> bool {
    z.re.sup() < 0.0
}

/// Returns `true` if `z` is as narrow as a tight enclosure of a number.
fn is_nearly_point(z: Complex) -> bool {
    z.wid() <= 1e-14 * z.abs().inf()
}

fn is_nonpositive_integer(s: Complex) -> bool {
    s.is_real_integer() && s.re.sup() <= 0.0
}

/// Returns `true` if Liₛ(z) is not defined at any point in `s` × `z`.
fn is_undefined(s: Complex, z: Complex) -> bool {
    [s.re, s.im, z.re, z.im].iter().any(|x| x.is_empty()) || z == Complex::ONE && s.re.sup() <= 1.0
}

/// Returns `part` of Liₛ(z) and its decoration in the form for [`TupperIntervalSet::map_n`].
fn pieces(s: Complex, z: Complex, part: ComplexPart) -> ([Interval; 3], Decoration) {
    if is_undefined(s, z) {
        return ([Interval::EMPTY; 3], Decoration::Trv);
    }
    let [y0, y1] = split(z).map(|z| {
        if is_undefined(s, z) {
            return Interval::EMPTY;
        }
        // Li_conj(s)(conj(z)) = conj(Liₛ(z)) unless z is on the branch cut.
        let is_reflected = z.im.sup() > -z.im.inf();
        let (mut w, mut abs) = if is_reflected {
            polylog(s.conj(), z.conj())
        } else {
            polylog(s, z)
        };
        if s.im == I_ZERO && z.im == I_ZERO && (z.re.sup() <= 1.0 || is_nonpositive_integer(s)) {
            w.im = I_ZERO;
            // If the box is narrow, `w.re` is already tight, unless s varies and |z| is large.
            let is_narrow = z.re.wid() <= 0.1 * (1.0 - z.re.sup())
                && (is_nearly_point(s) || s.re.wid() <= 0.1 && z.re.mag() <= 0.5);
            if z.re.sup() <= 1.0 && !is_narrow {
                w.re = w.re.intersection(polylog_by_monotonicity(s.re, z.re));
            }
            abs = abs.intersection(w.re.abs());
        }
        if is_reflected {
            w = w.conj();
        }
        part_of((w, abs), part)
    });
    ([y0, y1, Interval::EMPTY], decoration(s, z))
}

/// Returns enclosures of Liₛ(z) and |Liₛ(z)|. Liₛ(z) must be defined at some point in `s` × `z`.
/// `z` must not intersect both sides of the branch cut. If it intersects the cut, the values
/// on the cut are the limits from the side of `z`, or from below if `z` is on the cut.
fn polylog(s: Complex, z: Complex) -> (Complex, Interval) {
    thread_local! {
        static CACHE: Cache<[Complex; 2], (Complex, Interval)> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, [s, z], || polylog_impl(s, z))
}

fn polylog_impl(s: Complex, z: Complex) -> (Complex, Interval) {
    if z == Complex::ONE {
        // Liₛ(1) = ζ(s) for Re(s) > 1.
        let re = s.re.intersection(const_interval!(1.0, f64::INFINITY));
        return hurwitz_zeta(Complex::new(re, s.im), Complex::ONE);
    }
    if z == Complex::ZERO {
        return (Complex::ZERO, I_ZERO);
    }
    let abs_z = z.abs();
    if z.im == I_ZERO && abs_z.inf() >= 1.0 && abs_z.sup() > 1.0 && is_nonpositive_integer(s) {
        // By DLMF 25.12.13, Liₛ(z) = (-1)ˢ⁺¹ Liₛ(1/z) for s < 0, and Li₀(z) = -1 - Li₀(1/z).
        let (w, _) = polylog(s, Complex::new(z.re.recip(), I_ZERO));
        let re = if s == Complex::ZERO {
            -I_ONE - w.re
        } else if s.re.inf() % 2.0 == 0.0 {
            -w.re
        } else {
            w.re
        };
        return (Complex::new(re, I_ZERO), re.abs());
    }
    let (w, is_tight) = polylog_by_models(s, z);
    if is_tight {
        return w;
    }
    let (w, abs) = intersection(w, polylog_on_wide_box(s, z));
    (w, abs.intersection(w.abs()))
}

/// Does the same as [`polylog`] with [`TaylorModel`]s. Also returns `true` if the enclosures
/// are nearly the tightest.
fn polylog_by_models(s: Complex, z: Complex) -> ((Complex, Interval), bool) {
    let xs = [s, z];
    let eval = |f: Option<TaylorModel<2>>| {
        let w = f.map_or(Complex::ENTIRE, |f| f.eval(xs));
        ((w, w.abs()), f.is_some_and(|f| f.is_tight()))
    };
    let abs_z = z.abs();
    // |z|² and |s|⁴⁸, which appear in the calculation, must not overflow.
    if s.abs().sup() > 1e6 || abs_z.sup() > 1e100 {
        return eval(None);
    }
    let [s_model, z_model] = TaylorModel::variables(xs);
    // z is divided by |z| to make its width relative.
    let target = target_error(s_model, z_model * abs_z.sup().recip());

    let b_range = exponent(z);
    let a_range = Complex::ONE - b_range;
    let f = power_series(s_model, z_model, s, abs_z, a_range, target);
    if f.is_some() {
        return eval(f);
    }

    let c = Disk::from(Complex::I * Interval::TAU.recip());
    let b = if is_left(z) {
        (-z_model).ln().map(|l| l * c + 0.5)
    } else {
        z_model.ln().map(|l| l * c)
    };
    let b = b.unwrap_or_else(|| Disk::from(b_range).into());
    let is_log_series_suitable = log_series::is_suitable(s, z);
    // If |z| is close to 1, the terms of `inversion` can cancel.
    let min_abs_z = if log_series::is_tightest(s, abs_z) {
        f64::INFINITY
    } else if is_log_series_suitable && log_series::is_constant(s, z) && !s.is_real_integer() {
        // ζ(1 - s, a) is not given by `bernoulli`, which takes less time than `log_series`.
        // If |z| is larger, the truncation error of `log_series` can be large.
        10.0
    } else if is_log_series_suitable || s.re.mid() < 0.0 {
        1.5
    } else {
        1.2
    };
    if abs_z.inf() >= min_abs_z {
        let f = inversion(s_model, z_model, b, s, abs_z, b_range, target);
        if f.is_some() {
            return eval(f);
        }
    }

    let neg_i_tau = -Complex::I * Interval::TAU;
    let (regular, sum) = if is_log_series_suitable {
        let mu = b * Disk::from(neg_i_tau);
        // Liₛ(z) - z is proportional to 2⁻ˢ if Re(s) is large.
        let target = target * (-s.re.inf().max(0.0)).exp2();
        let regular = log_series::regular_part(s, mu, target);
        let singular = log_series::singular_part(s_model, mu, s);
        (regular, regular.zip(singular).map(|(f, g)| f + g))
    } else {
        let (regular, sum) = hurwitz_formula(s_model, b, b_range).unzip();
        (regular, sum.flatten())
    };
    let (mut w, is_w_tight) = eval(sum);
    if !is_w_tight {
        // The model of the singular part does not exist if the box contains z = 1.
        let mu = b_range * neg_i_tau;
        let singular = if is_log_series_suitable {
            log_series::singular_part_on_wide_box(s, mu)
        } else {
            gamma_power(s, mu)
        };
        if let Some(singular) = singular {
            let (regular, _) = eval(regular);
            w = intersection(w, add(regular, singular));
        }
    }
    (w, is_w_tight)
}

/// Returns an enclosure of Liₛ(x) given by its sign and its values at two vertices of `s` × `x`,
/// where x ≤ 1. It is unbounded if nothing is known.
fn polylog_by_monotonicity(s: Interval, x: Interval) -> Interval {
    // For s > -1, Liₛ(x) = E[x / (1 - x q)²], where q = e^(-T) and T has the gamma distribution
    // with the shape parameter s + 1. It follows from DLMF 25.12.11 by integration by parts.
    // It also holds for s = -1 if T = 0. Therefore, Liₛ(x) has the same sign as x for s ≥ -1.
    let is_nonpositive = s.inf() >= -1.0 && x.sup() <= 0.0;
    // If x ≥ `x_min`, Liₛ(x) increases with x and decreases with s.
    //
    // - For s ≥ -1, it decreases with s, since T increases stochastically with s,
    //   and x / (1 - x q)² increases with q. For x ≥ -1, it increases with x, since the derivative
    //   of x / (1 - x q)² is (1 + x q) / (1 - x q)³.
    // - For -1 < s < 0, it also increases with x for 1/s ≤ x < -1. Let b = -1/x, h(q) be
    //   the derivative above, and g(q) = (q / (1 - q))ᵇ. The derivative of Liₛ(x) is
    //   E[h(q)] = ∫ h(q) (-log(q))ˢ dq / Γ(s + 1), where q goes from 0 to 1. The sign of h(q) is
    //   that of b - q, (-log(q))ˢ / g(q) decreases with q since b ≥ -s, and ∫ h(q) g(q) dq = 0
    //   since h(q) g(q) is the derivative of q (1 - q) g(q) / ((1 + b) (1 - x q)²).
    //   Therefore, E[h(q)] ≥ 0.
    // - For s > 0, it increases with x, since so does x / (eᵗ - x) in DLMF 25.12.11,
    //   and so does Li₀(x) = x / (1 - x).
    // - For s < -1, the terms of the power series of ∂Liₛ(x)/∂x and -∂Liₛ(x)/∂s are nonnegative
    //   for x ≥ 0. For -2ˢ⁻¹ ≤ x < 0, they alternate in sign, starting from a positive one,
    //   and their absolute values do not increase.
    let x_min = if s.inf() >= 0.0 {
        f64::NEG_INFINITY
    } else if s.inf() >= -1.0 {
        i(s.inf()).recip().sup()
    } else {
        -exp((s - I_ONE) * Interval::LN_2).inf()
    };
    let is_monotonic = x.inf() >= x_min;
    let at = |s: f64, x: f64| {
        let [s, x] = [s, x].map(|x| Complex::new(i(x), I_ZERO));
        let (w, _) = polylog(s, x);
        w.re
    };
    let lower = if !is_monotonic || x.inf() == f64::NEG_INFINITY {
        f64::NEG_INFINITY
    } else if s.sup() == f64::INFINITY {
        // Liₛ(x) → x as s → ∞.
        x.inf()
    } else {
        at(s.sup(), x.inf()).inf()
    };
    let has_maximum =
        is_monotonic && s.inf() > f64::NEG_INFINITY && (s.inf() > 1.0 || x.sup() < 1.0);
    let upper = if has_maximum {
        at(s.inf(), x.sup()).sup()
    } else if is_nonpositive {
        0.0
    } else {
        f64::INFINITY
    };
    interval!(lower, upper).unwrap()
}

/// Does the same as [`polylog`] for wide or unbounded boxes. The enclosures are unbounded
/// if no bound is found.
fn polylog_on_wide_box(s: Complex, z: Complex) -> (Complex, Interval) {
    let one_minus_z = Complex::ONE - z;
    // For s = 0, ζ(1 - s, a) is not defined. For s = 1, the bounds below are infinite
    // if |z| can be 1. For s = -1, they are usually looser than the closed form.
    let closed_form = if s == Complex::ZERO {
        Some(one_minus_z.recip_hull() - Complex::ONE)
    } else if s == Complex::ONE {
        Some(-one_minus_z.ln())
    } else if s == -Complex::ONE {
        // Li₋₁(z) = z / (1 - z)² = (w - 1/2)² - 1/4, where w = 1 / (1 - z).
        let half = Complex::ONE * I_ONE_HALF;
        Some((one_minus_z.recip_hull() - half).sqr() - half.sqr())
    } else {
        None
    };
    if let Some(w) = closed_form {
        return (w, w.abs());
    }

    let [s_model, _] = TaylorModel::variables([s, z]);
    let b = exponent(z);
    let i_tau = Complex::I * Interval::TAU;
    // Returns the enclosures of c ζ(1 - s, a).
    let term = |c: (Complex, Interval), a: Complex| mul(c, hurwitz_zeta(Complex::ONE - s, a));

    // Liₛ(z) = z + e. `a` is that in `power_series`.
    let by_series = |z: Complex, a: Complex| {
        let abs_z = z.abs();
        let e = error_bound(s, abs_z, a, 1)?;
        let abs = interval!(0.0, e.sup()).unwrap();
        Some(add((z, abs_z), (Complex::square(abs), abs)))
    };
    // See `inversion`.
    let by_inversion = || {
        if z.abs().inf() < 1.0 || b.re.inf() < 0.0 {
            return None;
        }
        let (c, a) = if s.im.mid() <= 0.0 {
            (-i_tau, b)
        } else {
            (i_tau, Complex::ONE - b)
        };
        let w = by_series(z.recip()?, b)?;
        let t = s * c * I_ONE_HALF;
        let w = mul((-t.exp(), exp(t.re)), w);
        let c = lipschitz_coefficient(s_model, c)?.range();
        Some(add(term((c.into(), c.abs()), a), w))
    };
    // See `hurwitz_formula`.
    let by_zeta_functions = || {
        // The terms have poles at s = 0, 1, 2, …, which cancel out.
        if s.re.sup() >= 0.0 {
            return None;
        }
        let singular = gamma_power(s, -(b * i_tau))?;
        let (f, g) = reflected_gamma(s_model)?;
        let regular = |c: Complex, a: Complex| {
            let g = g + (s_model - 1.0) * Disk::from(c.ln());
            term(exp_product(f, g), a)
        };
        let w = add(
            regular(i_tau, Complex::ONE + b),
            regular(-i_tau, Complex::ONE - b),
        );
        Some(add(singular, w))
    };
    [
        by_series(z, Complex::ONE - b),
        by_inversion(),
        by_zeta_functions(),
    ]
    .into_iter()
    .flatten()
    .reduce(intersection)
    .unwrap_or((Complex::ENTIRE, Interval::ENTIRE))
}

/// Returns the models of f and g for which Γ(1 - s) = f eᵍ, or [`None`] if the box is too wide.
pub(super) fn reflected_gamma(s: TaylorModel<2>) -> Option<(TaylorModel<2>, TaylorModel<2>)> {
    let [sigma, t] = s.center();
    if sigma <= 0.5 {
        // Γ(w) = Γ(w + 1) / w.
        let w = -s + 1.0;
        let (gamma, ln_gamma) = (w + 1.0).ln_gamma()?;
        return Some((w.recip()? * gamma, ln_gamma));
    }
    // Γ(1 - s) = π s / (sin(π s) Γ(s + 1)) (DLMF 5.5.3). Let s = n + ε for an integer n,
    // and let c = ±πi. Then π / sin(π s) = (-1)ⁿ e^(c ε) / (ε φ(2 c ε)), where φ(x) = (eˣ - 1) / x.
    // The sign of c is that for which |e^(c ε)| ≤ 1.
    let n = sigma.round();
    let e = s - n;
    let c = Disk::from(Complex::I * Interval::PI) * if t <= 0.0 { -1.0 } else { 1.0 };
    let (gamma, ln_gamma) = (s + 1.0).ln_gamma()?;
    let denominator = e * (e * c * 2.0).exprel()? * (1.0 - 2.0 * (n % 2.0));
    let f = s * gamma.recip()? * denominator.recip()?;
    Some((f, e * c - ln_gamma))
}

/// Divides `z` into two boxes at the branch cut or at 1. One of them can be empty.
fn split(z: Complex) -> [Complex; 2] {
    // On the real axis, the parts of Liₛ(z) can approach -∞ on one side of 1 and +∞ on the other.
    if z.re.sup() > 1.0 && z.im.contains(0.0) && z.im.sup() > 0.0 {
        split_interval(z.im, 0.0).map(|y| Complex::new(z.re, y))
    } else if z.im == I_ZERO && z.re.inf() < 1.0 && z.re.sup() > 1.0 {
        split_interval(z.re, 1.0).map(|x| Complex::new(x, z.im))
    } else {
        [z, Complex::EMPTY]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{number, rect, samples, set};
    use itertools::Itertools;
    use std::array::from_fn;

    const INF: f64 = f64::INFINITY;

    /// Evaluates the real part, the imaginary part, and the absolute value of Liₛ(z).
    fn eval(s: Complex, z: Complex) -> [TupperIntervalSet; 3] {
        let [x, y, a, b] = [s.re, s.im, z.re, z.im].map(set);
        [ComplexPart::Re, ComplexPart::Im, ComplexPart::Abs]
            .map(|part| x.polylog_part(&y, &a, &b, None, part))
    }

    fn hull(x: &TupperIntervalSet) -> Interval {
        x.iter().fold(Interval::EMPTY, |x, y| x.convex_hull(y.x))
    }

    #[test]
    fn polylog_bounds() {
        for (s, z, [r_s, r_z], max_ratio) in [
            // `power_series`.
            ([1.5, 2.0], [0.75, 0.5], [0.05; 2], 2.0),
            ([12.5, 1.0], [-1.5, 2.0], [0.05; 2], 1.5),
            // `inversion`.
            ([0.5, 1.0], [3.0, 4.0], [0.05; 2], 3.0),
            ([0.5, 20.0], [3.0, -4.0], [0.01; 2], 1.5),
            ([0.05, 0.05], [600.0, -800.0], [0.05; 2], 3.0),
            ([5.0, 0.0], [-1.5, -0.5], [0.0, 0.05], 1.5),
            // `log_series`.
            ([0.05, 0.05], [0.75, 0.5], [0.05; 2], 3.0),
            ([1.05, 0.05], [0.75, 0.5], [0.05; 2], 4.0),
            ([1.05, 0.05], [1.2, -0.2], [0.05; 2], 3.0),
            ([5.9, 0.0], [-4.0, -3.0], [0.0, 0.05], 1.5),
            // Liₛ(z) - z is small.
            ([10.0, 15.0], [3.0, -4.0], [0.05, 0.0], 2.0),
            // `hurwitz_formula`.
            ([-3.5, 1.0], [3.0, 4.0], [0.05; 2], 1.5),
            ([0.5, 40.0], [0.75, 0.5], [0.01; 2], 2.5),
            // The terms cancel.
            ([2.4, 0.0], [-1.0, 0.0], [0.01; 2], 12.0),
            ([-20.5, 5.0], [0.75, 0.5], [0.01; 2], 2.0),
            ([1.5, 150.0], [0.75, -0.5], [0.001; 2], 2.0),
            // z intersects the negative real axis.
            ([-2.5, 1.0], [-1.0, 0.0], [0.05; 2], 3.0),
            // As narrow as a few ulps.
            ([1.5, 2.0], [-1.0, 0.5], [2e-14; 2], 15.0),
            // Near z = 1.
            ([2.0, 0.0], [1.05, 0.1], [0.05; 2], 6.0),
            ([-2.5, 1.0], [1.05, 0.1], [0.05; 2], 15.0),
            // `polylog_on_wide_box`.
            ([2.0, 0.0], [-11.4, 2.4], [0.0, 7.2], 2.0),
            ([0.5, -4.0], [5.5, 11.0], [0.0, 7.0], 6.0),
            ([-2.0, 0.0], [0.0, -0.8], [0.0, 0.5], 7.0),
            ([1.0, 0.0], [-1.0, 0.0], [0.0, 0.7], 1.5),
            ([-1.0, 0.0], [-1.1, 0.2], [0.0, 1.25], 3.0),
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
    fn polylog_constant_order() {
        // `log_series` can be used for the point, since its coefficients are calculated
        // for the box.
        let (s, z) = (number(0.5, 4.0), [-15.0, -3.0]);
        eval(s, rect([-2.0, 0.0], [0.5; 2]));
        let [_, _, abs] = eval(s, number(z[0], z[1]));
        let abs = hull(&abs);
        assert!(abs.contains(f64::hypot(10.689908917246236, 13.377567637222996)));
        assert!(abs.wid() < 1e-11, "{abs:?}");
    }

    #[test]
    fn polylog_extreme_arguments() {
        let xs = [
            i(0.0),
            i(1.0),
            i(5e-324),
            i(-2.0),
            i(1e6),
            i(-1e160),
            i(f64::MAX),
            const_interval!(-1e-20, 1e-300),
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
        for (&s, &z) in zs.iter().cartesian_product(&zs) {
            let is_defined = z != Complex::ONE || s.re.sup() > 1.0;
            for w in eval(s, z) {
                assert_eq!(!w.is_empty(), is_defined, "{s:?}, {z:?}: {w:?}");
            }
        }
    }

    #[test]
    fn polylog_real() {
        let test = |s: Interval, x: Interval, expected: Interval, tol: f64| {
            let y = hull(&set(s).polylog(&set(x)));
            let wid = (expected.inf() - y.inf()).max(y.sup() - expected.sup());
            assert!(expected.subset(y) && wid <= tol, "{s:?}, {x:?}: {y:?}");
        };
        // Liₛ(x) increases with x and decreases with s.
        test(
            i(0.5),
            const_interval!(-10.0, 0.5),
            const_interval!(-1.5882851378891345, 0.8061267230428523),
            1e-12,
        );
        test(
            const_interval!(1.79, 1.81),
            i(-1.03),
            const_interval!(-0.8220430079886282, -0.8197036618342491),
            1e-11,
        );
        test(
            i(-1.0),
            const_interval!(-1.0, 0.5),
            const_interval!(-0.25, 2.0),
            1e-12,
        );
        test(
            const_interval!(-0.015625, 0.0),
            const_interval!(-1.625, -1.5),
            const_interval!(-0.6190476190476191, -0.5945143478299657),
            1e-12,
        );
        test(
            const_interval!(-3.0, -2.0),
            const_interval!(-0.06, 0.5),
            const_interval!(-0.04735, 26.0),
            1e-5,
        );
        test(
            i(3.0),
            const_interval!(-INF, 1.0),
            const_interval!(-INF, 1.2020569031595945),
            1e-12,
        );
        test(
            const_interval!(0.5, INF),
            i(0.5),
            const_interval!(0.5, 0.8061267230428523),
            1e-12,
        );
        test(
            i(0.5),
            const_interval!(0.5, 2.0),
            const_interval!(0.8061267230428522, INF),
            1e-12,
        );
        // Liₛ(x) has a minimum, which is -1/4 at x = -1 for s = -1, -√3/18 at x = -2 + √3
        // for s = -2, and -1/24 at x = -5 + 2√6 for s = -3.
        test(
            i(-1.0),
            const_interval!(-3.0, -0.5),
            const_interval!(-0.25, -0.1875),
            0.2,
        );
        test(
            i(-2.0),
            const_interval!(-1.0, -0.125),
            const_interval!(-0.0962, 0.0),
            0.2,
        );
        test(
            i(-3.0),
            const_interval!(-0.124, 0.0),
            const_interval!(-0.04166666666666667, 0.0),
            0.2,
        );
        // Li₋₂(-3) is positive.
        test(
            const_interval!(-2.0, -1.5),
            const_interval!(-3.0, -2.0),
            const_interval!(-0.0741, 0.09375),
            0.2,
        );
        // Liₛ(x) has the same sign as x for s ≥ -1.
        test(
            i(-0.5),
            const_interval!(-INF, -1e6),
            const_interval!(-0.15283249630454593, 0.0),
            0.3,
        );
        let y = set(i(-0.5)).polylog(&set(const_interval!(-INF, -1e6)));
        assert_eq!(hull(&y).sup(), 0.0);

        for (s, x) in [
            (0.5, i(1.0)),
            (2.0, const_interval!(1.5, 2.0)),
            (-0.5, const_interval!(2.0, 3.0)),
        ] {
            assert!(set(i(s)).polylog(&set(x)).is_empty());
        }
        for (s, x, dec) in [
            (2.0, const_interval!(0.5, 1.0), Decoration::Com),
            (2.0, const_interval!(0.5, 2.0), Decoration::Trv),
            (0.5, const_interval!(0.5, 1.0), Decoration::Trv),
        ] {
            assert_eq!(set(i(s)).polylog(&set(x)).decoration(), dec);
        }
    }

    #[test]
    fn polylog_singular_points() {
        let around = |x: f64| interval!(x - 0.001, x + 0.001).unwrap();
        let half = number(0.5, 1.0);
        for (s, z, dec) in [
            (
                Complex::new(const_interval!(0.5, 1.5), i(1.0)),
                Complex::new(around(1.0), around(0.0)),
                Decoration::Trv,
            ),
            (
                number(1.5, 1.0),
                Complex::new(around(1.0), i(0.0)),
                Decoration::Dac,
            ),
            (
                half,
                Complex::new(around(0.5), around(0.0)),
                Decoration::Com,
            ),
            // On the branch cut.
            (
                half,
                Complex::new(around(2.5), around(0.0)),
                Decoration::Def,
            ),
            (half, Complex::new(around(2.5), i(0.0)), Decoration::Dac),
            // Liₛ(z) is rational in z for s = -2.
            (
                number(-2.0, 0.0),
                Complex::new(around(2.5), around(0.0)),
                Decoration::Com,
            ),
        ] {
            for w in eval(s, z) {
                assert_eq!(w.decoration(), dec, "{s:?}, {z:?}");
            }
        }

        // The limits from below and above the branch cut are separated.
        let [re, im, _] = eval(half, Complex::new(i(2.5), around(0.0)));
        for (w, below, above) in [
            (re, 0.1759097012722008, -9.441548624085005),
            (im, -0.9632942542296072, 7.19029948225268),
        ] {
            assert_eq!(w.len(), 2);
            for x in [below, above] {
                assert!(w.iter().any(|w| w.x.contains(x) && w.x.wid() < 0.1));
            }
        }

        // The values on the cut are not those on the side of z.
        for (x, expected) in [
            (around(2.5), 0.9792242047832814),
            (const_interval!(0.99, 1.01), 0.5861295249696752),
        ] {
            let [_, _, abs] = eval(half, Complex::new(x, const_interval!(0.0, 0.001)));
            assert!(abs.iter().any(|y| y.x.contains(expected)), "{abs:?}");
        }

        // |Liₛ(z)| tends to ∞ around z = 1 for Re(s) ≤ 1.
        for s in [number(0.0, 0.0), number(-1.5, 0.0)] {
            let [_, _, abs] = eval(s, Complex::new(around(1.0), around(0.0)));
            assert!(hull(&abs).inf() > 600.0);
        }
        // Li₂(z) is bounded there.
        let [_, _, abs] = eval(number(2.0, 0.0), Complex::new(around(1.0), around(0.0)));
        assert!(hull(&abs).sup() < 2.0);
        // Li₋₂(x) approaches +∞ on the left side of x = 1 and -∞ on the right side.
        let [re, im, _] = eval(number(-2.0, 0.0), Complex::new(around(1.0), i(0.0)));
        assert!(re.len() == 2 && re.iter().all(|y| y.x.mig() > 1e9));
        assert!(im.iter().all(|y| y.x == I_ZERO));
        // As x → 1 from the right, Re(Li₁⸝₂(x)) → ζ(1/2), whereas Im(Li₁⸝₂(x)) → -∞.
        let [re, _, _] = eval(
            number(0.5, 0.0),
            Complex::new(const_interval!(1.0, 1.001), i(0.0)),
        );
        assert!(hull(&re).contains(-1.4603545088095868) && hull(&re).wid() < 0.01);
    }

    #[test]
    fn polylog_unbounded() {
        let above = |x: f64| interval!(x, INF).unwrap();
        for (s, z, sup) in [
            // Liₛ(z) → z as Re(s) → ∞.
            (Complex::new(above(30.0), i(1.0)), number(2.0, -1.0), 2.3),
            // Liₛ(z) → 0 as |z| → ∞ for Re(s) < 0.
            (number(-1.5, 0.0), Complex::new(-above(1e10), i(0.0)), 0.1),
            (number(-1.5, 0.0), Complex::new(i(0.0), above(1e10)), 0.1),
            // z = 1 is contained.
            (number(1.5, 1.0), rect([1.0, -0.25], [0.25; 2]), 10.0),
        ] {
            let [_, _, abs] = eval(s, z);
            assert!(hull(&abs).sup() < sup, "{s:?}, {z:?}: {abs:?}");
        }
        // Re(Liₛ(z)) is positive. z = 1 is contained.
        let s = Complex::new(const_interval!(1.0026, 1.0417), i(1.0));
        let z = Complex::new(const_interval!(0.9946, 1.0), i(0.0));
        let [re, _, _] = eval(s, z);
        assert!(hull(&re).inf() > 0.0, "{re:?}");
    }

    #[test]
    fn polylog_values() {
        let eps = 2f64.powi(-20);
        for (s, z, re, im) in [
            // `power_series`.
            (
                [2.5, 3.0],
                [0.25, 0.5],
                0.3196184887063951,
                0.5096255454061303,
            ),
            // `inversion`.
            (
                [2.5, 150.0],
                [2.0, 1.0],
                -1.2468238868490682e64,
                1.4158466178217916e64,
            ),
            ([0.5, 10.0], [3.0, 4.0], 47735.44436822302, 44902.0981143783),
            (
                [0.5, -10.0],
                [-30.0, 0.0],
                -4191.954085556032,
                1563.1015448628118,
            ),
            (
                [eps, 0.0],
                [3.0, 4.0],
                -1.100001017842896,
                0.20000129079226463,
            ),
            (
                [-3.0, 0.0],
                [0.0, -1e6],
                -7.999999999936e-12,
                9.99999999973e-7,
            ),
            // `log_series`.
            (
                [12.5, 1.0],
                [-1.5, 2.0],
                -1.5008814006040376,
                1.9993858704342014,
            ),
            (
                [1.0, eps],
                [0.75, 0.5],
                0.5815758277333854,
                1.1071490472859742,
            ),
            (
                [3.0 + eps, 0.0],
                [0.75, 0.5],
                0.769690540121397,
                0.6254350529624658,
            ),
            // `hurwitz_formula`.
            (
                [-2.5, 1.0],
                [-1.0, 0.5],
                0.3322405080981774,
                -0.3060099824852789,
            ),
            (
                [1.5, 2.0],
                [0.75, 0.5],
                1.3599556406926818,
                0.37989673555982373,
            ),
            // |Liₛ(z)|² overflows.
            (
                [-150.5, 5.0],
                [0.5, -0.75],
                -1.3527528560493203e261,
                -2.1478207805346013e261,
            ),
            // On the branch cut.
            (
                [0.5, 1.0],
                [2.5, 0.0],
                0.1759097012722008,
                -0.9632942542296072,
            ),
            // At and near z = 1.
            ([2.0, 0.0], [1.0, 0.0], 1.6449340668482264, 0.0),
            (
                [2.0, 0.0],
                [1.0 + 2f64.powi(-10), -2f64.powi(-10)],
                1.6500424641198572,
                -0.009701344494385946,
            ),
            // Liₛ(1/z) is evaluated instead.
            ([-2.0, 0.0], [2.0, 0.0], -6.0, 0.0),
        ] {
            let ys = eval(number(s[0], s[1]), number(z[0], z[1]));
            let abs = f64::hypot(re, im);
            for (y, expected) in ys.iter().zip([re, im, abs]) {
                let y = hull(y);
                assert!(y.contains(expected), "{s:?}, {z:?}: {y:?}");
                assert!(y.wid() < 2e-12 * abs, "{s:?}, {z:?}: {y:?}");
            }
        }
    }
}
