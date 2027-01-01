//! The evaluation of B_z(a, b) by its expansions about the singular points 0, 1, and ∞.
//!
//! Let d = 1 - a - b and
//!
//!   L(p, q, r; x) = 2ᵖ ∫ tᵖ⁻¹ (1 - t)^(q-1) (1 + t)^(r-1) dt over 0 < t < x,
//!
//! where p + q + r = 1. By DLMF 8.17.1 with fractional linear changes of the variable,
//!
//!   B_z(a, b) = L(a, b, d; z / (2 - z))
//!             = B(a, b) - L(b, a, d; (1 - z) / (1 + z))
//!             = e^(±i π a) (B(a, d) - L(d, a, b; 1 / (1 - 2 z))),
//!
//! where the sign is + if Im(z) ≥ 0 and - if Im(z) ≤ 0. For each z, |x| ≤ 1/√3 in one of them.
//! L is given by either of the two series
//!
//!   L(p, q, r; x) = (2 x)ᵖ ∑ₖ cₖ xᵏ / (p + k)
//!                 = (2 x)ᵖ (1 - x)^q (1 + x)^r ∑ₖ eₖ xᵏ,
//!
//! where k = 0, 1, …. From the differential equations for (1 - x)^(q-1) (1 + x)^(r-1) and for L,
//!
//!   (k + 1) cₖ₊₁ = (r - q) cₖ + (p + k) cₖ₋₁ and (p + k) eₖ = (q - r) eₖ₋₁ + (k - 1) eₖ₋₂,
//!
//! where c₀ = 1 and e₀ = 1/p. If p = -n + ε in L(p, q, r; x) for an integer n ≥ 0 and a small ε,
//! the constant term B(q, p) or B(r, p) of the formula and the term of the first series for k = n
//! are large and cancel. Therefore, cₙ 2⁻ⁿ / ε is subtracted from both of them. In the latter,
//! this amounts to replacing the factor 1/ε with (1 - (2 x)^(-ε)) / ε.

use crate::{
    arb_interval_set_ops::{cached, Cache},
    interval_set_ops::{
        complex::{
            arithmetic::{intersection, supremum, Complex},
            disk::Disk,
            gamma::reflected_gamma_factors,
            polylog::log_series::is_near,
            scaled::Scaled,
            taylor_model::{linearization_error, target_error, TaylorModel},
            I_ONE_HALF,
        },
        i, I_ONE, I_ZERO,
    },
};
use inari::Interval;
use smallvec::SmallVec;
use std::cell::RefCell;

/// The arguments of B_z(a, b) and the functions of them that appear in the expansions.
#[derive(Clone, Copy)]
struct Arguments<const N: usize> {
    a: TaylorModel<N>,
    b: TaylorModel<N>,
    d: TaylorModel<N>,
    z: Disk,
    /// 1 - z.
    w: Disk,
    ln_z: Disk,
    ln_w: Disk,
    /// log(1/2 - z), or [`None`] if z = 1/2.
    ln_h: Option<Disk>,
    /// i π if Im(z) ≥ 0 and -i π if Im(z) ≤ 0.
    i_pi: Disk,
}

impl<const N: usize> Arguments<N> {
    /// z must be in the closed upper half-plane. The values on the branch cuts are the limits
    /// from above.
    fn new(a: TaylorModel<N>, b: TaylorModel<N>, z: Complex) -> Option<Self> {
        let i_pi = Disk::from(Complex::I * Interval::PI);
        let ln_upper = |z: Complex| {
            if z.re.mid() >= 0.0 {
                Disk::from(z).ln()
            } else {
                Some(Disk::from(-z).ln()? + i_pi)
            }
        };
        let w = Complex::ONE - z;
        let h = Complex::ONE * I_ONE_HALF - z;
        Some(Self {
            a,
            b,
            d: -(a + b) + 1.0,
            z: z.into(),
            w: w.into(),
            ln_z: ln_upper(z)?,
            ln_w: ln_upper(w.conj())?.conj(),
            ln_h: ln_upper(h.conj()).map(Disk::conj),
            i_pi,
        })
    }

    /// Returns the arguments of B₁₋_z(b, a).
    fn swap(self) -> Self {
        Self {
            a: self.b,
            b: self.a,
            d: self.d,
            z: self.w,
            w: self.z,
            ln_z: self.ln_w,
            ln_w: self.ln_z,
            ln_h: self.ln_h.map(|l| l + self.i_pi),
            i_pi: -self.i_pi,
        }
    }

    /// Returns the arguments at the center of the box.
    fn center(self) -> Arguments<0> {
        // `c` contains the rounding error of d.
        let center = |x: TaylorModel<N>| TaylorModel::from(x.c);
        Arguments {
            a: center(self.a),
            b: center(self.b),
            d: center(self.d),
            z: self.z,
            w: self.w,
            ln_z: self.ln_z,
            ln_w: self.ln_w,
            ln_h: self.ln_h,
            i_pi: self.i_pi,
        }
    }

    /// Returns the arguments of L in the formula for `point`.
    fn expansion(self, point: Point) -> Option<Expansion<N>> {
        match point {
            Point::Zero => {
                let u = (self.w + Disk::from(1.0)).recip()?;
                Some(Expansion {
                    p: self.a,
                    q: self.b,
                    r: self.d,
                    x: self.z * u,
                    ln_2x: self.ln_z + (u * 2.0).ln()?,
                    factor: u * 2.0,
                })
            }
            Point::One => self.swap().expansion(Point::Zero),
            Point::Infinity => {
                let x = (self.w - self.z).recip()?;
                Some(Expansion {
                    p: self.d,
                    q: self.a,
                    r: self.b,
                    x,
                    ln_2x: -self.ln_h?,
                    factor: x * 2.0,
                })
            }
        }
    }

    /// Returns the term of the formula for `point` that contains L, where `sum` is the sum
    /// of the series `series`.
    fn variable_term(self, point: Point, series: Series, sum: TaylorModel<N>) -> Option<Scaled<N>> {
        let e = self.expansion(point)?;
        let sum = if point == Point::Zero { sum } else { -sum };
        Some(match series {
            Series::Powers if point == Point::Infinity => {
                Scaled::exp(self.a * self.i_pi + e.p * e.ln_2x)? * sum
            }
            Series::Powers => Scaled::exp(e.p * e.ln_2x)? * sum,
            // The product of the powers is zᵃ (1 - z)ᵇ times `factor` for all points.
            Series::Factored => {
                Scaled::exp(self.a * self.ln_z + self.b * self.ln_w)? * sum * e.factor
            }
        })
    }
}

/// The arguments of L. `factor` is (2 x)ᵖ (1 - x)^q (1 + x)^r / (zᵃ (1 - z)ᵇ) up to the sign
/// and the factor e^(±i π a).
#[derive(Clone, Copy)]
struct Expansion<const N: usize> {
    p: TaylorModel<N>,
    q: TaylorModel<N>,
    r: TaylorModel<N>,
    x: Disk,
    ln_2x: Disk,
    factor: Disk,
}

impl<const N: usize> Expansion<N> {
    /// The maximum number of terms, which is sufficient for 0 < a, b ≤ 150.
    const MAX_TERMS: u32 = 384;

    /// Returns the sum of `series`, or [`None`] if the terms do not decrease rapidly.
    /// The truncation error is about `target` relative to the largest term. If `pole` is Some(n),
    /// `series` must be [`Series::Powers`], in which 1/(p + n) is replaced as described
    /// in the module documentation.
    fn sum(self, series: Series, pole: Option<f64>, target: f64) -> Option<TaylorModel<N>> {
        match (series, pole) {
            (Series::Powers, Some(n)) => {
                // (1 - (2 x)^(-ε)) / ε, where ε = p + n.
                let factor = (-(self.p + n) * self.ln_2x).exprel()? * self.ln_2x;
                self.powers(Some((n, factor)), target)
            }
            (Series::Powers, None) => self.powers(None, target),
            (Series::Factored, _) => self.factored(target),
        }
    }

    fn factored(self, target: f64) -> Option<TaylorModel<N>> {
        let Self { p, q, r, x, .. } = self;
        let u = (q - r) * x;
        let x2 = x.sqr();
        let [u_abs, x2_abs] = [u.range(), x2].map(|x| supremum(x.abs()));
        let [p_re, p_im] = lower_bounds(p)?;
        // Returns the bound given by [`rate`] for the terms after the k-th.
        // If there is none, there is none for smaller k, either.
        let rate_after = |k: f64| {
            if p_re + k <= 0.0 {
                return None;
            }
            let min = (i(p_re) + i(k)).max(i(p_im));
            // j / |p + j + 1| ≤ max(k / (Re(p) + k + 1), 1) for j ≥ k.
            let max_quotient = (i(k) / (i(p_re) + i(k + 1.0))).max(I_ONE);
            rate([u_abs / min, x2_abs * max_quotient])
        };
        rate_after(Self::MAX_TERMS.into())?;
        let mut prev = TaylorModel::from(0.0);
        let mut term = p.recip()?;
        let mut sum = term;
        let mut max = term.range().mag();
        for k in 1..Self::MAX_TERMS {
            let k = f64::from(k);
            let next = (u * term + prev * (x2 * (k - 1.0))) * (p + k).recip()?;
            [prev, term] = [term, next];
            if term.range().mag() <= target * max {
                if let Some(r) = rate_after(k) {
                    let rest = tail(prev, term, r);
                    if rest.sup() <= target * max {
                        return Some(sum + Disk::disk(rest));
                    }
                }
            }
            sum = sum + term;
            max = max.max(term.range().mag());
        }
        None
    }

    /// If `pole` is Some((n, f)), 1/(p + n) is replaced with f.
    fn powers(self, pole: Option<(f64, TaylorModel<N>)>, target: f64) -> Option<TaylorModel<N>> {
        let Self { p, q, r, x, .. } = self;
        let u = (r - q) * x;
        let x2 = x.sqr();
        let v = p * x2;
        let [u_abs, x2_abs] = [u.range(), x2].map(|x| supremum(x.abs()));
        let p_abs = supremum(p.range().abs());
        let [p_re, p_im] = lower_bounds(p)?;
        // See `factored`.
        let rate_after = |k: f64| {
            let n = i(k + 2.0);
            rate([u_abs / n, x2_abs * ((p_abs + i(k + 1.0)) / n).max(I_ONE)])
        };
        rate_after(Self::MAX_TERMS.into())?;
        let mut prev = TaylorModel::from(0.0);
        let mut term = TaylorModel::from(1.0);
        let mut sum = TaylorModel::from(0.0);
        let mut max = 0.0f64;
        for k in 0..Self::MAX_TERMS {
            let k = f64::from(k);
            let recip = match pole {
                Some((n, factor)) if n == k => factor,
                _ => (p + k).recip()?,
            };
            let t = term * recip;
            sum = sum + t;
            max = max.max(t.range().mag());
            let next = (u * term + (v + x2 * k) * prev) * (Disk::from(1.0) / (k + 1.0));
            [prev, term] = [term, next];
            if !term.is_bounded() {
                return None;
            }
            // A lower bound of |p + k + 1|.
            let min = (i(p_re) + i(k + 1.0)).max(i(p_im));
            if p_re + k + 1.0 > 0.0
                && pole.is_none_or(|(n, _)| k >= n)
                && term.range().mag() <= target * max * min.sup()
            {
                if let Some(r) = rate_after(k) {
                    let rest = tail(prev, term, r) / min;
                    if rest.sup() <= target * max {
                        return Some(sum + Disk::disk(rest));
                    }
                }
            }
        }
        None
    }
}

/// A formula for B_z(a, b).
struct Formula {
    point: Point,
    series: Series,
    /// n if the constant term and the term of the series for k = n are replaced
    /// as described in the module documentation.
    pole: Option<f64>,
    /// The sum of the series at the center of the box.
    sum: Disk,
    /// An approximation of B_z(a, b) at the center of the box.
    value: Scaled<0>,
}

/// The singular points about which B_z(a, b) is expanded.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Point {
    Zero,
    One,
    Infinity,
}

/// The series for L(p, q, r; x) in the module documentation.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Series {
    /// (2 x)ᵖ ∑ₖ cₖ xᵏ / (p + k).
    Powers,
    /// (2 x)ᵖ (1 - x)^q (1 + x)^r ∑ₖ eₖ xᵏ.
    Factored,
}

/// The maximum of |x| for which the series are used. It is greater than 1/√3, since another formula
/// can be more accurate than the one with the smallest |x| if its terms cancel.
const MAX_ABS_X: f64 = 0.9;

/// Returns the models of p, q, and g for which B(a, b) = p eᵍ / q, or [`None`] if the box
/// is too wide.
fn beta_factors(
    a: TaylorModel<3>,
    b: TaylorModel<3>,
) -> Option<(TaylorModel<3>, TaylorModel<3>, TaylorModel<3>)> {
    // B(a, b) = Γ(a) Γ(b) / Γ(a + b) (DLMF 5.12.1).
    let [a, b, s] = [a, b, a + b].map(|x| reflected_gamma_factors(-x + 1.0));
    let [(pa, qa, ga), (pb, qb, gb), (ps, qs, gs)] = [a?, b?, s?];
    Some((pa * pb * qs, qa * qb * ps, ga + gb - gs))
}

/// Returns the formula that is the most accurate at the center of the box. `ab` is the range
/// of \[a, b\], which are in the reverse order in `args` if `is_swapped` is `true`.
fn best_formula(args: Arguments<3>, ab: [Complex; 2], is_swapped: bool) -> Option<Formula> {
    // The relative error is usually below 10⁻¹² unless terms cancel. It need not be much smaller
    // than the relative variation of B_z(a, b) over the box of a and b.
    let tolerance = (args.a.linear() + args.b.linear()).rad().max(1e-12);
    let args = args.center();
    let mut points: SmallVec<[_; 3]> = [Point::Zero, Point::One, Point::Infinity]
        .into_iter()
        .filter_map(|point| Some((args.expansion(point)?.x.mag(), point)))
        .filter(|&(x, _)| x <= MAX_ABS_X)
        .collect();
    points.sort_by(|(x, _), (y, _)| x.total_cmp(y));
    let mut best = None;
    let mut min_error = f64::INFINITY;
    for (_, point) in points {
        // The replacement is necessary only if p can be -n, and is inaccurate for large a or b.
        let deflated = pole(ab, is_swapped, point).map(|n| (Series::Powers, Some(n)));
        let others = [(Series::Factored, None), (Series::Powers, None)];
        for (series, pole) in deflated.into_iter().chain(others) {
            let evaluate = || {
                let c = constant(ab, is_swapped, point, pole)?.center();
                // The truncation error is negligible compared with the rounding errors.
                let sum = args
                    .expansion(point)?
                    .sum(series, pole, f64::EPSILON / 16.0)?;
                Some(Formula {
                    point,
                    series,
                    pole,
                    sum: sum.range(),
                    value: args.variable_term(point, series, sum)? + c,
                })
            };
            let Some(formula) = evaluate() else {
                continue;
            };
            let value = formula.value.model.range();
            let error = value.rad() / value.mag();
            if error < min_error {
                min_error = error;
                best = Some(formula);
            }
            if error <= tolerance {
                return best;
            }
        }
    }
    best
}

/// Returns enclosures of B_z(a, b) and its absolute value, or those of I_z(a, b)
/// if `is_regularized` is `true`, and whether they are tight. Returns [`None`] if the box is
/// too wide. z must satisfy the condition of [`beta_inc`].
///
/// [`beta_inc`]: fn@crate::interval_set_ops::complex::beta_inc::beta_inc
pub(super) fn by_models(
    a: Complex,
    b: Complex,
    z: Complex,
    is_regularized: bool,
) -> Option<((Complex, Interval), bool)> {
    let [a_model, b_model, z_model] = TaylorModel::variables([a, b, z]);
    let z0 = z.mid();
    let mut args = Arguments::new(a_model, b_model, z0)?;
    let recip = if is_regularized {
        recip_beta([a, b])?
    } else {
        TaylorModel::from(1.0).into()
    };
    let mut formula = None;
    // I_z(a, b) = 1 - I₁₋_z(b, a) (DLMF 8.17.4) is finite at the poles of Γ(a), unlike B_z(a, b).
    let mut is_swapped = is_regularized && nearby_pole(a).is_some();
    if !is_swapped {
        let f = best_formula(args, [a, b], false)?;
        // Otherwise, 1 - I_z(a, b) is evaluated to preserve its relative accuracy.
        is_swapped = is_regularized && f.point != Point::One && {
            let w = (f.value * recip.center()).eval([]).0;
            w.re.mid() > 0.5
        };
        formula = Some(f);
    }
    if is_swapped {
        args = args.swap();
        formula = best_formula(args, [a, b], true);
    }
    let Formula {
        point,
        series,
        pole,
        sum,
        ..
    } = formula?;
    let sum = if [a, b].map(Complex::wid) == [0.0; 2] {
        sum.into()
    } else {
        args.expansion(point)?
            .sum(series, pole, target_error(a_model, b_model))?
    };
    let mut term = args.variable_term(point, series, sum)?;
    let mut c = constant([a, b], is_swapped, point, pole)?;

    // ∂B_z(a, b)/∂z = zᵃ⁻¹ (1 - z)ᵇ⁻¹ (DLMF 8.17.1).
    let mut slope = Scaled::exp((args.a - 1.0) * args.ln_z + (args.b - 1.0) * args.ln_w)?;
    let one = Scaled::from(TaylorModel::from(1.0));
    if is_regularized {
        term = term * recip;
        slope = slope * recip;
        c = if point == Point::One && pole.is_none() {
            one
        } else {
            c * recip
        };
        if is_swapped {
            term = -term;
            c = one - c;
        }
    }
    if z.wid() > 0.0 {
        // (a - 1) / z - (b - 1) / (1 - z) is the logarithmic derivative of `slope`.
        let [a1, b1, w] = [a - Complex::ONE, b - Complex::ONE, Complex::ONE - z];
        let q = (a1 * z.recip()? - b1 * w.recip()?).abs();
        let error = linearization_error(q, i(Disk::from(z).rad()))?;
        term = term + slope * (z_model + -Disk::from(z0) + error);
    }
    let w = c + term;
    let (mut w_range, abs) = w.eval([a, b, z]);
    if a.im == I_ZERO && b.im == I_ZERO && point != Point::Infinity {
        // `c` is real, and Im(`term`) can be much smaller than the rounding errors of Re(w).
        w_range.im = w_range.im.intersection(term.eval([a, b, z]).0.im);
    }
    Some(((w_range, abs), w.model.is_tight()))
}

/// Returns the model of the constant term of the formula for `point`, which does not depend on z.
/// See [`best_formula`] for the other arguments.
fn constant(
    ab: [Complex; 2],
    is_swapped: bool,
    point: Point,
    pole: Option<f64>,
) -> Option<Scaled<3>> {
    type Key = ([Complex; 2], bool, Point, Option<f64>);
    thread_local! {
        static CACHE: Cache<Key, Option<Scaled<3>>> = const { RefCell::new(Vec::new()) };
    }
    if point == Point::Zero {
        return Some(Scaled::zero());
    }
    cached(&CACHE, (ab, is_swapped, point, pole), || {
        let [a, b, _] = TaylorModel::variables([ab[0], ab[1], Complex::ONE]);
        let d = -(a + b) + 1.0;
        let i_pi = Disk::from(Complex::I * Interval::PI);
        let (a, b, i_pi) = if is_swapped {
            (b, a, -i_pi)
        } else {
            (a, b, i_pi)
        };
        let p = if point == Point::One { b } else { d };
        let beta = match pole {
            Some(n) => deflated_beta(a, p, n)?,
            None => {
                let (num, den, g) = beta_factors(a, p)?;
                Scaled::exp(g)? * num * den.recip()?
            }
        };
        Some(if point == Point::Infinity {
            beta * Scaled::exp(a * i_pi)?
        } else {
            beta
        })
    })
}

/// Returns the model of B(a, p) - cₙ 2⁻ⁿ / (p + n) in the module documentation, where
/// |p + n| is small, or [`None`] if the box is too wide.
fn deflated_beta(a: TaylorModel<3>, p: TaylorModel<3>, n: f64) -> Option<Scaled<3>> {
    // It is given by B_z(a, p) for z = 1/2, for which x = 1/3 in both of the formulas.
    let args = Arguments::new(a, p, Complex::ONE * I_ONE_HALF)?;
    let target = target_error(a, p);
    let term = |point: Point, series, pole| {
        let sum = args.expansion(point)?.sum(series, pole, target)?;
        args.variable_term(point, series, sum)
    };
    let error = |w: &Scaled<3>| w.model.c.rad() / w.model.c.mag();
    let value = [Series::Factored, Series::Powers]
        .into_iter()
        .filter_map(|series| term(Point::Zero, series, None))
        .min_by(|v, w| error(v).total_cmp(&error(w)))?;
    Some(value - term(Point::One, Series::Powers, Some(n))?)
}

/// Returns enclosures of B(a, p) - cₙ 2⁻ⁿ / (p + n) in the module documentation and its absolute
/// value, where `pole` is n. See [`deflated_beta`].
pub(super) fn deflated_constant(a: Complex, p: Complex, pole: f64) -> Option<(Complex, Interval)> {
    type Key = ([Complex; 2], f64);
    thread_local! {
        static CACHE: Cache<Key, Option<(Complex, Interval)>> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, ([a, p], pole), || {
        let [a_model, p_model, _] = TaylorModel::variables([a, p, Complex::ONE]);
        Some(deflated_beta(a_model, p_model, pole)?.eval([a, p, Complex::ONE]))
    })
}

/// Returns lower bounds of Re(f) and |Im(f)|, or [`None`] if the box of f is too wide.
fn lower_bounds<const N: usize>(f: TaylorModel<N>) -> Option<[f64; 2]> {
    let z = Complex::from(f.range());
    f.is_bounded().then(|| [z.re.inf(), z.im.mig()])
}

/// Returns n if p is close to -n for a pole -n of Γ, where `p` is the range of p.
pub(super) fn nearby_pole(p: Complex) -> Option<f64> {
    let n = (-p.re.mid()).round();
    // If |p + n| is greater than 1/8, the cancellation of the poles loses only about 3 bits.
    (n >= 0.0 && is_near(-p, n, 0.125)).then_some(n)
}

/// Returns n if the constant term and a term of the series for `point` are replaced
/// as described in the module documentation. See [`best_formula`] for the other arguments.
fn pole([a, b]: [Complex; 2], is_swapped: bool, point: Point) -> Option<f64> {
    match point {
        Point::Zero => None,
        Point::One => nearby_pole(if is_swapped { a } else { b }),
        Point::Infinity => nearby_pole(Complex::ONE - a - b),
    }
}

/// Returns an enclosure of cₙ 2⁻ⁿ in the module documentation, where `pole` is n.
pub(super) fn pole_coefficient(p: Complex, q: Complex, pole: f64) -> Complex {
    let [p_model, q_model, _] = TaylorModel::variables([p, q, Complex::ONE]);
    let r_minus_q = -(p_model + q_model * 2.0) + 1.0;
    // cₖ₋₁ 2¹⁻ᵏ and cₖ 2⁻ᵏ.
    let [mut prev, mut c] = [0.0, 1.0].map(TaylorModel::from);
    for k in 0..pole as u32 {
        let k = f64::from(k);
        let next = r_minus_q * c * 0.5 + (p_model + k) * prev * 0.25;
        [prev, c] = [c, next * (Disk::from(1.0) / (k + 1.0))];
    }
    c.eval([p, q, Complex::ONE])
}

/// Returns the model of 1/B(a, b) over the box `ab`, or [`None`] if the box is too wide.
pub(super) fn recip_beta(ab: [Complex; 2]) -> Option<Scaled<3>> {
    thread_local! {
        static CACHE: Cache<[Complex; 2], Option<Scaled<3>>> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, ab, || {
        let [a, b, _] = TaylorModel::variables([ab[0], ab[1], Complex::ONE]);
        // 1/B(m, b) for m ∈ ℤ_{> 0} is the product of b and 1 + b/k for k = 1, …, m - 1.
        // Unlike the gamma functions, it is finite wherever b is.
        let product = [(ab[0], b), (ab[1], a)]
            .into_iter()
            .find(|(m, _)| m.is_real_integer() && m.re.inf() > 0.0)
            .map(|(m, b)| {
                (1..m.re.inf() as u32)
                    .map(f64::from)
                    .fold(b, |p, k| p * (b * (Disk::from(1.0) / k) + 1.0))
            })
            // It can overflow.
            .filter(|p| p.is_bounded());
        if let Some(p) = product {
            return Some(p.into());
        }
        let (p, q, g) = beta_factors(a, b)?;
        Some(Scaled::exp(-g)? * q * p.recip()?)
    })
}

/// Returns enclosures of z⁻ᵖ B_z(p, q) and its absolute value, or [`None`] if the box is too wide.
/// z can be 0. If `pole` is Some(n), B_z(p, q) is replaced with
/// B_z(p, q) - cₙ 2⁻ⁿ (2 x)^(p + n) / (p + n), where x = z / (2 - z); see the module documentation.
pub(super) fn regular_part(
    p: Complex,
    q: Complex,
    z: Complex,
    pole: Option<f64>,
) -> Option<(Complex, Interval)> {
    let [p_model, q_model, _] = TaylorModel::variables([p, q, Complex::ONE]);
    let w = Disk::from(Complex::ONE - z);
    let z = Disk::from(z);
    let u = (Disk::from(2.0) - z).recip()?;
    let ln_u = (u * 2.0).ln()?;
    let e = Expansion {
        p: p_model,
        q: q_model,
        r: -(p_model + q_model) + 1.0,
        x: z * u,
        // These are not used.
        ln_2x: ln_u,
        factor: u,
    };
    if e.x.mag() > MAX_ABS_X {
        return None;
    }
    let target = target_error(p_model, q_model);
    let by_powers = || {
        let pole = pole.map(|n| (n, TaylorModel::from(0.0)));
        Some(Scaled::exp(p_model * ln_u)? * e.powers(pole, target)?)
    };
    let by_factored = || {
        // (2 x)ᵖ (1 - x)^q (1 + x)^r = zᵖ (1 - z)^q 2 / (2 - z), and |x| < 1 implies Re(z) < 1.
        Some(Scaled::exp(q_model * w.ln()?)? * e.factored(target)? * (u * 2.0))
    };
    [by_powers(), by_factored().filter(|_| pole.is_none())]
        .into_iter()
        .flatten()
        .map(|v| v.eval([p, q, Complex::ONE]))
        .reduce(intersection)
}

/// Returns an upper bound r < 1 such that |tⱼ| ≤ m rʲ for j = 0, 1, … if |t₋₁| ≤ m / r, |t₀| ≤ m,
/// and |tⱼ₊₁| ≤ r₁ |tⱼ| + r₂ |tⱼ₋₁|, or [`None`] if there is none.
fn rate([r1, r2]: [Interval; 2]) -> Option<Interval> {
    // It suffices that r² ≥ r₁ r + r₂.
    let r = (r1 + (r1.sqr() + i(4.0) * r2).sqrt()) * I_ONE_HALF;
    (r.sup() < 1.0).then_some(r)
}

/// Returns an upper bound of ∑ⱼ |tⱼ| for j = 0, 1, …, where t₋₁ = `prev`, t₀ = `term`,
/// and r is given by [`rate`].
fn tail<const N: usize>(prev: TaylorModel<N>, term: TaylorModel<N>, r: Interval) -> Interval {
    let [prev, term] = [prev, term].map(|t| supremum(t.range().abs()));
    term.max(prev * r) / (I_ONE - r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factored() {
        let disk = |x: f64, y: f64| Disk::from(Complex::new(i(x), i(y)));
        let [p, q] = [disk(-27.5, 26.0), disk(9.5, -15.0)].map(TaylorModel::<0>::from);
        let x = disk(-0.75, -0.25);
        let e = Expansion {
            p,
            q,
            r: -(p + q) + 1.0,
            x,
            // These are not used.
            ln_2x: x,
            factor: x,
        };
        // The terms decrease more slowly at first than asymptotically.
        let [sum, exact] = [0.01, 1e-6].map(|target| e.factored(target).unwrap().range());
        assert!((exact - sum.center()).mag() <= sum.rad());
    }
}
