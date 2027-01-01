//! Enclosures of the absolute values of the Bessel functions for large orders.

use crate::{
    arb_interval_set_ops::exp,
    ast::QuaternaryComplexOp,
    interval_set_ops::{
        complex::{
            arithmetic::{infimum, split_interval, supremum, Complex},
            polygamma::ln_gamma,
            I_ONE_HALF,
        },
        i, I_ONE, I_ZERO,
    },
};
use inari::{const_interval, interval, Interval};

/// The maximum number of terms in [`series_error`].
const MAX_TERMS: u32 = 200;

/// Returns an enclosure of |∑ₖ yᵏ / (k! (n + 1) (n + 2) ⋯ (n + k))| for k = 0, 1, … and
/// |y| ≤ r, or [`None`] if too many terms are needed to bound it.
fn abs_series(n: Complex, r: Interval) -> Option<Interval> {
    let n_plus = |k: f64| (n + Complex::ONE * i(k)).abs();
    let d = if n.re.inf() >= 0.0 {
        n_plus(1.0).inf()
    } else {
        n.im.mig()
    };
    series_error(n_plus, d, r).map(around_one)
}

/// Returns \[1 - error, 1 + error\] ∩ \[0, ∞).
fn around_one(error: Interval) -> Interval {
    (I_ONE + Complex::square(error).re).max(I_ZERO)
}

/// Returns the range of |Γ(n + a) w⁻ⁿ| e^(l π |Im(n)|) for a, l ∈ {0, 1}, where Re(n) ≥ 0,
/// |n| ≥ 3/2, and |w| ≤ |n| / 2.
fn gamma_over_power(a: f64, l: f64, n: Complex, ln_w: Complex) -> Interval {
    // Let n = ν + i τ. By DLMF 5.7.6 and 5.11.2, Im(ψ(ν + i |τ|)) ≥ 0, and
    // |ψ(n) - log(n)| ≤ 1 / (2 |n|) + 0.24 / |n|² < log(2). Hence, apart from the factor
    // e^(τ arg(w)), it increases with ν, and it decreases with |τ| if l = 0, or increases if l = 1.
    let ln_g = |nu: Interval, abs_tau: Interval| {
        ln_gamma(nu + i(a), abs_tau).re - nu * ln_w.re + i(l) * Interval::PI * abs_tau
    };
    let abs_tau = n.im.abs();
    let mut taus = [infimum(abs_tau), supremum(abs_tau)];
    if l == 0.0 {
        taus.reverse();
    }
    let inf = ln_g(infimum(n.re), taus[0]).inf();
    let sup = ln_g(supremum(n.re), taus[1]).sup();
    exp(interval!(inf, sup).unwrap() + n.im * ln_w.im)
}

/// Returns an enclosure of |fₙ(z)|, which is narrow if |z|² is small compared with |n|,
/// or [`None`] if |n| is less than 2 or |z|, or if no bound is found for the power series.
pub(super) fn large_order(f: QuaternaryComplexOp, n: Complex, z: Complex) -> Option<Interval> {
    use QuaternaryComplexOp::*;
    if n.re.inf() < 0.0 && n.re.sup() > 0.0 {
        let [y0, y1] =
            split_interval(n.re, 0.0).map(|re| large_order(f, Complex::new(re, n.im), z));
        return Some(y0?.convex_hull(y1?));
    }
    if n.abs().inf() < z.abs().sup().max(2.0) {
        return None;
    }

    // Re(n) ≥ 0 hereafter. Both fₙ(z) and f₋ₙ(z) are considered.
    let is_negative = n.re.sup() <= 0.0;
    let n = if is_negative { -n } else { n };
    let w = z * I_ONE_HALF;
    let ln_w = w.ln();
    let g = |a: f64, l: f64| gamma_over_power(a, l, n, ln_w);

    // |sin(n π)| e^(-π |Im(n)|) and |cos(n π)| e^(-π |Im(n)|).
    let u = (Complex::new(n.re, n.im.abs()) * (Complex::I * Interval::TAU)).exp();
    let [s, c] = [-u, u].map(|u| (Complex::ONE + u).abs() * I_ONE_HALF);

    // Let S± be the series for ±n. By DLMF 10.2.2, 10.25.2, and 5.5.3, if f is I or J,
    //   |fₙ(z)| = |wⁿ / Γ(n + 1) S₊| and |f₋ₙ(z)| = |sin(n π) Γ(n) w⁻ⁿ S₋| / π.
    // The others are linear combinations of them (DLMF 10.2.3, 10.27.4).
    let r = w.abs().sqr();
    let s_plus = || abs_series(n, r);
    let s_minus = || abs_series(-n, r).map(|x| x / Interval::PI);
    let sum = |x: Interval, y: Interval| (x - y).abs().convex_hull(x + y);
    // As functions of n, the two terms of Kₙ(z) and Yₙ(z) have poles at integers, which cancel out.
    let is_near_real = n.im.mag() <= 0.5;
    Some(match (f, is_negative) {
        (BesselI | BesselJ, false) => s_plus()? / g(1.0, 0.0),
        (BesselI | BesselJ, true) => s * g(0.0, 1.0) * s_minus()?,
        (BesselK, _) if is_near_real => {
            g(0.0, 0.0) * ratio_to_leading_term(n.re.inf(), w)? * I_ONE_HALF
        }
        (BesselK, _) => {
            let w = sum(g(0.0, 0.0) * s_minus()?, s_plus()? / (s * g(1.0, 1.0)));
            w * Interval::FRAC_PI_2
        }
        (BesselY, false) if is_near_real => {
            g(0.0, 0.0) * ratio_to_leading_term(n.re.inf(), w)? / Interval::PI
        }
        (BesselY, false) => sum(g(0.0, 0.0) * s_minus()?, s_plus()? * c / (s * g(1.0, 0.0))),
        (BesselY, true) => sum(c * g(0.0, 1.0) * s_minus()?, s_plus()? / (s * g(1.0, 1.0))),
        _ => unreachable!(),
    })
}

/// Let A(n) be the ratio of Kₙ(z) to Γ(n) w⁻ⁿ / 2, or that of Yₙ(z) to -Γ(n) w⁻ⁿ / π,
/// where w = z / 2. Returns an enclosure of |A(n)| for Re(n) ≥ ν and |Im(n)| ≤ 1/2,
/// or [`None`] if |w| is too large for a positive lower bound.
fn ratio_to_leading_term(nu: f64, w: Complex) -> Option<Interval> {
    // m is a half-integer such that m ≤ ν. It is exact since it is not too large.
    let m = nu.min(1e6).round() - 0.5;
    let r = w.abs().sqr();
    if r.sup() >= m - 1.0 {
        // The bound of |S₋ - 1| below is at least 1.
        return None;
    }

    // A(n) is an entire function of n. By the maximum modulus principle, |A(n) - 1| is at most
    // its supremum over the boundaries of the rectangles
    //   m + j ≤ Re(n) ≤ m + j + 1, |Im(n)| ≤ 1/2 for j = 0, 1, ….
    // Let S± be the series in `abs_series` for ±n. By DLMF 10.2.3, 10.27.4, and 5.5.3,
    //   A(n) = S₋ - c w²ⁿ S₊ / (Γ(n) Γ(n + 1)),
    // where c = π csc(n π) for K, or c = π cot(n π) for Y. On the boundaries, |c| < 4, and
    // |n - k| ≥ max(m - k, 1/2) for k ∈ ℤ.
    let s_minus_error = series_error(|k| i((m - k).max(0.5)), 0.5, r)?;
    let n = Complex::new(
        interval!(m, f64::INFINITY).unwrap(),
        const_interval!(-0.5, 0.5),
    );
    let g = |a: f64| gamma_over_power(a, 0.0, n, w.ln());
    let error = s_minus_error + i(4.0) * abs_series(n, r)? / (g(0.0) * g(1.0));
    Some(around_one(error))
}

/// Returns an upper bound of ∑ₖ rᵏ / (k! |n + 1| |n + 2| ⋯ |n + k|) for k = 1, 2, …, where
/// |n + k| is at least `n_plus(k)` and d, or [`None`] if too many terms are needed.
fn series_error(n_plus: impl Fn(f64) -> Interval, d: f64, r: Interval) -> Option<Interval> {
    if d == 0.0 {
        return None;
    }
    // Since (k + j)! ≥ k! j!, the sum of the terms after the k-th is at most e^(r/d) times
    // the k-th.
    let factor = exp(r / i(d));
    if factor.sup() == f64::INFINITY {
        return None;
    }
    let mut sum = I_ZERO;
    let mut term = I_ONE;
    for k in 1..=MAX_TERMS {
        let k = f64::from(k);
        term = term * r / (i(k) * n_plus(k));
        sum += term;
        let rest = term * factor;
        if rest.sup() <= 1e-3 {
            return Some(sum + rest);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::{
        bessel::bessel,
        tests::{grid, number, rect},
    };
    use itertools::Itertools;
    use QuaternaryComplexOp::*;

    #[test]
    fn bessel_large_order() {
        for (f, n, [r_x, r_y], z, max_error) in [
            (BesselI, [20.0, -5.0], [2.0, 2.0], [1.0, 1.0], 0.1),
            (BesselI, [20.0, 5.0], [0.0, 0.0], [1.0, 1.0], 0.1),
            (BesselJ, [-20.0, -5.0], [2.0, 2.0], [-1.0, 1.0], 0.1),
            (BesselJ, [-20.0, 5.0], [0.0, 0.0], [-1.0, 1.0], 0.1),
            (BesselK, [20.0, 5.0], [2.0, 2.0], [1.0, 0.0], 0.1),
            (BesselY, [20.0, 5.0], [2.0, 2.0], [1.0, 0.0], 0.1),
            (BesselY, [-20.0, 5.0], [2.0, 2.0], [1.0, 0.0], 0.1),
            // The absolute values of the two terms are comparable.
            (BesselK, [0.2, 20.0], [0.0, 0.5], [1.0, 0.0], 0.5),
            (BesselY, [7.5, 18.4], [0.0, 0.5], [1.0, 0.0], 0.5),
            (BesselY, [-0.2, 20.1], [0.0, 0.0], [0.0, 1.0], 1.5),
            (BesselY, [-0.2, 19.68], [0.0, 0.0], [0.0, 1.0], 1.5),
            (BesselY, [2.5, 3.0], [0.0, 0.0], [1.0, 0.0], 1.0),
            // `n` contains integers.
            (BesselK, [20.0, 0.0], [2.0, 0.0], [1.0, 1.0], 0.1),
            (BesselK, [-20.0, 0.25], [2.0, 0.25], [-1.0, 1.0], 0.1),
            (BesselY, [20.0, 0.25], [2.0, 0.25], [1.0, 1.0], 0.1),
            // The second term of A(n) in `ratio_to_leading_term` is not small.
            (BesselY, [2.5, -0.5], [0.0, 0.0], [-1.0, 0.0], 6.0),
            // `n` is near an integer.
            (BesselJ, [-20.0, 0.25], [0.0, 0.0], [1.0, 0.0], 0.1),
            (BesselY, [-20.0, 0.25], [0.0, 0.0], [1.0, 0.0], 0.1),
            // Re(n) can be of either sign.
            (BesselJ, [0.0, 20.0], [1.0, 1.0], [1.0, 0.0], 0.1),
            // The errors of the series are not small.
            (BesselI, [12.0, 2.0], [0.0, 0.0], [5.0, 0.0], 2.0),
            (BesselI, [-9.0, 1.0], [0.0, 0.0], [5.0, 0.0], 2.0),
        ] {
            let z = number(z[0], z[1]);
            let y = large_order(f, rect(n, [r_x, r_y]), z).unwrap();
            let range = grid(n[0], r_x)
                .cartesian_product(grid(n[1], r_y))
                .map(|(x, y)| bessel(f, number(x, y), z).1)
                .reduce(Interval::convex_hull)
                .unwrap();
            assert!(range.subset(y), "{f:?}, {n:?}, {z:?}: {y:?}, {range:?}");
            let error = (y.sup() / range.sup()).max(range.inf() / y.inf()).ln();
            assert!(error < max_error, "{f:?}, {n:?}, {z:?}: {error}");
        }
    }

    #[test]
    fn bessel_unbounded_order() {
        const X: Interval = const_interval!(200.0, f64::INFINITY);
        let y = const_interval!(1.0, 2.0);
        let at = |f, x, y| large_order(f, Complex::new(x, y), number(5.0, 0.0)).unwrap();
        for f in [BesselI, BesselJ] {
            assert!(at(f, X, y).sup() < 1e-100);
            assert!(at(f, -X, y).inf() > 1e100);
            assert!(at(f, y, X).inf() > 1e100);
            assert!(at(f, -y, X).inf() > 1e100);
        }
        assert!(at(BesselK, X, y).inf() > 1e100);
        assert!(at(BesselK, y, X).sup() < 1e-100);
        assert!(at(BesselY, X, y).inf() > 1e100);
        assert!(at(BesselY, -X, y).inf() > 1e100);
        assert!(at(BesselY, y, X).inf() > 1e100);
        assert!(at(BesselY, -y, X).inf() > 1e100);
    }
}
