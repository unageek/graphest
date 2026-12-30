//! The evaluation of ζ(s, a) by numerical integration.
//!
//! For Re(a) > 1/2,
//!
//!   ζ(s, a) = 1 / (s - 1) ∫ f(x) dx, where f(x) = π/2 z(x)¹⁻ˢ sech²(π x), z(x) = a - 1/2 + i x,
//!
//! and the integral is over x ∈ ℝ (F. Johansson and I. V. Blagouchine, Math. Comp. 88 (2019),
//! 1829–1850, Theorem 1). It is replaced with the sum 1/n ∑ₖ f(k / n) over k ∈ ℤ (the trapezoidal
//! rule). If f is analytic for |Im(x)| ≤ d, the error is at most
//! (I(d) + I(-d)) / (e^(2π n d) - 1), where I(y) = ∫ |f(x + i y)| dx.

use crate::{
    arb_interval_set_ops::{atan2, cos, exp, ln},
    interval_set_ops::{
        complex::{arithmetic::Complex, disk::Disk, taylor_model::TaylorModel, zeta::power_sum},
        point, I_ONE, I_TWO, I_ZERO,
    },
};
use inari::Interval;
use std::f64::consts::TAU;

/// The number d. It must be less than 1/2, since the poles of sech²(π x) closest to ℝ are ±i/2.
const D: f64 = 0.4;

/// Returns an upper bound of log(∫ |(z + i x)⁻ˢ| π/2 sech²(π x) dx), where the integral is over
/// x ∈ ℝ. Re(s) must be negative, and Re(z) must be positive.
fn ln_integral_bound(s: Complex, z: Complex) -> Interval {
    // Let s = -ν + i t. Then log|(z + i x)⁻ˢ| = ν log|z + i x| + t ph(z + i x). Each of the two
    // terms is bounded by a linear function of |x| whose slope is at most 5/2. The integral that
    // remains is ∫ e^(5 |x|) π/2 sech²(π x) dx ≤ 4π / (2π - 5) < e^2.3.
    let max_slope = point(2.5);
    let nu = -s.re;
    let t = point(s.im.mag());
    let [abs, x] = [z.abs().sup(), z.re.inf()].map(point);
    // log|z + i x| ≤ log(|z| + |x|) ≤ log(r) - 1 + (|z| + |x|) / r for any r > 0.
    // The slope is ν / r.
    let r = abs.max(point(nu.sup()) / max_slope);
    let ln_abs = ln(r) - I_ONE + abs / r;
    // |ph(z + i x) - ph(z)| ≤ 2 tan⁻¹(|x| / (2 Re(z)))
    // ≤ 2 (tan⁻¹(c) - c / (1 + c²)) + |x| / (Re(z) (1 + c²)) for any c ≥ 0.
    // The slope is |t| / (Re(z) (1 + c²)).
    let c = (t / (max_slope * x) - I_ONE).max(I_ZERO).sqrt();
    let ph = I_TWO * (atan2(c, I_ONE) - c / (I_ONE + c.sqr()));
    nu * ln_abs + s.im * z.ln().im + t * ph + point(2.3)
}

/// Returns an upper bound of log(I(d) + I(-d)) for the function f of s and z(0) = `z`, where `s1` is
/// s - 1, or [`None`] unless Re(s) < 1 and Re(z) > d.
fn ln_shifted_integrals_bound(s1: Complex, z: Complex) -> Option<Interval> {
    if s1.re.sup() >= 0.0 || z.re.inf() <= D {
        return None;
    }
    // |sech²(π (x ± i d))| ≤ sech²(π x) / cos²(π d).
    let [b0, b1] = [-D, D].map(|d| ln_integral_bound(s1, z + Complex::ONE * point(d)));
    Some(b0.max(b1) + Interval::LN_2 - I_TWO * ln(cos(Interval::PI * point(D))))
}

/// Returns the model of ζ(s, a), or [`None`] if the box is too wide or |s| is too large.
/// Re(s) must be negative at the center of the box. The truncation errors are about `target`
/// relative to the largest terms.
pub(super) fn quadrature(
    s: TaylorModel<2>,
    a: TaylorModel<2>,
    target: f64,
) -> Option<TaylorModel<2>> {
    let s1 = s - 1.0;
    let shift = shift(s, a)?;
    let z = a + (shift - 0.5);
    let ln_bound = ln_shifted_integrals_bound(s1.range().into(), z.range().into())?;
    let n = sampling_rate(s1, z, ln_bound.sup(), target)?;
    let e = trapezoidal_error_bound(ln_bound, n);
    let integral = trapezoidal_sum(s1, z, n, target)? + Disk::error(e);
    Some(power_sum(s, a, shift)? + integral * s1.recip()?)
}

/// Returns the number n of nodes per unit length for which the error of the trapezoidal rule is
/// about `target` relative to the largest terms, or [`None`] if n is too large.
/// `ln_bound` is log(I(d) + I(-d)). The enclosure of ζ is correct for any n.
fn sampling_rate(s1: TaylorModel<2>, z: TaylorModel<2>, ln_bound: f64, target: f64) -> Option<f64> {
    const MAX_RATE: f64 = 160.0;
    let [[sigma, t], [x0, y0]] = [s1, z].map(TaylorModel::center);
    // |f(x)| is the largest near x = 0 or ±Re(1 - s) / 2π.
    let x = sigma / TAU;
    let ln_max = [-x, 0.0, x]
        .map(|x| t * (y0 + x).atan2(x0) - sigma * x0.hypot(y0 + x).ln() - TAU * x.abs())
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    let n = ((ln_bound - ln_max - target.ln()) / (TAU * D))
        .ceil()
        .max(6.0);
    (n <= MAX_RATE).then_some(n)
}

/// Returns an integer n ≥ 0 such that Re(a) + n > d + 1/2 and the cancellation in the integral
/// for ζ(s, a + n) is not severe, or [`None`] if n is too large.
fn shift(s: TaylorModel<2>, a: TaylorModel<2>) -> Option<f64> {
    const MAX_SHIFT: f64 = 50.0;
    // The cancellation gets more severe with Re(a), but it is also severe if |z(x)¹⁻ˢ| can grow
    // faster than e^(2π |x|), which is avoided if Re(a) ≥ |Im(s)| / 2π.
    let [_, t] = s.center();
    // The slack of 0.05 avoids a larger n if Re(a) is only slightly less than the limit.
    let min = (t.abs() / TAU).max(1.0) - 0.05;
    let re = Complex::from(a.range()).re;
    let n = (min - re.inf()).ceil().max(0.0);
    (n <= MAX_SHIFT).then_some(n)
}

/// Returns an upper bound of the sum of |f(x + j / n)| / |f(x)| over j = `sign`, 2 `sign`, …,
/// where `sign` is ±1, or [`None`] if |f| is not proved to decrease fast enough. x must be 0
/// or have the same sign as `sign`. `s1`, `z`, and `q` are s - 1, z(x), and e^(-2π |x|).
fn tail_bound(s1: Complex, z: Complex, q: Interval, sign: f64, n: f64) -> Option<Interval> {
    // The derivative of log|f(x)| with respect to |x| is at most
    // |s - 1| / |z(x)| - 2π tanh(π |x|), where tanh(π |x|) ≥ 1 - 2 q. This bound decreases
    // with |x| if Im(z(x)) is 0 or has the same sign as `sign`. If it is -λ < 0, the sum is at most
    // 1 / (e^(λ / n) - 1) ≤ n / λ.
    let lambda = Interval::TAU * (I_ONE - I_TWO * q) - s1.abs() / z.abs();
    ((z.im * point(sign)).inf() >= 0.0 && lambda.inf() > 0.0).then(|| point(n) / lambda)
}

/// Returns an upper bound of the error of the trapezoidal rule, where `ln_bound` is
/// log(I(d) + I(-d)).
fn trapezoidal_error_bound(ln_bound: Interval, n: f64) -> Interval {
    exp(ln_bound) / (exp(Interval::TAU * point(n) * point(D)) - I_ONE)
}

/// Returns the model of 1/n ∑ₖ f(k / n), or [`None`] if the box is too wide or too many terms
/// are required. The sum of the omitted terms is at most `target` relative to that of
/// the absolute values of the others.
fn trapezoidal_sum(
    s1: TaylorModel<2>,
    z: TaylorModel<2>,
    n: f64,
    target: f64,
) -> Option<TaylorModel<2>> {
    const MAX_NODES: u32 = 2500;
    let disk = |x: Interval| Disk::from(Complex::ONE * x);
    let step = disk(exp(-Interval::TAU / point(n)));
    let s1_range = Complex::from(s1.range());
    let mut sum = TaylorModel::from(0.0);
    let mut abs_sum = 0.0;
    // The terms are larger on the side where x has the same sign as Im(s).
    let sign = 1.0_f64.copysign(s1.center()[1]);
    for (sign, k0) in [(sign, 0), (-sign, 1)] {
        let mut q = if k0 == 0 { Disk::from(1.0) } else { step };
        let mut k = k0;
        loop {
            // π/2 sech²(π x) = 2π q / (1 + q)², where q = e^(-2π |x|).
            let x = point(sign * f64::from(k)) / point(n);
            let zx = z + Disk::from(Complex::I * x);
            // z(x)¹⁻ˢ alone can overflow, so q is included in the exponent.
            let ln_q = disk(-Interval::TAU * x.abs());
            let term = (-s1 * zx.ln()? + ln_q).exp() * (q + Disk::from(1.0)).recip()?.sqr();
            sum = sum + term;
            let size = term.range().mag();
            if !size.is_finite() {
                return None;
            }
            abs_sum += size;
            // The bound of the rest is not much less than `size`.
            let tail = (size <= target * abs_sum)
                .then(|| tail_bound(s1_range, zx.range().into(), q.abs(), sign, n))
                .flatten();
            if let Some(tail) = tail {
                let rest = point(size) * tail;
                if rest.sup() <= target * abs_sum {
                    sum = sum + Disk::error(rest);
                    break;
                }
            }
            if k >= MAX_NODES {
                return None;
            }
            k += 1;
            q = q * step;
        }
    }
    Some(sum * disk(Interval::TAU / point(n)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::number;
    use itertools::Itertools;
    use std::f64::consts::{FRAC_PI_2, PI};

    #[test]
    fn integral_and_tail_bounds() {
        for ([sigma, t], [x0, y0]) in [
            ([-1.5, 0.0], [0.5, 0.0]),
            // |f| is not monotonic for x < 0.
            ([-1.5, -6.0], [0.1, 2.0]),
            ([-6.5, 6.0], [0.1, -0.5]),
            ([-20.0, 0.0], [6.0, 10.0]),
            ([-1.5, 20.0], [6.0, 10.0]),
        ] {
            // |f(x)|, where s - 1 = σ + i t and z(0) = x₀ + i y₀.
            let f = |x: f64| {
                let y = y0 + x;
                let abs = (t * y.atan2(x0) - sigma * x0.hypot(y).ln()).exp();
                abs * FRAC_PI_2 / (PI * x).cosh().powi(2)
            };
            let s1 = number(sigma, t);

            let h = 0.001;
            let integral = (-20000..=20000)
                .map(|i| h * f(h * f64::from(i)))
                .sum::<f64>();
            let bound = ln_integral_bound(s1, number(x0, y0));
            assert!(bound.sup() > integral.ln(), "{bound:?}, {integral}");

            let n = 8.0;
            for sign in [-1.0, 1.0] {
                let node = |k: i32| sign * f64::from(k) / n;
                let bounds = (0..=200)
                    .filter_map(|k| {
                        let x = node(k);
                        let q = point((-TAU * x.abs()).exp());
                        Some((k, tail_bound(s1, number(x0, y0 + x), q, sign, n)?))
                    })
                    .collect_vec();
                assert!(!bounds.is_empty());
                for (k, bound) in bounds {
                    let tail = (1..100).map(|j| f(node(k + j))).sum::<f64>() / f(node(k));
                    assert!(bound.sup() > tail, "{bound:?}, {tail}");
                }
            }
        }
    }

    #[test]
    fn trapezoidal_errors() {
        let (s1, z) = (-2.5, 1.0);
        let ln_bound = ln_shifted_integrals_bound(number(s1, 0.0), number(z, 0.0)).unwrap();
        let sum = |n: f64| {
            let sum = trapezoidal_sum(s1.into(), z.into(), n, 1e-12).unwrap();
            sum.center()[0]
        };
        // The error for n = 24 is negligible.
        let error = (sum(2.0) - sum(24.0)).abs();
        let bound = trapezoidal_error_bound(ln_bound, 2.0);
        assert!(bound.sup() > error && bound.sup() < 100.0 * error);
    }
}
