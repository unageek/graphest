//! Enclosures of the absolute values of the Bessel functions for large arguments.

use crate::{
    arb_interval_set_ops::exp,
    ast::QuaternaryComplexOp,
    interval_set_ops::{
        complex::arithmetic::{infimum, supremum, Complex},
        hypot, I_ONE, I_TWO, I_ZERO,
    },
};
use inari::{const_interval, interval, Interval};

/// Returns the range of |e^(-w) / √w| for w = u + i v if |w| ≥ 1/2.
fn exp_over_sqrt(u: Interval, v: Interval) -> Interval {
    // It decreases with u and |v|.
    let at = |u: Interval, v: Interval| exp(-u) / hypot(u, v).sqrt();
    let v = v.abs();
    interval!(
        at(supremum(u), supremum(v)).inf(),
        at(infimum(u), infimum(v)).sup()
    )
    .unwrap()
}

/// Returns an enclosure of |fₙ(z)|, which is narrow if |n|² is small compared with |z|,
/// or [`None`] if |z| can be less than 1. Either Re(z) or Im(z) must be nonnegative on `z`
/// unless n is a real integer and `f` is I or J.
pub(super) fn large_argument(f: QuaternaryComplexOp, n: Complex, z: Complex) -> Option<Interval> {
    use QuaternaryComplexOp::*;
    let abs_z = z.abs();
    if abs_z.inf() < 1.0 {
        return None;
    }

    // By DLMF 10.40.10–12 for l = 1, if |arg(z)| ≤ π,
    //   Kₙ(z) = √(π/2) e^(-z) / √z (1 + R), where |R| ≤ δ e^δ for δ = (π/2) |n² - 1/4| / |z|.
    let quarter = Complex::ONE * const_interval!(0.25, 0.25);
    let delta = Interval::FRAC_PI_2 * (n.sqr() - quarter).abs() / abs_z;
    let factor = (I_ONE + Complex::square(delta * exp(delta)).re).max(I_ZERO);

    // The other functions are linear combinations of Kₙ(w) and Kₙ(-w), where w is z or -i z.
    let t = Interval::FRAC_PI_2 * n.im;
    let [x, y] = [z.re, z.im];
    let terms = match f {
        BesselK => return Some(exp_over_sqrt(x, y) * factor * Interval::FRAC_PI_2.sqrt()),
        BesselI => {
            // i π Iₙ(z) = ±(Kₙ(e^(∓i π) z) - e^(±i π n) Kₙ(z)) for ±Im(z) ≥ 0 (DLMF 10.34.3).
            let c = exp(-I_TWO * t);
            let c = if y.inf() >= 0.0 {
                c
            } else {
                c.convex_hull(exp(I_TWO * t))
            };
            [exp_over_sqrt(-x, y), exp_over_sqrt(x, y) * c]
        }
        _ => {
            // If Re(z) ≥ 0 (DLMF 10.27.9, 10.27.10),
            //   i π Jₙ(z) = e^(-i π n / 2) Kₙ(-i z) - e^(i π n / 2) Kₙ(i z),
            //   -π Yₙ(z) = e^(-i π n / 2) Kₙ(-i z) + e^(i π n / 2) Kₙ(i z).
            // If Re(z) ≤ 0, for w = e^(-i π) z (DLMF 10.11.1, 10.11.2),
            //   Jₙ(z) = e^(i π n) Jₙ(w),
            //   Yₙ(z) = e^(-i π n) Yₙ(w) + 2 i cos(n π) Jₙ(w).
            let right = exp(t);
            let left = if f == BesselJ {
                exp(const_interval!(-3.0, -3.0) * t)
            } else {
                let u = n * (Complex::I * Interval::PI);
                (u.exp() + (-u).exp() * I_TWO).abs() * exp(-t)
            };
            let c = if x.inf() >= 0.0 {
                right
            } else if x.sup() <= 0.0 {
                left
            } else {
                right.convex_hull(left)
            };
            [exp_over_sqrt(-y, x) * exp(-t), exp_over_sqrt(y, x) * c]
        }
    };
    let [a, b] = terms.map(|x| x * factor / Interval::TAU.sqrt());
    Some((a - b).abs().convex_hull(a + b))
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
    fn bessel_large_argument() {
        for (f, n, z, [r_x, r_y], max_error) in [
            (BesselK, [0.5, 1.0], [200.0, -5.0], [2.0, 2.0], 0.1),
            (BesselK, [0.5, 1.0], [-200.0, 5.0], [2.0, 2.0], 0.1),
            (BesselK, [0.5, 1.0], [5.0, 200.0], [2.0, 100.0], 0.1),
            // The absolute values of the two terms are comparable.
            (BesselI, [0.5, 1.0], [-1.0, 200.0], [0.0, 2.0], 0.1),
            (BesselI, [0.5, -1.0], [2.0, 200.0], [0.0, 2.0], 0.1),
            (BesselJ, [0.5, 1.0], [200.0, 2.0], [2.0, 0.0], 0.1),
            (BesselJ, [0.5, -1.0], [-200.0, 2.0], [2.0, 0.0], 0.1),
            (BesselY, [0.5, 1.0], [200.0, 2.0], [2.0, 0.0], 0.1),
            (BesselY, [0.5, 1.0], [-200.0, 2.5], [2.0, 0.0], 0.1),
            (BesselY, [0.5, -1.0], [-200.0, 2.0], [2.0, 0.0], 0.1),
        ] {
            let y = large_argument(f, rect(n, [0.0; 2]), rect(z, [r_x, r_y])).unwrap();
            let range = grid(z[0], r_x)
                .cartesian_product(grid(z[1], r_y))
                .map(|(x, y)| bessel(f, number(n[0], n[1]), number(x, y)).1)
                .reduce(Interval::convex_hull)
                .unwrap();
            assert!(range.subset(y), "{f:?}, {n:?}, {z:?}: {y:?}, {range:?}");
            let error = (y.sup() / range.sup()).max(range.inf() / y.inf()).ln();
            assert!(error < max_error, "{f:?}, {n:?}, {z:?}: {error}");
        }
    }

    #[test]
    fn bessel_unbounded_argument() {
        const X: Interval = const_interval!(100.0, f64::INFINITY);
        let y = const_interval!(1.0, 2.0);
        let n = number(0.5, 1.0);
        let at = |f, x, y| large_argument(f, n, Complex::new(x, y)).unwrap();
        assert!(at(BesselI, X, y).inf() > 1e40);
        assert!(at(BesselK, X, y).sup() < 1e-40);
        assert!(at(BesselK, -X, y).inf() > 1e40);
        assert!(at(BesselJ, X, y).sup() < 1.0);
        assert!(at(BesselJ, y, X).inf() > 1e40);
        assert!(at(BesselY, -X, y).sup() < 10.0);
    }
}
