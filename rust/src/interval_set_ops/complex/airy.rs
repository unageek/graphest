//! The Airy functions Ai(z) and Bi(z) and their derivatives for complex z.
//!
//! Ai and Bi are entire functions, and are solutions w of the equation w'' = z w (DLMF 9.2.1).
//! Their values at the centers of boxes are obtained from [`Series`]. Over the boxes, they are
//! approximated by linear functions, whose errors are bounded by means of the equation.

use crate::{
    arb::Acb,
    arb_interval_set_ops::{complex_airy_at, cosh, exp},
    ast::{BinaryComplexOp, ComplexPart},
    interval_set::TupperIntervalSet,
    interval_set_ops::{
        complex::{
            arithmetic::{infimum, intersection, part_of, supremum, Complex},
            disk::Disk,
            re_sqrt,
            scaled::Scaled,
            taylor_model::TaylorModel,
            I_ONE_HALF, POSITIVE,
        },
        hypot, i, I_ONE, I_TWO, I_ZERO,
    },
};
use inari::{const_interval, interval, Decoration, Interval};
use kevy_hash::FxHashMap;
use std::cell::RefCell;

impl TupperIntervalSet {
    /// Evaluates `part` of f(x + i y), where x is `self`, and f is Ai, Ai', Bi, or Bi'.
    pub fn airy_part(&self, y: &Self, f: BinaryComplexOp, part: ComplexPart) -> Self {
        use BinaryComplexOp::*;
        let real = || match f {
            AiryAi => self.airy_ai(),
            AiryAiPrime => self.airy_ai_prime(),
            AiryBi => self.airy_bi(),
            AiryBiPrime => self.airy_bi_prime(),
            _ => unreachable!(),
        };
        Self::part_from_real_fn(real, &[y], part).unwrap_or_else(|| {
            Self::map_n([self, y], None, |[x, y]| {
                let w = part_of(airy(f, Complex::new(x, y)), part);
                ([w, Interval::EMPTY, Interval::EMPTY], Decoration::Com)
            })
        })
    }
}

/// The Taylor series of w / 2^`exponent` around z₀ in t = (z - z₀) / h for |t| ≤ 1,
/// where w is Ai or Bi, and |w(z₀)| or |w'(z₀)| is about 2^`exponent`.
struct Series {
    h: f64,
    b: [Disk; TERMS],
    exponent: i32,
    /// A disk centered at 0 whose radius is at least ∑ₖ k |bₖ| for k ≥ [`TERMS`].
    error: Disk,
}

impl Series {
    /// `values` are w(z₀) and w'(z₀). Returns [`None`] if they are too large or too small.
    fn new(z0: Disk, h: f64, values: [Acb; 2]) -> Option<Self> {
        let [w, dw] = values;
        let k = w.log2_mag().max(dw.log2_mag()).trunc();
        if k.is_nan() || k.abs() > f64::from(Scaled::<1>::MAX_EXPONENT) {
            return None;
        }
        let exponent = k as i32;
        let [w, dw] = [w, dw].map(|w| w.mul_pow2(-exponent).into());

        // k (k - 1) bₖ = h² (z₀ bₖ₋₂ + h bₖ₋₃).
        let mut b = [Disk::from(0.0); TERMS];
        b[0] = w;
        b[1] = dw * h;
        let h2 = Disk::from(h) * h;
        for k in 2..TERMS {
            let mut sum = z0 * b[k - 2];
            if k >= 3 {
                sum = sum + b[k - 3] * h;
            }
            b[k] = h2 * sum / (k * (k - 1)) as f64;
        }

        // Let cₖ = k |bₖ|, K = `TERMS`, q = h² (|z₀| + h) / ((K - 1) (K - 3)), and M be the maximum
        // of cₖ for K - 3 ≤ k < K. Then cₖ ≤ q max(cₖ₋₂, cₖ₋₃) for k ≥ K. Hence each of the first
        // three terms of ∑ₖ cₖ for k ≥ K is at most q M, each of the next three is at most q² M, ….
        let n = i(TERMS as f64);
        let three = const_interval!(3.0, 3.0);
        let q = i(h).sqr() * (i(z0.mag()) + i(h)) / ((n - I_ONE) * (n - three));
        let m = (TERMS - 3..TERMS)
            .map(|k| i(k as f64) * i(b[k].mag()))
            .fold(I_ZERO, Interval::max);
        (q.sup() < 1.0).then(|| Self {
            h,
            b,
            exponent,
            error: Disk::disk(three * q * m / (I_ONE - q)),
        })
    }

    /// Returns w / 2^`exponent` and w' / 2^`exponent` at z₀ + h t.
    fn eval(&self, t: Disk) -> [Disk; 2] {
        let zero = Disk::from(0.0);
        let (w, dw) =
            (self.b.iter().rev()).fold((zero, zero), |(w, dw), &b| (w * t + b, dw * t + w));
        [w + self.error, (dw + self.error) * self.h.recip()]
    }
}

/// The maximum number of elements of the cache.
const CACHE_CAPACITY: usize = 4096;

/// The number of terms of [`Series`].
const TERMS: usize = 40;

/// Returns enclosures of f(z) and |f(z)|, where f is Ai, Ai', Bi, or Bi'.
fn airy(f: BinaryComplexOp, z: Complex) -> (Complex, Interval) {
    use BinaryComplexOp::*;
    let on_wide_box = || {
        let abs = large_argument(f, z).unwrap_or(POSITIVE);
        (Complex::square(abs), abs)
    };
    let disk = Disk::from(z);
    if !disk.rad().is_finite() {
        return on_wide_box();
    }
    let z0 = Disk::from(z.mid());
    let Some(([w, dw], exponent)) = values_at(f, z0) else {
        return on_wide_box();
    };

    // Let r be the radius of the box, t = z - z₀, and |z| ≤ R on the box.
    // |w(z)| ≤ W(|t|), where W is the solution of W'' = R W with the initial values |w(z₀)| and
    // |w'(z₀)|. Let δ = cosh(√R r) - 1. Since sinh(x) / x - 1 ≤ (cosh(x) - 1) / 3,
    //   |w(z) - w(z₀) - w'(z₀) t| ≤ e for e = δ (|w(z₀)| + |w'(z₀)| r / 3),
    //   |w'(z) - w'(z₀) - z₀ w(z₀) t| ≤ δ (|w'(z₀)| + R |w(z₀)| r / 3) + max |w| r² / 2.
    let third = I_ONE / const_interval!(3.0, 3.0);
    let (r, max_z) = (i(disk.rad()), i(disk.mag()));
    let delta = cosh(max_z.sqrt() * r) - I_ONE;
    let [abs_w, abs_dw] = [w, dw].map(|w| i(w.mag()));
    let e = delta * (abs_w + abs_dw * r * third);
    let [z_model] = TaylorModel::variables([z]);
    let t = z_model + -z0;
    let model = if matches!(f, AiryAi | AiryBi) {
        t * dw + w + Disk::disk(e)
    } else {
        let max_w = abs_w + abs_dw * r + e;
        let e = delta * (abs_dw + max_z * abs_w * r * third) + max_w * r.sqr() * I_ONE_HALF;
        t * (z0 * w) + dw + Disk::disk(e)
    };
    let w = Scaled { model, exponent }.eval([z]);
    if model.is_tight() {
        w
    } else {
        intersection(w, on_wide_box())
    }
}

/// Returns an enclosure of |f(z)|, where f is Ai, Ai', Bi, or Bi', or [`None`] if |z| can be
/// less than 1.
fn large_argument(f: BinaryComplexOp, z: Complex) -> Option<Interval> {
    use BinaryComplexOp::*;
    let abs_z = z.abs();
    if abs_z.inf() < 1.0 {
        return None;
    }
    // f(conj(z)) = conj(f(z)).
    let (x, y) = (z.re, z.im.abs());
    let is_derivative = matches!(f, AiryAiPrime | AiryBiPrime);

    // Let ζ = (2/3) z^(3/2), and E±(z) = |z|^α e^(±Re(ζ)) / (2 √π), where α is 1/4 for
    // the derivatives, or -1/4 otherwise. By DLMF 9.7.5, 9.7.6, and 9.7.17 for n = 1,
    // where χ(7/6) + 1 < 8/3, if |arg(z)| ≤ 2π/3,
    //   |f(z)| = E₋(z) |1 + R| for f = Ai or Ai', where |R| ≤ (8/3) (c / 72) / |ζ|,
    // and c is 7 for the derivative, or 5 otherwise.
    let c = i(if is_derivative { 7.0 } else { 5.0 });
    let error = c / (i(18.0) * abs_z * abs_z.sqrt());
    let factor = (I_ONE + Complex::square(error).re).max(I_ZERO);

    // Re(ζ) = (2/3) Re(√z) (2 x - |z|) increases with x and decreases with y. So does E₊(z),
    // and E₋(z) does the opposite, if |Re(α / z)| ≤ Re(√z) and |Im(α / z)| ≤ Im(√z), since
    // the derivatives of α log(z) ± ζ are α / z ± √z. The conditions hold for |z| ≥ 1
    // if x ≥ 0 or y √|z| ≥ 1/2.
    let is_monotone = x.inf() >= 0.0 || (i(y.inf()) * i(abs_z.inf()).sqrt()).inf() >= 0.5;
    let at = |x: Interval, y: Interval| {
        let r = hypot(x, y);
        let re_zeta = re_sqrt(x, y) * (I_TWO * x - r) * I_TWO / const_interval!(3.0, 3.0);
        let s = (if is_monotone { r } else { abs_z }).sqrt().sqrt();
        let s = if is_derivative { s } else { s.recip() };
        [-re_zeta, re_zeta].map(|t| s * exp(t) * I_ONE_HALF / Interval::PI.sqrt())
    };
    let [minus0, plus0] = at(infimum(x), supremum(y));
    let [minus1, plus1] = at(supremum(x), infimum(y));
    let minus = interval!(minus1.inf(), minus0.sup()).unwrap() * factor;
    let plus = interval!(plus0.inf(), plus1.sup()).unwrap() * factor;

    // By DLMF 9.2.10–12, f(z) is the sum of two terms whose absolute values are E₋(z) |1 + R₋|
    // and k E₊(z) |1 + R₊|, where R± satisfy the same inequality as R, and k is `near`
    // if arg(z) ≤ 2π/3, or `far` if arg(z) ≥ 2π/3.
    let near = i(if matches!(f, AiryAi | AiryAiPrime) {
        0.0
    } else {
        2.0
    });
    let far = I_ONE;
    // arg(z) ≤ 2π/3 if and only if this is nonnegative.
    let side = y + const_interval!(3.0, 3.0).sqrt() * x;
    let k = if side.inf() >= 0.0 {
        near
    } else if side.sup() <= 0.0 {
        far
    } else {
        near.convex_hull(far)
    };
    let plus = k * plus;
    Some((minus - plus).abs().convex_hull(minus + plus))
}

/// Returns enclosures of w(z) / 2ᵏ and w'(z) / 2ᵏ for some k, and k, or [`None`] if |w(z)| is
/// too large or too small, where w is Ai if `f` is Ai or Ai', or Bi otherwise.
fn values_at(f: BinaryComplexOp, z: Disk) -> Option<([Disk; 2], i32)> {
    use BinaryComplexOp::*;
    thread_local! {
        static CACHE: RefCell<FxHashMap<[u64; 3], [Option<Series>; 2]>> = RefCell::default();
    }

    // The series converges rapidly since √(|z| + h) h ≤ √12.
    let h = (2.0 / z.mag().max(1.0).sqrt()).log2().floor().exp2();
    let [x, y] = TaylorModel::<1>::from(z)
        .center()
        .map(|x| (x / h).round() * h);
    let z0 = Disk::new(x, y, 0.0);
    CACHE.with_borrow_mut(|cache| {
        if cache.len() >= CACHE_CAPACITY {
            cache.clear();
        }
        // -0.0 is replaced with 0.0.
        let key = [x, y, h].map(|x| (x + 0.0).to_bits());
        let [ai, bi] = cache.entry(key).or_insert_with(|| {
            let [ai, d_ai, bi, d_bi] = complex_airy_at([x, y]);
            [[ai, d_ai], [bi, d_bi]].map(|values| Series::new(z0, h, values))
        });
        let series = if matches!(f, AiryAi | AiryAiPrime) {
            ai
        } else {
            bi
        };
        let series = series.as_ref()?;
        Some((series.eval((z - z0) * h.recip()), series.exponent))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::{number, rect, samples, set};
    use inari::interval;
    use itertools::Itertools;
    use BinaryComplexOp::*;

    #[test]
    fn airy_bounds() {
        for (f, z, r, max_ratio) in [
            (AiryAi, [1.0, 2.0], 0.125, 1.5),
            (AiryAi, [-6.0, 1.0], 0.0625, 1.5),
            (AiryAiPrime, [0.0, 0.0], 0.125, 3.0),
            (AiryAiPrime, [-3.0, 4.0], 0.0625, 1.5),
            (AiryBi, [5.0, -2.0], 0.0625, 1.5),
            (AiryBi, [-0.5, 0.5], 1.0, 5.0),
            (AiryBiPrime, [2.0, 2.0], 0.5, 5.0),
        ] {
            let (w, abs) = airy(f, rect(z, [r; 2]));
            let ranges = samples(z, r)
                .into_iter()
                .map(|z| {
                    let (w, abs) = airy(f, z);
                    [w.re, w.im, abs].map(|x| i(x.mid()))
                })
                .reduce(|x, y| [0, 1, 2].map(|k| x[k].convex_hull(y[k])))
                .unwrap();
            for (y, range) in [w.re, w.im, abs].into_iter().zip(ranges) {
                assert!(range.subset(y), "{f:?}, {z:?}: {y:?}, {range:?}");
                let ratio = y.wid() / range.wid();
                assert!(ratio < max_ratio, "{f:?}, {z:?}: {ratio}");
            }
        }
    }

    #[test]
    fn airy_extreme_arguments() {
        let xs = [
            (0.0, 0.0),
            (5e-324, 5e-324),
            (-3.0, 1e8),
            (1e5, 1e5),
            (f64::MAX, f64::MAX),
            (f64::MAX, f64::INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
        ]
        .map(|(a, b)| interval!(a, b).unwrap());
        for (x, y) in xs.into_iter().cartesian_product(xs) {
            for f in [AiryAi, AiryAiPrime, AiryBi, AiryBiPrime] {
                let w = set(x).airy_part(&set(y), f, ComplexPart::Re);
                assert!(!w.is_empty(), "{f:?}, {x:?}, {y:?}");
            }
        }
        // |Bi(z)| → ∞ as Re(z) → ∞.
        let [x, y] = [(100.0, f64::INFINITY), (1.0, 2.0)].map(|(a, b)| interval!(a, b).unwrap());
        let (_, abs) = airy(AiryBi, Complex::new(x, y));
        assert!(abs.inf() > 1e100, "{abs:?}");
        // |Ai(z)| is greater than `f64::MAX`, but the signs are known.
        let (w, _) = airy(AiryAi, rect([-150.0, 150.0], [1e-3; 2]));
        assert!(w.re.inf() == f64::MAX || w.re.sup() == f64::MIN, "{w:?}");
    }

    #[test]
    fn airy_large_argument() {
        for (f, z, r, max_error) in [
            (AiryAi, [20.0, -5.0], 2.0, 0.01),
            (AiryAiPrime, [-5.0, 20.0], 2.0, 0.01),
            (AiryAi, [-10.0, 17.0], 2.0, 0.01),
            (AiryBi, [-10.0, 17.0], 2.0, 0.01),
            // The absolute values of the two terms are comparable.
            (AiryAi, [-30.0, 0.5], 0.05, 0.02),
            (AiryAiPrime, [-30.0, 0.5], 0.05, 0.02),
            (AiryBi, [-30.0, 0.5], 0.05, 0.02),
            (AiryBiPrime, [-30.0, 0.5], 0.05, 0.02),
            (AiryBi, [10.0, 17.0], 0.05, 0.2),
            (AiryBiPrime, [10.0, 17.0], 0.05, 0.5),
        ] {
            let y = large_argument(f, rect(z, [r; 2])).unwrap();
            let range = samples(z, r)
                .into_iter()
                .map(|z| airy(f, z).1)
                .reduce(Interval::convex_hull)
                .unwrap();
            assert!(range.subset(y), "{f:?}, {z:?}: {y:?}, {range:?}");
            let error = (y.sup() / range.sup()).max(range.inf() / y.inf()).ln();
            assert!(error < max_error, "{f:?}, {z:?}: {error}");
        }

        for (f, x, y, z) in [
            // E±(z) are not monotone, and |f(z)| is the maximum for real z.
            (
                AiryAi,
                (-60.0, -30.0),
                (0.0, 0.01),
                [-30.217918124468574, 0.0],
            ),
            (
                AiryAiPrime,
                (-60.0, -30.0),
                (0.0, 0.01),
                [-59.64473935594259, 0.0],
            ),
            // arg(z) can be on both sides of 2π/3, and Ai(z) is nearly 0.
            (
                AiryAi,
                (-30.0, -1.0),
                (0.0, 10.0),
                [-2.338107410459767, 0.0],
            ),
            // The errors of the two terms are different, and Bi'(z) is nearly 0.
            (AiryBiPrime, (0.2113, 0.2113), (1.11, 1.11), [0.2113, 1.11]),
        ] {
            let [x, y] = [x, y].map(|(a, b)| interval!(a, b).unwrap());
            let w = large_argument(f, Complex::new(x, y)).unwrap();
            let (_, v) = airy(f, number(z[0], z[1]));
            assert!(v.subset(w), "{f:?}, {z:?}: {v:?}, {w:?}");
        }

        const X: Interval = const_interval!(100.0, f64::INFINITY);
        let y = const_interval!(1.0, 2.0);
        let at = |f, x| large_argument(f, Complex::new(x, y)).unwrap();
        for (f, g) in [(AiryAi, AiryBi), (AiryAiPrime, AiryBiPrime)] {
            assert!(at(f, X).sup() < 1e-100);
            assert!(at(g, X).inf() > 1e100);
            assert!(at(f, -X).inf() > 1e3);
            assert!(at(g, -X).inf() > 1e3);
        }
    }

    #[test]
    fn airy_series() {
        // h are so large that the errors due to omitting terms are not negligible.
        for (z0, h) in [([0.0, 0.0], 4.5), ([2.0, -1.0], 4.0), ([-20.0, 0.5], 2.5)] {
            let [ai, d_ai, bi, d_bi] = complex_airy_at(z0);
            for (k, values) in [[ai, d_ai], [bi, d_bi]].into_iter().enumerate() {
                let series = Series::new(Disk::new(z0[0], z0[1], 0.0), h, values).unwrap();
                assert!(series.error.rad() < 0.01, "{z0:?}: {:?}", series.error);
                for t in [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.5, -0.75]] {
                    let ws = complex_airy_at([z0[0] + h * t[0], z0[1] + h * t[1]]);
                    let vs = series.eval(Disk::new(t[0], t[1], 0.0));
                    for (w, v) in ws.into_iter().skip(2 * k).zip(vs) {
                        let w = Disk::from(w.mul_pow2(-series.exponent));
                        assert_eq!((w - v).mig(), 0.0, "{z0:?}, {t:?}: {w:?}, {v:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn airy_values() {
        for (f, z, re, im) in [
            (
                AiryAi,
                [0.5, -0.25],
                0.2280095141493812,
                0.05653481492820946,
            ),
            (
                AiryAi,
                [8.0, 2.0],
                5.6416871510087784e-8,
                3.474630938710414e-8,
            ),
            (
                AiryAiPrime,
                [-3.0, 1.5],
                4.01075689362217,
                3.295190115386142,
            ),
            (
                AiryBi,
                [-7.5, 0.125],
                -0.11909967491594843,
                0.1119184211258431,
            ),
            (
                AiryBiPrime,
                [-50.0, 2.0],
                -684278.2324024729,
                784579.1740668485,
            ),
        ] {
            let (w, abs) = airy(f, number(z[0], z[1]));
            for (x, y) in [(re, w.re), (im, w.im), (f64::hypot(re, im), abs)] {
                let error = (y - i(x)).mag() / abs.inf();
                assert!(error < 1e-14, "{f:?}, {z:?}: {y:?}");
            }
        }
    }
}
