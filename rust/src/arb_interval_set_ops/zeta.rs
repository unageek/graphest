use crate::{
    arb_interval_set_ops::{
        eval_until, eval_until_accurate, is_accurate, monotone_over, ARB_PREC, MAX_TO_INF,
        N_INF_TO_MIN, ONE, ONE_TO_INF, ZERO,
    },
    interval_set::TupperIntervalSet,
    interval_set_ops::{self, i},
};
use inari::{interval, Interval};

impl TupperIntervalSet {
    impl_arb_op!(zeta(x), zeta_pieces(x), ne!(x, 1.0));
}

/// Returns an enclosure of ζ(`s`), where `s` ≠ 1 must be finite.
fn arb_zeta_point(s: f64) -> Interval {
    use crate::arb::Arb;
    if s < 0.0 && s % 2.0 == 0.0 {
        // ζ(-2n) = 0. Arb fails to evaluate ζ(s) for some of them, such as s = -10^300.
        ZERO
    } else {
        // Arb loses precision near s = 0⁻, e.g., it gives no significant bits of ζ(-10^-30)
        // at 64-bit precision. So we retry with higher precision.
        let s = Arb::from_interval(i(s));
        let mut y = Arb::new();
        eval_until_accurate(ARB_PREC, 32 * ARB_PREC, |prec| {
            unsafe {
                graphest_flint_sys::arb_zeta(y.as_mut_ptr(), s.as_ptr(), prec);
            }
            y.to_interval()
        })
    }
}

/// Returns enclosures of ζ(x ∩ (-∞, 1)) and ζ(x ∩ (1, +∞)), or their convex hull
/// and the empty interval if they overlap.
fn zeta_pieces(x: Interval) -> [Interval; 2] {
    // The largest local maximum point of ζ(s) for s < 1, rounded up.
    // ζ(s) is decreasing on [ARGMAX_RU, 1).
    const ARGMAX_RU: f64 = -2.7172628292045737;
    let a = x.inf();
    let b = x.sup();
    let y0 = if a >= 1.0 {
        Interval::EMPTY
    } else if a == b {
        arb_zeta_point(a)
    } else if b <= ARGMAX_RU {
        interval_set_ops::riemann_zeta(x)
    } else {
        let decreasing_part = interval!(a.max(ARGMAX_RU), b.min(1.0)).unwrap();
        let y = monotone_over(decreasing_part, false, |s| {
            if s == 1.0 {
                // ζ(s) → -∞ as s → 1⁻.
                N_INF_TO_MIN
            } else {
                arb_zeta_point(s)
            }
        });
        if a < ARGMAX_RU {
            y.convex_hull(interval_set_ops::riemann_zeta(
                interval!(a, ARGMAX_RU).unwrap(),
            ))
        } else {
            y
        }
    };
    // ζ(s) > 1 and ζ'(s) = -∑_{n≥2} n^{-s} log(n) < 0 for s > 1.
    let y1 = if b <= 1.0 {
        Interval::EMPTY
    } else {
        monotone_over(x.intersection(ONE_TO_INF), false, |s| {
            if s == 1.0 {
                // ζ(s) → +∞ as s → 1⁺.
                MAX_TO_INF
            } else if s == f64::INFINITY {
                ONE
            } else {
                arb_zeta_point(s)
            }
        })
        .intersection(ONE_TO_INF)
    };
    if y0.disjoint(y1) {
        [y0, y1]
    } else {
        [y0.convex_hull(y1), Interval::EMPTY]
    }
}

/// Returns an enclosure of u + i v = ζ(x + i y, a + i b) as (u, v).
pub(crate) fn complex_hurwitz_zeta_at(x: f64, y: f64, a: f64, b: f64) -> (Interval, Interval) {
    use crate::arb::Acb;
    let [s, a] = [(x, y), (a, b)].map(|(x, y)| Acb::from_f64s(x, y));
    let mut z = Acb::new();
    // Arb loses precision if Re(s) is negative. So we retry with higher precision.
    eval_until(
        ARB_PREC,
        4 * ARB_PREC,
        |prec| {
            unsafe {
                graphest_flint_sys::acb_hurwitz_zeta(z.as_mut_ptr(), s.as_ptr(), a.as_ptr(), prec);
            }
            (z.real().to_interval(), z.imag().to_interval())
        },
        |&(re, im)| is_accurate(re) && is_accurate(im),
    )
}

acb_fn_parts!(pub(crate) complex_zeta, acb_zeta);

/// Returns an enclosure of u + i v = ζ'(x + i y) as (u, v).
pub(crate) fn complex_zeta_derivative(x: Interval, y: Interval) -> (Interval, Interval) {
    use crate::arb::{Acb, Arb};
    let s = Acb::from_parts(Arb::from_interval(x), Arb::from_interval(y));
    let mut z = [Acb::new(), Acb::new()];
    unsafe {
        // `Acb` is a transparent wrapper of `acb_struct`.
        graphest_flint_sys::acb_dirichlet_zeta_jet(
            z.as_mut_ptr().cast::<graphest_flint_sys::acb_struct>(),
            s.as_ptr(),
            0,
            2,
            ARB_PREC,
        );
    }
    (z[1].real().to_interval(), z[1].imag().to_interval())
}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::*;
    use itertools::Itertools;

    #[test]
    fn zeta_real() {
        fn zeta(a: f64, b: f64) -> Vec<(Interval, Decoration)> {
            TupperIntervalSet::from(dec_interval!(a, b).unwrap())
                .zeta()
                .iter()
                .map(|y| (y.x, y.d))
                .collect()
        }

        // `y` contains `inner` (true values) and is contained in `outer`.
        fn check(y: (Interval, Decoration), inner: [f64; 2], outer: [f64; 2], d: Decoration) {
            let inner = interval!(inner[0], inner[1]).unwrap();
            let outer = interval!(outer[0], outer[1]).unwrap();
            assert!(inner.subset(y.0) && y.0.subset(outer), "{:?}", y);
            assert_eq!(y.1, d);
        }

        use Decoration::*;
        let inf = f64::INFINITY;
        // ζ(0.5) = -1.46035450880958681288…, ζ(0.9) = -9.43011401940225237229…,
        // ζ(2) = 1.64493406684822643647…, ζ(-2.7) = 0.00915624899608116860…,
        // max_{s ∈ [-3, 1)} ζ(s) = 0.00915989011990346184…
        assert!(zeta(1.0, 1.0).is_empty());

        let ys = zeta(1.0, 2.0);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [1.6449340668482264, inf],
            [1.64493406684822, inf],
            Trv,
        );

        let ys = zeta(1.0, inf);
        assert_eq!(ys.len(), 1);
        check(ys[0], [1.0, inf], [1.0, inf], Trv);

        let ys = zeta(0.5, 1.0);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [-inf, -1.4603545088095868],
            [-inf, -1.46035450880958],
            Trv,
        );

        let ys = zeta(0.5, 2.0);
        assert_eq!(ys.len(), 2);
        check(
            ys[0],
            [-inf, -1.4603545088095868],
            [-inf, -1.46035450880958],
            Trv,
        );
        check(
            ys[1],
            [1.6449340668482264, inf],
            [1.64493406684822, inf],
            Trv,
        );

        let ys = zeta(-2.7, 0.9);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [-9.430114019402252, 0.00915624899608117],
            [-9.43011401940226, 0.0091562489960812],
            Dac,
        );

        let ys = zeta(-2.0, 0.0);
        assert_eq!(ys.len(), 1);
        check(ys[0], [-0.5, 0.0], [-0.5000000000001, 1e-15], Dac);

        let ys = zeta(-3.0, 0.5);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [-1.4603545088095868, 0.009159890119903463],
            [-1.46035450880959, 0.015],
            Dac,
        );

        let ys = zeta(60.0, 70.0);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [1.0, 1.0000000000000002],
            [1.0, 1.0000000000000002],
            Dac,
        );

        let ys = zeta(1.5, 2.0);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [1.6449340668482264, 2.612375348685488],
            [1.64493406684822, 2.61237534868549],
            Dac,
        );

        let ys = zeta(-1e300, -1e300);
        assert_eq!(ys.len(), 1);
        check(ys[0], [0.0, 0.0], [0.0, 0.0], Dac);

        let ys = zeta(-inf, 0.5);
        assert_eq!(ys.len(), 1);
        check(ys[0], [-inf, inf], [-inf, inf], Dac);
    }

    #[test]
    fn zeta_around_critical_point() {
        // ζ has a local minimum ζ(-4.9367621085949…) = -0.0039864416636707…, around which the width
        // of the range is proportional to the square of that of the interval.
        let y = TupperIntervalSet::from(dec_interval!(-4.9378, -4.9358).unwrap()).zeta();
        let y = y.into_iter().exactly_one().unwrap().x;
        let inner = const_interval!(-0.003986441663670751, -0.003986436729297425);
        assert!(inner.subset(y) && y.wid() <= 4.0 * inner.wid(), "{y:?}");
    }
}
