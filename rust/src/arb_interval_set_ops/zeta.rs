use super::*;

impl TupperIntervalSet {
    impl_arb_op!(
        polylog(n, x),
        {
            // Liₙ is increasing on (-∞, 1]: Liₙ(x) = x/Γ(n) ∫₀^∞ tⁿ⁻¹/(eᵗ - x) dt (DLMF 25.12.11),
            // where d/dx x/(eᵗ - x) = eᵗ/(eᵗ - x)² > 0.
            let n = n.inf();
            let x = x.intersection(N_INF_TO_ONE);
            let a = x.inf();
            let b = x.sup();
            // The ball is much looser than the endpoints, even when it is narrow.
            let y = monotone_over(x, true, |t| {
                if t == f64::NEG_INFINITY {
                    N_INF_TO_MIN
                } else if t == 1.0 && n <= 1.0 {
                    // Liₙ(x) → +∞ as x → 1⁻.
                    MAX_TO_INF
                } else {
                    arb_polylog(n, t)
                }
            });
            // Liₙ(0) = 0.
            clamp_increasing(a, b, y, 0.0, 0.0)
        },
        {
            assert!(
                n.is_singleton()
                    && n.inf() > 0.0
                    && n.inf() < (1u64 << 63) as f64
                    && n.inf() % 0.5 == 0.0,
                "`n` must be a positive integer or a positive half-integer in `Li(n, x)`"
            );
            if n.inf() > 1.0 {
                le!(x, 1.0)
            } else {
                lt!(x, 1.0)
            }
        }
    );

    impl_arb_op!(zeta(x), zeta_pieces(x), ne!(x, 1.0));

    pub fn re_zeta(&self, im_xs: &Self) -> Self {
        self.complex_part(im_xs, |x, y| complex_zeta(x, y).0, zeta_is_continuous)
    }

    pub fn im_zeta(&self, im_xs: &Self) -> Self {
        self.complex_part(
            im_xs,
            |x, y| [complex_zeta(x, y).1, Interval::EMPTY],
            zeta_is_continuous,
        )
    }
}

/// Returns an enclosure of Liₙ(`x`), where `x` ≤ 1 must be finite, and n > 1 if `x` = 1.
fn arb_polylog(n: f64, x: f64) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::{arb_polylog, arb_zeta};
    let bounds = if x < 1.0 {
        polylog_bounds(n, x)
    } else {
        Interval::ENTIRE
    };
    if is_accurate(bounds) {
        // Arb takes long for large n, e.g., about 0.1 s for Li₁₀₀₀(1/2), and still loses all precision.
        return bounds;
    }
    // Arb loses precision as n grows, e.g., it gives only 10 bits of Li₁₀(1/2)
    // at 64-bit precision. So we retry with higher precision.
    let n = Arb::from_interval(i(n));
    let x_is_one = x == 1.0;
    let x = Arb::from_interval(i(x));
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
        unsafe {
            if x_is_one {
                // Liₙ(1) = ζ(n), at which Arb's polylog gives NaN.
                arb_zeta(y.as_mut_ptr(), n.as_ptr(), prec);
            } else {
                arb_polylog(y.as_mut_ptr(), n.as_ptr(), x.as_ptr(), prec);
            }
        }
        y.to_interval()
    })
    // The bounds can be much tighter, e.g., for Li₅₀(0.9).
    .intersection(bounds)
}

/// Returns an enclosure of Liₙ(`x`), where n > 0 and `x` < 1, which is tight for large n.
fn polylog_bounds(n: f64, x: f64) -> Interval {
    // Liₙ(x) = x E[1/(1 - x e^(-T))], where T ~ Gamma(n, 1) and E[e^(-T)] = 2^(-n) (DLMF 25.12.11).
    // For x < 0, 1 - |x| e^(-T) ≤ 1/(1 + |x| e^(-T)) ≤ 1, so x ≤ Liₙ(x) ≤ x (1 - |x| 2^(-n)).
    // For 0 ≤ x < 1, 1 + x e^(-T) ≤ 1/(1 - x e^(-T)) ≤ 1 + x e^(-T)/(1 - x),
    // so x (1 + x 2^(-n)) ≤ Liₙ(x) ≤ x (1 + x 2^(-n)/(1 - x)).
    let x = i(x);
    let e = (-i(n)).exp2();
    if x.sup() < 0.0 {
        interval!(x.inf(), (x * (ONE + x * e)).sup().min(0.0)).unwrap()
    } else {
        let t = x * e;
        interval!((x * (ONE + t)).inf(), (x * (ONE + t / (ONE - x))).sup()).unwrap()
    }
}

arb_fn!(arb_zeta(x), arb_zeta(x, x, ARB_PREC), Interval::ENTIRE);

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
        zeta_oscillating(x)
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
            y.convex_hull(zeta_oscillating(interval!(a, ARGMAX_RU).unwrap()))
        } else {
            y
        }
    };
    // ζ(s) > 1 and ζ'(s) = -∑_{n≥2} n^{-s} ln n < 0 for s > 1.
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

/// Returns an enclosure of ζ over `x` ⊆ [-∞, -2], where ζ oscillates with a growing amplitude,
/// having a critical point between each pair of consecutive trivial zeros.
fn zeta_oscillating(x: Interval) -> Interval {
    // Arb's enclosure over the ball is much looser around the critical points.
    range_by_derivatives(x, zeta_jet).unwrap_or_else(|| arb_zeta(x))
}

/// Returns enclosures of ζ(`s`), ζ'(`s`) and ζ''(`s`), of which only the first `n` are computed,
/// where `s` must be finite.
fn zeta_jet(s: Interval, n: usize) -> [Interval; 3] {
    use crate::arb::{Acb, Arb};
    use graphest_flint_sys::{acb_dirichlet_zeta_jet, acb_struct};
    assert!(n <= 3);
    let s = Acb::from_parts(Arb::from_interval(s), Arb::new());
    // [ζ(s), ζ'(s), ζ''(s)/2].
    let mut z = [Acb::new(), Acb::new(), Acb::new()];
    unsafe {
        // `Acb` is a transparent wrapper of `acb_struct`.
        acb_dirichlet_zeta_jet(
            z.as_mut_ptr().cast::<acb_struct>(),
            s.as_ptr(),
            0,
            n as graphest_flint_sys::slong,
            ARB_PREC,
        );
    }
    let y = |k: usize| {
        if k < n {
            z[k].real().to_interval()
        } else {
            Interval::ENTIRE
        }
    };
    [y(0), y(1), const_interval!(2.0, 2.0) * y(2)]
}

acb_fn_parts!(acb_zeta_parts, acb_zeta);

/// Returns enclosures of the real and imaginary parts of ζ(x + i y).
/// The real part can consist of two intervals.
fn complex_zeta(x: Interval, y: Interval) -> ([Interval; 2], Interval) {
    thread_local! {
        static CACHE: ComplexFnCache<([Interval; 2], Interval)> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if y == ZERO {
        let im = if x == ONE { Interval::EMPTY } else { ZERO };
        return (zeta_pieces(x), im);
    }
    cached(&CACHE, x, y, || {
        let bound = zeta_minus_one_bound(x);
        let (re, im) = if acb_zeta_is_too_slow(x, y) {
            (Interval::ENTIRE, Interval::ENTIRE)
        } else if x.is_singleton() && y.is_singleton() {
            acb_zeta_point_parts(x.inf(), y.inf())
        } else {
            let (re, im) = acb_zeta_parts(x, y);
            if y.mag() > 1000.0 && x.wid() > 0.5 {
                // Arb evaluates the derivatives of ζ with the Euler–Maclaurin formula
                // unless |Im(s)| ≥ 96 p^(3/2), which does not finish in reasonable time for such boxes
                // (see `acb_zeta_is_too_slow`), and the Taylor form would not be tight anyway.
                (re, im)
            } else {
                // Evaluating the derivatives of ζ takes time roughly proportional to |Im(s)|,
                // e.g., about 1.5 ms for the third derivative at |Im(s)| = 10^4.
                let order = if y.mag() > 8192.0 { 1 } else { 3 };
                let (re_t, im_t) = zeta_taylor_parts(x, y, order);
                (re.intersection(re_t), im.intersection(im_t))
            }
        };
        (
            [re.intersection(ONE + bound), Interval::EMPTY],
            im.intersection(bound),
        )
    })
}

/// Returns [-r, r] such that |ζ(s) - 1| ≤ r whenever Re(s) ∈ `re_x`.
fn zeta_minus_one_bound(re_x: Interval) -> Interval {
    let a = re_x.inf();
    if a > 1.0 {
        // For Re(s) ≥ a > 1, |ζ(s) - 1| ≤ ∑_{n≥2} n^{-a} ≤ 2^{-a} + ∫_2^∞ t^{-a} dt
        //                                                  = 2^{-a} (1 + 2/(a - 1)).
        let a = i(a);
        let r = ((-a).exp2() * (ONE + const_interval!(2.0, 2.0) / (a - ONE))).sup();
        interval!(-r, r).unwrap()
    } else {
        Interval::ENTIRE
    }
}

/// Returns `true` if `acb_zeta` is too slow to evaluate on `x` + i `y`.
fn acb_zeta_is_too_slow(x: Interval, y: Interval) -> bool {
    // At precision p, Arb uses the Riemann–Siegel formula if |Im(s)| ≥ 24 p^(3/2) and
    // |Re(s)| ≤ 10 + p/10 at the midpoint, which takes time roughly proportional to √|Im(s)|.
    // Otherwise, it uses the Euler–Maclaurin formula, which takes time roughly proportional
    // to |Im(s)|, and does not finish in reasonable time if |Im(s)| > 1000
    // and Re(s) spans more than about 0.5. The limits keep each evaluation within about 0.3 s.
    // It also does not finish if |Re(s)| ≳ 10^13 and |Im(s)| ≳ 1000, e.g., for s = 10^15 + 1500i.
    // For |Re(s)| > 2^40, ζ(s) is 1 to within an ulp by `zeta_minus_one_bound`, or overflows.
    if x.mag() > (1u64 << 40) as f64 {
        return true;
    }
    let p = ARB_PREC as f64;
    let riemann_siegel = y.mid().abs() >= 24.0 * p * p.sqrt() && x.mid().abs() <= 10.0 + p / 10.0;
    if riemann_siegel {
        y.mag() > 1099511627776.0 // 2^40
    } else {
        y.mag() > 1048576.0 /* 2^20 */ || y.mag() > 1000.0 && x.wid() > 0.5
    }
}

/// Returns enclosures of the real and imaginary parts of ζ(`x` + i `y`).
fn acb_zeta_point_parts(x: f64, y: f64) -> (Interval, Interval) {
    use crate::arb::{Acb, Arb};
    // Arb loses precision near 0, e.g., it gives no bits of Im(ζ(s)) for s = -2^-67 + 2^-67 i
    // at 64-bit precision. So we retry with higher precision.
    let s = Acb::from_parts(Arb::from_interval(i(x)), Arb::from_interval(i(y)));
    let mut z = Acb::new();
    let mut prec = ARB_PREC;
    loop {
        unsafe {
            graphest_flint_sys::acb_zeta(z.as_mut_ptr(), s.as_ptr(), prec);
        }
        let (re, im) = (z.real().to_interval(), z.imag().to_interval());
        if is_accurate(re) && is_accurate(im) || prec >= 4 * ARB_PREC {
            return (re, im);
        }
        prec *= 2;
    }
}

/// Returns enclosures of the real and imaginary parts of ζ over `x` + i `y` by
/// ζ(s) ∈ ∑_{k < n} ζ^(k)(m)/k! (s - m)^k + ζ^(n)(B)/n! (s - m)^n, where n = `order`,
/// m is the midpoint of the box B, and ζ^(n)(B) denotes the enclosure of ζ^(n) over B.
/// The remainder in the integral form lies in the convex hull of the last term,
/// which the result contains, as Acb boxes are convex.
///
/// For narrow boxes, this is much tighter than Arb's enclosure over the box,
/// which overestimates the variation of ζ by a factor of 10 to 1000.
fn zeta_taylor_parts(x: Interval, y: Interval, order: usize) -> (Interval, Interval) {
    use crate::arb::{Acb, Arb};
    use graphest_flint_sys::{
        acb_add, acb_dirichlet_zeta_jet, acb_mul, acb_set, acb_struct, acb_sub, slong,
    };
    let s = Acb::from_parts(Arb::from_interval(x), Arb::from_interval(y));
    let m = Acb::from_parts(
        Arb::from_interval(i(x.mid())),
        Arb::from_interval(i(y.mid())),
    );
    // [ζ(m), ζ'(m), …, ζ^(n-1)(m)/(n-1)!] and [ζ(B), ζ'(B), …, ζ^(n)(B)/n!].
    let mut zm = (0..order).map(|_| Acb::new()).collect::<Vec<_>>();
    let mut zb = (0..=order).map(|_| Acb::new()).collect::<Vec<_>>();
    let mut ds = Acb::new();
    let mut t = Acb::new();
    unsafe {
        // `Acb` is a transparent wrapper of `acb_struct`.
        acb_dirichlet_zeta_jet(
            zm.as_mut_ptr().cast::<acb_struct>(),
            m.as_ptr(),
            0,
            order as slong,
            ARB_PREC,
        );
        acb_dirichlet_zeta_jet(
            zb.as_mut_ptr().cast::<acb_struct>(),
            s.as_ptr(),
            0,
            (order + 1) as slong,
            ARB_PREC,
        );
        acb_sub(ds.as_mut_ptr(), s.as_ptr(), m.as_ptr(), ARB_PREC);
        // Horner's method.
        acb_set(t.as_mut_ptr(), zb[order].as_ptr());
        for c in zm.iter().rev() {
            acb_mul(t.as_mut_ptr(), t.as_ptr(), ds.as_ptr(), ARB_PREC);
            acb_add(t.as_mut_ptr(), t.as_ptr(), c.as_ptr(), ARB_PREC);
        }
    }
    (t.real().to_interval(), t.imag().to_interval())
}

/// Returns `false` if x + i y contains the pole of ζ.
fn zeta_is_continuous(x: Interval, y: Interval) -> bool {
    !(x.contains(1.0) && y.contains(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::assert_tight;
    use inari::*;

    #[test]
    fn polylog() {
        use Decoration::{Dac, Trv};
        const INF: f64 = f64::INFINITY;
        fn f(n: f64, a: f64, b: f64) -> TupperIntervalSet {
            let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
            let x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            n.polylog(&x)
        }

        // `inner` is the exact range rounded outward to f64.
        let check = |n: f64, a: f64, b: f64, inner: Interval, outer: Interval, d: Decoration| {
            let y = f(n, a, b).into_iter().exactly_one().unwrap();
            assert!(inner.subset(y.x) && y.x.subset(outer), "{y:?}");
            assert_eq!(y.d, d);
        };

        // Arb loses all precision, whereas the bounds do not.
        check(
            50.0,
            0.9,
            0.9,
            const_interval!(0.9000000000000007, 0.9000000000000008),
            const_interval!(0.89999999999999, 0.90000000000002),
            Dac,
        );

        // Monotonicity.
        check(
            0.5,
            -10.0,
            0.5,
            const_interval!(-1.5882851378891345, 0.8061267230428523),
            const_interval!(-1.58828513789, 0.80612672305),
            Dac,
        );
        check(
            3.0,
            -100.0,
            0.0,
            const_interval!(-23.862617597794987, 0.0),
            const_interval!(-23.8626175978, 0.0),
            Dac,
        );
        check(
            2.5,
            -0.5,
            0.0,
            const_interval!(-0.46229778219006346, 0.0),
            const_interval!(-0.4622977822, 0.0),
            Dac,
        );

        // Liₙ(1) = ζ(n) for n > 1.
        check(
            2.0,
            -1.0,
            1.0,
            const_interval!(-0.8224670334241133, 1.6449340668482266),
            const_interval!(-0.82246703343, 1.64493406685),
            Dac,
        );
        check(
            3.0,
            f64::NEG_INFINITY,
            1.0,
            const_interval!(f64::NEG_INFINITY, 1.2020569031595945),
            const_interval!(f64::NEG_INFINITY, 1.20205690316),
            Dac,
        );
        check(
            3.0,
            1.0,
            1.0,
            const_interval!(1.2020569031595942, 1.2020569031595945),
            const_interval!(1.20205690315, 1.20205690316),
            Dac,
        );

        // Partially defined.
        check(
            2.0,
            0.5,
            2.0,
            const_interval!(0.5822405264650125, 1.6449340668482266),
            const_interval!(0.58224052646, 1.64493406685),
            Trv,
        );
        check(
            0.5,
            0.5,
            2.0,
            const_interval!(0.8061267230428522, INF),
            const_interval!(0.80612672304, INF),
            Trv,
        );
        check(
            1.0,
            0.0,
            1.0,
            const_interval!(0.0, INF),
            const_interval!(0.0, INF),
            Trv,
        );

        // Undefined.
        for (n, a, b) in [(0.5, 1.0, 1.0), (1.0, 1.0, INF), (2.0, 1.5, 2.0)] {
            assert!(f(n, a, b).is_empty());
        }

        // Precision loss in Arb.
        check(
            3.0,
            0.5,
            0.5,
            const_interval!(0.5372131936080401, 0.5372131936080402),
            const_interval!(0.5372131936080397, 0.5372131936080407),
            Dac,
        );
        check(
            5.0,
            0.5,
            0.5,
            const_interval!(0.5084005792422687, 0.5084005792422688),
            const_interval!(0.5084005792422682, 0.5084005792422692),
            Dac,
        );
        check(
            10.0,
            -1.0,
            -1.0,
            const_interval!(-0.9990395075982716, -0.9990395075982715),
            const_interval!(-0.999039507599, -0.999039507598),
            Dac,
        );
        check(
            10.0,
            0.5,
            0.5,
            const_interval!(0.5002463206060067, 0.5002463206060068),
            const_interval!(0.500246320606, 0.500246320607),
            Dac,
        );
    }

    #[test]
    fn polylog_large_order() {
        let p = |x: f64| TupperIntervalSet::from(dec_interval!(x, x).unwrap());
        let single = |y: TupperIntervalSet| y.into_iter().exactly_one().unwrap().x;

        // x ≤ Liₙ(x) ≤ x (1 + x 2^(-n)/(1 - x)) for 0 ≤ x < 1, and x ≤ Liₙ(x) ≤ x (1 - |x| 2^(-n)) for x < 0.
        let y = single(p(1000.0).polylog(&p(0.5)));
        assert!(y.subset(const_interval!(0.5, 0.5000000000000001)), "{y:?}");
        let y = single(p(100.0).polylog(&p(-1e10)));
        assert!(
            y.subset(const_interval!(-1e10, -9999999999.999998)),
            "{y:?}"
        );
        let y = single(p(1e15).polylog(&p(-1e170)));
        assert!(
            y.subset(interval!(-1e170, (-1e170f64).next_up()).unwrap()),
            "{y:?}"
        );
    }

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
        // ζ has a local minimum ζ(-4.9367621085949…) = -0.0039864416636707…, around which
        // Arb's enclosure over a ball is much wider than the range.
        let y = TupperIntervalSet::from(dec_interval!(-4.9378, -4.9358).unwrap()).zeta();
        let y = y.into_iter().exactly_one().unwrap().x;
        let inner = const_interval!(-0.003986441663670751, -0.003986436729297425);
        assert!(inner.subset(y) && y.wid() <= 2.0 * inner.wid(), "{y:?}");
    }

    #[test]
    fn zeta_complex() {
        use std::time::{Duration, Instant};

        fn re_im(a: f64, b: f64, c: f64, d: f64) -> (Vec<Interval>, Vec<Interval>) {
            let re_x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            let im_x = TupperIntervalSet::from(dec_interval!(c, d).unwrap());
            let re = re_x.re_zeta(&im_x).iter().map(|y| y.x).collect();
            let im = re_x.im_zeta(&im_x).iter().map(|y| y.x).collect();
            (re, im)
        }

        // Arb does not finish for such s, where ζ(s) = 1 to within an ulp.
        let (re, im) = re_im(1e15, 1e15, 1500.0, 1500.0);
        assert_eq!(
            re,
            [const_interval!(0.9999999999999999, 1.0000000000000002)]
        );
        assert!(im[0].mag() <= f64::MIN_POSITIVE);

        // Near 0, where Arb loses precision. For s = -t + i t, ζ(s) = -1/2 - (s/2) ln(2π) + O(t^2).
        let t = (2f64.powi(53) - 1.0) * 2f64.powi(-120);
        let (re, im) = re_im(-t, -t, t, t);
        assert_tight(re[0], -0.5, -0.49999999999999994);
        assert_tight(im[0], -6.226969713007181e-21, -6.22696971300718e-21);

        let inf = f64::INFINITY;

        let (re, im) = re_im(1.0, 1.0, 0.0, 0.0);
        assert!(re.is_empty() && im.is_empty());

        let (re, im) = re_im(0.5, 2.0, 0.0, 0.0);
        assert_eq!(re.len(), 2);
        assert!(re[0].sup() < -1.46 && re[0].contains(-1.4603545088095868));
        assert!(re[1].inf() > 1.64 && re[1].contains(1.6449340668482264));
        assert_eq!(im, [const_interval!(0.0, 0.0)]);

        // ζ(2 + i) = 1.15035570325490267… - 0.43753086591960788…i,
        // ζ(3 + i) = 1.10721440843140919… - 0.14829086717817534…i.
        let (re, im) = re_im(2.0, 3.0, 1.0, inf);
        assert_eq!(re.len(), 1);
        assert!(re[0].contains(1.1503557032549028) && re[0].contains(1.1072144084314093));
        assert!(re[0].subset(const_interval!(0.2499, 1.7501)));
        assert_eq!(im.len(), 1);
        assert!(im[0].contains(-0.4375308659196079) && im[0].contains(-0.14829086717817536));
        assert!(im[0].subset(const_interval!(-0.7501, 0.7501)));

        // ζ(2.5 + 50i) = 0.84080324990760171… + 0.07861886319559578…i.
        let (re, im) = re_im(2.5, 2.5, 50.0, 50.0);
        assert!(re[0].contains(0.8408032499076017) && re[0].wid() < 1e-14);
        assert!(im[0].contains(0.07861886319559579) && im[0].wid() < 1e-14);

        let start = Instant::now();
        let (re, im) = re_im(0.5, 0.5, 1e20, 1e20);
        assert_eq!(re, [Interval::ENTIRE]);
        assert_eq!(im, [Interval::ENTIRE]);
        let (re, im) = re_im(2.0, 2.0, 1e18, 1e18);
        assert!(re[0].subset(const_interval!(0.2499, 1.7501)));
        assert!(im[0].subset(const_interval!(-0.7501, 0.7501)));
        // Away from where Arb uses the Riemann–Siegel formula, it is slow for large |Im(s)|
        // and does not finish for wide Re(s). There, |ζ(s) - 1| ≤ 2^-17 (1 + 2/16) < 1e-5 for Re(s) ≥ 17.
        let (re, im) = re_im(17.0, 17.0, 1e10, 1e10);
        assert!(re[0].subset(const_interval!(0.99999, 1.00001)));
        assert!(im[0].subset(const_interval!(-0.00001, 0.00001)));
        let (re, im) = re_im(-50.0, -50.0, 1e10, 1e10);
        assert_eq!(re, [Interval::ENTIRE]);
        assert_eq!(im, [Interval::ENTIRE]);
        let (re, im) = re_im(0.0, 1.0, 5000.0, 5000.0);
        assert_eq!(re, [Interval::ENTIRE]);
        assert_eq!(im, [Interval::ENTIRE]);
        // Where Arb uses the Riemann–Siegel formula for ζ but the Euler–Maclaurin formula
        // for its derivatives.
        let (re, im) = re_im(-0.25, 0.75, 13000.0, 13000.5);
        assert_eq!(re.len(), 1);
        assert_eq!(im.len(), 1);
        assert!(start.elapsed() < Duration::from_secs(1));

        // Narrow boxes, where Arb overestimates the variation of ζ by a factor of 14 and 1000.
        let (re, _) = re_im(0.5, 0.501, 14.13, 14.131);
        assert!(re[0].contains(0.00046878475944650826) && re[0].contains(0.001377976816763797));
        assert!(re[0].wid() < 1e-3, "{re:?}");
        let (re, _) = re_im(-0.001, -0.000999999999, -5e-13, 5e-13);
        assert!(re[0].contains(-0.499082063645237) && re[0].contains(-0.4990820636461539));
        assert!(re[0].wid() < 2e-12, "{re:?}");
    }
}
