use super::*;

// [C(-1), C(1)], rounded outward.
const FRESNEL_C_RANGE: Interval = const_interval!(-0.7798934003768229, 0.7798934003768229);

// [S(-√2), S(√2)], rounded outward.
const FRESNEL_S_RANGE: Interval = const_interval!(-0.7139722140219397, 0.7139722140219397);

impl TupperIntervalSet {
    impl_arb_op!(erf(x), {
        let a = x.inf();
        let b = x.sup();
        // erf is increasing, and erf(0) = 0.
        let y = if erf_ball_is_tight(x) {
            arb_erf(x)
        } else {
            let inf = if a == f64::NEG_INFINITY {
                -1.0
            } else {
                arb_erf_rd(i(a))
            };
            let sup = if b == f64::INFINITY {
                1.0
            } else {
                arb_erf_ru(i(b))
            };
            interval!(inf, sup).unwrap()
        };
        clamp_increasing(a, b, y, 0.0, 0.0)
    });

    impl_arb_op!(erfc(x), {
        let a = x.inf();
        let b = x.sup();
        // erfc is decreasing, and erfc(0) = 1.
        let y = if erf_ball_is_tight(x) {
            arb_erfc(x)
        } else {
            let inf = if b == f64::INFINITY {
                0.0
            } else {
                arb_erfc_rd(i(b))
            };
            let sup = if a == f64::NEG_INFINITY {
                2.0
            } else {
                arb_erfc_ru(i(a))
            };
            interval!(inf, sup).unwrap()
        };
        clamp_decreasing(a, b, y, 0.0, 1.0)
    });

    impl_arb_op!(erfi(x), {
        // erfi(x) > f64::MAX ⟺ x > 26.714033109640936…
        const X_LIMIT: f64 = 27.0;
        let a = x.inf();
        let b = x.sup();
        // erfi is increasing, and erfi(0) = 0.
        let y = if a > -X_LIMIT && b < X_LIMIT && erf_ball_is_tight(x) {
            arb_erfi(x)
        } else {
            let inf = if a <= -X_LIMIT {
                f64::NEG_INFINITY
            } else if a >= X_LIMIT {
                f64::MAX
            } else {
                arb_erfi_rd(i(a))
            };
            let sup = if b <= -X_LIMIT {
                f64::MIN
            } else if b >= X_LIMIT {
                f64::INFINITY
            } else {
                arb_erfi_ru(i(b))
            };
            interval!(inf, sup).unwrap()
        };
        clamp_increasing(a, b, y, 0.0, 0.0)
    });

    impl_arb_op!(fresnel_c(x), fresnel(x, arb_fresnel_c_accurate, 1));

    impl_arb_op!(fresnel_s(x), fresnel(x, arb_fresnel_s_accurate, 2));

    impl_arb_op!(
        inverse_erf(x),
        {
            let a = x.inf().max(-1.0);
            let b = x.sup().min(1.0);
            if a == b {
                arb_erfinv(x)
            } else {
                let inf = if a == -1.0 {
                    f64::NEG_INFINITY
                } else {
                    arb_erfinv_rd(i(a))
                };
                let sup = if b == 1.0 {
                    f64::INFINITY
                } else {
                    arb_erfinv_ru(i(b))
                };
                interval!(inf, sup).unwrap()
            }
        },
        gt!(x, -1.0) & lt!(x, 1.0)
    );

    impl_arb_op!(
        inverse_erfc(x),
        {
            let a = x.inf().max(0.0);
            let b = x.sup().min(2.0);
            if a == b {
                arb_erfcinv(x)
            } else {
                let inf = if b == 2.0 {
                    f64::NEG_INFINITY
                } else {
                    arb_erfcinv_rd(i(b))
                };
                let sup = if a == 0.0 {
                    f64::INFINITY
                } else {
                    arb_erfcinv_ru(i(a))
                };
                interval!(inf, sup).unwrap()
            }
        },
        gt!(x, 0.0) & lt!(x, 2.0)
    );
}

arb_fn!(
    arb_erf(x),
    arb_hypgeom_erf(x, x, ARB_PREC),
    M_ONE_TO_ONE,
    arb_erf_rd,
    arb_erf_ru
);

arb_fn!(
    arb_erfc(x),
    arb_hypgeom_erfc(x, x, ARB_PREC),
    const_interval!(0.0, 2.0),
    arb_erfc_rd,
    arb_erfc_ru
);

arb_fn!(
    arb_erfi(x),
    arb_hypgeom_erfi(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_erfi_rd,
    arb_erfi_ru
);

arb_fn!(
    arb_fresnel_c(x),
    arb_hypgeom_fresnel(null(), x, x, 1, ARB_PREC),
    FRESNEL_C_RANGE
);

fn arb_fresnel_c_accurate(x: Interval) -> Interval {
    arb_fresnel_accurate(x, true)
}

arb_fn!(
    arb_fresnel_s(x),
    arb_hypgeom_fresnel(x, null(), x, 1, ARB_PREC),
    FRESNEL_S_RANGE
);

fn arb_fresnel_s_accurate(x: Interval) -> Interval {
    arb_fresnel_accurate(x, false)
}

arb_fn!(
    arb_erfinv(x),
    arb_hypgeom_erfinv(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_erfinv_rd,
    arb_erfinv_ru
);

arb_fn!(
    arb_erfcinv(x),
    arb_hypgeom_erfcinv(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_erfcinv_rd,
    arb_erfcinv_ru
);

/// Returns `true` if the derivatives of erf, erfc and erfi, which are ±(2/√π) exp(±t^2),
/// vary within a factor of exp(mag(x)^2 - mig(x)^2) ≤ exp(2 wid(x) mag(x)) ≤ e over `x`.
/// In that case, evaluating them over the ball is tight enough and cheaper than at the endpoints.
fn erf_ball_is_tight(x: Interval) -> bool {
    x.wid() * x.mag() <= 0.5
}

/// Returns an enclosure of C(`x`) if `c` is `true` and S(`x`) otherwise, where `x` ⊆ [0, +∞),
/// evaluated with higher precision if `x` is a point.
fn arb_fresnel_accurate(x: Interval, c: bool) -> Interval {
    use crate::arb::Arb;
    use std::ptr::null_mut;
    if !x.is_singleton() {
        return if c {
            arb_fresnel_c(x)
        } else {
            arb_fresnel_s(x)
        };
    }
    // Arb loses precision near x = 0 for S and as x grows for both, e.g., it gives only 2 bits
    // of S(10^-10) and 30 bits of C(10^7) at 64-bit precision. So we retry with higher precision,
    // unless the envelope is tight enough, which is the case for x ≳ 10^16.
    let range = if c { FRESNEL_C_RANGE } else { FRESNEL_S_RANGE };
    let range = if x.inf() > 0.0 {
        range.intersection(fresnel_envelope_centered(x) + ONE_HALF)
    } else {
        range
    };
    let x = Arb::from_interval(x);
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 16 * ARB_PREC, |prec| {
        let y_ptr = y.as_mut_ptr();
        let (s_ptr, c_ptr) = if c {
            (null_mut(), y_ptr)
        } else {
            (y_ptr, null_mut())
        };
        unsafe {
            graphest_flint_sys::arb_hypgeom_fresnel(s_ptr, c_ptr, x.as_ptr(), 1, prec);
        }
        y.to_interval().intersection(range)
    })
}

/// Evaluates `arb_f`, which is either C or S.
///
/// Both are odd. On [0, ∞), their critical points are √m, where m ≥ `m0` and m ≡ `m0` (mod 2).
/// They are local maxima 1/2 + f(√m) if m ≡ `m0` (mod 4) and local minima 1/2 - f(√m) otherwise,
/// where f is the auxiliary function, which is decreasing (DLMF 7.5.3–4, 7.7.10).
fn fresnel(x: Interval, arb_f: fn(Interval) -> Interval, m0: u64) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if b <= 0.0 {
        -fresnel_nonneg(-x, arb_f, m0)
    } else if a >= 0.0 {
        fresnel_nonneg(x, arb_f, m0)
    } else {
        let y_neg = -fresnel_nonneg(interval!(0.0, -a).unwrap(), arb_f, m0);
        let y_pos = fresnel_nonneg(interval!(0.0, b).unwrap(), arb_f, m0);
        y_neg.convex_hull(y_pos)
    }
}

/// The same as [`fresnel`], but `x` must be a subset of [0, ∞].
fn fresnel_nonneg(x: Interval, arb_f: fn(Interval) -> Interval, m0: u64) -> Interval {
    // Above this, the envelope is nearly as tight as the extrema.
    const ENVELOPE_FOR_EXTREMA_ABOVE: f64 = 32.0;
    // Below this, the indices m ≤ 2^52 of the critical points √m in `x` are exact in f64.
    const ENVELOPE_ONLY_ABOVE: f64 = 67108864.0; // 2^26

    let a = x.inf();
    let b = x.sup();
    let env = if a > 0.0 {
        fresnel_envelope_centered(x) + ONE_HALF
    } else {
        Interval::ENTIRE
    };
    let y = if a == b {
        arb_f(x)
    } else if a >= ENVELOPE_ONLY_ABOVE {
        env
    } else {
        // The first critical point √m that can be in `x`.
        let x2 = x.sqr();
        let mut m = (x2.inf().ceil() as u64).max(m0);
        m += (m - m0) % 2;
        let m_is_max = (m - m0) % 4 == 0;
        let arb_f_sqrt = |m: u64| arb_f(i(m as f64).sqrt());
        if m as f64 > x2.sup() {
            let fa = arb_f(i(a));
            let fb = arb_f(i(b));
            let (inf, sup) = if m_is_max {
                (fa.inf(), fb.sup())
            } else {
                (fb.inf(), fa.sup())
            };
            interval!(inf, sup).unwrap()
        } else if (m + 2) as f64 > x2.sup() {
            arb_f(i(a))
                .convex_hull(arb_f(i(b)))
                .convex_hull(arb_f_sqrt(m))
        } else if a < ENVELOPE_FOR_EXTREMA_ABOVE {
            let (first_max, first_min) = if m_is_max { (m, m + 2) } else { (m + 2, m) };
            let fa = arb_f(i(a));
            let inf = fa.inf().min(arb_f_sqrt(first_min).inf());
            let sup = fa.sup().max(arb_f_sqrt(first_max).sup());
            interval!(inf, sup).unwrap()
        } else {
            env
        }
    };
    // C, S ≥ 0 on [0, ∞): they increase from 0 to the first maximum, and the minima are positive.
    y.intersection(env).intersection(ZERO_TO_INF)
}

/// Returns [-r, r], where r is an upper bound of √[(C(x) - 1/2)^2 + (S(x) - 1/2)^2] on `x`.
///
/// Panics if `x.inf() <= 0.0`.
fn fresnel_envelope_centered(x: Interval) -> Interval {
    let a = x.inf();
    assert!(a > 0.0);
    let a = interval!(a, a).unwrap();
    // The envelope is √[f(x)^2 + g(x)^2], where the auxiliary functions are decreasing
    // and f(x) ≤ 1/(πx), g(x) ≤ 1/(π^2 x^3) for x > 0 (DLMF 7.5.3–4, 7.7.10–11).
    let pi_a = Interval::PI * a;
    let env = interval_set_ops::hypot(pi_a.recip(), (pi_a.sqr() * a).recip()).sup();
    interval!(-env, env).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::{assert_tight, eval};

    #[test]
    fn erf() {
        let f = TupperIntervalSet::erf;
        let inf = f64::INFINITY;
        for h in [1e-3, 2.0] {
            assert_eq!(eval(f, interval!(0.0, h).unwrap()).inf(), 0.0);
            assert_eq!(eval(f, interval!(-h, 0.0).unwrap()).sup(), 0.0);
        }
        assert_tight(
            eval(f, const_interval!(0.5, 0.5)),
            0.5204998778130465,
            0.5204998778130466,
        );
        assert_tight(eval(f, const_interval!(0.0, 5.0)), 0.0, 0.9999999999984626);
        assert_tight(
            eval(f, const_interval!(-1.0, 3.0)),
            -0.8427007929497149,
            0.9999779095030015,
        );
        assert_tight(
            eval(f, interval!(-inf, 5.0).unwrap()),
            -1.0,
            0.9999999999984626,
        );
        assert_tight(
            eval(f, interval!(5.0, inf).unwrap()),
            0.9999999999984625,
            1.0,
        );
        assert_tight(eval(f, Interval::ENTIRE), -1.0, 1.0);
    }

    #[test]
    fn erfc() {
        let f = TupperIntervalSet::erfc;
        let inf = f64::INFINITY;
        for h in [1e-3, 2.0] {
            assert_eq!(eval(f, interval!(0.0, h).unwrap()).sup(), 1.0);
            assert_eq!(eval(f, interval!(-h, 0.0).unwrap()).inf(), 1.0);
        }
        assert_tight(
            eval(f, const_interval!(0.0, 5.0)),
            1.5374597944280347e-12,
            1.0,
        );
        assert_tight(
            eval(f, const_interval!(-1.0, 3.0)),
            2.209049699858544e-5,
            1.842700792949715,
        );
        assert_tight(eval(f, const_interval!(27.0, 28.0)), 0.0, 5.2371e-319);
        assert_tight(
            eval(f, interval!(5.0, inf).unwrap()),
            0.0,
            1.537459794428035e-12,
        );
        assert_tight(eval(f, interval!(-inf, 0.0).unwrap()), 1.0, 2.0);
        assert_tight(eval(f, Interval::ENTIRE), 0.0, 2.0);
    }

    #[test]
    fn erfi() {
        let f = TupperIntervalSet::erfi;
        let inf = f64::INFINITY;
        let max = f64::MAX;
        for h in [1e-3, 2.0] {
            assert_eq!(eval(f, interval!(0.0, h).unwrap()).inf(), 0.0);
            assert_eq!(eval(f, interval!(-h, 0.0).unwrap()).sup(), 0.0);
        }

        // erfi(26.7) < MAX < erfi(27).
        assert!(arb_erfi_ru(const_interval!(26.7, 26.7)) < max);
        assert_eq!(arb_erfi_rd(const_interval!(27.0, 27.0)), max);

        assert_tight(
            eval(f, const_interval!(0.5, 0.5)),
            0.6149520946965109,
            0.614952094696511,
        );
        assert_tight(
            eval(f, const_interval!(1e-19, 1e-19)),
            1.1283791670955125e-19,
            1.1283791670955128e-19,
        );
        let y = eval(f, const_interval!(1e-20, 1e-19));
        assert!(y.inf() <= 1.1283791670955124e-20 && 1.1283791670955128e-19 <= y.sup());
        assert!(y.inf() > 0.0 && y.sup() < 1.2e-19);
        assert_tight(eval(f, const_interval!(0.0, 5.0)), 0.0, 8298273880.676804);
        assert_tight(
            eval(f, const_interval!(-2.0, 5.0)),
            -18.564802414575553,
            8298273880.676804,
        );
        assert_tight(
            eval(f, const_interval!(26.0, 27.0)),
            8.314637164730987e291,
            inf,
        );
        assert_eq!(
            eval(f, const_interval!(26.9, 27.1)),
            interval!(max, inf).unwrap()
        );
        assert_eq!(
            eval(f, const_interval!(1e3, 1e4)),
            interval!(max, inf).unwrap()
        );
        assert_eq!(
            eval(f, const_interval!(1e300, 1e300)),
            interval!(max, inf).unwrap()
        );
        assert_eq!(
            eval(f, const_interval!(-1e300, -1e300)),
            interval!(-inf, -max).unwrap()
        );
        assert_eq!(
            eval(f, interval!(1e300, inf).unwrap()),
            interval!(max, inf).unwrap()
        );
        assert_eq!(
            eval(f, interval!(-inf, -1e300).unwrap()),
            interval!(-inf, -max).unwrap()
        );
        assert_tight(
            eval(f, interval!(-inf, 5.0).unwrap()),
            -inf,
            8298273880.676804,
        );
        assert_tight(
            eval(f, interval!(-5.0, inf).unwrap()),
            -8298273880.676804,
            inf,
        );
        assert_eq!(eval(f, Interval::ENTIRE), Interval::ENTIRE);

        let y = eval(f, const_interval!(26.7, 26.71));
        assert!(y.inf() <= 8.499867261268985e307 && 1.4494591189327311e308 <= y.sup());
        assert!(y.sup() < inf);
    }

    #[test]
    fn fresnel_enclosures() {
        let c = TupperIntervalSet::fresnel_c as fn(&TupperIntervalSet) -> TupperIntervalSet;
        let s = TupperIntervalSet::fresnel_s;
        let inf = f64::INFINITY;
        let ulp = 1.2e-16;
        // (f, x, y, tol), where y is the range of f over x rounded outward.
        let cases = [
            (c, (1e20, 1e20), (0.49999999999999994, 0.5), ulp),
            (s, (1e20, 1e20), (0.49999999999999994, 0.5), ulp),
            (c, (-1e20, -1e20), (-0.5, -0.49999999999999994), ulp),
            (
                c,
                (1e10, inf),
                (0.49999999996816896, 0.5000000000318311),
                1e-14,
            ),
            (
                s,
                (0.001, 0.0010001),
                (5.235987755982065e-10, 5.23755870939373e-10),
                1e-20,
            ),
            (s, (0.0, 1e-5), (0.0, 5.23598775598299e-16), 1e-22),
            (
                s,
                (-0.1, 0.1),
                (-0.0005235895476122108, 0.0005235895476122108),
                1e-18,
            ),
            (
                s,
                (-1.0, 1.0),
                (-0.4382591473903548, 0.4382591473903548),
                1e-15,
            ),
            (
                c,
                (0.99, 1.01),
                (0.7797358102198937, 0.7798934003768229),
                1e-15,
            ),
            (c, (2.0, 2.5), (0.457413009641777, 0.640806840445254), 1e-15),
            (
                s,
                (2.0, 2.5),
                (0.34341567836369824, 0.6289396585401118),
                1e-15,
            ),
            (
                c,
                (1.0, inf),
                (0.32105618641067807, 0.7798934003768229),
                1e-15,
            ),
            (
                s,
                (1.0, inf),
                (0.34341567836369824, 0.7139722140219397),
                1e-15,
            ),
            (c, (0.0, inf), (0.0, 0.7798934003768229), 0.0),
            (
                c,
                (-0.0038, 24.6),
                (-0.0037999999998044954, 0.7798934003768229),
                1e-15,
            ),
            (
                c,
                (-inf, inf),
                (-0.7798934003768229, 0.7798934003768229),
                0.0,
            ),
        ];
        for (f, (a, b), (y_inf, y_sup), tol) in cases {
            let x = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()));
            let r = f(&x)
                .iter()
                .fold(Interval::EMPTY, |acc, r| acc.convex_hull(r.x));
            assert!(r.inf() <= y_inf && r.sup() >= y_sup, "{:?}", r);
            assert!(r.inf() >= y_inf - tol && r.sup() <= y_sup + tol, "{:?}", r);
        }
    }

    #[test]
    fn inverse_erf() {
        use Decoration::{Dac, Trv};
        const INF: f64 = f64::INFINITY;
        let f = |a: f64, b: f64| {
            TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()))
                .inverse_erf()
                .iter()
                .map(|y| (y.x, y.d))
                .collect::<Vec<_>>()
        };

        for (a, b) in [
            (-INF, -1.0),
            (-2.0, -1.0),
            (-1.0, -1.0),
            (1.0, 1.0),
            (1.0, 2.0),
            (1.0, INF),
            (2.0, 3.0),
        ] {
            assert!(f(a, b).is_empty());
        }

        assert_eq!(
            f(0.5, 0.5),
            [(const_interval!(0.4769362762044698, 0.4769362762044699), Dac)]
        );
        assert_eq!(
            f(-0.5, -0.5),
            [(
                const_interval!(-0.4769362762044699, -0.4769362762044698),
                Dac
            )]
        );
        assert_eq!(
            f(0.9999999999999999, 0.9999999999999999),
            [(const_interval!(5.8635847487551676, 5.863584748755168), Dac)]
        );
        assert_eq!(
            f(0.25, 0.75),
            [(const_interval!(0.2253120550121781, 0.8134198475976187), Dac)]
        );
        assert_eq!(
            f(0.5, 1.0),
            [(const_interval!(0.4769362762044698, INF), Trv)]
        );
        assert_eq!(
            f(-1.0, 0.5),
            [(const_interval!(-INF, 0.4769362762044699), Trv)]
        );
        assert_eq!(
            f(0.5, 2.0),
            [(const_interval!(0.4769362762044698, INF), Trv)]
        );
        assert_eq!(f(-INF, INF), [(Interval::ENTIRE, Trv)]);
    }

    #[test]
    fn inverse_erfc() {
        use Decoration::{Dac, Trv};
        const INF: f64 = f64::INFINITY;
        let f = |a: f64, b: f64| {
            TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()))
                .inverse_erfc()
                .iter()
                .map(|y| (y.x, y.d))
                .collect::<Vec<_>>()
        };

        for (a, b) in [
            (-INF, 0.0),
            (-1.0, 0.0),
            (0.0, 0.0),
            (2.0, 2.0),
            (2.0, 3.0),
            (2.0, INF),
            (3.0, 4.0),
        ] {
            assert!(f(a, b).is_empty());
        }

        assert_eq!(f(1.0, 1.0), [(const_interval!(0.0, 0.0), Dac)]);
        assert_eq!(
            f(1.5, 1.5),
            [(
                const_interval!(-0.4769362762044699, -0.4769362762044698),
                Dac
            )]
        );
        assert_eq!(
            f(5e-324, 5e-324),
            [(const_interval!(27.213293210812946, 27.21329321081295), Dac)]
        );
        assert_eq!(
            f(1.9999999999999998, 1.9999999999999998),
            [(
                const_interval!(-5.805018683193453, -5.8050186831934525),
                Dac
            )]
        );
        assert_eq!(
            f(0.25, 0.75),
            [(const_interval!(0.2253120550121781, 0.8134198475976187), Dac)]
        );
        assert_eq!(
            f(0.0, 1.5),
            [(const_interval!(-0.4769362762044699, INF), Trv)]
        );
        assert_eq!(
            f(0.5, 2.0),
            [(const_interval!(-INF, 0.4769362762044699), Trv)]
        );
        assert_eq!(
            f(-1.0, 1.5),
            [(const_interval!(-0.4769362762044699, INF), Trv)]
        );
        assert_eq!(f(-INF, INF), [(Interval::ENTIRE, Trv)]);
    }
}
