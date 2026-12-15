use super::*;

/// |sinh(x)| > f64::MAX and cosh(x) > f64::MAX for |x| ≥ `SINH_OVERFLOW_X` (sinh(711) ≈ 3.0e308).
const SINH_OVERFLOW_X: f64 = 711.0;

impl TupperIntervalSet {
    impl_arb_op!(
        acosh(x),
        {
            let x = x.intersection(ONE_TO_INF);
            let a = x.inf();
            let b = x.sup();
            if x.wid() <= MAX_REL_WID_FOR_BALL * (a - 1.0) {
                arb_acosh(x)
            } else {
                // acosh is increasing.
                let sup = if b == f64::INFINITY {
                    b
                } else {
                    arb_acosh(i(b)).sup()
                };
                interval!(arb_acosh(i(a)).inf(), sup).unwrap()
            }
        },
        ge!(x, 1.0)
    );

    impl_arb_op!(asinh(x), {
        let a = x.inf();
        let b = x.sup();
        let y = if x.is_common_interval() && x.wid() <= MAX_REL_WID_FOR_BALL * x.mag().max(1.0) {
            arb_asinh(x)
        } else {
            // asinh is increasing.
            let inf = if a == f64::NEG_INFINITY {
                a
            } else {
                arb_asinh(i(a)).inf()
            };
            let sup = if b == f64::INFINITY {
                b
            } else {
                arb_asinh(i(b)).sup()
            };
            interval!(inf, sup).unwrap()
        };
        // asinh(x) lies between 0 and x, since asinh(0) = 0 and 0 < asinh'(x) ≤ 1.
        y.intersection(x.convex_hull(ZERO))
    });

    impl_arb_op!(
        atanh(x),
        if x.interior(M_ONE_TO_ONE) {
            let a = x.inf();
            let b = x.sup();
            let y = if x.wid() <= MAX_REL_WID_FOR_BALL * (1.0 - x.mag()) {
                arb_atanh_accurate(x)
            } else {
                // atanh is increasing.
                interval!(
                    arb_atanh_accurate(i(a)).inf(),
                    arb_atanh_accurate(i(b)).sup()
                )
                .unwrap()
            };
            // atanh(x) has the same sign as x.
            if a >= 0.0 {
                y.intersection(ZERO_TO_INF)
            } else if b <= 0.0 {
                y.intersection(N_INF_TO_ZERO)
            } else {
                y
            }
        } else {
            x.atanh()
        },
        gt!(x, -1.0) & lt!(x, 1.0)
    );

    impl_arb_op!(cosh(x), {
        let a = x.inf();
        let b = x.sup();
        // cosh is decreasing on (-∞, 0] and increasing on [0, ∞), and cosh(0) = 1.
        if a <= 0.0 && b >= 0.0 {
            interval!(1.0, cosh_ru(b.max(-a))).unwrap()
        } else if a > -SINH_OVERFLOW_X
            && b < SINH_OVERFLOW_X
            && exp_ball_is_tight(a, b)
            // Arb bounds the variation over the ball by the radius times cosh(x) instead of |sinh(x)|,
            // which overestimates it by the factor coth|x|, at most coth(1) < 1.5 for |x| ≥ 1.
            && (a == b || x.mig() >= 1.0)
        {
            arb_cosh(x)
        } else if a > 0.0 {
            interval!(cosh_rd(a), cosh_ru(b)).unwrap()
        } else {
            interval!(cosh_rd(b), cosh_ru(a)).unwrap()
        }
    });

    impl_arb_op!(sinh(x), {
        let a = x.inf();
        let b = x.sup();
        // sinh is increasing, and sinh(0) = 0.
        let y = if a > -SINH_OVERFLOW_X && b < SINH_OVERFLOW_X && exp_ball_is_tight(a, b) {
            arb_sinh(x)
        } else {
            interval!(sinh_rd(a), sinh_ru(b)).unwrap()
        };
        clamp_increasing(a, b, y, 0.0, 0.0)
    });

    impl_arb_op!(
        tanh(x),
        if x.is_common_interval() {
            let a = x.inf();
            let b = x.sup();
            // Measured: the ball is at most 1.34 times as wide as the range.
            let y = if b - a <= 1.0 / 16.0 {
                arb_tanh(x)
            } else {
                interval!(arb_tanh_rd(i(a)), arb_tanh_ru(i(b))).unwrap()
            };
            // tanh is increasing, and tanh(0) = 0.
            clamp_increasing(a, b, y, 0.0, 0.0)
        } else {
            x.tanh()
        }
    );
}

arb_fn!(arb_acosh(x), arb_acosh(x, x, ARB_PREC), ZERO_TO_INF);

arb_fn!(arb_asinh(x), arb_asinh(x, x, ARB_PREC), Interval::ENTIRE);

arb_fn!(arb_atanh(x), arb_atanh(x, x, ARB_PREC), Interval::ENTIRE);

/// Returns an enclosure of atanh(x), where x ⊆ (-1, 1).
fn arb_atanh_accurate(x: Interval) -> Interval {
    // Unless the ball is very narrow, Arb computes log1p(-2x / (x - 1)) / 2, which overestimates
    // the range for x < 0, e.g., by a factor of 3.4 for [-0.995, -0.9925]. Since atanh is odd,
    // evaluate it on balls centered at x ≥ 0 instead.
    if x.mid() < 0.0 {
        -arb_atanh(-x)
    } else {
        arb_atanh(x)
    }
}

arb_fn!(
    arb_cosh(x),
    arb_cosh(x, x, ARB_PREC),
    ONE_TO_INF,
    arb_cosh_rd,
    arb_cosh_ru
);

/// Returns a lower bound of cosh(`x`), where `x` is not NaN.
fn cosh_rd(x: f64) -> f64 {
    if x.abs() >= SINH_OVERFLOW_X {
        f64::MAX
    } else {
        arb_cosh_rd(i(x))
    }
}

/// Returns an upper bound of cosh(`x`), where `x` is not NaN.
fn cosh_ru(x: f64) -> f64 {
    if x.abs() >= SINH_OVERFLOW_X {
        f64::INFINITY
    } else {
        arb_cosh_ru(i(x))
    }
}

arb_fn!(
    arb_sinh(x),
    arb_sinh(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_sinh_rd,
    arb_sinh_ru
);

/// Returns a lower bound of sinh(`x`), where `x` is not NaN.
fn sinh_rd(x: f64) -> f64 {
    if x <= -SINH_OVERFLOW_X {
        f64::NEG_INFINITY
    } else if x >= SINH_OVERFLOW_X {
        f64::MAX
    } else {
        arb_sinh_rd(i(x))
    }
}

/// Returns an upper bound of sinh(`x`), where `x` is not NaN.
fn sinh_ru(x: f64) -> f64 {
    if x <= -SINH_OVERFLOW_X {
        f64::MIN
    } else if x >= SINH_OVERFLOW_X {
        f64::INFINITY
    } else {
        arb_sinh_ru(i(x))
    }
}

arb_fn!(
    arb_tanh(x),
    arb_tanh(x, x, ARB_PREC),
    M_ONE_TO_ONE,
    arb_tanh_rd,
    arb_tanh_ru
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::{assert_tight, eval};
    use inari::*;

    #[test]
    fn acosh() {
        let f = TupperIntervalSet::acosh;
        let iv = |a: f64, b: f64| interval!(a, b).unwrap();
        // Wide inputs.
        assert_tight(
            eval(f, iv(1.0000000000000002, 2.0)),
            2.1073424255447014e-8,
            1.3169578969248168,
        );
        assert_tight(
            eval(f, iv(1.5, 1e10)),
            0.9624236501192068,
            23.718998110500404,
        );
        assert_tight(eval(f, iv(2.0, 3.0)), 1.3169578969248166, 1.762747174039086);
        assert_tight(
            eval(f, iv(1e300, f64::MAX)),
            691.4686750787736,
            710.475860073944,
        );
        assert_tight(eval(f, iv(0.5, 2.0)), 0.0, 1.3169578969248168);
        assert_tight(eval(f, iv(1.0, f64::INFINITY)), 0.0, f64::INFINITY);
    }

    #[test]
    fn asinh() {
        let f = TupperIntervalSet::asinh;
        let iv = |a: f64, b: f64| interval!(a, b).unwrap();
        // Wide inputs.
        assert_tight(
            eval(f, iv(-1.0, 1.0)),
            -0.881373587019543,
            0.881373587019543,
        );
        assert_tight(eval(f, iv(0.0, 1e10)), 0.0, 23.718998110500404);
        assert_tight(
            eval(f, iv(-f64::MAX, f64::MAX)),
            -710.475860073944,
            710.475860073944,
        );
        assert_tight(eval(f, iv(2.0, 10.0)), 1.4436354751788103, 2.99822295029797);
        assert_tight(
            eval(f, iv(f64::NEG_INFINITY, 1.0)),
            f64::NEG_INFINITY,
            0.881373587019543,
        );
        // The sign of the input is preserved.
        let y = eval(f, iv(0.0, 1e-3));
        assert_eq!(y.inf(), 0.0);
        assert!(0.0009999998333334085 <= y.sup() && y.sup() <= 1e-3);
    }

    #[test]
    fn atanh() {
        let f = TupperIntervalSet::atanh;
        let iv = |a: f64, b: f64| interval!(a, b).unwrap();
        // For x < 0, where Arb's ball can be much wider than the range.
        let y = eval(f, iv(-0.995, -0.9925));
        assert!(
            iv(-2.9944807084449314, -2.7911211950610557).subset(y)
                && y.subset(iv(-2.9944808, -2.7911211)),
            "{y:?}"
        );
        // Wide inputs.
        assert_tight(
            eval(f, iv(-0.9999, -0.999)),
            -4.951718775643099,
            -3.8002011672501994,
        );
        assert_tight(
            eval(f, iv(-0.5, 0.25)),
            -0.5493061443340549,
            0.25541281188299536,
        );
        assert_tight(
            eval(f, iv(-0.9, 0.9)),
            -1.4722194895832204,
            1.4722194895832204,
        );
        // The sign of the input is preserved.
        let y = eval(f, iv(0.0, 1e-3));
        assert_eq!(y.inf(), 0.0);
        assert!(0.0010000003333335335 <= y.sup() && y.sup() <= 1.00001e-3);
    }

    #[test]
    fn cosh_near_zero() {
        // `inner` is the exact range rounded outward to f64.
        let check = |a: f64, b: f64, inner: Interval, outer: Interval| {
            let x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            let y = x.cosh().into_iter().exactly_one().unwrap().x;
            assert!(inner.subset(y) && y.subset(outer), "{y:?}");
        };

        check(
            1e-5,
            1.0001e-5,
            const_interval!(1.0000000000499998, 1.0000000000500102),
            const_interval!(1.0000000000499993, 1.0000000000500107),
        );
        check(
            0.5,
            0.50000005,
            const_interval!(1.1276259652063807, 1.1276259912611475),
            const_interval!(1.1276259652063803, 1.127625991261148),
        );
        check(
            -0.1,
            -0.0999999,
            const_interval!(1.0050041580391336, 1.0050041680558037),
            const_interval!(1.0050041580391331, 1.0050041680558042),
        );
    }
}
