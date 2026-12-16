use super::*;

/// exp(x) > f64::MAX for x ≥ `EXP_OVERFLOW_X` (exp(710) ≈ 2.2e308), and
/// 0 < exp(x) < 2^-1074 for x ≤ `EXP_UNDERFLOW_X` (exp(-745) ≈ 2.8e-324).
/// These also keep Arb's arguments within |x| ≤ 2^128, beyond which it gives up.
const EXP_OVERFLOW_X: f64 = 710.0;
const EXP_UNDERFLOW_X: f64 = -745.0;

// -1/e, rounded down and up.
const FRAC_M_ONE_E_RD: f64 = -0.36787944117144233;
const FRAC_M_ONE_E_RU: f64 = -0.3678794411714423;

impl TupperIntervalSet {
    impl_arb_op!(exp(x), {
        let a = x.inf();
        let b = x.sup();
        let y = (a > EXP_UNDERFLOW_X && b < EXP_OVERFLOW_X && exp_ball_is_tight(a, b))
            .then(|| arb_exp(x))
            // The ball can overflow where the range does not, e.g., for [709, 709.782712893384].
            .filter(|y| y.is_common_interval())
            .unwrap_or_else(|| monotone_over(x, true, exp_at));
        // exp is increasing, and exp(0) = 1.
        clamp_increasing(a, b, y, 0.0, 1.0)
    });

    impl_arb_op!(
        lambert_w(k, x),
        if k.inf() == 0.0 {
            // W₀ is increasing on [-1/e, +∞), where W₀(-1/e) = -1.
            monotone_over(x, true, |t| {
                if t <= FRAC_M_ONE_E_RD {
                    const_interval!(-1.0, -1.0)
                } else if t == f64::INFINITY {
                    MAX_TO_INF
                } else {
                    arb_lambert_w_0(i(t))
                }
            })
        } else {
            // W₋₁ is decreasing on [-1/e, 0), where W₋₁(-1/e) = -1, and W₋₁(x) → -∞ as x → 0⁻.
            monotone_over(x, false, |t| {
                if t <= FRAC_M_ONE_E_RD {
                    const_interval!(-1.0, -1.0)
                } else if t >= 0.0 {
                    N_INF_TO_MIN
                } else {
                    arb_lambert_w_m1(i(t))
                }
            })
        },
        {
            assert!(
                k == ZERO || k == const_interval!(-1.0, -1.0),
                "`k` must be either 0 or -1 in `W(k, x)`"
            );
            if k.inf() == 0.0 {
                ge!(x, FRAC_M_ONE_E_RU)
            } else {
                ge!(x, FRAC_M_ONE_E_RU) & lt!(x, 0.0)
            }
        }
    );

    impl_arb_op!(ln(x), ln(x), gt!(x, 0.0));

    pub fn re_ln(&self, rhs: &Self) -> Self {
        self.re_ln_impl(rhs, ln)
    }

    pub fn pow(&self, rhs: &Self, site: Option<Site>) -> Self {
        if self.iter().all(|x| {
            let a = x.x.inf();
            let b = x.x.sup();
            a > 0.0 && b < f64::INFINITY
        }) && rhs.iter().all(|y| y.x.is_common_interval())
        {
            pow_common(self, rhs)
        } else {
            self.pow_impl(rhs, site)
        }
    }

    pub fn pow_rational(&self, rhs: &Self, site: Option<Site>) -> Self {
        if self.iter().all(|x| {
            let a = x.x.inf();
            let b = x.x.sup();
            a > 0.0 && b < f64::INFINITY
        }) && rhs.iter().all(|y| y.x.is_common_interval())
        {
            pow_common(self, rhs)
        } else {
            self.pow_rational_impl(rhs, site)
        }
    }
}

arb_fn!(arb_exp(x), arb_exp(x, x, ARB_PREC), ZERO_TO_INF);

/// Returns an enclosure of exp(`x`), where `x` is not NaN.
fn exp_at(x: f64) -> Interval {
    if x <= EXP_UNDERFLOW_X {
        interval!(0.0, f64::from_bits(1)).unwrap()
    } else if x >= EXP_OVERFLOW_X {
        MAX_TO_INF
    } else {
        arb_exp(i(x))
    }
}

arb_fn!(
    arb_lambert_w_0(x),
    arb_lambertw(x, x, 0, ARB_PREC),
    const_interval!(-1.0, f64::INFINITY)
);

arb_fn!(
    arb_lambert_w_m1(x),
    arb_lambertw(x, x, 1, ARB_PREC),
    const_interval!(f64::NEG_INFINITY, -1.0)
);

arb_fn!(arb_ln(x), arb_log(x, x, ARB_PREC), Interval::ENTIRE);

/// Returns an enclosure of ln(`x`), which is cheaper than [`Interval::ln`].
fn ln(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if a > 0.0 && b < f64::INFINITY {
        // The ball is cheaper, but measured on plots, it is noticeably looser
        // unless x is narrow relative to its magnitude.
        let y = if b - a <= a / 16.0 {
            arb_ln(x)
        } else {
            monotone_over(x, true, |t| arb_ln(i(t)))
        };
        // ln is increasing, and ln(1) = 0.
        clamp_increasing(a, b, y, 1.0, 0.0)
    } else {
        x.ln()
    }
}

arb_fn!(
    arb_pow(x, y),
    arb_pow(x, x, y, ARB_PREC),
    ZERO_TO_INF,
    arb_pow_rd,
    arb_pow_ru
);

fn pow_common(xs: &TupperIntervalSet, ys: &TupperIntervalSet) -> TupperIntervalSet {
    let mut rs = TupperIntervalSet::new();
    for x in xs {
        for y in ys {
            if let Some(g) = x.g.union(y.g) {
                let dec = Decoration::Com.min(x.d).min(y.d);
                let z = pow_positive(x.x, y.x);
                rs.insert(TupperInterval::new(DecInterval::set_dec(z, dec), g));
            }
        }
    }
    rs.normalize(false);
    rs
}

/// Returns an enclosure of x^y.
///
/// Precondition: x ⊆ (0, +∞) and y is bounded.
fn pow_positive(x: Interval, y: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    let c = y.inf();
    let d = y.sup();
    // x^y overflows or underflows as exp(y ln(x)) does. Arb gives up for |y ln(x)| > 2^128.
    let t = y * x.ln();
    if t.inf() >= EXP_OVERFLOW_X || t.sup() <= EXP_UNDERFLOW_X {
        return monotone_over(t, true, exp_at);
    }
    if b - a <= a / 64.0 && d - c <= 1.0 / 64.0 {
        // For such narrow boxes, Arb is nearly as tight as evaluating at the corners.
        return arb_pow(x, y);
    }
    // For wider boxes, Arb can be much wider, e.g., [0, +∞] for [1e-12, 1]^[2, 3],
    // whose range is [1e-36, 1]. Instead, evaluate x^y = exp(y ln(x)) at the corners
    // where y ln(x), a bilinear function of (ln(x), y), takes its extrema.
    let rd = |x: f64, y: f64| arb_pow_rd(i(x), i(y));
    let ru = |x: f64, y: f64| arb_pow_ru(i(x), i(y));
    if d <= 0.0 {
        if b <= 1.0 {
            interval!(rd(b, d), ru(a, c))
        } else if a >= 1.0 {
            interval!(rd(b, c), ru(a, d))
        } else {
            interval!(rd(b, c), ru(a, c))
        }
    } else if c >= 0.0 {
        if b <= 1.0 {
            interval!(rd(a, d), ru(b, c))
        } else if a >= 1.0 {
            interval!(rd(a, c), ru(b, d))
        } else {
            interval!(rd(a, d), ru(b, d))
        }
    } else {
        interval!(rd(a, d).min(rd(b, c)), ru(a, c).max(ru(b, d)))
    }
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::{assert_tight, eval, iv};
    use inari::*;

    type SetFn = fn(&TupperIntervalSet) -> TupperIntervalSet;

    type IntervalFn = fn(Interval) -> Interval;

    #[test]
    fn exp_ln_hyperbolic_critical_points() {
        // (f, c, f(c)), where f is increasing.
        let cases: [(SetFn, f64, f64); 4] = [
            (TupperIntervalSet::exp, 0.0, 1.0),
            (TupperIntervalSet::ln, 1.0, 0.0),
            (TupperIntervalSet::sinh, 0.0, 0.0),
            (TupperIntervalSet::tanh, 0.0, 0.0),
        ];
        for (f, c, v) in cases {
            for h in [1e-9, 1e-3, 0.03, 0.5, 2.0] {
                assert_eq!(eval(f, interval!(c, c + h).unwrap()).inf(), v);
                assert_eq!(eval(f, interval!(c - h, c).unwrap()).sup(), v);
            }
            let x = c + 1e-20;
            assert!(eval(f, interval!(x, x).unwrap()).inf() >= v);
            let x = c - 1e-20;
            assert!(eval(f, interval!(x, x).unwrap()).sup() <= v);
        }

        let f = TupperIntervalSet::cosh;
        for h in [1e-9, 1e-3, 0.5, 2.0] {
            let x = interval!(-h, h).unwrap();
            assert_tight(eval(f, x), 1.0, x.cosh().sup());
        }
    }

    #[test]
    fn exp_ln_hyperbolic_wide() {
        let fs: [(SetFn, IntervalFn); 5] = [
            (TupperIntervalSet::exp, Interval::exp),
            (TupperIntervalSet::ln, Interval::ln),
            (TupperIntervalSet::sinh, Interval::sinh),
            (TupperIntervalSet::cosh, Interval::cosh),
            (TupperIntervalSet::tanh, Interval::tanh),
        ];
        // Wide enough to be evaluated at the endpoints.
        let xs = [
            const_interval!(-500.0, -3.0),
            const_interval!(-20.0, 30.0),
            const_interval!(-1.0, 1.0),
            const_interval!(-0.1, 1.2),
            const_interval!(0.0, 10.0),
            const_interval!(0.5, 2.0),
            const_interval!(3.0, 500.0),
            const_interval!(1e-20, 2.0),
            const_interval!(5e-324, 1e300),
        ];
        for (f, g) in fs {
            for x in xs {
                let y = g(x);
                if !y.is_empty() {
                    assert_tight(eval(f, x), y.inf(), y.sup());
                }
            }
        }
    }

    #[test]
    fn exp_hyperbolic_huge() {
        let inf = f64::INFINITY;
        assert_eq!(
            eval(TupperIntervalSet::exp, const_interval!(1e39, 1e40)),
            const_interval!(f64::MAX, f64::INFINITY)
        );
        assert_eq!(
            eval(TupperIntervalSet::sinh, const_interval!(-1e40, -1e39)),
            const_interval!(f64::NEG_INFINITY, f64::MIN)
        );

        let fs: [(SetFn, IntervalFn); 4] = [
            (TupperIntervalSet::exp, Interval::exp),
            (TupperIntervalSet::sinh, Interval::sinh),
            (TupperIntervalSet::cosh, Interval::cosh),
            (TupperIntervalSet::tanh, Interval::tanh),
        ];
        let xs = [
            const_interval!(1e39, 1e40),
            const_interval!(-1e40, -1e39),
            const_interval!(-1e40, 1e39),
            const_interval!(1e300, 1e300),
            const_interval!(-1e300, -1e300),
            const_interval!(600.0, 800.0),
            const_interval!(-800.0, -600.0),
            const_interval!(709.0, 711.0),
            const_interval!(709.9, 709.9),
            const_interval!(710.2, 712.0),
            const_interval!(-712.0, -710.2),
            const_interval!(-747.0, -745.0),
            const_interval!(-745.5, -745.5),
            interval!(-inf, 0.0).unwrap(),
            interval!(0.0, inf).unwrap(),
            Interval::ENTIRE,
        ];
        for (f, g) in fs {
            for x in xs {
                let y = g(x);
                assert_tight(eval(f, x), y.inf(), y.sup());
            }
        }

        // Arb's ball overflows, where x includes the largest f64 with exp(x) < f64::MAX
        // or with sinh(x) < f64::MAX.
        let cases: [(SetFn, IntervalFn, Interval); 4] = [
            (
                TupperIntervalSet::exp,
                Interval::exp,
                const_interval!(709.0, 709.782712893384),
            ),
            (
                TupperIntervalSet::sinh,
                Interval::sinh,
                const_interval!(709.78, 710.4758600739439),
            ),
            (
                TupperIntervalSet::sinh,
                Interval::sinh,
                const_interval!(-710.4758600739439, -709.78),
            ),
            (
                TupperIntervalSet::cosh,
                Interval::cosh,
                const_interval!(709.78, 710.4758600739439),
            ),
        ];
        for (f, g, x) in cases {
            let y = g(x);
            assert_tight(eval(f, x), y.inf(), y.sup());
        }
    }

    #[test]
    fn lambert_w() {
        use Decoration::*;
        // -1/e rounded down and up.
        const RD: f64 = -0.36787944117144233;
        const RU: f64 = -0.3678794411714423;
        const INF: f64 = f64::INFINITY;
        const NEG_INF: f64 = f64::NEG_INFINITY;

        // (k, x, an interval that W_k(x) must contain or `None` for ∅, decoration)
        let cases = [
            (
                0.0,
                (RU, RU),
                Some((-0.9999999846957459, -0.9999999846957458)),
                Dac,
            ),
            (0.0, (RD, RU), Some((-1.0, -0.9999999846957458)), Trv),
            (0.0, (RD, RD), None, Trv),
            (0.0, (NEG_INF, RD), None, Trv),
            (0.0, (-1.0, -0.5), None, Trv),
            (
                0.0,
                (-0.1, 1.0),
                Some((-0.11183255915896298, 0.567143290409784)),
                Dac,
            ),
            (
                0.0,
                (f64::MAX, f64::MAX),
                Some((703.2270331047702, 703.2270331047703)),
                Dac,
            ),
            (0.0, (0.0, INF), Some((0.0, INF)), Dac),
            (0.0, (NEG_INF, INF), Some((-1.0, INF)), Trv),
            (
                -1.0,
                (RU, RU),
                Some((-1.0000000153042543, -1.000000015304254)),
                Dac,
            ),
            (-1.0, (RD, RU), Some((-1.0000000153042543, -1.0)), Trv),
            (-1.0, (RD, RD), None, Trv),
            (-1.0, (NEG_INF, RD), None, Trv),
            (-1.0, (-1.0, -0.5), None, Trv),
            (-1.0, (0.0, 0.0), None, Trv),
            (-1.0, (0.0, 1.0), None, Trv),
            (
                -1.0,
                (-0.2, -0.1),
                Some((-3.5771520639572976, -2.542641357773526)),
                Dac,
            ),
            (-1.0, (-0.1, 0.0), Some((NEG_INF, -3.577152063957297)), Trv),
            (
                -1.0,
                (-5e-324, -5e-324),
                Some((-751.0615595398791, -751.061559539879)),
                Dac,
            ),
            (-1.0, (NEG_INF, INF), Some((NEG_INF, -1.0)), Trv),
        ];
        for (k, (a, b), y, d) in cases {
            let k = TupperIntervalSet::from(dec_interval!(k, k).unwrap());
            let x = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()));
            let ys = k.lambert_w(&x);
            match y {
                Some((y0, y1)) => {
                    assert_eq!(ys.len(), 1);
                    assert!(interval!(y0, y1)
                        .unwrap()
                        .subset(ys.iter().next().unwrap().x));
                }
                None => assert!(ys.is_empty()),
            }
            assert_eq!(ys.decoration(), d);
        }
    }

    #[test]
    fn log_base_near_one() {
        // ln([1, 2]) ≥ 0, so the division is not cut.
        let b = TupperIntervalSet::from(const_dec_interval!(1.0, 2.0));
        let x = TupperIntervalSet::from(const_dec_interval!(2.0, 3.0));
        let y = x.log(&b, Some(Site::new(0)));
        assert_eq!(y.len(), 1);
        let y = y.iter().next().unwrap().x;
        assert!(0.99 < y.inf() && y.inf() <= 1.0 && y.sup() == f64::INFINITY);
    }

    #[test]
    fn pow_positive() {
        let pow = |x: Interval, y: Interval| {
            let x = TupperIntervalSet::from(DecInterval::new(x));
            let y = TupperIntervalSet::from(DecInterval::new(y));
            let z = x.pow(&y, None);
            assert_eq!(z.decoration(), Decoration::Com);
            assert_eq!(z.len(), 1);
            z.iter().next().unwrap().x
        };

        assert_eq!(pow(iv(1.0, 2.0), iv(0.0, 10.0)), iv(1.0, 1024.0));
        assert_eq!(pow(iv(0.5, 2.0), iv(-1.0, 1.0)), iv(0.5, 2.0));
        // The minimum 1/2 is attained at the corner (1/4, 1/2).
        assert_eq!(pow(iv(0.25, 0.3125), iv(0.4375, 0.5)).inf(), 0.5);
        let z = pow(iv(1e-12, 1.0), iv(2.0, 3.0));
        assert!(z.inf() >= 0.0 && z.inf() <= 1e-36 && z.sup() == 1.0);
        // Overflow and underflow, where Arb gives up.
        assert_eq!(
            super::pow_positive(iv(2.0, 3.0), iv(1e40, 2e40)),
            iv(f64::MAX, f64::INFINITY)
        );
        assert_eq!(
            super::pow_positive(iv(2.0, 3.0), iv(-2e40, -1e40)),
            iv(0.0, f64::from_bits(1))
        );
    }
}
