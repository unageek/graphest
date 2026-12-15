use super::*;

const FRAC_PI_2_RD: f64 = 1.5707963267948966; // π/2, rounded down.

impl TupperIntervalSet {
    impl_arb_op!(
        elliptic_e(x),
        if x.is_singleton() {
            elliptic_e_point(x.inf())
        } else {
            // E is decreasing on (-∞, 1]: E'(m) = (E(m) - K(m))/(2m) < 0 (DLMF 19.4.1 with m = k²).
            let a = x.inf();
            let b = x.sup();
            let inf = if b >= 1.0 {
                1.0
            } else {
                elliptic_e_point(b).inf()
            };
            let sup = if a == f64::NEG_INFINITY {
                f64::INFINITY
            } else {
                elliptic_e_point(a).sup()
            };
            interval!(inf, sup).unwrap()
        },
        le!(x, 1.0)
    );

    impl_arb_op!(
        elliptic_e_inc(phi, m),
        {
            // E(φ, m) is increasing in φ, since ∂E/∂φ = √(1 - m sin²φ) ≥ 0, and decreasing
            // (resp. increasing) in m for φ ≥ 0 (resp. φ ≤ 0),
            // since ∂E/∂m = -∫₀^φ sin²θ/(2√(1 - m sin²θ)) dθ.
            let m = m.intersection(N_INF_TO_ONE);
            let a = phi.inf();
            let b = phi.sup();
            let c = m.inf();
            let d = m.sup();
            if a == b && c == d {
                elliptic_e_inc_point(a, c)
            } else {
                let inf = elliptic_e_inc_point(a, if a >= 0.0 { d } else { c }).inf();
                let sup = elliptic_e_inc_point(b, if b >= 0.0 { c } else { d }).sup();
                interval!(inf, sup).unwrap()
            }
        },
        le!(m, 1.0)
    );

    impl_arb_op!(
        elliptic_f(phi, m),
        {
            // F(φ, m) is increasing in φ, since ∂F/∂φ = 1/√(1 - m sin²φ) > 0, and increasing
            // (resp. decreasing) in m for φ ≥ 0 (resp. φ ≤ 0),
            // since ∂F/∂m = ∫₀^φ sin²θ/(2(1 - m sin²θ)^(3/2)) dθ.
            let m = m.intersection(N_INF_TO_ONE);
            let a = phi.inf();
            let b = phi.sup();
            let c = m.inf();
            let d = m.sup();
            if a == b && c == d {
                elliptic_f_point(a, c)
            } else {
                let inf = elliptic_f_point(a, if a >= 0.0 { c } else { d }).inf();
                let sup = elliptic_f_point(b, if b >= 0.0 { d } else { c }).sup();
                interval!(inf, sup).unwrap()
            }
        },
        // F(φ, 1) = tanh⁻¹(sin φ) for |φ| < π/2, and F(φ, m) → ±∞ as m → 1⁻ for |φ| ≥ π/2.
        lt!(m, 1.0) | le!(m, 1.0) & le!(phi.abs(), FRAC_PI_2_RD)
    );

    impl_arb_op!(
        elliptic_k(x),
        {
            let a = x.inf();
            let b = x.sup();
            // Evaluating over the ball takes one Arb call instead of two and is about as tight
            // as evaluating at the endpoints, unless the ball, whose radius is rounded up,
            // gets close to the singularity at 1.
            if x.wid() < 1.0 - b {
                arb_elliptic_k(x)
            } else {
                // K is increasing on (-∞, 1): K'(m) = (E(m) - (1 - m) K(m))/(2m(1 - m)) > 0
                // (DLMF 19.4.1 with m = k²).
                let inf = if a == f64::NEG_INFINITY {
                    0.0
                } else {
                    arb_elliptic_k_rd(i(a))
                };
                let sup = if b >= 1.0 {
                    f64::INFINITY
                } else {
                    arb_elliptic_k_ru(i(b))
                };
                interval!(inf, sup).unwrap()
            }
        },
        lt!(x, 1.0)
    );
}

/// Returns an enclosure of E(`m`), where `m` ≤ 1 must be finite.
fn elliptic_e_point(m: f64) -> Interval {
    use crate::arb::{Acb, Arb};
    // Arb loses precision as m → -∞, e.g., it gives 41 bits of E(-10^300) at 64-bit precision.
    // So we retry with higher precision.
    let m = Acb::from(Arb::from_interval(i(m)));
    let mut y = Acb::new();
    eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
        unsafe {
            graphest_flint_sys::acb_elliptic_e(y.as_mut_ptr(), m.as_ptr(), prec);
        }
        y.real().to_interval().intersection(ONE_TO_INF)
    })
}

/// Returns an enclosure of E(`phi`, `m`), where `m` ≤ 1.
fn elliptic_e_inc_point(phi: f64, m: f64) -> Interval {
    if phi == 0.0 {
        ZERO
    } else if phi.is_infinite() || m == f64::NEG_INFINITY {
        // E(φ, m) → ±∞ as φ → ±∞, and as m → -∞ for φ ≠ 0.
        infinity_with_sign_of(phi)
    } else {
        acb_elliptic_inc(graphest_flint_sys::acb_elliptic_e_inc, phi, m)
    }
}

/// Returns an enclosure of F(`phi`, `m`), where `m` ≤ 1.
fn elliptic_f_point(phi: f64, m: f64) -> Interval {
    if phi.is_infinite() || m == 1.0 && phi.abs() > FRAC_PI_2_RD {
        // F(φ, m) → ±∞ as φ → ±∞, and as m → 1⁻ for |φ| > π/2.
        infinity_with_sign_of(phi)
    } else if m == f64::NEG_INFINITY {
        // F(φ, m) → 0 as m → -∞.
        ZERO
    } else {
        acb_elliptic_inc(graphest_flint_sys::acb_elliptic_f, phi, m)
    }
}

acb_fn_reals!(
    arb_elliptic_k(x),
    acb_elliptic_k(x, x, ARB_PREC),
    ZERO_TO_INF,
    arb_elliptic_k_rd,
    arb_elliptic_k_ru
);

/// Returns an interval whose infimum or supremum is ±∞ with the sign of `x`, which must not be zero.
fn infinity_with_sign_of(x: f64) -> Interval {
    if x > 0.0 {
        const_interval!(f64::MAX, f64::INFINITY)
    } else {
        const_interval!(f64::NEG_INFINITY, f64::MIN)
    }
}

/// Returns an enclosure of `f`(`phi`, `m`), where `f` is either `acb_elliptic_e_inc`
/// or `acb_elliptic_f`, and `phi` and `m` must be finite.
fn acb_elliptic_inc(
    f: unsafe extern "C" fn(
        *mut graphest_flint_sys::acb_struct,
        *const graphest_flint_sys::acb_struct,
        *const graphest_flint_sys::acb_struct,
        std::os::raw::c_int,
        graphest_flint_sys::slong,
    ),
    phi: f64,
    m: f64,
) -> Interval {
    use crate::arb::{Acb, Arb};
    // Arb reduces φ modulo π, which takes more precision as |φ| grows: at 64-bit precision,
    // it gives NaN for |φ| ≳ 10^18, and |φ| close to f64::MAX takes 2048 bits.
    // It also loses precision near φ = ±π/2 when m is close to 1. So we retry with higher precision.
    // Starting at a precision of at least log2|φ| + ARB_PREC skips the attempts that fail
    // to reduce φ, which can take long, e.g., about 5 ms for E(10^308, 1/2).
    let mut prec = ARB_PREC;
    while (prec as f64) < phi.abs().log2() + ARB_PREC as f64 {
        prec *= 2;
    }
    let phi = Acb::from(Arb::from_interval(i(phi)));
    let m = Acb::from(Arb::from_interval(i(m)));
    let mut y = Acb::new();
    eval_until_accurate(prec, 32 * ARB_PREC, |prec| {
        unsafe {
            f(y.as_mut_ptr(), phi.as_ptr(), m.as_ptr(), 0, prec);
        }
        y.real().to_interval()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::*;

    /// Checks that `f(x)` is a single interval with decoration `d` that contains `y`
    /// and exceeds it by a relative error of at most 1e-12 at each endpoint.
    /// If `y` is `None`, checks that `f(x)` is empty.
    fn test_tight(
        f: fn(&TupperIntervalSet) -> TupperIntervalSet,
        x: Interval,
        y: Option<&str>,
        d: Decoration,
    ) {
        let zs = f(&TupperIntervalSet::from(DecInterval::new(x)));
        let Some(y) = y else {
            assert!(zs.is_empty());
            return;
        };
        let y = interval!(y).unwrap();
        let zs = zs.iter().collect::<Vec<_>>();
        assert_eq!(zs.len(), 1);
        let z = zs[0];
        assert_eq!(z.d, d);
        assert!(y.subset(z.x));
        assert!(z.x.inf() >= y.inf() - 1e-12 * y.inf().abs());
        assert!(z.x.sup() <= y.sup() + 1e-12 * y.sup().abs());
    }

    #[test]
    fn elliptic_e() {
        use Decoration::*;
        let f = TupperIntervalSet::elliptic_e;
        let one_m_2_30 = 1.0 - 2.0f64.powi(-30);
        let one_m_2_31 = 1.0 - 2.0f64.powi(-31);

        test_tight(
            f,
            const_interval!(-1.0, 0.0),
            Some("[1.570796326794896619231322, 1.910098894513856008952381]"),
            Dac,
        );
        test_tight(
            f,
            const_interval!(-5.0, -4.0),
            Some("[2.635183581595630092335329, 2.830198246345877312510978]"),
            Dac,
        );
        test_tight(
            f,
            const_interval!(0.0, 0.999),
            Some("[1.002170790834445167577328, 1.570796326794896619231322]"),
            Dac,
        );
        test_tight(
            f,
            interval!(one_m_2_30, one_m_2_31).unwrap(),
            Some("[1.000000002707838002063347, 1.000000005254290100771962]"),
            Dac,
        );
        test_tight(
            f,
            const_interval!(f64::MIN, 0.0),
            Some("[1.570796326794896619231322, 1.340780792994259635529117e154]"),
            Dac,
        );
        test_tight(
            f,
            const_interval!(f64::NEG_INFINITY, 0.5),
            Some("[1.350643881047675502520175, +inf]"),
            Dac,
        );
        test_tight(
            f,
            const_interval!(-1.0, 2.0),
            Some("[1, 1.910098894513856008952381]"),
            Trv,
        );
        test_tight(
            f,
            const_interval!(-1e300, -1e300),
            Some("[1.00000000000000002625238e150]"),
            Dac,
        );
        test_tight(f, const_interval!(1.0, 1.0), Some("[1]"), Dac);
        test_tight(f, const_interval!(1.0, f64::INFINITY), Some("[1]"), Trv);
        test_tight(f, const_interval!(2.0, 3.0), None, Trv);
    }

    #[test]
    fn elliptic_inc() {
        use Decoration::{Dac, Trv};
        const INF: f64 = f64::INFINITY;
        type Op = fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet;
        let e: Op = TupperIntervalSet::elliptic_e_inc;
        let f: Op = TupperIntervalSet::elliptic_f;
        let eval = |op: Op, phi: (f64, f64), m: (f64, f64)| {
            let phi = TupperIntervalSet::from(dec_interval!(phi.0, phi.1).unwrap());
            let m = TupperIntervalSet::from(dec_interval!(m.0, m.1).unwrap());
            op(&phi, &m)
        };

        // `inner` is the exact range rounded outward to f64.
        let check = |op: Op,
                     phi: (f64, f64),
                     m: (f64, f64),
                     inner: Interval,
                     outer: Interval,
                     d: Decoration| {
            let y = eval(op, phi, m).into_iter().exactly_one().unwrap();
            assert!(inner.subset(y.x) && y.x.subset(outer), "{y:?}");
            assert_eq!(y.d, d);
        };

        // Monotonicity in φ and m.
        check(
            f,
            (0.5, 2.0),
            (-10.0, 0.5),
            const_interval!(0.3942524714172691, 2.444382636061119),
            const_interval!(0.39425247141, 2.44438263607),
            Dac,
        );
        check(
            f,
            (-5.0, -0.5),
            (-10.0, 0.5),
            const_interval!(-5.963643375085343, -0.3942524714172691),
            const_interval!(-5.96364337509, -0.39425247141),
            Dac,
        );
        check(
            f,
            (-0.5, 2.0),
            (-10.0, 0.5),
            const_interval!(-0.5104671356280048, 2.444382636061119),
            const_interval!(-0.51046713563, 2.44438263607),
            Dac,
        );
        check(
            e,
            (0.5, 2.0),
            (-10.0, 0.5),
            const_interval!(0.48991095979251714, 5.023381525092778),
            const_interval!(0.48991095979, 5.0233815251),
            Dac,
        );
        check(
            e,
            (-5.0, -0.5),
            (-10.0, 0.5),
            const_interval!(-11.85941949044565, -0.48991095979251714),
            const_interval!(-11.8594194905, -0.48991095979),
            Dac,
        );
        check(
            e,
            (-0.5, 2.0),
            (-10.0, 0.5),
            const_interval!(-0.657342227565134, 5.023381525092778),
            const_interval!(-0.65734222757, 5.0233815251),
            Dac,
        );

        // m = 1, where F(φ, 1) = tanh⁻¹(sin φ) for |φ| < π/2.
        check(
            f,
            (1.0, 1.0),
            (1.0, 1.0),
            const_interval!(1.226191170883517, 1.2261911708835171),
            const_interval!(1.22619117088, 1.22619117089),
            Dac,
        );
        check(
            f,
            (FRAC_PI_2_RD, FRAC_PI_2_RD),
            (1.0, 1.0),
            const_interval!(38.025003373828866, 38.02500337382887),
            const_interval!(38.0250033738, 38.0250033739),
            Dac,
        );
        check(
            e,
            (2.0, 2.0),
            (1.0, 1.0),
            const_interval!(1.0907025731743183, 1.0907025731743185),
            const_interval!(1.09070257317, 1.09070257318),
            Dac,
        );

        // Partially defined.
        check(
            f,
            (0.0, 2.0),
            (0.5, 1.0),
            const_interval!(0.0, INF),
            const_interval!(0.0, INF),
            Trv,
        );
        check(
            e,
            (0.0, 2.0),
            (0.5, 2.0),
            const_interval!(0.0, 1.6628951029536019),
            const_interval!(0.0, 1.66289510296),
            Trv,
        );

        // Undefined.
        assert!(eval(f, (2.0, 3.0), (1.0, 1.0)).is_empty());
        assert!(eval(f, (0.0, 1.0), (1.5, 2.0)).is_empty());
        assert!(eval(e, (0.0, 1.0), (1.5, 2.0)).is_empty());

        // Infinite endpoints.
        for op in [e, f] {
            check(
                op,
                (0.0, INF),
                (f64::NEG_INFINITY, 0.5),
                const_interval!(0.0, INF),
                const_interval!(0.0, INF),
                Dac,
            );
            check(
                op,
                (f64::NEG_INFINITY, 0.0),
                (f64::NEG_INFINITY, 0.5),
                const_interval!(f64::NEG_INFINITY, 0.0),
                const_interval!(f64::NEG_INFINITY, 0.0),
                Dac,
            );
        }
        check(
            f,
            (0.5, 0.5),
            (f64::NEG_INFINITY, -10.0),
            const_interval!(0.0, 0.3942524714172691),
            const_interval!(0.0, 0.39425247142),
            Dac,
        );

        // Precision loss in Arb.
        check(
            f,
            (1e20, 1e20),
            (-10.0, -10.0),
            const_interval!(5.034846827357044e19, 5.034846827357045e19),
            const_interval!(5.0348468273e19, 5.0348468274e19),
            Dac,
        );
        check(
            f,
            (1e300, 1e300),
            (0.5, 0.5),
            const_interval!(1.1803405990160961e300, 1.1803405990160963e300),
            const_interval!(1.18034059901e300, 1.18034059902e300),
            Dac,
        );
        check(
            e,
            (1e300, 1e300),
            (0.5, 0.5),
            const_interval!(8.598466001022377e299, 8.598466001022379e299),
            const_interval!(8.5984660010e299, 8.5984660011e299),
            Dac,
        );
        let m = 1.0 - f64::EPSILON / 2.0;
        check(
            f,
            (FRAC_PI_2_RD, FRAC_PI_2_RD),
            (m, m),
            const_interval!(19.754694640147108, 19.75469464014711),
            const_interval!(19.7546946401, 19.7546946402),
            Dac,
        );
        check(
            e,
            (FRAC_PI_2_RD, FRAC_PI_2_RD),
            (m, m),
            const_interval!(1.0000000000000009, 1.000000000000001),
            const_interval!(0.9999999999, 1.0000000001),
            Dac,
        );
        check(
            e,
            (1.57078, 1.57078),
            (1.0, 1.0),
            const_interval!(0.9999999998667178, 0.999999999866718),
            const_interval!(0.9999999998667174, 0.9999999998667184),
            Dac,
        );
        check(
            f,
            (1.5707, 1.5707),
            (1.0, 1.0),
            const_interval!(9.940911213655458, 9.94091121365546),
            const_interval!(9.94091121365545, 9.940911213655466),
            Dac,
        );
    }

    #[test]
    fn elliptic_k() {
        use Decoration::*;
        let f = TupperIntervalSet::elliptic_k;

        test_tight(
            f,
            const_interval!(-1e10, 0.5),
            Some("[1.289921982579263854328867e-4, 1.85407467730137191843385]"),
            Dac,
        );
        test_tight(
            f,
            const_interval!(f64::MIN, -1.0),
            Some("[2.65724011463622780028452e-152, 1.31102877714605990523242]"),
            Dac,
        );
        test_tight(
            f,
            interval!(0.0, 1.0 - 2.0f64.powi(-40)).unwrap(),
            Some("[1.570796326794896619231322, 15.24923797232203670878914]"),
            Dac,
        );
        test_tight(
            f,
            const_interval!(f64::NEG_INFINITY, 0.5),
            Some("[0, 1.85407467730137191843385]"),
            Dac,
        );
        test_tight(
            f,
            const_interval!(0.5, 1.0),
            Some("[1.85407467730137191843385, +inf]"),
            Trv,
        );
        test_tight(
            f,
            const_interval!(-1e300, -1e300),
            Some("[3.467740583102267341441412e-148]"),
            Dac,
        );
        test_tight(f, const_interval!(1.0, 1.0), None, Trv);
    }
}
