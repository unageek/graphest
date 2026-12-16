use super::*;

// min_{x > 0} ln Γ(x), rounded down.
const LN_GAMMA_MIN_RD: f64 = -0.12148629053584961;

impl TupperIntervalSet {
    pub fn digamma(&self, site: Option<Site>) -> Self {
        self.digamma_impl(arb_digamma_point, site)
    }

    pub fn gamma(&self, site: Option<Site>) -> Self {
        if self.iter().all(|x| {
            let a = x.x.inf();
            let b = x.x.sup();
            b < 0.0 && a.ceil() > b.floor() || a > 0.0
        }) {
            let mut rs = Self::new();
            for x in self {
                let dec = Decoration::Com.min(x.d);
                let y = gamma_off_poles(x.x);
                rs.insert(TupperInterval::new(DecInterval::set_dec(y, dec), x.g));
            }
            rs.normalize(false);
            rs
        } else {
            self.gamma_impl(site)
        }
    }

    impl_arb_op!(
        ln_gamma(x),
        {
            let a = x.inf();
            let b = x.sup();
            // ln Γ is decreasing on (0, argmin] and increasing on [argmin, +∞),
            // and tends to +∞ as x → 0⁺ and as x → +∞.
            let at = |t: f64| {
                if t <= 0.0 || t == f64::INFINITY {
                    MAX_TO_INF
                } else {
                    arb_ln_gamma_point(t)
                }
            };
            if b <= interval_set_ops::GAMMA_ARGMIN_RD {
                monotone_over(x, false, at)
            } else if a >= interval_set_ops::GAMMA_ARGMIN_RU {
                monotone_over(x, true, at)
            } else {
                interval!(LN_GAMMA_MIN_RD, at(a).sup().max(at(b).sup())).unwrap()
            }
        },
        gt!(x, 0.0)
    );
}

/// Returns an enclosure of ψ(`x`).
///
/// `x` must be finite and must not be a pole.
fn arb_digamma_point(x: f64) -> Interval {
    use crate::arb::Arb;
    // Arb loses precision near the poles and the zeros, e.g., it gives only 12 bits
    // of ψ(-4 - 2^-50) at 64-bit precision. So we retry with higher precision.
    let x = Arb::from_interval(i(x));
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 16 * ARB_PREC, |prec| {
        unsafe {
            graphest_flint_sys::arb_digamma(y.as_mut_ptr(), x.as_ptr(), prec);
        }
        y.to_interval()
    })
}

arb_fn!(
    pub(super) arb_gamma(x),
    arb_gamma(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_gamma_rd,
    arb_gamma_ru
);

/// Returns an enclosure of Γ(x), where `x` must be a subset of either (0, ∞)
/// or (k, k + 1) for some integer k < 0.
fn gamma_off_poles(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if a > 0.0 {
        // Over a ball, Arb bounds the variation of Γ by the radius times max |ψ|, which is loose
        // around the minimum point of Γ, whereas the endpoints give the exact range.
        if a == b {
            arb_gamma(x)
        } else {
            interval_set_ops::gamma_nonneg(a, b, |x| arb_gamma_rd(i(x)), |x| arb_gamma_ru(i(x)))
        }
    } else {
        // Γ has the sign of (-1)^k on (k, k + 1).
        let positive = a.floor() % 2.0 == 0.0;
        if a == b {
            arb_gamma(x).intersection(if positive { ZERO_TO_INF } else { N_INF_TO_ZERO })
        } else {
            let y = abs_gamma_neg_unit(a, b);
            if positive {
                y
            } else {
                -y
            }
        }
    }
}

/// Returns an enclosure of |Γ| over [`a`, `b`], which must be a subset of (k, k + 1)
/// for some integer k < 0.
///
/// On (k, k + 1), ln|Γ| is convex, and its derivative ψ is increasing from -∞ to +∞
/// (DLMF 5.15.1). So |Γ| attains the maximum over [a, b] at a or b, and the minimum
/// at the zero of ψ if [a, b] contains it, or at a or b otherwise.
fn abs_gamma_neg_unit(a: f64, b: f64) -> Interval {
    let ga = arb_gamma(i(a)).abs();
    let gb = arb_gamma(i(b)).abs();
    let pa = arb_digamma_point(a);
    if pa.inf() >= 0.0 {
        return interval!(ga.inf(), gb.sup()).unwrap();
    }
    let pb = arb_digamma_point(b);
    if pb.sup() <= 0.0 {
        return interval!(gb.inf(), ga.sup()).unwrap();
    }
    // The minimum of ln|Γ| is at least the value at which its tangent lines at a and b intersect,
    // which is a tight bound if [a, b] is narrow. Otherwise, the reflection formula gives a tighter
    // one: |Γ(x)| = π / |sin(π x) Γ(1 - x)| ≥ π / max(1, Γ(1 - a)), since 1 - x ∈ [1 - b, 1 - a],
    // Γ ≤ 1 on [1, 2] and Γ is increasing on [2, +∞).
    let (la, lb) = (ga.ln(), gb.ln());
    let t = (lb - la + pa * i(a) - pb * i(b)) / (pa - pb);
    let min_tangent = (la + pa * (t - i(a))).exp();
    let min_reflection = Interval::PI / arb_gamma(ONE - i(a)).max(ONE);
    let inf = [min_tangent, min_reflection]
        .into_iter()
        .filter(|y| !y.is_empty())
        .fold(0.0, |inf: f64, y| inf.max(y.inf()));
    interval!(inf, ga.sup().max(gb.sup())).unwrap()
}

/// Returns an enclosure of ln Γ(`x`).
///
/// `x` must be positive and finite.
fn arb_ln_gamma_point(x: f64) -> Interval {
    use crate::arb::Arb;
    // Arb loses precision near the zeros 1 and 2, e.g., it gives only 10 bits
    // of ln Γ(1 + 2^-52) at 64-bit precision. So we retry with higher precision.
    let x = Arb::from_interval(i(x));
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
        unsafe {
            graphest_flint_sys::arb_lgamma(y.as_mut_ptr(), x.as_ptr(), prec);
        }
        y.to_interval()
            .intersection(const_interval!(LN_GAMMA_MIN_RD, f64::INFINITY))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::{assert_tight, iv};
    use inari::*;

    #[test]
    fn digamma_point() {
        // (x, the tightest enclosure of ψ(x))
        let cases: [(f64, f64, f64); 10] = [
            (-7.25, 5.189977214956287, 5.189977214956288),
            (-5.0000000000009095, 1099511627777.706, 1099511627777.7063),
            (-4.999999999999999, -1125899906842622.4, -1125899906842622.2),
            (-3.0000000000000004, 2251799813685249.0, 2251799813685249.5),
            (
                -2.9999999999999996,
                -2251799813685246.8,
                -2251799813685246.5,
            ),
            (-2.0000009536743164, 1048576.922781574, 1048576.9227815743),
            (-1.0000000000000002, 4503599627370496.0, 4503599627370497.0),
            (
                -0.9999999999999999,
                -9007199254740992.0,
                -9007199254740991.0,
            ),
            (
                -0.4999999990686774,
                0.036489982299759506,
                0.03648998229975951,
            ),
            (0.25, -4.2274535333762655, -4.227453533376265),
        ];
        for (x, inf, sup) in cases {
            assert_tight(arb_digamma_point(x), inf, sup);
        }
    }

    #[test]
    fn gamma_near_minimum() {
        // `inner` is the exact range rounded outward to f64.
        fn check(y: TupperIntervalSet, inner: Interval) {
            let y = y.into_iter().exactly_one().unwrap().x;
            assert!(inner.subset(y), "{y:?}");
        }
        let x = |a: f64, b: f64| TupperIntervalSet::from(dec_interval!(a, b).unwrap());

        check(
            x(1.4616314141522897, 1.4616328757844348).gamma(None),
            const_interval!(0.8856031944108886, 0.8856031944111176),
        );
        check(
            x(1.4616314141522897, 1.4616328757844348).ln_gamma(),
            const_interval!(-0.12148629053584961, -0.1214862905355912),
        );
        // Γ(x) = π / (sin(π x) Γ(1 - x)), where 1 - x is close to the minimum point of Γ.
        check(
            x(-0.4616322449683622, -0.4616320449683622).gamma(None),
            const_interval!(-3.5733315150423666, -3.5733312430974165),
        );
        // Around the maximum point -2.6107208684441446… of Γ on (-3, -2), where the reflection formula
        // overestimates the range by a factor of about 5700.
        let y = x(-2.6108, -2.6106)
            .gamma(None)
            .into_iter()
            .exactly_one()
            .unwrap()
            .x;
        let inner = const_interval!(-0.888136428772804, -0.8881363584012418);
        assert!(inner.subset(y) && y.wid() <= 2.0 * inner.wid(), "{y:?}");
        // Wide intervals that contain the extremum and have an endpoint near a pole,
        // where Γ < 0 with the maxima Γ(-2.6107…) = -0.8881… and Γ(-0.5040…) = -3.5446….
        let y = x(-2.9999999999, -2.0000000001)
            .gamma(None)
            .into_iter()
            .exactly_one()
            .unwrap()
            .x;
        assert!(y.sup() <= -0.5, "{y:?}");
        let y = x(-0.99, -0.01)
            .gamma(None)
            .into_iter()
            .exactly_one()
            .unwrap()
            .x;
        assert!(y.sup() <= -3.14, "{y:?}");
        // Arb's enclosure over a ball, which graphest-flint-sys patches to bound the propagated
        // error over the whole ball. Γ(1.4616331449683623) = 0.88560319441131718….
        let y = arb_gamma(const_interval!(1.4616311449683623, 1.4616331449683623));
        assert!(y.sup() >= 0.8856031944113173, "{y:?}");
    }

    #[test]
    fn ln_gamma_point() {
        // Around the zeros 1 and 2, where Arb loses precision.
        // (x, the tightest enclosure of ln Γ(x))
        let cases = [
            (
                1.0 + 2f64.powi(-52),
                -1.281676242696001e-16,
                -1.2816762426960008e-16,
            ),
            (
                1.0 - 2f64.powi(-53),
                6.408381213480006e-17,
                6.408381213480008e-17,
            ),
            (
                2.0 + 2f64.powi(-51),
                1.8775396131086241e-16,
                1.8775396131086244e-16,
            ),
        ];
        for (x, inf, sup) in cases {
            assert_tight(arb_ln_gamma_point(x), inf, sup);
        }
    }

    #[test]
    fn ln_gamma() {
        // Checks that ln Γ([a, b]) contains `inner` and is contained in `outer`.
        let check = |a: f64, b: f64, inner: Interval, outer: Interval, dec: Decoration| {
            let y = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap())).ln_gamma();
            let hull = y.iter().fold(Interval::EMPTY, |h, y| h.convex_hull(y.x));
            assert!(
                inner.subset(hull) && hull.subset(outer),
                "{a}, {b}: {hull:?}"
            );
            assert_eq!(y.decoration(), dec);
        };
        check(
            10.0,
            20.0,
            iv(12.8018274800815, 39.3398841871994),
            iv(12.8018, 39.34),
            Decoration::Dac,
        );
        check(
            1e-320,
            1e-300,
            iv(690.7755278982138, 736.827240890973),
            iv(690.77, 736.83),
            Decoration::Dac,
        );
        check(
            1e-12,
            1.0,
            iv(0.0, 27.63102111592797),
            iv(-1e-15, 27.6311),
            Decoration::Dac,
        );
        check(
            5.0,
            f64::INFINITY,
            iv(3.1780539, f64::MAX),
            iv(3.178, f64::INFINITY),
            Decoration::Dac,
        );
        check(
            0.0,
            2.0,
            iv(-0.12148629053584, f64::MAX),
            iv(-0.1214862905358497, f64::INFINITY),
            Decoration::Trv,
        );
        check(
            -1.0,
            1.0,
            iv(0.0, f64::MAX),
            iv(-1e-15, f64::INFINITY),
            Decoration::Trv,
        );
    }
}
