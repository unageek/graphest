use crate::{
    arb_interval_set_ops::{
        cached, monotone_over, Cache, ARB_PREC, MAX_REL_WID_FOR_BALL, MAX_TO_INF, M_ONE_TO_ONE,
        N_INF_TO_ZERO, ONE, ONE_HALF, ZERO, ZERO_TO_INF,
    },
    interval_set::{Site, TupperIntervalSet},
    interval_set_ops::i,
};
use inari::{const_interval, interval, Interval};
use std::{cell::RefCell, f64::consts::PI};

// argmin_{x > 0} sinc(x), rounded down.
const SINC_ARGMIN_RD: f64 = 4.493409457909063;
// min_{x > 0} sinc(x), rounded down.
const SINC_MIN_RD: f64 = -0.21723362821122166;
// The second smallest positive critical point of sinc, denoted by argmax2, rounded down.
const SINC_ARGMAX2_RD: f64 = 7.725251836937707;
// max_{x ≥ argmin} sinc(x) = sinc(argmax2), rounded up.
const SINC_MAX2_RU: f64 = 0.12837455352589916;

// Over a ball wider than about 2^-24, Arb's sin and cos have an absolute error of about 2^-30,
// which dominates if the range is narrow, e.g., near an extremum. If the result is narrower
// than this, we evaluate them at the endpoints instead.
const USE_ENDPOINTS_FOR_SIN_COS_BELOW: f64 = 9.5367431640625e-7; // 2^-20

impl TupperIntervalSet {
    impl_arb_op!(
        acos(x),
        if x.interior(M_ONE_TO_ONE) && x.wid() <= MAX_REL_WID_FOR_BALL * (1.0 - x.mag()) {
            // acos(x) = atan2(√(1 - x²), x).
            arb_acos(x).intersection(atan2_quadrant_range(ZERO_TO_INF, x))
        } else {
            x.acos()
        },
        ge!(x, -1.0) & le!(x, 1.0)
    );

    impl_arb_op!(
        asin(x),
        if x.interior(M_ONE_TO_ONE) && x.wid() <= MAX_REL_WID_FOR_BALL * (1.0 - x.mag()) {
            // asin(x) has the same sign as x.
            arb_asin(x).intersection(sign_range(x))
        } else {
            x.asin()
        },
        ge!(x, -1.0) & le!(x, 1.0)
    );

    impl_arb_op!(
        atan(x),
        if x.is_common_interval() && x.wid() <= MAX_REL_WID_FOR_BALL * x.mag().max(1.0) {
            // atan(x) has the same sign as x.
            arb_atan(x).intersection(sign_range(x))
        } else if x.is_common_interval() {
            // atan is increasing.
            monotone_over(x, true, |t| arb_atan(i(t)))
        } else {
            x.atan()
        }
    );

    pub fn atan2(&self, rhs: &Self, site: Option<Site>) -> Self {
        self.map2_if_continuous(rhs, atan2_is_continuous, atan2_corners)
            .unwrap_or_else(|| self.atan2_impl(rhs, site))
    }

    impl_arb_op!(cos(x), cos(x));

    pub fn cot(&self, site: Option<Site>) -> Self {
        self.map_if_continuous(
            |x| {
                // x ⊆ (kπ, (k + 1)π) for some integer k.
                (x / Interval::PI).floor().is_singleton() && !x.contains(0.0)
            },
            // cot is decreasing on (kπ, (k + 1)π).
            |x| monotone_over(x, false, |t| arb_cot(i(t))),
        )
        .unwrap_or_else(|| self.cot_impl(site))
    }

    impl_arb_op!(sin(x), sin(x));

    // f(x) = | sin(x)/x  if x ≠ 0,
    //        | 1         otherwise.
    impl_arb_op!(sinc(x), sinc(x));

    pub fn tan(&self, site: Option<Site>) -> Self {
        self.map_if_continuous(
            |x| {
                // x ⊆ ((k - 1/2)π, (k + 1/2)π) for some integer k.
                let a = x.inf();
                let b = x.sup();
                let q_nowrap = (x / Interval::FRAC_PI_2).floor();
                let qa = q_nowrap.inf();
                let qb = q_nowrap.sup();
                let n = if a == b { 0.0 } else { qb - qa };
                let q = qa.rem_euclid(2.0);
                q == 0.0 && n < 1.0 || q == 1.0 && n < 2.0
            },
            // tan is increasing on ((k - 1/2)π, (k + 1/2)π).
            |x| monotone_over(x, true, |t| arb_tan(i(t))),
        )
        .unwrap_or_else(|| self.tan_impl(site))
    }
}

arb_fn!(
    arb_acos(x),
    arb_acos(x, x, ARB_PREC),
    const_interval!(0.0, 3.1415926535897936) // [0, π]
);

arb_fn!(
    arb_asin(x),
    arb_asin(x, x, ARB_PREC),
    const_interval!(-1.5707963267948968, 1.5707963267948968) // [-π/2, π/2]
);

arb_fn!(
    arb_atan(x),
    arb_atan(x, x, ARB_PREC),
    const_interval!(-1.5707963267948968, 1.5707963267948968) // [-π/2, π/2]
);

arb_fn!(
    arb_atan2(y, x),
    arb_atan2(y, y, x, ARB_PREC),
    const_interval!(-3.1415926535897936, 3.1415926535897936) // [-π, π]
);

/// Returns an enclosure of atan2(`y`, `x`), which is cheaper than [`Interval::atan2`].
pub(crate) fn atan2(y: Interval, x: Interval) -> Interval {
    if atan2_is_continuous(y, x) {
        arb_atan2(y, x)
    } else {
        // Arb's ball for `y` can extend across the branch cut even if `y` does not.
        y.atan2(x)
    }
}

/// Returns an enclosure of atan2(`y`, `x`), where `atan2_is_continuous(y, x)` must be `true`.
fn atan2_corners(y: Interval, x: Interval) -> Interval {
    // atan2 has no critical points and is monotone along each edge of `y` × `x`,
    // so it attains the extrema at the corners.
    // Evaluating it there avoids Arb's ball, which can extend across the branch cut
    // when `y` or `x` is close to 0. The corners are determined by the signs of
    // ∂θ/∂y = x/r^2 and ∂θ/∂x = -y/r^2, where θ = atan2(y, x) and r^2 = x^2 + y^2.
    let (y0, y1, x0, x1) = (y.inf(), y.sup(), x.inf(), x.sup());
    let (min, max) = if x0 > 0.0 {
        // θ is increasing in y.
        (
            (y0, if y0 >= 0.0 { x1 } else { x0 }),
            (y1, if y1 >= 0.0 { x0 } else { x1 }),
        )
    } else if y0 > 0.0 {
        // θ is decreasing in x.
        (
            (if x1 >= 0.0 { y0 } else { y1 }, x1),
            (if x0 >= 0.0 { y1 } else { y0 }, x0),
        )
    } else {
        // y < 0, where θ is increasing in x.
        (
            (if x0 >= 0.0 { y0 } else { y1 }, x0),
            (if x1 >= 0.0 { y1 } else { y0 }, x1),
        )
    };
    let at = |(y, x): (f64, f64)| arb_atan2(i(y), i(x));
    let y_min = at(min);
    let y_max = if max == min { y_min } else { at(max) };
    interval!(y_min.inf(), y_max.sup())
        .unwrap()
        .intersection(atan2_quadrant_range(y, x))
}

/// Returns whether `y` × `x` is bounded and disjoint from the branch cut {0} × (-∞, 0] of atan2.
fn atan2_is_continuous(y: Interval, x: Interval) -> bool {
    y.is_common_interval() && x.is_common_interval() && (x.inf() > 0.0 || !y.contains(0.0))
}

arb_fn!(arb_cos(x), arb_cos(x, x, ARB_PREC), M_ONE_TO_ONE);

/// Returns an enclosure of cos(`x`), which is cheaper than [`Interval::cos`].
pub(crate) fn cos(x: Interval) -> Interval {
    let y = arb_cos(x);
    if y.wid() < USE_ENDPOINTS_FOR_SIN_COS_BELOW && !x.is_singleton() {
        cos_from_endpoints(x)
    } else {
        y
    }
}

/// Returns an enclosure of cos(`x`) computed from enclosures at the endpoints,
/// in the same way as [`Interval::cos`].
fn cos_from_endpoints(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    let q_nowrap = (x / Interval::PI).floor();
    let qa = q_nowrap.inf();
    let qb = q_nowrap.sup();
    let n = if a == b { 0.0 } else { qb - qa };
    let q = qa.rem_euclid(2.0);

    // cos is decreasing on [2kπ, (2k + 1)π] and increasing on [(2k + 1)π, (2k + 2)π].
    if n == 0.0 && q == 0.0 {
        interval!(arb_cos(i(b)).inf(), arb_cos(i(a)).sup()).unwrap()
    } else if n == 0.0 && q == 1.0 {
        interval!(arb_cos(i(a)).inf(), arb_cos(i(b)).sup()).unwrap()
    } else if n == 1.0 && q == 0.0 {
        interval!(-1.0, arb_cos(i(a)).sup().max(arb_cos(i(b)).sup())).unwrap()
    } else if n == 1.0 && q == 1.0 {
        interval!(arb_cos(i(a)).inf().min(arb_cos(i(b)).inf()), 1.0).unwrap()
    } else {
        M_ONE_TO_ONE
    }
}

arb_fn!(arb_cot(x), arb_cot(x, x, ARB_PREC), Interval::ENTIRE);

arb_fn!(arb_sin(x), arb_sin(x, x, ARB_PREC), M_ONE_TO_ONE);

/// Returns an enclosure of sin(`x`), which is cheaper than [`Interval::sin`].
pub(crate) fn sin(x: Interval) -> Interval {
    let y = arb_sin(x);
    let y = if y.wid() < USE_ENDPOINTS_FOR_SIN_COS_BELOW && !x.is_singleton() {
        sin_from_endpoints(x)
    } else {
        y
    };
    if x.mag() <= Interval::PI.inf() {
        // sin(x) has the same sign as x on [-π, π].
        y.intersection(sign_range(x))
    } else {
        y
    }
}

/// Returns an enclosure of sin(`x`) computed from enclosures at the endpoints,
/// in the same way as [`Interval::sin`].
fn sin_from_endpoints(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    let q_nowrap = (x / Interval::FRAC_PI_2).floor();
    let qa = q_nowrap.inf();
    let qb = q_nowrap.sup();
    let n = if a == b { 0.0 } else { qb - qa };
    let q = qa.rem_euclid(4.0);

    // sin is increasing on [(2k - 1/2)π, (2k + 1/2)π] and decreasing on [(2k + 1/2)π, (2k + 3/2)π].
    if q == 0.0 && n < 1.0 || q == 3.0 && n < 2.0 {
        interval!(arb_sin(i(a)).inf(), arb_sin(i(b)).sup()).unwrap()
    } else if q == 1.0 && n < 2.0 || q == 2.0 && n < 1.0 {
        interval!(arb_sin(i(b)).inf(), arb_sin(i(a)).sup()).unwrap()
    } else if q == 0.0 && n < 3.0 || q == 3.0 && n < 4.0 {
        interval!(arb_sin(i(a)).inf().min(arb_sin(i(b)).inf()), 1.0).unwrap()
    } else if q == 1.0 && n < 4.0 || q == 2.0 && n < 3.0 {
        interval!(-1.0, arb_sin(i(a)).sup().max(arb_sin(i(b)).sup())).unwrap()
    } else {
        M_ONE_TO_ONE
    }
}

arb_fn!(
    arb_sinc(x),
    arb_sinc(x, x, ARB_PREC),
    const_interval!(SINC_MIN_RD, 1.0)
);

pub(super) fn arb_sin_cos(x: Interval) -> (Interval, Interval) {
    use crate::arb::Arb;
    let mut x = Arb::from_interval(x);
    let mut s = Arb::new();
    let mut c = Arb::new();
    unsafe {
        graphest_flint_sys::arb_sin_cos(s.as_mut_ptr(), c.as_mut_ptr(), x.as_mut_ptr(), ARB_PREC);
    }
    (
        s.to_interval().intersection(M_ONE_TO_ONE),
        c.to_interval().intersection(M_ONE_TO_ONE),
    )
}

/// `x` must be nonempty.
fn sinc(x: Interval) -> Interval {
    const RANGE: Interval = const_interval!(SINC_MIN_RD, SINC_MAX2_RU);
    let a = x.mig();
    let b = x.mag();
    if a == b {
        arb_sinc(i(a))
    } else if a == 0.0 {
        if b <= SINC_ARGMIN_RD {
            // sinc is decreasing on [0, argmin].
            interval!(arb_sinc(i(b)).inf().max(SINC_MIN_RD), 1.0).unwrap()
        } else {
            const_interval!(SINC_MIN_RD, 1.0)
        }
    } else if b <= SINC_ARGMIN_RD {
        interval!(arb_sinc(i(b)).inf().max(SINC_MIN_RD), arb_sinc(i(a)).sup()).unwrap()
    } else if a <= SINC_ARGMIN_RD {
        // sinc is decreasing on [a, argmin] and increasing on [argmin, argmax2].
        let sup_b = if b <= SINC_ARGMAX2_RD {
            arb_sinc(i(b)).sup()
        } else {
            SINC_MAX2_RU
        };
        interval!(SINC_MIN_RD, arb_sinc(i(a)).sup().max(sup_b)).unwrap()
    } else {
        let x = interval!(a, b).unwrap();
        // `arb_sinc` tends to give loose enclosures near the critical points of sinc,
        // which are x_k ≈ (k + 1/2)π - 1/((k + 1/2)π), k = 1, 2, ….
        let mid = x.mid();
        let c = ((mid / PI - 0.5).round() + 0.5) * PI;
        if b - a <= 0.0625 && (mid - (c - 1.0 / c)).abs() <= b - a + 1.0 / a {
            sinc_taylor(x)
        } else if b < f64::INFINITY {
            arb_sinc(x)
        } else {
            // |sinc(x)| ≤ 1/x.
            let e = (ONE / i(a)).sup();
            interval!(-e, e).unwrap()
        }
        .intersection(RANGE)
    }
}

acb_fn_parts!(acb_sinc_parts, acb_sinc);

/// Returns an enclosure of u + i v = sinc(x + i y) as (u, v).
pub(crate) fn complex_sinc(x: Interval, y: Interval) -> (Interval, Interval) {
    thread_local! {
        static CACHE: Cache<(Interval, Interval), (Interval, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (x, y), || {
        if y == ZERO {
            (sinc(x), ZERO)
        } else if x == ZERO {
            (sinhc(y), ZERO)
        } else {
            sinc_series(x, y).unwrap_or_else(|| acb_sinc_parts(x, y))
        }
    })
}

/// Returns an enclosure of u + i v = sinc(x + i y) as (u, v),
/// computed with the series sinc(z) = ∑_{k ≥ 0} (-w)^k/(2k + 1)!, where w = z^2,
/// or [`None`] if |z|^2 is not small enough.
fn sinc_series(x: Interval, y: Interval) -> Option<(Interval, Interval)> {
    const TWO: Interval = const_interval!(2.0, 2.0);
    // For larger |w|, `acb_sinc` mostly gives tighter enclosures.
    const MAX_ABS_W: f64 = 4.0;
    // The series is truncated before the first term whose magnitude is bounded by this.
    const TOL: f64 = 8.673617379884035e-19; // 2^-60
    let abs_w = (x.sqr() + y.sqr()).sup();
    if abs_w > MAX_ABS_W {
        return None;
    }
    let abs_w = interval!(abs_w, abs_w).unwrap();
    let denom = |k: u32| {
        let d = (2 * k * (2 * k + 1)) as f64;
        interval!(d, d).unwrap()
    };
    // t ≥ |w|^n/(2n + 1)!.
    let mut n = 0;
    let mut t = ONE;
    while t.sup() > TOL {
        n += 1;
        t = t * abs_w / denom(n);
    }
    // |∑_{k ≥ n} (-w)^k/(2k + 1)!| ≤ |w|^n/(2n + 1)! / (1 - |w|/((2n + 2)(2n + 3))).
    let tail = (t / (ONE - abs_w / denom(n + 1))).sup();
    let w_re = x.sqr() - y.sqr();
    let w_im = TWO * x * y;
    let mut re = ONE;
    let mut im = ZERO;
    for k in (1..n).rev() {
        let d = denom(k);
        (re, im) = (
            ONE - (w_re * re - w_im * im) / d,
            -(w_re * im + w_im * re) / d,
        );
    }
    let tail = interval!(-tail, tail).unwrap();
    Some((re + tail, im + tail))
}

/// Returns an enclosure of sinc(x) using the Taylor expansion at the midpoint of `x`.
///
/// `x` must be bounded and satisfy `x.inf() > 0`.
fn sinc_taylor(x: Interval) -> Interval {
    const SIX: Interval = const_interval!(6.0, 6.0);
    const TWO: Interval = const_interval!(2.0, 2.0);
    let mid = x.mid();
    let m = i(mid);
    let (sin_m, cos_m) = arb_sin_cos(m);
    // sinc′(x) = (cos(x) - sinc(x))/x and sinc″(x) = -sinc(x) - 2sinc′(x)/x.
    let d0_m = sin_m / m;
    let d1_m = (cos_m - d0_m) / m;
    let d2_m = -d0_m - TWO * d1_m / m;
    // For x > 0, |sinc‴(x)| ≤ min(1/4, 2/x) holds since sinc‴(x) = ∫_0^1 t^3 sin(x t) dt
    // = -cos(x)/x + 3sin(x)/x^2 + 6cos(x)/x^3 - 6sin(x)/x^4.
    let a = x.inf();
    let k = (TWO / i(a)).sup().min(0.25);
    let h = x - m;
    let r = i(h.mag());
    let e = (i(k) * r.sqr() * r / SIX).sup();
    d0_m + d1_m * h + d2_m * h.sqr() * ONE_HALF + interval!(-e, e).unwrap()
}

/// Returns an enclosure of sinc(i x) = sinh(x)/x.
fn sinhc(x: Interval) -> Interval {
    // sinc(i x) > f64::MAX ⟺ |x| > 717.0510070515551…
    const OVERFLOW_X: f64 = 718.0;
    // sinc(i x) is even in x, and increasing on [0, ∞).
    monotone_over(x.abs(), true, |t| {
        if t >= OVERFLOW_X {
            MAX_TO_INF
        } else {
            acb_sinc_parts(ZERO, i(t)).0
        }
    })
}

arb_fn!(arb_tan(x), arb_tan(x, x, ARB_PREC), Interval::ENTIRE);

// Since `Arb::from_interval` rounds up the radius to 30 bits, the ball can contain numbers
// of the opposite sign if |x.inf()| ≪ |x.sup()| or vice versa; e.g., the ball of [1, 10^15]
// contains -3 × 10^5. The following functions are used to recover the sign of the result.

/// Returns `[0, +∞]` if `x ≥ 0`, `[-∞, 0]` if `x ≤ 0`, or `[-∞, +∞]` otherwise.
fn sign_range(x: Interval) -> Interval {
    if x.inf() >= 0.0 {
        ZERO_TO_INF
    } else if x.sup() <= 0.0 {
        N_INF_TO_ZERO
    } else {
        Interval::ENTIRE
    }
}

/// Returns an enclosure of {atan2(y', x') | (y', x') ∈ `y` × `x` \ {(0, 0)}}
/// that only depends on the closed quadrants that `y` × `x` meets.
fn atan2_quadrant_range(y: Interval, x: Interval) -> Interval {
    let pi = Interval::PI;
    let pi_2 = Interval::FRAC_PI_2;
    if x.inf() >= 0.0 {
        (-pi_2).convex_hull(pi_2).intersection(sign_range(y))
    } else if y.inf() >= 0.0 {
        // This includes atan2(0, x') = π for x' < 0.
        if x.sup() <= 0.0 {
            pi_2.convex_hull(pi)
        } else {
            ZERO.convex_hull(pi)
        }
    } else if y.sup() < 0.0 {
        if x.sup() <= 0.0 {
            -pi_2.convex_hull(pi)
        } else {
            -ZERO.convex_hull(pi)
        }
    } else {
        Interval::ENTIRE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arb_interval_set_ops::{
            tests::{assert_tight, eval, iv},
            ONE_TO_INF,
        },
        ast::ComplexPart,
    };
    use inari::*;
    use itertools::Itertools;

    /// Asserts that the hull of `y` contains `inner` and is contained in `outer`,
    /// and that the decoration of `y` is `dec`.
    fn assert_between(y: TupperIntervalSet, inner: Interval, outer: Interval, dec: Decoration) {
        let hull = y.iter().fold(Interval::EMPTY, |h, y| h.convex_hull(y.x));
        assert!(
            inner.subset(hull) && hull.subset(outer),
            "{inner:?} ⊆ {hull:?} ⊆ {outer:?}"
        );
        assert_eq!(y.decoration(), dec);
    }

    #[test]
    fn acos() {
        let f = |a: f64, b: f64| TupperIntervalSet::from(DecInterval::new(iv(a, b))).acos();
        let pi = Interval::PI;
        assert_tight(
            eval(TupperIntervalSet::acos, iv(0.5, 0.5)),
            1.0471975511965976,
            1.0471975511965979,
        );
        assert_tight(
            eval(TupperIntervalSet::acos, iv(-0.3, -0.3)),
            1.875488980810294,
            1.8754889808102941,
        );
        assert_between(
            f(0.0, 0.9),
            iv(0.4510268117962624, 1.5707963267948966),
            iv(0.451, 1.5707963267948968),
            Decoration::Dac,
        );
        assert_between(
            f(-0.9, 0.0),
            iv(1.5707963267948968, 2.6905658417935308),
            iv(1.5707963267948966, 2.6906),
            Decoration::Dac,
        );
        assert_between(
            f(-1.0, 1.0),
            ZERO.convex_hull(pi),
            ZERO.convex_hull(pi),
            Decoration::Dac,
        );
        assert_between(f(-1.0, -1.0), pi, pi, Decoration::Dac);
        assert_between(
            f(0.5, 1.5),
            ZERO,
            iv(0.0, 1.0471975511965979),
            Decoration::Trv,
        );
        assert!(f(-2.0, -1.5).is_empty());
    }

    #[test]
    fn asin_acos_atan2_near_branch_points() {
        // `inner` is the exact range rounded outward to f64.
        fn check(y: TupperIntervalSet, inner: Interval, outer: Interval) {
            let y = y.into_iter().exactly_one().unwrap().x;
            assert!(inner.subset(y) && y.subset(outer), "{y:?}");
        }
        let x = |a: f64, b: f64| TupperIntervalSet::from(dec_interval!(a, b).unwrap());

        check(
            x(0.9999, 0.9999999999999).asin(),
            const_interval!(1.5566540733173844, 1.5707958795117771),
            const_interval!(1.556654073317384, 1.5707958795117776),
        );
        check(
            x(-0.9999999, -0.99).asin(),
            const_interval!(-1.5703491131957876, -1.4292568534704693),
            const_interval!(-1.570349113195788, -1.4292568534704688),
        );
        check(
            x(0.9999, 0.9999999999999).acos(),
            const_interval!(4.472831195534396e-7, 1.41422534775121e-2),
            const_interval!(4.4728311955343947e-7, 1.4142253477512103e-2),
        );
        check(
            x(1e-12, 0.01).atan2(&x(-1.0, -1.0), None),
            const_interval!(3.1315929869031276, 3.1415926535887935),
            const_interval!(3.1315929869031267, 3.1415926535887944),
        );
        check(
            x(1e-300, 1e-200).atan2(&x(-1.0, -1.0), None),
            const_interval!(3.141592653589793, 3.1415926535897936),
            const_interval!(3.1415926535897922, 3.1415926535897944),
        );
        check(
            x(-1.0, 1.0).atan2(&x(1e-12, 0.01), None),
            const_interval!(-1.5707963267938967, 1.5707963267938967),
            const_interval!(-1.5707963267938971, 1.5707963267938971),
        );
    }

    #[test]
    fn asin() {
        let f = |a: f64, b: f64| TupperIntervalSet::from(DecInterval::new(iv(a, b))).asin();
        let pi_2 = Interval::FRAC_PI_2;
        assert_tight(
            eval(TupperIntervalSet::asin, iv(0.5, 0.5)),
            0.5235987755982988,
            0.5235987755982989,
        );
        // Arb's asin is accurate to several ulps.
        assert_between(
            f(-0.3, -0.3),
            iv(-0.3046926540153975, -0.30469265401539747),
            iv(-0.304692654015398, -0.304692654015397),
            Decoration::Dac,
        );
        assert_between(
            f(0.0, 0.9),
            iv(0.0, 1.1197695149986342),
            iv(0.0, 1.1198),
            Decoration::Dac,
        );
        assert_between(
            f(-0.9, 0.0),
            iv(-1.1197695149986342, 0.0),
            iv(-1.1198, 0.0),
            Decoration::Dac,
        );
        assert_between(
            f(-1.0, 1.0),
            (-pi_2).convex_hull(pi_2),
            (-pi_2).convex_hull(pi_2),
            Decoration::Dac,
        );
        assert_between(f(1.0, 1.0), pi_2, pi_2, Decoration::Dac);
        assert_between(
            f(0.5, 1.5),
            iv(0.5235987755982989, 1.5707963267948966),
            iv(0.5235987755982988, 1.5707963267948968),
            Decoration::Trv,
        );
        assert!(f(1.5, 2.0).is_empty());
    }

    #[test]
    fn atan() {
        let f = |a: f64, b: f64| TupperIntervalSet::from(DecInterval::new(iv(a, b))).atan();
        let pi_2 = Interval::FRAC_PI_2;
        assert_tight(
            eval(TupperIntervalSet::atan, iv(1.0, 1.0)),
            0.7853981633974483,
            0.7853981633974484,
        );
        assert_tight(
            eval(TupperIntervalSet::atan, iv(-3.0, -3.0)),
            -1.2490457723982544,
            -1.2490457723982542,
        );
        // Wide intervals, whose balls contain numbers of the opposite sign.
        assert_tight(
            eval(TupperIntervalSet::atan, iv(1.0, 1e15)),
            0.7853981633974483,
            1.5707963267948957,
        );
        assert_tight(
            eval(TupperIntervalSet::atan, iv(-1e15, -1.0)),
            -1.5707963267948957,
            -0.7853981633974483,
        );
        // The ball of this interval contains numbers of the opposite sign.
        assert_between(
            f(1e-12, 1e-2),
            iv(1e-12, 0.009999666686665238),
            iv(0.0, 0.01),
            Decoration::Dac,
        );
        assert_between(
            f(1.0, f64::INFINITY),
            iv(0.7853981633974484, 1.5707963267948966),
            iv(0.7853981633974483, 1.5707963267948968),
            Decoration::Dac,
        );
        assert_between(
            f(f64::NEG_INFINITY, f64::INFINITY),
            (-pi_2).convex_hull(pi_2),
            (-pi_2).convex_hull(pi_2),
            Decoration::Dac,
        );
    }

    #[test]
    fn atan2_quadrant() {
        let f = |c: f64, d: f64, a: f64, b: f64| {
            let y = TupperIntervalSet::from(DecInterval::new(iv(c, d)));
            let x = TupperIntervalSet::from(DecInterval::new(iv(a, b)));
            y.atan2(&x, None)
        };
        let pi = Interval::PI;
        let pi_2 = Interval::FRAC_PI_2;
        let p40 = 1.0 + 2f64.powi(-40);
        // The balls of the following intervals contain numbers of the opposite sign.
        assert_between(
            f(-1.0, 1.0, 1e-300, p40),
            iv(-1.5707963267948966, 1.5707963267948966),
            (-pi_2).convex_hull(pi_2),
            Decoration::Com,
        );
        assert_between(
            f(1e-300, p40, -2.0, -1.0),
            iv(2.3561944901918905, 3.141592653589793),
            pi_2.convex_hull(pi),
            Decoration::Com,
        );
        assert_between(
            f(-p40, -1e-300, -2.0, -1.0),
            iv(-3.141592653589793, -2.3561944901918905),
            -pi_2.convex_hull(pi),
            Decoration::Com,
        );
        assert_between(
            f(1.0, 1.0, -1e15, -1.0),
            iv(2.3561944901923453, 3.1415926535897922),
            pi_2.convex_hull(pi),
            Decoration::Com,
        );
    }

    #[test]
    fn sin_cos_tan_tightness() {
        type F = fn(&TupperIntervalSet) -> TupperIntervalSet;
        let tan: F = |x| x.tan(None);
        // (f, x, the tightest enclosure of f(x))
        let cases: [(F, f64, f64, f64, f64); 9] = [
            (
                TupperIntervalSet::sin,
                1.5707962267948965,
                1.5707964267948966,
                0.9999999999999949,
                1.0,
            ),
            (
                TupperIntervalSet::sin,
                1.5707,
                1.57079,
                0.9999999953605743,
                0.9999999999799859,
            ),
            (
                TupperIntervalSet::sin,
                -1.5707964267948966,
                -1.5707962267948965,
                -1.0,
                -0.9999999999999949,
            ),
            (
                TupperIntervalSet::sin,
                1000001.9283594938,
                1000001.928361494,
                0.9999999999994998,
                1.0,
            ),
            (
                TupperIntervalSet::cos,
                -0.0001,
                0.0001,
                0.9999999949999999,
                1.0,
            ),
            (
                TupperIntervalSet::cos,
                0.0001,
                0.0002,
                0.99999998,
                0.999999995,
            ),
            (
                TupperIntervalSet::cos,
                3.14159,
                3.1416,
                -1.0,
                -0.999999999973015,
            ),
            (
                TupperIntervalSet::cos,
                999997.2159705134,
                999997.2159710135,
                -0.9999999999998751,
                -0.9999999999994998,
            ),
            (tan, 1.5, 1.57, 14.101419947171719, 1255.7655915007897),
        ];
        for (f, a, b, inf, sup) in cases {
            let y = f(&TupperIntervalSet::from(DecInterval::new(
                interval!(a, b).unwrap(),
            )));
            assert_eq!(y.len(), 1);
            let y = y.iter().next().unwrap().x;
            assert!(
                inf.next_down().next_down() <= y.inf() && y.inf() <= inf,
                "{a}, {b}: {y:?}"
            );
            assert!(
                sup <= y.sup() && y.sup() <= sup.next_up().next_up(),
                "{a}, {b}: {y:?}"
            );
        }
    }

    #[test]
    fn sin_tan_sign() {
        type F = fn(&TupperIntervalSet) -> TupperIntervalSet;
        let tan: F = |x| x.tan(None);
        for f in [TupperIntervalSet::sin as F, tan] {
            for h in [1e-8, 2e-7, 1e-3, 1.0] {
                assert_eq!(eval(f, interval!(0.0, h).unwrap()).inf(), 0.0);
                assert_eq!(eval(f, interval!(-h, 0.0).unwrap()).sup(), 0.0);
            }
        }
    }

    #[test]
    fn re_im_sinc() {
        type Point<'a> = (f64, f64, &'a str, &'a str);
        // (x, y, the maximum allowed widths of the real and imaginary parts,
        //  points (x, y, Re sinc(x + i y), Im sinc(x + i y)) in the box)
        let cases: [(Interval, Interval, f64, f64, &[Point]); 9] = [
            (
                const_interval!(-0.01, 0.01),
                const_interval!(-0.01, 0.01),
                3.4e-5,
                6.7e-5,
                &[
                    (
                        -0.01,
                        -0.01,
                        "0.9999999996666666666710758",
                        "-3.333333333174603313381854e-5",
                    ),
                    (-0.01, 0.0, "0.9999833334166664682535499", "0"),
                    (
                        -0.01,
                        0.01,
                        "0.9999999996666666666710758",
                        "3.333333333174603313381854e-5",
                    ),
                    (0.0, -0.01, "1.000016666750000198413668", "0"),
                    (0.0, 0.0, "1", "0"),
                ],
            ),
            (
                const_interval!(0.0, 0.01),
                const_interval!(0.0, 0.01),
                3.4e-5,
                3.4e-5,
                &[
                    (0.0, 0.01, "1.000016666750000198413668", "0"),
                    (
                        0.005,
                        0.005,
                        "0.9999999999791666666666839",
                        "-8.333333333308532092976449e-6",
                    ),
                    (0.01, 0.0, "0.9999833334166664682535499", "0"),
                    (
                        0.01,
                        0.01,
                        "0.9999999996666666666710758",
                        "-3.333333333174603313381854e-5",
                    ),
                ],
            ),
            (
                const_interval!(0.6, 0.61),
                const_interval!(0.0, 0.01),
                2.1e-3,
                2.1e-3,
                &[
                    (0.6, 0.0, "0.9410707889917255996179709", "0"),
                    (
                        0.6,
                        0.01,
                        "0.9410856939445747282270612",
                        "-0.001928938722875607758367362",
                    ),
                    (0.61, 0.0, "0.9391269837712807586602551", "0"),
                    (
                        0.61,
                        0.01,
                        "0.939141830822950943604468",
                        "-0.001958691018178194006442998",
                    ),
                ],
            ),
            (
                const_interval!(-1.0, 1.0),
                const_interval!(-1.0, 1.0),
                0.43,
                0.75,
                &[
                    (
                        -1.0,
                        -1.0,
                        "0.9667107481003567015405623",
                        "-0.3317468333156205932854801",
                    ),
                    (-1.0, 0.0, "0.8414709848078965066525023", "0"),
                    (
                        -1.0,
                        1.0,
                        "0.9667107481003567015405623",
                        "0.3317468333156205932854801",
                    ),
                    (0.0, -1.0, "1.175201193643801456882382", "0"),
                ],
            ),
            (
                const_interval!(0.0, 0.0),
                const_interval!(-0.5, 0.5),
                0.043,
                1e-18,
                &[
                    (0.0, -0.5, "1.042190610987494723244851", "0"),
                    (0.0, 0.0, "1", "0"),
                ],
            ),
            (
                const_interval!(1.0, 1.25),
                const_interval!(0.5, 0.75),
                0.17,
                0.17,
                &[
                    (
                        1.0,
                        0.5,
                        "0.8717112232038682219481411",
                        "-0.1543066164665997171515089",
                    ),
                    (
                        1.0,
                        0.75,
                        "0.9105044085667251992700738",
                        "-0.2385786800061620335134283",
                    ),
                    (
                        1.25,
                        0.5,
                        "0.78332751618717367594086",
                        "-0.1818806042657713581591102",
                    ),
                    (
                        1.25,
                        0.75,
                        "0.8142420216622312880495035",
                        "-0.2811093293564085495070222",
                    ),
                ],
            ),
            (
                const_interval!(3.0, 3.01),
                const_interval!(1.0, 1.01),
                0.009,
                0.009,
                &[
                    (
                        3.0,
                        1.0,
                        "-0.05101617088367938624571919",
                        "-0.3708080642731903903617523",
                    ),
                    (
                        3.0,
                        1.01,
                        "-0.0531208461987986683478223",
                        "-0.3750410395514103336349099",
                    ),
                    (
                        3.01,
                        1.0,
                        "-0.05522790784110595893511114",
                        "-0.3687085384409697749196921",
                    ),
                    (
                        3.01,
                        1.01,
                        "-0.05734867518597444451150582",
                        "-0.3729150659019722659156538",
                    ),
                ],
            ),
            (
                const_interval!(0.0, 1.0),
                const_interval!(0.0, 0.0),
                0.159,
                0.0,
                &[
                    (0.0, 0.0, "1", "0"),
                    (1.0, 0.0, "0.8414709848078965066525023", "0"),
                ],
            ),
            (
                const_interval!(-2.0, 2.0),
                const_interval!(0.0, 0.0),
                0.546,
                0.0,
                &[
                    (0.0, 0.0, "1", "0"),
                    (2.0, 0.0, "0.4546487134128408476980099", "0"),
                ],
            ),
        ];
        for (x, y, re_tol, im_tol, pts) in cases {
            let xs = TupperIntervalSet::from(DecInterval::new(x));
            let ys = TupperIntervalSet::from(DecInterval::new(y));
            let re = xs.sinc_part(&ys, ComplexPart::Re);
            let im = xs.sinc_part(&ys, ComplexPart::Im);
            assert_eq!(re.decoration(), Decoration::Com);
            assert_eq!(im.decoration(), Decoration::Com);
            let re = re
                .iter()
                .map(|y| y.x)
                .fold(Interval::EMPTY, Interval::convex_hull);
            let im = im
                .iter()
                .map(|y| y.x)
                .fold(Interval::EMPTY, Interval::convex_hull);
            for &(px, py, re_exp, im_exp) in pts {
                assert!(x.contains(px) && y.contains(py));
                let re_exp = interval!(&format!("[{re_exp}]")).unwrap();
                let im_exp = interval!(&format!("[{im_exp}]")).unwrap();
                assert!(re_exp.subset(re), "{x:?} {y:?}: {re:?} ⊉ {re_exp:?}");
                assert!(im_exp.subset(im), "{x:?} {y:?}: {im:?} ⊉ {im_exp:?}");
            }
            assert!(re.wid() <= re_tol, "{x:?} {y:?}: {re:?} is too loose");
            assert!(im.wid() <= im_tol, "{x:?} {y:?}: {im:?} is too loose");
        }

        assert_eq!(
            complex_sinc(ZERO, iv(-1.0, f64::INFINITY)),
            (ONE_TO_INF, ZERO)
        );
    }

    #[test]
    fn sinc_constants() {
        let argmin = interval!("[4.493409457909064175307880927276]").unwrap();
        let min = interval!("[-0.2172336282112216574082793255625]").unwrap();
        let argmax2 = interval!("[7.725251836937707164195068933063]").unwrap();
        let max2 = interval!("[0.1283745535258991366930307782339]").unwrap();
        assert_eq!(SINC_ARGMIN_RD, argmin.inf());
        assert_eq!(SINC_MIN_RD, min.inf());
        assert_eq!(SINC_ARGMAX2_RD, argmax2.inf());
        assert_eq!(SINC_MAX2_RU, max2.sup());
    }

    #[test]
    fn sinc_enclosure() {
        const INF: f64 = f64::INFINITY;
        // (x, the range of sinc over x, the maximum allowed overestimation)
        let cases = [
            (i(0.0), "[1]", 0.0),
            (iv(-0.0, 0.0), "[1]", 0.0),
            (i(5e-324), "[1]", 1.2e-16),
            (iv(0.0, 1.0), "[0.8414709848078965066525023, 1]", 1e-15),
            (iv(-2.0, 1.0), "[0.4546487134128408476980099, 1]", 1e-15),
            (iv(-1e-3, 2e-3), "[0.9999993333334666666539405, 1]", 1e-15),
            (iv(0.0, 4.0), "[-0.1892006238269820628431598, 1]", 1e-15),
            (iv(-5.0, 3.0), "[-0.2172336282112216574082793, 1]", 1e-15),
            (
                iv(1e-3, 2e-3),
                "[0.9999993333334666666539405, 0.9999998333333416666664613]",
                1e-15,
            ),
            (
                iv(1e-8, 1e-7),
                "[0.9999999999999983333333333, 0.9999999999999999833333333]",
                1e-15,
            ),
            (
                iv(1.0, 2.0),
                "[0.4546487134128408476980099, 0.8414709848078965066525023]",
                1e-15,
            ),
            (
                iv(-2.0, -1.0),
                "[0.4546487134128408476980099, 0.8414709848078965066525023]",
                1e-15,
            ),
            (
                iv(2.41, 31.69),
                "[-0.2172336282112216574082793, 0.2772014910441871035470803]",
                1e-15,
            ),
            (
                iv(4.0, 5.0),
                "[-0.2172336282112216574082793, -0.1892006238269820628431598]",
                1e-15,
            ),
            (
                iv(4.49, 4.5),
                "[-0.2172336282112216574082793, -0.2172289150366882345309189]",
                1e-15,
            ),
            (
                iv(5.0, 6.0),
                "[-0.1917848549326276937786309, -0.04656924969982097880192591]",
                1e-8,
            ),
            (
                iv(7.725, 7.7253),
                "[0.1283745494549352819326623, 0.1283745535258991366930308]",
                1e-12,
            ),
            (
                iv(10.0, 20.0),
                "[-0.09132520282305767214484313, 0.07091345945046215261004402]",
                0.03,
            ),
            (
                iv(100.0, 100.001),
                "[-0.005063656411097587936565576, -0.005054980142182451318280173]",
                1e-10,
            ),
            (
                iv(1.0, INF),
                "[-0.2172336282112216574082793, 0.8414709848078965066525023]",
                1e-15,
            ),
            (
                iv(1e-8, INF),
                "[-0.2172336282112216574082793, 0.9999999999999999833333333]",
                1e-15,
            ),
            (
                iv(5.0, INF),
                "[-0.1917848549326276937786309, 0.1283745535258991366930308]",
                0.03,
            ),
            (iv(-INF, INF), "[-0.2172336282112216574082793, 1]", 1e-15),
        ];
        for (x, y_exp, tol) in cases {
            let ys = TupperIntervalSet::from(DecInterval::new(x)).sinc();
            assert!(ys.decoration() >= Decoration::Dac);
            let y = ys
                .iter()
                .map(|y| y.x)
                .fold(Interval::EMPTY, Interval::convex_hull);
            let y_exp = interval!(y_exp).unwrap();
            assert!(y_exp.subset(y), "{x:?}: {y:?} ⊉ {y_exp:?}");
            assert!(
                y.inf() >= y_exp.inf() - tol && y.sup() <= y_exp.sup() + tol,
                "{x:?}: {y:?} is too loose"
            );
        }
    }
}
