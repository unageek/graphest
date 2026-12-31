use crate::{
    arb_interval_set_ops::{
        cached, clamp_decreasing, clamp_increasing, eval_until, eval_until_accurate, is_accurate,
        monotone_over, odd_from_nonneg, Cache, ARB_PREC, MAX_TO_INF, M_ONE_TO_ONE, N_INF_TO_MIN,
        ONE, ONE_HALF, ZERO, ZERO_TO_INF,
    },
    ast::BinaryComplexOp,
    interval_set::TupperIntervalSet,
    interval_set_ops::{self, i},
};
use inari::{const_interval, interval, Interval};
use itertools::Itertools;
use std::{cell::RefCell, ptr::null_mut, rc::Rc};

// [C(-1), C(1)], rounded outward.
const FRESNEL_C_RANGE: Interval = const_interval!(-0.7798934003768229, 0.7798934003768229);

// [S(-√2), S(√2)], rounded outward.
const FRESNEL_S_RANGE: Interval = const_interval!(-0.7139722140219397, 0.7139722140219397);

// Above this, C and S are evaluated with their asymptotic expansions.
const FRESNEL_ASYMPTOTIC_ABOVE: f64 = 4096.0;

impl TupperIntervalSet {
    impl_arb_op!(erf(x), erf(x));
    impl_arb_op!(erfc(x), erfc(x));
    impl_arb_op!(erfi(x), erfi(x));
    impl_arb_op!(fresnel_c(x), fresnel_c(x));
    impl_arb_op!(fresnel_s(x), fresnel_s(x));

    impl_arb_op!(
        inverse_erf(x),
        {
            // erf⁻¹ is increasing on (-1, 1), and tends to ∓∞ as x → ∓1.
            monotone_over(x.intersection(M_ONE_TO_ONE), true, |t| {
                if t == -1.0 {
                    N_INF_TO_MIN
                } else if t == 1.0 {
                    MAX_TO_INF
                } else {
                    arb_erfinv(i(t))
                }
            })
        },
        gt!(x, -1.0) & lt!(x, 1.0)
    );

    impl_arb_op!(
        inverse_erfc(x),
        {
            // erfc⁻¹ is decreasing on (0, 2), and tends to ±∞ as x → 0, 2.
            monotone_over(x.intersection(const_interval!(0.0, 2.0)), false, |t| {
                if t == 0.0 {
                    MAX_TO_INF
                } else if t == 2.0 {
                    N_INF_TO_MIN
                } else {
                    arb_erfcinv(i(t))
                }
            })
        },
        gt!(x, 0.0) & lt!(x, 2.0)
    );
}

arb_fn!(arb_erf(x), arb_hypgeom_erf(x, x, ARB_PREC), M_ONE_TO_ONE);

arb_fn!(
    arb_erfc(x),
    arb_hypgeom_erfc(x, x, ARB_PREC),
    const_interval!(0.0, 2.0)
);

arb_fn!(
    arb_erfi(x),
    arb_hypgeom_erfi(x, x, ARB_PREC),
    Interval::ENTIRE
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
    Interval::ENTIRE
);

arb_fn!(
    arb_erfcinv(x),
    arb_hypgeom_erfcinv(x, x, ARB_PREC),
    Interval::ENTIRE
);

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is erf, erfc, C or S,
/// evaluated with Arb at the precision `prec`.
fn acb_erf_fresnel(
    f: BinaryComplexOp,
    x: Interval,
    y: Interval,
    prec: graphest_flint_sys::slong,
) -> (Interval, Interval) {
    use crate::arb::{Acb, Arb};
    use graphest_flint_sys::{acb_hypgeom_erf, acb_hypgeom_erfc, acb_hypgeom_fresnel};
    use BinaryComplexOp::*;
    let z = Acb::from_parts(Arb::from_interval(x), Arb::from_interval(y));
    let mut w = Acb::new();
    let z = z.as_ptr();
    let w_ptr = w.as_mut_ptr();
    unsafe {
        match f {
            Erf => acb_hypgeom_erf(w_ptr, z, prec),
            Erfc => acb_hypgeom_erfc(w_ptr, z, prec),
            FresnelC => acb_hypgeom_fresnel(null_mut(), w_ptr, z, 1, prec),
            FresnelS => acb_hypgeom_fresnel(w_ptr, null_mut(), z, 1, prec),
            _ => panic!(),
        }
    }
    (w.real().to_interval(), w.imag().to_interval())
}

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is erf, erfc, C or S.
pub(crate) fn complex_erf_fresnel(
    f: BinaryComplexOp,
    x: Interval,
    y: Interval,
) -> (Interval, Interval) {
    use BinaryComplexOp::*;
    thread_local! {
        static CACHE: Cache<(BinaryComplexOp, Interval, Interval), (Interval, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    // Returns `t` ∩ [0, +∞) if `neg` is `false` and -`t` ∩ [0, +∞) otherwise. Returns EMPTY
    // instead of {0}, which is contained in the result for the other value of `neg`.
    let half = |t: Interval, neg: bool| {
        let t = if neg { -t } else { t };
        if t.sup() > 0.0 {
            t.intersection(ZERO_TO_INF)
        } else {
            Interval::EMPTY
        }
    };
    cached(&CACHE, (f, x, y), || {
        if let Some(w) = erf_fresnel_on_axes(f, x, y) {
            return w;
        }
        let mut re = Interval::EMPTY;
        let mut im = Interval::EMPTY;
        for (neg_x, neg_y) in [false, true].into_iter().cartesian_product([false, true]) {
            let x = half(x, neg_x);
            let y = half(y, neg_y);
            if x.is_empty() || y.is_empty() {
                continue;
            }
            let (mut u, mut v) = erf_fresnel_quadrant(f, x, y);
            // f(-conj(z)) = -conj(f(z)) for erf, C and S, and erfc(-conj(z)) = 2 - conj(erfc(z)).
            if neg_x {
                u = if f == Erfc {
                    const_interval!(2.0, 2.0) - u
                } else {
                    -u
                };
            }
            // f(conj(z)) = conj(f(z)).
            if neg_y {
                v = -v;
            }
            re = re.convex_hull(u);
            im = im.convex_hull(v);
        }
        (re, im)
    })
}

fn erf(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    // erf is increasing, and erf(0) = 0.
    let y = if erf_ball_is_tight(x) {
        arb_erf(x)
    } else {
        monotone_over(x, true, |t| {
            if t == f64::NEG_INFINITY {
                const_interval!(-1.0, -1.0)
            } else if t == f64::INFINITY {
                ONE
            } else {
                arb_erf(i(t))
            }
        })
    };
    clamp_increasing(a, b, y, 0.0, 0.0)
}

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
    if !x.is_singleton() {
        return if c {
            arb_fresnel_c(x)
        } else {
            arb_fresnel_s(x)
        };
    }
    if x.inf() >= FRESNEL_ASYMPTOTIC_ABOVE {
        return fresnel_asymptotic(x.inf(), c);
    }
    // Arb loses precision near x = 0 for S and as x grows for both, e.g., it gives only 2 bits
    // of S(10^-10) and 30 bits of C(10^7) at 64-bit precision. So we retry with higher precision.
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

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is erf, erfc, C or S.
/// x and y must be nonnegative and finite.
fn erf_fresnel_at(f: BinaryComplexOp, x: f64, y: f64) -> (Interval, Interval) {
    use BinaryComplexOp::*;
    let is_accurate = |&(u, v): &(Interval, Interval)| is_accurate(u) && is_accurate(v);
    thread_local! {
        static CACHE: Cache<(BinaryComplexOp, f64, f64), (Interval, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (f, x, y), || {
        if let Some(w) = erf_fresnel_on_axes(f, i(x), i(y)) {
            return w;
        }
        if f == Erf && x >= 1.0 {
            // For large x, |v| is much smaller than |erf(z)|, and evaluating v directly to full
            // accuracy takes much higher precision. Near the zeros of erf, 1 - erfc(z) is less
            // accurate, but its error is smaller than the change of erf(z) per ulp of x or y.
            let (u, v) = erf_fresnel_at(Erfc, x, y);
            return (ONE - u, -v);
        }
        // For larger x + y, the remainder of the expansion is not negligible for C and S.
        if x + y <= 10.0 {
            let w = erf_fresnel_taylor(f, x, y);
            if is_accurate(&w) {
                return w;
            }
        }
        eval_until(
            ARB_PREC,
            16 * ARB_PREC,
            |prec| acb_erf_fresnel(f, i(x), i(y), prec),
            is_accurate,
        )
    })
}

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is erf, erfc, C or S.
/// x and y must be nonnegative, and at least one of them must be positive.
///
/// The enclosure is tight only for large |z|. It is centered at the limit of f(z) as z → ∞
/// along the real axis, or along the imaginary axis if f is C or S and x < y.
fn erf_fresnel_far(f: BinaryComplexOp, x: Interval, y: Interval) -> (Interval, Interval) {
    use BinaryComplexOp::*;
    let abs_z = interval_set_ops::hypot(x, y);
    if matches!(f, Erf | Erfc) {
        // For Re(z) ≥ 0, |erfc(z)| ≤ |exp(-z^2) / z|, since |z exp(z^2) erfc(z)| tends to 1/√π < 1
        // as z → ∞ and is less than 1 on the imaginary axis (the maximum modulus principle).
        let r = ((y.sqr() - x.sqr()).exp() / abs_z).sup();
        let e = interval!(-r, r).unwrap();
        return (if f == Erf { ONE + e } else { e }, e);
    }
    // If x ≥ y, the bound follows from that of erfc and
    // C(z) ± i S(z) = (1 ± i)/2 (1 - erfc(√π/2 (1 ∓ i) z)) (DLMF 7.5.7–8).
    // The other case is reduced to it by C(i z) = i C(z) and S(i z) = -i S(z) (DLMF 7.4.6).
    let r = ((Interval::PI * x * y).cosh() / (Interval::PI.sqrt() * abs_z)).sup();
    let e = interval!(-r, r).unwrap();
    let mut re = Interval::EMPTY;
    let mut im = Interval::EMPTY;
    if x.sup() >= y.inf() {
        re = re.convex_hull(ONE_HALF);
        im = im.convex_hull(ZERO);
    }
    if x.inf() < y.sup() {
        re = re.convex_hull(ZERO);
        im = im.convex_hull(if f == FresnelC { ONE_HALF } else { -ONE_HALF });
    }
    (re + e, im + e)
}

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is erf, erfc, C or S,
/// or [`None`] if neither `x` nor `y` is {0}.
fn erf_fresnel_on_axes(
    f: BinaryComplexOp,
    x: Interval,
    y: Interval,
) -> Option<(Interval, Interval)> {
    use BinaryComplexOp::*;
    if y == ZERO {
        let u = match f {
            Erf => erf(x),
            Erfc => erfc(x),
            FresnelC => fresnel_c(x),
            FresnelS => fresnel_s(x),
            _ => panic!(),
        };
        Some((u, ZERO))
    } else if x == ZERO {
        // erf(i y) = i erfi(y), C(i y) = i C(y), and S(i y) = -i S(y).
        Some(match f {
            Erf => (ZERO, erfi(y)),
            Erfc => (ONE, -erfi(y)),
            FresnelC => (ZERO, fresnel_c(y)),
            FresnelS => (ZERO, -fresnel_s(y)),
            _ => panic!(),
        })
    } else {
        None
    }
}

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is erf, erfc, C or S.
/// x and y must be nonnegative.
///
/// Both u and v are harmonic, so they attain the extrema on the edges of `x` × `y`.
/// Since ∂u/∂x = ∂v/∂y = Re(f') and ∂v/∂x = -∂u/∂y = Im(f'), the critical points of u are
/// the zeros of Re(f') on the edges parallel to the x-axis and those of Im(f') on the other edges.
/// For v, it is the other way round. The derivatives are
///
/// - erf'(z) = -erfc'(z) = 2/√π exp(y^2 - x^2) (cos(π p) - i sin(π p)) with p = (2/π) x y,
/// - C'(z) = cosh(π x y) cos(π p) - i sinh(π x y) sin(π p) with p = (x^2 - y^2)/2,
/// - S'(z) = cosh(π x y) sin(π p) + i sinh(π x y) cos(π p) with p = (x^2 - y^2)/2.
///
/// On an edge, each of u and v attains the extrema at the endpoints, at its first two critical
/// points or at its last two. This is because the differences between the values at consecutive
/// critical points alternate in sign, and their magnitudes are increasing, decreasing, or
/// decreasing and then increasing, which is shown as follows. Let t be the one of x and y that
/// varies on the edge, c the other one, and w the coefficient of cos(π p) or sin(π p) divided by
/// |dp/dt|. Each difference is ±∫ w |cos(π p)| dp or ±∫ w |sin(π p)| dp over an interval of p
/// of length 1. As a function of t, w is increasing, decreasing, or decreasing and then increasing,
/// since it is proportional to exp(t^2) or exp(-t^2) for erf and erfc, and to cosh(π c t)/t or
/// sinh(π c t)/t for C and S. Therefore, the magnitudes of the differences vary in the same way.
fn erf_fresnel_quadrant(f: BinaryComplexOp, x: Interval, y: Interval) -> (Interval, Interval) {
    use BinaryComplexOp::*;
    // The critical points are located with errors in p much smaller than 1 for x, y ≤ R_MAX.
    const R_MAX: f64 = (1u64 << 20) as f64;
    const R_MAX_TO_INF: Interval = const_interval!(R_MAX, f64::INFINITY);
    const TWO: Interval = const_interval!(2.0, 2.0);
    const ZERO_TO_R_MAX: Interval = const_interval!(0.0, R_MAX);

    let is_erf = matches!(f, Erf | Erfc);
    let mut re = Interval::EMPTY;
    let mut im = Interval::EMPTY;
    let mut add = |(u, v): (Interval, Interval)| {
        re = re.convex_hull(u);
        im = im.convex_hull(v);
    };

    if x.sup() > R_MAX {
        add(erf_fresnel_far(f, x.intersection(R_MAX_TO_INF), y));
    }
    let x = x.intersection(ZERO_TO_R_MAX);
    if x.is_empty() {
        return (re, im);
    }
    if y.sup() > R_MAX {
        add(erf_fresnel_far(f, x, y.intersection(R_MAX_TO_INF)));
    }
    let y = y.intersection(ZERO_TO_R_MAX);
    if y.is_empty() {
        return (re, im);
    }

    let ends = |t: Interval| [t.inf(), t.sup()].into_iter().dedup();
    for (x, y) in ends(x).cartesian_product(ends(y)) {
        add(erf_fresnel_at(f, x, y));
    }

    let mut add_critical_values = |t: Interval, c: f64, t_is_x: bool| {
        if t.is_singleton() {
            return;
        }
        let c = i(c);
        // p or -p, whichever is increasing in t.
        let q = if is_erf {
            TWO * c * t / Interval::PI
        } else {
            (t.sqr() - c.sqr()) / TWO
        };
        let inverse = |q: Interval| {
            if is_erf {
                Interval::PI * q / (TWO * c)
            } else {
                (c.sqr() + TWO * q).sqrt()
            }
        };
        // For k ∈ ℤ, k + `delta` are the zeros of sin(π q) if `delta` is 0 and those of cos(π q)
        // if it is 1/2.
        for delta in [0.0, 0.5] {
            let is_zero_of_re = (delta == 0.5) != (f == FresnelS);
            if !is_zero_of_re && c == ZERO {
                // Im(f') = 0 on the axes.
                continue;
            }
            let k1 = (q.inf() - delta).ceil() as i64;
            let k2 = (q.sup() - delta).floor() as i64;
            let points = (k1..=k2)
                .map(|k| inverse(i(k as f64) + i(delta)).intersection(t))
                .filter(|s| !s.is_empty());
            // The first and the last of `points` may belong to critical points just outside `t`.
            for s in points.clone().take(3).chain(points.rev().take(3)) {
                let (x, y) = if t_is_x { (s, c) } else { (c, s) };
                let e = (i(s.rad()) * erf_fresnel_slope(f, x, y)).sup();
                let (u, v) = if e < f64::INFINITY {
                    let e = interval!(-e, e).unwrap();
                    let (u, v) = erf_fresnel_at(f, x.mid(), y.mid());
                    (u + e, v + e)
                } else {
                    // Adding [-∞, +∞] would lose the signs of the values.
                    acb_erf_fresnel(f, x, y, ARB_PREC)
                };
                add(if is_zero_of_re == t_is_x {
                    (u, Interval::EMPTY)
                } else {
                    (Interval::EMPTY, v)
                });
            }
        }
    };
    for y in ends(y) {
        add_critical_values(x, y, true);
    }
    for x in ends(x) {
        add_critical_values(y, x, false);
    }
    (re, im)
}

/// Returns an enclosure of g(x, y) ≥ |f'(x + i y)|, where f is erf, erfc, C or S.
/// g(x, y) is |f'(x + i y)| for erf and erfc, and cosh(π x y) for C and S.
fn erf_fresnel_slope(f: BinaryComplexOp, x: Interval, y: Interval) -> Interval {
    use BinaryComplexOp::*;
    if matches!(f, Erf | Erfc) {
        const_interval!(2.0, 2.0) / Interval::PI.sqrt() * (y.sqr() - x.sqr()).exp()
    } else {
        (Interval::PI * x * y).cosh()
    }
}

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is erf, erfc, C or S,
/// computed with the Taylor expansion of f at a nearby point, which is cached.
/// x and y must be nonnegative and finite.
///
/// This is several times faster than evaluating f(x + i y) directly if the expansion
/// is reused, but the result can be inaccurate for large |x + i y| or small |f(x + i y)|.
fn erf_fresnel_taylor(f: BinaryComplexOp, x: f64, y: f64) -> (Interval, Interval) {
    use crate::arb::{Acb, AcbPoly, Arb};
    use graphest_flint_sys::{
        acb_hypgeom_erf_series, acb_hypgeom_erfc_series, acb_hypgeom_fresnel_series,
        acb_poly_evaluate, acb_poly_set_coeff_acb, acb_poly_set_coeff_si,
    };
    use BinaryComplexOp::*;
    // The coordinates of the centers of the expansions are multiples of H.
    const H: f64 = 0.125;
    // The number of terms of the expansions.
    const N: i32 = 32;
    thread_local! {
        static CACHE: Cache<(BinaryComplexOp, f64, f64), Rc<(AcbPoly, Interval)>> =
            const { RefCell::new(Vec::new()) };
    }
    let point =
        |x: f64, y: f64| Acb::from_parts(Arb::from_interval(i(x)), Arb::from_interval(i(y)));

    let c_x = (x / H).round() * H;
    let c_y = (y / H).round() * H;
    let expansion = cached(&CACHE, (f, c_x, c_y), || {
        let c = point(c_x, c_y);
        let mut z = AcbPoly::new();
        let mut p = AcbPoly::new();
        unsafe {
            // z = c + t.
            acb_poly_set_coeff_acb(z.as_mut_ptr(), 0, c.as_ptr());
            acb_poly_set_coeff_si(z.as_mut_ptr(), 1, 1);
            let z = z.as_ptr();
            let p = p.as_mut_ptr();
            let n = N.into();
            match f {
                Erf => acb_hypgeom_erf_series(p, z, n, ARB_PREC),
                Erfc => acb_hypgeom_erfc_series(p, z, n, ARB_PREC),
                FresnelC => acb_hypgeom_fresnel_series(null_mut(), p, z, 1, n, ARB_PREC),
                FresnelS => acb_hypgeom_fresnel_series(p, null_mut(), z, 1, n, ARB_PREC),
                _ => panic!(),
            }
        }
        // |x + i y - c| ≤ r, since each part is at most H/2 in magnitude.
        let r = i(H) / const_interval!(2.0, 2.0).sqrt();
        // Let aₖ be the kth coefficient, and let m ≥ |f'(z)| for |z - c| ≤ 1. Since k aₖ is
        // the (k - 1)th coefficient of the expansion of f', |k aₖ| ≤ m by Cauchy's inequality,
        // thus |∑_{k ≥ N} aₖ t^k| ≤ m r^N / (N (1 - r)) for |t| ≤ r < 1.

        let m = erf_fresnel_slope(f, i(c_x) + M_ONE_TO_ONE, i(c_y) + M_ONE_TO_ONE);
        let e = (m * r.powi(N) / (i(N.into()) * (ONE - r))).sup();
        Rc::new((p, interval!(-e, e).unwrap()))
    });
    let (p, e) = &*expansion;
    // The subtractions are exact.
    let t = point(x - c_x, y - c_y);
    let mut w = Acb::new();
    unsafe {
        acb_poly_evaluate(w.as_mut_ptr(), p.as_ptr(), t.as_ptr(), ARB_PREC);
    }
    (w.real().to_interval() + *e, w.imag().to_interval() + *e)
}

fn erfc(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    // erfc is decreasing, and erfc(0) = 1.
    let y = if erf_ball_is_tight(x) {
        arb_erfc(x)
    } else {
        monotone_over(x, false, |t| {
            if t == f64::NEG_INFINITY {
                const_interval!(2.0, 2.0)
            } else if t == f64::INFINITY {
                ZERO
            } else {
                arb_erfc(i(t))
            }
        })
    };
    clamp_decreasing(a, b, y, 0.0, 1.0)
}

fn erfi(x: Interval) -> Interval {
    // erfi(x) > f64::MAX ⟺ x > 26.714033109640936…
    const OVERFLOW_X: f64 = 27.0;
    let a = x.inf();
    let b = x.sup();
    // erfi is increasing, and erfi(0) = 0.
    let y = if a > -OVERFLOW_X && b < OVERFLOW_X && erf_ball_is_tight(x) {
        arb_erfi(x)
    } else {
        monotone_over(x, true, |t| {
            if t <= -OVERFLOW_X {
                N_INF_TO_MIN
            } else if t >= OVERFLOW_X {
                MAX_TO_INF
            } else {
                arb_erfi(i(t))
            }
        })
    };
    clamp_increasing(a, b, y, 0.0, 0.0)
}

/// Returns an enclosure of C(`x`) if `c` is `true` and S(`x`) otherwise,
/// where `x` ≥ [`FRESNEL_ASYMPTOTIC_ABOVE`].
///
/// For x > 0, C(x) = 1/2 + f(x) sin(π x^2/2) - g(x) cos(π x^2/2) and
/// S(x) = 1/2 - f(x) cos(π x^2/2) - g(x) sin(π x^2/2), where the auxiliary functions satisfy
/// f(x) ∈ [t - 3π^2 t^5, t] and g(x) ∈ [π t^3 - 15π^3 t^7, π t^3] with t = 1/(π x)
/// (DLMF 7.5.3–4, 7.12.2–3, §7.12(ii)). For such x, the bounds are accurate to a fraction of an ulp,
/// whereas Arb's enclosure can get stuck at the envelope, e.g., at x = 10^10.
fn fresnel_asymptotic(x: f64, c: bool) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::{arb_mul_2exp_si, arb_sin_cos_pi, arb_sqr};
    // sin(π x^2/2) and cos(π x^2/2) are computed from x^2/2, which is exact at 128-bit precision.
    let mut t = Arb::from_interval(i(x));
    let mut sin = Arb::new();
    let mut cos = Arb::new();
    unsafe {
        arb_sqr(t.as_mut_ptr(), t.as_ptr(), 2 * ARB_PREC);
        arb_mul_2exp_si(t.as_mut_ptr(), t.as_ptr(), -1);
        arb_sin_cos_pi(sin.as_mut_ptr(), cos.as_mut_ptr(), t.as_ptr(), ARB_PREC);
    }
    let (sin, cos) = (sin.to_interval(), cos.to_interval());
    let pi = Interval::PI;
    let t = (pi * i(x)).recip();
    let f = interval!(
        (t - const_interval!(3.0, 3.0) * pi.sqr() * t.powi(5)).inf(),
        t.sup()
    )
    .unwrap();
    let g = interval!(
        (pi * t.powi(3) - const_interval!(15.0, 15.0) * pi.powi(3) * t.powi(7)).inf(),
        (pi * t.powi(3)).sup()
    )
    .unwrap();
    if c {
        ONE_HALF + f * sin - g * cos
    } else {
        ONE_HALF - f * cos - g * sin
    }
}

fn fresnel_c(x: Interval) -> Interval {
    odd_from_nonneg(x, |x| fresnel_nonneg(x, arb_fresnel_c_accurate, 1))
}

/// Returns an enclosure of C or S over `x` ⊆ [0, +∞], given by `arb_f`.
///
/// Both are odd. On [0, ∞), their critical points are √m, where m ≥ `m0` and m ≡ `m0` (mod 2).
/// They are local maxima 1/2 + f(√m) if m ≡ `m0` (mod 4) and local minima 1/2 - f(√m) otherwise,
/// where f is the auxiliary function, which is decreasing (DLMF 7.5.3–4, 7.7.10).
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

fn fresnel_s(x: Interval) -> Interval {
    odd_from_nonneg(x, |x| fresnel_nonneg(x, arb_fresnel_s_accurate, 2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::{assert_tight, eval, iv};
    use inari::{DecInterval, Decoration};

    #[test]
    fn complex_erf_fresnel_bounds() {
        use BinaryComplexOp::*;
        const INF: f64 = f64::INFINITY;
        const MAX: f64 = f64::MAX;

        let test = |f: BinaryComplexOp, x: Interval, y: Interval, re: Interval, im: Interval| {
            let (u, v) = complex_erf_fresnel(f, x, y);
            for (z, expected) in [(u, re), (v, im)] {
                let e = 1e-14 * expected.mag();
                assert!(expected.subset(z), "{expected:e} ⊈ {z:e}");
                assert!(z.subset(expected + iv(-e, e)), "{z:e} ⊈ {expected:e}");
            }
        };

        // The last two critical points on the edges give the extrema.
        test(
            Erf,
            iv(-2.0, 1.0),
            iv(1.0, 2.0),
            iv(-14.965948811190678, 14.965948811190678),
            iv(-7.3134950277197275, 18.564802414575553),
        );
        test(
            Erf,
            iv(1.0, 1.125),
            iv(1.0, 2.75),
            iv(-130.8437970666881, 1.8680322277854302),
            iv(-9.943594051628157, 92.23548906592781),
        );
        test(
            Erfc,
            iv(-1.0, 2.0),
            iv(-1.5, 2.0),
            iv(-13.965948811190678, 15.965948811190678),
            iv(-18.564802414575553, 7.3134950277197275),
        );
        test(
            FresnelC,
            iv(-1.0, 2.5),
            iv(0.5, 1.5),
            iv(-2513.591237469372, 3666.6960764131813),
            iv(-893.8595864064116, 6417.236429006955),
        );
        test(
            FresnelS,
            iv(0.5, 3.0),
            iv(-0.25, 1.0),
            iv(-607.2509993296062, 222.9468283740772),
            iv(-373.0387565474226, 183.87367604310484),
        );

        // The first two critical points on the edges give some of the extrema.
        test(
            Erfc,
            iv(0.25, 8.0),
            iv(1.5, 2.5),
            iv(-113.76138296817716, 43.14159612484628),
            iv(-52.693851457623744, 78.30755381677342),
        );
        test(
            FresnelC,
            iv(0.875, 4.0),
            iv(-0.0625, 0.03125),
            iv(0.3103220337554592, 0.7860551276037376),
            iv(-0.06912634946386945, 0.06827703186525114),
        );
        test(
            FresnelS,
            iv(0.0625, 0.125),
            iv(1.0, 4.0),
            iv(-0.1711958373073577, 0.1791214742067559),
            iv(-0.7496584006976657, -0.2916943804254704),
        );

        // The parts that are much smaller than |f(z)| or |z| are also accurate.
        test(
            Erf,
            i(5.0),
            ONE,
            i(1.0000000000029599),
            i(-2.846018382085594e-12),
        );
        test(
            Erf,
            i(9.313225746154785e-10),
            i(3.0),
            i(8.515409280641514e-06),
            i(1629.9946226015657),
        );
        test(
            FresnelS,
            i(5.820766091346741e-11),
            i(5.820766091346741e-11),
            i(-2.0652330204554376e-31),
            i(2.0652330204554376e-31),
        );

        for (f, x, y, re, im) in [
            (Erf, iv(10.0, INF), iv(0.0, 1.0), ONE, ZERO),
            (Erfc, iv(-INF, -MAX), i(1e100), i(2.0), ZERO),
            (FresnelC, i(1e100), i(1e-100), ONE_HALF, ZERO),
            (FresnelS, i(1e-100), i(1e100), ZERO, -ONE_HALF),
        ] {
            let (u, v) = complex_erf_fresnel(f, x, y);
            assert!((u - re).mag() < 1e-15 && (v - im).mag() < 1e-15);
        }
        for f in [Erf, Erfc, FresnelC, FresnelS] {
            for (x, y) in [
                (iv(1.0, 2.0), iv(1.0, INF)),
                (iv(1.0, INF), iv(1.0, INF)),
                (ONE, i(4194304.0)),
            ] {
                test(f, x, y, Interval::ENTIRE, Interval::ENTIRE);
            }
        }

        // √401 + 20 i is a critical point of u, and u overflows on the whole edge.
        assert_eq!(
            complex_erf_fresnel(FresnelC, iv(20.02, 20.03), i(20.0)).0,
            MAX_TO_INF
        );

        // The maximum of v is at the second last critical point on an edge that ends 5.5e-11 before
        // another critical point.
        let (_, v) = complex_erf_fresnel(
            FresnelC,
            iv(524288.0, 1000000.000008),
            i(9.5367431640625e-7),
        );
        assert!(v.contains(3.176175033e-6), "{v:e}");

        // The enclosure of the critical point of v near √7 is much wider than `y`.
        let (_, v) = complex_erf_fresnel(FresnelC, i(7.0_f64.sqrt()), iv(0.0, 1e-10));
        assert!(v.mag() < 1e-9, "{v:e}");

        for (f, re, im) in [
            (Erf, ZERO, i(1.6504257587975429)),
            (Erfc, ONE, i(-1.6504257587975429)),
            (FresnelC, ZERO, i(0.7798934003768228)),
            (FresnelS, ZERO, i(-0.4382591473903548)),
        ] {
            test(f, ZERO, ONE, re, im);
            for t in [iv(-2.0, 3.0), iv(1.0, INF)] {
                assert_eq!(complex_erf_fresnel(f, ZERO, t).0, re);
                assert_eq!(complex_erf_fresnel(f, t, ZERO).1, ZERO);
            }
        }
    }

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
    fn erf_fresnel_taylor_at_corners() {
        use BinaryComplexOp::*;
        // The points are as far as possible from the centers of the expansions.
        // (f, x, y, Re(f(x + i y)), Im(f(x + i y))), where the values are rounded down.
        for (f, x, y, u, v) in [
            (Erf, 0.8125, 2.6875, -115.14992619192674, -95.20698475260814),
            (
                Erfc,
                3.3125,
                3.4375,
                -0.0017795879781706669,
                0.2746772407902528,
            ),
            (
                FresnelC,
                4.9375,
                4.8125,
                2.6847825380907887e30,
                -5.490700163252374e30,
            ),
            (
                FresnelS,
                1.6875,
                3.5625,
                1188322.105125929,
                -6426867.481587148,
            ),
        ] {
            let (re, im) = erf_fresnel_taylor(f, x, y);
            assert_tight(re, u, u.next_up());
            assert_tight(im, v, v.next_up());
        }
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
        assert!(arb_erfi(const_interval!(26.7, 26.7)).sup() < max);
        assert_eq!(arb_erfi(const_interval!(27.0, 27.0)).inf(), max);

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
            // Arb's enclosures get stuck at the envelope.
            (c, (1e10, 1e10), (0.49999999999999994, 0.5), ulp),
            (
                s,
                (1e10, 1e10),
                (0.49999999996816896, 0.499999999968169),
                ulp,
            ),
            // Just above `FRESNEL_ASYMPTOTIC_ABOVE`.
            (
                c,
                (5000.5, 5000.5),
                (0.5000243599472166, 0.5000243599472167),
                ulp,
            ),
            (
                s,
                (5000.5, 5000.5),
                (0.4999411898829333, 0.49994118988293335),
                ulp,
            ),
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
