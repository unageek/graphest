use crate::{
    arb_interval_set_ops::{
        cached, clamp_increasing,
        exp_log::arb_exp,
        hyperbolic::arb_tanh,
        monotone_over, odd_from_nonneg,
        trig::{arb_sin_cos, atan2},
        unimodal_over, Cache, ARB_PREC, MAX_TO_INF, N_INF_TO_MIN, N_INF_TO_ZERO, ONE, ONE_HALF,
        ZERO, ZERO_TO_INF,
    },
    ast::BinaryComplexOp,
    interval_set::TupperIntervalSet,
    interval_set_ops::i,
};
use inari::{const_interval, interval, Interval};
use itertools::Itertools;
use std::{cell::RefCell, f64::consts::PI, iter::once};

// [-∞, Ci(π/2)], rounded outward.
pub(super) const CI_RANGE: Interval = const_interval!(f64::NEG_INFINITY, 0.47200065143956865);

// [Si(-π), Si(π)], rounded outward.
pub(super) const SI_RANGE: Interval = const_interval!(-1.8519370519824663, 1.8519370519824663);

impl TupperIntervalSet {
    impl_arb_op!(chi(x), chi(x), gt!(x, 0.0));

    impl_arb_op!(ci(x), ci(x), gt!(x, 0.0));

    impl_arb_op!(
        ei(x),
        {
            // The solution of Ei(x) = f64::MAX, rounded up.
            const OVERFLOW_X_RU: f64 = 716.3554905424518;
            // Ei is decreasing on (-∞, 0) and increasing on (0, +∞), and tends to 0 as x → -∞,
            // to -∞ as x → 0, and to +∞ as x → +∞.
            let at = |t: f64| {
                if t == f64::NEG_INFINITY {
                    ZERO
                } else if t == 0.0 {
                    N_INF_TO_MIN
                } else if t >= OVERFLOW_X_RU {
                    MAX_TO_INF
                } else if t < 0.0 {
                    // Ei(x) < 0 for x < 0, whereas Arb's upper bound can be positive for x ≲ -10^40.
                    arb_ei(i(t)).intersection(N_INF_TO_ZERO)
                } else {
                    arb_ei(i(t))
                }
            };
            unimodal_over(x, 0.0, false, at)
        },
        ne!(x, 0.0)
    );

    impl_arb_op!(
        li(x),
        {
            let x = x.intersection(ZERO_TO_INF);
            // li is decreasing on [0, 1) and increasing on (1, +∞),
            // and tends to -∞ as x → 1 and to +∞ as x → +∞.
            let at = |t: f64| {
                if t == 1.0 {
                    N_INF_TO_MIN
                } else if t == f64::INFINITY {
                    MAX_TO_INF
                } else {
                    arb_li(i(t))
                }
            };
            unimodal_over(x, 1.0, false, at)
        },
        ge!(x, 0.0) & ne!(x, 1.0)
    );

    impl_arb_op!(shi(x), shi(x));

    impl_arb_op!(si(x), odd_from_nonneg(x, si_nonneg));
}

acb_fn_parts!(acb_chi, acb_hypgeom_chi);

acb_fn_parts!(acb_ci, acb_hypgeom_ci);

acb_fn_parts!(acb_ei, acb_hypgeom_ei);

/// Returns an enclosure of u + i v = li(x + i y) as (u, v).
fn acb_li(x: f64, y: f64) -> (Interval, Interval) {
    use crate::arb::{Acb, Arb};
    thread_local! {
        static CACHE: Cache<(f64, f64), (Interval, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (x, y), || {
        let mut z = Acb::from_parts(Arb::from_interval(i(x)), Arb::from_interval(i(y)));
        unsafe {
            graphest_flint_sys::acb_hypgeom_li(z.as_mut_ptr(), z.as_mut_ptr(), 0, ARB_PREC);
        }
        (z.real().to_interval(), z.imag().to_interval())
    })
}

acb_fn_parts!(acb_shi, acb_hypgeom_shi);

arb_fn!(
    arb_chi(x),
    arb_hypgeom_chi(x, x, ARB_PREC),
    Interval::ENTIRE
);

arb_fn!(arb_ci(x), arb_hypgeom_ci(x, x, ARB_PREC), CI_RANGE);

arb_fn!(arb_ei(x), arb_hypgeom_ei(x, x, ARB_PREC), Interval::ENTIRE);

arb_fn!(
    arb_li(x),
    arb_hypgeom_li(x, x, 0, ARB_PREC),
    Interval::ENTIRE
);

arb_fn!(
    arb_shi(x),
    arb_hypgeom_shi(x, x, ARB_PREC),
    Interval::ENTIRE
);

arb_fn!(arb_si(x), arb_hypgeom_si(x, x, ARB_PREC), SI_RANGE);

fn chi(x: Interval) -> Interval {
    // Chi(x) > f64::MAX for x ≥ 718 (Chi(x) = f64::MAX at x ≈ 717.0496).
    const OVERFLOW_X: f64 = 718.0;
    let x = x.intersection(ZERO_TO_INF);
    let a = x.inf();
    let b = x.sup();
    if a < OVERFLOW_X && b - a <= 0.125 * a.min(1.0) {
        // Faster than two point evaluations and nearly as tight.
        arb_chi(x)
    } else {
        // Chi is increasing, and tends to -∞ as x → 0⁺.
        monotone_over(x, true, |t| {
            if t == 0.0 {
                N_INF_TO_MIN
            } else if t >= OVERFLOW_X {
                MAX_TO_INF
            } else {
                arb_chi(i(t))
            }
        })
    }
}

fn ci(x: Interval) -> Interval {
    let x = x.intersection(ZERO_TO_INF);
    let a = x.inf();
    let b = x.sup();
    let y = if let Some(cs) = first_pi_multiples(x, 0.5) {
        let mut inf = f64::INFINITY;
        let mut sup = f64::NEG_INFINITY;
        for y in [a, b]
            .into_iter()
            .filter(|&t| t > 0.0 && t < f64::INFINITY)
            .dedup()
            .map(|t| arb_ci(i(t)))
        {
            inf = inf.min(y.inf());
            sup = sup.max(y.sup());
        }
        if a == 0.0 {
            inf = f64::NEG_INFINITY;
        }
        // Ci has local maxima at (2k + 1/2)π and local minima at (2k + 3/2)π,
        // where |Ci(x)| = f(x) decreases with k [DLMF 6.2.20, 6.7.13].
        for (k, c) in cs {
            let y = eval_at_critical_point(arb_ci, c);
            if k % 2.0 == 0.0 {
                sup = sup.max(y.sup());
            } else {
                inf = inf.min(y.inf());
            }
        }
        interval!(inf, sup).unwrap().intersection(CI_RANGE)
    } else {
        arb_ci(x)
    };
    y.intersection(ci_envelope(x))
}

/// Returns [-r, r], where r is an upper bound of √[Ci(x)^2 + si(x)^2] on `x`
/// and si(x) = Si(x) - π/2.
///
/// Panics if `x.inf() < 0.0`.
fn ci_envelope(x: Interval) -> Interval {
    let a = x.inf();
    assert!(a >= 0.0);
    if a == 0.0 {
        return Interval::ENTIRE;
    }
    // Ci(x)^2 + si(x)^2 = f(x)^2 + g(x)^2 [DLMF 6.2.19, 6.2.20],
    // where 0 < f(x) < 1/x and 0 < g(x) < 1/x^2 [DLMF 6.7.13, 6.7.14].
    let r = i(a).recip();
    let env = (r * (ONE + r.sqr()).sqrt()).sup();
    interval!(-env, env).unwrap()
}

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is Chi, Ci or Shi,
/// or [`None`] if neither `x` nor `y` is {0}. x and y must be nonnegative.
///
/// If f is not Shi, `x` × `y` must not be {0} × {0}.
fn complex_integral_on_axes(
    f: BinaryComplexOp,
    x: Interval,
    y: Interval,
) -> Option<(Interval, Interval)> {
    use BinaryComplexOp::*;
    if y == ZERO {
        let u = match f {
            Chi => chi(x),
            Ci => ci(x),
            Shi => shi(x),
            _ => panic!(),
        };
        Some((u, ZERO))
    } else if x == ZERO {
        // Chi(i y) = Ci(y) + i π/2, Ci(i y) = Chi(y) + i π/2, and Shi(i y) = i Si(y)
        // (DLMF 6.5.3–4).
        Some(match f {
            Chi => (ci(y), Interval::FRAC_PI_2),
            Ci => (chi(y), Interval::FRAC_PI_2),
            Shi => (ZERO, si_nonneg(y)),
            _ => panic!(),
        })
    } else {
        None
    }
}

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is Chi, Ci, Ei, li or Shi,
/// and y ≥ 0. f(x) for real x is the limit of f(x + i y) as y → 0⁺.
///
/// If f is not Shi, `x` × `y` must not be {p} × {0}, where p is the singular point of f.
pub(crate) fn complex_integral_upper_half(
    f: BinaryComplexOp,
    x: Interval,
    y: Interval,
) -> (Interval, Interval) {
    use BinaryComplexOp::*;
    thread_local! {
        static CACHE: Cache<(BinaryComplexOp, Interval, Interval), (Interval, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (f, x, y), || {
        // f(x + i y) for x ≥ 0.
        let eval = |x: Interval| {
            if let Some(w) = complex_integral_on_axes(f, x, y) {
                w
            } else if f == Ci {
                let (re, im) = exp_integral(Ci, y, x);
                (re, -im)
            } else {
                exp_integral(f, x, y)
            }
        };
        match f {
            Ei => exp_integral(f, x, y),
            Li => log_integral(x, y),
            _ => {
                let mut re = Interval::EMPTY;
                let mut im = Interval::EMPTY;
                if x.sup() > 0.0 || x == ZERO {
                    (re, im) = eval(x.intersection(ZERO_TO_INF));
                }
                if x.inf() < 0.0 {
                    let (u, v) = eval(-x.intersection(N_INF_TO_ZERO));
                    // Shi(-conj(z)) = -conj(Shi(z)), and f(-conj(z)) = conj(f(z)) + i π
                    // for Chi and Ci (DLMF 6.4.4, 6.4.5).
                    let (u, v) = if f == Shi {
                        (-u, v)
                    } else {
                        (u, Interval::PI - v)
                    };
                    re = re.convex_hull(u);
                    im = im.convex_hull(v);
                }
                (re, im)
            }
        }
    })
}

/// Returns an enclosure of f(c), where c ∈ `x` and |f'(t)| ≤ |t - c|/t for all t ∈ `x`.
///
/// Panics if `x.inf() <= 0.0`.
fn eval_at_critical_point(f: fn(Interval) -> Interval, x: Interval) -> Interval {
    let a = i(x.inf());
    assert!(a.inf() > 0.0);
    // |f(c) - f(a)| ≤ ∫_a^c (c - t)/t dt ≤ (c - a)^2/(2a).
    let e = ((x - a).sqr() / a * ONE_HALF).sup();
    f(a) + interval!(-e, e).unwrap()
}

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is Chi, Ei or Shi.
/// If f is Ci, u + i v = conj(Ci(y + i x)) = Chi(x + i y) - i π/2 instead, which follows from
/// DLMF 6.5.4. It is not computed from Chi, since v would not be exactly 0 for x = 0.
/// y must be nonnegative, and x must be nonnegative unless f is Ei.
///
/// Both u and v are harmonic, so they attain the extrema on the edges of `x` × `y`.
/// Since ∂u/∂x = ∂v/∂y = Re(f') and ∂v/∂x = -∂u/∂y = Im(f'), their critical points on the edges
/// are the zeros of p and q in [`exp_integral_slopes`].
///
/// On a vertical edge, u attains the extrema at the endpoints or at the first two zeros of q,
/// since the differences between the values of u at consecutive zeros alternate in sign and
/// decrease in magnitude, which is shown as follows. Let b be as in [`exp_integral_slopes`],
/// z = x + i y, s = |b + i y| and θ = y - arg(b + i y). For a fixed x, Im(f'(z)) is proportional
/// to w sin(θ) dθ/dy, where w = s^3 / (|z|^2 (s^2 - b)) is decreasing in y from the first zero on.
/// The same applies to v, p, a and cos(θ) in place of u, q, b and sin(θ).
fn exp_integral(f: BinaryComplexOp, x: Interval, y: Interval) -> (Interval, Interval) {
    use BinaryComplexOp::*;
    // e^x / 4 > `f64::MAX` for x ≥ X_MAX.
    const X_MAX: f64 = 712.0;
    // The odd multiples of π/2 and the multiples of π up to Y_MAX are approximated by `f64`
    // with errors that are much smaller than the distances from them to the zeros of p and q,
    // respectively, for |x| ≤ X_MAX.
    const Y_MAX: f64 = (1u64 << 40) as f64;

    let mut re = Interval::EMPTY;
    let mut im = Interval::EMPTY;
    let mut add = |(u, v): (Interval, Interval)| {
        re = re.convex_hull(u);
        im = im.convex_hull(v);
    };

    if x.sup() > X_MAX {
        // f(z) = c e^z / z (1 + ε), where c is 1 or 1/2, and |ε| < 1/100 for y < 10^300
        // (DLMF §6.12(i)). For larger y, `t` is wider than 2π, so the bounds are infinite.
        // e^x / |z| is increasing in x and decreasing in y.
        let x = x.intersection(const_interval!(X_MAX, f64::INFINITY));
        let r = MAX_TO_INF / (i(x.inf()) + y);
        let t = y - atan2(y, x) + const_interval!(-0.0625, 0.0625);
        add((r * t.cos(), r * t.sin()));
    }
    if x.inf() < -X_MAX {
        // |Ei(x + i y) - i π| ≤ e^x / |x|, which is less than the distances from π to the bounds
        // of `Interval::PI`.
        let e = arb_exp(i(-X_MAX)).sup();
        add((interval!(-e, e).unwrap(), Interval::PI));
    }
    let x = x.intersection(const_interval!(-X_MAX, X_MAX));
    let (x1, x2, y1, y2) = (x.inf(), x.sup(), y.inf(), y.sup());
    if x.is_empty() {
        return (re, im);
    }
    if y1 > Y_MAX {
        // The enclosure at (x2, y1) contains those at the other points.
        add(exp_integral_limit(f, x2, y1));
        return (re, im);
    }

    let value = |x: f64, y: f64| {
        if y > Y_MAX {
            exp_integral_limit(f, x, y)
        } else {
            exp_integral_at(f, x, y)
        }
    };
    let has_singularity = f != Shi && x.contains(0.0) && y1 == 0.0;
    if has_singularity {
        // f(z) ~ log(z) as z → 0.
        let v = if f == Ci { -atan2(x, y) } else { atan2(y, x) };
        add((N_INF_TO_MIN, v));
    }
    let xs = || [x1, x2].into_iter().dedup();
    let ys = || [y1, y2].into_iter().dedup();
    for (x, y) in xs().cartesian_product(ys()) {
        if !(has_singularity && x == 0.0 && y == 0.0) {
            add(value(x, y));
        }
    }

    // Returns an enclosure of u + i v at a critical point in `x` × `y`, or EMPTY if there is none.
    let critical_value = |x: Interval, y: Interval| {
        if x.is_empty() || y.is_empty() {
            return (Interval::EMPTY, Interval::EMPTY);
        }
        // |f'(z)| ≤ e^x / |z|, and |f'(z)| ≤ e^x for Shi.
        let r = x.abs().max(y.abs()).max(if f == Shi { ONE } else { ZERO });
        let e = ((i(x.rad()) + i(y.rad())) * arb_exp(i(x.sup())) / r).sup();
        let e = interval!(-e, e).unwrap();
        let (u, v) = value(x.mid(), y.mid());
        (u + e, v + e)
    };
    if x1 < x2 {
        // On the edge y = 0, v is constant and u has no critical points except the singular point.
        for y in ys().filter(|&y| 0.0 < y && y <= Y_MAX) {
            let p_zero = find_zero(x1, x2, |x| exp_integral_slopes(f, x, y).0);
            let q_zero = find_zero(x1, x2, |x| exp_integral_slopes(f, x, y).1);
            add((
                critical_value(p_zero, i(y)).0,
                critical_value(q_zero, i(y)).1,
            ));
        }
    }
    if y1 < y2 {
        for x in xs() {
            let p = |y: f64| exp_integral_slopes(f, x, y).0;
            let q = |y: f64| exp_integral_slopes(f, x, y).1;
            // On the edge x = 0, u is constant for Shi, and v is constant for Chi and Ci.
            if !(x == 0.0 && f == Shi) {
                for y in first_zeros(y1, y2, 0.0, q) {
                    add((critical_value(i(x), y).0, Interval::EMPTY));
                }
            }
            if !(x == 0.0 && matches!(f, Chi | Ci)) {
                for y in first_zeros(y1, y2, 0.5, p) {
                    add((Interval::EMPTY, critical_value(i(x), y).1));
                }
            }
        }
    }
    (re, im)
}

/// Returns an enclosure of u + i v in [`exp_integral`] as (u, v) at a finite point (x, y)
/// other than the singular point.
fn exp_integral_at(f: BinaryComplexOp, x: f64, y: f64) -> (Interval, Interval) {
    use BinaryComplexOp::*;
    thread_local! {
        static CACHE: Cache<(BinaryComplexOp, f64, f64), (Interval, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (f, x, y), || match f {
        Chi => acb_chi(i(x), i(y)),
        Ci => {
            let (u, v) = acb_ci(i(y), i(x));
            (u, -v)
        }
        // Arb returns the mean of the limits from both sides on the branch cut.
        Ei if x < 0.0 && y == 0.0 => (acb_ei(i(x), ZERO).0, Interval::PI),
        Ei => acb_ei(i(x), i(y)),
        Shi => acb_shi(i(x), i(y)),
        _ => panic!(),
    })
}

/// Returns an enclosure of u + i v in [`exp_integral`] as (u, v) at (x, y), where y > 0.
/// It is tight only for large y.
fn exp_integral_limit(f: BinaryComplexOp, x: f64, y: f64) -> (Interval, Interval) {
    use BinaryComplexOp::*;
    // The limit of v as y → +∞.
    let limit = match f {
        Ci => ZERO,
        Ei => Interval::PI,
        _ => Interval::FRAC_PI_2,
    };
    // By integrating f' by parts from x + i ∞ to z = x + i y,
    // |u + i (v - `limit`)| ≤ e^x / |z| + ∫ e^x / |x + i t|^2 dt ≤ 2 e^x / y.
    let e = (i(2.0) * arb_exp(i(x)) / i(y.min(f64::MAX))).sup();
    let e = interval!(-e, e).unwrap();
    (e, limit + e)
}

/// Returns enclosures of p and q, which are positive multiples of Re(f'(z)) and Im(f'(z))
/// for the function f(z) = f(x + i y) in [`exp_integral`],
/// unless Re(f'(z)) or Im(f'(z)) is 0 everywhere on the axis that contains the point.
/// If y = 0, the results only have the same signs as p and q for y → 0⁺.
///
/// z f'(z) is cosh(z), e^z and sinh(z) for Chi, Ei and Shi, respectively, and f'(z) is a positive
/// multiple of conj(z) z f'(z). By expanding it and removing positive factors,
///
///   p = a cos(y) + y sin(y), and q = b sin(y) / y - cos(y),
///
/// where (a, b) = (x coth(x), x tanh(x)) for Chi, (x, x) for Ei and (x tanh(x), x coth(x))
/// for Shi, all of which are increasing in x, where x ≥ 0 unless f is Ei. So each of p and q has
/// at most one zero in x for a fixed y > 0.
///
/// p = 0 and q = 0 are equivalent to a = -y tan(y) and b = y cot(y), respectively. The right-hand
/// sides are decreasing in y between consecutive positive odd multiples of π/2 and between
/// consecutive positive multiples of π, respectively, from +∞ to -∞. So for a fixed x, each of p
/// and q has exactly one zero in y there. Similarly, p has at most one zero in y for 0 < y < π/2,
/// and so does q for 0 < y < π.
fn exp_integral_slopes(f: BinaryComplexOp, x: f64, y: f64) -> (Interval, Interval) {
    use BinaryComplexOp::*;
    let x = i(x);
    let (a, b) = if f == Ei {
        (x, x)
    } else {
        let t = arb_tanh(x);
        let x_tanh = x * t;
        let x_coth = if x == ZERO { ONE } else { x / t };
        if f == Shi {
            (x_tanh, x_coth)
        } else {
            (x_coth, x_tanh)
        }
    };
    if y == 0.0 {
        // p ~ y^2 if a = 0, and q ~ y^2 / 3 if b = 1.
        let positive_if_0 = |x: Interval| if x == ZERO { ONE } else { x };
        return (positive_if_0(a), positive_if_0(b - ONE));
    }
    let y = i(y);
    let (sin, cos) = arb_sin_cos(y);
    (a * cos + y * sin, b * (sin / y) - cos)
}

/// Returns an enclosure of the zero of f in the interval [a, b], which is [`Interval::EMPTY`]
/// only if there is none.
///
/// f must have at most one zero in [a, b], and change its sign there.
pub(super) fn find_zero(mut a: f64, mut b: f64, f: impl Fn(f64) -> Interval) -> Interval {
    let is_neg = |y: Interval| y.sup() < 0.0;
    let is_pos = |y: Interval| y.inf() > 0.0;
    let (f_a, f_b) = (f(a), f(b));
    if is_neg(f_a) && is_neg(f_b) || is_pos(f_a) && is_pos(f_b) {
        return Interval::EMPTY;
    }
    let increasing = is_neg(f_a) || is_pos(f_b);
    if increasing || is_pos(f_a) || is_neg(f_b) {
        // The sign of f is not determined at points too close to the zero, so if the midpoint
        // is such a point, the other points are tried.
        while let Some((m, m_is_left)) = [0.5, 0.25, 0.75]
            .into_iter()
            .map(|t| a + t * (b - a))
            .filter(|&m| a < m && m < b)
            .find_map(|m| {
                let y = f(m);
                (is_neg(y) || is_pos(y)).then(|| (m, is_neg(y) == increasing))
            })
        {
            if m_is_left {
                a = m;
            } else {
                b = m;
            }
        }
    }
    interval!(a, b).unwrap()
}

/// Returns pairs `(k, Y)` of integers `k ≥ 0` and nonempty intervals `Y = x ∩ Z`,
/// where `Z` is an enclosure of (k + δ) π. The pairs include those for the first two points
/// of the form (k + δ) π in `x`.
///
/// Returns [`None`] if `x.inf()` is too large to locate the points.
fn first_pi_multiples(x: Interval, delta: f64) -> Option<impl Iterator<Item = (f64, Interval)>> {
    let t = i(x.inf()) / Interval::PI - i(delta);
    if t.wid() >= 1.0 {
        return None;
    }
    let k0 = t.inf().ceil().max(0.0);
    Some(
        (0..3)
            .map(move |j| {
                let k = k0 + j as f64;
                (k, ((i(k) + i(delta)) * Interval::PI).intersection(x))
            })
            .filter(|(_, y)| !y.is_empty()),
    )
}

/// Returns enclosures of zeros of f in the interval [a, b], including the first two.
///
/// f must have exactly one zero between consecutive positive points of the form (k + δ) π
/// for k ∈ ℤ, at most one zero between 0 and the first of the points, and change its sign
/// at the zeros. a must be nonnegative, and so small that the points near it are approximated
/// by `f64` with errors that are smaller than the distances from them to the zeros.
fn first_zeros(
    a: f64,
    b: f64,
    delta: f64,
    f: impl Fn(f64) -> Interval,
) -> impl Iterator<Item = Interval> {
    let k = (a / PI - delta).floor();
    let points = (0..)
        .map(move |j| (k + j as f64 + delta) * PI)
        .skip_while(move |&t| t <= a)
        .take_while(move |&t| t < b);
    once(a)
        .chain(points)
        .chain(once(b))
        .tuple_windows()
        .take(3)
        .map(move |(a, b)| find_zero(a, b, &f))
        .filter(|x| !x.is_empty())
}

/// Returns an enclosure of u + i v = li(x + i y) as (u, v), where y ≥ 0.
///
/// li'(z) = 1/log(z), so Re(li'(z)) = ∂u/∂x = ∂v/∂y has the sign of log(|z|), and
/// Im(li'(z)) = ∂v/∂x = -∂u/∂y that of -arg(z) ≤ 0. Therefore:
///
/// - u is nondecreasing in y. As a function of x, it is decreasing between ±√(1 - y^2) if y < 1,
///   and increasing elsewhere.
/// - v is nonincreasing in x. As a function of y, it is decreasing for y ≤ √(1 - x^2)
///   if |x| < 1, and increasing elsewhere.
fn log_integral(x: Interval, y: Interval) -> (Interval, Interval) {
    let (x1, x2, y1, y2) = (x.inf(), x.sup(), y.inf(), y.sup());
    let value = |x0: f64, y0: f64| {
        if x0 == 1.0 && y0 == 0.0 {
            // li(z) ~ log(z - 1) as z → 1.
            (N_INF_TO_MIN, atan2(y, x - ONE))
        } else if y0 == f64::INFINITY {
            (MAX_TO_INF, MAX_TO_INF)
        } else if x0 == f64::INFINITY {
            (MAX_TO_INF, ZERO)
        } else if x0 == f64::NEG_INFINITY {
            (N_INF_TO_MIN, MAX_TO_INF)
        } else if y0 == 0.0 && (0.0..1.0).contains(&x0) {
            // Arb returns the mean of the limits from both sides on the branch cut.
            (acb_li(x0, y0).0, Interval::PI)
        } else {
            acb_li(x0, y0)
        }
    };
    // Returns an enclosure of u + i v at a point in `x` × `y` where |z| = 1.
    let value_in = |x: Interval, y: Interval| {
        if x.is_empty() || y.is_empty() {
            return (Interval::EMPTY, Interval::EMPTY);
        }
        let (u, v) = value(x.mid(), y.mid());
        let r = i(x.rad()) + i(y.rad());
        if r == ZERO {
            return (u, v);
        }
        // The derivatives of u and v along the edge are |log(|z|)| / |log(z)|^2 ≤ 1 / arg(z),
        // where |log(|z|)| ≤ 2 r.
        let q = (r / atan2(y, x)).sup();
        let e = 2.0 * q * q.min(1.0);
        let e = interval!(-e, e).unwrap();
        (u + e, v + e)
    };
    let unit_circle = |t: f64| ((ONE - i(t)) * (ONE + i(t))).sqrt();

    let corners = [value(x1, y1), value(x1, y2), value(x2, y1), value(x2, y2)];
    let mut u_min = corners[0].0.inf().min(corners[2].0.inf());
    let mut u_max = corners[1].0.sup().max(corners[3].0.sup());
    let mut v_min = corners[2].1.inf().min(corners[3].1.inf());
    let v_max = corners[0].1.sup().max(corners[1].1.sup());
    if y1 < 1.0 {
        let c = unit_circle(y1).intersection(x);
        u_min = u_min.min(value_in(c, i(y1)).0.inf());
    }
    if y2 < 1.0 {
        let c = (-unit_circle(y2)).intersection(x);
        u_max = u_max.max(value_in(c, i(y2)).0.sup());
    }
    if x2.abs() < 1.0 {
        let c = unit_circle(x2).intersection(y);
        v_min = v_min.min(value_in(i(x2), c).1.inf());
    }
    (
        interval!(u_min, u_max).unwrap(),
        interval!(v_min, v_max).unwrap(),
    )
}

fn shi(x: Interval) -> Interval {
    // Shi(x) > f64::MAX for x ≥ 718 (Shi(x) = f64::MAX at x ≈ 717.0496).
    const OVERFLOW_X: f64 = 718.0;
    let a = x.inf();
    let b = x.sup();
    let y = if a < OVERFLOW_X && b > -OVERFLOW_X && b - a <= 0.125 {
        // Faster than two point evaluations and nearly as tight.
        arb_shi(x)
    } else {
        monotone_over(x, true, |t| {
            if t <= -OVERFLOW_X {
                N_INF_TO_MIN
            } else if t >= OVERFLOW_X {
                MAX_TO_INF
            } else {
                arb_shi(i(t))
            }
        })
    };
    // Shi is increasing, and Shi(0) = 0.
    clamp_increasing(a, b, y, 0.0, 0.0)
}

/// Returns an enclosure of Si over `x`.
///
/// Panics if `x.inf() < 0.0`.
fn si_nonneg(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    assert!(a >= 0.0);
    let env = ci_envelope(x) + Interval::FRAC_PI_2;
    let Some(xs) = first_pi_multiples(x, 0.0) else {
        return arb_si(x).intersection(env);
    };
    let mut inf = f64::INFINITY;
    let mut sup = f64::NEG_INFINITY;
    for y in [a, b]
        .into_iter()
        .filter(|&t| t < f64::INFINITY)
        .dedup()
        .map(|t| arb_si(i(t)))
    {
        inf = inf.min(y.inf());
        sup = sup.max(y.sup());
    }
    // Si has local maxima at (2k + 1)π and local minima at (2k + 2)π,
    // where |Si(x) - π/2| = f(x) decreases with k [DLMF 6.2.19, 6.7.13].
    for (k, x) in xs.filter(|&(k, _)| k >= 1.0) {
        let y = eval_at_critical_point(arb_si, x);
        if k % 2.0 == 1.0 {
            sup = sup.max(y.sup());
        } else {
            inf = inf.min(y.inf());
        }
    }
    interval!(inf, sup)
        .unwrap()
        .intersection(SI_RANGE)
        .intersection(env)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arb_interval_set_ops::tests::{assert_tight, eval, iv},
        ast::ComplexPart,
        interval_set::{Branch, BranchMap, Site},
    };
    use inari::{DecInterval, Decoration};

    /// Checks that `f(x)` is a single interval with decoration `d` that contains `y`
    /// and is contained in `y` widened by 4 ulps on each side.
    fn check_ci_si(
        f: fn(&TupperIntervalSet) -> TupperIntervalSet,
        x: Interval,
        y: Interval,
        d: Decoration,
    ) {
        let ys = f(&TupperIntervalSet::from(DecInterval::new(x)));
        let z = ys.iter().exactly_one().unwrap();
        assert_tight(z.x, y.inf(), y.sup());
        assert_eq!(z.d, d);
    }

    #[test]
    fn chi() {
        fn f(a: f64, b: f64) -> Interval {
            let x = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()));
            let y = x.chi().into_iter().exactly_one().unwrap();
            assert_eq!(y.d, Decoration::Dac);
            y.x
        }

        // `inner` is the exact range rounded outward to f64.
        let check = |y: Interval, inner: Interval, outer: Interval| {
            assert!(inner.subset(y) && y.subset(outer), "{y:?}");
        };

        check(
            f(1.0, 2.0),
            const_interval!(0.8378669409802082, 2.4526669226469147),
            const_interval!(0.83786694098, 2.45266692265),
        );
        check(
            f(1e-300, 1.0),
            const_interval!(-690.1983122333122, 0.8378669409802083),
            const_interval!(-690.19831224, 0.83786694099),
        );
        check(
            f(0.1, 10.0),
            const_interval!(-1.7228683861943337, 1246.1144860424545),
            const_interval!(-1.7228683862, 1246.1144861),
        );
        check(
            f(700.0, 710.0),
            const_interval!(7.254893680262804e300, 1.5754578441031007e305),
            const_interval!(7.2548936802e300, 1.5754578442e305),
        );
        check(
            f(1.0, 1.0078125),
            const_interval!(0.8378669409802082, 0.8499112118830858),
            const_interval!(0.8378, 0.85),
        );

        let overflow = const_interval!(f64::MAX, f64::INFINITY);
        assert_eq!(f(718.0, 718.0), overflow);
        assert_eq!(f(1e4, 1.001e4), overflow);
        assert_eq!(f(1e300, 1e300), overflow);
        assert_eq!(f(1e300, f64::INFINITY), overflow);
    }

    #[test]
    fn ci() {
        use Decoration::*;
        let f = TupperIntervalSet::ci;
        const INF: f64 = f64::INFINITY;
        // The ranges of Ci computed with mpmath and rounded outward.
        for (x, y, d) in [
            (
                const_interval!(0.0, 1.0),
                const_interval!(-INF, 0.33740392290096816),
                Trv,
            ),
            (
                const_interval!(1e-300, 1e-200),
                const_interval!(-690.1983122333122, -459.9398029339076),
                Dac,
            ),
            (
                const_interval!(1.0, 2.0),
                const_interval!(0.3374039229009681, 0.47200065143956865),
                Dac,
            ),
            (
                const_interval!(2.0, 3.0),
                const_interval!(0.11962978600800032, 0.42298082877486504),
                Dac,
            ),
            (
                const_interval!(4.7, 4.75),
                const_interval!(-0.19840756069235804, -0.19825827961239614),
                Dac,
            ),
            (
                const_interval!(4.0, INF),
                const_interval!(-0.19840756069235804, 0.12377227540325958),
                Dac,
            ),
            (
                const_interval!(10.0, 20.0),
                const_interval!(-0.08956402592847867, 0.07006507730931907),
                Dac,
            ),
            (
                const_interval!(2173.982072690537, 2173.982072690537),
                const_interval!(-2.3163870459116381e-7, -2.316387045911638e-7),
                Dac,
            ),
        ] {
            check_ci_si(f, x, y, d);
        }
        // Subsets of the ranges.
        for (x, y) in [
            (
                const_interval!(1e17, INF),
                const_interval!(-9.999999999999999e-18, 9.999999999999999e-18),
            ),
            (
                const_interval!(f64::MAX, INF),
                const_interval!(-5.562684646268003e-309, 5.562684646268003e-309),
            ),
        ] {
            check_ci_si(f, x, y, Dac);
        }
    }

    #[test]
    fn complex_integral_bounds() {
        use BinaryComplexOp::*;
        const INF: f64 = f64::INFINITY;
        const MAX: f64 = f64::MAX;

        let test = |f: BinaryComplexOp, x: Interval, y: Interval, re: Interval, im: Interval| {
            let (u, v) = complex_integral_upper_half(f, x, y);
            for (z, expected) in [(u, re), (v, im)] {
                let e = 1e-14 * expected.mag().clamp(1.0, MAX);
                assert!(expected.subset(z), "{expected} ⊈ {z}");
                assert!(z.subset(expected + iv(-e, e)), "{z} ⊈ {expected}");
            }
        };

        // The extrema are at critical points on the edges or at the corners.
        test(
            Chi,
            iv(-2.0, 1.0),
            iv(1.0, 5.0),
            iv(-0.7936029646172128, 2.0302963932917213),
            iv(0.3810415889749676, 1.9656522306097906),
        );
        test(
            Ci,
            iv(-2.0, 6.0),
            iv(0.5, 1.0),
            iv(-0.3153236514355464, 0.8887674368790393),
            iv(-0.394855903814894, 3.439087831227927),
        );
        test(
            Ei,
            iv(-1.0, 1.0),
            iv(1.0, 8.0),
            iv(-0.5694256787269965, 1.764625985563854),
            iv(2.314585478771811, 3.992511896013032),
        );
        test(
            Li,
            iv(-0.875, 0.875),
            iv(0.125, 0.5),
            iv(-1.2180911400748213, 0.24739512240081388),
            iv(2.0690413327199844, 3.381245294794858),
        );
        test(
            Shi,
            iv(-2.0, 1.0),
            iv(1.0, 5.0),
            iv(-2.0396845546022058, 0.8824538050079177),
            iv(0.9460830703671831, 2.762354268013683),
        );

        // f(z) - log(z - p) is continuous at the singular point p. Im(li(1/2 + i 0)) = π.
        test(
            Ei,
            iv(0.0, 1.0),
            iv(0.0, 1.0),
            iv(-INF, 1.8951178163559366),
            iv(0.0, 2.5168793971620795),
        );
        test(
            Li,
            iv(0.5, 2.0),
            iv(0.0, 1.0),
            iv(-INF, 1.4112590420178008),
            iv(0.0, Interval::PI.inf()),
        );

        // 11 π / π < 11 in `f64`.
        test(
            Ei,
            ONE,
            iv(11.0 * PI, INF),
            iv(-0.0752112192810271, 0.0691982935037063),
            iv(3.06951303938894, 3.2201869059337016),
        );
        test(
            Ei,
            iv(-INF, -MAX),
            iv(1.0, INF),
            ZERO,
            i(Interval::PI.inf()),
        );
        test(
            Ei,
            i(-716.0),
            ONE,
            i(-8.3430385876e-315),
            i(Interval::PI.inf()),
        );
        test(
            Ei,
            iv(1.0, INF),
            iv(1.0, 1.5),
            iv(1.4722269396754504, INF),
            iv(2.3877698515105226, INF),
        );
        test(
            Li,
            iv(2.0, INF),
            iv(2.0, INF),
            iv(1.920587620131725, INF),
            iv(0.0, INF),
        );
        test(Shi, ONE, i(MAX), ZERO, i(Interval::FRAC_PI_2.inf()));

        let half_pi = i(Interval::FRAC_PI_2.inf());
        test(Chi, ZERO, ONE, i(0.33740392290096813), half_pi);
        test(Ci, ZERO, ONE, i(0.8378669409802082), half_pi);
        test(Shi, ZERO, ONE, ZERO, i(0.946083070367183));

        for f in [Ei, Li] {
            assert_eq!(complex_integral_upper_half(f, iv(2.0, 3.0), ZERO).1, ZERO);
        }
        for f in [Chi, Ci, Shi] {
            assert_eq!(complex_integral_upper_half(f, iv(2.0, INF), ZERO).1, ZERO);
        }
        assert_eq!(complex_integral_upper_half(Shi, ZERO, iv(2.0, INF)).0, ZERO);
    }

    #[test]
    fn complex_integral_branches() {
        use {BinaryComplexOp::*, Decoration::*};

        // Checks that Im(f(x + i y)) consists of the intervals that contain `expected[k].0`
        // and are labeled as the branches `expected[k].1`.
        let test = |f: BinaryComplexOp,
                    x: Interval,
                    y: Interval,
                    expected: &[(f64, Option<u8>)],
                    dec: Decoration| {
            let x = TupperIntervalSet::from(DecInterval::new(x));
            let y = TupperIntervalSet::from(DecInterval::new(y));
            let site = Site::new(0);
            let zs = x.part2(&y, ComplexPart::Im, f, Some(site));
            assert_eq!(zs.len(), expected.len(), "{zs:?}");
            for (z, &(t, branch)) in zs.iter().zip(expected) {
                assert!(z.x.contains(t), "{t} ∉ {}", z.x);
                assert!(z.x.wid() < 0.1);
                let g = BranchMap::new();
                assert_eq!(z.g, branch.map_or(g, |b| g.inserted(site, Branch::new(b))));
            }
            assert_eq!(zs.decoration(), dec);
        };

        let neg = iv(-1.0, -0.99);
        let y = iv(-0.01, 0.01);
        let y_pos = iv(0.0, 0.01);
        let y_neg = iv(-0.01, 0.0);

        // Chi, Ci and li are continuous on their branch cuts from above for x < 0.
        for (f, im) in [(Chi, PI), (Ci, PI), (Li, 3.422733378777363)] {
            test(f, neg, y, &[(-im, Some(0)), (im, Some(1))], Def);
            test(f, neg, y_pos, &[(im, None)], Dac);
            test(f, neg, y_neg, &[(-im, Some(0)), (im, Some(1))], Def);
            test(f, neg, ZERO, &[(im, None)], Dac);
        }
        // Ei and li are real on their branch cuts for x < 0 and for 0 ≤ x < 1, respectively.
        for (f, x) in [(Ei, neg), (Li, iv(0.49, 0.5))] {
            test(
                f,
                x,
                y,
                &[(-PI, Some(0)), (0.0, Some(1)), (PI, Some(1))],
                Def,
            );
            test(f, x, y_pos, &[(PI, None), (0.0, Some(1))], Def);
            test(f, x, y_neg, &[(-PI, Some(0)), (0.0, Some(1))], Def);
            test(f, x, ZERO, &[(0.0, None)], Dac);
        }
        // For y = 0, the branches 0 and 1 are for x > 0 and for x < 0, respectively.
        for f in [Chi, Ci] {
            test(
                f,
                iv(-1.0, 1.0),
                ZERO,
                &[(0.0, Some(0)), (PI, Some(1))],
                Trv,
            );
        }
        test(Ei, iv(-1.0, 1.0), ZERO, &[(0.0, None)], Trv);
        test(
            Li,
            iv(-0.01, 0.01),
            ZERO,
            &[(0.0, Some(0)), (PI, Some(1))],
            Def,
        );
        test(Li, ZERO, ZERO, &[(0.0, None)], Dac);

        test(Shi, neg, y, &[(0.0, None)], Com);
        test(Shi, ZERO, ZERO, &[(0.0, None)], Com);
        for (f, p) in [(Chi, 0.0), (Ci, 0.0), (Ei, 0.0), (Li, 1.0)] {
            test(f, i(p), ZERO, &[], Trv);
        }
    }

    #[test]
    fn ei_li() {
        // Whether `y` contains `[rd, ru]`.
        fn encloses(y: Interval, rd: f64, ru: f64) -> bool {
            y.inf() <= rd && y.sup() >= ru
        }

        assert!(eval(TupperIntervalSet::ei, iv(-1e300, -1e299)).sup() <= 0.0);

        let ei = TupperIntervalSet::ei;
        let li = TupperIntervalSet::li;
        let max_to_inf = const_interval!(f64::MAX, f64::INFINITY);

        // Ei(716.3554905424517) < f64::MAX
        let y = eval(ei, iv(716.3554905424517, 716.3554905424517));
        assert!(encloses(y, 1.79769313486215e308, 1.7976931348621503e308));
        // Ei(716.3554905424518) > f64::MAX
        assert_eq!(
            eval(ei, iv(716.3554905424518, 716.3554905424518)),
            max_to_inf
        );
        assert_eq!(eval(ei, iv(1e40, 1e41)), max_to_inf);
        assert_eq!(eval(ei, iv(1e40, f64::INFINITY)), max_to_inf);
        let y = eval(ei, iv(700.0, 1e40));
        assert!(encloses(y, 1.4509787360525608e301, f64::INFINITY));
        assert!(y.inf() > 1.4509787360525e301);

        // Ei(0.3725074107813666) < 0 < Ei(0.3725074107813667)
        let y = eval(ei, iv(0.3725074107813666, 0.3725074107813666));
        assert!(encloses(y, -5.119698936555685e-17, -5.1196989365556847e-17));
        assert!(y.sup() < 0.0);
        let y = eval(ei, iv(0.3725074107813667, 0.3725074107813667));
        assert!(encloses(y, 1.650864314689701e-16, 1.6508643146897012e-16));
        assert!(y.inf() > 0.0);
        let y = eval(ei, iv(-1.0, 0.3725074107813666));
        assert!(encloses(y, f64::NEG_INFINITY, -5.1196989365556847e-17));
        assert!(y.sup() < 0.0);
        let y = eval(ei, iv(-1.0, 0.3725074107813667));
        assert!(encloses(y, f64::NEG_INFINITY, 1.6508643146897012e-16));
        assert!(y.sup() < 1e-15);

        // li(1.4513692348833809) < 0 < li(1.451369234883381)
        let y = eval(li, iv(1.4513692348833809, 1.4513692348833809));
        assert!(encloses(y, -4.664960632351544e-16, -4.664960632351543e-16));
        assert!(y.sup() < 0.0);
        let y = eval(li, iv(1.451369234883381, 1.451369234883381));
        assert!(encloses(y, 1.295849770299869e-16, 1.2958497702998693e-16));
        assert!(y.inf() > 0.0);
        let y = eval(li, iv(0.5, 1.4513692348833809));
        assert!(encloses(y, f64::NEG_INFINITY, -4.664960632351543e-16));
        assert!(y.sup() < 0.0);
        let y = eval(li, iv(0.5, 1.451369234883381));
        assert!(encloses(y, f64::NEG_INFINITY, 1.2958497702998693e-16));
        assert!(y.sup() < 1e-15);
    }

    #[test]
    fn shi() {
        fn f(a: f64, b: f64) -> Interval {
            let x = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()));
            let y = x.shi().into_iter().exactly_one().unwrap();
            assert_eq!(y.d, Decoration::Dac);
            y.x
        }

        // `inner` is the exact range rounded outward to f64.
        let check = |y: Interval, inner: Interval, outer: Interval| {
            assert!(inner.subset(y) && y.subset(outer), "{y:?}");
        };

        assert_eq!(f(0.0, 0.1).inf(), 0.0);
        assert_eq!(f(-0.1, 0.0).sup(), 0.0);

        check(
            f(-10.0, 10.0),
            const_interval!(-1246.1144901994235, 1246.1144901994235),
            const_interval!(-1246.1144902, 1246.1144902),
        );
        check(
            f(0.1, 10.0),
            const_interval!(0.100055572225057, 1246.1144901994235),
            const_interval!(0.10005557222, 1246.1144902),
        );
        check(
            f(-30.0, 30.0),
            const_interval!(-184486604703.63712, 184486604703.63712),
            const_interval!(-184486604703.64, 184486604703.64),
        );
        check(
            f(-710.0, -700.0),
            const_interval!(-1.5754578441031007e305, -7.254893680262804e300),
            const_interval!(-1.5754578442e305, -7.2548936802e300),
        );
        check(
            f(1.0, 1.0078125),
            const_interval!(1.0572508753757284, 1.0664433964493478),
            const_interval!(1.0557, 1.068),
        );

        let overflow = const_interval!(f64::MAX, f64::INFINITY);
        assert_eq!(f(1e4, 1.001e4), overflow);
        assert_eq!(f(1e300, 1e300), overflow);
        assert_eq!(f(1e300, f64::INFINITY), overflow);
        assert_eq!(f(-1.001e4, -1e4), -overflow);
        assert_eq!(f(-1e300, -1e300), -overflow);
        assert_eq!(f(f64::NEG_INFINITY, -1e300), -overflow);
    }

    #[test]
    fn si() {
        let f = TupperIntervalSet::si;
        const INF: f64 = f64::INFINITY;
        // The ranges of Si computed with mpmath and rounded outward.
        for (x, y) in [
            (
                const_interval!(-1.0, 1.0),
                const_interval!(-0.9460830703671831, 0.9460830703671831),
            ),
            (
                const_interval!(1.0, 2.0),
                const_interval!(0.946083070367183, 1.605412976802695),
            ),
            (
                const_interval!(3.1, 3.14),
                const_interval!(1.8516593076745198, 1.8519366481423114),
            ),
            (
                const_interval!(10.0, 20.0),
                const_interval!(1.4921612255844598, 1.6583475942188741),
            ),
            (
                const_interval!(-20.0, -10.0),
                const_interval!(-1.6583475942188741, -1.4921612255844598),
            ),
            (
                const_interval!(-INF, 1.0),
                const_interval!(-1.8519370519824663, 0.9460830703671831),
            ),
            (
                const_interval!(0.0, INF),
                const_interval!(0.0, 1.8519370519824663),
            ),
            (
                const_interval!(0.0, 4.0),
                const_interval!(0.0, 1.8519370519824663),
            ),
            (
                const_interval!(150.7964473723101, 150.7964473723101),
                const_interval!(1.5641654537779242, 1.5641654537779244),
            ),
            // The range π/2 ± 10^-17 is contained in `Interval::FRAC_PI_2`.
            (const_interval!(1e17, INF), Interval::FRAC_PI_2),
        ] {
            check_ci_si(f, x, y, Decoration::Dac);
        }
    }
}
