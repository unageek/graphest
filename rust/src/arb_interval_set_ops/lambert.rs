use crate::{
    arb_interval_set_ops::{
        cached,
        exp_log::arb_exp,
        monotone_over,
        trig::{arb_sin_cos, atan2},
        unimodal_over, Cache, ARB_PREC, MAX_TO_INF, N_INF_TO_MIN, N_INF_TO_ZERO, ONE, ZERO,
        ZERO_TO_INF,
    },
    ast::ComplexPart,
    interval_set::{Site, TupperIntervalSet},
    interval_set_ops::{i, nonempty_pieces},
    Ternary,
};
use inari::{const_interval, interval, DecInterval, Decoration, Interval};
use std::{cell::RefCell, f64::consts::FRAC_PI_2};

impl TupperIntervalSet {
    /// Evaluates `part` of Wₖ(x + i y), where k is `self`.
    pub fn lambert_w_part(
        &self,
        x: &Self,
        y: &Self,
        site: Option<Site>,
        part: ComplexPart,
    ) -> Self {
        self.map3(x, y, site, |k, x, y| match part {
            ComplexPart::Abs => unreachable!(),
            ComplexPart::Im => split_at_cut(k, x, y, false, im_lambert_w, |k, x, y| {
                -im_lambert_w(-k, x, y)
            }),
            ComplexPart::Re => {
                let continuous = k.interval().unwrap() == ZERO;
                split_at_cut(k, x, y, continuous, re_lambert_w, |k, x, y| {
                    re_lambert_w(-k, x, y)
                })
            }
        })
    }

    impl_arb_op!(
        lambert_w(k, x),
        [
            // W₀ is increasing on [-1/e, +∞), where W₀(-1/e) = -1 (DLMF §4.13).
            if k.contains(0.0) && lambert_w_0_domain(x).possibly_true() {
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
                Interval::EMPTY
            },
            // W₋₁ is decreasing on [-1/e, 0), where W₋₁(-1/e) = -1, and W₋₁(x) → -∞ as x → 0⁻
            // (DLMF §4.13, 4.13.11).
            if k.contains(-1.0) && lambert_w_m1_domain(x).possibly_true() {
                monotone_over(x, false, |t| {
                    if t <= FRAC_M_ONE_E_RD {
                        const_interval!(-1.0, -1.0)
                    } else if t >= 0.0 {
                        N_INF_TO_MIN
                    } else {
                        arb_lambert_w_m1(i(t))
                    }
                })
            } else {
                Interval::EMPTY
            },
        ],
        {
            // Wₖ(x) is not real for the other integers k.
            let is = |n: f64| Ternary::from((k == i(n), k.contains(n)));
            (is(0.0) & lambert_w_0_domain(x)) | (is(-1.0) & lambert_w_m1_domain(x))
        }
    );
}

#[derive(Clone, Copy)]
enum Coord {
    P,
    Q,
}

/// An enclosure of a point of the curve Cₘ, where m ≥ 0, which is defined for
/// -π/2 < τ < π/2 by:
///
///   v = m π/2 + τ ≥ 0, u = v tan(τ) - 1, p = e^u cos(τ), q = e^u (v / cos(τ) - sin(τ)).
///
/// All of p, q, u and v are increasing in τ.
#[derive(Clone, Copy)]
struct CriticalPoint {
    p: Interval,
    q: Interval,
    u: Interval,
    v: Interval,
}

impl CriticalPoint {
    /// Returns the point at τ = `t`.
    fn at(m: i64, t: f64) -> Self {
        let t = i(t);
        let (sin, cos) = arb_sin_cos(t);
        let v = i(m as f64) * Interval::FRAC_PI_2 + t;
        let u = v * (sin / cos) - ONE;
        let exp_u = arb_exp(u);
        Self {
            p: exp_u * cos,
            q: exp_u * (v / cos - sin),
            u,
            v,
        }
    }

    fn convex_hull(&self, rhs: &Self) -> Self {
        Self {
            p: self.p.convex_hull(rhs.p),
            q: self.q.convex_hull(rhs.q),
            u: self.u.convex_hull(rhs.u),
            v: self.v.convex_hull(rhs.v),
        }
    }

    fn coord(&self, coord: Coord) -> Interval {
        match coord {
            Coord::P => self.p,
            Coord::Q => self.q,
        }
    }

    /// Returns the point at which `coord` is `x`, or the limit of the point as τ decreases
    /// if `coord` is greater than `x` on the entire curve.
    fn find(m: i64, coord: Coord, x: f64) -> Self {
        const T_MAX: f64 = FRAC_PI_2;
        let (t_min, start) = if m == 0 {
            (0.0, Self::at(0, 0.0))
        } else {
            let (q, u) = if m == 1 {
                (
                    const_interval!(FRAC_TWO_E_SQR_RD, FRAC_TWO_E_SQR_RU),
                    i(-2.0),
                )
            } else {
                (ZERO, N_INF_TO_MIN)
            };
            let v = i((m - 1) as f64) * Interval::FRAC_PI_2;
            (-T_MAX, Self { p: ZERO, q, u, v })
        };
        if x <= start.coord(coord).inf() {
            return start;
        }

        let (mut a, mut b) = (t_min, T_MAX);
        for _ in 0..55 {
            let t = 0.5 * (a + b);
            let (sin, cos) = t.sin_cos();
            let v = m as f64 * T_MAX + t;
            let exp_u = (v * (sin / cos) - 1.0).exp();
            let c = match coord {
                Coord::P => exp_u * cos,
                Coord::Q => exp_u * (v / cos - sin),
            };
            if c < x {
                a = t;
            } else {
                b = t;
            }
        }

        // The bisection is subject to rounding errors, so its result is widened
        // until it is proven to contain τ.
        let deltas = || (0..).map(|k| 1e-14 * 8f64.powi(k));
        let lo = deltas()
            .map(|d| a - d)
            .take_while(|&t| t > t_min)
            .map(|t| Self::at(m, t))
            .find(|c| c.coord(coord).sup() <= x)
            .unwrap_or(start);
        let hi = deltas()
            .map(|d| b + d)
            .take_while(|&t| t < T_MAX)
            .map(|t| Self::at(m, t))
            .find(|c| c.coord(coord).inf() >= x)
            .unwrap_or(Self {
                p: MAX_TO_INF,
                q: MAX_TO_INF,
                u: MAX_TO_INF,
                v: i((m + 1) as f64) * Interval::FRAC_PI_2,
            });
        lo.convex_hull(&hi)
    }
}

// -1/e, rounded down and up.
const FRAC_M_ONE_E_RD: f64 = -0.36787944117144233;
const FRAC_M_ONE_E_RU: f64 = -0.3678794411714423;

// 2/e^2, rounded down and up.
const FRAC_TWO_E_SQR_RD: f64 = 0.27067056647322535;
const FRAC_TWO_E_SQR_RU: f64 = 0.2706705664732254;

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

/// Returns the smallest interval that contains all integers in `k`, or a larger one if `k` contains
/// integers whose absolute values are greater than 2^50.
fn branches(k: Interval) -> Interval {
    // The indices n of wₙ and m of Cₘ, which are at most 4 |k|, must be exact as `f64`.
    const MAX: f64 = (1u64 << 50) as f64;
    let (a, b) = (k.inf().ceil(), k.sup().floor());
    if a > b {
        return Interval::EMPTY;
    }
    interval!(
        if a < -MAX {
            f64::NEG_INFINITY
        } else {
            a.min(MAX)
        },
        if b > MAX { f64::INFINITY } else { b.max(-MAX) }
    )
    .unwrap()
}

/// Returns an enclosure of Im(Wₖ(x + i y)) over k ∈ `k` ∩ ℤ and x + i y ∈ `x` + i `y`,
/// where `k` must be a result of [`branches`], and `y` ≥ 0.
///
/// Im(Wₖ(z)) is nondecreasing in k, since it differs from arg(z) + 2 k π by at most π.
fn im_lambert_w(k: Interval, x: Interval, y: Interval) -> Interval {
    monotone_over(k, true, |k| {
        if k == f64::NEG_INFINITY {
            N_INF_TO_MIN
        } else if k == f64::INFINITY {
            MAX_TO_INF
        } else if k >= 0.0 {
            im_w(2 * (k as i64), x, y)
        } else {
            -im_w(-2 * (k as i64) - 1, -x, y)
        }
    })
}

/// Returns an enclosure of v = Im(wₙ(x + i y)) over x + i y ∈ `x` + i `y`.
///
/// By the properties described in [`w`], v attains the minimum on the edge x = sup(`x`)
/// if sup(`x`) ≤ 0, and on the edge y = inf(`y`) otherwise, and the maximum at one of the corners.
fn im_w(n: i64, x: Interval, y: Interval) -> Interval {
    let (x1, x2, y1, y2) = (x.inf(), x.sup(), y.inf(), y.sup());
    // v = n π + arg(z) - arg(w), where arg(w) → π as z → 0 for n > 0, and arg(w) → 0 as |z| → ∞
    // (DLMF 4.13.1_1).
    let at = |x0: f64, y0: f64| {
        if n > 0 && x0 == 0.0 && y0 == 0.0 {
            i((n - 1) as f64) * Interval::PI + atan2(y, x)
        } else if x0.abs().max(y0) == f64::INFINITY {
            i(n as f64) * Interval::PI + atan2(neighborhood(y0), neighborhood(x0))
        } else {
            w(n, x0, y0).1
        }
    };
    let min = if x2 <= 0.0 {
        min_unimodal(
            y,
            |y| (at(x2, y), slopes(n, x2, y).0),
            || {
                let c = CriticalPoint::find(2 * n, Coord::P, -x2);
                (c.q, c.v)
            },
        )
    } else if n > 0 {
        min_unimodal(
            x,
            |x| (at(x, y1), slopes(n, x, y1).1),
            || {
                let c = CriticalPoint::find(2 * n - 1, Coord::P, y1);
                (c.q, c.v)
            },
        )
    } else {
        at(x2, y1)
    };
    // v(x2, y1) ≤ v(x1, y1) if x2 ≤ 0, and v(x2, y1) ≤ v(x2, y2) otherwise.
    let max = at(x1, y1).sup().max(at(x1, y2).sup()).max(at(x2, y2).sup());
    interval!(min.inf(), max).unwrap()
}

/// Returns whether W₀(x) is defined on `x`.
fn lambert_w_0_domain(x: Interval) -> Ternary {
    ge!(x, FRAC_M_ONE_E_RU)
}

/// Returns whether W₋₁(x) is defined on `x`.
fn lambert_w_m1_domain(x: Interval) -> Ternary {
    ge!(x, FRAC_M_ONE_E_RU) & lt!(x, 0.0)
}

/// Returns an enclosure of the minimum of f over `x`, where f is decreasing on (-∞, c]
/// and increasing on [c, +∞).
///
/// `f(x)` must return enclosures of f(x) and of the slope of f at x up to a positive factor,
/// and `min()` those of c and f(c). The latter is called only if the slopes are not enough.
fn min_unimodal(
    x: Interval,
    f: impl Fn(f64) -> (Interval, Interval),
    min: impl Fn() -> (Interval, Interval),
) -> Interval {
    let (a, b) = (x.inf(), x.sup());
    let (f_a, df_a) = f(a);
    if df_a.inf() > 0.0 {
        return f_a;
    }
    let (f_b, df_b) = f(b);
    if df_b.sup() < 0.0 {
        return f_b;
    }
    let (c, f_c) = min();
    if a >= c.sup() {
        f_a
    } else if b <= c.inf() {
        f_b
    } else {
        f_c
    }
}

/// Returns {`x`}, or a neighborhood of `x` in the extended real numbers if `x` = ±∞.
fn neighborhood(x: f64) -> Interval {
    if x == f64::NEG_INFINITY {
        N_INF_TO_MIN
    } else if x == f64::INFINITY {
        MAX_TO_INF
    } else {
        i(x)
    }
}

/// Returns an enclosure of Re(Wₖ(x + i y)) over k ∈ `k` ∩ ℤ and x + i y ∈ `x` + i `y`,
/// where `k` must be a result of [`branches`], and `y` ≥ 0.
///
/// Re(Wₖ(z)) is nondecreasing in k for k ≤ 0, and nonincreasing for k ≥ 0. To show this,
/// let φ = |arg(z) + 2 k π|, which is nonincreasing in k for k ≤ 0, and nondecreasing for k ≥ 0.
/// For a fixed |z|, Re(Wₖ(z)) is a function of φ for φ ≠ π, since W₋ₖ(conj(z)) = conj(Wₖ(z)).
/// It is nonincreasing, since its derivative is -|Im(w)| / |1 + w|^2 for w = Wₖ(z) (DLMF 4.13.4).
/// For φ = π, Wₖ(z) is W₀(-|z|) or W₋₁(-|z|), which are the limits from both sides,
/// and Re(W₋₁(-|z|)) ≤ Re(W₀(-|z|)).
fn re_lambert_w(k: Interval, x: Interval, y: Interval) -> Interval {
    unimodal_over(k, 0.0, true, |k| {
        if k.is_infinite() {
            N_INF_TO_MIN
        } else if k >= 0.0 {
            re_w(2 * (k as i64), x, y)
        } else {
            re_w(-2 * (k as i64) - 1, -x, y)
        }
    })
}

/// Returns an enclosure of u = Re(wₙ(x + i y)) over x + i y ∈ `x` + i `y`.
///
/// By the properties described in [`w`], u attains the minimum on the edge y = inf(`y`)
/// if inf(`x`) < 0, and on the edge x = inf(`x`) otherwise, and the maximum at one of the corners.
fn re_w(n: i64, x: Interval, y: Interval) -> Interval {
    let (x1, x2, y1, y2) = (x.inf(), x.sup(), y.inf(), y.sup());
    let at = |x0: f64, y0: f64| {
        if n > 0 && x0 == 0.0 && y0 == 0.0 {
            N_INF_TO_MIN
        } else if x0.abs().max(y0) == f64::INFINITY {
            MAX_TO_INF
        } else {
            w(n, x0, y0).0
        }
    };
    let min = if x1 < 0.0 {
        min_unimodal(
            x,
            |x| (at(x, y1), slopes(n, x, y1).0),
            || {
                let c = CriticalPoint::find(2 * n, Coord::Q, y1);
                (-c.p, c.u)
            },
        )
    } else if n > 0 {
        min_unimodal(
            y,
            |y| (at(x1, y), -slopes(n, x1, y).1),
            || {
                let c = CriticalPoint::find(2 * n - 1, Coord::Q, x1);
                (c.p, c.u)
            },
        )
    } else {
        at(x1, y1)
    };
    // u(x1, y1) ≤ u(x1, y2) if x1 < 0, and u(x1, y1) ≤ u(x2, y1) otherwise.
    let max = at(x1, y2).sup().max(at(x2, y1).sup()).max(at(x2, y2).sup());
    interval!(min.inf(), max).unwrap()
}

/// Returns enclosures of ∂u/∂x = ∂v/∂y and ∂v/∂x = -∂u/∂y at (`x`, `y`) up to a common positive
/// factor, where u + i v = wₙ(x + i y), or [-∞, +∞] if they are not available.
///
/// dw/dz = w / (z (1 + w)) for w = wₙ(z) (DLMF 4.13.4), so it is a positive multiple of
/// conj(z) (|w|^2 + w).
fn slopes(n: i64, x: f64, y: f64) -> (Interval, Interval) {
    if x.abs().max(y) == f64::INFINITY || x == 0.0 && y == 0.0 {
        return (Interval::ENTIRE, Interval::ENTIRE);
    }
    let (u, v) = w(n, x, y);
    let (x, y) = (i(x), i(y));
    let s = u.sqr() + v.sqr() + u;
    (x * s + y * v, x * v - y * s)
}

/// Returns enclosures of f(k, x + i y) over k ∈ `k` ∩ ℤ and x + i y ∈ `x` + i `y`,
/// where f(k, z) is Re(Wₖ(z)) or Im(Wₖ(z)), for y < 0 and for y ≥ 0. If `y` = {0} and `k` ≠ {0},
/// they are for x ≥ 0 and for x ≤ 0 instead, since Wₖ(0) is undefined for k ≠ 0.
///
/// `continuous` must be `false` unless f(k, z) is continuous across the branch cut. For y ≥ 0,
/// `above(k, x, y)` must return an enclosure of f(k, x + i y), and `below(k, x, y)`
/// of f(k, x - i y), or of its limit from below if x - i y is on the branch cut.
fn split_at_cut(
    k: DecInterval,
    x: DecInterval,
    y: DecInterval,
    continuous: bool,
    above: impl Fn(Interval, Interval, Interval) -> Interval,
    below: impl Fn(Interval, Interval, Interval) -> Interval,
) -> (DecInterval, Option<DecInterval>) {
    let dec = k.decoration().min(x.decoration()).min(y.decoration());
    let k0 = k.interval().unwrap();
    let k = branches(k0);
    let x = x.interval().unwrap();
    let y = y.interval().unwrap();
    if k.is_empty() {
        return (DecInterval::EMPTY, None);
    }
    let is_integer = k.is_singleton() && k == k0;

    let meets_cut = if k == ZERO {
        x.inf() <= FRAC_M_ONE_E_RD
    } else {
        x.inf() < 0.0
    };
    let dec = if !is_integer || k != ZERO && x.contains(0.0) && y.contains(0.0) {
        Decoration::Trv
    } else if !continuous && meets_cut && y.inf() < 0.0 && y.sup() >= 0.0 {
        Decoration::Def.min(dec)
    } else {
        Decoration::Dac.min(dec)
    };

    let above = |x: Interval| {
        let y = y.intersection(ZERO_TO_INF);
        let k = if x == ZERO && y == ZERO {
            // Wₖ(0) is defined only for k = 0.
            k.intersection(ZERO)
        } else {
            k
        };
        if k.is_empty() || x.is_empty() || y.is_empty() {
            Interval::EMPTY
        } else {
            above(k, x, y)
        }
    };
    let (z0, z1) = if k != ZERO && y == ZERO {
        (
            above(x.intersection(ZERO_TO_INF)),
            above(x.intersection(N_INF_TO_ZERO)),
        )
    } else if y.inf() < 0.0 {
        (below(k, x, (-y).intersection(ZERO_TO_INF)), above(x))
    } else {
        (Interval::EMPTY, above(x))
    };
    nonempty_pieces(z0, z1, dec)
}

/// Returns an enclosure of u + i v = wₙ(x + i y) as (u, v), where n ≥ 0, y ≥ 0,
/// and wₙ is defined for Im(z) ≥ 0 by:
///
///   wₙ(z) = | Wₖ(z)                if n = 2 k,
///           | conj(W₋ₖ(-conj(z)))  if n = 2 k - 1.
///
/// Every value of Wₖ is obtained from that of some wₙ, since W₋ₖ(conj(z)) = conj(Wₖ(z))
/// if z is not on the branch cut.
///
/// Let z = x + i y and w = u + i v. Then w e^w = (-1)^n z, v ≥ 0,
/// and v + arg(w) = arg(z) + n π. Differentiating the first equation gives
/// dw/dz = (-1)^n / (e^w (1 + w)) (DLMF 4.13.4), whose argument is -θ
/// for θ = v + arg(1 + w) - n π. Thus:
///
///   ∂u/∂x =  ∂v/∂y = |dw/dz| cos(θ),
///   ∂u/∂y = -∂v/∂x = |dw/dz| sin(θ).
///
/// If v = 0, then w is real and θ = 0. If v > 0 and θ = (m - 2 n + 1) π/2 for an integer m,
/// then arg(1 + w) = π/2 - τ for τ = v - m π/2, thus u = v tan(τ) - 1. Substituting u and
/// v = m π/2 + τ into z = (-1)^n w e^w gives, for v > 0 and the curves Cₘ defined
/// in [`CriticalPoint`]:
///
/// - θ = π/2 if and only if (x, y) = (-p, q) for a point of C₂ₙ.
/// - θ = 0 if and only if n ≥ 1 and (x, y) = (q, p) for a point of C₂ₙ₋₁.
/// - θ = -π/2 for no z, since y would be -q < 0.
/// - θ = π for no z, since arg(1 + w) < arg(w), thus θ < arg(z) ≤ π.
///
/// θ - arg(z) = arg(1 + w) - arg(w) → 0 as |z| → ∞, so by the continuity of θ, cos(θ) > 0
/// for x ≥ 0, and sin(θ) ≥ 0 for x ≤ 0. Therefore:
///
/// - For x ≥ 0, u is increasing in x, and v is increasing in y.
/// - For x ≤ 0, u is increasing in y, and v is decreasing in x.
/// - For x ≥ 0 and n = 0, u is increasing in y, and v is decreasing in x.
///
/// For x < 0, cos(θ) < 0 to the left of the curve (-p, q) for C₂ₙ, since θ → π as x → -∞.
/// For x > 0, sin(θ) < 0 below the curve (q, p) for C₂ₙ₋₁, since θ < arg(z) = 0 for y = 0
/// and v > 0. Therefore, in each of the remaining cases, the function is decreasing before
/// the following point and increasing after it. There is at most one such point, since p and q
/// are increasing along Cₘ.
///
/// - For x ≤ 0, u as a function of x: (-p, q) on C₂ₙ such that q = y.
/// - For x ≤ 0, v as a function of y: (-p, q) on C₂ₙ such that p = -x.
/// - For x ≥ 0 and n ≥ 1, u as a function of y: (q, p) on C₂ₙ₋₁ such that q = x.
/// - For x ≥ 0 and n ≥ 1, v as a function of x: (q, p) on C₂ₙ₋₁ such that p = y.
fn w(n: i64, x: f64, y: f64) -> (Interval, Interval) {
    use crate::arb::{Acb, Arb};
    thread_local! {
        static CACHE: Cache<(i64, f64, f64), (Interval, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (n, x, y), || {
        let (k, x) = if n % 2 == 0 {
            (n / 2, x)
        } else {
            (-(n + 1) / 2, -x)
        };
        let k: graphest_flint_sys::fmpz = k;
        let mut w = Acb::from_parts(Arb::from_interval(i(x)), Arb::from_interval(i(y)));
        unsafe {
            graphest_flint_sys::acb_lambertw(w.as_mut_ptr(), w.as_ptr(), &k, 0, ARB_PREC);
        }
        let v = w.imag().to_interval();
        let v = if n % 2 == 0 { v } else { -v };
        (w.real().to_interval(), v.max(ZERO))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arb_interval_set_ops::tests::iv,
        interval_set::{Branch, BranchMap},
    };
    use inari::dec_interval;

    /// Returns an enclosure of u + i v = Wₖ(x + i y) as [u, v].
    fn complex_lambert_w(k: Interval, x: Interval, y: Interval) -> [TupperIntervalSet; 2] {
        let k = TupperIntervalSet::from(DecInterval::new(k));
        let x = TupperIntervalSet::from(DecInterval::new(x));
        let y = TupperIntervalSet::from(DecInterval::new(y));
        let site = Some(Site::new(0));
        [ComplexPart::Re, ComplexPart::Im].map(|part| k.lambert_w_part(&x, &y, site, part))
    }

    #[test]
    fn complex_lambert_w_bounds() {
        const MAX: f64 = f64::MAX;

        let test = |k: Interval, x: Interval, y: Interval, re: Interval, im: Interval| {
            // W₋ₖ(conj(z)) = conj(Wₖ(z)) if z is not on the branch cut.
            for (k, y, im) in [(k, y, im), (-k, -y, -im)] {
                for (zs, expected) in complex_lambert_w(k, x, y).iter().zip([re, im]) {
                    assert_eq!(zs.len(), 1);
                    let z = zs.iter().next().unwrap().x;
                    let e = 1e-13 * expected.mag().min(MAX);
                    assert!(expected.subset(z), "{expected} ⊈ {z}");
                    assert!(z.subset(expected + iv(-e, e)), "{z} ⊈ {expected}");
                }
            }
        };

        // Re attains the minimum inside the edge y = 1.
        test(
            i(0.0),
            iv(-3.0, 2.0),
            iv(1.0, 2.0),
            iv(0.2642153434187231, 0.9816898512848026),
            iv(0.22072564954715956, 1.610213135169645),
        );
        // Im attains the minimum inside the edge x = -1.
        test(
            i(0.0),
            iv(-2.0, -1.0),
            iv(1.0, 10.0),
            iv(0.2727366598778101, 1.6340191463094993),
            iv(1.0164233272440295, 1.400916834978427),
        );
        // Im attains the minimum inside the edge y = 1.
        test(
            i(1.0),
            iv(1.0, 20.0),
            iv(1.0, 2.0),
            iv(-1.3428489407008042, 1.3479163494056396),
            iv(4.917142139730463, 5.654563302832609),
        );
        // Re attains the minimum inside the edge x = -1.
        test(
            i(-1.0),
            iv(-2.0, -1.0),
            iv(0.125, 2.0),
            iv(-0.49582896557642797, 0.15402915730321226),
            iv(-2.6171811456177725, -1.431662283467936),
        );

        // Im(W₁(x + i y)) → π + arg(x + i y) as x + i y → 0.
        test(
            i(1.0),
            iv(0.0, 1.0),
            iv(0.0, 1.0),
            iv(f64::NEG_INFINITY, -1.3428489407008044),
            iv(Interval::PI.sup(), 5.985834988966546),
        );

        test(
            i(0.0),
            iv(1.0, f64::INFINITY),
            iv(0.0, f64::INFINITY),
            iv(0.567143290409784, f64::INFINITY),
            iv(0.0, Interval::FRAC_PI_2.inf()),
        );
        test(
            i(0.0),
            iv(MAX, MAX),
            iv(MAX, MAX),
            iv(703.5731140622003, 703.5731140622003),
            iv(0.7842834489371957, 0.7842834489371957),
        );
        test(
            i(1.0),
            iv(5e-324, 5e-324),
            iv(5e-324, 5e-324),
            iv(-750.7145375188131, -750.7145375188131),
            iv(3.9322287504391453, 3.9322287504391453),
        );

        // Im(Wₖ(z)) attains the minimum at k = -2 and the maximum at k = 1.
        // Re(Wₖ(z)) attains the minimum at k = -2 and the maximum at k = 0.
        test(
            iv(-2.5, 1.5),
            i(1.0),
            i(1.0),
            iv(-1.9766483581895877, 0.6569660692304363),
            iv(-10.01531788605294, 5.247249374291401),
        );
        test(
            Interval::ENTIRE,
            i(1.0),
            i(1.0),
            iv(f64::NEG_INFINITY, 0.6569660692304363),
            Interval::ENTIRE,
        );
        test(
            i(f64::from(i32::MAX)),
            iv(1.0, 1.0),
            iv(1.0, 1.0),
            iv(-22.978866072963807, -22.978866072963807),
            iv(13493037697.453434, 13493037697.453434),
        );
    }

    #[test]
    fn complex_lambert_w_branches() {
        use Decoration::*;

        // Checks that the i-th interval in `zs` contains `expected[i]`, and that the intervals
        // are labeled as the branches 0 and 1 if there are two.
        fn test(zs: &TupperIntervalSet, expected: &[f64], dec: Decoration) {
            assert_eq!(zs.len(), expected.len());
            for (k, (z, &t)) in zs.iter().zip(expected).enumerate() {
                assert!(z.x.contains(t), "{t} ∉ {}", z.x);
                let g = BranchMap::new();
                let g = if expected.len() == 2 {
                    g.inserted(Site::new(0), Branch::new(k as u8))
                } else {
                    g
                };
                assert_eq!(z.g, g);
            }
            assert_eq!(zs.decoration(), dec);
        }

        // W₀(-1) and W₁(-1), and the limits of them from below.
        let (re_w0, im_w0) = (-0.31813150520476413, 1.3372357014306895);
        let (re_w1, im_w1) = (-2.062277729598284, 7.588631178472513);
        let (re_w1_below, im_w1_below) = (re_w0, im_w0);
        let x = iv(-1.01, -1.0);

        let [re, im] = complex_lambert_w(i(0.0), x, iv(-0.01, 0.01));
        test(&re, &[re_w0], Dac);
        test(&im, &[-im_w0, im_w0], Def);
        for y in [iv(0.0, 0.01), ZERO] {
            let [re, im] = complex_lambert_w(i(0.0), x, y);
            test(&re, &[re_w0], Dac);
            test(&im, &[im_w0], Dac);
        }

        let [re, im] = complex_lambert_w(i(1.0), x, iv(-0.01, 0.01));
        test(&re, &[re_w1_below, re_w1], Def);
        test(&im, &[im_w1_below, im_w1], Def);
        for y in [iv(0.0, 0.01), ZERO] {
            let [re, im] = complex_lambert_w(i(1.0), x, y);
            test(&re, &[re_w1], Dac);
            test(&im, &[im_w1], Dac);
        }

        // The decorations of the arguments are respected.
        let [k, x_trv, y] = [i(0.0), x, iv(-0.01, 0.01)]
            .map(|x| TupperIntervalSet::from(DecInterval::set_dec(x, Trv)));
        let im = k.lambert_w_part(&x_trv, &y, Some(Site::new(0)), ComplexPart::Im);
        test(&im, &[-im_w0, im_w0], Trv);

        // 4.375… is Im(W₁(1)).
        let [_, im] = complex_lambert_w(i(1.0), iv(-1.0, 1.0), ZERO);
        test(&im, &[4.375185153061898, im_w1], Trv);

        // Wₖ(0) is defined only for k = 0.
        for z in complex_lambert_w(i(0.0), ZERO, ZERO) {
            test(&z, &[0.0], Dac);
        }
        for z in complex_lambert_w(i(1.0), ZERO, ZERO) {
            test(&z, &[], Trv);
        }

        // Wₖ is defined only for k ∈ ℤ.
        for z in complex_lambert_w(iv(0.25, 0.75), ONE, ONE) {
            test(&z, &[], Trv);
        }
        for (z, w) in complex_lambert_w(iv(1.0, 1.5), x, ZERO)
            .iter()
            .zip([re_w1, im_w1])
        {
            test(z, &[w], Trv);
        }
    }

    #[test]
    fn lambert_w() {
        use Decoration::*;
        const RD: f64 = FRAC_M_ONE_E_RD;
        const RU: f64 = FRAC_M_ONE_E_RU;
        const INF: f64 = f64::INFINITY;
        const NEG_INF: f64 = f64::NEG_INFINITY;

        // (k, x, an interval that Wₖ(x) must contain or `None` for ∅, decoration)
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
            (1.0, (NEG_INF, INF), None, Trv),
            (0.5, (NEG_INF, INF), None, Trv),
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

        let k = TupperIntervalSet::from(DecInterval::new(iv(-1.0, 0.0)));
        let x = TupperIntervalSet::from(DecInterval::new(i(-0.2)));
        let ys = k.lambert_w(&x);
        assert_eq!(ys.len(), 2);
        assert!(ys.iter().any(|y| y.x.contains(-0.25917110181907377)));
        assert!(ys.iter().any(|y| y.x.contains(-2.5426413577735265)));
        assert_eq!(ys.decoration(), Trv);
    }
}
