use crate::{
    arb_interval_set_ops::{
        eval_until_accurate, monotone_over, ARB_PREC, MAX_TO_INF, N_INF_TO_MIN, N_INF_TO_ZERO, ONE,
        ZERO, ZERO_TO_INF,
    },
    interval_set::{Branch, BranchMap, Site, TupperInterval, TupperIntervalSet},
    interval_set_ops::{self, i},
};
use inari::{const_interval, interval, DecInterval, Decoration, Interval};
use itertools::Itertools;
use smallvec::{smallvec, SmallVec};
use std::{cell::OnceCell, iter::once};

// min_{x > 0} log Γ(x), rounded down.
const LN_GAMMA_MIN_RD: f64 = -0.12148629053584961;

impl TupperIntervalSet {
    pub fn beta(&self, rhs: &Self, site: Option<Site>) -> Self {
        let mut rs = Self::new();
        for x in self {
            for y in rhs {
                let Some(g) = x.g.union(y.g) else {
                    continue;
                };
                let dec = if is_pole_free(x.x) && is_pole_free(y.x) {
                    x.d.min(y.d)
                } else {
                    Decoration::Trv
                };
                let a_parts = split_at_gamma_pole(x.x);
                let b_parts = split_at_gamma_pole(y.x);
                // A site has two branches, which tell apart the parts of one of the arguments.
                let site = site.filter(|_| a_parts.len() == 2 || b_parts.len() == 2);
                for (ka, &a) in a_parts.iter().enumerate() {
                    for (kb, &b) in b_parts.iter().enumerate() {
                        let g = match site {
                            Some(site) => {
                                let k = if a_parts.len() == 2 { ka } else { kb };
                                g.inserted(site, Branch::new(k as u8))
                            }
                            _ => g,
                        };
                        let z = DecInterval::set_dec(beta_over(a, b), dec);
                        rs.insert(TupperInterval::new(z, g));
                    }
                }
            }
        }
        rs.normalize(false);
        rs
    }

    pub fn digamma(&self, site: Option<Site>) -> Self {
        self.polygamma_even_impl(arb_digamma_point, site)
    }

    pub fn gamma(&self, site: Option<Site>) -> Self {
        self.map_if_continuous(is_pole_free, gamma_off_poles)
            .unwrap_or_else(|| self.gamma_impl(site))
    }

    impl_arb_op!(
        ln_gamma(x),
        {
            let a = x.inf();
            let b = x.sup();
            // log Γ is decreasing on (0, argmin] and increasing on [argmin, +∞),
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

    pub fn polygamma(&self, rhs: &Self, site: Option<Site>) -> Self {
        let mut rs = Self::new();
        for n in self {
            assert!(
                n.x.is_singleton() && n.x.inf() >= 0.0 && n.x.inf() % 1.0 == 0.0,
                "`n` must be a nonnegative integer in `ψ(n, x)`"
            );
            let n_val = n.x.inf();
            let insert = |rs: &mut Self, y: Interval, d: Decoration, g: BranchMap| {
                if let Some(g) = n.g.union(g) {
                    rs.insert(TupperInterval::new(DecInterval::set_dec(y, n.d.min(d)), g));
                }
            };
            if n_val % 2.0 == 0.0 {
                // Like ψ, ψ^(n) is increasing on each interval between poles,
                // as ψ^(n+1)(x) = (n + 1)! ζ(n + 2, x) > 0 (DLMF 25.11.12, 25.11.1).
                let ys = if n_val == 0.0 {
                    rhs.digamma(site)
                } else {
                    rhs.polygamma_even_impl(|t| arb_polygamma_point(n_val, t), site)
                };
                for y in &ys {
                    insert(&mut rs, y.x, y.d, y.g);
                }
            } else {
                for x in rhs {
                    let d = if is_pole_free(x.x) {
                        x.d
                    } else {
                        Decoration::Trv
                    };
                    insert(&mut rs, polygamma_odd(n_val, x.x), d, x.g);
                }
            }
        }
        rs.normalize(false);
        rs
    }
}

/// Returns the parts of `x` divided at the pole of Γ in its interior, if `x` contains exactly
/// one pole of Γ and it is in the interior.
pub(crate) fn split_at_gamma_pole(x: Interval) -> SmallVec<[Interval; 2]> {
    let a = x.inf();
    let b = x.sup();
    let p = a.ceil();
    if a < p && p < b && p <= 0.0 && b.floor().min(0.0) == p {
        smallvec![interval!(a, p).unwrap(), interval!(p, b).unwrap()]
    } else {
        smallvec![x]
    }
}

/// Returns an enclosure of B over `a` × `b`, excluding the points where B is undefined.
pub(crate) fn beta_over(a: Interval, b: Interval) -> Interval {
    if a.is_empty() || b.is_empty() {
        return Interval::EMPTY;
    }
    if a.is_singleton() && b.is_singleton() {
        return arb_beta_point(a.inf(), b.inf());
    }
    let s = a + b;
    if !(is_pole_free(a) && is_pole_free(b) && is_pole_free(s)) {
        // B is unbounded near the poles of Γ(a) and Γ(b), except where they cancel out,
        // and changes its sign across the lines a + b ∈ {0, -1, -2, …}.
        return if let Some(m) = small_positive_integer(a) {
            beta_with_positive_integer(m, b)
        } else if let Some(m) = small_positive_integer(b) {
            beta_with_positive_integer(m, a)
        } else {
            beta_by_factors(a, b)
        };
    }

    // On a × b, B has a constant sign, and ∂B/∂a = B (ψ(a) - ψ(a + b)), and likewise for b.
    let positive =
        gamma_is_positive(a.inf()) == (gamma_is_positive(b.inf()) == gamma_is_positive(s.inf()));
    let psi_s = OnceCell::new();
    // Returns whether B is nondecreasing (`Some(true)`) or nonincreasing (`Some(false)`)
    // in the argument `x`, where `y` is the other argument.
    let increasing = |x: Interval, y: Interval| {
        if x.is_singleton() {
            return Some(true);
        }
        let nonnegative = if x.inf() > 0.0 && s.inf() > 0.0 || x.inf().floor() == s.inf().floor() {
            // x and x + y lie in the same interval between poles, on which ψ is increasing
            // (DLMF 5.15.1), so ψ(x) - ψ(x + y) has the opposite sign of y.
            y.sup() < 0.0
        } else {
            let d = digamma_over(x) - *psi_s.get_or_init(|| digamma_over(s));
            if d.inf() >= 0.0 {
                true
            } else if d.sup() <= 0.0 {
                false
            } else {
                return None;
            }
        };
        Some(nonnegative == positive)
    };
    if let (Some(inc_a), Some(inc_b)) = (increasing(a, b), increasing(b, a)) {
        let lo = beta_corner(
            if inc_a { a.inf() } else { a.sup() },
            if inc_b { b.inf() } else { b.sup() },
        );
        let hi = beta_corner(
            if inc_a { a.sup() } else { a.inf() },
            if inc_b { b.sup() } else { b.inf() },
        );
        return interval!(lo.inf(), hi.sup()).unwrap();
    }

    beta_by_factors(a, b)
}

/// Returns m if `x` = {m} for some integer m ∈ [1, 171], for which Γ(m) does not overflow.
fn small_positive_integer(x: Interval) -> Option<f64> {
    let m = x.inf();
    (x.is_singleton() && (1.0..=171.0).contains(&m) && m == m.floor()).then_some(m)
}

/// Returns an enclosure of B(`m`, x) over `x`, excluding the poles of Γ,
/// where `m` must be a positive integer.
fn beta_with_positive_integer(m: f64, x: Interval) -> Interval {
    // B(m, x) = Γ(m) / (x (x + 1) ⋯ (x + m - 1)) (DLMF 5.12.1, 5.2.5), whose poles
    // are only at x = 0, -1, …, -(m - 1), while those of Γ(x) at x = -m, -m - 1, … cancel out.
    let pochhammer = (0..m as u32).fold(ONE, |p, k| p * (x + i(k as f64)));
    arb_gamma(i(m)) / pochhammer
}

/// Returns an enclosure of ψ over `x`, which must be contained in (0, +∞]
/// or in (k, k + 1) for some integer k < 0.
fn digamma_over(x: Interval) -> Interval {
    // ψ is increasing on each of the intervals (DLMF 5.15.1).
    monotone_over(x, true, arb_digamma_point)
}

/// Returns an enclosure of B(`a`, `b`), or of its limit if `a` or `b` is +∞,
/// where `a` and `b` must not be poles of Γ.
fn beta_corner(a: f64, b: f64) -> Interval {
    // B(a, b) ~ Γ(b) a^(-b) as a → +∞ (DLMF 5.12.1, 5.11.12).
    let at_infinity = |b: f64| {
        if b > 0.0 {
            ZERO
        } else if gamma_is_positive(b) {
            MAX_TO_INF
        } else {
            N_INF_TO_MIN
        }
    };
    if a == f64::INFINITY {
        at_infinity(b)
    } else if b == f64::INFINITY {
        at_infinity(a)
    } else {
        arb_beta_point(a, b)
    }
}

/// Returns an enclosure of B(`a`, `b`) = Γ(`a`) Γ(`b`) / Γ(`a` + `b`), which is empty
/// if `a` or `b` is a pole of Γ.
fn arb_beta_point(a: f64, b: f64) -> Interval {
    use crate::arb::Arb;
    if !(is_pole_free(i(a)) && is_pole_free(i(b))) {
        return Interval::EMPTY;
    }
    let a = Arb::from_interval(i(a));
    let b = Arb::from_interval(i(b));
    let mut y = Arb::new();
    let mut t = Arb::new();
    eval_until_accurate(ARB_PREC, 16 * ARB_PREC, |prec| {
        unsafe {
            use graphest_flint_sys::{arb_add, arb_gamma, arb_mul, arb_rgamma};
            arb_add(t.as_mut_ptr(), a.as_ptr(), b.as_ptr(), prec);
            arb_rgamma(y.as_mut_ptr(), t.as_ptr(), prec);
            arb_gamma(t.as_mut_ptr(), a.as_ptr(), prec);
            arb_mul(y.as_mut_ptr(), y.as_ptr(), t.as_ptr(), prec);
            arb_gamma(t.as_mut_ptr(), b.as_ptr(), prec);
            arb_mul(y.as_mut_ptr(), y.as_ptr(), t.as_ptr(), prec);
        }
        y.to_interval()
    })
}

/// Returns an enclosure of Γ(a) Γ(b) / Γ(a + b) over `a` × `b`, excluding the poles of Γ.
fn beta_by_factors(a: Interval, b: Interval) -> Interval {
    let gamma = |x: Interval| ONE / rgamma_over(x);
    gamma(a) * gamma(b) * rgamma_over(a + b)
}

/// Returns an enclosure of 1/Γ over `x`.
pub(crate) fn rgamma_over(x: Interval) -> Interval {
    // The number of the cells between poles beyond which we give up.
    const MAX_CELLS: f64 = 8.0;
    let a = x.inf();
    let b = x.sup();
    // Below -2^52, every f64 number is an integer.
    if a < -4503599627370496.0 || b.min(0.0) - a > MAX_CELLS {
        return Interval::ENTIRE;
    }
    if a == b {
        return rgamma_on_cell(a, b);
    }
    // The poles of Γ in `x` divide it into cells.
    let poles = (a.ceil() as i64..=(b.floor().min(0.0) as i64)).map(|p| p as f64);
    once(a)
        .chain(poles)
        .chain(once(b))
        .dedup()
        .tuple_windows()
        .fold(Interval::EMPTY, |y, (u, v)| {
            y.convex_hull(rgamma_on_cell(u, v))
        })
}

/// Returns an enclosure of 1/Γ over [`u`, `v`], which must be contained in [0, +∞]
/// or in [k, k + 1] for some integer k < 0.
fn rgamma_on_cell(u: f64, v: f64) -> Interval {
    let left_pole = u <= 0.0 && u == u.floor();
    if u == v && left_pole {
        return ZERO;
    }
    if u >= 0.0 {
        let x = interval!(u, v).unwrap();
        return ONE / interval_set_ops::gamma_nonneg(x, |t| arb_gamma(i(t)));
    }
    let right_pole = v == u.floor() + 1.0;
    if !(left_pole || right_pole) {
        return ONE / gamma_off_poles(interval!(u, v).unwrap());
    }
    // |Γ| is decreasing where ψ < 0 and increasing where ψ > 0, and ψ is increasing
    // from -∞ to +∞ on (k, k + 1) (DLMF 5.15.1). So the minimum of |Γ| over [u, v] without
    // its poles is attained on [t0, t1], where t0 = u if u is not a pole and ψ(t0) ≤ 0 otherwise,
    // and t1 = v if v is not a pole and ψ(t1) ≥ 0 otherwise.
    // Moves `t` toward `pole` until `done` holds for ψ(t).
    let search = |mut t: f64, pole: f64, done: fn(Interval) -> bool| loop {
        if done(arb_digamma_point(t)) {
            return Some(t);
        }
        let next = (t + pole) / 2.0;
        if next == t || next == pole {
            return None;
        }
        t = next;
    };
    let mid = (u + v) / 2.0;
    let t0 = if left_pole {
        search(if right_pole { mid } else { v }, u, |p| p.sup() <= 0.0)
    } else {
        Some(u)
    };
    let t1 = if right_pole {
        search(if left_pole { mid } else { u }, v, |p| p.inf() >= 0.0)
    } else {
        Some(v)
    };
    let min_abs = match (t0, t1) {
        (Some(t0), Some(t1)) if t0 == t1 => arb_gamma(i(t0)).abs().inf(),
        (Some(t0), Some(t1)) => abs_gamma_neg_unit(t0, t1).inf(),
        // The search has reached the precision of f64 numbers.
        _ => 0.0,
    };
    let y = ONE / interval!(min_abs, f64::INFINITY).unwrap();
    if gamma_is_positive(u) {
        y
    } else {
        -y
    }
}

/// Returns an enclosure of ψ(`x`), or of its limit if `x` = +∞.
///
/// `x` must not be a pole or -∞.
fn arb_digamma_point(x: f64) -> Interval {
    use crate::arb::Arb;
    if x == f64::INFINITY {
        return MAX_TO_INF;
    }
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
    Interval::ENTIRE
);

/// Returns an enclosure of Γ(x), where `x` must be a subset of either (0, ∞)
/// or (k, k + 1) for some integer k < 0.
fn gamma_off_poles(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if a > 0.0 {
        // Over a ball, Arb bounds the variation of Γ by the radius times max |ψ|, which is loose
        // around the minimum point of Γ, whereas the endpoints give the exact range.
        interval_set_ops::gamma_nonneg(x, |t| arb_gamma(i(t)))
    } else {
        let positive = gamma_is_positive(a);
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
/// On (k, k + 1), log(|Γ|) is convex, and its derivative ψ is increasing from -∞ to +∞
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
    // The minimum of log(|Γ|) is at least the value at which its tangent lines at a and b
    // intersect, which is a tight bound if [a, b] is narrow. Otherwise, the reflection formula
    // gives a tighter one: |Γ(x)| = π / |sin(π x) Γ(1 - x)| ≥ π / max(1, Γ(1 - a)),
    // since 1 - x ∈ [1 - b, 1 - a], Γ ≤ 1 on [1, 2] and Γ is increasing on [2, +∞).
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

/// Returns an enclosure of log Γ(x).
///
/// `x` must be positive and finite.
fn arb_ln_gamma_point(x: f64) -> Interval {
    use crate::arb::Arb;
    // Arb loses precision near the zeros 1 and 2, e.g., it gives only 10 bits
    // of log Γ(1 + 2^-52) at 64-bit precision. So we retry with higher precision.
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

/// Returns an enclosure of ψ^(`n`) over `x`, excluding the poles, where `n` must be odd.
fn polygamma_odd(n: f64, x: Interval) -> Interval {
    // ψ^(n)(x) = n! ζ(n + 1, x) = n! ∑_{k=0}^∞ (x + k)^(-n-1) (DLMF 25.11.12, 25.11.1) is positive,
    // tends to +∞ at the poles, is decreasing on (0, +∞) and tends to 0 as x → +∞,
    // and is convex on (k, k + 1) for each integer k < 0.
    let a = x.inf();
    let b = x.sup();
    if x.is_empty() || x.is_singleton() && a <= 0.0 && a == a.floor() {
        return Interval::EMPTY;
    }

    let at = |t: f64| {
        if t <= 0.0 && t == t.floor() {
            MAX_TO_INF
        } else {
            arb_polygamma_point(n, t)
        }
    };
    let y_pos = if b > 0.0 {
        monotone_over(x.intersection(ZERO_TO_INF), false, at)
    } else {
        Interval::EMPTY
    };
    if a >= 0.0 {
        return y_pos;
    }
    // The negative part [a, c] of `x` spans (kl, kl + 1), …, (kr, kr + 1).
    let c = b.min(0.0);
    if c < -4503599627370496.0 {
        // Every f64 below -2^52 is an integer, at which ψ^(n) has a pole.
        // The lower bound given by `polygamma_odd_neg_unit_min` for k = c holds on (-∞, c).
        return interval!(polygamma_odd_neg_unit_min(n, c), f64::INFINITY).unwrap();
    }
    let kl = a.floor();
    let kr = c.ceil() - 1.0;
    let y_neg = if kl == kr {
        polygamma_odd_neg_unit(n, kl, a, c, at)
    } else {
        let y_left = if kr - kl == 1.0 {
            polygamma_odd_neg_unit(n, kl, a, kr, at)
        } else {
            // The lower bound given by `polygamma_odd_neg_unit_min` for k = kr - 1 holds on (kl, kr).
            interval!(polygamma_odd_neg_unit_min(n, kr - 1.0), f64::INFINITY).unwrap()
        };
        y_left.convex_hull(polygamma_odd_neg_unit(n, kr, kr, c, at))
    };
    y_neg.convex_hull(y_pos)
}

/// Returns an enclosure of ψ^(`n`) over [`a`, `b`] ⊆ [`k`, `k` + 1], excluding the poles,
/// where `n` must be odd, `k` must be a negative integer, and `at` must be as in [`monotone_over`].
fn polygamma_odd_neg_unit(
    n: f64,
    k: f64,
    a: f64,
    b: f64,
    at: impl Fn(f64) -> Interval,
) -> Interval {
    if a == b {
        return at(a);
    }
    let (ya, yb) = (at(a), at(b));
    // ψ^(n) is decreasing on (k, k + 1/2], since for u ∈ (0, 1/2],
    // ψ^(n+1)(k + u) = ψ^(n+1)(u) - ψ^(n+1)(1 - u) + ψ^(n+1)(1 - u - k) < 0,
    // by applying DLMF 5.15.5 repeatedly, as ψ^(n+1) is negative and increasing on (0, +∞).
    if b <= k + 0.5 {
        return interval!(yb.inf(), ya.sup()).unwrap();
    }
    // The derivative ψ^(n+1) is increasing on (k, k + 1), from -∞ to +∞.
    let da = if a == k {
        N_INF_TO_MIN
    } else {
        arb_polygamma_point(n + 1.0, a)
    };
    if da.inf() >= 0.0 {
        return interval!(ya.inf(), yb.sup()).unwrap();
    }
    let db = if b == k + 1.0 {
        MAX_TO_INF
    } else {
        arb_polygamma_point(n + 1.0, b)
    };
    if db.sup() <= 0.0 {
        return interval!(yb.inf(), ya.sup()).unwrap();
    }
    // If ψ^(n+1)(a) ≤ 0 ≤ ψ^(n+1)(b), the minimum is at least the value at which the tangent lines
    // at a and b intersect. Otherwise, ψ^(n) is monotone on [a, b], and the minimum is ya or yb.
    let t = (yb - ya + da * i(a) - db * i(b)) / (da - db);
    let min_tangent = ya + da * (t - i(a));
    let inf = [min_tangent, ya, yb]
        .into_iter()
        .map(|y| y.inf())
        .fold(f64::INFINITY, f64::min)
        .max(polygamma_odd_neg_unit_min(n, k));
    interval!(inf, ya.sup().max(yb.sup())).unwrap()
}

/// Returns a lower bound of ψ^(`n`) on (`k`, `k` + 1), which increases as `k` decreases,
/// where `n` must be odd and `k` must be a negative integer.
fn polygamma_odd_neg_unit_min(n: f64, k: f64) -> f64 {
    // For u ∈ (0, 1), ψ^(n)(k + u) = ψ^(n)(u) + ψ^(n)(1 - u) - ψ^(n)(1 - u - k),
    // by applying DLMF 5.15.5 repeatedly, which is at least 2 ψ^(n)(1/2) - ψ^(n)(-k),
    // since ψ^(n)(u) + ψ^(n)(1 - u) is convex and symmetric about u = 1/2,
    // and ψ^(n) is decreasing on (0, +∞), which also makes the bound increase as k decreases.
    arb_polygamma_sum(n, &[(2, 0, 0.5), (-1, 0, -k)]).inf()
}

/// Returns an enclosure of ψ^(`n`)(`x`), or of its limit 0 if `x` = +∞, where `n` must be
/// a positive integer.
///
/// `x` must not be a pole or -∞.
fn arb_polygamma_point(n: f64, x: f64) -> Interval {
    if x == f64::INFINITY {
        ZERO
    } else if x >= -32.0 {
        arb_polygamma_sum(n, &[(1, 0, x)])
    } else {
        // Arb takes time proportional to -x for x < 0, and gives, e.g., [-∞, +∞]
        // for ψ^(1)(-10^9 - 0.3) even at 1024 bits. So we use
        // ψ^(n)(x) = ψ^(n)(u) + (-1)^n (ψ^(n)(1 - x) - ψ^(n)(1 - u)), where u = x - ⌊x⌋,
        // by applying DLMF 5.15.5 repeatedly. u and 1 - u are exact.
        let u = x - x.floor();
        let s = if n % 2.0 == 0.0 { 1 } else { -1 };
        arb_polygamma_sum(n, &[(1, 0, u), (s, 1, -x), (-s, 0, 1.0 - u)])
    }
}

/// Returns an enclosure of ∑ c ψ^(`n`)(m + x) over (c, m, x) ∈ `terms`, where m + x is computed
/// in Arb.
fn arb_polygamma_sum(n: f64, terms: &[(i64, i64, f64)]) -> Interval {
    use crate::arb::{Acb, Arb};
    use graphest_flint_sys::{acb_add_si, acb_addmul_si, acb_polygamma, acb_zero};
    let acb = |x: f64| Acb::from(Arb::from_interval(i(x)));
    let n = acb(n);
    let xs = terms
        .iter()
        .map(|&(_, _, x)| acb(x))
        .collect::<SmallVec<[_; 3]>>();
    let mut y = Acb::new();
    let mut t = Acb::new();
    // As with ψ, Arb can lose precision near the poles and the zeros.
    eval_until_accurate(ARB_PREC, 16 * ARB_PREC, |prec| {
        unsafe {
            acb_zero(y.as_mut_ptr());
            for (&(c, m, _), x) in terms.iter().zip(&xs) {
                acb_add_si(t.as_mut_ptr(), x.as_ptr(), m, prec);
                acb_polygamma(t.as_mut_ptr(), n.as_ptr(), t.as_ptr(), prec);
                acb_addmul_si(y.as_mut_ptr(), t.as_ptr(), c, prec);
            }
        }
        y.real().to_interval()
    })
}

/// Returns `true` if `x` contains no pole of Γ, i.e., no non-positive integer.
pub(crate) fn is_pole_free(x: Interval) -> bool {
    x.inf() > 0.0 || x.inf().ceil() > x.sup().floor()
}

/// Returns `true` if `x` ≥ 0, or if Γ is positive on (⌊x⌋, ⌊x⌋ + 1).
fn gamma_is_positive(x: f64) -> bool {
    // Γ has the sign of (-1)^k on (k, k + 1) for k < 0.
    x > 0.0 || x.floor() % 2.0 == 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::{assert_tight, iv};
    use inari::*;

    #[test]
    fn beta() {
        let beta = |a0: f64, a1: f64, b0: f64, b1: f64| {
            let a = TupperIntervalSet::from(dec_interval!(a0, a1).unwrap());
            let b = TupperIntervalSet::from(dec_interval!(b0, b1).unwrap());
            a.beta(&b, None)
        };
        let single = |y: TupperIntervalSet| y.into_iter().exactly_one().unwrap();

        // B is monotone in each argument over these boxes, so it attains the extrema at corners.
        let cases = [
            ((1.0, 2.0, 1.0, 2.0), (0.16666666666666666, 1.0)),
            (
                (0.1, 10.0, 0.1, 1.0),
                (0.09999999999999999, 19.714639489050164),
            ),
            ((1.0, 1e300, 1.0, 2.0), (0.0, 1.0)),
            (
                (-0.9, -0.6, 0.5, 0.5),
                (0.6131823300676467, 5.0324831000958925),
            ),
            (
                (-0.25, -0.2, -0.3, -0.25),
                (-7.944932873515235, -5.92684041393949),
            ),
        ];
        for ((a0, a1, b0, b1), (inf, sup)) in cases {
            let y = single(beta(a0, a1, b0, b1));
            assert_tight(y.x, inf, sup);
            assert_eq!(y.d, Decoration::Com);
        }

        // B changes its sign across the lines a + b ∈ {0, -1, -2, …} in these boxes.
        for (a0, a1, b0, b1) in [
            (-0.9, -0.1, 0.3, 0.4),
            (0.5, 3.0, -0.8, -0.3),
            (-2.7, -2.2, 0.4, 0.6),
            (-1.9, -1.1, -0.9, -0.2),
        ] {
            let y = single(beta(a0, a1, b0, b1)).x;
            for i in 0..=8 {
                for j in 0..=8 {
                    let a = a0 + (a1 - a0) * i as f64 / 8.0;
                    let b = b0 + (b1 - b0) * j as f64 / 8.0;
                    assert!(arb_beta_point(a, b).subset(y), "{y:?} ∌ B({a}, {b})");
                }
            }
        }

        // The box contains a pole of Γ(a).
        let y = beta(-0.001, 0.001, 0.5, 0.51);
        assert_eq!(y.decoration(), Decoration::Trv);
        let (y0, y1) = y.iter().map(|y| y.x).collect_tuple().unwrap();
        assert_eq!(y0.inf(), f64::NEG_INFINITY);
        assert!(arb_beta_point(-0.001, 0.5).subset(y0));
        assert_eq!(y1.sup(), f64::INFINITY);
        assert!(arb_beta_point(0.001, 0.5).subset(y1));

        // B is undefined at the poles of Γ(a).
        for a in [-1.0, -0.0, 0.0] {
            let y = beta(a, a, 0.5, 0.6);
            assert_eq!(y.decoration(), Decoration::Trv);
            assert!(y.iter().all(|y| y.x.is_empty()));
        }

        // A box that contains a pole is divided into the parts on either side,
        // which are told apart by the branches of the site.
        let a = TupperIntervalSet::from(dec_interval!(-0.001, 0.001).unwrap());
        let b = TupperIntervalSet::from(dec_interval!(0.5, 0.51).unwrap());
        let site = Site::new(0);
        let gs = a
            .beta(&b, Some(site))
            .iter()
            .map(|y| y.g)
            .collect::<Vec<_>>();
        assert_eq!(
            gs,
            [0, 1].map(|k| BranchMap::new().inserted(site, Branch::new(k)))
        );

        // B is monotone in a for a constant b, even where ∂B/∂b = B (ψ(b) - ψ(a + b))
        // changes its sign, and Γ overflows.
        let (a0, a1) = (-180.373, -180.363);
        let y = single(beta(a0, a1, 0.5, 0.5));
        assert_eq!(
            y.x,
            arb_beta_point(a0, 0.5).convex_hull(arb_beta_point(a1, 0.5))
        );

        // B(a, ·) has a critical point at b = 1/2, where ψ(b) = ψ(a + b).
        let (a, b0, b1) = (-2.23022998465706, 0.499, 0.501);
        let y = single(beta(a, a, b0, b1)).x;
        for k in 0..=100 {
            let z = arb_beta_point(a, b0 + (b1 - b0) * k as f64 / 100.0);
            assert!(z.subset(y), "{y:?} {z:?}");
        }

        // For a positive integer a, the poles of Γ(b) at b = -a, -a - 1, … cancel out.
        for (a, b0, b1) in [
            (1.0, -2.001, -1.999),
            (2.0, -3.01, -2.99),
            (3.0, -5.5, -3.5),
        ] {
            let y = beta(a, a, b0, b1);
            assert_eq!(y.decoration(), Decoration::Trv);
            assert!(y.iter().all(|y| y.x.is_common_interval()), "{y:?}");
            for k in 1..8 {
                let b = b0 + (b1 - b0) * k as f64 / 8.0;
                let z = arb_beta_point(a, b);
                assert!(y.iter().any(|y| z.subset(y.x)), "{y:?} ∌ B({a}, {b})");
            }
        }
        // B(2, b) = 1 / (b (b + 1)) has a pole at b = -1.
        let y = beta(-1.01, -0.99, 2.0, 2.0);
        assert!(y.iter().any(|y| y.x.sup() == f64::INFINITY), "{y:?}");

        // |Γ| underflows in these boxes.
        for (a0, a1, b0, b1) in [
            (-200.0, -199.5, 0.5, 0.5),
            (-0.5, 0.5, -200.0, -199.5),
            (-2251799813685248.0, -2251799813685247.0, 0.5, 0.5),
        ] {
            let y = beta(a0, a1, b0, b1);
            assert_eq!(y.decoration(), Decoration::Trv);
            for k in 1..8 {
                let a = a0 + (a1 - a0) * k as f64 / 8.0;
                let b = b0 + (b1 - b0) * k as f64 / 8.0;
                let z = arb_beta_point(a, b);
                assert!(y.iter().any(|y| z.subset(y.x)), "{y:?} ∌ B({a}, {b})");
            }
        }
    }

    #[test]
    fn beta_point() {
        // (a, b, the tightest enclosure of B(a, b))
        let cases: [(f64, f64, f64, f64); 10] = [
            (2.0, 3.0, 0.08333333333333333, 0.08333333333333334),
            (0.5, 0.5, 3.141592653589793, 3.1415926535897936),
            (1.5, -0.5, -3.1415926535897936, -3.141592653589793),
            (-2.5, -1.3, -10.500594188707375, -10.500594188707373),
            (0.3, -2.7, 2.5138295147633016, 2.513829514763302),
            (100.0, 100.0, 2.2087606931995024e-61, 2.2087606931995027e-61),
            (1e-10, 1.0, 9999999999.999998, 10000000000.0),
            (
                -0.9999999999990905,
                0.5,
                549755813888.1931,
                549755813888.1932,
            ),
            (
                -0.4999999990686774,
                0.5,
                -5.8516723204132085e-9,
                -5.851672320413208e-9,
            ),
            (-20.5, 0.3, 0.7069269370551473, 0.7069269370551474),
        ];
        for (a, b, inf, sup) in cases {
            assert_tight(arb_beta_point(a, b), inf, sup);
        }

        // a + b is a pole of Γ.
        assert_eq!(arb_beta_point(-0.5, 0.5), ZERO);
        assert_eq!(arb_beta_point(-1.5, -2.5), ZERO);

        // a or b is a pole of Γ, including the points where B has no limit.
        for (a, b) in [(-1.0, 2.5), (0.0, -0.5), (-1.0, 1.0), (-2.0, -2.0)] {
            assert!(arb_beta_point(a, b).is_empty());
        }
    }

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
        // (x, the tightest enclosure of log Γ(x))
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
        // Checks that log Γ([a, b]) contains `inner` and is contained in `outer`.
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

    #[test]
    fn polygamma() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;
        let eval = |n: f64, (x0, x1): (f64, f64)| {
            let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
            n.polygamma(
                &TupperIntervalSet::from(dec_interval!(x0, x1).unwrap()),
                None,
            )
        };
        // Checks that the result is a single interval with decoration `d` that contains `inner`,
        // the exact range rounded outward, and exceeds it by at most 4 ulps at each endpoint.
        let check = |n: f64, x: (f64, f64), inner: Interval, d: Decoration| {
            let y = eval(n, x).into_iter().exactly_one().unwrap();
            assert_tight(y.x, inner.inf(), inner.sup());
            assert_eq!(y.d, d);
        };

        // ψ^(0) = ψ.
        for x in [
            (-2.5, -2.5),
            (-1.75, -1.25),
            (0.5, 2.0),
            (1.0, INF),
            (-1.5, -0.5),
        ] {
            let x_set = TupperIntervalSet::from(dec_interval!(x.0, x.1).unwrap());
            assert_eq!(eval(0.0, x), x_set.digamma(None));
        }

        check(
            1.0,
            (0.5, 0.5),
            const_interval!(4.934802200544679, 4.93480220054468),
            Com,
        );
        check(
            2.0,
            (2.5, 2.5),
            const_interval!(-0.23620405164172742, -0.2362040516417274),
            Com,
        );
        check(
            3.0,
            (-2.5, -2.5),
            const_interval!(194.74787621918762, 194.74787621918765),
            Com,
        );
        check(
            4.0,
            (-0.5, -0.5),
            const_interval!(-3.4742498266672253, -3.474249826667225),
            Com,
        );
        check(
            1.0,
            (1e10, 1e10),
            const_interval!(1.0000000000499999e-10, 1.00000000005e-10),
            Com,
        );

        // ψ^(n) tends to 0 as x → +∞.
        check(
            1.0,
            (1.0, INF),
            const_interval!(0.0, 1.6449340668482266),
            Dac,
        );
        check(
            2.0,
            (1.0, INF),
            const_interval!(-2.404113806319189, 0.0),
            Dac,
        );

        // For even n, ψ^(n) is increasing between poles.
        check(
            2.0,
            (-1.75, -1.25),
            const_interval!(-124.21382135423059, 123.72136678366236),
            Com,
        );
        let ys = eval(2.0, (-1.25, -0.75));
        assert_eq!(ys.len(), 2);
        assert_eq!(ys.decoration(), Trv);
        let ys = ys
            .iter()
            .map(|y| y.x)
            .sorted_by(|x, y| x.inf().total_cmp(&y.inf()));
        for (y, inner) in ys.zip([
            const_interval!(-INF, -124.58699919679617),
            const_interval!(123.72136678366235, INF),
        ]) {
            assert_tight(y, inner.inf(), inner.sup());
        }

        // For odd n, ψ^(n) is convex between negative poles. On (-2, -1), ψ^(1) attains
        // the minimum 9.3791… at about -1.4988, and ψ^(3) attains 194.59… at about -1.49998.
        // The lower ends come from the tangent lines at the ends of each box or from
        // `polygamma_odd_neg_unit_min`, and are not tight.
        for (n, x, (inf_lo, min), sup) in [
            (
                1.0,
                (-1.5, -1.25),
                (9.3, 9.379103290698263),
                19.181879647671607,
            ),
            (
                1.0,
                (-1.5, -1.49),
                (9.378, 9.379103290698263),
                9.386620678596516,
            ),
            (
                3.0,
                (-1.75, -1.25),
                (194.0, 194.59427301917864),
                1558.3848404165497,
            ),
        ] {
            let y = eval(n, x).into_iter().exactly_one().unwrap();
            let sup_max = (0..4).fold(sup, |s: f64, _| s.next_up());
            assert!(inf_lo < y.x.inf() && y.x.inf() <= min, "{y:?}");
            assert!(sup <= y.x.sup() && y.x.sup() <= sup_max, "{y:?}");
            assert_eq!(y.d, Com);
        }

        // For x < -32, ψ^(n)(x) is computed from values at positive arguments (DLMF 5.15.5).
        check(
            1.0,
            (-1000000000.3, -1000000000.3),
            const_interval!(15.079416984233086, 15.079416984233088),
            Com,
        );

        // Every f64 below -2^52 is a pole, and the minima of ψ^(1) between poles tend to π²
        // from below as x → -∞.
        let y = eval(1.0, (-1e300, -1e299))
            .into_iter()
            .exactly_one()
            .unwrap();
        assert!(y.x.inf() > 9.8696 && y.x.inf() <= 9.86960440108936, "{y:?}");
        assert!(y.x.sup() == INF && y.d == Trv, "{y:?}");

        // ψ^(1001) exceeds f64::MAX on (-2, -1).
        let y = eval(1001.0, (-2.0, -1.0))
            .into_iter()
            .exactly_one()
            .unwrap();
        assert!(y.x == const_interval!(f64::MAX, INF) && y.d == Trv, "{y:?}");

        // The poles.
        check(
            1.0,
            (-1.5, -0.5),
            const_interval!(8.934802200544679, INF),
            Trv,
        );
        // Each box contains the minimum of ψ^(1) on (k, k + 1) and a pole at its end, where
        // the minima for k = -1, -2 and -11 are 8.9330…, 9.3791… and 9.7787…, and their lower
        // bounds are 8.2246…, 9.2246… and 9.7744….
        for (x, bound, min) in [
            ((-1000.5, -0.4), 8.2246, 8.933026591184719),
            ((-1.75, -1.0), 9.2246, 9.379103290698263),
            ((-INF, -10.0), 9.7744, 9.778757565238534),
        ] {
            let y = eval(1.0, x).into_iter().exactly_one().unwrap();
            assert!(y.x.inf() > bound && y.x.inf() <= min, "{y:?}");
            assert!(y.x.sup() == INF && y.d == Trv, "{y:?}");
        }
        for n in [0.0, 1.0, 2.0] {
            let y = eval(n, (-1.0, -1.0));
            assert!(y.is_empty() && y.decoration() == Trv, "{y:?}");
        }
    }
}
