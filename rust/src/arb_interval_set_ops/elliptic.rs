use crate::{
    arb_interval_set_ops::{
        cached, eval_until_accurate, hyperbolic::asinh, integrals::find_zero, monotone_on_box,
        monotone_over, odd_from_nonneg, trig::atan2, Cache, ARB_PREC, MAX_TO_INF, N_INF_TO_MIN,
        N_INF_TO_ONE, N_INF_TO_ZERO, ONE, ONE_HALF, ONE_TO_INF, ZERO, ZERO_TO_INF,
    },
    ast::BinaryComplexOp,
    interval_set::TupperIntervalSet,
    interval_set_ops::i,
    Ternary,
};
use inari::{const_interval, interval, Interval};
use std::{cell::RefCell, f64::consts::PI};

const FRAC_PI_2_RD: f64 = 1.5707963267948966; // π/2, rounded down.

impl TupperIntervalSet {
    impl_arb_op!(
        elliptic_e(x),
        // E is decreasing on (-∞, 1]: E'(m) = (E(m) - K(m))/(2m) < 0 (DLMF 19.4.1 with m = k²),
        // where E(1) = 1.
        monotone_over(x.intersection(N_INF_TO_ONE), false, |m| {
            if m == f64::NEG_INFINITY {
                MAX_TO_INF
            } else if m == 1.0 {
                ONE
            } else {
                elliptic_e_point(m)
            }
        }),
        le!(x, 1.0)
    );

    impl_arb_op!(
        elliptic_e_inc(phi, m),
        odd_from_nonneg(phi, |phi| elliptic_e_inc_nonneg(phi, m)),
        elliptic_inc_domain(phi, m, EllipticIntegralKind::Second)
    );

    impl_arb_op!(
        elliptic_f_inc(phi, m),
        odd_from_nonneg(phi, |phi| elliptic_f_nonneg(phi, m)),
        elliptic_inc_domain(phi, m, EllipticIntegralKind::First)
    );

    impl_arb_op!(
        elliptic_k(x),
        {
            let b = x.sup();
            // Evaluating over the ball takes one Arb call instead of two and is about as tight
            // as evaluating at the endpoints, unless the ball, whose radius is rounded up,
            // gets close to the singularity at 1.
            if x.wid() < 1.0 - b {
                arb_elliptic_k(x)
            } else {
                // K is increasing on (-∞, 1): K'(m) = (E(m) - (1 - m) K(m))/(2m(1 - m)) > 0
                // (DLMF 19.4.1 with m = k²), and K(m) → 0 as m → -∞ and +∞ as m → 1⁻.
                monotone_over(x, true, |m| {
                    if m == f64::NEG_INFINITY {
                        ZERO
                    } else if m >= 1.0 {
                        MAX_TO_INF
                    } else {
                        arb_elliptic_k(i(m))
                    }
                })
            }
        },
        lt!(x, 1.0)
    );

    impl_arb_op!(
        elliptic_pi(n, m),
        {
            let m = m.intersection(N_INF_TO_ONE);
            [
                elliptic_pi_complete_below_1(n.intersection(N_INF_TO_ONE), m),
                elliptic_pi_complete_above_1(n.intersection(ONE_TO_INF), m),
            ]
        },
        elliptic_pi_complete_domain(n, m)
    );

    impl_arb_op!(
        elliptic_pi_inc(n, phi, m),
        {
            let on = |n| odd_from_nonneg(phi, |phi| elliptic_pi_nonneg(n, phi, m));
            let n_above_1 = n.intersection(ONE_TO_INF);
            if n.inf() < 1.0
                && n.sup() > 1.0
                && phi.mag() >= elliptic_pi_first_pole(n_above_1).inf()
            {
                [on(n.intersection(N_INF_TO_ONE)), on(n_above_1)]
            } else {
                [on(n), Interval::EMPTY]
            }
        },
        elliptic_inc_domain(phi, m, EllipticIntegralKind::Third(n))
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

/// Returns an enclosure of E(φ | m), where φ ≥ 0.
fn elliptic_e_inc_point(phi: f64, m: f64) -> Interval {
    if phi == 0.0 {
        ZERO
    } else if phi == f64::INFINITY || m == f64::NEG_INFINITY {
        // E(φ | m) → +∞ as φ → +∞, and as m → -∞ for φ > 0.
        MAX_TO_INF
    } else {
        acb_elliptic_inc(phi, m, EllipticIntegralKind::Second)
    }
}

/// Returns an enclosure of E(φ | m) over the part of `phi` × `m` where it is defined,
/// where `phi` ⊆ [0, +∞].
fn elliptic_e_inc_nonneg(phi: Interval, m: Interval) -> Interval {
    use Ternary::*;
    let dom = |phi, m| elliptic_inc_point_domain(phi, m, EllipticIntegralKind::Second);
    let a = phi.inf();
    let b = phi.sup();
    let c = m.inf();
    let d = m.sup();
    if dom(a, c) == False {
        return Interval::EMPTY;
    }
    if a == b && c == d {
        return elliptic_e_inc_point(a, c);
    }
    // E(φ | m) is increasing in φ, since ∂E/∂φ = √(1 - m sin²φ) ≥ 0, and decreasing in m,
    // since ∂E/∂m = -∫₀^φ sin²θ/(2√(1 - m sin²θ)) dθ. It is defined for m ≤ μ(φ), where μ is
    // nonincreasing, and E(φ | μ(φ)) is increasing in φ. So E attains the infimum at
    // (a, min(d, μ(a))) and the supremum at (φ', c), where φ' is the largest φ ≤ b with μ(φ) ≥ c.
    // Where the domain test is uncertain, both candidates are taken.
    let inf_d = (dom(a, d) != False).then(|| elliptic_e_inc_point(a, d).inf());
    let inf_mu =
        (dom(a, d) != True).then(|| elliptic_inc_at_max_m(a, EllipticIntegralKind::Second).inf());
    let sup_b = (dom(b, c) != False).then(|| elliptic_e_inc_point(b, c).sup());
    let sup_mu =
        (dom(b, c) != True).then(|| elliptic_inc_at_max_phi(c, EllipticIntegralKind::Second).sup());
    let inf = inf_d
        .into_iter()
        .chain(inf_mu)
        .fold(f64::INFINITY, f64::min);
    let sup = sup_b
        .into_iter()
        .chain(sup_mu)
        .fold(f64::NEG_INFINITY, f64::max);
    // The bounds are valid if E is defined somewhere on the box, so inf > sup implies that it is not.
    interval!(inf, sup).unwrap_or(Interval::EMPTY)
}

/// Returns an enclosure of F(φ | m), where φ ≥ 0.
fn elliptic_f_point(phi: f64, m: f64) -> Interval {
    if phi == 0.0 {
        ZERO
    } else if phi == f64::INFINITY {
        // F(φ | m) → +∞ as φ → +∞.
        MAX_TO_INF
    } else if m == f64::NEG_INFINITY {
        // F(φ | m) → 0 as m → -∞.
        ZERO
    } else {
        acb_elliptic_inc(phi, m, EllipticIntegralKind::First)
    }
}

/// Returns an enclosure of F(φ | m) over the part of `phi` × `m` where it is defined,
/// where `phi` ⊆ [0, +∞].
fn elliptic_f_nonneg(phi: Interval, m: Interval) -> Interval {
    use Ternary::*;
    let dom = |phi, m| elliptic_inc_point_domain(phi, m, EllipticIntegralKind::First);
    let a = phi.inf();
    let b = phi.sup();
    let c = m.inf();
    let d = m.sup();
    if dom(a, c) == False {
        return Interval::EMPTY;
    }
    if a == b && c == d {
        return elliptic_f_point(a, c);
    }
    // F(φ | m) is increasing in φ, since ∂F/∂φ = 1/√(1 - m sin²φ) > 0, and in m,
    // since ∂F/∂m = ∫₀^φ sin²θ/(2(1 - m sin²θ)^(3/2)) dθ. It is defined for m ≤ μ(φ), or m < μ(φ) = 1
    // for φ ≥ π/2, where μ is nonincreasing, and F(φ | μ(φ)), or its limit, is increasing in φ.
    // So F attains the infimum at (a, c) and the supremum at (φ', min(d, μ(φ'))),
    // where φ' is the largest φ ≤ b with μ(φ) ≥ c.
    // Where the domain test is uncertain, all candidates are taken.
    let inf = elliptic_f_point(a, c).inf();
    let sup_d = (dom(b, d) != False).then(|| elliptic_f_point(b, d).sup());
    let sup_mu_b = (dom(b, d) != True && dom(b, c) != False)
        .then(|| elliptic_inc_at_max_m(b, EllipticIntegralKind::First).sup());
    let sup_mu_c =
        (dom(b, c) != True).then(|| elliptic_inc_at_max_phi(c, EllipticIntegralKind::First).sup());
    let sup = sup_d
        .into_iter()
        .chain(sup_mu_b)
        .chain(sup_mu_c)
        .fold(f64::NEG_INFINITY, f64::max);
    // The bounds are valid if F is defined somewhere on the box, so inf > sup implies that it is not.
    interval!(inf, sup).unwrap_or(Interval::EMPTY)
}

/// Returns an enclosure of Π(n; φ | m), where n ∈ `n` and φ ≥ 0.
fn elliptic_pi_point(n: Interval, phi: f64, m: f64) -> Interval {
    if phi == 0.0 || m == f64::NEG_INFINITY {
        // Π(n; φ | m) → 0 as m → -∞.
        ZERO
    } else if phi == f64::INFINITY {
        // Π(n; φ | m) → +∞ as φ → +∞ for n < 1.
        if n.sup() < 1.0 {
            MAX_TO_INF
        } else {
            Interval::ENTIRE
        }
    } else if n == ONE && phi > FRAC_PI_2_RD {
        // Π(n; φ | m) → +∞ as n → 1⁻ for φ ≥ π/2.
        MAX_TO_INF
    } else {
        acb_elliptic_inc(phi, m, EllipticIntegralKind::Third(n))
    }
}

/// Returns an enclosure of Π(n; φ | m) over the part of `n` × `phi` × `m` where it is defined,
/// where `phi` ⊆ [0, +∞]. If `n` contains 1 in its interior, 1 - n sin²φ must be positive
/// on `n` × `phi`.
fn elliptic_pi_nonneg(n: Interval, phi: Interval, m: Interval) -> Interval {
    let a = phi.inf();
    let b = phi.sup();
    let c = m.inf();
    let d = m.sup();
    if elliptic_inc_point_domain(a, c, EllipticIntegralKind::Third(n)) == Ternary::False {
        return Interval::EMPTY;
    }
    // The enclosure of an inexact constant n is treated as a point, since the enclosure of Π
    // for a range of n can be much looser if φ is above the pole.
    if a == b && c == d && is_narrow(n) {
        return elliptic_pi_point(n, a, c);
    }
    if n.inf() < 1.0 || b < elliptic_pi_first_pole(n).inf() {
        elliptic_pi_increasing(n, a, b, c, d)
    } else if n == ONE {
        let y = elliptic_pi_increasing(n, a, b.min(FRAC_PI_2_RD), c, d);
        if b > FRAC_PI_2_RD && c <= 1.0 {
            // Π(1; φ | m) → +∞ as φ → π/2⁻ for m ≤ 1.
            y.convex_hull(MAX_TO_INF)
        } else {
            y
        }
    } else if phi.wid() >= PI {
        // `phi` contains a pole at which Π tends to +∞ and one at which it tends to -∞,
        // between which Π takes all real values.
        Interval::ENTIRE
    } else if c < d {
        let [mu_a, mu_b] = [a, b].map(elliptic_max_m);
        let on_boundary = if a > FRAC_PI_2_RD && d >= 1.0 {
            // Π(n; φ | m) → -∞ as m → 1⁻ for φ ≥ π/2.
            N_INF_TO_MIN
        } else {
            interval!(c.max(mu_b.inf()), d.min(mu_a.sup()))
                .map_or(Interval::EMPTY, |m| elliptic_pi_at_max_phi(n, m))
        };
        let m = interval!(c, d.min(mu_a.inf()).max(c)).unwrap();
        elliptic_pi_over_m(phi, m, on_boundary, |m| elliptic_pi_nonneg(n, phi, m))
    } else {
        // Since the integrand has period π, Π(n; jπ + r | m) = 2j Π(n | m) + Π(n; r | m).
        // So `phi`, which contains at most one of the points (j + 1/2)π, is divided at it,
        // and each part is reduced to |r| ≤ π/2, up to rounding.
        let j = |phi: f64| {
            if phi <= FRAC_PI_2_RD {
                0.0
            } else {
                (phi / PI).round()
            }
        };
        let ja = j(a);
        let jb = j(b);
        if ja == jb {
            elliptic_pi_reduced(n, ja, phi, c)
        } else {
            let s = (i(ja) + i(0.5)) * Interval::PI;
            elliptic_pi_reduced(n, ja, interval!(a, s.sup().max(a)).unwrap(), c).convex_hull(
                elliptic_pi_reduced(n, jb, interval!(s.inf().min(b), b).unwrap(), c),
            )
        }
    }
}

/// Returns an enclosure of Π(n; φ | m) over the part of `n` × [`a`, `b`] × [`c`, `d`] where it is
/// defined, where `a` ≥ 0, and 1 - n sin²θ ≥ 0 for n ∈ `n` and θ ∈ [0, `b`].
fn elliptic_pi_increasing(n: Interval, a: f64, b: f64, c: f64, d: f64) -> Interval {
    use Ternary::*;
    let kind = EllipticIntegralKind::Third(n);
    let dom = |phi, m| elliptic_inc_point_domain(phi, m, kind);
    if dom(a, c) == False {
        return Interval::EMPTY;
    }
    // Π(n; φ | m) is increasing in n, φ, and m, as the integrand and its derivatives in n and m
    // are positive, and tends to 0 as n → -∞. So for each n, it attains the infimum at (a, c),
    // and the supremum at (b, d) or on the boundary of the domain m = μ(φ) for m ∈ [μ(b), μ(a)],
    // where μ is as in `elliptic_max_m`.
    let inf = if n.inf() == f64::NEG_INFINITY {
        0.0
    } else {
        elliptic_pi_point(i(n.inf()), a, c).inf()
    };
    let sup_d = (dom(b, d) != False).then(|| elliptic_pi_point(i(n.sup()), b, d).sup());
    let sup_boundary = (dom(b, d) != True)
        .then(|| {
            interval!(
                c.max(elliptic_max_m(b).inf()),
                d.min(elliptic_max_m(a).sup())
            )
            .ok()
            .map(|m| elliptic_pi_at_max_phi(n, m).sup())
        })
        .flatten();
    let sup = sup_d
        .into_iter()
        .chain(sup_boundary)
        .fold(f64::NEG_INFINITY, f64::max);
    // The bounds are valid if Π is defined somewhere on the box, so inf > sup implies that it is not.
    interval!(inf, sup).unwrap_or(Interval::EMPTY)
}

/// Returns an enclosure of Π(n; φ | m) over the part of `n` × `phi` where it is defined,
/// where `n` ⊆ [1, +∞], and |φ - `j`π| ≤ π/2 for φ ∈ `phi`, up to rounding.
fn elliptic_pi_reduced(n: Interval, j: f64, phi: Interval, m: f64) -> Interval {
    let r = phi - i(j) * Interval::PI;
    // Rounding in the choice of j can make |r| exceed π/2, which is fine
    // unless r reaches the next pole at ±(π - θ), where θ = sin⁻¹(1/√n).
    if r.mag() >= (Interval::PI - elliptic_pi_first_pole(n)).inf() {
        return Interval::ENTIRE;
    }
    if j == 0.0 {
        return elliptic_pi_half_period(n, r.intersection(ZERO_TO_INF), m);
    }
    // For φ > π/2, Π(n; φ | m) is defined only for m < 1.
    if m >= 1.0 {
        return Interval::EMPTY;
    }
    i(2.0 * j) * elliptic_pi_complete_above_1(n, i(m))
        + odd_from_nonneg(r, |r| elliptic_pi_half_period(n, r, m))
}

/// Returns an enclosure of Π(n; ψ | m) over the part of `n` × `psi` where it is defined,
/// where `n` ⊆ [1, +∞], and `psi` ⊆ [0, π - θ) for θ = sin⁻¹(1/√n) and n ∈ `n`.
fn elliptic_pi_half_period(n: Interval, psi: Interval, m: f64) -> Interval {
    if psi.is_empty() {
        return Interval::EMPTY;
    }
    // Π(n; ψ | m) tends to +∞ as ψ → θ, at which the integrand has a pole.
    let theta = elliptic_pi_first_pole(n);
    let a = psi.inf();
    let b = psi.sup();
    let pole_in_domain =
        elliptic_inc_point_domain(theta.inf(), m, EllipticIntegralKind::Third(n)) != Ternary::False;
    if a > theta.sup() {
        elliptic_pi_above_pole(n, theta, a, b, m)
    } else if b < theta.inf() || !pole_in_domain {
        elliptic_pi_increasing(n, a, b.min(theta.inf()), m, m)
    } else {
        // An endpoint of `psi` in the enclosure of θ can lie on either side of the pole.
        // Below the pole, Π(n; ψ | m) is increasing in n and ψ.
        let y_below = if a < theta.sup() {
            elliptic_pi_point(i(n.inf()), a, m)
        } else {
            Interval::EMPTY
        };
        let y_above = if b > theta.inf() {
            elliptic_pi_above_pole(n, theta, a, b, m)
        } else {
            Interval::EMPTY
        };
        MAX_TO_INF.convex_hull(y_below).convex_hull(y_above)
    }
}

/// Returns an enclosure of Π(n; ψ | m) over the part of `n` × [`a`, `b`] where it is defined
/// and ψ > θ, where `n` ⊆ [1, +∞], `b` < π - θ, and `theta` is an enclosure of θ = sin⁻¹(1/√n)
/// over n ∈ `n`.
fn elliptic_pi_above_pole(n: Interval, theta: Interval, a: f64, b: f64, m: f64) -> Interval {
    // Π(n; ψ | m) is decreasing in ψ, as 1 - n sin²ψ < 0. So for each n, it attains the supremum
    // at ψ = a, or tends to +∞ as ψ → θ⁺ if a ≤ θ, and the infimum at ψ = b, or at the largest ψ
    // in the domain, which is above the pole for m < n.
    // If b is in the enclosure of θ, it can lie below the pole, where the evaluation at ψ = b
    // gives a meaningless enclosure, but one that only widens the result.
    let at = |psi| elliptic_pi_decomposed(n, psi, m);
    let above = a > theta.sup();
    if above && (m > elliptic_max_m(a).sup() || m >= n.inf()) {
        // Π(n; ψ | m) is undefined for ψ ≥ a, since m sin²a > 1. If m ≥ n for some n ∈ `n`,
        // this follows from n sin²a > 1.
        return Interval::EMPTY;
    }
    let y_a = if above { at(a) } else { MAX_TO_INF };
    let y_b = if above && a == b {
        y_a
    } else if m < elliptic_max_m(b).inf() {
        at(b)
    } else if m < n.sup() {
        elliptic_pi_at_max_phi(n, i(m))
    } else {
        Interval::EMPTY
    };
    // The bounds are valid if Π is defined somewhere on the part, so inf > sup implies that it is not.
    interval!(y_b.inf(), y_a.sup()).unwrap_or(Interval::EMPTY)
}

/// Returns an enclosure of Π(n; ψ | m) over n ∈ `n`, where θ < ψ < π - θ, evaluated with
/// the decomposition in DLMF 19.7.8, where `n` ⊆ [1, +∞] and θ = sin⁻¹(1/√n).
fn elliptic_pi_decomposed(n: Interval, psi: f64, m: f64) -> Interval {
    // Π(n; ψ | m) = F(ψ | m) - Π(m/n; ψ | m) + G(n, ψ, m) for ψ ≤ π/2 (DLMF 19.7.8), where
    // G(n, ψ, m) = √s R_C(x, y) = (1/p) log((√x + √(s p²))/√(-y)) (DLMF 19.2.20), since y < 0,
    // with s = csc²ψ, p = √((n - 1)(1 - m/n)), x = (s - 1)(s - m) and y = (s - n)(s - m/n).
    // The argument of log is evaluated as (√(n(s - 1)u) + √(s(n - 1)v))/√(n - s), where
    // u = (s - m)/(ns - m) and v = (n - m)/(ns - m).
    // For ψ > π/2, the last term is -G(n, π - ψ, m) instead, by Π(n | m) = K(m) - Π(m/n | m)
    // (DLMF 19.6.5), whereas the formula, which depends on ψ only through s, gives G(n, π - ψ, m).
    let s = ONE / i(psi).sin().sqr();
    let m_over_n = i(m) / n;
    let pi = if is_narrow(m_over_n) {
        // One evaluation is enough.
        elliptic_pi_point(m_over_n, psi, m)
    } else {
        elliptic_pi_increasing(m_over_n, psi, psi, m, m)
    };
    let g = |n: Interval| {
        let m = i(m);
        let w = ONE / (n * s - m);
        let u = (s - m) * w;
        let v = (n - m) * w;
        let p = ((n - ONE) * (ONE - m / n)).sqrt();
        (((n * (s - ONE) * u).sqrt() + (s * (n - ONE) * v).sqrt()) / (n - s).sqrt()).ln() / p
    };
    // G is decreasing in n, since x does not depend on n, -y is increasing in n,
    // and R_C(x, y) = √(x/(x - y)) R_C(x - y, -y) (DLMF 19.2.20) is decreasing in -y.
    // It tends to +∞ as n → s⁺, where `g` can be empty, and to 0 as n → +∞.
    let g = monotone_over(n, false, |n| {
        if n == f64::INFINITY {
            ZERO
        } else if n <= s.sup() {
            g(i(n)).convex_hull(MAX_TO_INF)
        } else {
            g(i(n))
        }
    });
    let g = if psi > FRAC_PI_2_RD { -g } else { g };
    elliptic_f_nonneg(i(psi), i(m)) - pi + g
}

/// Returns an enclosure of Π(n; φ | m) for n ≥ 1 over the part of `phi` × `m` where it is defined,
/// given an enclosure of its values, or limits, on the part of the boundary of the domain
/// in `phi` × `m`, and a function that returns an enclosure over `phi` for an endpoint of `m`,
/// where sup `m` must be finite.
fn elliptic_pi_over_m(
    phi: Interval,
    m: Interval,
    on_boundary: Interval,
    pi: impl Fn(Interval) -> Interval,
) -> Interval {
    // If φ is less than the first pole of the integrand, Π is increasing in m. Otherwise,
    // m ≤ μ(φ) < n, where μ is as in `elliptic_max_m`, and ∂Π/∂m = (Π - g)/(2(n - m)), where
    // g(φ, m) = (E(φ | m) - m sin φ cos φ/√(1 - m sin²φ))/(1 - m) = ∫₀^φ (1 - m sin²θ)^(-3/2) dθ
    // (DLMF 19.4.7, 19.4.5), which is increasing in φ and m, and tends to +∞ as m → μ(φ).
    // So if ∂Π/∂m = 0, then ∂²Π/∂m² = -(∂g/∂m)/(2(n - m)) < 0. That is, for fixed n and φ, Π has
    // at most one critical point in m, where it attains the maximum, which is equal to g.
    // So Π attains the infimum at an endpoint of `m` or on the boundary, and also the supremum,
    // unless Π - g changes its sign, in which case the supremum is at most g(φ, sup `m`).
    let g = |phi: f64, m: f64| {
        if m == f64::NEG_INFINITY {
            return ZERO;
        }
        let (sin, cos) = (i(phi).sin(), i(phi).cos());
        let g = if m == 1.0 {
            // ∫₀^φ sec³θ dθ
            let tan = sin / cos;
            (tan / cos + asinh(tan)) / i(2.0)
        } else {
            let delta = (ONE - i(m) * sin.sqr()).sqrt();
            (elliptic_e_inc_point(phi, m) - i(m) * sin * cos / delta) / (ONE - i(m))
        };
        g.intersection(ZERO_TO_INF)
    };
    let (a, b) = (phi.inf(), phi.sup());
    let (c, d) = (m.inf(), m.sup());
    // Π(n; φ | m) → 0 as m → -∞.
    let y_c = if c == f64::NEG_INFINITY {
        ZERO
    } else {
        pi(i(c))
    };
    let y_d = pi(i(d));
    let y = y_c.convex_hull(y_d).convex_hull(on_boundary);
    if y_c.sup() < g(a, c).inf() {
        return y;
    }
    let g_sup = if d < elliptic_max_m(b).inf() {
        g(b, d).sup()
    } else {
        f64::INFINITY
    };
    interval!(y.inf(), y.sup().max(g_sup)).unwrap_or(Interval::EMPTY)
}

/// Returns an enclosure of Π(n | m) over n ∈ `n` and m ∈ `m`, excluding n = 1 and m = 1,
/// where `n` ⊆ [1, +∞] and `m` ⊆ [-∞, 1].
fn elliptic_pi_complete_above_1(n: Interval, m: Interval) -> Interval {
    if n.sup() <= 1.0 || m.is_empty() {
        return Interval::EMPTY;
    }
    // Π(n | m) = K(m) - Π(m/n | m) (DLMF 19.6.5), where Π(m/n | m) is increasing in m/n.
    // So Π(n | m) is decreasing in n for m ≤ 0, and increasing for m ≥ 0.
    // It tends to K(m) - Π(m | m) as n → 1⁺, and to 0 as n → +∞.
    let at = |(n, m): (f64, f64)| {
        if n == f64::INFINITY {
            ZERO
        } else if m == 1.0 {
            // Π(n | m) → -∞ as m → 1⁻.
            N_INF_TO_MIN
        } else if n == 1.0 {
            arb_elliptic_k(i(m)) - arb_elliptic_pi(i(m), i(m))
        } else {
            arb_elliptic_pi(i(n), i(m))
        }
    };
    let (n0, n1) = (n.inf(), n.sup());
    let (m0, m1) = (m.inf(), m.sup());
    if m0 >= 0.0 {
        // Π(n | m) ≤ 0, so ∂Π/∂m = (Π - E(m)/(1 - m))/(2(n - m)) < 0 (DLMF 19.4.4).
        monotone_on_box(at, (n0, m1), (n1, m0))
    } else if m0 == m1 {
        monotone_on_box(at, (n1, m0), (n0, m0))
    } else {
        elliptic_pi_over_m(Interval::FRAC_PI_2, m, Interval::EMPTY, |m| {
            elliptic_pi_complete_above_1(n, m)
        })
    }
}

/// Returns an enclosure of Π(n | m) over n ∈ `n` and m ∈ `m`, excluding n = 1 and m = 1,
/// where `n` ⊆ [-∞, 1] and `m` ⊆ [-∞, 1].
fn elliptic_pi_complete_below_1(n: Interval, m: Interval) -> Interval {
    if n.is_empty() || n.inf() >= 1.0 || m.is_empty() {
        return Interval::EMPTY;
    }
    // Π(n | m) is increasing in n and m. It tends to 0 as n or m → -∞, and to +∞ as n or m → 1⁻.
    let at = |(n, m): (f64, f64)| {
        if n == f64::NEG_INFINITY || m == f64::NEG_INFINITY {
            ZERO
        } else if n == 1.0 || m == 1.0 {
            MAX_TO_INF
        } else {
            arb_elliptic_pi(i(n), i(m))
        }
    };
    monotone_on_box(at, (n.inf(), m.inf()), (n.sup(), m.sup()))
}

/// Returns whether Π(n | m) is defined on `n` × `m`.
fn elliptic_pi_complete_domain(n: Interval, m: Interval) -> Ternary {
    // Π(1 | m) diverges.
    let n_ok = if n == ONE {
        Ternary::False
    } else if n.contains(1.0) {
        Ternary::Uncertain
    } else {
        Ternary::True
    };
    n_ok & lt!(m, 1.0)
}

/// Returns an enclosure of Π(n | m) over n ∈ `n` and m ∈ `m`, where n ≠ 1 and m < 1.
fn arb_elliptic_pi(n: Interval, m: Interval) -> Interval {
    use crate::arb::{Acb, Arb};
    // Arb loses precision for large |n|, and for n > 1 as m → 0, where Π(n | m) → 0:
    // e.g., Π(2 | 10^-300) takes 2048 bits to get accurate to a few ulps. So we retry with higher
    // precision, but only if n and m are points, as the result may never get that accurate otherwise.
    let max_prec = if n.is_singleton() && m.is_singleton() {
        32 * ARB_PREC
    } else {
        ARB_PREC
    };
    let n = Acb::from(Arb::from_interval(n));
    let m = Acb::from(Arb::from_interval(m));
    let mut y = Acb::new();
    eval_until_accurate(ARB_PREC, max_prec, |prec| {
        unsafe {
            // For n > 1, the real part is the Cauchy principal value.
            graphest_flint_sys::acb_elliptic_pi(y.as_mut_ptr(), n.as_ptr(), m.as_ptr(), prec);
        }
        y.real().to_interval()
    })
}

/// Returns an enclosure of θ = sin⁻¹(1/√n), the smallest positive pole of the integrand
/// of Π(n; φ | m), over n ∈ `n` ⊆ [1, +∞].
fn elliptic_pi_first_pole(n: Interval) -> Interval {
    (ONE / n.sqrt()).asin()
}

/// Returns `true` if `x` is bounded and at most a few ulps wide.
fn is_narrow(x: Interval) -> bool {
    x.is_common_interval() && x.wid() <= 4.0 * f64::EPSILON * x.mag()
}

/// Returns `true` if `phi` ⊆ [0, +∞) can contain a pole of the integrand of Π(n; φ | m)
/// for some n ∈ `n` ⊆ [1, +∞].
fn elliptic_pi_may_contain_pole(n: Interval, phi: Interval) -> bool {
    // The integrand of Π(n; φ | m) has simple poles where sin²θ = 1/n, around which the Cauchy
    // principal value tends to +∞ at θ + kπ and to -∞ at (k + 1)π - θ for each integer k ≥ 0,
    // where θ = sin⁻¹(1/√n) ∈ (0, π/2). `phi` contains at most one of each if it is narrower than π.
    // Beyond 10^15, the enclosures of the poles get wider than 0.1, so we do not bother.
    let a = phi.inf();
    let b = phi.sup();
    if phi.wid() >= PI || b > 1e15 {
        return true;
    }
    let theta = elliptic_pi_first_pole(n);
    let k0 = (a / PI).floor() - 1.0;
    (0..3)
        .map(|j| k0 + j as f64)
        .filter(|&k| k >= 0.0)
        .flat_map(|k| {
            [
                theta + i(k) * Interval::PI,
                i(k + 1.0) * Interval::PI - theta,
            ]
        })
        .any(|pole| pole.sup() >= a && pole.inf() <= b)
}

/// Returns an enclosure of μ(`phi`), where `phi` ≥ 0, μ(φ) = 1/sin²φ for φ < π/2 and μ(φ) = 1
/// for φ ≥ π/2, so that Π(n; φ | m) is defined only for m ≤ μ(φ).
fn elliptic_max_m(phi: f64) -> Interval {
    if phi == 0.0 {
        MAX_TO_INF
    } else if phi > FRAC_PI_2_RD {
        ONE
    } else {
        ONE / i(phi).sin().sqr()
    }
}

/// Returns an enclosure of Π(n; φ | m) over n ∈ `n` and m ∈ `m` ⊆ [1, +∞] at the largest φ ≥ 0
/// at which it is defined, or of its limit as φ tends to it from below.
fn elliptic_pi_at_max_phi(n: Interval, m: Interval) -> Interval {
    // The largest φ satisfies m sin²φ = 1, or φ → π/2⁻ for m = 1. With sin β = √m sin φ = 1,
    // Π(n; φ | m) = Π(n/m | 1/m)/√m (DLMF 19.7.4).
    let a = m.inf();
    let b = m.sup();
    if n.sup() <= 1.0 || a > n.sup() {
        // Since n/m ≤ 1, Π(n/m | 1/m) is positive, increasing in n/m and 1/m, and tends to +∞
        // as 1/m → 1⁻ and to 0 as n/m → -∞. Also, Π(n/m | 1/m)/√m → 0 as m → +∞.
        let at = |n_over_m: f64, m: f64| {
            if m == 1.0 {
                MAX_TO_INF
            } else if m == f64::INFINITY || n_over_m == f64::NEG_INFINITY {
                ZERO
            } else {
                arb_elliptic_pi(i(n_over_m), ONE / i(m)) / i(m).sqrt()
            }
        };
        let n_over_m = n / m;
        interval!(at(n_over_m.inf(), b).inf(), at(n_over_m.sup(), a).sup()).unwrap()
    } else {
        // For 1 ≤ m < n, Π(n/m | 1/m) = K(1/m) - Π(1/n | 1/m) (DLMF 19.6.5)
        // = -∫₀^(π/2) sin²θ/((n - sin²θ)√(1 - sin²θ/m)) dθ, which is negative, increasing
        // in n and m, and tends to 0 as n → +∞ and to -∞ as m → 1⁺. So is Π(n/m | 1/m)/√m.
        let at = |n: f64, m: f64| {
            if n == f64::INFINITY {
                ZERO
            } else if m == 1.0 {
                N_INF_TO_MIN
            } else {
                let m_inv = ONE / i(m);
                (arb_elliptic_k(m_inv) - arb_elliptic_pi(ONE / i(n), m_inv)) / i(m).sqrt()
            }
        };
        // For m > n, it is positive, and tends to +∞ as m → n⁺.
        let sup = if b < n.inf() {
            at(n.sup(), b).sup()
        } else {
            f64::INFINITY
        };
        interval!(at(n.inf().max(a), a).inf(), sup).unwrap()
    }
}

acb_fn_reals!(
    arb_elliptic_k(x),
    acb_elliptic_k(x, x, ARB_PREC),
    ZERO_TO_INF
);

/// The kind of an incomplete elliptic integral: F(φ | m) of the first kind, E(φ | m) of the second
/// kind, or Π(n; φ | m) of the third kind with n in the enclosure.
#[derive(Clone, Copy, PartialEq)]
enum EllipticIntegralKind {
    First,
    Second,
    Third(Interval),
}

/// Returns an enclosure of F(φ | m), E(φ | m) or Π(n; φ | m), as `kind` specifies,
/// where φ and m must be finite.
fn acb_elliptic_inc(phi: f64, m: f64, kind: EllipticIntegralKind) -> Interval {
    use crate::arb::{Acb, Arb};
    use graphest_flint_sys::{acb_elliptic_e_inc, acb_elliptic_f, acb_elliptic_pi_inc};
    // Arb reduces φ modulo π, which fails unless the precision exceeds log2|φ| by a few bits:
    // at 64-bit precision, it gives NaN for |φ| ≳ 10^18, and |φ| close to f64::MAX takes more than 1024 bits.
    // It also loses precision near φ = ±π/2 when m is close to 1. So we retry with higher precision.
    // Starting at a precision of at least log2|φ| + 16 skips the attempts that fail
    // to reduce φ, which can take long, e.g., about 5 ms for E(10^308 | 1/2).
    let mut prec = ARB_PREC;
    while (prec as f64) < phi.abs().log2() + 16.0 {
        prec *= 2;
    }
    // If n is not a point, the result may never get accurate to a few ulps,
    // so retrying could only waste time.
    let max_prec = match kind {
        EllipticIntegralKind::Third(n) if !n.is_singleton() => prec,
        _ => 32 * ARB_PREC,
    };
    let phi = Acb::from(Arb::from_interval(i(phi)));
    let m = Acb::from(Arb::from_interval(i(m)));
    let n = match kind {
        EllipticIntegralKind::Third(n) => Acb::from(Arb::from_interval(n)),
        _ => Acb::new(),
    };
    let mut y = Acb::new();
    eval_until_accurate(prec, max_prec, |prec| {
        unsafe {
            match kind {
                EllipticIntegralKind::First => {
                    acb_elliptic_f(y.as_mut_ptr(), phi.as_ptr(), m.as_ptr(), 0, prec)
                }
                EllipticIntegralKind::Second => {
                    acb_elliptic_e_inc(y.as_mut_ptr(), phi.as_ptr(), m.as_ptr(), 0, prec)
                }
                // For n > 1, the real part is the Cauchy principal value.
                EllipticIntegralKind::Third(_) => acb_elliptic_pi_inc(
                    y.as_mut_ptr(),
                    n.as_ptr(),
                    phi.as_ptr(),
                    m.as_ptr(),
                    0,
                    prec,
                ),
            }
        }
        y.real().to_interval()
    })
}

/// Returns an enclosure of E(φ | m) or F(φ | m), as `kind` specifies, where m sin²φ = 1
/// and 0 < φ < π/2, given a function that sets enclosures of sin φ and cos²φ at a precision.
fn elliptic_inc_boundary(
    kind: EllipticIntegralKind,
    sin_cos2: impl Fn(&mut crate::arb::Arb, &mut crate::arb::Arb, graphest_flint_sys::slong),
) -> Interval {
    use crate::arb::{Acb, Arb};
    use graphest_flint_sys::{
        acb_div_ui, acb_elliptic_rf, acb_elliptic_rj, acb_mul_arb, acb_one, acb_set_arb, acb_sub,
    };
    let mut s = Arb::new();
    let mut c2 = Arb::new();
    let mut x = Acb::new();
    let zero = Acb::new();
    let mut one = Acb::new();
    let mut y = Acb::new();
    let mut rd = Acb::new();
    unsafe {
        acb_one(one.as_mut_ptr());
    }
    eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
        sin_cos2(&mut s, &mut c2, prec);
        // Since 1 - m sin²φ = 0, F(φ | m) = s R_F(c², 0, 1) and
        // E(φ | m) = F(φ | m) - (s/3) R_D(c², 0, 1), where s = sin φ and c² = cos²φ
        // (DLMF §19.25(i)), and R_D(x, y, z) = R_J(x, y, z, z).
        unsafe {
            acb_set_arb(x.as_mut_ptr(), c2.as_ptr());
            acb_elliptic_rf(
                y.as_mut_ptr(),
                x.as_ptr(),
                zero.as_ptr(),
                one.as_ptr(),
                0,
                prec,
            );
            match kind {
                EllipticIntegralKind::First => (),
                EllipticIntegralKind::Second => {
                    acb_elliptic_rj(
                        rd.as_mut_ptr(),
                        x.as_ptr(),
                        zero.as_ptr(),
                        one.as_ptr(),
                        one.as_ptr(),
                        0,
                        prec,
                    );
                    acb_div_ui(rd.as_mut_ptr(), rd.as_ptr(), 3, prec);
                    acb_sub(y.as_mut_ptr(), y.as_ptr(), rd.as_ptr(), prec);
                }
                EllipticIntegralKind::Third(_) => unreachable!(),
            }
            acb_mul_arb(y.as_mut_ptr(), y.as_ptr(), s.as_ptr(), prec);
        }
        y.real().to_interval()
    })
}

/// Returns an enclosure of E(φ | m) or F(φ | m), as `kind` specifies, at the largest m
/// at which it is defined at φ = `phi` > 0, or of its limit as m tends to it from below.
fn elliptic_inc_at_max_m(phi: f64, kind: EllipticIntegralKind) -> Interval {
    use graphest_flint_sys::{arb_sin_cos, arb_sqr};
    if phi > FRAC_PI_2_RD {
        // The largest m is 1, and F(φ | m) → +∞ as m → 1⁻.
        match kind {
            EllipticIntegralKind::First => MAX_TO_INF,
            EllipticIntegralKind::Second => elliptic_e_inc_point(phi, 1.0),
            EllipticIntegralKind::Third(_) => unreachable!(),
        }
    } else {
        // The largest m is 1/sin²φ.
        let phi = crate::arb::Arb::from_interval(i(phi));
        elliptic_inc_boundary(kind, |s, c2, prec| unsafe {
            arb_sin_cos(s.as_mut_ptr(), c2.as_mut_ptr(), phi.as_ptr(), prec);
            arb_sqr(c2.as_mut_ptr(), c2.as_ptr(), prec);
        })
    }
}

/// Returns an enclosure of E(φ | m) or F(φ | m), as `kind` specifies, at the largest φ ≥ 0
/// at which it is defined at m = `m`, or of its limit as φ tends to it from below,
/// where `m` must be finite, and `m` > 1 for E and `m` ≥ 1 for F.
fn elliptic_inc_at_max_phi(m: f64, kind: EllipticIntegralKind) -> Interval {
    use graphest_flint_sys::{arb_div, arb_rsqrt, arb_sub_ui};
    if m == 1.0 {
        // The largest φ is π/2, and F(φ | 1) → +∞ as φ → π/2⁻.
        MAX_TO_INF
    } else {
        // The largest φ satisfies sin φ = 1/√m, and thus cos²φ = (m - 1)/m.
        let m = crate::arb::Arb::from_interval(i(m));
        elliptic_inc_boundary(kind, |s, c2, prec| unsafe {
            arb_rsqrt(s.as_mut_ptr(), m.as_ptr(), prec);
            arb_sub_ui(c2.as_mut_ptr(), m.as_ptr(), 1, prec);
            arb_div(c2.as_mut_ptr(), c2.as_ptr(), m.as_ptr(), prec);
        })
    }
}

/// Returns whether E(φ | m), F(φ | m) or Π(n; φ | m), as `kind` specifies, is defined
/// on `phi` × `m`, for all n in the enclosure for Π.
fn elliptic_inc_domain(phi: Interval, m: Interval, kind: EllipticIntegralKind) -> Ternary {
    // Apart from the poles of Π(n; φ | m) for n > 1, the domain shrinks as |φ| or m grows.
    let p = phi.abs();
    let no_poles = match kind {
        EllipticIntegralKind::Third(n) => {
            // Π(1; φ | m) is undefined for |φ| ≥ π/2.
            n.sup() < 1.0
                || !(n.contains(1.0) && p.sup() > FRAC_PI_2_RD)
                    && !elliptic_pi_may_contain_pole(n.intersection(ONE_TO_INF), p)
        }
        _ => true,
    };
    Ternary::from((
        no_poles && elliptic_inc_point_domain(p.sup(), m.sup(), kind).certainly_true(),
        elliptic_inc_point_domain(p.inf(), m.inf(), kind).possibly_true(),
    ))
}

/// Returns whether E(φ | m), F(φ | m) or Π(n; φ | m), as `kind` specifies,
/// is defined, where φ ≥ 0, except at the poles of Π(n; φ | m) for n > 1.
fn elliptic_inc_point_domain(phi: f64, m: f64, kind: EllipticIntegralKind) -> Ternary {
    if kind == EllipticIntegralKind::Third(ONE) && phi > FRAC_PI_2_RD {
        // Π(1; φ | m) → +∞ as φ → π/2⁻.
        return Ternary::False;
    }
    if m < 1.0 || phi == 0.0 {
        Ternary::True
    } else if m == 1.0 {
        // F(φ | 1) = tanh⁻¹(sin φ) for |φ| < π/2, and F(φ | m) → ±∞ as m → 1⁻ for |φ| ≥ π/2.
        Ternary::from(kind == EllipticIntegralKind::Second || phi <= FRAC_PI_2_RD)
    } else if phi > FRAC_PI_2_RD || m == f64::INFINITY {
        Ternary::False
    } else {
        // For m > 1, defined for |φ| ≤ π/2 with m sin²φ ≤ 1.
        let t = i(m) * i(phi).sin().sqr();
        le!(t, 1.0)
    }
}

/// Returns an enclosure of u + i v = E(x + i y) as (u, v).
fn acb_elliptic_e(x: f64, y: f64) -> (Interval, Interval) {
    use crate::arb::{Acb, Arb};
    thread_local! {
        static CACHE: Cache<(f64, f64), (Interval, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (x, y), || {
        let m = Acb::from_parts(Arb::from_interval(i(x)), Arb::from_interval(i(y)));
        let mut w = Acb::new();
        unsafe {
            graphest_flint_sys::acb_elliptic_e(w.as_mut_ptr(), m.as_ptr(), ARB_PREC);
        }
        (w.real().to_interval(), w.imag().to_interval())
    })
}

/// Returns enclosures of K(m) and K'(m) for m = x + i y, each of which is a pair of enclosures
/// of the real and imaginary parts.
fn acb_elliptic_k_jet(x: Interval, y: Interval) -> [(Interval, Interval); 2] {
    use crate::arb::{Acb, Arb};
    thread_local! {
        static CACHE: Cache<(Interval, Interval), [(Interval, Interval); 2]> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (x, y), || {
        let m = Acb::from_parts(Arb::from_interval(x), Arb::from_interval(y));
        let mut w = [Acb::new(), Acb::new()];
        unsafe {
            // `Acb` is a transparent wrapper of `acb_struct`.
            let w = w.as_mut_ptr().cast::<graphest_flint_sys::acb_struct>();
            graphest_flint_sys::acb_elliptic_k_jet(w, m.as_ptr(), 2, ARB_PREC);
        }
        w.map(|w| (w.real().to_interval(), w.imag().to_interval()))
    })
}

/// Returns an enclosure of u + i v = f(x + i y) as (u, v), where f is E or K, and y ≥ 0.
/// f(x) for real x is the limit of f(x + i y) as y → 0⁺.
///
/// If f is K, `x` × `y` must not be {1} × {0}.
pub(crate) fn complex_elliptic_upper_half(
    f: BinaryComplexOp,
    x: Interval,
    y: Interval,
) -> (Interval, Interval) {
    thread_local! {
        static CACHE: Cache<(BinaryComplexOp, Interval, Interval), (Interval, Interval)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (f, x, y), || match f {
        BinaryComplexOp::EllipticE => elliptic_e_upper_half(x, y),
        BinaryComplexOp::EllipticK => elliptic_k_upper_half(x, y),
        _ => panic!(),
    })
}

/// Returns an enclosure of u + i v = E(x + i y) as (u, v) in the same way as
/// [`complex_elliptic_upper_half`].
fn elliptic_e_upper_half(x: Interval, y: Interval) -> (Interval, Interval) {
    // For y > 0, E'(m) = -1/2 ∫₀^(π/2) sin²θ (1 - m sin²θ)^(-1/2) dθ is in the third quadrant,
    // so u is decreasing in x and increasing in y, and v is decreasing in x and y.
    let eval = |x: f64, y: f64| {
        if x.is_infinite() || y.is_infinite() {
            // u → 0 and v → -∞ as x → +∞, u → +∞ and v → 0 as x → -∞,
            // and u → +∞ and v → -∞ as y → +∞.
            (ZERO_TO_INF, N_INF_TO_ZERO)
        } else {
            // Arb takes the limits from Im(m) < 0 on the branch cut.
            let (u, v) = acb_elliptic_e(x, -y);
            (
                u.intersection(ZERO_TO_INF),
                (-v).intersection(N_INF_TO_ZERO),
            )
        }
    };
    let (x1, x2, y1, y2) = (x.inf(), x.sup(), y.inf(), y.sup());
    (
        interval!(eval(x2, y1).0.inf(), eval(x1, y2).0.sup()).unwrap(),
        interval!(eval(x2, y2).1.inf(), eval(x1, y1).1.sup()).unwrap(),
    )
}

/// Returns an enclosure of u + i v = K(x + i y) as (u, v) in the same way as
/// [`complex_elliptic_upper_half`].
fn elliptic_k_upper_half(x: Interval, y: Interval) -> (Interval, Interval) {
    // |K(m)| < BIG_VALUE for |m| > BIG, where the enclosures of K'(m) can contain 0.
    const BIG: f64 = 1e200;
    const BIG_VALUE: Interval = const_interval!(1e-97, 1e-97);

    let eval = |x: Interval, y: Interval| {
        // Arb takes the limits from Im(m) < 0 on the branch cut.
        acb_elliptic_k_jet(x, -y).map(|(u, v)| (u, -v))
    };
    let (x1, x2, y1, y2) = (x.inf(), x.sup(), y.inf(), y.sup());
    let mut re = Interval::EMPTY;
    let mut im = Interval::EMPTY;
    for (x, y) in [(x1, y1), (x1, y2), (x2, y1), (x2, y2)] {
        let (u, v) = if x.is_infinite() || y.is_infinite() {
            (ZERO, ZERO)
        } else if (x, y) == (1.0, 0.0) {
            continue;
        } else {
            let [(u, v), _] = eval(i(x), i(y));
            (u.intersection(ZERO_TO_INF), v.intersection(ZERO_TO_INF))
        };
        re = re.convex_hull(u);
        im = im.convex_hull(v);
    }
    if y1 == 0.0 && x.contains(1.0) {
        // K(m) + log(1 - m)/2 → log(4) as m → 1 (DLMF 19.12.1).
        re = re.convex_hull(MAX_TO_INF);
        im = im.convex_hull(atan2(y, ONE - x) * ONE_HALF);
    }
    if y2 == 0.0 || x.is_singleton() && y.is_singleton() {
        return (re, im);
    }

    // u and v are harmonic, so they attain the extrema on the edges. Let θ = arg(K'(x + i y))
    // for y > 0. The slopes along the edges are ∂u/∂x = ∂v/∂y = |K'| cos θ and
    // ∂v/∂x = -∂u/∂y = |K'| sin θ, where
    //
    //   (1) θ is increasing in x from 0 to 3π/2, is in (π/2, π) for x = 1,
    //       and is increasing in y for x ≤ 1, and
    //   (2) for x > 1, sin θ changes its sign once, from negative to positive, as y increases.
    //
    // Thus, each slope changes its sign at most once, from positive to negative, and the minima are
    // at the corners. Let x₁ and x₂ be the endpoints of `x`. A maximum that is not at a corner is
    //
    //   for u, on the bottom edge if x₁ < 1, and on the left edge otherwise;
    //   for v, on the bottom edge if x₂ > 1, and on the right edge otherwise,
    //
    // since at the maxima over the other edges, the function is increasing toward the inside.
    //
    // (1) As y → 0⁺, K'(x + i y) tends to (d/dx) (K(1/x)/√x + i K(1 - x)) for x > 1
    // (DLMF 19.7.3), whose real and imaginary parts are negative. They are linearly independent
    // solutions of a linear differential equation of the second order, so the limit θ₀(x) of θ
    // is monotone there. It increases from π to 3π/2, and θ₀(x) = 0 for x < 1. Therefore, K' has
    // no zeros by the argument principle, and θ is the harmonic function
    //
    //   ∫ (1/2 + tan⁻¹((x - t)/y)/π) dθ₀(t) over t ∈ [1, +∞),
    //
    // where θ₀ jumps by π at t = 1.
    //
    // (2) By Cauchy's integral formula, K(m) = (1/π) ∫₁^∞ K(1 - t)/(t - m) dt. Hence, sin θ has
    // the same sign as ∫₀^∞ s h(s)/(s² + y²)² ds, where h(s) = K(1 - x - s) - K(1 - x + s) < 0
    // for s < x - 1, and h(s) = K(1 - x - s) > 0 for s > x - 1. The larger y is, the larger
    // the weight 1/(s² + y²)² is for the latter relative to the former.
    let bottom = |a: f64, b: f64, part: fn((Interval, Interval)) -> Interval| {
        let (a, b) = (a.max(-BIG), b.min(BIG));
        // For y = 0, u has no maximum in (-∞, 1), and v has no maximum in (1, +∞).
        if y1 == 0.0 || y1 > BIG || a >= b {
            return Interval::EMPTY;
        }
        let x = find_zero(a, b, |x| part(eval(i(x), i(y1))[1]));
        if x.is_empty() {
            x
        } else {
            part(eval(x, i(y1))[0])
        }
    };
    let side = |x: f64, part: fn((Interval, Interval)) -> Interval| {
        let b = y2.min(BIG);
        if x.abs() > BIG || y1 >= b {
            return Interval::EMPTY;
        }
        // The slope of u is -|K'| sin θ, and that of v is |K'| cos θ.
        let y = find_zero(y1, b, |y| {
            let (u, v) = eval(i(x), i(y))[1];
            part((v, u))
        });
        if y.is_empty() {
            y
        } else {
            part(eval(i(x), y)[0])
        }
    };
    let (u, v) = (|w: (Interval, Interval)| w.0, |w: (Interval, Interval)| w.1);
    re = re.convex_hull(if x1 < 1.0 {
        bottom(x1, x2.min(1.0), u)
    } else if x1 > 1.0 {
        side(x1, u)
    } else {
        Interval::EMPTY
    });
    im = im.convex_hull(if x2 > 1.0 {
        bottom(x1.max(1.0), x2, v)
    } else if x2 < 1.0 {
        side(x2, v)
    } else {
        Interval::EMPTY
    });
    if x.mag() > BIG || y2 > BIG {
        re = re.convex_hull(BIG_VALUE);
        im = im.convex_hull(BIG_VALUE);
    }
    (re, im)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arb_interval_set_ops::tests::{assert_tight, iv},
        ast::ComplexPart,
        interval_set::Site,
    };
    use inari::*;
    use itertools::Itertools;
    use std::f64::consts::FRAC_PI_4;

    /// Checks that `zs` consists of enclosures of the ranges `ys`, whose endpoints may have
    /// rounding errors, and that they exceed the ranges by at most `tol` at each endpoint.
    fn assert_close(zs: &TupperIntervalSet, ys: &[(f64, f64)], tol: f64) {
        assert_eq!(zs.len(), ys.len(), "{zs:?}");
        for (z, &(a, b)) in zs.iter().zip(ys) {
            let is_close =
                |excess: f64| excess.is_nan() || (-1e-15..=tol.max(1e-15)).contains(&excess);
            assert!(is_close(a - z.x.inf()) && is_close(z.x.sup() - b), "{z:?}");
        }
    }

    /// Checks that `f(x)` is a single interval with decoration `d` that contains `y`
    /// and exceeds it by at most 4 ulps at each endpoint.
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
        let z = zs.into_iter().exactly_one().unwrap();
        assert_eq!(z.d, d);
        assert_tight(z.x, y.inf(), y.sup());
    }

    #[test]
    fn complex_elliptic_bounds() {
        use BinaryComplexOp::*;
        const INF: f64 = f64::INFINITY;
        const MAX: f64 = f64::MAX;

        let test = |f: BinaryComplexOp, x: Interval, y: Interval, re: Interval, im: Interval| {
            let (u, v) = complex_elliptic_upper_half(f, x, y);
            for (z, expected) in [(u, re), (v, im)] {
                assert!(expected.subset(z), "{expected} ⊈ {z}");
                assert!(z.subset(expected + iv(-1e-14, 1e-14)), "{z} ⊈ {expected}");
            }
        };

        test(
            EllipticE,
            iv(-1.0, 2.0),
            iv(0.5, 1.0),
            iv(0.8157876915508014, 1.9388139207507618),
            iv(-0.81879421395609, -0.148960405566028),
        );
        test(
            EllipticE,
            iv(0.5, 3.0),
            iv(0.0, 1.0),
            iv(0.47522393535101715, 1.4604082437706745),
            iv(-1.1316009530417885, 0.0),
        );
        test(
            EllipticE,
            iv(-INF, INF),
            iv(0.0, INF),
            iv(0.0, INF),
            iv(-INF, 0.0),
        );

        // Both maxima are inside the bottom edge.
        test(
            EllipticK,
            iv(-1.0, 2.0),
            iv(0.5, 1.0),
            iv(1.2654855220565948, 1.808826071704826),
            iv(0.08680797897940452, 1.080236911667754),
        );
        // The maximum of the real part is inside the left edge.
        test(
            EllipticK,
            iv(1.5, 2.5),
            iv(0.125, 3.0),
            iv(1.0048524012026296, 1.670894205338207),
            iv(0.5809143225195335, 1.288362817785199),
        );
        // The maximum of the imaginary part is inside the right edge.
        test(
            EllipticK,
            iv(-3.0, 0.5),
            iv(0.125, 20.0),
            iv(0.5801556338953024, 1.8400422356552282),
            iv(0.009844425914791306, 0.4736714521358817),
        );
        test(
            EllipticK,
            iv(2.0, 3.0),
            iv(0.0, 1.0),
            iv(1.0010773804561064, 1.3406476003212224),
            iv(0.9093670609379804, 1.3110287771460598),
        );
        test(
            EllipticK,
            iv(0.0, 2.0),
            iv(0.0, 1.0),
            iv(1.282984588884213, INF),
            iv(0.0, Interval::FRAC_PI_2.inf()),
        );
        test(
            EllipticK,
            iv(-INF, INF),
            iv(0.0, INF),
            iv(0.0, INF),
            iv(0.0, Interval::FRAC_PI_2.inf()),
        );
        test(EllipticK, iv(MAX, INF), iv(0.0, INF), ZERO, ZERO);
        let (_, v) = complex_elliptic_upper_half(EllipticK, i(-1e250), i(1e250));
        let (_, v_hull) = complex_elliptic_upper_half(EllipticK, i(-1e250), iv(0.0, INF));
        assert!(v.subset(v_hull));
        test(
            EllipticK,
            iv(-1.0, 0.5),
            ZERO,
            iv(1.3110287771460603, 1.854074677301371),
            ZERO,
        );
    }

    #[test]
    fn complex_elliptic_branches() {
        use BinaryComplexOp::*;
        use Decoration::*;

        let test = |f, x: Interval, y: Interval, expected: &[f64], dec| {
            let [x, y] = [x, y].map(|x| TupperIntervalSet::from(DecInterval::new(x)));
            let zs = x.part2(&y, ComplexPart::Im, f, Some(Site::new(0)));
            assert_eq!(zs.len(), expected.len(), "{zs:?}");
            for (z, &t) in zs.iter().zip(expected) {
                assert!(z.x.contains(t) && z.x.wid() < 0.01, "{t}, {}", z.x);
            }
            assert_eq!(zs.decoration(), dec, "{f:?} {x:?} {y:?}");
        };

        // The functions are continuous on the branch cut from Im(m) < 0.
        let y = const_interval!(-0.001, 0.001);
        let y_neg = const_interval!(-0.001, 0.0);
        let y_pos = const_interval!(0.0, 0.001);
        for (f, im) in [
            (EllipticE, 0.5990701173677961),
            (EllipticK, -1.3110287771460598),
        ] {
            let two = i(2.0);
            test(f, two, y, &[im, -im], Def);
            test(f, two, y_neg, &[im], Dac);
            test(f, two, y_pos, &[im, -im], Def);
            test(f, two, ZERO, &[im], Dac);
            test(f, i(0.5), y, &[0.0], Com);
        }
        test(EllipticE, ONE, ZERO, &[0.0], Com);
        test(EllipticK, ONE, ZERO, &[], Trv);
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
        let f: Op = TupperIntervalSet::elliptic_f_inc;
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

        // m = 1, where F(φ | 1) = tanh⁻¹(sin φ) for |φ| < π/2.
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

        // m > 1, where they are defined for |φ| ≤ π/2 with m sin²φ ≤ 1.
        check(
            f,
            (0.5, 0.5),
            (2.0, 2.0),
            const_interval!(0.5513588790796797, 0.5513588790796798),
            const_interval!(0.55135887907, 0.55135887908),
            Dac,
        );
        check(
            e,
            (0.5, 0.5),
            (2.0, 2.0),
            const_interval!(0.456992352075574, 0.45699235207557404),
            const_interval!(0.45699235207, 0.45699235208),
            Dac,
        );
        check(
            f,
            (0.1, 0.2),
            (2.0, 3.0),
            const_interval!(0.10033568897437684, 0.2041963234538597),
            const_interval!(0.10033568897, 0.20419632346),
            Dac,
        );
        check(
            e,
            (0.1, 0.2),
            (2.0, 3.0),
            const_interval!(0.0994987354632944, 0.19732226751588175),
            const_interval!(0.09949873546, 0.19732226752),
            Dac,
        );
        // The supremum is attained on the boundary at m = 3/2.
        check(
            f,
            (0.5, 1.0),
            (1.5, 2.0),
            const_interval!(0.5356824613735428, 1.6566381702365942),
            const_interval!(0.53568246137, 1.65663817024),
            Trv,
        );
        check(
            f,
            (-1.0, -0.5),
            (1.5, 2.0),
            const_interval!(-1.6566381702365942, -0.5356824613735428),
            const_interval!(-1.65663817024, -0.53568246137),
            Trv,
        );
        check(
            e,
            (0.5, 1.0),
            (1.5, 2.0),
            const_interval!(0.456992352075574, 0.7163119387000894),
            const_interval!(0.45699235207, 0.71631193871),
            Trv,
        );
        // The supremum of F and the infimum of E are attained on the boundary at φ = 0.7.
        check(
            f,
            (0.5, 0.7),
            (1.0, 3.0),
            const_interval!(0.5222381032784402, 1.1519123765822457),
            const_interval!(0.52223810327, 1.15191237659),
            Trv,
        );
        check(
            e,
            (0.7, 0.75),
            (1.0, 3.0),
            const_interval!(0.5374983925772983, 0.6816387600233342),
            const_interval!(0.53749839257, 0.68163876003),
            Trv,
        );
        // At m = +∞, they are only defined at φ = 0.
        check(
            f,
            (0.0, 1.0),
            (2.0, INF),
            const_interval!(0.0, 1.31102877714606),
            const_interval!(0.0, 1.31102877715),
            Trv,
        );
        check(
            e,
            (0.0, 1.0),
            (2.0, INF),
            const_interval!(0.0, 0.5990701173677961),
            const_interval!(0.0, 0.59907011737),
            Trv,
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
        assert!(eval(f, (1.0, 2.0), (1.5, 2.0)).is_empty());
        assert!(eval(e, (1.0, 2.0), (1.5, 2.0)).is_empty());
        // Just outside the boundary, where the domain test at (inf φ, inf m) is uncertain.
        for (phi, m) in [
            (1.5, 1.0050289151424696),
            (1.55, 1.0004326119355176),
            (1.57, 1.0000006341366325),
            (1.5707, 1.0000000092788517),
        ] {
            for phi_sup in [phi, phi + 1e-9] {
                assert!(eval(e, (phi, phi_sup), (m, m + 1e-9)).is_empty());
                assert_eq!(eval(f, (phi, phi_sup), (m, m + 1e-9)).decoration(), Trv);
            }
        }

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

    #[test]
    fn elliptic_pi() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;
        let eval = |n: f64, (m0, m1): (f64, f64)| {
            let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
            n.elliptic_pi(&TupperIntervalSet::from(dec_interval!(m0, m1).unwrap()))
        };
        // Checks that the result is a single interval with decoration `d` that contains `inner`,
        // the exact range rounded outward, and exceeds it by at most 4 ulps at each endpoint.
        let check = |n: f64, m: (f64, f64), inner: Interval, d: Decoration| {
            let y = eval(n, m).into_iter().exactly_one().unwrap();
            assert_tight(y.x, inner.inf(), inner.sup());
            assert_eq!(y.d, d);
        };

        check(
            0.5,
            (0.3, 0.3),
            const_interval!(2.461255352272422, 2.4612553522724223),
            Dac,
        );
        check(
            -5.0,
            (0.5, 0.5),
            const_interval!(0.7049459222900869, 0.704945922290087),
            Dac,
        );
        check(
            0.5,
            (-INF, 0.3),
            const_interval!(0.0, 2.4612553522724223),
            Dac,
        );
        check(
            0.5,
            (0.3, 2.0),
            const_interval!(2.461255352272422, INF),
            Trv,
        );

        // For n > 1, Π(n | m) is the Cauchy principal value.
        check(
            2.0,
            (0.3, 0.3),
            const_interval!(-0.15182298474781242, -0.1518229847478124),
            Dac,
        );
        check(
            2.0,
            (0.2, 0.5),
            const_interval!(-0.31354468346518405, -0.09234442683175863),
            Dac,
        );
        check(
            2.0,
            (0.3, 2.0),
            const_interval!(-INF, -0.1518229847478124),
            Trv,
        );
        check(
            1e8,
            (-2.0, -2.0),
            const_interval!(1.0130180440365105e-8, 1.0130180440365107e-8),
            Dac,
        );
        // Where 1 - m = (1 - n)², on which Arb fails without `elliptic_pi_n_gt_1.patch`.
        check(
            1.5,
            (0.75, 0.75),
            const_interval!(-1.0782578237498217, -1.0782578237498215),
            Dac,
        );

        // Π(1 | m) diverges, and Π(n | m) is undefined for m ≥ 1.
        assert!(eval(1.0, (0.3, 0.3)).is_empty());
        assert!(eval(0.5, (1.0, 2.0)).is_empty());

        // Π(n | m) is increasing in n < 1. For n > 1, it is increasing in n if m > 0 and decreasing
        // if m < 0, and tends to K(m) - Π(m | m) as n → 1⁺.
        let below_1 = (1.8054130168907859, 2.4612553522724223);
        let above_1 = (-0.3509149295535879, -0.15182298474781242);
        for (n, m, ys, tol, d) in [
            ((0.2, 0.5), (0.1, 0.3), vec![below_1], 1e-15, Dac),
            (
                (-INF, -3.0),
                (0.3, 0.3),
                vec![(0.0, 0.8320678424199239)],
                1e-15,
                Dac,
            ),
            ((0.5, 1.0), (0.3, 0.3), vec![(below_1.1, INF)], 1e-15, Trv),
            ((1.0, 2.0), (0.3, 0.3), vec![above_1], 1e-15, Trv),
            (
                (0.5, 2.0),
                (0.3, 0.3),
                vec![(below_1.1, INF), above_1],
                1e-15,
                Trv,
            ),
            ((2.0, INF), (0.3, 0.3), vec![(above_1.1, 0.0)], 1e-15, Dac),
            (
                (1.0, 3.0),
                (-2.0, -2.0),
                vec![(0.23205122974240125, 0.4432740365647028)],
                1e-15,
                Trv,
            ),
            (
                (2.0, 3.0),
                (-2.0, -1.99),
                vec![(0.2315535951651139, 0.30328372333566606)],
                1e-15,
                Dac,
            ),
            (
                (1.0, 2.0),
                (0.3, 1.0),
                vec![(-INF, -0.15182298474781242)],
                1e-15,
                Trv,
            ),
            // Π(2 | m) attains the maximum at m = -7.704….
            (
                (2.0, 2.0),
                (-8.0, -7.0),
                vec![(0.3781531512422733, 0.3785134361617929)],
                0.05,
                Dac,
            ),
        ] {
            let n = TupperIntervalSet::from(dec_interval!(n.0, n.1).unwrap());
            let zs = n.elliptic_pi(&TupperIntervalSet::from(dec_interval!(m.0, m.1).unwrap()));
            assert_close(&zs, &ys, tol);
            assert_eq!(zs.decoration(), d);
        }
    }

    #[test]
    fn elliptic_pi_inc() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;
        let eval = |n: f64, (phi0, phi1): (f64, f64), (m0, m1): (f64, f64)| {
            let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
            n.elliptic_pi_inc(
                &TupperIntervalSet::from(dec_interval!(phi0, phi1).unwrap()),
                &TupperIntervalSet::from(dec_interval!(m0, m1).unwrap()),
            )
        };
        // Checks that the result is a single interval with decoration `d` that contains `inner`,
        // the exact range rounded outward, and exceeds it by at most 4 ulps at each endpoint.
        let check = |n: f64, phi: (f64, f64), m: (f64, f64), inner: Interval, d: Decoration| {
            let y = eval(n, phi, m).into_iter().exactly_one().unwrap();
            assert_tight(y.x, inner.inf(), inner.sup());
            assert_eq!(y.d, d);
        };
        // Checks that the result is a single interval with decoration `d` that contains `inner`
        // and is at most `tol` wider at each endpoint.
        let check_loose =
            |n: f64, phi: (f64, f64), m: (f64, f64), inner: Interval, tol: f64, d: Decoration| {
                let y = eval(n, phi, m).into_iter().exactly_one().unwrap();
                let gap = |a: f64, b: f64| if a == b { 0.0 } else { a - b };
                assert!(inner.subset(y.x), "{y:?}");
                assert!(gap(inner.inf(), y.x.inf()) <= tol, "{y:?}");
                assert!(gap(y.x.sup(), inner.sup()) <= tol, "{y:?}");
                assert_eq!(y.d, d);
            };

        // n < 1, where Π(n; φ | m) is increasing in φ and m.
        check(
            0.5,
            (1.0, 1.0),
            (0.3, 0.3),
            const_interval!(1.2391080217058432, 1.2391080217058434),
            Dac,
        );
        check(
            0.5,
            (0.5, 1.0),
            (0.3, 0.3),
            const_interval!(0.5279413064348476, 1.2391080217058434),
            Dac,
        );
        check(
            0.5,
            (-1.0, -0.5),
            (0.3, 0.3),
            const_interval!(-1.2391080217058434, -0.5279413064348476),
            Dac,
        );
        check(
            -2.0,
            (10.0, 10.0),
            (0.3, 0.3),
            const_interval!(6.2917096512807085, 6.291709651280709),
            Dac,
        );
        assert!(eval(0.5, (1.0, 1.0), (2.0, 2.0)).is_empty());

        // n = 1, where Π(1; φ | m) → +∞ as φ → π/2⁻.
        check(
            1.0,
            (1.0, 1.0),
            (0.3, 0.3),
            const_interval!(1.6522378865952296, 1.6522378865952299),
            Dac,
        );
        check(
            1.0,
            (1.0, 2.0),
            (0.3, 0.3),
            const_interval!(1.6522378865952296, INF),
            Trv,
        );
        assert!(eval(1.0, (2.0, 2.0), (0.3, 0.3)).is_empty());

        // n > 1, where Π(n; φ | m) is the Cauchy principal value beyond the first pole.
        for (phi, y) in [
            (0.5, const_interval!(0.6218761071697494, 0.6218761071697495)),
            (1.0, const_interval!(0.7355901752098629, 0.735590175209863)),
            (
                2.0,
                const_interval!(-0.7346176830017295, -0.7346176830017294),
            ),
            (4.0, const_interval!(1.0382130824715081, 1.0382130824715083)),
        ] {
            check(2.0, (phi, phi), (0.3, 0.3), y, Dac);
        }
        // Beyond π/2, Arb adds 2Π(n | m), which needs `elliptic_pi_n_gt_1.patch`
        // for 1 - m = (1 - n)².
        check(
            1.5,
            (2.0, 2.0),
            (0.75, 0.75),
            const_interval!(-3.071287378573856, -3.0712873785738557),
            Dac,
        );
        // Π(2; φ | m) tends to +∞ at π/4 and to -∞ at 3π/4.
        check_loose(
            2.0,
            (0.7, 0.9),
            (0.3, 0.3),
            const_interval!(1.0918373973013382, INF),
            1e-12,
            Trv,
        );
        check_loose(
            2.0,
            (2.3, 2.4),
            (0.3, 0.3),
            const_interval!(-INF, -1.7894985820971672),
            1e-12,
            Trv,
        );
        check(2.0, (0.7, 2.4), (0.3, 0.3), Interval::ENTIRE, Trv);
        check(
            2.0,
            (1.0, 1.0),
            (0.2, 0.21),
            const_interval!(0.7454455930779664, 0.7464180473807187),
            Dac,
        );
        // Π(2; 4 | m) attains the maximum at m = -2.845…, and tends to -∞ as m → 1⁻.
        check_loose(
            2.0,
            (4.0, 4.0),
            (-3.0, -2.5),
            const_interval!(1.7446784726779848, 1.7464976102535527),
            0.1,
            Dac,
        );
        check_loose(
            2.0,
            (4.0, 4.0),
            (-5.0, 2.0),
            const_interval!(-INF, 1.7464976102535527),
            INF,
            Trv,
        );
        // In the second period, where Π(2; φ | m) = 2 Π(2 | m) + Π(2; φ - π | m).
        check_loose(
            2.0,
            (3.3, 3.4),
            (0.3, 0.3),
            const_interval!(-0.14231561957554273, -0.031968409195097594),
            1e-12,
            Dac,
        );
        check_loose(
            2.0,
            (4.0, 4.1),
            (0.3, 0.3),
            const_interval!(0.5559412241311955, 1.0382130824715083),
            1e-12,
            Dac,
        );
        // At the boundary of the domain m sin²φ = 1, where φ = π/4 for m = 2.
        check_loose(
            4.0,
            (0.7, 1.0),
            (2.0, 2.0),
            const_interval!(-0.2217095718832212, 0.25157592727925226),
            1e-12,
            Trv,
        );
        // Over an unbounded range of m, where Π(n; φ | m) → 0 as m → -∞.
        check_loose(
            2.0,
            (4.0, 4.0),
            (-INF, -76.0),
            const_interval!(0.0, 0.9537904910854992),
            1e-15,
            Dac,
        );
        // For m = 1, Π(2; φ | 1) is defined for φ < π/2, and tends to -∞ as φ → π/2⁻.
        check_loose(
            2.0,
            (1.56, 1.5733),
            (1.0, 1.0),
            const_interval!(-INF, -3.975119727982719),
            1e-12,
            Trv,
        );
        check_loose(
            2.0,
            (FRAC_PI_2_RD, 2.0),
            (1.0, 1.0),
            const_interval!(-INF, -36.7785528935484),
            1e-12,
            Trv,
        );
        // Over ranges of m that cross the boundary of the domain.
        check_loose(
            2.0,
            (1.0, 1.2),
            (1.0, 1.4),
            const_interval!(-1.2309907540352548, 0.5023583444733716),
            1e-12,
            Trv,
        );
        check_loose(
            0.5,
            (0.0, 0.5),
            (0.5, INF),
            const_interval!(0.0, 0.8552814565676785),
            1e-12,
            Trv,
        );
        check_loose(
            1.0,
            (0.5, 2.0),
            (1.5, 1.5),
            const_interval!(0.588223088105312, 3.089262047636771),
            1e-12,
            Trv,
        );
        // For large φ, rounding in the reduction to φ - jπ must not carry it past the next pole.
        let a = 911061869541044.6f64;
        let b = f64::from_bits(a.to_bits() + 1);
        let y = eval(1.01, (a, b), (0.3, 0.3))
            .into_iter()
            .exactly_one()
            .unwrap();
        for phi in [a, b] {
            let z = eval(1.01, (phi, phi), (0.3, 0.3));
            let z = z.into_iter().exactly_one().unwrap();
            assert!(z.x.subset(y.x), "{y:?} {z:?}");
        }
        // Where an endpoint of φ is in the enclosure of a pole, the values on either side of it
        // must be enclosed: below the pole at π/4, at the pole at π - θ in the second period,
        // and on the boundary of the domain just above the pole, for m just below n.
        for (n, phi, m, y) in [
            (
                2.0,
                (FRAC_PI_4, FRAC_PI_4),
                (0.3, 0.31),
                const_interval!(20.55247327237239, 20.61065021979686),
            ),
            (
                1.01,
                (1.6704649792860575, 1.6704649792860575),
                (0.3, 0.31),
                const_interval!(-197.1948926898391, -195.7853836915707),
            ),
            (
                2.0,
                (0.7, 0.9),
                (1.9999999999999998, 1.9999999999999998),
                const_interval!(-0.599070117367796, 1.81473166581672),
            ),
        ] {
            let z = eval(n, phi, m).into_iter().exactly_one().unwrap();
            assert!(y.subset(z.x), "{z:?}");
        }
        // Just above the pole with m just below n, where the infimum is on the boundary of the domain
        // and G in DLMF 19.7.8 is prone to cancellation.
        check_loose(
            2.0,
            (0.7853981633974485, 0.7853981633974487),
            (1.9999999999999685, 1.9999999999999991),
            const_interval!(-0.5990701173677965, INF),
            1e-6,
            Trv,
        );
        // For m = n, the pole is on the boundary of the domain, and Π(n; φ | n) → +∞ there.
        check_loose(
            1.5,
            (0.95, 0.96),
            (1.5, 1.5),
            const_interval!(14.922639271039318, INF),
            1e-12,
            Trv,
        );

        // Over ranges of n.
        for (n, phi, m, ys, tol, d) in [
            // Across n = 1, but below the first pole.
            (
                (0.5, 1.25),
                (0.5, 1.0),
                (0.3, 0.3),
                vec![(0.5279413064348476, 2.233125605447463)],
                1e-15,
                Dac,
            ),
            // For an inexact constant n just above 1. Beyond π/2, Arb adds 2Π(n | m), which
            // `elliptic_pi_n_gt_1.patch` computes from Π(m/n | m).
            (
                (1.000000000000282, 1.0000000000002827),
                (4.0, 4.0),
                (0.9999999994865674, 0.9999999994865674),
                vec![(-3893924697.141, -3893921330.852)],
                1e4,
                Dac,
            ),
            // Across the first pole.
            (
                (1.25, 2.0),
                (1.0, 1.0),
                (0.3, 0.3),
                vec![(0.7355901752098629, INF)],
                0.1,
                Trv,
            ),
            // Beyond the first pole.
            (
                (2.0, 2.5),
                (1.0, 1.0),
                (0.3, 0.3),
                vec![(0.4361037802879424, 0.7355901752098629)],
                0.1,
                Dac,
            ),
            (
                (2.0, INF),
                (1.0, 1.0),
                (0.3, 0.3),
                vec![(0.0, 0.7355901752098629)],
                1.0,
                Dac,
            ),
            // On the boundary of the domain.
            (
                (2.0, INF),
                (1.0, 1.2),
                (1.4, 1.4),
                vec![(-0.8715231452945268, 0.0)],
                1.0,
                Trv,
            ),
            // Outside the domain, where φ is the f64 value just above sin⁻¹(1/√m).
            (
                (4.0, 5.0),
                (0.5426391022496528, 0.5426391022496528),
                (3.75, 3.75),
                vec![],
                0.0,
                Trv,
            ),
            // For |φ| > π/2, Π(n; φ | m) tends to +∞ as n → 1⁻, but not as n → 1⁺.
            (
                (0.9, 1.1),
                (4.0, 4.0),
                (0.3, 0.3),
                vec![
                    (12.514863674788224, INF),
                    (0.5053716837977208, 0.6473472771421606),
                ],
                1e-14,
                Trv,
            ),
            // Π(n; φ | m) → -∞ as m → 1⁻.
            (
                (1.0, 1.1),
                (4.0, 4.0),
                (0.3, 1.0),
                vec![(-INF, 0.6473472771421606)],
                1e-14,
                Trv,
            ),
        ] {
            let n = TupperIntervalSet::from(dec_interval!(n.0, n.1).unwrap());
            let zs = n.elliptic_pi_inc(
                &TupperIntervalSet::from(dec_interval!(phi.0, phi.1).unwrap()),
                &TupperIntervalSet::from(dec_interval!(m.0, m.1).unwrap()),
            );
            assert_close(&zs, &ys, tol);
            assert_eq!(zs.decoration(), d);
        }
        // Where n is an endpoint of an enclosure of csc²φ, i.e., possibly at the pole.
        let phi = 1.25;
        let s = ONE / i(phi).sin().sqr();
        for n in [s.inf(), s.sup()] {
            let z = TupperIntervalSet::from(dec_interval!(n, 2.0).unwrap()).elliptic_pi_inc(
                &TupperIntervalSet::from(dec_interval!(phi, phi).unwrap()),
                &TupperIntervalSet::from(dec_interval!(0.3, 0.31).unwrap()),
            );
            assert!(z.iter().all(|z| z.x.sup() == INF), "{z:?}");
        }
    }
}
