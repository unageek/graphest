use crate::{
    arb::Acb,
    arb_interval_set_ops::{
        cached_in_map, eval_until_accurate,
        exp_log::{exp, ln},
        gamma::arb_gamma,
        is_accurate, monotone_on_box, monotone_over, unimodal_over, CacheMap, ARB_PREC, MAX_TO_INF,
        N_INF_TO_MIN, ONE, ZERO, ZERO_TO_INF, ZERO_TO_ONE,
    },
    interval_set::TupperIntervalSet,
    interval_set_ops::i,
};
use inari::{interval, Interval};
use std::cell::RefCell;

impl TupperIntervalSet {
    impl_arb_op!(
        inverse_gamma_inc_lower_regularized(a, y),
        {
            // P(a, x) is increasing in x and decreasing in a; see `gamma_inc_lower_regularized`.
            // So P⁻¹(a, y) is increasing in a and y. It tends to ∞ as y → 1⁻, to 0 as a → 0⁺
            // for 0 ≤ y < 1, and to ∞ as a → ∞ for 0 < y < 1.
            let a = a.intersection(ZERO_TO_INF);
            let y = y.intersection(ZERO_TO_ONE);
            monotone_on_box(
                |(a, t)| {
                    if t == 1.0 {
                        MAX_TO_INF
                    } else if a == 0.0 || t == 0.0 {
                        ZERO
                    } else if a == f64::INFINITY {
                        MAX_TO_INF
                    } else {
                        arb_inverse_gamma_inc_lower_regularized(a, t)
                    }
                },
                (a.inf(), y.inf()),
                (a.sup(), y.sup()),
            )
        },
        gt!(a, 0.0) & ge!(y, 0.0) & lt!(y, 1.0)
    );

    impl_arb_op!(
        inverse_gamma_inc_regularized(a, y),
        {
            // Q⁻¹(a, y) = P⁻¹(a, 1 - y) is increasing in a and decreasing in y.
            let a = a.intersection(ZERO_TO_INF);
            let y = y.intersection(ZERO_TO_ONE);
            monotone_on_box(
                |(a, t)| {
                    if t == 0.0 {
                        MAX_TO_INF
                    } else if a == 0.0 || t == 1.0 {
                        ZERO
                    } else if a == f64::INFINITY {
                        MAX_TO_INF
                    } else {
                        arb_inverse_gamma_inc_regularized(a, t)
                    }
                },
                (a.inf(), y.sup()),
                (a.sup(), y.inf()),
            )
        },
        gt!(a, 0.0) & gt!(y, 0.0) & le!(y, 1.0)
    );
}

/// Returns an enclosure of P⁻¹(a, y), where a > 0 and 0 < y < 1.
fn arb_inverse_gamma_inc_lower_regularized(a: f64, y: f64) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::arb_hypgeom_gamma_lower_inv;
    thread_local! {
        static CACHE: CacheMap<[Interval; 2]> = RefCell::default();
    }
    cached_in_map(&CACHE, [a, y].map(i), || {
        let [a, y] = [a, y].map(|x| Arb::from_interval(i(x)));
        let mut x = Arb::new();
        eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
            unsafe {
                arb_hypgeom_gamma_lower_inv(x.as_mut_ptr(), a.as_ptr(), y.as_ptr(), prec);
            }
            x.to_interval().intersection(ZERO_TO_INF)
        })
    })
}

/// Returns an enclosure of Q⁻¹(a, y), where a > 0 and 0 < y < 1.
fn arb_inverse_gamma_inc_regularized(a: f64, y: f64) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::arb_hypgeom_gamma_upper_inv;
    thread_local! {
        static CACHE: CacheMap<[Interval; 2]> = RefCell::default();
    }
    cached_in_map(&CACHE, [a, y].map(i), || {
        let [a, y] = [a, y].map(|x| Arb::from_interval(i(x)));
        let mut x = Arb::new();
        eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
            unsafe {
                arb_hypgeom_gamma_upper_inv(x.as_mut_ptr(), a.as_ptr(), y.as_ptr(), prec);
            }
            x.to_interval().intersection(ZERO_TO_INF)
        })
    })
}

arb_fn!(
    arb_expint(n, x),
    arb_hypgeom_expint(n, n, x, ARB_PREC),
    Interval::ENTIRE
);

/// Returns an enclosure of Eₙ(x).
fn arb_exp_integral_e(n: Interval, x: Interval) -> Interval {
    if n.inf() > 1.0 && x.inf() > 0.0 {
        // e^(-x)/(x + n) < Eₙ(x) < e^(-x)/(x + n - 1), which follows from
        // p E_(p+1)(x) = e^(-x) - x E_p(x) (DLMF 8.19.12) with p = n and n - 1,
        // since E_p(x) is decreasing in p.
        let e = (-x).exp();
        let y = interval!((e / (x + n)).inf(), (e / (x + n - ONE)).sup()).unwrap();
        if is_accurate(y) {
            // Arb takes long for large n, e.g., about 1 ms for n = 10^20 and x = 1.
            return y;
        }
        // Arb fails for some arguments, e.g., n = 10^6 and x = 10^-300.
        y.intersection(arb_expint(n, x))
    } else {
        arb_expint(n, x)
    }
}

/// Returns an enclosure of Eₛ(z).
pub(crate) fn complex_exp_integral_e_at(s: &Acb, z: [f64; 2]) -> Acb {
    use graphest_flint_sys::acb_hypgeom_expint;
    let z = Acb::from_f64s(z[0], z[1]);
    let mut w = Acb::new();
    unsafe {
        acb_hypgeom_expint(w.as_mut_ptr(), s.as_ptr(), z.as_ptr(), ARB_PREC);
    }
    w
}

/// Returns an enclosure of Eₙ(x). `x` must be nonnegative, or nonpositive if n = 0, -1, -2, ….
pub(crate) fn exp_integral_e(n: Interval, x: Interval) -> Interval {
    if x.inf() >= 0.0 {
        exp_integral_e_decreasing(n, x)
    } else if n.inf() % 2.0 == 0.0 {
        exp_integral_e_neg_unimodal(n, x)
    } else {
        exp_integral_e_neg_increasing(n, x)
    }
}

/// Returns an enclosure of Eₙ(x) for x ⊆ [0, +∞], on which Eₙ is decreasing.
fn exp_integral_e_decreasing(n: Interval, x: Interval) -> Interval {
    monotone_over(x, false, |t| {
        if t == f64::INFINITY {
            ZERO
        } else if t == 0.0 && n.inf() <= 1.0 {
            // Eₙ(x) → +∞ as x → 0⁺ for n ≤ 1, whereas Eₙ(0) = 1/(n - 1) > 0 for n > 1.
            ZERO_TO_INF
        } else {
            // For x ≥ 0, Eₙ(x) = ∫_1^∞ e^(-x t) t^(-n) dt is decreasing in n, and tends to +∞
            // as n → -∞ and to 0 as n → +∞. It is evaluated at the endpoints of `n`,
            // which is tighter than over the ball.
            monotone_over(n, false, |n| {
                if n == f64::NEG_INFINITY {
                    MAX_TO_INF
                } else if n == f64::INFINITY {
                    ZERO
                } else {
                    arb_exp_integral_e(i(n), i(t))
                }
            })
        }
    })
    .intersection(ZERO_TO_INF)
}

/// Returns an enclosure of Eₙ(x) for x ⊆ [-∞, 0], where n = -1, -3, -5, …,
/// on which Eₙ is increasing from -∞ to +∞.
fn exp_integral_e_neg_increasing(n: Interval, x: Interval) -> Interval {
    monotone_over(x, true, |t| {
        if t == f64::NEG_INFINITY {
            N_INF_TO_MIN
        } else if t == 0.0 {
            MAX_TO_INF
        } else {
            arb_exp_integral_e(n, i(t))
        }
    })
}

/// Returns an enclosure of Eₙ(x) for x ⊆ [-∞, 0], where n = 0, -2, -4, ….
///
/// On (-∞, 0), Eₙ tends to -∞ at both ends and has a single critical point r, where
/// E_(n-1)(r) = 0, and thus Eₙ(r) = -e^(-r)/(1 - n) by DLMF 8.19.12.
fn exp_integral_e_neg_unimodal(n: Interval, x: Interval) -> Interval {
    if x.is_singleton() {
        return arb_exp_integral_e(n, x);
    }
    let a = x.inf();
    let b = x.sup();
    let ends = |t: f64| {
        if t == f64::NEG_INFINITY || t == 0.0 {
            (f64::NEG_INFINITY, f64::NEG_INFINITY)
        } else {
            let y = arb_exp_integral_e(n, i(t));
            (y.inf(), y.sup())
        }
    };
    let (inf_a, sup_a) = ends(a);
    let (inf_b, sup_b) = ends(b);
    let inf = inf_a.min(inf_b);
    // Eₙ' = -E_(n-1), which is positive on (-∞, r) and negative on (r, 0).
    let increasing = b < 0.0 && arb_exp_integral_e(n - ONE, i(b)).sup() < 0.0;
    let decreasing = a > f64::NEG_INFINITY && arb_exp_integral_e(n - ONE, i(a)).inf() > 0.0;
    let sup = if increasing {
        sup_b
    } else if decreasing {
        sup_a
    } else {
        // r can be in x, and Eₙ(r) ≤ -e^(-b)/(1 - n).
        let sup_r = (-(-i(b)).exp() / (ONE - n)).sup();
        sup_a.max(sup_b).max(sup_r)
    };
    interval!(inf, sup).unwrap()
}

/// Returns an enclosure of γ(a, x), or P(a, x) if `regularized` is `true`.
fn arb_gamma_lower(a: Interval, x: Interval, regularized: bool) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::arb_hypgeom_gamma_lower;
    thread_local! {
        static CACHE: CacheMap<(Interval, Interval, bool)> = RefCell::default();
    }
    cached_in_map(&CACHE, (a, x, regularized), || {
        let [a, x] = [a, x].map(Arb::from_interval);
        let mut y = Arb::new();
        eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
            unsafe {
                arb_hypgeom_gamma_lower(
                    y.as_mut_ptr(),
                    a.as_ptr(),
                    x.as_ptr(),
                    regularized.into(),
                    prec,
                );
            }
            y.to_interval()
        })
    })
}

/// Returns an enclosure of Γ(a, x), or Q(a, x) if `regularized` is `true`.
fn arb_gamma_upper(a: Interval, x: Interval, regularized: bool) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::arb_hypgeom_gamma_upper;
    thread_local! {
        static CACHE: CacheMap<(Interval, Interval, bool)> = RefCell::default();
    }
    cached_in_map(&CACHE, (a, x, regularized), || {
        // Arb can lose all precision for tiny a, e.g., in Γ(10^-300, 10^-300),
        // or give up, e.g., in Γ(-10^250, 10^300). So we retry with higher precision.
        let [a, x] = [a, x].map(Arb::from_interval);
        let mut y = Arb::new();
        eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
            unsafe {
                arb_hypgeom_gamma_upper(
                    y.as_mut_ptr(),
                    a.as_ptr(),
                    x.as_ptr(),
                    regularized.into(),
                    prec,
                );
            }
            y.to_interval()
        })
    })
}

/// Returns an enclosure of Γ(a, x) for x ⊆ [0, +∞], or for any x if a is a positive integer.
pub(crate) fn gamma_inc(a: Interval, x: Interval) -> Interval {
    // ∂Γ(a, x)/∂x = -x^(a-1) e^(-x).
    let f = |x| gamma_inc_at(a.inf(), x);
    if x.inf() < 0.0 && a.inf() % 2.0 == 0.0 {
        return unimodal_over(x, 0.0, true, f);
    }
    if x.inf() < 0.0 || a.is_singleton() {
        return monotone_over(x, false, f);
    }
    let f = |a| gamma_inc_at(a, x.inf());
    let max = f(a.inf()).sup().max(f(a.sup()).sup());
    // ∂Γ(a, x)/∂a = ∫ₓ^∞ t^(a-1) e^(-t) log(t) dt is nonnegative for x ≥ 1, and for a ≥ 1.5,
    // since it is then at least Γ'(a) > 0 for x ≤ 1. Γ(a, x) is log-convex in a since tᵃ⁻¹ e⁻ᵗ is.
    let f = |a| gamma_inc_at(a, x.sup());
    let min = if x.sup() >= 1.0 || a.inf() >= 1.5 {
        f(a.inf()).inf()
    } else {
        log_convex_min(a, f64::NEG_INFINITY, f)
    };
    interval!(min, max).unwrap()
}

/// Returns an enclosure of Γ(a, x) or of its limit.
fn gamma_inc_at(a: f64, x: f64) -> Interval {
    if x == f64::INFINITY {
        ZERO
    } else if x == f64::NEG_INFINITY {
        if a % 2.0 == 0.0 {
            N_INF_TO_MIN
        } else {
            MAX_TO_INF
        }
    } else if a == f64::INFINITY || x == 0.0 && a <= 0.0 {
        MAX_TO_INF
    } else if a == f64::NEG_INFINITY {
        if x >= 1.0 {
            ZERO
        } else {
            MAX_TO_INF
        }
    } else {
        let y = arb_gamma_upper(i(a), i(x), false);
        if x >= 0.0 {
            y.intersection(ZERO_TO_INF)
        } else {
            y
        }
    }
}

/// Returns an enclosure of γ(a, x) for x ⊆ [0, +∞], or for any x if a is a positive integer,
/// where a ≥ 0.
pub(crate) fn gamma_inc_lower(a: Interval, x: Interval) -> Interval {
    // ∂γ(a, x)/∂x = x^(a-1) e^(-x).
    let f = |x| gamma_inc_lower_at(a.inf(), x);
    if x.inf() < 0.0 && a.inf() % 2.0 == 0.0 {
        return unimodal_over(x, 0.0, false, f);
    }
    if x.inf() < 0.0 || a.is_singleton() {
        return monotone_over(x, true, f);
    }
    let f = |a| gamma_inc_lower_at(a, x.sup());
    let max = f(a.inf()).sup().max(f(a.sup()).sup());
    // For a > 0, ∂γ(a, x)/∂a = ∫₀ˣ t^(a-1) e^(-t) log(t) dt is negative for x ≤ 1, and γ(a, x) is
    // log-convex in a since tᵃ⁻¹ e⁻ᵗ is.
    let f = |a| gamma_inc_lower_at(a, x.inf());
    let min = if x.inf() <= 1.0 {
        f(a.sup()).inf()
    } else {
        log_convex_min(a, 0.0, f)
    };
    interval!(min, max).unwrap()
}

/// Returns an enclosure of γ(a, x) or of its limit.
fn gamma_inc_lower_at(a: f64, x: f64) -> Interval {
    if x == 0.0 {
        ZERO
    } else if x == f64::NEG_INFINITY {
        if a % 2.0 == 0.0 {
            MAX_TO_INF
        } else {
            N_INF_TO_MIN
        }
    } else if a == 0.0 {
        MAX_TO_INF
    } else if a == f64::INFINITY {
        if x <= 1.0 {
            ZERO
        } else {
            MAX_TO_INF
        }
    } else if x == f64::INFINITY {
        arb_gamma(i(a))
    } else {
        let y = arb_gamma_lower(i(a), i(x), false);
        if a > 0.0 && x > 0.0 {
            y.intersection(ZERO_TO_INF)
        } else {
            y
        }
    }
}

/// Returns an enclosure of P(a, x) for x ⊆ [0, +∞], or for any x if a is a positive integer,
/// where a ≥ 0.
pub(crate) fn gamma_inc_lower_regularized(a: Interval, x: Interval) -> Interval {
    let f = |x| gamma_inc_lower_regularized_at(a.inf(), x);
    // ∂P(a, x)/∂x = x^(a-1) e^(-x) / Γ(a).
    if x.inf() < 0.0 {
        return if a.inf() % 2.0 == 0.0 {
            unimodal_over(x, 0.0, false, f)
        } else {
            monotone_over(x, true, f)
        };
    }
    // For a > 0 and x > 0, 1 - P(a, x) = Pr(X > x) for a gamma variate X with shape a,
    // which increases with a, since the sum of independent gamma variates with shapes a
    // and δ is a gamma variate with shape a + δ. So P(a, x) is decreasing in a.
    monotone_on_box(
        |(a, x)| gamma_inc_lower_regularized_at(a, x),
        (a.sup(), x.inf()),
        (a.inf(), x.sup()),
    )
}

/// Returns an enclosure of P(a, x) or of its limit.
fn gamma_inc_lower_regularized_at(a: f64, x: f64) -> Interval {
    if x == f64::NEG_INFINITY {
        if a % 2.0 == 0.0 {
            MAX_TO_INF
        } else {
            N_INF_TO_MIN
        }
    } else if x == 0.0 || a == f64::INFINITY {
        ZERO
    } else if x == f64::INFINITY || a == 0.0 {
        ONE
    } else {
        let y = arb_gamma_lower(i(a), i(x), true);
        if a > 0.0 && x > 0.0 {
            y.intersection(ZERO_TO_ONE)
        } else {
            y
        }
    }
}

/// Returns an enclosure of Q(a, x) for x ⊆ [0, +∞], or for any x if a is a positive integer,
/// where a ≥ 0.
pub(crate) fn gamma_inc_regularized(a: Interval, x: Interval) -> Interval {
    // Q(a, x) = 1 - P(a, x); see `gamma_inc_lower_regularized`.
    let f = |x| gamma_inc_regularized_at(a.inf(), x);
    if x.inf() < 0.0 {
        return if a.inf() % 2.0 == 0.0 {
            unimodal_over(x, 0.0, true, f)
        } else {
            monotone_over(x, false, f)
        };
    }
    monotone_on_box(
        |(a, x)| gamma_inc_regularized_at(a, x),
        (a.inf(), x.sup()),
        (a.sup(), x.inf()),
    )
}

/// Returns an enclosure of Q(a, x) or of its limit.
fn gamma_inc_regularized_at(a: f64, x: f64) -> Interval {
    if x == 0.0 || !x.is_finite() || a == 0.0 || a == f64::INFINITY {
        return ONE - gamma_inc_lower_regularized_at(a, x);
    }
    let y = arb_gamma_upper(i(a), i(x), true);
    if a > 0.0 && x > 0.0 {
        y.intersection(ZERO_TO_ONE)
    } else {
        y
    }
}

/// Returns a lower bound of f over x, where f is a positive function on (`min`, +∞) whose
/// logarithm is convex, given a function as in [`monotone_over`].
fn log_convex_min(x: Interval, min: f64, f: impl Fn(f64) -> Interval) -> f64 {
    let (a, b) = (x.inf(), x.sup());
    // For t ∈ [a, b] and p > b, f(t) ≥ f(b) (f(b) / f(p))^((b - t) / (p - b)) by the convexity.
    // The same holds if a and b are exchanged and p < a. `scale` is the distance between p and x.
    // If it is too small, the rounding errors of f(b) / f(p) dominate.
    let scale = if x.is_common_interval() {
        (b - a).max(x.mag().max(1.0) * f64::EPSILON.sqrt())
    } else {
        1.0
    };
    let bound = |a: f64, b: f64, p: f64| {
        if !b.is_finite() || p <= min {
            return 0.0;
        }
        let y = f(b);
        let q = (y / f(p)).inf();
        if q >= 1.0 {
            return y.inf();
        }
        if !a.is_finite() || q == 0.0 {
            return 0.0;
        }
        let exponent = (i(b) - i(a)) / (i(p) - i(b));
        (y * exp(exponent * ln(i(q)))).inf()
    };
    let y = bound(a, b, b + scale);
    y.max(bound(b, a, a - scale)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::assert_tight;
    use inari::*;
    use itertools::{iproduct, Itertools};

    /// Checks that f(a, x) is an interval that contains [y0, y1], the exact range rounded
    /// outward, and exceeds it by at most 4 ulps at each endpoint.
    fn check_gamma_inc(
        f: fn(Interval, Interval) -> Interval,
        a: [f64; 2],
        x: [f64; 2],
        [y0, y1]: [f64; 2],
    ) {
        let [a, x] = [a, x].map(|[a, b]| interval!(a, b).unwrap());
        assert_tight(f(a, x), y0, y1);
    }

    #[test]
    fn gamma_inc() {
        const INF: f64 = f64::INFINITY;
        for (a, x, y) in [
            ([0.5; 2], [0.0; 2], [1.7724538509055159, 1.772453850905516]),
            (
                [0.5; 2],
                [0.0, 1.0],
                [0.27880558528066196, 1.772453850905516],
            ),
            ([0.5; 2], [1e299, 1e300], [0.0; 2]),
            ([-1.0; 2], [0.0, 1.0], [0.14849550677592202, INF]),
            ([-1e250; 2], [1e300; 2], [0.0; 2]),
            // x can be negative if a is a positive integer.
            ([1.0; 2], [-1e300, -1e299], [f64::MAX, INF]),
            ([2.0; 2], [-1.0; 2], [0.0; 2]),
            ([2.0; 2], [-INF, 1.0], [-INF, 1.0]),
            ([3.0; 2], [-1.0; 2], [2.718281828459045, 2.7182818284590455]),
            ([3.0; 2], [-INF, INF], [0.0, INF]),
            ([4.0; 2], [-1.0, 1.0], [5.43656365691809, 6.0]),
            (
                [4.0; 2],
                [-10.0; 2],
                [-16607955.209284265, -16607955.209284263],
            ),
            // Γ(a, x) increases with a for x ≥ 1, and for a ≥ 1.5.
            (
                [-2.0, 3.0],
                [1.0, 2.0],
                [0.007533344949453973, 1.8393972058572117],
            ),
            (
                [2.0, 3.0],
                [0.5, 2.0],
                [0.40600584970983805, 1.9712246440660588],
            ),
            ([-INF, 0.5], [1.0, 2.0], [0.0, 0.27880558528066196]),
            ([2.0, INF], [0.5, 2.0], [0.40600584970983805, INF]),
        ] {
            check_gamma_inc(super::gamma_inc, a, x, y);
        }
        // Γ(a, 1/10) has the minimum 0.85987… at a = 1.35885….
        let y = super::gamma_inc(const_interval!(1.25, 1.5), i(0.1));
        assert!((0.82..=0.8598736716820623).contains(&y.inf()), "{y:?}");
    }

    #[test]
    fn gamma_inc_lower() {
        const INF: f64 = f64::INFINITY;
        for (a, x, y) in [
            ([0.5; 2], [2.0; 2], [1.6918067329451982, 1.6918067329451985]),
            (
                [1.0; 2],
                [1e-6; 2],
                [9.999995000001665e-7, 9.999995000001667e-7],
            ),
            (
                [2.5; 2],
                [1.0, INF],
                [0.20053759629003473, 1.329340388179137],
            ),
            // x can be negative if a is a positive integer.
            ([2.0; 2], [-2.0; 2], [8.389056098930649, 8.38905609893065]),
            ([2.0; 2], [-INF, -1.0], [1.0, INF]),
            (
                [3.0; 2],
                [-10.0; 2],
                [-1806168.1951741509, -1806168.1951741506],
            ),
            ([3.0; 2], [-INF, INF], [-INF, 2.0]),
            // γ(a, x) decreases with a for x ≤ 1.
            (
                [0.5, 3.0],
                [1.0; 2],
                [0.16060279414278839, 1.4936482656248542],
            ),
            ([0.0, 3.0], [1.0; 2], [0.16060279414278839, INF]),
            ([0.5, INF], [1.0; 2], [0.0, 1.4936482656248542]),
        ] {
            check_gamma_inc(super::gamma_inc_lower, a, x, y);
        }
        // γ(a, 3) has the minimum 0.77794… at a = 1.68598….
        let y = super::gamma_inc_lower(const_interval!(1.5, 1.75), i(3.0));
        assert!((0.75..=0.7779472177551485).contains(&y.inf()), "{y:?}");
        // Arb returns [-∞, +∞] for a = 1e200.
        let y = super::gamma_inc_lower(const_interval!(1e200, 1e300), i(3.0));
        assert_eq!(y, ZERO_TO_INF);
    }

    #[test]
    fn gamma_inc_regularized() {
        const INF: f64 = f64::INFINITY;
        for (a, x, p, q) in [
            (
                [1.5; 2],
                [1e-10; 2],
                [7.522527780185399e-16, 7.5225277801854e-16],
                [0.9999999999999992, 0.9999999999999993],
            ),
            (
                [1.5; 2],
                [0.0, 2.0],
                [0.0, 0.7385358700508894],
                [0.2614641299491106, 1.0],
            ),
            // x can be negative if a is a positive integer.
            (
                [3.0; 2],
                [-2.0, 1.0],
                [-6.38905609893065, 0.0803013970713942],
                [0.9196986029286057, 7.38905609893065],
            ),
            (
                [2.0; 2],
                [-2.0, 1.0],
                [0.0, 8.38905609893065],
                [-7.38905609893065, 1.0],
            ),
            ([2.0; 2], [-INF, 0.0], [0.0, INF], [-INF, 1.0]),
            // P(a, x) decreases with a for a ≥ 0.
            (
                [0.5, 3.0],
                [1.0, 2.0],
                [0.08030139707139419, 0.9544997361036417],
                [0.04550026389635841, 0.9196986029286058],
            ),
            (
                [0.0, 3.0],
                [1.0; 2],
                [0.08030139707139419, 1.0],
                [0.0, 0.9196986029286058],
            ),
            (
                [0.5, INF],
                [1.0; 2],
                [0.0, 0.8427007929497149],
                [0.1572992070502851, 1.0],
            ),
            ([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]),
        ] {
            check_gamma_inc(super::gamma_inc_lower_regularized, a, x, p);
            check_gamma_inc(super::gamma_inc_regularized, a, x, q);
        }
    }

    #[test]
    fn inverse_gamma_inc_regularized() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;
        let p = |a: Interval, y: (f64, f64)| {
            let a = TupperIntervalSet::from(DecInterval::new(a));
            let y = TupperIntervalSet::from(dec_interval!(y.0, y.1).unwrap());
            a.inverse_gamma_inc_lower_regularized(&y)
        };
        let q = |a: Interval, y: (f64, f64)| {
            let a = TupperIntervalSet::from(DecInterval::new(a));
            let y = TupperIntervalSet::from(dec_interval!(y.0, y.1).unwrap());
            a.inverse_gamma_inc_regularized(&y)
        };
        // Checks that `x` is a single interval with decoration `d` that contains `inner`,
        // the exact range rounded outward, and exceeds it by at most 4 ulps at each endpoint.
        let check = |x: TupperIntervalSet, inner: Interval, d: Decoration| {
            let x = x.into_iter().exactly_one().unwrap();
            assert_tight(x.x, inner.inf(), inner.sup());
            assert_eq!(x.d, d);
        };

        check(
            p(i(2.0), (0.3, 0.3)),
            const_interval!(1.0973492107034915, 1.0973492107034917),
            Dac,
        );
        check(
            q(i(2.0), (0.3, 0.3)),
            const_interval!(2.4392164832802044, 2.439216483280205),
            Dac,
        );
        // P⁻¹ is increasing and Q⁻¹ is decreasing in y, and Q⁻¹(a, y) = P⁻¹(a, 1 - y).
        for x in [p(i(2.0), (0.25, 0.75)), q(i(2.0), (0.25, 0.75))] {
            check(
                x,
                const_interval!(0.961278763114777, 2.692634528889696),
                Dac,
            );
        }
        // P⁻¹(a, 0) = Q⁻¹(a, 1) = 0, and P⁻¹(a, y) → +∞ as y → 1⁻ and Q⁻¹(a, y) → +∞ as y → 0⁺.
        for x in [p(i(2.0), (0.0, 0.5)), q(i(2.0), (0.5, 1.0))] {
            check(x, const_interval!(0.0, 1.6783469900166608), Dac);
        }
        for x in [p(i(2.0), (0.5, 1.0)), q(i(2.0), (0.0, 0.5))] {
            check(x, const_interval!(1.6783469900166605, INF), Trv);
        }

        // An inexact parameter.
        let third = interval!(1.0 / 3.0, (1.0f64 / 3.0).next_up()).unwrap();
        for x in [p(third, (0.5, 0.5)), q(third, (0.5, 0.5))] {
            check(
                x,
                const_interval!(0.09551526744493126, 0.09551526744493131),
                Dac,
            );
        }

        // P⁻¹(a, y) and Q⁻¹(a, y) → 0 as a → 0⁺.
        for x in [
            p(const_interval!(0.0, 2.0), (0.5, 0.5)),
            q(const_interval!(0.0, 2.0), (0.5, 0.5)),
        ] {
            check(x, const_interval!(0.0, 1.6783469900166608), Trv);
        }
        // P⁻¹(a, y) and Q⁻¹(a, y) → ∞ as a → ∞, whereas P⁻¹(a, 0) = Q⁻¹(a, 1) = 0.
        let a = const_interval!(2.0, INF);
        for x in [p(a, (0.5, 0.5)), q(a, (0.5, 0.5))] {
            check(x, const_interval!(1.6783469900166605, INF), Dac);
        }
        for x in [p(a, (0.0, 0.0)), q(a, (1.0, 1.0))] {
            check(x, const_interval!(0.0, 0.0), Dac);
        }

        // Undefined.
        for (a, y) in [(0.0, (0.5, 0.5)), (-1.0, (0.5, 0.5)), (2.0, (1.0, 2.0))] {
            assert!(p(i(a), y).is_empty());
        }
        for (a, y) in [(0.0, (0.5, 0.5)), (-1.0, (0.5, 0.5)), (2.0, (-1.0, 0.0))] {
            assert!(q(i(a), y).is_empty());
        }
    }

    #[test]
    fn gamma_inc_boxes() {
        const INF: f64 = f64::INFINITY;
        let boxes = [-INF, -1.5, 0.0, 0.5, 1.0, 2.0, 3.0, INF]
            .into_iter()
            .array_combinations_with_replacement()
            .filter_map(|[x, y]| interval!(x, y).ok())
            .collect::<Vec<_>>();
        let points = [
            -50.0, -1.5, -0.25, 1e-9, 0.25, 0.75, 1.0, 1.25, 2.0, 2.5, 50.0,
        ]
        .map(i);
        let fs: [fn(Interval, Interval) -> Interval; 4] = [
            super::gamma_inc,
            super::gamma_inc_lower,
            super::gamma_inc_lower_regularized,
            super::gamma_inc_regularized,
        ];
        let fs = fs.into_iter().zip([-INF, 0.0, 0.0, 0.0]);
        for ((f, min_a), &a, &x) in iproduct!(fs, &boxes, &boxes) {
            let is_positive_integer = a.is_singleton() && a.inf() > 0.0 && a.inf() % 1.0 == 0.0;
            if a.inf() < min_a || x.inf() < 0.0 && !is_positive_integer {
                continue;
            }
            let y = f(a, x);
            for (a0, x0) in iproduct!(points, points) {
                if a0.subset(a) && x0.subset(x) {
                    let v = f(a0, x0);
                    assert!(
                        !v.disjoint(y),
                        "{a0:?} ∈ {a:?}, {x0:?} ∈ {x:?}: {v:?}, {y:?}"
                    );
                }
            }
        }
    }
}
