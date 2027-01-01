use crate::{
    arb_interval_set_ops::{
        cached_in_map, eval_until_accurate,
        gamma::{beta_over, gamma_is_positive},
        is_accurate, monotone_on_box, monotone_over, CacheMap, ARB_PREC, MAX_TO_INF, N_INF_TO_MIN,
        N_INF_TO_ZERO, ONE, ONE_TO_INF, ZERO, ZERO_TO_INF, ZERO_TO_ONE,
    },
    interval_set::TupperIntervalSet,
    interval_set_ops::i,
    Ternary,
};
use inari::{interval, Interval};
use smallvec::SmallVec;
use std::cell::RefCell;

impl TupperIntervalSet {
    impl_arb_op!(
        inverse_beta_inc_regularized(y, a, b),
        {
            // Iₓ(a, b) is the distribution function of G_a/(G_a + G_b), where G_a and G_b are
            // independent gamma variates with shapes a and b, which is stochastically increasing
            // in a and decreasing in b. So I⁻¹(y, a, b) is increasing in y and a, and decreasing
            // in b. For 0 < y < 1, it tends to 0 as a → 0⁺ or b → ∞, and to 1 as b → 0⁺ or a → ∞.
            let y = y.intersection(ZERO_TO_ONE);
            let a = a.intersection(ZERO_TO_INF);
            let b = b.intersection(ZERO_TO_INF);
            monotone_on_box(
                |(t, a, b)| {
                    if t == 0.0 {
                        ZERO
                    } else if t == 1.0 {
                        ONE
                    } else if a == 0.0 || b == f64::INFINITY {
                        ZERO
                    } else if b == 0.0 || a == f64::INFINITY {
                        ONE
                    } else {
                        arb_inverse_beta_inc_regularized(a, b, t)
                    }
                },
                (y.inf(), a.inf(), b.sup()),
                (y.sup(), a.sup(), b.inf()),
            )
        },
        gt!(a, 0.0) & gt!(b, 0.0) & ge!(y, 0.0) & le!(y, 1.0)
    );
}

/// The kind of the parameters a, b and a + b of Bₓ(a, b) and Iₓ(a, b), on which their domains
/// and monotonicity depend.
#[derive(Clone, Copy)]
enum BetaIncParamKind {
    /// a = 1, 3, 5, …
    PositiveOdd,
    /// a = 2, 4, 6, …
    PositiveEven,
    /// a = 0, -1, -2, …
    NonPositiveInteger,
    /// a > 0 ∧ a ∉ ℤ.
    PositiveNonInteger,
    /// a < 0 ∧ a ∉ ℤ.
    NegativeNonInteger,
}

impl BetaIncParamKind {
    /// Returns the possible kinds of a, given its enclosure `a`.
    ///
    /// Each kind is paired with an enclosure of the values of a of that kind.
    /// The negative non-integer values are split at the pole of Γ among them, so that Γ has
    /// a constant sign on each part, on which the monotonicity of Iₓ(a, b) depends.
    /// Returns `None` if `a` contains more than one integer.
    fn possible_kinds(a: Interval) -> Option<impl Iterator<Item = (Self, Interval)>> {
        let m = a.inf().ceil();
        let n = a.sup().floor();
        if m < n {
            return None;
        }

        let is_integer_singleton = a.inf() == n && n == a.sup();
        let neg = a.intersection(N_INF_TO_ZERO);
        let neg_parts = if m == n && n < 0.0 {
            [
                interval!(a.inf(), n).unwrap(),
                interval!(n, neg.sup()).unwrap(),
            ]
        } else {
            [neg, Interval::EMPTY]
        };
        let neg_kind = |t: Interval| {
            let is_empty_or_integer = t.is_empty() || t.is_singleton() && t.inf() % 1.0 == 0.0;
            (!is_empty_or_integer).then_some((Self::NegativeNonInteger, t))
        };
        Some(
            [
                (m == n).then(|| {
                    let kind = if n <= 0.0 {
                        Self::NonPositiveInteger
                    } else if n % 2.0 == 1.0 {
                        Self::PositiveOdd
                    } else {
                        Self::PositiveEven
                    };
                    (kind, i(n))
                }),
                (!is_integer_singleton && a.sup() > 0.0)
                    .then(|| (Self::PositiveNonInteger, a.intersection(ZERO_TO_INF))),
                neg_kind(neg_parts[0]),
                neg_kind(neg_parts[1]),
            ]
            .into_iter()
            .flatten(),
        )
    }
}

/// Enclosures of the parameters a and b of Bₓ(a, b) and Iₓ(a, b), and of a + b.
#[derive(Clone, Copy)]
struct BetaIncParams {
    a: Interval,
    b: Interval,
    s: Interval,
}

/// Returns an enclosure of Bₓ(a, b) over `x`, or of Iₓ(a, b) if `regularized` is `true`.
fn arb_beta_lower(a: Interval, b: Interval, x: Interval, regularized: bool) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::arb_hypgeom_beta_lower;
    thread_local! {
        static CACHE: CacheMap<([Interval; 3], bool)> = RefCell::default();
    }
    cached_in_map(&CACHE, ([a, b, x], regularized), || {
        let [a, b, x] = [a, b, x].map(Arb::from_interval);
        let mut y = Arb::new();
        // Arb can lose all precision, e.g., in Bₓ(1.5, 1000) at 64 and 128 bits for x = 1.25.
        // So we retry with higher precision.
        eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
            unsafe {
                arb_hypgeom_beta_lower(
                    y.as_mut_ptr(),
                    a.as_ptr(),
                    b.as_ptr(),
                    x.as_ptr(),
                    regularized.into(),
                    prec,
                );
            }
            y.to_interval()
        })
    })
}

/// Returns an enclosure of I⁻¹(`y`, `a`, `b`), where `a`, `b` > 0 and 0 < `y` < 1.
fn arb_inverse_beta_inc_regularized(a: f64, b: f64, y: f64) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::arb_hypgeom_beta_lower_inv;
    thread_local! {
        static CACHE: CacheMap<[Interval; 3]> = RefCell::default();
    }
    cached_in_map(&CACHE, [a, b, y].map(i), || {
        let [a, b, y] = [a, b, y].map(|x| Arb::from_interval(i(x)));
        let mut x = Arb::new();
        eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
            unsafe {
                arb_hypgeom_beta_lower_inv(
                    x.as_mut_ptr(),
                    a.as_ptr(),
                    b.as_ptr(),
                    y.as_ptr(),
                    prec,
                );
            }
            x.to_interval().intersection(ZERO_TO_ONE)
        })
    })
}

/// Returns an enclosure of Bₓ(a, b). It can be unbounded unless a and b are constants
/// or [`is_beta_inc_monotone`] returns `true`.
pub(crate) fn beta_inc(x: Interval, a: Interval, b: Interval) -> Interval {
    if a.is_singleton() && b.is_singleton() || !is_beta_inc_monotone(x, a, b, false) {
        return beta_inc_over_kinds(x, a, b);
    }
    // The integrand of Bₓ(a, b) (DLMF 8.17.1) is decreasing in a and b on (0, 1).
    let between_0_and_1 = |x: Interval| {
        monotone_on_box(
            beta_inc_at,
            (x.inf(), a.sup(), b.sup()),
            (x.sup(), a.inf(), b.inf()),
        )
    };
    over_parts(
        x,
        |x| beta_inc_below_0(x, a.inf(), b, false),
        between_0_and_1,
        // DLMF 8.17.4
        |x| between_0_and_1(ONE) - beta_inc_below_0(ONE - x, b.inf(), a, false),
    )
}

/// Returns an enclosure of Bₓ(a, b), or its limit if it is undefined, where 0 ≤ x ≤ 1 and a ≥ 0.
fn beta_inc_at((x, a, b): (f64, f64, f64)) -> Interval {
    if x == 0.0 {
        ZERO
    } else if a == 0.0 || x == 1.0 && b <= 0.0 {
        MAX_TO_INF
    } else if a == f64::INFINITY || b == f64::INFINITY {
        ZERO
    } else if x == 1.0 {
        beta_over(i(a), i(b))
    } else if b == f64::NEG_INFINITY {
        MAX_TO_INF
    } else {
        arb_beta_lower(i(a), i(b), i(x), false)
    }
}

/// Returns an enclosure of Bₓ(a, b), or of Iₓ(a, b) if `is_regularized` is `true`, for x ≤ 0 and
/// a ∈ ℤ_{> 0}. b ≥ 0 must hold in the latter case.
fn beta_inc_below_0(x: Interval, a: f64, b: Interval, is_regularized: bool) -> Interval {
    // (-1)ᵃ Bₓ(a, b) is the integral of tᵃ⁻¹ (1 + t)ᵇ⁻¹ for 0 ≤ t ≤ -x (DLMF 8.17.1),
    // and 1/B(a, b) is a polynomial in b with nonnegative coefficients. Therefore,
    // both |Bₓ(a, b)| and |Iₓ(a, b)| are decreasing in x and increasing in b.
    let at = |(t, b): (f64, f64)| {
        if t == 0.0 || b == f64::NEG_INFINITY {
            return ZERO;
        }
        if b == f64::INFINITY {
            return MAX_TO_INF;
        }
        let x = if t == f64::INFINITY {
            N_INF_TO_MIN
        } else {
            i(-t)
        };
        let y = if is_regularized {
            beta_inc_regularized_over_kinds(x, i(a), i(b))
        } else {
            beta_inc_over_kinds(x, i(a), i(b))
        };
        y.abs()
    };
    let y = monotone_on_box(at, (-x.sup(), b.inf()), (-x.inf(), b.sup()));
    if a % 2.0 == 0.0 {
        y
    } else {
        -y
    }
}

/// Returns whether Bₓ(a, b) is defined for constants a and b.
pub(crate) fn beta_inc_domain(x: Interval, a: Interval, b: Interval) -> Ternary {
    domain_over_kinds(beta_inc_param_kinds(a, b), x, beta_inc_domain_of_kind)
}

/// Returns whether Bₓ(a, b) is defined on `x`, where a and b are of the kinds `ka` and `kb`.
fn beta_inc_domain_of_kind((ka, kb): (BetaIncParamKind, BetaIncParamKind), x: Interval) -> Ternary {
    use BetaIncParamKind::*;
    // Bₓ(a, b) is real for x < 0 only if a is an integer, and for x > 1 only if b is
    // a positive integer, and has a pole at x = 0 for a < 0 and at x = 1 for b ≤ 0.
    let lower_bound = match ka {
        // Bₓ(a, b) = Γ(a) x^a 𝐅(a, 1 - b; a + 1; x) (DLMF 8.17.7, 15.2.2) has poles
        // at a = 0, -1, -2, …, and has no limit where they cancel out.
        NonPositiveInteger => return Ternary::False,
        PositiveOdd | PositiveEven => Ternary::True,
        PositiveNonInteger => ge!(x, 0.0),
        NegativeNonInteger => gt!(x, 0.0),
    };
    let upper_bound = match kb {
        PositiveOdd | PositiveEven => Ternary::True,
        PositiveNonInteger => le!(x, 1.0),
        NegativeNonInteger | NonPositiveInteger => lt!(x, 1.0),
    };
    lower_bound & upper_bound
}

/// Returns an enclosure of Bₓ(a, b). It can be unbounded if a or b is not a constant.
fn beta_inc_over_kinds(x: Interval, a: Interval, b: Interval) -> Interval {
    eval_over_kinds(
        beta_inc_param_kinds(a, b),
        x,
        beta_inc_value,
        beta_inc_domain_of_kind,
    )
}

/// Returns the possible kinds of the parameters a and b of Bₓ(a, b), given their enclosures,
/// each paired with enclosures of the values of those kinds and of their sum.
///
/// Returns `None` if `a` or `b` contains more than one integer.
fn beta_inc_param_kinds(
    a: Interval,
    b: Interval,
) -> Option<impl Iterator<Item = ((BetaIncParamKind, BetaIncParamKind), BetaIncParams)>> {
    let mut kinds = SmallVec::<[_; 1]>::new();
    for (ka, a) in BetaIncParamKind::possible_kinds(a)? {
        for (kb, b) in BetaIncParamKind::possible_kinds(b)? {
            kinds.push(((ka, kb), BetaIncParams { a, b, s: a + b }));
        }
    }
    Some(kinds.into_iter())
}

/// Returns an enclosure of Iₓ(a, b). It can be unbounded unless a and b are constants
/// or [`is_beta_inc_monotone`] returns `true`.
pub(crate) fn beta_inc_regularized(x: Interval, a: Interval, b: Interval) -> Interval {
    if a.is_singleton() && b.is_singleton() || !is_beta_inc_monotone(x, a, b, true) {
        return beta_inc_regularized_over_kinds(x, a, b);
    }
    over_parts(
        x,
        |x| beta_inc_below_0(x, a.inf(), b, true),
        // Iₓ(a, b) is increasing in x and b and decreasing in a on (0, 1);
        // see `inverse_beta_inc_regularized`.
        |x| {
            monotone_on_box(
                beta_inc_regularized_at,
                (x.inf(), a.sup(), b.inf()),
                (x.sup(), a.inf(), b.sup()),
            )
        },
        // DLMF 8.17.4
        |x| ONE - beta_inc_below_0(ONE - x, b.inf(), a, true),
    )
}

/// Returns an enclosure of Iₓ(a, b), or its limit if it is undefined, where 0 ≤ x ≤ 1, a ≥ 0,
/// and b ≥ 0. Only one of a and b can be 0 or ∞.
fn beta_inc_regularized_at((x, a, b): (f64, f64, f64)) -> Interval {
    if x == 0.0 {
        ZERO
    } else if x == 1.0 || a == 0.0 || b == f64::INFINITY {
        ONE
    } else if b == 0.0 || a == f64::INFINITY {
        ZERO
    } else {
        arb_beta_lower(i(a), i(b), i(x), true).intersection(ZERO_TO_ONE)
    }
}

/// Returns whether Iₓ(a, b) is defined for constants a and b.
pub(crate) fn beta_inc_regularized_domain(x: Interval, a: Interval, b: Interval) -> Ternary {
    domain_over_kinds(
        beta_inc_regularized_param_kinds(a, b),
        x,
        beta_inc_regularized_domain_of_kind,
    )
}

/// Returns whether Iₓ(a, b) is defined on `x`, where a, b and a + b are of the kinds
/// `ka`, `kb` and `ks`.
fn beta_inc_regularized_domain_of_kind(
    (ka, kb, ks): (BetaIncParamKind, BetaIncParamKind, BetaIncParamKind),
    x: Interval,
) -> Ternary {
    use BetaIncParamKind::*;
    match (ka, kb, ks) {
        // Iₓ(a, b) = Bₓ(a, b) / B(a, b) (DLMF 8.17.2), where B(a, b) = 0 if a + b = 0, -1, -2, …
        // but neither a nor b is, and Iₓ(a, b) has no limit if also a or b is.
        (_, _, NonPositiveInteger) => Ternary::False,
        // Iₓ(a, b) is constant, but has no limit in x, a, and b at x = 0 for a ≤ 0 and at x = 1
        // for b ≤ 0.
        (NonPositiveInteger, _, _) | (_, NonPositiveInteger, _) => {
            let defined_if = |k, condition| match k {
                NegativeNonInteger | NonPositiveInteger => condition,
                _ => Ternary::True,
            };
            defined_if(ka, ne!(x, 0.0)) & defined_if(kb, ne!(x, 1.0))
        }
        // Otherwise, B(a, b) is finite and nonzero.
        _ => beta_inc_domain_of_kind((ka, kb), x),
    }
}

/// Returns an enclosure of Iₓ(a, b). It can be unbounded if a or b is not a constant.
fn beta_inc_regularized_over_kinds(x: Interval, a: Interval, b: Interval) -> Interval {
    eval_over_kinds(
        beta_inc_regularized_param_kinds(a, b),
        x,
        beta_inc_regularized_value,
        beta_inc_regularized_domain_of_kind,
    )
}

/// Returns the possible kinds of the parameters a and b of Iₓ(a, b) and of a + b,
/// given enclosures of a and b, each paired with enclosures of the values of those kinds.
///
/// Returns `None` if `a` or `b` contains more than one integer, or if a + b does and is not
/// positive.
fn beta_inc_regularized_param_kinds(
    a: Interval,
    b: Interval,
) -> Option<
    impl Iterator<
        Item = (
            (BetaIncParamKind, BetaIncParamKind, BetaIncParamKind),
            BetaIncParams,
        ),
    >,
> {
    use BetaIncParamKind::*;
    let mut kinds = SmallVec::<[_; 1]>::new();
    for ((ka, kb), p) in beta_inc_param_kinds(a, b)? {
        // For a + b > 0, Iₓ(a, b) does not depend on whether a + b is an integer.
        if p.s.inf() > 0.0 {
            kinds.push(((ka, kb, PositiveNonInteger), p));
            continue;
        }
        for (ks, s) in BetaIncParamKind::possible_kinds(p.s)? {
            kinds.push(((ka, kb, ks), BetaIncParams { s, ..p }));
        }
    }
    Some(kinds.into_iter())
}

/// Returns an enclosure of Iₓ(a, b).
fn beta_inc_regularized_point(a: Interval, b: Interval, x: f64) -> Interval {
    let y = arb_beta_lower(a, b, i(x), true);
    if is_accurate(y) {
        y
    } else {
        // Arb's Iₓ(a, b) can be [-∞, +∞] if `a` contains a pole of Γ other than 0
        // and is not a point, while its I₁₋ₓ(b, a) is accurate (DLMF 8.17.4).
        y.intersection(ONE - arb_beta_lower(b, a, ONE - i(x), true))
    }
}

/// Returns an enclosure of Iₓ(a, b), where a, b and a + b are of the kinds `ka`, `kb` and `ks`.
fn beta_inc_regularized_value(
    (ka, kb, ks): (BetaIncParamKind, BetaIncParamKind, BetaIncParamKind),
    p: BetaIncParams,
    x: Interval,
) -> Interval {
    use BetaIncParamKind::*;
    let BetaIncParams { a, b, s } = p;
    match (ka, kb, ks) {
        (_, _, NonPositiveInteger) => return Interval::EMPTY,
        // Iₓ(a, b) = Γ(a + b) / Γ(b) x^a 𝐅(a, 1 - b; a + 1; x) (DLMF 8.17.7, 15.2.2),
        // which is 1 for a = 0, and also for a = -1, -2, … (DLMF 15.2.3_5, 5.2.5, 5.2.6).
        (NonPositiveInteger, _, _) => return ONE,
        // Iₓ(a, b) = 1 - I₁₋ₓ(b, a) = 0 (DLMF 8.17.4).
        (_, NonPositiveInteger, _) => return ZERO,
        _ => (),
    }

    // ∂Iₓ(a, b)/∂x = x^(a-1) (1 - x)^(b-1) / B(a, b) (DLMF 8.17.1, 8.17.2),
    // which has the sign of B(a, b) = Γ(a) Γ(b) / Γ(a + b) on (0, 1),
    // and that of (-1)^(a-1) B(a, b) on (-∞, 0) and of (-1)^(b-1) B(a, b) on (1, +∞)
    // for integers a and b, respectively.
    let increasing =
        gamma_is_positive(a.inf()) == (gamma_is_positive(b.inf()) == gamma_is_positive(s.inf()));
    let increasing_below_0 = increasing == matches!(ka, PositiveOdd);
    let increasing_above_1 = increasing == matches!(kb, PositiveOdd);
    let at = |t: f64| {
        if t == f64::NEG_INFINITY {
            // For a = 1, 2, …, Iₓ(a, b) = Bₓ(a, b) / B(a, b) tends to
            // (-1)^a B(a, 1 - a - b) / B(a, b) = 1 as x → -∞ if a + b < 1
            // (DLMF 5.12.1, 5.2.5, 5.2.6), and diverges otherwise (see `beta_inc_value`).
            if s.sup() < 1.0 {
                ONE
            } else if increasing_below_0 {
                N_INF_TO_MIN
            } else {
                MAX_TO_INF
            }
        } else if t == f64::INFINITY {
            // For b = 1, 2, …, Iₓ(a, b) tends to 0 as x → +∞ if a + b < 1,
            // and diverges otherwise (see `beta_inc_value`).
            if s.sup() < 1.0 {
                ZERO
            } else if increasing_above_1 {
                MAX_TO_INF
            } else {
                N_INF_TO_MIN
            }
        } else if t == 0.0 {
            // I₀(a, b) = 0 for a > 0, and Iₓ(a, b) → ∓∞ as x → 0⁺ for a < 0.
            match (ka, increasing) {
                (NegativeNonInteger, true) => N_INF_TO_MIN,
                (NegativeNonInteger, false) => MAX_TO_INF,
                _ => ZERO,
            }
        } else if t == 1.0 {
            // I₁(a, b) = 1 for b > 0, and Iₓ(a, b) → ±∞ as x → 1⁻ for b < 0.
            match (kb, increasing) {
                (NegativeNonInteger, true) => MAX_TO_INF,
                (NegativeNonInteger, false) => N_INF_TO_MIN,
                _ => ONE,
            }
        } else {
            beta_inc_regularized_point(a, b, t)
        }
    };

    let below_0 = if matches!(ka, PositiveOdd | PositiveEven) {
        monotone_over(x.intersection(N_INF_TO_ZERO), increasing_below_0, at)
    } else {
        Interval::EMPTY
    };
    let between_0_and_1 = monotone_over(x.intersection(ZERO_TO_ONE), increasing, at)
        .intersection(at(0.0).convex_hull(at(1.0)));
    let above_1 = if matches!(kb, PositiveOdd | PositiveEven) {
        monotone_over(x.intersection(ONE_TO_INF), increasing_above_1, at)
    } else {
        Interval::EMPTY
    };
    below_0.convex_hull(between_0_and_1).convex_hull(above_1)
}

/// Returns an enclosure of Bₓ(a, b), where a and b are of the kinds `ka` and `kb`.
fn beta_inc_value(
    (ka, kb): (BetaIncParamKind, BetaIncParamKind),
    p: BetaIncParams,
    x: Interval,
) -> Interval {
    use BetaIncParamKind::*;
    let BetaIncParams { a, b, s } = p;
    if matches!(ka, NonPositiveInteger) {
        return Interval::EMPTY;
    }

    // ∂Bₓ(a, b)/∂x = x^(a-1) (1 - x)^(b-1) (DLMF 8.17.1), which is positive on (0, 1),
    // and has the sign of (-1)^(a-1) on (-∞, 0) and of (-1)^(b-1) on (1, +∞)
    // for integers a and b, respectively.
    let increasing_below_0 = matches!(ka, PositiveOdd);
    let increasing_above_1 = matches!(kb, PositiveOdd);
    let at = |t: f64| {
        if t == f64::NEG_INFINITY {
            // For a = 1, 2, …, substituting t = u/(u - 1) in DLMF 8.17.1 gives
            // Bₓ(a, b) = (-1)^a Bᵥ(a, 1 - a - b) for x < 0, where v = x/(x - 1) → 1 as x → -∞.
            // So Bₓ(a, b) tends to (-1)^a B(a, 1 - a - b) if a + b < 1, and diverges otherwise.
            if s.sup() < 1.0 {
                let y = beta_over(a, ONE - s);
                if matches!(ka, PositiveOdd) {
                    -y
                } else {
                    y
                }
            } else if increasing_below_0 {
                N_INF_TO_MIN
            } else {
                MAX_TO_INF
            }
        } else if t == f64::INFINITY {
            // For b = 1, 2, …, Bₓ(a, b) = B(a, b) - B₁₋ₓ(b, a) (DLMF 8.17.4), where
            // B₁₋ₓ(b, a) tends to (-1)^b B(b, 1 - a - b) = B(a, b) as x → +∞ if a + b < 1
            // (DLMF 5.12.1, 5.2.5, 5.2.6), and diverges otherwise.
            if s.sup() < 1.0 {
                ZERO
            } else if increasing_above_1 {
                MAX_TO_INF
            } else {
                N_INF_TO_MIN
            }
        } else if t == 0.0 {
            // B₀(a, b) = 0 for a > 0, and Bₓ(a, b) → -∞ as x → 0⁺ for a < 0.
            if matches!(ka, NegativeNonInteger) {
                N_INF_TO_MIN
            } else {
                ZERO
            }
        } else if t == 1.0 {
            // B₁(a, b) = B(a, b) for b > 0 (DLMF 8.17.1, 5.12.1), and Bₓ(a, b) → +∞
            // as x → 1⁻ for b ≤ 0.
            if matches!(kb, NegativeNonInteger | NonPositiveInteger) {
                MAX_TO_INF
            } else {
                beta_over(a, b)
            }
        } else {
            arb_beta_lower(a, b, i(t), false)
        }
    };

    let below_0 = if matches!(ka, PositiveOdd | PositiveEven) {
        monotone_over(x.intersection(N_INF_TO_ZERO), increasing_below_0, at)
    } else {
        Interval::EMPTY
    };
    let between_0_and_1 = monotone_over(x.intersection(ZERO_TO_ONE), true, at);
    let above_1 = if matches!(kb, PositiveOdd | PositiveEven) {
        monotone_over(x.intersection(ONE_TO_INF), increasing_above_1, at)
    } else {
        Interval::EMPTY
    };
    below_0.convex_hull(between_0_and_1).convex_hull(above_1)
}

/// Returns [`Ternary::True`] or [`Ternary::False`] if `domain` gives it for all possible kinds
/// of the parameters, and [`Ternary::Uncertain`] otherwise.
fn domain_over_kinds<K: Copy>(
    kinds: Option<impl Iterator<Item = (K, BetaIncParams)>>,
    x: Interval,
    domain: fn(K, Interval) -> Ternary,
) -> Ternary {
    match kinds {
        Some(kinds) => kinds
            .map(|(kind, _)| domain(kind, x))
            .reduce(|t, u| if t == u { t } else { Ternary::Uncertain })
            .unwrap(),
        None => Ternary::Uncertain,
    }
}

/// Returns the hull of the enclosures given by `value` over the possible kinds of the parameters,
/// each paired with enclosures of their values, for which the function may be defined
/// at some point of `x`, according to `domain`.
fn eval_over_kinds<K: Copy>(
    kinds: Option<impl Iterator<Item = (K, BetaIncParams)>>,
    x: Interval,
    value: fn(K, BetaIncParams, Interval) -> Interval,
    domain: fn(K, Interval) -> Ternary,
) -> Interval {
    match kinds {
        Some(kinds) => kinds
            .filter(|&(kind, _)| domain(kind, x).possibly_true())
            .fold(Interval::EMPTY, |y, (kind, p)| {
                y.convex_hull(value(kind, p, x))
            }),
        None => Interval::ENTIRE,
    }
}

/// Returns whether Bₓ(a, b), or Iₓ(a, b) if `is_regularized` is `true`, is known to be monotone in
/// each of a and b, or the sum of such functions. a or b can be 0, at which it can be undefined.
pub(crate) fn is_beta_inc_monotone(
    x: Interval,
    a: Interval,
    b: Interval,
    is_regularized: bool,
) -> bool {
    let is_integer = |a: Interval| a.is_singleton() && a.inf() % 1.0 == 0.0;
    let is_nonnegative = |a: Interval| a.inf() >= 0.0 && a.sup() > 0.0;
    is_nonnegative(a)
        && (is_nonnegative(b) || !is_regularized && x.sup() <= 1.0)
        && (x.inf() >= 0.0 || is_integer(a))
        && (x.sup() <= 1.0 || is_integer(b))
}

/// Returns the hull of the enclosures given by the functions over the closures of the nonempty
/// parts of x in (-∞, 0), \[0, 1\], and (1, ∞), respectively.
fn over_parts(
    x: Interval,
    below_0: impl Fn(Interval) -> Interval,
    between_0_and_1: impl Fn(Interval) -> Interval,
    above_1: impl Fn(Interval) -> Interval,
) -> Interval {
    let mut y = Interval::EMPTY;
    if x.inf() < 0.0 {
        y = below_0(x.intersection(N_INF_TO_ZERO));
    }
    if x.sup() >= 0.0 && x.inf() <= 1.0 {
        y = y.convex_hull(between_0_and_1(x.intersection(ZERO_TO_ONE)));
    }
    if x.sup() > 1.0 {
        y = y.convex_hull(above_1(x.intersection(ONE_TO_INF)));
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::assert_tight;
    use inari::*;
    use itertools::{iproduct, Itertools};

    #[test]
    fn beta_inc() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;
        let eval = |x: (f64, f64), a: f64, b: f64| {
            let x = TupperIntervalSet::from(dec_interval!(x.0, x.1).unwrap());
            let a = TupperIntervalSet::from(dec_interval!(a, a).unwrap());
            let b = TupperIntervalSet::from(dec_interval!(b, b).unwrap());
            x.beta_inc(&a, &b)
        };
        // Checks that the result is a single interval with decoration `d` that contains `inner`,
        // the exact range rounded outward, and exceeds it by at most 4 ulps at each endpoint.
        let check = |x: (f64, f64), a: f64, b: f64, inner: Interval, d: Decoration| {
            let y = eval(x, a, b).into_iter().exactly_one().unwrap();
            assert_tight(y.x, inner.inf(), inner.sup());
            assert_eq!(y.d, d);
        };

        // a > 0 ∧ b > 0.
        check(
            (0.3, 0.3),
            2.0,
            3.0,
            const_interval!(0.029024999999999995, 0.029025),
            Dac,
        );
        check(
            (0.9, 0.9),
            0.5,
            0.5,
            const_interval!(2.498091544796509, 2.4980915447965093),
            Dac,
        );
        check(
            (1e-10, 1e-10),
            1.5,
            0.5,
            const_interval!(6.666666666866666e-16, 6.666666666866667e-16),
            Dac,
        );
        check(
            (0.0, 1.0),
            0.5,
            0.5,
            const_interval!(0.0, 3.1415926535897936),
            Dac,
        );
        assert!(eval((-2.0, -1.0), 0.5, 0.5).is_empty());
        assert!(eval((1.5, 2.0), 0.5, 0.5).is_empty());

        // x < 0 for a = 1, 2, …, and x > 1 for b = 1, 2, ….
        check(
            (-2.0, -2.0),
            3.0,
            2.5,
            const_interval!(-10.63843419020285, -10.638434190202847),
            Dac,
        );
        check(
            (3.0, 3.0),
            2.5,
            4.0,
            const_interval!(-16.84363174944903, -16.843631749449028),
            Dac,
        );
        check(
            (1.5, 1.5),
            0.5,
            1.0,
            const_interval!(2.449489742783178, 2.4494897427831783),
            Dac,
        );
        check(
            (2.0, 3.0),
            -0.5,
            3.0,
            const_interval!(-5.185449728701349, -4.618802153517006),
            Dac,
        );
        check(
            (-2.0, -1.0),
            4.0,
            -2.5,
            const_interval!(0.03467170879758247, 0.16896306277974205),
            Dac,
        );

        // As x → -∞, Bₓ(a, b) → B(a, b) if a + b < 1, and diverges otherwise, and as x → +∞,
        // Bₓ(a, b) → 0 if a + b < 1.
        check(
            (-INF, -1.0),
            2.0,
            -1.5,
            const_interval!(0.15482203135575412, 1.3333333333333335),
            Dac,
        );
        check(
            (-INF, -1.0),
            3.0,
            0.5,
            const_interval!(-INF, -0.253265991548222),
            Dac,
        );
        check(
            (2.0, INF),
            -1.5,
            2.0,
            const_interval!(0.0, 1.1785113019775793),
            Dac,
        );

        // a < 0, where Bₓ(a, b) → -∞ as x → 0⁺, and b ≤ 0, where Bₓ(a, b) → +∞ as x → 1⁻.
        check(
            (0.5, 0.5),
            -2.5,
            3.0,
            const_interval!(-1.319932658214889, -1.3199326582148887),
            Dac,
        );
        check(
            (0.25, 0.75),
            -2.5,
            3.0,
            const_interval!(-6.133333333333334, -1.0777205024873013),
            Dac,
        );
        check(
            (0.0, 0.75),
            -2.5,
            3.0,
            const_interval!(-INF, -1.0777205024873013),
            Trv,
        );
        check(
            (0.25, 0.75),
            3.0,
            -2.5,
            const_interval!(0.01105383582063476, 5.066666666666667),
            Dac,
        );
        check(
            (0.25, 1.0),
            3.0,
            -2.5,
            const_interval!(0.01105383582063476, INF),
            Trv,
        );
        check(
            (-0.5, 0.5),
            2.0,
            0.0,
            const_interval!(0.0, 0.19314718055994531),
            Dac,
        );
        check(
            (0.5, 2.0),
            2.0,
            0.0,
            const_interval!(0.1931471805599453, INF),
            Trv,
        );

        // a + b = 0, -1, -2, … is not special.
        check((0.5, 0.5), 0.5, -0.5, const_interval!(2.0, 2.0), Dac);

        // a = 0, -1, -2, …, where Bₓ(a, b) is undefined.
        for (a, b) in [(0.0, 2.5), (-1.0, 1.0), (-2.0, -2.0)] {
            let y = eval((-1.0, 2.0), a, b);
            assert!(y.is_empty() && y.decoration() == Trv, "{y:?}");
        }
    }

    #[test]
    fn beta_inc_monotone() {
        const INF: f64 = f64::INFINITY;
        for (x, a, b, y) in [
            (
                [0.25, 0.5],
                [2.0, 3.0],
                [-1.0, 2.0],
                [0.004231770833333333, 0.3068528194400547],
            ),
            (
                [0.25, 0.5],
                [2.0; 2],
                [-INF, 2.0],
                [0.026041666666666668, INF],
            ),
            // x can be negative if a is a positive integer.
            (
                [-2.0, -1.0],
                [3.0; 2],
                [-1.0, 2.0],
                [-6.666666666666667, -0.11370563888010938],
            ),
            ([-INF, 0.0], [2.0; 2], [-INF, INF], [0.0, INF]),
            // x can be greater than 1 if b is a positive integer.
            (
                [2.0, 3.0],
                [2.0, 3.0],
                [2.0; 2],
                [-11.25, -0.6666666666666666],
            ),
        ] {
            let [x, a, b] = [x, a, b].map(|[x, y]| interval!(x, y).unwrap());
            assert_tight(super::beta_inc(x, a, b), y[0], y[1]);
        }
        for (x, a, b, y) in [
            ([0.25, 0.5], [2.0; 2], [3.0, INF], [0.26171875, 1.0]),
            ([0.25, 0.5], [3.0, INF], [2.0; 2], [0.0, 0.3125]),
            ([0.0, 1.0], [0.0, INF], [0.0, INF], [0.0, 1.0]),
            ([-2.0, -1.0], [2.0; 2], [1.0, 3.0], [1.0, 136.0]),
            ([-2.0, 0.5], [2.0; 2], [0.0, 3.0], [0.0, 136.0]),
            ([2.0, 3.0], [2.0, 3.0], [2.0; 2], [-135.0, -4.0]),
            ([0.5, INF], [0.0, 3.0], [2.0; 2], [-INF, 1.0]),
        ] {
            let [x, a, b] = [x, a, b].map(|[x, y]| interval!(x, y).unwrap());
            assert_tight(super::beta_inc_regularized(x, a, b), y[0], y[1]);
        }
    }

    #[test]
    fn beta_inc_regularized() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;
        let eval = |x: (f64, f64), a: (f64, f64), b: (f64, f64)| {
            let x = TupperIntervalSet::from(dec_interval!(x.0, x.1).unwrap());
            let a = TupperIntervalSet::from(dec_interval!(a.0, a.1).unwrap());
            let b = TupperIntervalSet::from(dec_interval!(b.0, b.1).unwrap());
            x.beta_inc_regularized(&a, &b)
        };
        // Checks that the result is a single interval with decoration `d` that contains `inner`,
        // the exact range rounded outward, and exceeds it by at most 4 ulps at each endpoint.
        let check = |x: (f64, f64), a: f64, b: f64, inner: Interval, d: Decoration| {
            let y = eval(x, (a, a), (b, b)).into_iter().exactly_one().unwrap();
            assert_tight(y.x, inner.inf(), inner.sup());
            assert_eq!(y.d, d);
        };

        // a > 0 ∧ b > 0.
        check(
            (0.3, 0.3),
            2.0,
            3.0,
            const_interval!(0.34829999999999994, 0.3483),
            Dac,
        );
        check(
            (0.9, 0.9),
            0.5,
            0.5,
            const_interval!(0.7951672353008665, 0.7951672353008666),
            Dac,
        );
        check(
            (1e-10, 1e-10),
            1.5,
            0.5,
            const_interval!(4.2441318159111997e-16, 4.2441318159112e-16),
            Dac,
        );
        check(
            (2e-16, 2e-16),
            3.0,
            1e16,
            const_interval!(0.3233235838169366, 0.32332358381693665),
            Dac,
        );
        check((0.0, 1.0), 0.5, 0.5, const_interval!(0.0, 1.0), Dac);
        check(
            (-1.0, 0.9),
            0.5,
            0.5,
            const_interval!(0.0, 0.7951672353008666),
            Trv,
        );
        assert!(eval((-2.0, -1.0), (0.5, 0.5), (0.5, 0.5)).is_empty());
        assert!(eval((1.5, 2.0), (0.5, 0.5), (0.5, 0.5)).is_empty());

        // x < 0 for a = 1, 2, …, and x > 1 for b = 1, 2, ….
        check(
            (-2.0, -2.0),
            3.0,
            2.5,
            const_interval!(-209.4441731196186, -209.44417311961857),
            Dac,
        );
        check(
            (3.0, 3.0),
            2.5,
            4.0,
            const_interval!(-607.949833456676, -607.9498334566758),
            Dac,
        );
        check(
            (1.5, 1.5),
            0.5,
            1.0,
            const_interval!(1.224744871391589, 1.2247448713915892),
            Dac,
        );
        check(
            (2.0, 3.0),
            0.5,
            3.0,
            const_interval!(1.237436867076458, 2.598076211353316),
            Dac,
        );
        check(
            (-2.0, -1.0),
            4.0,
            -2.5,
            const_interval!(-0.026400478559334695, -0.005417454499622261),
            Dac,
        );

        // As x → -∞, Iₓ(a, b) → 1 if a + b < 1, and diverges otherwise, and as x → +∞,
        // Iₓ(a, b) → 0 if a + b < 1.
        check(
            (-INF, -1.0),
            2.0,
            -1.5,
            const_interval!(0.11611652351681559, 1.0),
            Dac,
        );
        check(
            (-INF, -1.0),
            3.0,
            0.5,
            const_interval!(-INF, -0.23743686707645814),
            Dac,
        );
        check(
            (2.0, INF),
            -1.5,
            2.0,
            const_interval!(0.0, 0.8838834764831844),
            Dac,
        );

        // a < 0, where Iₓ(a, b) → ±∞ as x → 0⁺, and b < 0, where Iₓ(a, b) → ±∞ as x → 1⁻.
        check(
            (0.5, 0.5),
            -2.5,
            3.0,
            const_interval!(1.237436867076458, 1.2374368670764582),
            Dac,
        );
        check(
            (0.25, 0.75),
            -2.5,
            3.0,
            const_interval!(1.010362971081845, 5.75),
            Dac,
        );
        check(
            (0.0, 0.75),
            -2.5,
            3.0,
            const_interval!(1.010362971081845, INF),
            Trv,
        );
        check(
            (0.5, 0.5),
            3.0,
            -2.5,
            const_interval!(-0.23743686707645817, -0.23743686707645814),
            Dac,
        );
        check(
            (0.25, 0.75),
            3.0,
            -2.5,
            const_interval!(-4.75, -0.010362971081845087),
            Dac,
        );
        check(
            (0.25, 1.0),
            3.0,
            -2.5,
            const_interval!(-INF, -0.010362971081845087),
            Trv,
        );

        // a = 0, -1, -2, …, where Iₓ(a, b) = 1.
        check((1.0, 2.0), -2.0, 2.5, const_interval!(1.0, 1.0), Dac);
        check((-2.0, -1.0), -2.0, 2.5, const_interval!(1.0, 1.0), Dac);
        check((-1.0, 1.0), 0.0, 2.5, const_interval!(1.0, 1.0), Trv);
        check((0.5, 2.0), -2.0, -0.5, const_interval!(1.0, 1.0), Trv);
        assert!(eval((0.0, 0.0), (-2.0, -2.0), (2.5, 2.5)).is_empty());
        assert!(eval((1.0, 1.0), (-2.0, -2.0), (-0.5, -0.5)).is_empty());

        // b = 0, -1, -2, …, where Iₓ(a, b) = 0.
        check((0.0, 0.5), 2.5, -2.0, const_interval!(0.0, 0.0), Dac);
        check((0.5, 2.0), 2.5, -2.0, const_interval!(0.0, 0.0), Trv);
        check((-1.0, 0.5), -0.5, -2.0, const_interval!(0.0, 0.0), Trv);
        assert!(eval((0.0, 0.0), (-0.5, -0.5), (-2.0, -2.0)).is_empty());
        assert!(eval((1.0, 1.0), (2.5, 2.5), (-2.0, -2.0)).is_empty());

        // a + b = 0, -1, -2, …, where Iₓ(a, b) is undefined.
        for (a, b) in [
            (0.5, -0.5),
            (-2.0, 1.0),
            (-2.0, 2.0),
            (2.0, -2.0),
            (-2.0, -2.0),
        ] {
            let y = eval((-1.0, 2.0), (a, a), (b, b));
            assert!(y.is_empty() && y.decoration() == Trv, "{y:?}");
        }

        // Inexact a around poles of Γ, where Iₓ(a, b) tends to 1.
        for a in [(-1.0000000000000002, -0.9999999999999999), (-1e-17, 1e-17)] {
            let y = eval((0.25, 0.5), a, (2.5, 2.5))
                .into_iter()
                .exactly_one()
                .unwrap();
            assert!(y.x.contains(1.0) && (y.x - ONE).mag() < 1e-14, "{y:?}");
            assert!(y.d >= Dac);
        }
    }

    #[test]
    fn inverse_beta_inc_regularized() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;
        let eval = |y: (f64, f64), a: Interval, b: Interval| {
            let y = TupperIntervalSet::from(dec_interval!(y.0, y.1).unwrap());
            let a = TupperIntervalSet::from(DecInterval::new(a));
            let b = TupperIntervalSet::from(DecInterval::new(b));
            y.inverse_beta_inc_regularized(&a, &b)
        };
        // Checks that the result is a single interval with decoration `d` that contains `inner`,
        // the exact range rounded outward, and exceeds it by at most 4 ulps at each endpoint.
        let check = |y: (f64, f64), a: f64, b: f64, inner: Interval, d: Decoration| {
            let x = eval(y, i(a), i(b)).into_iter().exactly_one().unwrap();
            assert_tight(x.x, inner.inf(), inner.sup());
            assert_eq!(x.d, d);
        };

        check(
            (0.3, 0.3),
            2.0,
            3.0,
            const_interval!(0.2723839420751053, 0.27238394207510536),
            Dac,
        );
        // I⁻¹(0, a, b) = 0 and I⁻¹(1, a, b) = 1.
        check((0.0, 1.0), 2.0, 3.0, const_interval!(0.0, 1.0), Dac);
        check(
            (-1.0, 0.3),
            2.0,
            3.0,
            const_interval!(0.0, 0.27238394207510536),
            Trv,
        );

        // An inexact parameter.
        let third = interval!(1.0 / 3.0, (1.0f64 / 3.0).next_up()).unwrap();
        let x = eval((0.5, 0.5), third, i(5.0))
            .into_iter()
            .exactly_one()
            .unwrap();
        assert_tight(x.x, 0.02022328023079763, 0.02022328023079764);
        assert_eq!(x.d, Dac);

        // I⁻¹(y, a, b) → 0 as a → 0⁺ and → 1 as b → 0⁺.
        let x = eval((0.5, 0.5), const_interval!(0.0, 2.0), i(3.0))
            .into_iter()
            .exactly_one()
            .unwrap();
        assert_tight(x.x, 0.0, 0.38572756813238956);
        assert_eq!(x.d, Trv);
        let x = eval((0.5, 0.5), i(2.0), const_interval!(0.0, 3.0))
            .into_iter()
            .exactly_one()
            .unwrap();
        assert_tight(x.x, 0.3857275681323895, 1.0);
        assert_eq!(x.d, Trv);
        // I⁻¹(y, a, b) → 1 as a → ∞ and → 0 as b → ∞.
        let x = eval((0.5, 0.5), const_interval!(2.0, INF), i(3.0))
            .into_iter()
            .exactly_one()
            .unwrap();
        assert_tight(x.x, 0.3857275681323895, 1.0);
        assert_eq!(x.d, Dac);
        let x = eval((0.5, 0.5), i(2.0), const_interval!(3.0, INF))
            .into_iter()
            .exactly_one()
            .unwrap();
        assert_tight(x.x, 0.0, 0.38572756813238956);
        assert_eq!(x.d, Dac);

        // Undefined.
        for (y, a, b) in [
            ((0.5, 0.5), 0.0, 1.0),
            ((0.5, 0.5), -1.0, 2.0),
            ((0.5, 0.5), 2.0, 0.0),
            ((1.5, 2.0), 2.0, 3.0),
        ] {
            assert!(eval(y, i(a), i(b)).is_empty());
        }
    }

    #[test]
    fn beta_inc_boxes() {
        const INF: f64 = f64::INFINITY;
        let boxes = [-INF, -1.5, 0.0, 0.5, 1.0, 2.0, INF]
            .into_iter()
            .array_combinations_with_replacement()
            .filter_map(|[x, y]| interval!(x, y).ok())
            .collect::<Vec<_>>();
        let points = [-20.0, -1.5, -0.25, 0.25, 0.75, 1.0, 1.25, 2.0, 20.0].map(i);
        for (&x, &a, &b, is_regularized) in iproduct!(&boxes, &boxes, &boxes, [false, true]) {
            if !is_beta_inc_monotone(x, a, b, is_regularized) {
                continue;
            }
            let f = if is_regularized {
                super::beta_inc_regularized
            } else {
                super::beta_inc
            };
            let y = f(x, a, b);
            for (x0, a0, b0) in iproduct!(points, points, points) {
                if x0.subset(x) && a0.subset(a) && b0.subset(b) {
                    let v = f(x0, a0, b0);
                    assert!(
                        v.is_empty() || !v.disjoint(y),
                        "{x:?}, {a:?}, {b:?}: {v:?}, {y:?}"
                    );
                }
            }
        }
    }
}
