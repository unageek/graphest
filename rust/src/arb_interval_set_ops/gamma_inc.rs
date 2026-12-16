use super::{gamma::arb_gamma, *};

impl TupperIntervalSet {
    impl_arb_op!(
        exp_integral_e(n, x),
        {
            use ExpIntegralEParamKind::*;
            let kinds = || ExpIntegralEParamKind::possible_kinds(n);
            let eval = |x: Interval| {
                eval_over_kinds(kinds(), x, exp_integral_e_value, exp_integral_e_domain)
            };
            // Eₙ is real on both sides of x = 0 only if n = 0, -1, -2, …,
            // where the two sides are kept apart.
            let two_sided = kinds().is_some_and(|mut kinds| {
                kinds.any(|(kind, _)| matches!(kind, NonPositiveEven | NegativeOdd))
            });
            if two_sided && x.inf() < 0.0 && x.sup() > 0.0 {
                [
                    eval(x.intersection(N_INF_TO_ZERO)),
                    eval(x.intersection(ZERO_TO_INF)),
                ]
            } else {
                [eval(x), Interval::EMPTY]
            }
        },
        domain_over_kinds(
            ExpIntegralEParamKind::possible_kinds(n),
            x,
            exp_integral_e_domain
        )
    );

    impl_arb_op!(
        gamma_inc(a, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(a, false),
            x,
            gamma_inc_value,
            gamma_inc_domain
        ),
        domain_over_kinds(
            GammaIncParamKind::possible_kinds(a, false),
            x,
            gamma_inc_domain
        )
    );

    impl_arb_op!(
        gamma_inc_lower(a, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(a, false),
            x,
            gamma_inc_lower_value,
            gamma_inc_lower_domain
        ),
        domain_over_kinds(
            GammaIncParamKind::possible_kinds(a, false),
            x,
            gamma_inc_lower_domain
        )
    );

    impl_arb_op!(
        gamma_inc_lower_regularized(a, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(a, true),
            x,
            gamma_inc_lower_regularized_value,
            gamma_inc_regularized_domain
        ),
        domain_over_kinds(
            GammaIncParamKind::possible_kinds(a, true),
            x,
            gamma_inc_regularized_domain
        )
    );

    impl_arb_op!(
        gamma_inc_regularized(a, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(a, true),
            x,
            gamma_inc_regularized_value,
            gamma_inc_regularized_domain
        ),
        domain_over_kinds(
            GammaIncParamKind::possible_kinds(a, true),
            x,
            gamma_inc_regularized_domain
        )
    );
}

/// The kind of the order n of Eₙ(x), on which its domain and monotonicity depend.
#[derive(Clone, Copy)]
enum ExpIntegralEParamKind {
    /// n = 0, -2, -4, …
    NonPositiveEven,
    /// n = -1, -3, -5, …
    NegativeOdd,
    /// n ≤ 1 ∧ n ∉ {0, -1, -2, …}.
    OneOrNonIntegerBelowOne,
    /// n > 1.
    AboveOne,
}

impl ExpIntegralEParamKind {
    /// Returns the possible kinds of n, given its enclosure `n`.
    ///
    /// Each kind is paired with an enclosure of the values of n of that kind.
    /// Returns `None` if `n` contains more than one nonpositive integer.
    fn possible_kinds(n: Interval) -> Option<impl Iterator<Item = (Self, Interval)>> {
        let a = n.inf();
        let b = n.sup();
        let m = a.ceil();
        let k = b.floor().min(0.0);
        if m < k {
            return None;
        }

        Some(
            [
                (m == k).then(|| {
                    let kind = if k % 2.0 == 0.0 {
                        Self::NonPositiveEven
                    } else {
                        Self::NegativeOdd
                    };
                    (kind, i(k))
                }),
                (!(a == k && k == b) && a <= 1.0)
                    .then(|| (Self::OneOrNonIntegerBelowOne, n.intersection(N_INF_TO_ONE))),
                (b > 1.0).then(|| (Self::AboveOne, n.intersection(ONE_TO_INF))),
            ]
            .into_iter()
            .flatten(),
        )
    }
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

/// Returns an enclosure of Eₙ(x), where n is of the kind `kind`.
fn exp_integral_e_value(kind: ExpIntegralEParamKind, n: Interval, x: Interval) -> Interval {
    use ExpIntegralEParamKind::*;
    let y_nonneg = if x.sup() > 0.0 || x.sup() == 0.0 && matches!(kind, AboveOne) {
        exp_integral_e_decreasing(n, x.intersection(ZERO_TO_INF))
    } else {
        Interval::EMPTY
    };
    let y_neg = if x.inf() < 0.0 {
        let x = x.intersection(N_INF_TO_ZERO);
        match kind {
            NonPositiveEven => exp_integral_e_neg_unimodal(n, x),
            NegativeOdd => exp_integral_e_neg_increasing(n, x),
            OneOrNonIntegerBelowOne | AboveOne => Interval::EMPTY,
        }
    } else {
        Interval::EMPTY
    };
    y_nonneg.convex_hull(y_neg)
}

/// Returns whether Eₙ(x) is defined on `x`, where n is of the kind `kind`.
fn exp_integral_e_domain(kind: ExpIntegralEParamKind, x: Interval) -> Ternary {
    use ExpIntegralEParamKind::*;
    match kind {
        NonPositiveEven | NegativeOdd => ne!(x, 0.0),
        OneOrNonIntegerBelowOne => gt!(x, 0.0),
        // Eₙ(0) = 1/(n - 1).
        AboveOne => ge!(x, 0.0),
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
            // For x ≥ 0, Eₙ(x) = ∫_1^∞ e^(-x t) t^(-n) dt is decreasing in n, and tends to 0
            // as n → +∞. It is evaluated at the endpoints of `n`, which is tighter than over the ball.
            monotone_over(n, false, |n| {
                if n == f64::INFINITY {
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

fn arb_gamma_inc(a: Interval, x: Interval) -> Interval {
    arb_gamma_upper(a, x, false)
}

/// Returns an enclosure of Γ(a, x), where a is of the kind `kind`.
fn gamma_inc_value(kind: GammaIncParamKind, a: Interval, x: Interval) -> Interval {
    use GammaIncParamKind::*;
    // ∂Γ(a, x)/∂x = -x^(a-1) e^(-x), Γ(a, x) > 0 for x ≥ 0, and Γ(a, x) → 0 as x → +∞.
    let g = |t: f64| {
        if t == f64::INFINITY {
            ZERO
        } else if t >= 0.0 {
            arb_gamma_inc(a, i(t)).intersection(ZERO_TO_INF)
        } else {
            arb_gamma_inc(a, i(t))
        }
    };
    match kind {
        PositiveOdd => {
            // Γ(a, x) is positive and decreasing, and tends to +∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    MAX_TO_INF
                } else {
                    g(t)
                }
            };
            monotone_over(x, false, at).intersection(ZERO_TO_INF)
        }
        PositiveEven => {
            // Γ(a, x) is increasing on (-∞, 0] and decreasing on [0, +∞),
            // and tends to -∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    N_INF_TO_MIN
                } else {
                    g(t)
                }
            };
            unimodal_over(x, 0.0, true, at)
        }
        NonPositiveInteger | PositiveNonInteger | NegativeNonInteger => {
            // Γ(a, x) is decreasing on [0, +∞), and tends to +∞ as x → 0⁺ for a ≤ 0.
            let at = |t| {
                if t == 0.0 && a.inf() <= 0.0 {
                    ZERO_TO_INF
                } else {
                    g(t)
                }
            };
            monotone_over(x.intersection(ZERO_TO_INF), false, at)
        }
    }
}

/// Returns whether Γ(a, x) is defined on `x`, where a is of the kind `kind`.
fn gamma_inc_domain(kind: GammaIncParamKind, x: Interval) -> Ternary {
    match kind {
        GammaIncParamKind::PositiveOdd | GammaIncParamKind::PositiveEven => Ternary::True,
        // Γ(a, 0) = Γ(a).
        GammaIncParamKind::PositiveNonInteger => ge!(x, 0.0),
        GammaIncParamKind::NonPositiveInteger | GammaIncParamKind::NegativeNonInteger => {
            gt!(x, 0.0)
        }
    }
}

arb_fn!(
    arb_gamma_inc_lower(a, x),
    arb_hypgeom_gamma_lower(a, a, x, 0, ARB_PREC),
    Interval::ENTIRE
);

/// Returns an enclosure of γ(a, x), where a is of the kind `kind`.
fn gamma_inc_lower_value(kind: GammaIncParamKind, a: Interval, x: Interval) -> Interval {
    use GammaIncParamKind::*;
    // ∂γ(a, x)/∂x = x^(a-1) e^(-x), and γ(a, x) → Γ(a) as x → +∞.
    let g = |t: f64| {
        if t == f64::INFINITY {
            arb_gamma(a)
        } else {
            arb_gamma_inc_lower(a, i(t))
        }
    };
    match kind {
        PositiveOdd => {
            // γ(a, x) is increasing, and tends to -∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    N_INF_TO_MIN
                } else {
                    g(t)
                }
            };
            monotone_over(x, true, at)
        }
        PositiveEven => {
            // γ(a, x) is decreasing on (-∞, 0] and increasing on [0, +∞), where γ(a, 0) = 0,
            // and tends to +∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    MAX_TO_INF
                } else if t == 0.0 {
                    ZERO
                } else {
                    g(t)
                }
            };
            unimodal_over(x, 0.0, false, at)
        }
        NonPositiveInteger => Interval::EMPTY,
        PositiveNonInteger | NegativeNonInteger => {
            // γ(a, x) is increasing on [0, +∞), and tends to -∞ as x → 0⁺ for a < 0.
            let at = |t| {
                if t == 0.0 && a.inf() < 0.0 {
                    N_INF_TO_MIN
                } else {
                    g(t)
                }
            };
            monotone_over(x.intersection(ZERO_TO_INF), true, at)
        }
    }
}

/// Returns whether γ(a, x) is defined on `x`, where a is of the kind `kind`.
fn gamma_inc_lower_domain(kind: GammaIncParamKind, x: Interval) -> Ternary {
    match kind {
        GammaIncParamKind::PositiveOdd | GammaIncParamKind::PositiveEven => Ternary::True,
        // γ(a, x) has poles at a = 0, -1, -2, ….
        GammaIncParamKind::NonPositiveInteger => Ternary::False,
        GammaIncParamKind::PositiveNonInteger => ge!(x, 0.0),
        GammaIncParamKind::NegativeNonInteger => gt!(x, 0.0),
    }
}

arb_fn!(
    arb_gamma_inc_lower_regularized(a, x),
    arb_hypgeom_gamma_lower(a, a, x, 1, ARB_PREC),
    Interval::ENTIRE
);

/// Returns an enclosure of P(a, `x`).
fn gamma_inc_lower_regularized_point(a: Interval, x: f64) -> Interval {
    let y = arb_gamma_inc_lower_regularized(a, i(x));
    if is_accurate(y) {
        y
    } else {
        // Arb's P can be much looser than its Q, e.g., [-∞, +∞] if `a` contains a pole of Γ
        // and is not a point.
        y.intersection(ONE - arb_gamma_inc_regularized(a, i(x)))
    }
}

/// Returns an enclosure of P(a, x), where a is of the kind `kind`.
fn gamma_inc_lower_regularized_value(
    kind: GammaIncParamKind,
    a: Interval,
    x: Interval,
) -> Interval {
    use GammaIncParamKind::*;
    // ∂P/∂x = x^(a-1) e^(-x)/Γ(a), and P(a, x) → 1 as x → +∞.
    let p = |t: f64| {
        if t == f64::INFINITY {
            ONE
        } else if a.inf() >= 0.0 {
            // For a > 0 and x > 0, 1 - P(a, x) = Pr(X > x) for a gamma variate X with shape a,
            // which increases with a, since the sum of independent gamma variates with shapes a
            // and δ is a gamma variate with shape a + δ. So P(a, x) is decreasing in a, and is
            // evaluated at the endpoints of `a`, which is faster than over the ball.
            monotone_over(a, false, |a| gamma_inc_lower_regularized_point(i(a), t))
        } else {
            gamma_inc_lower_regularized_point(a, t)
        }
    };
    let x_nonneg = x.intersection(ZERO_TO_INF);
    match kind {
        PositiveOdd => {
            // P(a, x) is increasing, and tends to -∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    N_INF_TO_MIN
                } else {
                    p(t)
                }
            };
            monotone_over(x, true, at).intersection(N_INF_TO_ONE)
        }
        PositiveEven => {
            // P(a, x) is decreasing on (-∞, 0] and increasing on [0, +∞), where P(a, 0) = 0,
            // and tends to +∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    MAX_TO_INF
                } else if t == 0.0 {
                    ZERO
                } else {
                    p(t)
                }
            };
            unimodal_over(x, 0.0, false, at).intersection(ZERO_TO_INF)
        }
        // P(a, x) = x^a γ*(a, x) = x^a x^(-a) = 1 (DLMF 8.2.6, 8.4.12).
        NonPositiveInteger => ONE,
        // P(a, 0) = 0.
        PositiveNonInteger => monotone_over(x_nonneg, true, p).intersection(ZERO_TO_ONE),
        NegativeNonInteger => {
            if gamma_is_positive_on(a) {
                // P(a, x) → -∞ as x → 0⁺.
                let at = |t| if t == 0.0 { N_INF_TO_MIN } else { p(t) };
                monotone_over(x_nonneg, true, at).intersection(N_INF_TO_ONE)
            } else {
                // P(a, x) → +∞ as x → 0⁺.
                let at = |t| if t == 0.0 { MAX_TO_INF } else { p(t) };
                monotone_over(x_nonneg, false, at).intersection(ONE_TO_INF)
            }
        }
    }
}

fn arb_gamma_inc_regularized(a: Interval, x: Interval) -> Interval {
    arb_gamma_upper(a, x, true)
}

/// Returns an enclosure of Q(a, `x`).
fn gamma_inc_regularized_point(a: Interval, x: f64) -> Interval {
    let y = arb_gamma_inc_regularized(a, i(x));
    if is_accurate(y) {
        y
    } else {
        // Arb's Q can be much looser than its P, e.g., [-6.2e257, 6.2e257] for a = [0, 10^-17]
        // and x = 10^-300.
        y.intersection(ONE - arb_gamma_inc_lower_regularized(a, i(x)))
    }
}

/// Returns an enclosure of Q(a, x), where a is of the kind `kind`.
fn gamma_inc_regularized_value(kind: GammaIncParamKind, a: Interval, x: Interval) -> Interval {
    use GammaIncParamKind::*;
    // ∂Q/∂x = -x^(a-1) e^(-x)/Γ(a), and Q(a, x) → 0 as x → +∞.
    let q = |t: f64| {
        if t == f64::INFINITY {
            ZERO
        } else if a.inf() >= 0.0 {
            // Q(a, x) = 1 - P(a, x) is increasing in a for a > 0 and x > 0
            // (see `gamma_inc_lower_regularized_value`).
            monotone_over(a, true, |a| gamma_inc_regularized_point(i(a), t))
        } else {
            gamma_inc_regularized_point(a, t)
        }
    };
    let x_nonneg = x.intersection(ZERO_TO_INF);
    match kind {
        PositiveOdd => {
            // Q(a, x) is decreasing, and tends to +∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    MAX_TO_INF
                } else {
                    q(t)
                }
            };
            monotone_over(x, false, at).intersection(ZERO_TO_INF)
        }
        PositiveEven => {
            // Q(a, x) is increasing on (-∞, 0] and decreasing on [0, +∞), where Q(a, 0) = 1,
            // and tends to -∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    N_INF_TO_MIN
                } else if t == 0.0 {
                    ONE
                } else {
                    q(t)
                }
            };
            unimodal_over(x, 0.0, true, at).intersection(N_INF_TO_ONE)
        }
        // Q(a, x) = 1 - P(a, x) = 0.
        NonPositiveInteger => ZERO,
        // Q(a, 0) = 1.
        PositiveNonInteger => monotone_over(x_nonneg, false, q).intersection(ZERO_TO_ONE),
        NegativeNonInteger => {
            if gamma_is_positive_on(a) {
                // Q(a, x) → +∞ as x → 0⁺.
                let at = |t| if t == 0.0 { MAX_TO_INF } else { q(t) };
                monotone_over(x_nonneg, false, at).intersection(ZERO_TO_INF)
            } else {
                // Q(a, x) → -∞ as x → 0⁺.
                let at = |t| if t == 0.0 { N_INF_TO_MIN } else { q(t) };
                monotone_over(x_nonneg, true, at).intersection(N_INF_TO_ZERO)
            }
        }
    }
}

/// The kind of the parameter a of Γ(a, x), γ(a, x), P(a, x) and Q(a, x), on which their domains
/// and monotonicity depend.
#[derive(Clone, Copy)]
enum GammaIncParamKind {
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

impl GammaIncParamKind {
    /// Returns the possible kinds of a, given its enclosure `a`.
    ///
    /// Each kind is paired with an enclosure of the values of a of that kind.
    /// If `split_at_pole` is `true`, the negative non-integer values are split at the pole of Γ
    /// among them, so that Γ has a constant sign on each part, on which the monotonicity
    /// of P(a, x) and Q(a, x) depends.
    /// Returns `None` if `a` contains more than one integer.
    fn possible_kinds(
        a: Interval,
        split_at_pole: bool,
    ) -> Option<impl Iterator<Item = (Self, Interval)>> {
        let m = a.inf().ceil();
        let n = a.sup().floor();
        if m < n {
            return None;
        }

        let is_integer_singleton = a.inf() == n && n == a.sup();
        let neg = a.intersection(N_INF_TO_ZERO);
        let neg_parts = if split_at_pole && m == n && n < 0.0 {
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

/// Returns an enclosure of Γ(a, x), or Q(a, x) if `regularized` is `true`.
fn arb_gamma_upper(a: Interval, x: Interval, regularized: bool) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::arb_hypgeom_gamma_upper;
    // Arb can lose all precision for tiny a, e.g., in Γ(10^-300, 10^-300),
    // or give up, e.g., in Γ(-10^250, 10^300). So we retry with higher precision.
    let a = Arb::from_interval(a);
    let x = Arb::from_interval(x);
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
}

/// Returns the hull of the enclosures given by `value` over the possible kinds of the parameter
/// for which the function may be defined at some point of `x`, according to `domain`.
fn eval_over_kinds<K: Copy>(
    kinds: Option<impl Iterator<Item = (K, Interval)>>,
    x: Interval,
    value: fn(K, Interval, Interval) -> Interval,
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

/// Returns [`Ternary::True`] or [`Ternary::False`] if `domain` gives it for all possible kinds
/// of the parameter, and [`Ternary::Uncertain`] otherwise.
fn domain_over_kinds<K: Copy>(
    kinds: Option<impl Iterator<Item = (K, Interval)>>,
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

/// Returns whether P(a, x) and Q(a, x) are defined on `x`, where a is of the kind `kind`.
fn gamma_inc_regularized_domain(kind: GammaIncParamKind, x: Interval) -> Ternary {
    use GammaIncParamKind::*;
    match kind {
        // P(a, x) = x^a γ*(a, x) = x^a x^(-a) (DLMF 8.2.6, 8.4.12) is undefined at x = 0,
        // as is 0^0.
        NonPositiveInteger => ne!(x, 0.0),
        PositiveOdd | PositiveEven | PositiveNonInteger | NegativeNonInteger => {
            gamma_inc_domain(kind, x)
        }
    }
}

/// Returns `true` if Γ is positive on `a`, which must lie between two consecutive poles of Γ.
fn gamma_is_positive_on(a: Interval) -> bool {
    // Γ(a) > 0 for a ∈ (-2, -1) ∪ (-4, -3) ∪ …, and Γ(a) < 0 for a ∈ (-1, 0) ∪ (-3, -2) ∪ ….
    a.inf().floor() % 2.0 == 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::assert_tight;
    use inari::*;

    #[test]
    fn exp_integral_e() {
        use Decoration::*;
        let f = |n: Interval, (a, b): (f64, f64)| {
            let n = TupperIntervalSet::from(DecInterval::new(n));
            let ys = n.exp_integral_e(&TupperIntervalSet::from(dec_interval!(a, b).unwrap()));
            let hull = ys.iter().fold(Interval::EMPTY, |h, y| h.convex_hull(y.x));
            ys.iter().next().map(|y| (hull, y.d))
        };
        let p = |n: f64| interval!(n, n).unwrap();
        // Checks that `y` contains [y0, y1] and is at most `tol` wider.
        let check = |y: Interval, y0: f64, y1: f64, tol: f64| {
            assert!(
                y.inf() <= y0 && y1 <= y.sup() && y.wid() <= y1 - y0 + tol,
                "{y:?}"
            );
        };

        // Eₙ is decreasing on [0, +∞).
        let (y, d) = f(p(2.0), (1.0, 1.0)).unwrap();
        check(y, 0.14849550677592202, 0.14849550677592205, 1e-16);
        assert_eq!(d, Dac);
        let (y, d) = f(p(3.0), (0.0, 1.0)).unwrap();
        check(y, 0.10969196719776013, 0.5, 1e-15);
        assert_eq!(d, Dac);
        let (y, _) = f(p(0.5), (2.0, 2.0)).unwrap();
        check(y, 0.057026123992892044, 0.05702612399289205, 1e-16);
        // Eₙ(x) → +∞ as x → 0⁺ for n ≤ 1.
        assert_eq!(f(p(1.0), (0.0, 1.0)).unwrap().0.sup(), f64::INFINITY);
        // Arb fails to compute this one.
        let (y, _) = f(p(1e6), (1e-300, 1e-300)).unwrap();
        check(y, 1.000001000001e-6, 1.0000010000010001e-6, 2e-12);

        // Enclosures of 21/10, 1/3 and 1/10.
        let (y, d) = f(const_interval!(2.0999999999999996, 2.1), (0.0, 0.0)).unwrap();
        check(y, 0.9090909090909091, 0.9090909090909092, 1e-15);
        assert_eq!(d, Dac);
        let (y, _) = f(
            const_interval!(0.3333333333333333, 0.33333333333333337),
            (1.0, 1.0),
        )
        .unwrap();
        check(y, 0.30442944778415865, 0.3044294477841587, 1e-15);
        let (y, _) = f(const_interval!(0.09999999999999999, 0.1), (1.0, 1.0)).unwrap();
        check(y, 0.34688495375197775, 0.3468849537519778, 1e-15);
        // An enclosure of 1 + 10^-20, for which Eₙ(0) = 1/(n - 1) = 10^20, unlike for n = 1.
        let (y, d) = f(const_interval!(1.0, 1.0000000000000002), (0.0, 0.0)).unwrap();
        assert!(y.sup() == f64::INFINITY && d == Trv);
        // Huge orders.
        let (y, _) = f(p(1e20), (1.0, 1.0)).unwrap();
        check(y, 3.678794411714423e-21, 3.678794411714424e-21, 1e-35);
        let (y, _) = f(const_interval!(1e20, 1.0000000000000002e20), (1.0, 1.0)).unwrap();
        check(y, 3.678794411714423e-21, 3.678794411714424e-21, 1e-35);

        // For n = -1, -3, -5, …, Eₙ is increasing on (-∞, 0).
        let (y, d) = f(p(-1.0), (-2.0, -0.5)).unwrap();
        check(y, -1.8472640247326626, 3.2974425414002564, 1e-14);
        assert_eq!(d, Dac);
        // For n = 0, -2, -4, …, Eₙ has a single maximum on (-∞, 0),
        // E_0(-1) = -e and E_-2(-1.5960…) = -1.6445….
        let (y, d) = f(p(0.0), (-2.0, -0.5)).unwrap();
        assert!(
            y.inf() <= -3.694528049465325 && -2.718281828459045 <= y.sup(),
            "{y:?}"
        );
        assert_eq!(d, Dac);
        let (y, _) = f(p(-2.0), (-2.0, -1.0)).unwrap();
        assert!(
            y.inf() <= -2.7182818284590455 && -1.6445377625414788 <= y.sup(),
            "{y:?}"
        );
        let (y, _) = f(p(-2.0), (-1.6, -1.59)).unwrap();
        assert!(-1.6445377625414788 <= y.sup() && y.sup() < -1.63, "{y:?}");

        // E_0 < 0 on (-∞, 0) and E_0 > 0 on (0, +∞), which are kept apart.
        let ys = TupperIntervalSet::from(dec_interval!(0.0, 0.0).unwrap())
            .exp_integral_e(&TupperIntervalSet::from(dec_interval!(-1.0, 1.0).unwrap()));
        assert_eq!(ys.len(), 2);
        assert!(ys.iter().all(|y| !y.x.contains(0.0)));
        // E_2 is undefined on (-∞, 0).
        let ys = TupperIntervalSet::from(dec_interval!(2.0, 2.0).unwrap())
            .exp_integral_e(&TupperIntervalSet::from(dec_interval!(-1.0, 1.0).unwrap()));
        assert_eq!(ys.len(), 1);

        // Domains.
        assert_eq!(f(p(1.0), (0.0, 0.0)), None);
        assert_eq!(f(p(1.0), (-1.0, 1.0)).unwrap().1, Trv);
        assert_eq!(f(p(0.5), (-2.0, -1.0)), None);
        assert_eq!(f(p(1e-17), (-2.0, -1.0)), None);
        assert_eq!(f(p(0.0), (0.0, 0.0)), None);
        assert_eq!(f(p(0.0), (-1.0, 1.0)).unwrap().1, Trv);

        // An inexact parameter, which is evaluated at its endpoints.
        let (y, _) = f(interval!("[0.33333333333333333333]").unwrap(), (3.0, 3.0)).unwrap();
        assert_tight(y, 0.015246016484964984, 0.015246016484964986);
        // An unbounded parameter, where Eₙ(x) → 0 as n → +∞. E₂(1) = 0.14849550677592204….
        let (y, _) = f(interval!(2.0, f64::INFINITY).unwrap(), (1.0, 2.0)).unwrap();
        assert!(y.inf() == 0.0 && y.sup() >= 0.14849550677592205, "{y:?}");
        let (y, _) = f(interval!(2.0, f64::INFINITY).unwrap(), (0.0, 1.0)).unwrap();
        assert!(y.inf() == 0.0 && y.sup() >= 1.0, "{y:?}");
    }

    #[test]
    fn gamma_inc() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;

        fn f(a: f64, (x0, x1): (f64, f64)) -> TupperIntervalSet {
            let a = TupperIntervalSet::from(dec_interval!(a, a).unwrap());
            a.gamma_inc(&TupperIntervalSet::from(dec_interval!(x0, x1).unwrap()))
        }

        // Checks that `f(a, x)` is a single interval with decoration `d` that contains [y0, y1].
        fn test(a: f64, x: (f64, f64), (y0, y1): (f64, f64), d: Decoration) -> Interval {
            let ys = f(a, x);
            assert_eq!(ys.len(), 1);
            let y = ys.iter().next().unwrap();
            assert!(y.x.inf() <= y0 && y1 <= y.x.sup());
            assert_eq!(y.d, d);
            y.x
        }

        let sqrt_pi = (1.7724538509055159, 1.772453850905516);
        assert!(test(0.5, (0.0, 0.0), sqrt_pi, Dac).wid() < 1e-15);
        assert!(test(0.5, (-1.0, 0.0), sqrt_pi, Trv).wid() < 1e-15);
        test(
            0.5,
            (0.0, 1.0),
            (0.27880558528066196, 1.772453850905516),
            Dac,
        );
        assert!(f(0.5, (-2.0, -1.0)).is_empty());

        assert!(f(-1.0, (0.0, 0.0)).is_empty());
        assert!(f(-1.0, (-1.0, 0.0)).is_empty());
        test(-1.0, (0.0, 1.0), (0.14849550677592202, INF), Trv);

        assert_eq!(test(0.5, (1e299, 1e300), (0.0, 0.0), Dac).inf(), 0.0);
        assert_eq!(test(3.0, (1e300, 1e300), (0.0, 0.0), Dac).inf(), 0.0);
        assert!(test(1.0, (-1e300, -1e299), (f64::MAX, INF), Dac).inf() >= 0.0);
        test(3.0, (-INF, INF), (0.0, INF), Dac);

        test(2.0, (-1.0, -1.0), (0.0, 0.0), Dac);
        test(
            3.0,
            (-1.0, -1.0),
            (2.718281828459045, 2.7182818284590455),
            Dac,
        );
        test(
            4.0,
            (-10.0, -10.0),
            (-16607955.209284265, -16607955.209284263),
            Dac,
        );
        let y = test(4.0, (-1.0, 1.0), (5.43656365691809, 6.0), Dac);
        assert!(y.subset(const_interval!(5.43, 6.01)));
        test(2.0, (-INF, 1.0), (-INF, 1.0), Dac);

        assert_eq!(test(-1e250, (1e300, 1e300), (0.0, 0.0), Dac).sup(), 5e-324);
    }

    #[test]
    fn gamma_inc_inexact_parameter() {
        use Decoration::*;
        type Op = fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet;
        let upper: Op = TupperIntervalSet::gamma_inc;
        let lower: Op = TupperIntervalSet::gamma_inc_lower;
        let f = |op: Op, a: Interval, (x0, x1): (f64, f64)| {
            let a = TupperIntervalSet::from(DecInterval::new(a));
            let ys = op(&a, &TupperIntervalSet::from(dec_interval!(x0, x1).unwrap()));
            assert!(ys.len() <= 1);
            ys.iter().next().map(|y| (y.x, y.d))
        };
        // Checks that `y` contains [y0, y1] and is at most `tol` wider.
        let check = |y: Interval, y0: f64, y1: f64, tol: f64| {
            assert!(
                y.inf() <= y0 && y1 <= y.sup() && y.wid() <= y1 - y0 + tol,
                "{y:?}"
            );
        };

        // Arb's Γ(a) over a ball around the minimum point of Γ, which is patched to bound the
        // propagated error over the whole ball. Γ(1.4616371449683623) = 0.88560319442160085….
        let (y, _) = f(
            upper,
            const_interval!(1.4616271449683623, 1.4616371449683623),
            (0.0, 0.0),
        )
        .unwrap();
        assert!(y.sup() >= 0.885603194421601, "{y:?}");

        // Enclosures of 21/10, 1/3 and -1/3.
        let a = const_interval!(2.0999999999999996, 2.1);
        let (y, d) = f(upper, a, (1.0, 2.0)).unwrap();
        check(y, 0.4555887483576975, 0.797795750191802, 1e-14);
        assert_eq!(d, Dac);
        let (y, d) = f(upper, a, (0.0, 0.0)).unwrap();
        check(y, 1.0464858468535605, 1.0464858468535607, 1e-14);
        assert_eq!(d, Dac);
        assert_eq!(f(upper, a, (-1.0, 1.0)).unwrap().1, Trv);
        assert_eq!(f(upper, a, (-2.0, -1.0)), None);

        let a = const_interval!(0.3333333333333333, 0.33333333333333337);
        let (y, d) = f(lower, a, (0.0, 1.0)).unwrap();
        check(y, 0.0, 2.4225335464190145, 1e-14);
        assert_eq!(d, Dac);

        let a = const_interval!(-0.33333333333333337, -0.3333333333333333);
        let (y, d) = f(lower, a, (1.0, 2.0)).unwrap();
        check(y, -4.252703798441052, -4.097683378496863, 1e-14);
        assert_eq!(d, Dac);
        let (y, d) = f(lower, a, (0.0, 1.0)).unwrap();
        assert!(y.inf() == f64::NEG_INFINITY && y.sup() >= -4.252703798441051);
        assert_eq!(d, Trv);

        // An enclosure of 2 + 10^-20, which contains the integer 2.
        // Γ(2, x) = (1 + x) e^(-x), which is defined for x < 0, unlike Γ(a, x) for a ∉ ℤ.
        let a = const_interval!(2.0, 2.0000000000000004);
        let (y, d) = f(upper, a, (1.0, 2.0)).unwrap();
        check(y, 0.40600584970983805, 0.7357588823428847, 1e-14);
        assert_eq!(d, Dac);
        let (y, d) = f(upper, a, (-2.0, -1.0)).unwrap();
        check(y, -7.38905609893065, 0.0, 1e-14);
        assert_eq!(d, Trv);
        let (y, d) = f(upper, a, (-1.0, 0.0)).unwrap();
        check(y, 0.0, 1.0, 1e-14);
        assert_eq!(d, Trv);
        let (_, d) = f(lower, a, (1.0, 2.0)).unwrap();
        assert_eq!(d, Dac);
        // An enclosure of 10^-400, which contains the pole of γ(a, x) at a = 0.
        let a = const_interval!(0.0, 5e-324);
        assert_eq!(f(lower, a, (1.0, 2.0)).unwrap(), (Interval::ENTIRE, Trv));
        assert_eq!(f(lower, a, (-2.0, -1.0)), None);
    }

    #[test]
    fn gamma_inc_lower() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;

        fn f(a: f64, (x0, x1): (f64, f64)) -> TupperIntervalSet {
            let a = TupperIntervalSet::from(dec_interval!(a, a).unwrap());
            a.gamma_inc_lower(&TupperIntervalSet::from(dec_interval!(x0, x1).unwrap()))
        }

        // Checks that `f(a, x)` is a single interval with decoration `d` that contains [y0, y1].
        fn test(a: f64, x: (f64, f64), (y0, y1): (f64, f64), d: Decoration) -> Interval {
            let ys = f(a, x);
            assert_eq!(ys.len(), 1);
            let y = ys.iter().next().unwrap();
            assert!(y.x.inf() <= y0 && y1 <= y.x.sup(), "{:?}", y.x);
            assert_eq!(y.d, d);
            y.x
        }

        let y = (1.6918067329451982, 1.6918067329451985);
        assert!(test(0.5, (2.0, 2.0), y, Dac).wid() < 1e-15);
        test(0.5, (-1.0, 2.0), (0.0, y.1), Trv);
        assert!(f(0.5, (-2.0, -1.0)).is_empty());
        // γ(a, x) → Γ(a) as x → +∞.
        test(
            2.5,
            (1.0, INF),
            (0.20053759629003473, 1.329340388179137),
            Dac,
        );

        // γ(a, x) → -∞ as x → 0⁺ for a < 0.
        test(-0.5, (0.0, 1.0), (-INF, -3.7230554135925926), Trv);
        test(
            -0.5,
            (1.0, 2.0),
            (-3.723055413592593, -3.5750064589112185),
            Dac,
        );
        assert!(f(0.0, (1.0, 2.0)).is_empty());
        assert!(f(-1.0, (1.0, 2.0)).is_empty());

        // For odd a, γ(a, x) is increasing.
        let y = (-0.7182818284590453, -0.7182818284590452);
        assert!(test(3.0, (-1.0, -1.0), y, Dac).wid() < 1e-15);
        let y = (-1806168.1951741509, -1806168.1951741506);
        assert!(test(3.0, (-10.0, -10.0), y, Dac).wid() < 1e-9);
        test(3.0, (-INF, INF), (-INF, 2.0), Dac);

        // For even a, γ(a, x) is decreasing on (-∞, 0] and increasing on [0, +∞).
        let y = (8.389056098930649, 8.38905609893065);
        assert!(test(2.0, (-2.0, -2.0), y, Dac).wid() < 1e-14);
        let y = test(2.0, (-2.0, 2.0), (0.0, y.1), Dac);
        assert!(y.inf() == 0.0 && y.sup() < 8.3890561);
        test(2.0, (-INF, -1.0), (1.0, INF), Dac);

        let y = (9.999995000001665e-7, 9.999995000001667e-7);
        assert!(test(1.0, (1e-6, 1e-6), y, Dac).wid() < 1e-21);
    }

    #[test]
    fn gamma_inc_regularized() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;
        type Op = fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet;
        let p: Op = TupperIntervalSet::gamma_inc_lower_regularized;
        let q: Op = TupperIntervalSet::gamma_inc_regularized;
        let eval = |op: Op, a: (f64, f64), x: (f64, f64)| {
            let a = TupperIntervalSet::from(dec_interval!(a.0, a.1).unwrap());
            let x = TupperIntervalSet::from(dec_interval!(x.0, x.1).unwrap());
            op(&a, &x)
        };
        // Checks that the result is a single interval with decoration `d` that contains `inner`,
        // the exact range rounded outward, and exceeds it by at most 4 ulps at each endpoint.
        let check = |op: Op, a: f64, x: (f64, f64), inner: Interval, d: Decoration| {
            let y = eval(op, (a, a), x).into_iter().exactly_one().unwrap();
            assert_tight(y.x, inner.inf(), inner.sup());
            assert_eq!(y.d, d);
        };

        // a > 0 ∧ a ∉ ℤ, where P(a, 0) = 0 and Q(a, 0) = 1.
        check(
            p,
            1.5,
            (2.0, 2.0),
            const_interval!(0.7385358700508893, 0.7385358700508894),
            Dac,
        );
        check(
            q,
            1.5,
            (2.0, 2.0),
            const_interval!(0.2614641299491106, 0.26146412994911067),
            Dac,
        );
        check(
            p,
            1.5,
            (0.0, 2.0),
            const_interval!(0.0, 0.7385358700508894),
            Dac,
        );
        check(
            q,
            1.5,
            (0.0, 2.0),
            const_interval!(0.2614641299491106, 1.0),
            Dac,
        );
        check(
            p,
            1.5,
            (1e-10, 1e-10),
            const_interval!(7.522527780185399e-16, 7.5225277801854e-16),
            Dac,
        );
        check(
            q,
            1.5,
            (1e-10, 1e-10),
            const_interval!(0.9999999999999992, 0.9999999999999993),
            Dac,
        );
        check(p, 1.5, (-1.0, 0.0), const_interval!(0.0, 0.0), Trv);
        assert!(eval(p, (1.5, 1.5), (-2.0, -1.0)).is_empty());

        // a = 1, 3, 5, …, where P(a, x) is increasing.
        check(
            p,
            3.0,
            (-2.0, 1.0),
            const_interval!(-6.38905609893065, 0.0803013970713942),
            Dac,
        );
        check(
            q,
            3.0,
            (-2.0, 1.0),
            const_interval!(0.9196986029286057, 7.38905609893065),
            Dac,
        );

        // a = 2, 4, 6, …, where P(a, x) attains the minimum 0 at x = 0.
        check(
            p,
            2.0,
            (-2.0, 1.0),
            const_interval!(0.0, 8.38905609893065),
            Dac,
        );
        check(
            q,
            2.0,
            (-2.0, 1.0),
            const_interval!(-7.38905609893065, 1.0),
            Dac,
        );
        check(p, 2.0, (-INF, 0.0), const_interval!(0.0, INF), Dac);
        check(q, 2.0, (-INF, 0.0), const_interval!(-INF, 1.0), Dac);

        // a = 0, -1, -2, …
        check(p, -1.0, (1.0, 2.0), const_interval!(1.0, 1.0), Dac);
        check(q, -1.0, (1.0, 2.0), const_interval!(0.0, 0.0), Dac);
        check(p, -1.0, (-2.0, -1.0), const_interval!(1.0, 1.0), Dac);
        check(p, -1.0, (-1.0, 1.0), const_interval!(1.0, 1.0), Trv);
        check(q, -1.0, (-1.0, 0.0), const_interval!(0.0, 0.0), Trv);
        assert!(eval(q, (-1.0, -1.0), (0.0, 0.0)).is_empty());

        // a ∈ (-2, -1), where Γ(a) > 0.
        check(
            p,
            -1.5,
            (1.0, 2.0),
            const_interval!(0.9464776673048635, 0.9949929609885326),
            Dac,
        );
        check(
            q,
            -1.5,
            (1.0, 2.0),
            const_interval!(0.005007039011467375, 0.05352233269513646),
            Dac,
        );
        check(p, -1.5, (0.0, INF), const_interval!(-INF, 1.0), Trv);
        check(q, -1.5, (0.0, INF), const_interval!(0.0, INF), Trv);

        // a ∈ (-1, 0), where Γ(a) < 0.
        check(
            p,
            -0.5,
            (1.0, 2.0),
            const_interval!(1.0084907026168295, 1.0502545416600124),
            Dac,
        );
        check(
            q,
            -0.5,
            (1.0, 2.0),
            const_interval!(-0.050254541660012225, -0.008490702616829637),
            Dac,
        );
        check(p, -0.5, (0.0, INF), const_interval!(1.0, INF), Trv);
        check(q, -0.5, (0.0, INF), const_interval!(-INF, 0.0), Trv);

        // Arb's enclosure of one of P and Q can be much looser than that of the other.
        let y = eval(p, (-3.7, -3.6), (10.0, 10.0))
            .into_iter()
            .exactly_one()
            .unwrap();
        assert!(y.x.subset(const_interval!(-0.1, 1.0)), "{y:?}");
        for (op, v) in [(p, 1.0), (q, 0.0)] {
            let y = eval(op, (-1e-17, 1e-17), (1e-300, 1e-300))
                .into_iter()
                .exactly_one()
                .unwrap();
            assert!(y.x.contains(v) && (y.x - i(v)).mag() < 1e-14, "{y:?}");
        }

        // Inexact a around poles of Γ, where P(a, x) and Q(a, x) tend to 1 and 0.
        for a in [(-1.0000000000000002, -0.9999999999999999), (-1e-17, 1e-17)] {
            for (op, v) in [(p, 1.0), (q, 0.0)] {
                let y = eval(op, a, (1.0, 2.0)).into_iter().exactly_one().unwrap();
                assert!(y.x.contains(v) && (y.x - i(v)).mag() < 1e-15, "{y:?}");
                assert_eq!(y.d, Dac);
            }
        }
    }
}
