use super::{gamma::arb_gamma_ru, *};

const ZERO_TO_ONE: Interval = const_interval!(0.0, 1.0);

impl TupperIntervalSet {
    pub fn exp_integral_e(&self, rhs: &Self) -> Self {
        use ExpIntegralEParamKind::*;
        let mut rs = Self::new();
        for s in self {
            for x in rhs {
                if let Some(g) = s.g.union(x.g) {
                    let kinds = || ExpIntegralEParamKind::possible_kinds(s.x);
                    let def = domain_over_kinds(kinds(), x.x, exp_integral_e_domain);
                    let dec = if def.certainly_true() {
                        // Assuming the restriction of f to s × x is continuous.
                        Decoration::Dac.min(s.d).min(x.d)
                    } else {
                        Decoration::Trv
                    };
                    let eval = |x: Interval| {
                        eval_over_kinds(kinds(), x, exp_integral_e_value, exp_integral_e_domain)
                    };
                    // E_s is real on both sides of x = 0 only if s = 0, -1, -2, …,
                    // where the two sides are kept apart.
                    let two_sided = kinds().is_some_and(|mut kinds| {
                        kinds.any(|(kind, _)| matches!(kind, NonPositiveEven | NegativeOdd))
                    });
                    let ys = if !def.possibly_true() {
                        [Interval::EMPTY; 2]
                    } else if two_sided && x.x.inf() < 0.0 && x.x.sup() > 0.0 {
                        [
                            eval(x.x.intersection(N_INF_TO_ZERO)),
                            eval(x.x.intersection(ZERO_TO_INF)),
                        ]
                    } else {
                        [eval(x.x), Interval::EMPTY]
                    };
                    rs.insert_pieces(ys, dec, g);
                }
            }
        }
        rs.normalize(false);
        rs
    }

    impl_arb_op!(
        gamma_inc(s, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(s, false),
            x,
            gamma_inc_value,
            gamma_inc_domain
        ),
        domain_over_kinds(
            GammaIncParamKind::possible_kinds(s, false),
            x,
            gamma_inc_domain
        )
    );

    impl_arb_op!(
        gamma_inc_lower(s, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(s, false),
            x,
            gamma_inc_lower_value,
            gamma_inc_lower_domain
        ),
        domain_over_kinds(
            GammaIncParamKind::possible_kinds(s, false),
            x,
            gamma_inc_lower_domain
        )
    );

    impl_arb_op!(
        gamma_inc_lower_regularized(s, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(s, true),
            x,
            gamma_inc_lower_regularized_value,
            gamma_inc_regularized_domain
        ),
        domain_over_kinds(
            GammaIncParamKind::possible_kinds(s, true),
            x,
            gamma_inc_regularized_domain
        )
    );

    impl_arb_op!(
        gamma_inc_regularized(s, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(s, true),
            x,
            gamma_inc_regularized_value,
            gamma_inc_regularized_domain
        ),
        domain_over_kinds(
            GammaIncParamKind::possible_kinds(s, true),
            x,
            gamma_inc_regularized_domain
        )
    );
}

/// The kind of the order s of E_s(x), on which its domain and monotonicity depend.
#[derive(Clone, Copy)]
enum ExpIntegralEParamKind {
    /// s = 0, -2, -4, …
    NonPositiveEven,
    /// s = -1, -3, -5, …
    NegativeOdd,
    /// s ≤ 1 ∧ s ∉ {0, -1, -2, …}.
    OneOrNonIntegerBelowOne,
    /// s > 1.
    AboveOne,
}

impl ExpIntegralEParamKind {
    /// Returns the possible kinds of s, given its enclosure `s`.
    ///
    /// Each kind is paired with an enclosure of the values of s of that kind.
    /// Returns `None` if `s` contains more than one nonpositive integer.
    fn possible_kinds(s: Interval) -> Option<impl Iterator<Item = (Self, Interval)>> {
        let a = s.inf();
        let b = s.sup();
        let m = a.ceil();
        let n = b.floor().min(0.0);
        if m < n {
            return None;
        }

        Some(
            [
                (m == n).then(|| {
                    let kind = if n % 2.0 == 0.0 {
                        Self::NonPositiveEven
                    } else {
                        Self::NegativeOdd
                    };
                    (kind, i(n))
                }),
                (!(a == n && n == b) && a <= 1.0)
                    .then(|| (Self::OneOrNonIntegerBelowOne, s.intersection(N_INF_TO_ONE))),
                (b > 1.0).then(|| (Self::AboveOne, s.intersection(ONE_TO_INF))),
            ]
            .into_iter()
            .flatten(),
        )
    }
}

arb_fn!(
    arb_expint(s, x),
    arb_hypgeom_expint(s, s, x, ARB_PREC),
    Interval::ENTIRE
);

/// Returns an enclosure of E_s(x).
fn arb_exp_integral_e(s: Interval, x: Interval) -> Interval {
    if s.inf() > 1.0 && x.inf() > 0.0 {
        // e^(-x)/(x + s) < E_s(x) < e^(-x)/(x + s - 1), which follows from
        // p E_(p+1)(x) = e^(-x) - x E_p(x) (DLMF 8.19.12) with p = s and s - 1,
        // since E_p(x) is decreasing in p.
        let one = const_interval!(1.0, 1.0);
        let e = (-x).exp();
        let y = interval!((e / (x + s)).inf(), (e / (x + s - one)).sup()).unwrap();
        if is_accurate(y) {
            // Arb takes long for large s, e.g., about 1 ms for s = 10^20 and x = 1.
            return y;
        }
        // Arb fails for some arguments, e.g., s = 10^6 and x = 10^-300.
        y.intersection(arb_expint(s, x))
    } else {
        arb_expint(s, x)
    }
}

/// Returns an enclosure of E_s(x), where s is of the kind `kind`.
fn exp_integral_e_value(kind: ExpIntegralEParamKind, s: Interval, x: Interval) -> Interval {
    use ExpIntegralEParamKind::*;
    let y_nonneg = if x.sup() > 0.0 || x.sup() == 0.0 && matches!(kind, AboveOne) {
        exp_integral_e_decreasing(s, x.intersection(ZERO_TO_INF))
    } else {
        Interval::EMPTY
    };
    let y_neg = if x.inf() < 0.0 {
        let x = x.intersection(N_INF_TO_ZERO);
        match kind {
            NonPositiveEven => exp_integral_e_neg_unimodal(s, x),
            NegativeOdd => exp_integral_e_neg_increasing(s, x),
            OneOrNonIntegerBelowOne | AboveOne => Interval::EMPTY,
        }
    } else {
        Interval::EMPTY
    };
    y_nonneg.convex_hull(y_neg)
}

/// Returns whether E_s(x) is defined on `x`, where s is of the kind `kind`.
fn exp_integral_e_domain(kind: ExpIntegralEParamKind, x: Interval) -> Ternary {
    use ExpIntegralEParamKind::*;
    match kind {
        NonPositiveEven | NegativeOdd => ne!(x, 0.0),
        OneOrNonIntegerBelowOne => gt!(x, 0.0),
        // E_s(0) = 1/(s - 1).
        AboveOne => ge!(x, 0.0),
    }
}

/// Returns an enclosure of E_s(x) for x ⊆ [0, +∞], on which E_s is decreasing.
fn exp_integral_e_decreasing(s: Interval, x: Interval) -> Interval {
    let y = if x.is_singleton() {
        arb_exp_integral_e(s, x)
    } else {
        let a = x.inf();
        let b = x.sup();
        let inf = if b == f64::INFINITY {
            0.0
        } else {
            arb_exp_integral_e(s, i(b)).inf()
        };
        let sup = if a == 0.0 && s.inf() <= 1.0 {
            // E_s(x) → +∞ as x → 0⁺.
            f64::INFINITY
        } else {
            arb_exp_integral_e(s, i(a)).sup()
        };
        interval!(inf, sup).unwrap()
    };
    y.intersection(ZERO_TO_INF)
}

/// Returns an enclosure of E_s(x) for x ⊆ [-∞, 0], where s = -1, -3, -5, …,
/// on which E_s is increasing from -∞ to +∞.
fn exp_integral_e_neg_increasing(s: Interval, x: Interval) -> Interval {
    if x.is_singleton() {
        return arb_exp_integral_e(s, x);
    }
    let a = x.inf();
    let b = x.sup();
    let inf = if a == f64::NEG_INFINITY {
        a
    } else {
        arb_exp_integral_e(s, i(a)).inf()
    };
    let sup = if b == 0.0 {
        f64::INFINITY
    } else {
        arb_exp_integral_e(s, i(b)).sup()
    };
    interval!(inf, sup).unwrap()
}

/// Returns an enclosure of E_s(x) for x ⊆ [-∞, 0], where s = 0, -2, -4, ….
///
/// On (-∞, 0), E_s tends to -∞ at both ends and has a single critical point r, where
/// E_(s-1)(r) = 0, and thus E_s(r) = -e^(-r)/(1 - s) by DLMF 8.19.12.
fn exp_integral_e_neg_unimodal(s: Interval, x: Interval) -> Interval {
    if x.is_singleton() {
        return arb_exp_integral_e(s, x);
    }
    let one = const_interval!(1.0, 1.0);
    let a = x.inf();
    let b = x.sup();
    let ends = |t: f64| {
        if t == f64::NEG_INFINITY || t == 0.0 {
            (f64::NEG_INFINITY, f64::NEG_INFINITY)
        } else {
            let y = arb_exp_integral_e(s, i(t));
            (y.inf(), y.sup())
        }
    };
    let (inf_a, sup_a) = ends(a);
    let (inf_b, sup_b) = ends(b);
    let inf = inf_a.min(inf_b);
    // E_s' = -E_(s-1), which is positive on (-∞, r) and negative on (r, 0).
    let increasing = b < 0.0 && arb_exp_integral_e(s - one, i(b)).sup() < 0.0;
    let decreasing = a > f64::NEG_INFINITY && arb_exp_integral_e(s - one, i(a)).inf() > 0.0;
    let sup = if increasing {
        sup_b
    } else if decreasing {
        sup_a
    } else {
        // r can be in x, and E_s(r) ≤ -e^(-b)/(1 - s).
        let sup_r = (-(-i(b)).exp() / (one - s)).sup();
        sup_a.max(sup_b).max(sup_r)
    };
    interval!(inf, sup).unwrap()
}

fn arb_gamma_inc(s: Interval, x: Interval) -> Interval {
    arb_gamma_upper(s, x, false)
}

/// Returns an enclosure of Γ(s, x), where s is of the kind `kind`.
fn gamma_inc_value(kind: GammaIncParamKind, s: Interval, x: Interval) -> Interval {
    match kind {
        GammaIncParamKind::PositiveOdd => gamma_inc_decreasing(s, x),
        GammaIncParamKind::PositiveEven => {
            // Γ(s, x) is increasing on (-∞, 0] and decreasing on [0, +∞).
            let a = x.inf();
            let b = x.sup();
            if a >= 0.0 {
                gamma_inc_decreasing(s, x)
            } else if x.is_singleton() {
                arb_gamma_inc(s, x)
            } else {
                let inf_a = if a == f64::NEG_INFINITY {
                    a
                } else {
                    arb_gamma_inc(s, i(a)).inf()
                };
                let inf_b = if b <= 0.0 {
                    f64::INFINITY
                } else if b == f64::INFINITY {
                    0.0
                } else {
                    arb_gamma_inc(s, i(b)).inf()
                };
                let sup = arb_gamma_inc(s, i(b.min(0.0))).sup();
                interval!(inf_a.min(inf_b), sup).unwrap()
            }
        }
        GammaIncParamKind::NonPositiveInteger
        | GammaIncParamKind::PositiveNonInteger
        | GammaIncParamKind::NegativeNonInteger => {
            gamma_inc_decreasing(s, x.intersection(ZERO_TO_INF))
        }
    }
}

/// Returns whether Γ(s, x) is defined on `x`, where s is of the kind `kind`.
fn gamma_inc_domain(kind: GammaIncParamKind, x: Interval) -> Ternary {
    match kind {
        GammaIncParamKind::PositiveOdd | GammaIncParamKind::PositiveEven => Ternary::True,
        // Γ(s, 0) = Γ(s).
        GammaIncParamKind::PositiveNonInteger => ge!(x, 0.0),
        GammaIncParamKind::NonPositiveInteger | GammaIncParamKind::NegativeNonInteger => {
            gt!(x, 0.0)
        }
    }
}

/// Returns an enclosure of Γ(s, x), assuming `x` ⊆ [0, +∞] or s = 1, 3, 5, …,
/// on which Γ(s, ·) is positive and decreasing.
fn gamma_inc_decreasing(s: Interval, x: Interval) -> Interval {
    let y = if x.is_singleton() {
        arb_gamma_inc(s, x)
    } else {
        let a = x.inf();
        let b = x.sup();
        let inf = if b == f64::INFINITY {
            0.0
        } else {
            arb_gamma_inc(s, i(b)).inf()
        };
        let sup = if a == f64::NEG_INFINITY || a == 0.0 && s.inf() <= 0.0 {
            // Γ(s, x) → +∞ as x → -∞ or x → 0⁺, respectively.
            f64::INFINITY
        } else {
            arb_gamma_inc(s, i(a)).sup()
        };
        interval!(inf, sup).unwrap()
    };
    y.intersection(ZERO_TO_INF)
}

arb_fn!(
    arb_gamma_inc_lower(a, x),
    arb_hypgeom_gamma_lower(a, a, x, 0, ARB_PREC),
    Interval::ENTIRE
);

/// Returns an enclosure of γ(s, x), where s is of the kind `kind`.
fn gamma_inc_lower_value(kind: GammaIncParamKind, s: Interval, x: Interval) -> Interval {
    match kind {
        GammaIncParamKind::PositiveOdd => gamma_inc_lower_increasing(s, x),
        GammaIncParamKind::PositiveEven => {
            // γ(s, x) is decreasing on (-∞, 0] and increasing on [0, +∞), where γ(s, 0) = 0.
            let a = x.inf();
            let b = x.sup();
            if a >= 0.0 {
                gamma_inc_lower_increasing(s, x)
            } else if x.is_singleton() {
                arb_gamma_inc_lower(s, x)
            } else {
                let sup_a = if a == f64::NEG_INFINITY {
                    f64::INFINITY
                } else {
                    arb_gamma_inc_lower(s, i(a)).sup()
                };
                let sup_b = if b <= 0.0 {
                    f64::NEG_INFINITY
                } else {
                    gamma_inc_lower_increasing(s, interval!(0.0, b).unwrap()).sup()
                };
                let inf = if b >= 0.0 {
                    0.0
                } else {
                    arb_gamma_inc_lower(s, i(b)).inf()
                };
                interval!(inf, sup_a.max(sup_b)).unwrap()
            }
        }
        GammaIncParamKind::NonPositiveInteger => Interval::EMPTY,
        GammaIncParamKind::PositiveNonInteger | GammaIncParamKind::NegativeNonInteger => {
            gamma_inc_lower_increasing(s, x.intersection(ZERO_TO_INF))
        }
    }
}

/// Returns whether γ(s, x) is defined on `x`, where s is of the kind `kind`.
fn gamma_inc_lower_domain(kind: GammaIncParamKind, x: Interval) -> Ternary {
    match kind {
        GammaIncParamKind::PositiveOdd | GammaIncParamKind::PositiveEven => Ternary::True,
        // γ(s, x) has poles at s = 0, -1, -2, ….
        GammaIncParamKind::NonPositiveInteger => Ternary::False,
        GammaIncParamKind::PositiveNonInteger => ge!(x, 0.0),
        GammaIncParamKind::NegativeNonInteger => gt!(x, 0.0),
    }
}

/// Returns an enclosure of γ(s, x), assuming `x` ⊆ [0, +∞] or s = 1, 3, 5, …,
/// on which γ(s, ·) is increasing.
fn gamma_inc_lower_increasing(s: Interval, x: Interval) -> Interval {
    if x.is_singleton() {
        return arb_gamma_inc_lower(s, x);
    }
    let a = x.inf();
    let b = x.sup();
    let inf = if a == f64::NEG_INFINITY || a == 0.0 && s.inf() < 0.0 {
        // γ(s, x) → -∞ as x → -∞ or x → 0⁺, respectively.
        f64::NEG_INFINITY
    } else {
        arb_gamma_inc_lower(s, i(a)).inf()
    };
    let sup = if b == f64::INFINITY {
        // γ(s, x) → Γ(s) as x → +∞.
        arb_gamma_ru(s)
    } else {
        arb_gamma_inc_lower(s, i(b)).sup()
    };
    interval!(inf, sup).unwrap()
}

arb_fn!(
    arb_gamma_inc_lower_regularized(a, x),
    arb_hypgeom_gamma_lower(a, a, x, 1, ARB_PREC),
    Interval::ENTIRE
);

/// Returns an enclosure of P(s, `x`).
fn gamma_inc_lower_regularized_point(s: Interval, x: f64) -> Interval {
    let y = arb_gamma_inc_lower_regularized(s, i(x));
    if is_accurate(y) {
        y
    } else {
        // Arb's P can be much looser than its Q, e.g., [-∞, +∞] if `s` contains a pole of Γ
        // and is not a point.
        y.intersection(const_interval!(1.0, 1.0) - arb_gamma_inc_regularized(s, i(x)))
    }
}

/// Returns an enclosure of P(s, x), where s is of the kind `kind`.
fn gamma_inc_lower_regularized_value(
    kind: GammaIncParamKind,
    s: Interval,
    x: Interval,
) -> Interval {
    use GammaIncParamKind::*;
    // ∂P/∂x = x^(s-1) e^(-x)/Γ(s), and P(s, x) → 1 as x → +∞.
    let p = |t: f64| {
        if t == f64::INFINITY {
            const_interval!(1.0, 1.0)
        } else if s.inf() >= 0.0 {
            // For s > 0 and x > 0, 1 - P(s, x) is the probability that a gamma variate with shape s
            // exceeds x, which increases with s, since the sum of independent gamma variates
            // with shapes s and δ is a gamma variate with shape s + δ. So P(s, x) is decreasing
            // in s, and is evaluated at the endpoints of `s`, which is faster than over the ball.
            monotone_over(s, false, |s| gamma_inc_lower_regularized_point(i(s), t))
        } else {
            gamma_inc_lower_regularized_point(s, t)
        }
    };
    let pos_inf = const_interval!(f64::MAX, f64::INFINITY);
    let neg_inf = const_interval!(f64::NEG_INFINITY, f64::MIN);
    let x_nonneg = x.intersection(ZERO_TO_INF);
    match kind {
        PositiveOdd => {
            // P(s, x) is increasing, and tends to -∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    neg_inf
                } else {
                    p(t)
                }
            };
            monotone_over(x, true, at).intersection(N_INF_TO_ONE)
        }
        PositiveEven => {
            // P(s, x) is decreasing on (-∞, 0] and increasing on [0, +∞), where P(s, 0) = 0,
            // and tends to +∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    pos_inf
                } else {
                    p(t)
                }
            };
            let a = x.inf();
            let b = x.sup();
            let y = if a >= 0.0 {
                monotone_over(x, true, at)
            } else if b <= 0.0 {
                monotone_over(x, false, at)
            } else {
                interval!(0.0, at(a).sup().max(at(b).sup())).unwrap()
            };
            y.intersection(ZERO_TO_INF)
        }
        // P(s, x) = x^s γ*(s, x) = x^s x^(-s) = 1 (DLMF 8.2.6, 8.4.12).
        NonPositiveInteger => const_interval!(1.0, 1.0),
        // P(s, 0) = 0.
        PositiveNonInteger => monotone_over(x_nonneg, true, p).intersection(ZERO_TO_ONE),
        NegativeNonInteger => {
            if gamma_is_positive_on(s) {
                // P(s, x) → -∞ as x → 0⁺.
                let at = |t| if t == 0.0 { neg_inf } else { p(t) };
                monotone_over(x_nonneg, true, at).intersection(N_INF_TO_ONE)
            } else {
                // P(s, x) → +∞ as x → 0⁺.
                let at = |t| if t == 0.0 { pos_inf } else { p(t) };
                monotone_over(x_nonneg, false, at).intersection(ONE_TO_INF)
            }
        }
    }
}

fn arb_gamma_inc_regularized(s: Interval, x: Interval) -> Interval {
    arb_gamma_upper(s, x, true)
}

/// Returns an enclosure of Q(s, `x`).
fn gamma_inc_regularized_point(s: Interval, x: f64) -> Interval {
    let y = arb_gamma_inc_regularized(s, i(x));
    if is_accurate(y) {
        y
    } else {
        // Arb's Q can be much looser than its P, e.g., [-6.2e257, 6.2e257] for s = [0, 10^-17]
        // and x = 10^-300.
        y.intersection(const_interval!(1.0, 1.0) - arb_gamma_inc_lower_regularized(s, i(x)))
    }
}

/// Returns an enclosure of Q(s, x), where s is of the kind `kind`.
fn gamma_inc_regularized_value(kind: GammaIncParamKind, s: Interval, x: Interval) -> Interval {
    use GammaIncParamKind::*;
    // ∂Q/∂x = -x^(s-1) e^(-x)/Γ(s), and Q(s, x) → 0 as x → +∞.
    let q = |t: f64| {
        if t == f64::INFINITY {
            ZERO
        } else if s.inf() >= 0.0 {
            // Q(s, x) = 1 - P(s, x) is increasing in s for s > 0 and x > 0
            // (see `gamma_inc_lower_regularized_value`).
            monotone_over(s, true, |s| gamma_inc_regularized_point(i(s), t))
        } else {
            gamma_inc_regularized_point(s, t)
        }
    };
    let pos_inf = const_interval!(f64::MAX, f64::INFINITY);
    let neg_inf = const_interval!(f64::NEG_INFINITY, f64::MIN);
    let x_nonneg = x.intersection(ZERO_TO_INF);
    match kind {
        PositiveOdd => {
            // Q(s, x) is decreasing, and tends to +∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    pos_inf
                } else {
                    q(t)
                }
            };
            monotone_over(x, false, at).intersection(ZERO_TO_INF)
        }
        PositiveEven => {
            // Q(s, x) is increasing on (-∞, 0] and decreasing on [0, +∞), where Q(s, 0) = 1,
            // and tends to -∞ as x → -∞.
            let at = |t| {
                if t == f64::NEG_INFINITY {
                    neg_inf
                } else {
                    q(t)
                }
            };
            let a = x.inf();
            let b = x.sup();
            let y = if a >= 0.0 {
                monotone_over(x, false, at)
            } else if b <= 0.0 {
                monotone_over(x, true, at)
            } else {
                interval!(at(a).inf().min(at(b).inf()), 1.0).unwrap()
            };
            y.intersection(N_INF_TO_ONE)
        }
        // Q(s, x) = 1 - P(s, x) = 0.
        NonPositiveInteger => ZERO,
        // Q(s, 0) = 1.
        PositiveNonInteger => monotone_over(x_nonneg, false, q).intersection(ZERO_TO_ONE),
        NegativeNonInteger => {
            if gamma_is_positive_on(s) {
                // Q(s, x) → +∞ as x → 0⁺.
                let at = |t| if t == 0.0 { pos_inf } else { q(t) };
                monotone_over(x_nonneg, false, at).intersection(ZERO_TO_INF)
            } else {
                // Q(s, x) → -∞ as x → 0⁺.
                let at = |t| if t == 0.0 { neg_inf } else { q(t) };
                monotone_over(x_nonneg, true, at).intersection(N_INF_TO_ZERO)
            }
        }
    }
}

/// The kind of the parameter s of Γ(s, x), γ(s, x), P(s, x) and Q(s, x), on which their domains
/// and monotonicity depend.
#[derive(Clone, Copy)]
enum GammaIncParamKind {
    /// s = 1, 3, 5, …
    PositiveOdd,
    /// s = 2, 4, 6, …
    PositiveEven,
    /// s = 0, -1, -2, …
    NonPositiveInteger,
    /// s > 0 ∧ s ∉ ℤ.
    PositiveNonInteger,
    /// s < 0 ∧ s ∉ ℤ.
    NegativeNonInteger,
}

impl GammaIncParamKind {
    /// Returns the possible kinds of s, given its enclosure `s`.
    ///
    /// Each kind is paired with an enclosure of the values of s of that kind.
    /// If `split_at_pole` is `true`, the negative non-integer values are split at the pole of Γ
    /// among them, so that Γ has a constant sign on each part, on which the monotonicity
    /// of P(s, x) and Q(s, x) depends.
    /// Returns `None` if `s` contains more than one integer.
    fn possible_kinds(
        s: Interval,
        split_at_pole: bool,
    ) -> Option<impl Iterator<Item = (Self, Interval)>> {
        let a = s.inf();
        let b = s.sup();
        let m = a.ceil();
        let n = b.floor();
        if m < n {
            return None;
        }

        let is_integer_singleton = a == n && n == b;
        let neg = s.intersection(N_INF_TO_ZERO);
        let neg_parts = if split_at_pole && m == n && n < 0.0 {
            [interval!(a, n).unwrap(), interval!(n, neg.sup()).unwrap()]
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
                (!is_integer_singleton && b > 0.0)
                    .then(|| (Self::PositiveNonInteger, s.intersection(ZERO_TO_INF))),
                neg_kind(neg_parts[0]),
                neg_kind(neg_parts[1]),
            ]
            .into_iter()
            .flatten(),
        )
    }
}

/// Returns an enclosure of Γ(s, x), or Q(s, x) if `regularized` is `true`.
fn arb_gamma_upper(s: Interval, x: Interval, regularized: bool) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::arb_hypgeom_gamma_upper;
    // Arb can lose all precision for tiny s, e.g., in Γ(10^-300, 10^-300),
    // or give up, e.g., in Γ(-10^250, 10^300). So we retry with higher precision.
    let s = Arb::from_interval(s);
    let x = Arb::from_interval(x);
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
        unsafe {
            arb_hypgeom_gamma_upper(
                y.as_mut_ptr(),
                s.as_ptr(),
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
            .fold(Interval::EMPTY, |y, (kind, s)| {
                y.convex_hull(value(kind, s, x))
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

/// Returns whether P(s, x) and Q(s, x) are defined on `x`, where s is of the kind `kind`.
fn gamma_inc_regularized_domain(kind: GammaIncParamKind, x: Interval) -> Ternary {
    use GammaIncParamKind::*;
    match kind {
        // P(s, x) = x^s γ*(s, x) = x^s x^(-s) (DLMF 8.2.6, 8.4.12) is undefined at x = 0,
        // as is 0^0.
        NonPositiveInteger => ne!(x, 0.0),
        PositiveOdd | PositiveEven | PositiveNonInteger | NegativeNonInteger => {
            gamma_inc_domain(kind, x)
        }
    }
}

/// Returns `true` if Γ is positive on `s`, which must lie between two consecutive poles of Γ.
fn gamma_is_positive_on(s: Interval) -> bool {
    // Γ(s) > 0 for s ∈ (-2, -1) ∪ (-4, -3) ∪ …, and Γ(s) < 0 for s ∈ (-1, 0) ∪ (-3, -2) ∪ ….
    s.inf().floor() % 2.0 == 0.0
}

/// Returns an enclosure of f over `x`, where f is increasing on `x` if `increasing` is `true`
/// and decreasing otherwise, given a function that returns an enclosure of f(t),
/// or of its limit, at each endpoint t of `x`.
fn monotone_over(x: Interval, increasing: bool, f: impl Fn(f64) -> Interval) -> Interval {
    if x.is_empty() {
        return Interval::EMPTY;
    }
    let ya = f(x.inf());
    let yb = if x.is_singleton() { ya } else { f(x.sup()) };
    let (lo, hi) = if increasing { (ya, yb) } else { (yb, ya) };
    interval!(lo.inf(), hi.sup()).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::*;

    #[test]
    fn exp_integral_e() {
        use Decoration::*;
        let f = |s: Interval, (a, b): (f64, f64)| {
            let s = TupperIntervalSet::from(DecInterval::new(s));
            let ys = s.exp_integral_e(&TupperIntervalSet::from(dec_interval!(a, b).unwrap()));
            let hull = ys.iter().fold(Interval::EMPTY, |h, y| h.convex_hull(y.x));
            ys.iter().next().map(|y| (hull, y.d))
        };
        let p = |s: f64| interval!(s, s).unwrap();
        // Checks that `y` contains [y0, y1] and is at most `tol` wider.
        let check = |y: Interval, y0: f64, y1: f64, tol: f64| {
            assert!(
                y.inf() <= y0 && y1 <= y.sup() && y.wid() <= y1 - y0 + tol,
                "{y:?}"
            );
        };

        // E_s is decreasing on [0, +∞).
        let (y, d) = f(p(2.0), (1.0, 1.0)).unwrap();
        check(y, 0.14849550677592202, 0.14849550677592205, 1e-16);
        assert_eq!(d, Dac);
        let (y, d) = f(p(3.0), (0.0, 1.0)).unwrap();
        check(y, 0.10969196719776013, 0.5, 1e-15);
        assert_eq!(d, Dac);
        let (y, _) = f(p(0.5), (2.0, 2.0)).unwrap();
        check(y, 0.057026123992892044, 0.05702612399289205, 1e-16);
        // E_s(x) → +∞ as x → 0⁺ for s ≤ 1.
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
        // An enclosure of 1 + 10^-20, for which E_s(0) = 1/(s - 1) = 10^20, unlike for s = 1.
        let (y, d) = f(const_interval!(1.0, 1.0000000000000002), (0.0, 0.0)).unwrap();
        assert!(y.sup() == f64::INFINITY && d == Trv);
        // Huge orders.
        let (y, _) = f(p(1e20), (1.0, 1.0)).unwrap();
        check(y, 3.678794411714423e-21, 3.678794411714424e-21, 1e-35);
        let (y, _) = f(const_interval!(1e20, 1.0000000000000002e20), (1.0, 1.0)).unwrap();
        check(y, 3.678794411714423e-21, 3.678794411714424e-21, 1e-35);

        // For s = -1, -3, -5, …, E_s is increasing on (-∞, 0).
        let (y, d) = f(p(-1.0), (-2.0, -0.5)).unwrap();
        check(y, -1.8472640247326626, 3.2974425414002564, 1e-14);
        assert_eq!(d, Dac);
        // For s = 0, -2, -4, …, E_s has a single maximum on (-∞, 0),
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
    }

    #[test]
    fn gamma_inc() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;

        fn f(s: f64, (a, b): (f64, f64)) -> TupperIntervalSet {
            let s = TupperIntervalSet::from(dec_interval!(s, s).unwrap());
            s.gamma_inc(&TupperIntervalSet::from(dec_interval!(a, b).unwrap()))
        }

        // Checks that `f(s, x)` is a single interval with decoration `d` that contains [y0, y1].
        fn test(s: f64, x: (f64, f64), (y0, y1): (f64, f64), d: Decoration) -> Interval {
            let ys = f(s, x);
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
        let f = |op: Op, s: Interval, (a, b): (f64, f64)| {
            let s = TupperIntervalSet::from(DecInterval::new(s));
            let ys = op(&s, &TupperIntervalSet::from(dec_interval!(a, b).unwrap()));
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

        // Arb's Γ(s) over a ball around the minimum point of Γ, which is patched to bound the
        // propagated error over the whole ball. Γ(1.4616371449683623) = 0.88560319442160085….
        let (y, _) = f(
            upper,
            const_interval!(1.4616271449683623, 1.4616371449683623),
            (0.0, 0.0),
        )
        .unwrap();
        assert!(y.sup() >= 0.885603194421601, "{y:?}");

        // Enclosures of 21/10, 1/3 and -1/3.
        let s = const_interval!(2.0999999999999996, 2.1);
        let (y, d) = f(upper, s, (1.0, 2.0)).unwrap();
        check(y, 0.4555887483576975, 0.797795750191802, 1e-14);
        assert_eq!(d, Dac);
        let (y, d) = f(upper, s, (0.0, 0.0)).unwrap();
        check(y, 1.0464858468535605, 1.0464858468535607, 1e-14);
        assert_eq!(d, Dac);
        assert_eq!(f(upper, s, (-1.0, 1.0)).unwrap().1, Trv);
        assert_eq!(f(upper, s, (-2.0, -1.0)), None);

        let s = const_interval!(0.3333333333333333, 0.33333333333333337);
        let (y, d) = f(lower, s, (0.0, 1.0)).unwrap();
        check(y, 0.0, 2.4225335464190145, 1e-14);
        assert_eq!(d, Dac);

        let s = const_interval!(-0.33333333333333337, -0.3333333333333333);
        let (y, d) = f(lower, s, (1.0, 2.0)).unwrap();
        check(y, -4.252703798441052, -4.097683378496863, 1e-14);
        assert_eq!(d, Dac);
        let (y, d) = f(lower, s, (0.0, 1.0)).unwrap();
        assert!(y.inf() == f64::NEG_INFINITY && y.sup() >= -4.252703798441051);
        assert_eq!(d, Trv);

        // An enclosure of 2 + 10^-20, which contains the integer 2.
        // Γ(2, x) = (1 + x) e^(-x), which is defined for x < 0, unlike Γ(s, x) for s ∉ ℤ.
        let s = const_interval!(2.0, 2.0000000000000004);
        let (y, d) = f(upper, s, (1.0, 2.0)).unwrap();
        check(y, 0.40600584970983805, 0.7357588823428847, 1e-14);
        assert_eq!(d, Dac);
        let (y, d) = f(upper, s, (-2.0, -1.0)).unwrap();
        check(y, -7.38905609893065, 0.0, 1e-14);
        assert_eq!(d, Trv);
        let (y, d) = f(upper, s, (-1.0, 0.0)).unwrap();
        check(y, 0.0, 1.0, 1e-14);
        assert_eq!(d, Trv);
        let (_, d) = f(lower, s, (1.0, 2.0)).unwrap();
        assert_eq!(d, Dac);
        // An enclosure of 10^-400, which contains the pole of γ(s, x) at s = 0.
        let s = const_interval!(0.0, 5e-324);
        assert_eq!(f(lower, s, (1.0, 2.0)).unwrap(), (Interval::ENTIRE, Trv));
        assert_eq!(f(lower, s, (-2.0, -1.0)), None);
    }

    #[test]
    fn gamma_inc_lower() {
        use Decoration::*;
        const INF: f64 = f64::INFINITY;

        fn f(s: f64, (a, b): (f64, f64)) -> TupperIntervalSet {
            let s = TupperIntervalSet::from(dec_interval!(s, s).unwrap());
            s.gamma_inc_lower(&TupperIntervalSet::from(dec_interval!(a, b).unwrap()))
        }

        // Checks that `f(s, x)` is a single interval with decoration `d` that contains [y0, y1].
        fn test(s: f64, x: (f64, f64), (y0, y1): (f64, f64), d: Decoration) -> Interval {
            let ys = f(s, x);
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
        // γ(s, x) → Γ(s) as x → +∞.
        test(
            2.5,
            (1.0, INF),
            (0.20053759629003473, 1.329340388179137),
            Dac,
        );

        // γ(s, x) → -∞ as x → 0⁺ for s < 0.
        test(-0.5, (0.0, 1.0), (-INF, -3.7230554135925926), Trv);
        test(
            -0.5,
            (1.0, 2.0),
            (-3.723055413592593, -3.5750064589112185),
            Dac,
        );
        assert!(f(0.0, (1.0, 2.0)).is_empty());
        assert!(f(-1.0, (1.0, 2.0)).is_empty());

        // For odd s, γ(s, x) is increasing.
        let y = (-0.7182818284590453, -0.7182818284590452);
        assert!(test(3.0, (-1.0, -1.0), y, Dac).wid() < 1e-15);
        let y = (-1806168.1951741509, -1806168.1951741506);
        assert!(test(3.0, (-10.0, -10.0), y, Dac).wid() < 1e-9);
        test(3.0, (-INF, INF), (-INF, 2.0), Dac);

        // For even s, γ(s, x) is decreasing on (-∞, 0] and increasing on [0, +∞).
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
        let eval = |op: Op, s: (f64, f64), x: (f64, f64)| {
            let s = TupperIntervalSet::from(dec_interval!(s.0, s.1).unwrap());
            let x = TupperIntervalSet::from(dec_interval!(x.0, x.1).unwrap());
            op(&s, &x)
        };
        // Checks that the result is a single interval with decoration `d` that contains `inner`,
        // the exact range rounded outward, and exceeds it by at most 4 ulps at each endpoint.
        let check = |op: Op, s: f64, x: (f64, f64), inner: Interval, d: Decoration| {
            let y = eval(op, (s, s), x).into_iter().exactly_one().unwrap();
            let lo = (0..4).fold(inner.inf(), |t, _| t.next_down());
            let hi = (0..4).fold(inner.sup(), |t, _| t.next_up());
            assert!(
                inner.subset(y.x) && lo <= y.x.inf() && y.x.sup() <= hi,
                "{y:?}"
            );
            assert_eq!(y.d, d);
        };

        // s > 0 ∧ s ∉ ℤ, where P(s, 0) = 0 and Q(s, 0) = 1.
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

        // s = 1, 3, 5, …, where P(s, x) is increasing.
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

        // s = 2, 4, 6, …, where P(s, x) attains the minimum 0 at x = 0.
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

        // s = 0, -1, -2, …
        check(p, -1.0, (1.0, 2.0), const_interval!(1.0, 1.0), Dac);
        check(q, -1.0, (1.0, 2.0), const_interval!(0.0, 0.0), Dac);
        check(p, -1.0, (-2.0, -1.0), const_interval!(1.0, 1.0), Dac);
        check(p, -1.0, (-1.0, 1.0), const_interval!(1.0, 1.0), Trv);
        check(q, -1.0, (-1.0, 0.0), const_interval!(0.0, 0.0), Trv);
        assert!(eval(q, (-1.0, -1.0), (0.0, 0.0)).is_empty());

        // s ∈ (-2, -1), where Γ(s) > 0.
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

        // s ∈ (-1, 0), where Γ(s) < 0.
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

        // Inexact s around poles of Γ, where P(s, x) and Q(s, x) tend to 1 and 0.
        for s in [(-1.0000000000000002, -0.9999999999999999), (-1e-17, 1e-17)] {
            for (op, v) in [(p, 1.0), (q, 0.0)] {
                let y = eval(op, s, (1.0, 2.0)).into_iter().exactly_one().unwrap();
                assert!(y.x.contains(v) && (y.x - i(v)).mag() < 1e-15, "{y:?}");
                assert_eq!(y.d, Dac);
            }
        }
    }
}
