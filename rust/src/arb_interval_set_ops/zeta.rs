use crate::{
    arb_interval_set_ops::{
        clamp_increasing, eval_until, eval_until_accurate,
        gamma::{arb_gamma, rgamma_over},
        gamma_inc::{domain_over_kinds, eval_over_kinds, ExpIntegralEParamKind},
        is_accurate, monotone_over, range_by_derivatives, ARB_PREC, MAX_TO_INF, N_INF_TO_MIN,
        N_INF_TO_ONE, ONE, ONE_TO_INF, ZERO,
    },
    interval_set::{Branch, Site, TupperInterval, TupperIntervalSet},
    interval_set_ops::{self, i},
    Ternary,
};
use inari::{const_interval, interval, DecInterval, Decoration, Interval};

impl TupperIntervalSet {
    pub fn polylog(&self, rhs: &Self, site: Option<Site>) -> Self {
        use ExpIntegralEParamKind::*;
        let mut rs = Self::new();
        for n in self {
            let kinds = || ExpIntegralEParamKind::possible_kinds(n.x);
            // Liₙ is real on both sides of x = 1 only if n = 0, -1, -2, …,
            // where the two sides are kept apart.
            let two_sided = kinds().is_some_and(|mut kinds| {
                kinds.any(|(kind, _)| matches!(kind, NonPositiveEven | NegativeOdd))
            });
            let eval = |x: Interval| eval_over_kinds(kinds(), x, polylog_value, polylog_domain);
            for x in rhs {
                let Some(g) = n.g.union(x.g) else {
                    continue;
                };
                let def = domain_over_kinds(kinds(), x.x, polylog_domain);
                if !def.possibly_true() {
                    rs.insert(TupperInterval::new(DecInterval::EMPTY, g));
                    continue;
                }
                let d = if def.certainly_true() {
                    // Assuming the restriction of Liₙ to x is continuous.
                    Decoration::Dac.min(n.d).min(x.d)
                } else {
                    Decoration::Trv
                };
                let [y0, y1] = if two_sided && x.x.inf() < 1.0 && x.x.sup() > 1.0 {
                    [
                        eval(x.x.intersection(N_INF_TO_ONE)),
                        eval(x.x.intersection(ONE_TO_INF)),
                    ]
                } else {
                    [eval(x.x), Interval::EMPTY]
                };
                if y0.is_empty() || y1.is_empty() || !y0.disjoint(y1) {
                    rs.insert(TupperInterval::new(
                        DecInterval::set_dec(y0.convex_hull(y1), d),
                        g,
                    ));
                } else {
                    // The parts on either side of the pole at 1.
                    for (k, y) in [y0, y1].into_iter().enumerate() {
                        let g = match site {
                            Some(site) => g.inserted(site, Branch::new(k as u8)),
                            _ => g,
                        };
                        rs.insert(TupperInterval::new(DecInterval::set_dec(y, d), g));
                    }
                }
            }
        }
        rs.normalize(false);
        rs
    }

    impl_arb_op!(zeta(x), zeta_pieces(x), ne!(x, 1.0));
}

/// Returns whether Liₙ(x) is defined on `x`, where n is of the kind `kind`.
fn polylog_domain(kind: ExpIntegralEParamKind, x: Interval) -> Ternary {
    use ExpIntegralEParamKind::*;
    match kind {
        // Liₙ is a rational function with a pole at 1, since Li₀(x) = x/(1 - x)
        // and x Liₙ'(x) = Liₙ₋₁(x) (DLMF 25.12.10).
        NonPositiveEven | NegativeOdd => ne!(x, 1.0),
        OneOrNonIntegerBelowOne => lt!(x, 1.0),
        // Liₙ(1) = ζ(n).
        AboveOne => le!(x, 1.0),
    }
}

/// Returns an enclosure of Liₙ over `x`, where n is of the kind `kind`, and `x` must lie
/// on one side of 1 if n = 0, -1, -2, ….
fn polylog_value(kind: ExpIntegralEParamKind, n: Interval, x: Interval) -> Interval {
    use ExpIntegralEParamKind::*;
    match kind {
        NonPositiveEven | NegativeOdd => {
            if x.inf() >= 1.0 {
                polylog_above_1(n.inf(), x)
            } else {
                polylog_nonpos(n, x)
            }
        }
        OneOrNonIntegerBelowOne | AboveOne => {
            // For n > -1, Liₙ(x) is decreasing in n on x < 1, as is ζ(n) = Liₙ(1) for n > 1:
            // by x Liₙ₊₁'(x) = Liₙ(x) and DLMF 25.12.11, Liₙ(x) = x E[(1 - x e^(-T))⁻²], where
            // T ~ Gamma(n + 1, 1) grows stochastically with n, and (1 - x e^(-T))⁻² is decreasing
            // in T for 0 < x < 1 and increasing for x < 0. So for those values of n, we only need
            // the endpoints, at which Liₙ is evaluated more precisely.
            let at = |n: f64| {
                if n > 0.0 {
                    polylog_pos(n, x)
                } else {
                    polylog_nonpos(i(n), x)
                }
            };
            let y_above = interval!(n.inf().max(-1.0), n.sup())
                .map_or(Interval::EMPTY, |n| monotone_over(n, false, at));
            let y_below = interval!(n.inf(), n.sup().min(-1.0))
                .map_or(Interval::EMPTY, |n| polylog_nonpos(n, x));
            y_above.convex_hull(y_below)
        }
    }
}

/// Returns an enclosure of Liₙ over x ∩ [-∞, 1], where n > 0.
fn polylog_pos(n: f64, x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    // Liₙ is increasing on (-∞, 1]: Liₙ(x) = x/Γ(n) ∫₀^∞ tⁿ⁻¹/(eᵗ - x) dt (DLMF 25.12.11),
    // where d/dx x/(eᵗ - x) = eᵗ/(eᵗ - x)² > 0.
    let x = x.intersection(N_INF_TO_ONE);
    // The ball is much looser than the endpoints, even when it is narrow.
    let y = monotone_over(x, true, |t| {
        if t == f64::NEG_INFINITY {
            N_INF_TO_MIN
        } else if t == 1.0 && n <= 1.0 {
            // Liₙ(x) → +∞ as x → 1⁻.
            MAX_TO_INF
        } else {
            arb_polylog(n, t)
        }
    });
    // Liₙ(0) = 0.
    clamp_increasing(a, b, y, 0.0, 0.0)
}

/// Returns an enclosure of Liₙ over x ∩ [-∞, 1) for all n ∈ `n` ⊆ [-∞, 0].
fn polylog_nonpos(n: Interval, x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    // For n ≤ 0, Liₙ is increasing on [-2ⁿ⁻², 1) and tends to +∞ as x → 1⁻. By DLMF 25.12.10,
    // on [0, 1), all coefficients of the power series are positive, and on [-2ⁿ⁻², 0], the terms of
    // Liₙ'(x) = Σ k¹⁻ⁿ xᵏ⁻¹ alternate in sign and decrease at least by half each, so Liₙ'(x) ≥ 1/2.
    // Liₙ is not monotone on (-∞, -2ⁿ⁻²) in general, e.g., Li₋₁(x) = x/(1 - x)² has a minimum at -1.
    // On [-2ⁿ⁻², 1), Liₙ is also decreasing in n, as -∂Liₙ(x)/∂n = Σₖ₌₂ log(k) k⁻ⁿ xᵏ > 0
    // for x ≠ 0: its terms are positive for x > 0, and for x < 0, alternate in sign and decrease
    // by more than half each, starting from a positive one.
    let c = -(n.inf() - 2.0).exp2();
    let y_neg = interval!(a, b.min(c)).map_or(Interval::EMPTY, |x| polylog_neg(n, x));
    let y_inc = if a < 1.0 {
        interval!(a.max(c), b.min(1.0)).map_or(Interval::EMPTY, |x| {
            monotone_over(x, true, |t| {
                monotone_over(n, false, |n| {
                    if t == 1.0 {
                        MAX_TO_INF
                    } else {
                        arb_polylog(n, t)
                    }
                })
            })
        })
    } else {
        Interval::EMPTY
    };
    y_neg.convex_hull(y_inc)
}

/// Returns an enclosure of Liₙ over `x` ⊆ [-∞, -2ⁿ⁻²] for all n ∈ `n` ⊆ [-∞, 0].
fn polylog_neg(n: Interval, x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    let integer = n.is_singleton() && n.inf() % 1.0 == 0.0;
    if integer && a < -1.0 && a != b {
        // The derivatives give no enclosure over an unbounded interval, and Arb's enclosure over
        // a wide interval far from 0 is loose. So we map [-∞, -1] onto [-1, 0]. A point is left to
        // `arb_polylog_prec`, which inverts it more precisely.
        let y = polylog_nonpos(n, ONE / interval!(a, b.min(-1.0)).unwrap());
        let y_rest = interval!(-1.0, b).map_or(Interval::EMPTY, |x| polylog_neg(n, x));
        return polylog_inverted(n.inf(), y).convex_hull(y_rest);
    }
    // Liₙ'(x) = Liₙ₋₁(x)/x and Liₙ''(x) = (Liₙ₋₂(x) - Liₙ₋₁(x))/x² (DLMF 25.12.10).
    let y = range_by_derivatives(x, |x, k| {
        let y = arb_polylog_over(n, x);
        let y1 = if k >= 2 {
            arb_polylog_over(n - ONE, x)
        } else {
            Interval::ENTIRE
        };
        let y2 = if k >= 3 {
            arb_polylog_over(n - const_interval!(2.0, 2.0), x)
        } else {
            Interval::ENTIRE
        };
        [y, y1 / x, (y2 - y1) / x.sqr()]
    })
    .unwrap_or_else(|| arb_polylog_over(n, x));
    if !integer && n.sup() < 0.0 && b < -1.0 {
        // The asymptotic form tightens the enclosure far from 0,
        // and gives the only finite one over an unbounded interval.
        y.intersection(polylog_asymptotic(n, x))
    } else {
        y
    }
}

/// Returns an enclosure of Liₙ over `x` ⊆ [-∞, -1) for all n ∈ `n` ⊆ (-∞, 0),
/// by its asymptotic form as x → -∞.
fn polylog_asymptotic(n: Interval, x: Interval) -> Interval {
    // Let s < 0 and x = -eᴸ with L > 0. As Liₛ(x) and Liₛ(1/x) are real, eliminating Liₛ(1/x)
    // from DLMF 25.12.13 and its complex conjugate, and then using 25.11.25, gives
    //
    //   Liₛ(x) = Re[e^(π i (1 - s)/2) ∫₀^∞ u⁻ˢ e^(i L u)/sinh(π u) du]
    //
    // for s ∉ ℤ, and for all s by continuity.
    // Rotating the path to arg u = π/4, which passes over no poles, as they are on the imaginary
    // axis, and then replacing 1/sinh(π u) with 1/(π u) gives -Lˢ/Γ(1 + s). On the ray,
    // |u/sinh(π u) - 1/π| ≤ π|u|²/6, which bounds the difference by π/6 Γ(2 - s) (√2/L)^(2 - s).
    // For the inequality, let w = π u. Then w/sinh(w) = ∏ₖ (1 + w²/(k π)²)⁻¹ (DLMF 4.36.1),
    // where w² is imaginary, so each factor is in the unit disk and within |w|²/(k π)² of 1.
    let s = n;
    let l = (-x).ln();
    let e = (Interval::FRAC_PI_6
        * arb_gamma(const_interval!(2.0, 2.0) - s)
        * (Interval::SQRT_2 / i(l.inf())).pow(const_interval!(2.0, 2.0) - s))
    .sup();
    -l.pow(s) * rgamma_over(ONE + s) + interval!(-e, e).unwrap_or(Interval::ENTIRE)
}

/// Returns an enclosure of Liₙ(x) given an enclosure `y` of Liₙ(1/x), where n = 0, -1, -2, ….
fn polylog_inverted(n: f64, y: Interval) -> Interval {
    // Liₙ(x) = (-1)^(n + 1) Liₙ(1/x) for n ≤ -1 and Li₀(x) = -1 - Li₀(1/x) (DLMF 25.12.13),
    // which also hold for x > 1, as both sides are rational.
    if n == 0.0 {
        -ONE - y
    } else if n % 2.0 == 0.0 {
        -y
    } else {
        y
    }
}

/// Returns an enclosure of Liₙ over `x` ⊆ [1, +∞], excluding 1, where n = 0, -1, -2, ….
fn polylog_above_1(n: f64, x: Interval) -> Interval {
    // By the identities in `polylog_inverted`, for x > 1, Liₙ₋₁ has the sign of (-1)^n, and Liₙ
    // is increasing for even n and decreasing for odd n, since Liₙ'(x) = Liₙ₋₁(x)/x. It tends to
    // -∞ and +∞, respectively, as x → 1⁺, and to -1 for n = 0 and 0 otherwise as x → +∞.
    let even = n % 2.0 == 0.0;
    monotone_over(x, even, |t| {
        if t == 1.0 {
            if even {
                N_INF_TO_MIN
            } else {
                MAX_TO_INF
            }
        } else if t == f64::INFINITY {
            if n == 0.0 {
                const_interval!(-1.0, -1.0)
            } else {
                ZERO
            }
        } else {
            arb_polylog(n, t)
        }
    })
}

/// Returns an enclosure of Liₙ over `x` for all n ∈ `n`, where `x` must be in the domain.
fn arb_polylog_over(n: Interval, x: Interval) -> Interval {
    if n.is_singleton() && x.is_singleton() {
        arb_polylog(n.inf(), x.inf())
    } else {
        arb_polylog_prec(n, x, ARB_PREC)
    }
}

/// Returns an enclosure of Liₙ(`x`), where `x` must be finite and in the domain of Liₙ.
fn arb_polylog(n: f64, x: f64) -> Interval {
    if x == 1.0 {
        // Liₙ(1) = ζ(n), at which Arb's polylog gives NaN.
        return arb_zeta_point(n);
    }
    let bounds = if n > 0.0 && x < 1.0 {
        polylog_bounds(n, x)
    } else {
        Interval::ENTIRE
    };
    if is_accurate(bounds) {
        // Arb takes long for large n, e.g., about 0.1 s for Li₁₀₀₀(1/2), and still loses all precision.
        return bounds;
    }
    // Arb can lose precision, so we retry with higher precision. For n > 0 and |x| ≥ 1/2, where
    // it sums two Hurwitz zeta functions, it loses up to about 6n bits: e.g., it gives only 10 bits
    // of Li₁₀(1/2) at 64-bit precision. So we start at a precision of at least 6n + 47 bits there,
    // which skips the attempts that mostly fail, but not above 512 bits, where we stop, as Arb takes
    // long beyond: e.g., Li₁₀₀₀(-10³⁰⁰) takes 4096 bits and about 0.16 s.
    let (prec, max_prec) = if n > 0.0 && x.abs() >= 0.5 {
        let max_prec = 8 * ARB_PREC;
        let mut prec = ARB_PREC;
        while (prec as f64) < 6.0 * n + 47.0 && prec < max_prec {
            prec *= 2;
        }
        (prec, max_prec)
    } else {
        (ARB_PREC, 4 * ARB_PREC)
    };
    eval_until_accurate(prec, max_prec, |prec| arb_polylog_prec(i(n), i(x), prec))
        // The bounds can be much tighter, e.g., for Li₁₀₀₀(-10³⁰⁰).
        .intersection(bounds)
}

/// Returns an enclosure of Liₙ over `x` for all n ∈ `n` computed by Arb at precision `prec`,
/// where `x` must be in the domain and exclude 1.
fn arb_polylog_prec(n: Interval, x: Interval, prec: graphest_flint_sys::slong) -> Interval {
    use crate::arb::{Acb, Arb};
    use graphest_flint_sys::{arb_inv, arb_polylog};
    // For |x| < 1/2, Arb sums the power series Σ k⁻ⁿ xᵏ (DLMF 25.12.10), and otherwise,
    // two Hurwitz zeta functions. For n ≤ 0 and x < 0, the terms of the series alternate in sign,
    // and for |x| > 2ⁿ, they grow before they decay. Then Arb loses precision to their cancellation,
    // and even more over a ball, whose radius it propagates through the terms of the derivative:
    // e.g., it gives [-3.8e7, 3.8e7] for Li₋₁₀([-0.49, -0.47]), which is within [-11.9, -9.4].
    // So for x reaching below -2ⁿ⁻², beyond which the terms of the derivative do not necessarily
    // halve (see `polylog_nonpos`), we use the other algorithm. It needs x ≠ 0 and loses
    // precision as x → 0⁻. It also loses absolute precision as |x| grows: e.g., at 64-bit precision,
    // it gives [-3.1e-22, 3.1e-22] for Li₋₁(1e100) ≈ 1e-100. So for n = 0, -1, -2, … and |x| > 1,
    // we compute Liₙ(1/x) instead (see `polylog_inverted`).
    let invert = n.is_singleton() && n.inf() <= 0.0 && n.inf() % 1.0 == 0.0 && x.mig() > 1.0;
    let mut z = Arb::from_interval(x);
    let x = if invert {
        unsafe {
            arb_inv(z.as_mut_ptr(), z.as_ptr(), prec);
        }
        z.to_interval()
    } else {
        x
    };
    let s = Arb::from_interval(n);
    let y = if n.sup() <= 0.0 && x.inf() < -(n.inf() - 2.0).exp2() && x.sup() < 0.0 {
        let s = Acb::from(s);
        let z = Acb::from(z);
        let mut y = Acb::new();
        unsafe {
            _acb_poly_polylog_cpx_zeta(y.as_mut_ptr(), s.as_ptr(), z.as_ptr(), 1, prec);
        }
        y.real().to_interval()
    } else {
        unsafe {
            arb_polylog(z.as_mut_ptr(), s.as_ptr(), z.as_ptr(), prec);
        }
        z.to_interval()
    };
    if invert {
        polylog_inverted(n.inf(), y)
    } else {
        y
    }
}

extern "C" {
    // Declared in acb_poly.h, which the bindings do not cover.
    fn _acb_poly_polylog_cpx_zeta(
        w: graphest_flint_sys::acb_ptr,
        s: graphest_flint_sys::acb_srcptr,
        z: graphest_flint_sys::acb_srcptr,
        len: graphest_flint_sys::slong,
        prec: graphest_flint_sys::slong,
    );
}

/// Returns an enclosure of Liₙ(`x`), where n > 0 and `x` < 1, which is tight for large n.
fn polylog_bounds(n: f64, x: f64) -> Interval {
    // Liₙ(x) = x E[1/(1 - x e^(-T))], where T ~ Gamma(n, 1) and E[e^(-T)] = 2^(-n) (DLMF 25.12.11).
    // For x < 0, 1 - |x| e^(-T) ≤ 1/(1 + |x| e^(-T)) ≤ 1, so x ≤ Liₙ(x) ≤ x (1 - |x| 2^(-n)).
    // For 0 ≤ x < 1, 1 + x e^(-T) ≤ 1/(1 - x e^(-T)) ≤ 1 + x e^(-T)/(1 - x),
    // so x (1 + x 2^(-n)) ≤ Liₙ(x) ≤ x (1 + x 2^(-n)/(1 - x)).
    let x = i(x);
    let e = (-i(n)).exp2();
    if x.sup() < 0.0 {
        interval!(x.inf(), (x * (ONE + x * e)).sup().min(0.0)).unwrap()
    } else {
        let t = x * e;
        interval!((x * (ONE + t)).inf(), (x * (ONE + t / (ONE - x))).sup()).unwrap()
    }
}

/// Returns an enclosure of ζ(`s`), where `s` ≠ 1 must be finite.
fn arb_zeta_point(s: f64) -> Interval {
    use crate::arb::Arb;
    if s < 0.0 && s % 2.0 == 0.0 {
        // ζ(-2n) = 0. Arb fails to evaluate ζ(s) for some of them, such as s = -10^300.
        ZERO
    } else {
        // Arb loses precision near s = 0⁻, e.g., it gives no significant bits of ζ(-10^-30)
        // at 64-bit precision. So we retry with higher precision.
        let s = Arb::from_interval(i(s));
        let mut y = Arb::new();
        eval_until_accurate(ARB_PREC, 32 * ARB_PREC, |prec| {
            unsafe {
                graphest_flint_sys::arb_zeta(y.as_mut_ptr(), s.as_ptr(), prec);
            }
            y.to_interval()
        })
    }
}

/// Returns enclosures of ζ(x ∩ (-∞, 1)) and ζ(x ∩ (1, +∞)), or their convex hull
/// and the empty interval if they overlap.
fn zeta_pieces(x: Interval) -> [Interval; 2] {
    // The largest local maximum point of ζ(s) for s < 1, rounded up.
    // ζ(s) is decreasing on [ARGMAX_RU, 1).
    const ARGMAX_RU: f64 = -2.7172628292045737;
    let a = x.inf();
    let b = x.sup();
    let y0 = if a >= 1.0 {
        Interval::EMPTY
    } else if a == b {
        arb_zeta_point(a)
    } else if b <= ARGMAX_RU {
        interval_set_ops::riemann_zeta(x)
    } else {
        let decreasing_part = interval!(a.max(ARGMAX_RU), b.min(1.0)).unwrap();
        let y = monotone_over(decreasing_part, false, |s| {
            if s == 1.0 {
                // ζ(s) → -∞ as s → 1⁻.
                N_INF_TO_MIN
            } else {
                arb_zeta_point(s)
            }
        });
        if a < ARGMAX_RU {
            y.convex_hull(interval_set_ops::riemann_zeta(
                interval!(a, ARGMAX_RU).unwrap(),
            ))
        } else {
            y
        }
    };
    // ζ(s) > 1 and ζ'(s) = -∑_{n≥2} n^{-s} log(n) < 0 for s > 1.
    let y1 = if b <= 1.0 {
        Interval::EMPTY
    } else {
        monotone_over(x.intersection(ONE_TO_INF), false, |s| {
            if s == 1.0 {
                // ζ(s) → +∞ as s → 1⁺.
                MAX_TO_INF
            } else if s == f64::INFINITY {
                ONE
            } else {
                arb_zeta_point(s)
            }
        })
        .intersection(ONE_TO_INF)
    };
    if y0.disjoint(y1) {
        [y0, y1]
    } else {
        [y0.convex_hull(y1), Interval::EMPTY]
    }
}

/// Returns an enclosure of u + i v = ζ(x + i y, a + i b) as (u, v).
pub(crate) fn complex_hurwitz_zeta_at(x: f64, y: f64, a: f64, b: f64) -> (Interval, Interval) {
    use crate::arb::Acb;
    let [s, a] = [(x, y), (a, b)].map(|(x, y)| Acb::from_f64s(x, y));
    let mut z = Acb::new();
    // Arb loses precision if Re(s) is negative. So we retry with higher precision.
    eval_until(
        ARB_PREC,
        4 * ARB_PREC,
        |prec| {
            unsafe {
                graphest_flint_sys::acb_hurwitz_zeta(z.as_mut_ptr(), s.as_ptr(), a.as_ptr(), prec);
            }
            (z.real().to_interval(), z.imag().to_interval())
        },
        |&(re, im)| is_accurate(re) && is_accurate(im),
    )
}

acb_fn_parts!(pub(crate) complex_zeta, acb_zeta);

/// Returns an enclosure of u + i v = ζ'(x + i y) as (u, v).
pub(crate) fn complex_zeta_derivative(x: Interval, y: Interval) -> (Interval, Interval) {
    use crate::arb::{Acb, Arb};
    let s = Acb::from_parts(Arb::from_interval(x), Arb::from_interval(y));
    let mut z = [Acb::new(), Acb::new()];
    unsafe {
        // `Acb` is a transparent wrapper of `acb_struct`.
        graphest_flint_sys::acb_dirichlet_zeta_jet(
            z.as_mut_ptr().cast::<graphest_flint_sys::acb_struct>(),
            s.as_ptr(),
            0,
            2,
            ARB_PREC,
        );
    }
    (z[1].real().to_interval(), z[1].imag().to_interval())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arb_interval_set_ops::tests::assert_tight, interval_set::BranchMap};
    use inari::*;
    use itertools::Itertools;

    #[test]
    fn polylog() {
        use Decoration::{Dac, Trv};
        const INF: f64 = f64::INFINITY;
        fn f(n: Interval, a: f64, b: f64) -> TupperIntervalSet {
            let n = TupperIntervalSet::from(DecInterval::new(n));
            let x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            n.polylog(&x, None)
        }

        // `inner` is the exact range rounded outward to f64.
        let check_order =
            |n: Interval, a: f64, b: f64, inner: Interval, outer: Interval, d: Decoration| {
                let y = f(n, a, b).into_iter().exactly_one().unwrap();
                assert!(inner.subset(y.x) && y.x.subset(outer), "{y:?}");
                assert_eq!(y.d, d);
            };
        let check = |n: f64, a: f64, b: f64, inner: Interval, outer: Interval, d: Decoration| {
            check_order(i(n), a, b, inner, outer, d)
        };

        // Arb loses all precision at 64-bit precision.
        check(
            50.0,
            0.9,
            0.9,
            const_interval!(0.9000000000000007, 0.9000000000000008),
            const_interval!(0.9000000000000006, 0.9000000000000009),
            Dac,
        );

        // Monotonicity.
        check(
            0.5,
            -10.0,
            0.5,
            const_interval!(-1.5882851378891345, 0.8061267230428523),
            const_interval!(-1.58828513789, 0.80612672305),
            Dac,
        );
        check(
            3.0,
            -100.0,
            0.0,
            const_interval!(-23.862617597794987, 0.0),
            const_interval!(-23.8626175978, 0.0),
            Dac,
        );
        check(
            2.5,
            -0.5,
            0.0,
            const_interval!(-0.46229778219006346, 0.0),
            const_interval!(-0.4622977822, 0.0),
            Dac,
        );
        check(
            -0.5,
            0.0,
            0.5,
            const_interval!(0.0, 1.3472537527357509),
            const_interval!(0.0, 1.34725375274),
            Dac,
        );

        // Liₙ for n = 0, -1, -2, … is also defined for x > 1.
        check(
            -2.0,
            2.0,
            2.0,
            const_interval!(-6.0, -6.0),
            const_interval!(-6.00000000001, -5.99999999999),
            Dac,
        );
        check(
            -2.0,
            1.5,
            INF,
            const_interval!(-30.0, 0.0),
            const_interval!(-30.0000000001, 0.0),
            Dac,
        );
        check(
            -1.0,
            0.0,
            2.0,
            const_interval!(0.0, INF),
            const_interval!(0.0, INF),
            Trv,
        );
        // Li₀(x) = x/(1 - x) changes its sign across the pole at 1. The parts on either side
        // are told apart by the branches of the site.
        let site = Site::new(0);
        let ys = TupperIntervalSet::from(const_dec_interval!(0.0, 0.0)).polylog(
            &TupperIntervalSet::from(const_dec_interval!(0.0, 2.0)),
            Some(site),
        );
        assert_eq!(ys.len(), 2);
        assert_eq!(ys.decoration(), Trv);
        let ys = ys.iter().sorted_by(|x, y| x.x.inf().total_cmp(&y.x.inf()));
        for (y, (inner, k)) in ys.zip([
            (const_interval!(-INF, -2.0), 1),
            (const_interval!(0.0, INF), 0),
        ]) {
            assert_tight(y.x, inner.inf(), inner.sup());
            assert_eq!(y.g, BranchMap::new().inserted(site, Branch::new(k)));
        }

        // Real constant orders, which can be inexact.
        let third = interval!(1.0 / 3.0, (1.0f64 / 3.0).next_up()).unwrap();
        check_order(
            third,
            0.9,
            0.9,
            const_interval!(5.11313172645538, 5.113131726455381),
            const_interval!(5.1131317264, 5.1131317265),
            Dac,
        );
        check_order(
            -third,
            -0.6,
            -0.5,
            const_interval!(-0.3332942203862674, -0.3009403220127136),
            const_interval!(-0.33329422039, -0.30094032201),
            Dac,
        );
        // The values of the order above -1 are evaluated at the endpoints. The enclosure of
        // an inexact zero contains values at which Arb's algorithms reach a pole.
        check_order(
            const_interval!(-1e-16, 1e-16),
            -1.0,
            -0.5,
            const_interval!(-0.5, -0.33333333333333337),
            const_interval!(-0.50000001, -0.33333333),
            Dac,
        );
        // Liₙ(1) is defined only for the values of the order above 1.
        check_order(
            interval!(1.0f64.next_down(), 1.0f64.next_up()).unwrap(),
            1.0,
            1.0,
            const_interval!(4.6e15, INF),
            const_interval!(4.5e15, INF),
            Trv,
        );
        // The asymptotic form, where 1 + n contains a pole of Γ.
        check_order(
            interval!((-2.0f64).next_down(), (-2.0f64).next_up()).unwrap(),
            -INF,
            -1e6,
            const_interval!(0.0, 9.99996000009e-7),
            const_interval!(-0.01, 0.01),
            Dac,
        );
        // Liₙ(x) for x > 1 is defined only for n = -1 among the values of the order.
        check_order(
            interval!((-1.0f64).next_down(), (-1.0f64).next_up()).unwrap(),
            2.0,
            3.0,
            const_interval!(0.75, 2.0),
            const_interval!(0.74999999999, 2.00000000001),
            Trv,
        );

        // Unbounded.
        check(
            -1.0,
            -INF,
            -1e6,
            const_interval!(-9.99998000003e-7, 0.0),
            const_interval!(-9.9999800001e-7, 0.0),
            Dac,
        );
        check(
            -2.0,
            -INF,
            -1e6,
            const_interval!(0.0, 9.99996000009e-7),
            const_interval!(0.0, 9.9999600001e-7),
            Dac,
        );
        // By the asymptotic form.
        check(
            -0.5,
            -INF,
            -1e6,
            const_interval!(-0.15283249630454593, 0.0),
            const_interval!(-0.16, 0.01),
            Dac,
        );

        // Liₙ(1) = ζ(n) for n > 1.
        check(
            2.0,
            -1.0,
            1.0,
            const_interval!(-0.8224670334241133, 1.6449340668482266),
            const_interval!(-0.82246703343, 1.64493406685),
            Dac,
        );
        check(
            3.0,
            f64::NEG_INFINITY,
            1.0,
            const_interval!(f64::NEG_INFINITY, 1.2020569031595945),
            const_interval!(f64::NEG_INFINITY, 1.20205690316),
            Dac,
        );
        check(
            3.0,
            1.0,
            1.0,
            const_interval!(1.2020569031595942, 1.2020569031595945),
            const_interval!(1.20205690315, 1.20205690316),
            Dac,
        );

        // Partially defined.
        check(
            2.0,
            0.5,
            2.0,
            const_interval!(0.5822405264650125, 1.6449340668482266),
            const_interval!(0.58224052646, 1.64493406685),
            Trv,
        );
        check(
            0.5,
            0.5,
            2.0,
            const_interval!(0.8061267230428522, INF),
            const_interval!(0.80612672304, INF),
            Trv,
        );
        check(
            -0.5,
            0.5,
            2.0,
            const_interval!(1.3472537527357507, INF),
            const_interval!(1.34725375273, INF),
            Trv,
        );
        check(
            1.0,
            0.0,
            1.0,
            const_interval!(0.0, INF),
            const_interval!(0.0, INF),
            Trv,
        );

        // Undefined.
        for (n, a, b) in [
            (0.5, 1.0, 1.0),
            (1.0, 1.0, INF),
            (2.0, 1.5, 2.0),
            (0.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
            (-0.5, 2.0, 3.0),
        ] {
            assert!(f(i(n), a, b).is_empty());
        }

        // Precision loss in Arb.
        check(
            3.0,
            0.5,
            0.5,
            const_interval!(0.5372131936080401, 0.5372131936080402),
            const_interval!(0.5372131936080397, 0.5372131936080407),
            Dac,
        );
        check(
            5.0,
            0.5,
            0.5,
            const_interval!(0.5084005792422687, 0.5084005792422688),
            const_interval!(0.5084005792422682, 0.5084005792422692),
            Dac,
        );
        check(
            10.0,
            -1.0,
            -1.0,
            const_interval!(-0.9990395075982716, -0.9990395075982715),
            const_interval!(-0.999039507599, -0.999039507598),
            Dac,
        );
        check(
            10.0,
            0.5,
            0.5,
            const_interval!(0.5002463206060067, 0.5002463206060068),
            const_interval!(0.500246320606, 0.500246320607),
            Dac,
        );
        check(
            -10.0,
            -0.49,
            -0.47,
            const_interval!(-11.844386788967057, -9.424132906751433),
            const_interval!(-11.844386789, -9.4241329067),
            Dac,
        );
        check(
            -10.5,
            -0.3,
            -0.29,
            const_interval!(5.769366309693178, 7.557812431447825),
            const_interval!(5.7693663096, 7.5578124315),
            Dac,
        );
        check(
            -200.0,
            -0.3,
            -0.3,
            const_interval!(-1.8790481295585563e269, -1.879048129558556e269),
            const_interval!(-1.87904812956e269, -1.87904812955e269),
            Dac,
        );
    }

    #[test]
    fn polylog_large_order() {
        let p = |x: f64| TupperIntervalSet::from(dec_interval!(x, x).unwrap());
        let single = |y: TupperIntervalSet| y.into_iter().exactly_one().unwrap().x;

        // x ≤ Liₙ(x) ≤ x (1 + x 2^(-n)/(1 - x)) for 0 ≤ x < 1, and x ≤ Liₙ(x) ≤ x (1 - |x| 2^(-n)) for x < 0.
        let y = single(p(1000.0).polylog(&p(0.5), None));
        assert!(y.subset(const_interval!(0.5, 0.5000000000000001)), "{y:?}");
        let y = single(p(100.0).polylog(&p(-1e10), None));
        assert!(
            y.subset(const_interval!(-1e10, -9999999999.999998)),
            "{y:?}"
        );
        let y = single(p(1e15).polylog(&p(-1e170), None));
        assert!(
            y.subset(interval!(-1e170, (-1e170f64).next_up()).unwrap()),
            "{y:?}"
        );
    }

    #[test]
    fn zeta_real() {
        fn zeta(a: f64, b: f64) -> Vec<(Interval, Decoration)> {
            TupperIntervalSet::from(dec_interval!(a, b).unwrap())
                .zeta()
                .iter()
                .map(|y| (y.x, y.d))
                .collect()
        }

        // `y` contains `inner` (true values) and is contained in `outer`.
        fn check(y: (Interval, Decoration), inner: [f64; 2], outer: [f64; 2], d: Decoration) {
            let inner = interval!(inner[0], inner[1]).unwrap();
            let outer = interval!(outer[0], outer[1]).unwrap();
            assert!(inner.subset(y.0) && y.0.subset(outer), "{:?}", y);
            assert_eq!(y.1, d);
        }

        use Decoration::*;
        let inf = f64::INFINITY;
        // ζ(0.5) = -1.46035450880958681288…, ζ(0.9) = -9.43011401940225237229…,
        // ζ(2) = 1.64493406684822643647…, ζ(-2.7) = 0.00915624899608116860…,
        // max_{s ∈ [-3, 1)} ζ(s) = 0.00915989011990346184…
        assert!(zeta(1.0, 1.0).is_empty());

        let ys = zeta(1.0, 2.0);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [1.6449340668482264, inf],
            [1.64493406684822, inf],
            Trv,
        );

        let ys = zeta(1.0, inf);
        assert_eq!(ys.len(), 1);
        check(ys[0], [1.0, inf], [1.0, inf], Trv);

        let ys = zeta(0.5, 1.0);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [-inf, -1.4603545088095868],
            [-inf, -1.46035450880958],
            Trv,
        );

        let ys = zeta(0.5, 2.0);
        assert_eq!(ys.len(), 2);
        check(
            ys[0],
            [-inf, -1.4603545088095868],
            [-inf, -1.46035450880958],
            Trv,
        );
        check(
            ys[1],
            [1.6449340668482264, inf],
            [1.64493406684822, inf],
            Trv,
        );

        let ys = zeta(-2.7, 0.9);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [-9.430114019402252, 0.00915624899608117],
            [-9.43011401940226, 0.0091562489960812],
            Dac,
        );

        let ys = zeta(-2.0, 0.0);
        assert_eq!(ys.len(), 1);
        check(ys[0], [-0.5, 0.0], [-0.5000000000001, 1e-15], Dac);

        let ys = zeta(-3.0, 0.5);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [-1.4603545088095868, 0.009159890119903463],
            [-1.46035450880959, 0.015],
            Dac,
        );

        let ys = zeta(60.0, 70.0);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [1.0, 1.0000000000000002],
            [1.0, 1.0000000000000002],
            Dac,
        );

        let ys = zeta(1.5, 2.0);
        assert_eq!(ys.len(), 1);
        check(
            ys[0],
            [1.6449340668482264, 2.612375348685488],
            [1.64493406684822, 2.61237534868549],
            Dac,
        );

        let ys = zeta(-1e300, -1e300);
        assert_eq!(ys.len(), 1);
        check(ys[0], [0.0, 0.0], [0.0, 0.0], Dac);

        let ys = zeta(-inf, 0.5);
        assert_eq!(ys.len(), 1);
        check(ys[0], [-inf, inf], [-inf, inf], Dac);
    }

    #[test]
    fn zeta_around_critical_point() {
        // ζ has a local minimum ζ(-4.9367621085949…) = -0.0039864416636707…, around which the width
        // of the range is proportional to the square of that of the interval.
        let y = TupperIntervalSet::from(dec_interval!(-4.9378, -4.9358).unwrap()).zeta();
        let y = y.into_iter().exactly_one().unwrap().x;
        let inner = const_interval!(-0.003986441663670751, -0.003986436729297425);
        assert!(inner.subset(y) && y.wid() <= 4.0 * inner.wid(), "{y:?}");
    }
}
