use super::*;

// Arb fails to enclose Iₙ(x) for |x| ≥ 2^900 ≈ 8.5 × 10^270. Where Iₙ is monotone,
// we evaluate it at ±`BESSEL_I_MAX_ARB_X` instead; |Iₙ(10^20)| > `f64::MAX` unless n is huge.
const BESSEL_I_MAX_ARB_X: f64 = 1e20;

const M_1_1_RU: f64 = 0.8966258919852895; // M₁(1) = √[J₁(1)^2 + Y₁(1)^2], rounded up.

impl TupperIntervalSet {
    impl_arb_op!(
        bessel_i(n, x),
        {
            if n.inf() % 2.0 == 0.0 {
                // n ∈ 2ℤ
                let x = x.abs();
                let a = x.inf();
                let b = x.sup();
                // Iₙ(x) ≥ 0 for n ∈ 2ℤ.
                let inf = arb_bessel_i_rd(n, i(a.min(BESSEL_I_MAX_ARB_X))).max(0.0);
                let sup = if b == f64::INFINITY {
                    b
                } else {
                    arb_bessel_i_ru(n, i(b))
                };
                interval!(inf, sup).unwrap()
            } else if n.inf() % 1.0 == 0.0 {
                // n ∈ 2ℤ + 1
                let a = x.inf();
                let b = x.sup();
                let inf = if a == f64::NEG_INFINITY {
                    a
                } else {
                    arb_bessel_i_rd(n, i(a.min(BESSEL_I_MAX_ARB_X)))
                };
                let sup = if b == f64::INFINITY {
                    b
                } else {
                    arb_bessel_i_ru(n, i(b.max(-BESSEL_I_MAX_ARB_X)))
                };
                interval!(inf, sup).unwrap()
            } else if n.inf() > 0.0 {
                // n ∈ (0, +∞) ∖ ℤ
                let x = x.intersection(ZERO_TO_INF);
                if x.is_empty() {
                    Interval::EMPTY
                } else if x == ZERO {
                    // Iₙ(0) = 0 for n > 0.
                    ZERO
                } else {
                    let a = x.inf();
                    let b = x.sup();
                    let inf = if a == 0.0 {
                        0.0
                    } else {
                        // Iₙ(x) ≥ 0 for n > 0 and x > 0.
                        arb_bessel_i_rd(n, i(a.min(BESSEL_I_MAX_ARB_X))).max(0.0)
                    };
                    let sup = if b == f64::INFINITY {
                        b
                    } else {
                        arb_bessel_i_ru(n, i(b))
                    };
                    interval!(inf, sup).unwrap()
                }
            } else if n.inf() % 2.0 > -1.0 {
                // n ∈ (-1, 0) ∪ (-3, -2) ∪ …
                let y0 = {
                    let x = x.intersection(const_interval!(0.0, 0.5));
                    if x.is_empty() || x == ZERO {
                        Interval::EMPTY
                    } else {
                        let a = x.inf();
                        let b = x.sup();
                        let inf = arb_bessel_i_rd(n, i(b));
                        let sup = if a == 0.0 {
                            f64::INFINITY
                        } else {
                            arb_bessel_i_ru(n, i(a))
                        };
                        interval!(inf, sup).unwrap()
                    }
                };
                let y1 = {
                    let x = x.intersection(const_interval!(0.5, f64::INFINITY));
                    if x.is_empty() {
                        Interval::EMPTY
                    } else {
                        let y = arb_bessel_i(n, x);
                        // Arb's enclosure gets loose on wide intervals.
                        if y.wid() <= y.mig() {
                            y
                        } else {
                            let a = x.inf();
                            let b = x.sup();
                            let nu = -n;
                            // Iₙ = I₋ₙ + (2/π) K₋ₙ, where I₋ₙ is increasing and K₋ₙ is decreasing.
                            let i_a = arb_bessel_i_rd(nu, i(a.min(BESSEL_I_MAX_ARB_X)));
                            let k_b = if b == f64::INFINITY {
                                0.0
                            } else {
                                arb_bessel_k_rd(nu, i(b))
                            };
                            let inf = (interval!(i_a, f64::INFINITY).unwrap()
                                + Interval::FRAC_2_PI * interval!(k_b, f64::INFINITY).unwrap())
                            .inf()
                            .max(0.0);
                            // Iₙ is convex on (0, +∞), since Iₙ' = (Iₙ₋₁ + Iₙ₊₁)/2 is increasing.
                            let sup = if b == f64::INFINITY {
                                b
                            } else {
                                arb_bessel_i_ru(n, i(a)).max(arb_bessel_i_ru(n, i(b)))
                            };
                            interval!(inf, sup).unwrap().intersection(y)
                        }
                    }
                };
                y0.convex_hull(y1)
            } else {
                // n ∈ (-2, -1) ∪ (-4, -3) ∪ …
                let x = x.intersection(ZERO_TO_INF);
                if x.is_empty() || x == ZERO {
                    Interval::EMPTY
                } else {
                    let a = x.inf();
                    let b = x.sup();
                    let inf = if a == 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        arb_bessel_i_rd(n, i(a.min(BESSEL_I_MAX_ARB_X)))
                    };
                    let sup = if b == f64::INFINITY {
                        b
                    } else {
                        arb_bessel_i_ru(n, i(b))
                    };
                    interval!(inf, sup).unwrap()
                }
            }
        },
        {
            assert!(
                n.is_singleton() && n.inf() % 0.5 == 0.0,
                "`n` must be an integer or a half-integer in `I(n, x)`"
            );
            if n.inf() % 1.0 == 0.0 {
                Ternary::True
            } else if n.inf() > 0.0 {
                ge!(x, 0.0)
            } else {
                gt!(x, 0.0)
            }
        }
    );

    impl_arb_op!(
        bessel_j(n, x),
        if n.inf() % 1.0 != 0.0 {
            // n ∈ ℤ + 1/2
            let x = x.intersection(ZERO_TO_INF);
            if x == ZERO {
                // Jₙ(0) = 0 for n > 0. For n < 0, 0 is outside the domain.
                ZERO
            } else {
                bessel_j_nonneg(n, x)
            }
        } else if n.inf() % 2.0 == 0.0 {
            // n ∈ 2ℤ: Jₙ(-x) = Jₙ(x).
            bessel_j_nonneg(n, x.abs())
        } else {
            // n ∈ 2ℤ + 1: Jₙ(-x) = -Jₙ(x).
            let x_neg = (-x).intersection(ZERO_TO_INF);
            let x_pos = x.intersection(ZERO_TO_INF);
            let y_neg = if x_neg.is_empty() || x_neg == ZERO {
                Interval::EMPTY
            } else {
                -bessel_j_nonneg(n, x_neg)
            };
            let y_pos = if x_pos.is_empty() || (x_pos == ZERO && !y_neg.is_empty()) {
                Interval::EMPTY
            } else {
                bessel_j_nonneg(n, x_pos)
            };
            y_neg.convex_hull(y_pos)
        },
        {
            assert!(
                n.is_singleton() && n.inf() % 0.5 == 0.0,
                "`n` must be an integer or a half-integer in `J(n, x)`"
            );
            if n.inf() % 1.0 == 0.0 {
                Ternary::True
            } else if n.inf() > 0.0 {
                ge!(x, 0.0)
            } else {
                gt!(x, 0.0)
            }
        }
    );

    impl_arb_op!(
        bessel_k(n, x),
        {
            let x = x.intersection(ZERO_TO_INF);
            let a = x.inf();
            let b = x.sup();
            if a == b {
                arb_bessel_k(n, x)
            } else {
                // Kₙ is decreasing on (0, ∞).
                let inf = if b == f64::INFINITY {
                    0.0
                } else {
                    arb_bessel_k_rd(n, i(b))
                };
                let sup = if a == 0.0 {
                    f64::INFINITY
                } else {
                    arb_bessel_k_ru(n, i(a))
                };
                interval!(inf, sup).unwrap()
            }
        },
        {
            assert!(
                n.is_singleton() && n.inf() % 0.5 == 0.0,
                "`n` must be an integer or a half-integer in `K(n, x)`"
            );
            gt!(x, 0.0)
        }
    );

    impl_arb_op!(
        bessel_y(n, x),
        {
            let n = n.inf();
            let y = |x: f64| arb_bessel_y_point(n, x, 0.0);
            let x = x.intersection(ZERO_TO_INF);
            if x == ZERO {
                // Yₙ(0) = 0 for n = -1/2, -3/2, …, as Yₙ = ±J₋ₙ.
                // For other n, 0 is outside the domain.
                ZERO
            } else if x.is_singleton() {
                y(x.inf())
            } else {
                // Yₙ is monotone on (0, s]: Y_ν (ν ≥ 0) increases up to y'_{ν,1} > max(2, ν)
                // and J_ν (ν ≥ 1/2) up to j'_{ν,1} > max(1, ν) (DLMF §10.21(i)),
                // and Y_{-ν} is ±Y_ν for ν ∈ ℤ and ±J_ν for ν ∈ ℤ + 1/2.
                let s = n.abs().max(1.0);
                // [s, s] is covered by the other part.
                let y0 = {
                    let x = x.intersection(interval!(0.0, s).unwrap());
                    if x.is_empty() || x.is_singleton() {
                        Interval::EMPTY
                    } else {
                        let a = x.inf();
                        let b = x.sup();
                        let n_rem_2 = n % 2.0;
                        let (inf, sup) = if n_rem_2 == -0.5 {
                            // n = -1/2, -5/2, …
                            let inf = if a == 0.0 { 0.0 } else { y(a).inf() };
                            (inf, y(b).sup())
                        } else if n_rem_2 == -1.5 {
                            // n = -3/2, -7/2, …
                            let sup = if a == 0.0 { 0.0 } else { y(a).sup() };
                            (y(b).inf(), sup)
                        } else if n_rem_2 > -1.5 && n_rem_2 < -0.5 {
                            // n ∈ (-3/2, -1/2) ∪ (-7/2, -5/2) ∪ …
                            let sup = if a == 0.0 { f64::INFINITY } else { y(a).sup() };
                            (y(b).inf(), sup)
                        } else {
                            // n ∈ (-1/2, +∞) ∪ (-5/2, -3/2) ∪ (-9/2, -7/2) ∪ …
                            let inf = if a == 0.0 {
                                f64::NEG_INFINITY
                            } else {
                                y(a).inf()
                            };
                            (inf, y(b).sup())
                        };
                        interval!(inf, sup).unwrap()
                    }
                };
                let y1 = {
                    let x = x.intersection(interval!(s, f64::INFINITY).unwrap());
                    if x.is_empty() || x.is_singleton() {
                        Interval::EMPTY
                    } else {
                        let a = x.inf();
                        let b = x.sup();
                        // Errors in Yₙ(a) and Yₙ(b) far below the typical variation
                        // of Yₙ on [a, b], which is about (b - a)/√a, do not matter.
                        let tol = if b == f64::INFINITY {
                            0.0
                        } else {
                            (b - a) / (64.0 * a.sqrt())
                        };
                        let ya = arb_bessel_y_point(n, a, tol);
                        let m_sup = bessel_m_sup_at(n, a, ya);
                        // |Yₙ(x)| ≤ Mₙ(x) ≤ Mₙ(a) for x ≥ a, as M_ν is decreasing
                        // by Nicholson's formula.
                        let env = interval!(-m_sup, m_sup).unwrap();
                        if b == f64::INFINITY {
                            env
                        } else {
                            let yb = arb_bessel_y_point(n, b, tol);
                            let a_iv = i(a);
                            let m = interval!(0.0, m_sup).unwrap();
                            // An upper bound of |Yₙ'| on [a, +∞).
                            let d = if n == 0.0 {
                                // |Y₀'| = |Y₁| ≤ M₁(1) on [1, +∞).
                                i(M_1_1_RU)
                            } else {
                                // Yₙ' = Yₙ₋₁ - (n/x) Yₙ = -Yₙ₊₁ + (n/x) Yₙ (DLMF 10.6.2).
                                // Taking the form whose order n ∓ 1 is closer to 0, its M is
                                // at most Mₙ, as M_ν is increasing in |ν| by Nicholson's formula.
                                (const_interval!(1.0, 1.0) + i(n.abs()) / a_iv) * m
                            };
                            // |Yₙ''| ≤ |Yₙ'|/x + |1 - n²/x²| |Yₙ| ≤ k on [a, +∞)
                            // by Bessel's equation, since a ≥ |n|.
                            let k = d / a_iv + m;
                            // If |f''| ≤ k on [a, b], f is within k (b - a)²/8 of its chord.
                            let e = (k * (i(b) - a_iv).sqr() / const_interval!(8.0, 8.0)).sup();
                            let z =
                                (ya.convex_hull(yb) + interval!(-e, e).unwrap()).intersection(env);
                            if e > m_sup / 64.0 {
                                // On wide intervals, Arb can do better for large x.
                                z.intersection(arb_bessel_y(i(n), x))
                            } else {
                                z
                            }
                        }
                    }
                };
                y0.convex_hull(y1)
            }
        },
        {
            assert!(
                n.is_singleton() && n.inf() % 0.5 == 0.0,
                "`n` must be an integer or a half-integer in `Y(n, x)`"
            );
            if n.inf() < 0.0 && n.inf() % 1.0 != 0.0 {
                ge!(x, 0.0)
            } else {
                gt!(x, 0.0)
            }
        }
    );
}

arb_fn!(
    arb_bessel_i(n, x),
    arb_hypgeom_bessel_i(n, n, x, ARB_PREC),
    Interval::ENTIRE,
    arb_bessel_i_rd,
    arb_bessel_i_ru
);

arb_fn!(
    arb_bessel_j(n, x),
    arb_hypgeom_bessel_j(n, n, x, ARB_PREC),
    Interval::ENTIRE
);

/// Returns an enclosure of Jₙ(x) at a point.
fn arb_bessel_j_point(n: Interval, x: f64) -> Interval {
    use crate::arb::Arb;
    // Arb gives no bits for x ≳ 10^293 and loses many of them near the zeros for large |n|
    // (e.g., it gives 28 bits of J₁₀₀₀(1018.6608809679079)).
    let n = Arb::from_interval(n);
    let x = Arb::from_interval(i(x));
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 64 * ARB_PREC, |prec| {
        unsafe {
            graphest_flint_sys::arb_hypgeom_bessel_j(y.as_mut_ptr(), n.as_ptr(), x.as_ptr(), prec);
        }
        y.to_interval()
    })
}

/// Returns an enclosure of Jₙ(x) for x ⊆ [0, +∞), where `n` is an integer or a half-integer.
fn bessel_j_nonneg(n: Interval, x: Interval) -> Interval {
    // Bisection at `s` is only valid for integer/half-integer orders.
    // The first extremum point can get arbitrarily close to the origin in a general order.
    // The same note applies to `bessel_y` and `bessel_i`.
    //
    // J₀′ = -J₁ < 0 on (0, j_{1,1}), where j_{1,1} = 3.8317….
    // For ν > 0, J_ν and Y_ν are monotonic on (0, ν] (DLMF §10.21(i): ν ≤ j′_{ν,1} < y′_{ν,1})
    // and on (0, 1] (j′_{1/2,1} = 1.1655…). J_{-ν} = ±J_ν for ν ∈ ℤ and J_{-ν} = ±Y_ν for ν ∈ ℤ + 1/2.
    // j_{1,1}, rounded down.
    const J_1_1_RD: f64 = 3.831705970207512;
    let nu = n.inf();
    let s = if nu == 0.0 {
        J_1_1_RD
    } else {
        nu.abs().max(1.0)
    };
    let a = x.inf();
    let b = x.sup();
    let y0 = if a < s || b <= s {
        bessel_j_monotonic(n, a, b.min(s))
    } else {
        Interval::EMPTY
    };
    let y1 = if b > s {
        bessel_j_ge_one(n, x.intersection(interval!(s, f64::INFINITY).unwrap()))
    } else {
        Interval::EMPTY
    };
    let y = y0.convex_hull(y1);
    if nu >= 0.0 || nu % 1.0 == 0.0 {
        // |J_ν(x)| ≤ 1 for ν ≥ 0 (DLMF 10.14.1), and J₋ₙ = ±Jₙ for n ∈ ℤ.
        y.intersection(M_ONE_TO_ONE)
    } else {
        y
    }
}

/// Returns an enclosure of Jₙ(x) for x ∈ [a, b] ⊆ [0, +∞), where Jₙ is monotonic on (a, b).
fn bessel_j_monotonic(n: Interval, a: f64, b: f64) -> Interval {
    let nu = n.inf();
    let yb = arb_bessel_j_point(n, b);
    if a == b {
        yb
    } else if a == 0.0 && nu % 1.0 != 0.0 {
        if nu > 0.0 {
            // Jₙ(+0) = 0
            ZERO.convex_hull(yb)
        } else if nu % 2.0 > -1.0 {
            // n ∈ (-1, 0) ∪ (-3, -2) ∪ …: Jₙ(+0) = +∞
            interval!(yb.inf(), f64::INFINITY).unwrap()
        } else {
            // n ∈ (-2, -1) ∪ (-4, -3) ∪ …: Jₙ(+0) = -∞
            interval!(f64::NEG_INFINITY, yb.sup()).unwrap()
        }
    } else {
        arb_bessel_j_point(n, a).convex_hull(yb)
    }
}

/// Returns an enclosure of Jₙ(x) for x ⊆ [max(|n|, 1), +∞),
/// where `n` is an integer or a half-integer.
fn bessel_j_ge_one(n: Interval, x: Interval) -> Interval {
    let nu = n.inf();
    let a = x.inf();
    let b = x.sup();
    if a == b {
        return arb_bessel_j_point(n, a);
    }
    // |Jₙ(x)| ≤ Mₙ(x) ≤ Mₙ(a) for x ≥ a.
    let m_sup = bessel_m_sup(nu, a);
    let env = interval!(-m_sup, m_sup).unwrap();
    if b == f64::INFINITY {
        return env;
    }
    let a_iv = i(a);
    let m = interval!(0.0, m_sup).unwrap();
    // An upper bound of |Jₙ'| on [a, +∞).
    let d = if nu == 0.0 {
        // |J₀'| = |J₁| ≤ M₁(1) on [1, +∞).
        i(M_1_1_RU)
    } else {
        // Jₙ' = Jₙ₋₁ - (n/x) Jₙ = -Jₙ₊₁ + (n/x) Jₙ (DLMF 10.6.2). Taking the form whose order
        // n ∓ 1 is closer to 0, its M is at most Mₙ, as M_ν is increasing in |ν|
        // by Nicholson's formula.
        (const_interval!(1.0, 1.0) + i(nu.abs()) / a_iv) * m
    };
    // |Jₙ''| ≤ |Jₙ'|/x + |1 - n²/x²| |Jₙ| ≤ k on [a, +∞) by Bessel's equation, since a ≥ |n|.
    let k = d / a_iv + m;
    // If |f''| ≤ k on [a, b], f is within k (b - a)²/8 of its chord.
    let e = (k * (i(b) - a_iv).sqr() / const_interval!(8.0, 8.0)).sup();
    if e >= m_sup {
        // The chord is no tighter than the envelope.
        return env.intersection(arb_bessel_j(n, x));
    }
    let z = (arb_bessel_j_point(n, a).convex_hull(arb_bessel_j_point(n, b))
        + interval!(-e, e).unwrap())
    .intersection(env);
    if e <= m_sup / 64.0 {
        z
    } else {
        // On wide intervals, Arb can do better for large x.
        z.intersection(arb_bessel_j(n, x))
    }
}

fn arb_bessel_k(n: Interval, x: Interval) -> Interval {
    use crate::arb::Arb;
    // At double precision, Arb fails to enclose Kₙ(x), e.g., for n = 1000 and x < 10^-300.
    // For larger |n|, retrying is slow and rarely helps.
    let max_prec = if n.mag() > 1000.0 {
        ARB_PREC
    } else {
        4 * ARB_PREC
    };
    let n = Arb::from_interval(n);
    let x = Arb::from_interval(x);
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, max_prec, |prec| {
        unsafe {
            graphest_flint_sys::arb_hypgeom_bessel_k(y.as_mut_ptr(), n.as_ptr(), x.as_ptr(), prec);
        }
        y.to_interval().intersection(ZERO_TO_INF)
    })
}

fn arb_bessel_k_rd(n: Interval, x: Interval) -> f64 {
    arb_bessel_k(n, x).inf()
}

fn arb_bessel_k_ru(n: Interval, x: Interval) -> f64 {
    arb_bessel_k(n, x).sup()
}

arb_fn!(
    arb_bessel_y(n, x),
    arb_hypgeom_bessel_y(n, n, x, ARB_PREC),
    Interval::ENTIRE
);

/// Returns an enclosure of Yₙ(x).
///
/// Arb loses many bits of Yₙ(x) near the zeros for large |n| (e.g., it gives 28 bits of
/// Y₁₀₀₀(1009.3418149978422)), and all of them for x ≳ 10^293 if `n` is a half-integer.
/// So the working precision is raised until Yₙ(x) gets 40 accurate bits or its enclosure
/// gets narrower than `tol`.
fn arb_bessel_y_point(n: f64, x: f64, tol: f64) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::{arb_hypgeom_bessel_y, arb_rel_accuracy_bits};
    let n = Arb::from_interval(i(n));
    let x = Arb::from_interval(i(x));
    let mut y = Arb::new();
    let mut prec = ARB_PREC;
    loop {
        let acc = unsafe {
            arb_hypgeom_bessel_y(y.as_mut_ptr(), n.as_ptr(), x.as_ptr(), prec);
            arb_rel_accuracy_bits(y.as_ptr())
        };
        let y_iv = y.to_interval();
        if acc >= 40 || y_iv.wid() <= tol || prec >= 64 * ARB_PREC {
            return y_iv;
        }
        prec *= 2;
    }
}

/// Returns an upper bound of Mₙ(x) = √[Jₙ(x)^2 + Yₙ(x)^2] for all x ≥ a > 0.
fn bessel_m_sup(nu: f64, a: f64) -> f64 {
    // M_ν is decreasing on (0, +∞) (Nicholson's formula, DLMF 10.9.30).
    let m = bessel_envelope_elementary(nu, a);
    if a < 2.0 * nu.abs() {
        // The elementary bound is loose near x = |n|.
        m.min(bessel_m_sup_at(
            nu,
            a,
            arb_bessel_y_point(nu, a, f64::INFINITY),
        ))
    } else {
        m
    }
}

/// Returns an upper bound of Mₙ(x) = √[Jₙ(x)^2 + Yₙ(x)^2], where `y` is an enclosure of Yₙ(x).
fn bessel_m_sup_at(n: f64, x: f64, y: Interval) -> f64 {
    interval_set_ops::hypot(arb_bessel_j_point(i(n), x), y).sup()
}

/// Returns an upper bound of √[J_ν(x)^2 + Y_ν(x)^2] for all x ≥ a, or +∞ if it is not available.
fn bessel_envelope_elementary(nu: f64, a: f64) -> f64 {
    let nu = nu.abs();
    if nu <= 0.5 && a > 0.0 {
        // x (J_ν(x)^2 + Y_ν(x)^2) is nondecreasing for 0 ≤ ν ≤ 1/2 and tends to 2/π (Watson §13.74).
        (Interval::FRAC_2_PI / i(a)).sqrt().sup()
    } else if nu > 0.5 && a > nu {
        // √(x^2 - ν^2) (J_ν(x)^2 + Y_ν(x)^2) is increasing for ν > 1/2 and tends to 2/π (Watson §13.74).
        (Interval::FRAC_2_PI / (i(a).sqr() - i(nu).sqr()).sqrt())
            .sqrt()
            .sup()
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::*;

    fn bessel_k_single(n: f64, x: Interval) -> DecInterval {
        let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
        let x = TupperIntervalSet::from(DecInterval::new(x));
        let ys = n.bessel_k(&x);
        assert_eq!(ys.iter().count(), 1);
        let y = ys.iter().next().unwrap();
        DecInterval::set_dec(y.x, y.d)
    }

    #[test]
    fn bessel_i() {
        fn f(n: f64, a: f64, b: f64) -> Interval {
            let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
            let x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            let y = n.bessel_i(&x);
            assert_eq!(y.len(), 1);
            y.iter().next().unwrap().x
        }

        // The true values are computed with mpmath and rounded outward.
        let contains = |y: Interval, a: f64, b: f64| y.inf() <= a && b <= y.sup();
        let max_to_inf = interval!(f64::MAX, f64::INFINITY).unwrap();

        // Wide intervals, where n ∈ {-1/2, -5/2, …}.
        let y = f(-50.5, 60.0, 80.0);
        assert!(contains(y, 8662968952535036.0, 4.375027998943543e26));
        assert!(y.inf() > 8.66296895e15 && y.sup() < 4.37502800e26);
        // The minimum of I₋₁/₂ on (0, +∞) is 1.19240986344577247… at x = 0.77170231920910422…
        let y = f(-0.5, 1.0, 10.0);
        assert!(contains(y, 1.2312002145929672, 2778.784615329575));
        assert!(y.inf() > 0.9 && y.sup() < 2778.7846153296);
        let y = f(-0.5, 0.5, f64::INFINITY);
        assert!(contains(y, 1.1924098634457723, f64::INFINITY) && y.inf() > 0.5);
        // The minimum of I₋₅/₂ on (0, +∞) is 0.63533583888835585… at x = 1.8916585209885505…
        let y = f(-2.5, 1.0, 10.0);
        assert!(contains(y, 0.6353358388883558, 2028.512772627091));
        assert!(y.inf() >= 0.0 && y.sup() < 2028.5127726271);

        // Huge arguments, at which Arb fails to enclose the values.
        assert_eq!(f(0.0, 1e300, 1e301), max_to_inf);
        assert_eq!(f(1.0, -1e301, -1e300), -max_to_inf);
        assert_eq!(f(0.5, 1e300, f64::INFINITY), max_to_inf);
        assert_eq!(f(-0.5, 1e300, 1e301), max_to_inf);
        assert_eq!(f(-1.5, 1e300, 1e301), max_to_inf);
    }

    #[test]
    fn bessel_at_zero() {
        type Op = fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet;
        let f = |op: Op, n: f64, a: f64, b: f64| {
            let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
            let x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            op(&n, &x)
        };

        // Defined at 0, where the value is 0.
        for (op, n) in [
            (TupperIntervalSet::bessel_i as Op, 0.5),
            (TupperIntervalSet::bessel_j, 1.5),
            (TupperIntervalSet::bessel_y, -0.5),
            (TupperIntervalSet::bessel_y, -1.5),
        ] {
            for (a, d) in [(0.0, Decoration::Dac), (-1.0, Decoration::Trv)] {
                let y = f(op, n, a, 0.0);
                assert_eq!(y.len(), 1);
                assert_eq!(y.iter().next().unwrap().x, const_interval!(0.0, 0.0));
                assert_eq!(y.decoration(), d);
            }
            assert_eq!(f(op, n, 0.0, 1.0).decoration(), Decoration::Dac);
        }

        // Undefined at 0.
        for (op, n) in [
            (TupperIntervalSet::bessel_i as Op, -0.5),
            (TupperIntervalSet::bessel_j, -0.5),
            (TupperIntervalSet::bessel_k, 0.5),
            (TupperIntervalSet::bessel_y, 0.0),
            (TupperIntervalSet::bessel_y, 0.5),
        ] {
            assert!(f(op, n, 0.0, 0.0).is_empty());
        }
    }

    #[test]
    fn bessel_j() {
        fn j(n: f64, a: f64, b: f64) -> Interval {
            let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
            let x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            let y = n.bessel_j(&x);
            assert_eq!(y.len(), 1);
            y.iter().next().unwrap().x
        }

        // Centered form.
        let y = j(0.5, 25.0, 25.03125);
        assert!(y.inf() <= -0.021120283599650447 && y.sup() >= -0.016157771941084587);
        assert!(y.subset(const_interval!(-0.0212, -0.0161)));
        let y = j(-0.5, 15.5, 15.50000001);
        assert!(y.inf() <= -0.19829619815837457 && y.sup() >= -0.19829619780390814);
        assert!(y.subset(const_interval!(-0.1982962, -0.1982961)));

        // Monotonicity on [0, |n|].
        let y = j(20.0, 1.0, 19.0);
        assert!(y.inf() <= 3.8735030085246576e-25 && y.sup() >= 0.11164834708850507);
        assert!(y.subset(const_interval!(0.0, 0.1117)));
        let y = j(-30.5, 1.0, 30.0);
        assert!(y.inf() <= 0.2859447504160307 && y.sup() >= 2.350909847556495e40);
        assert!(y.subset(const_interval!(0.28, 2.36e40)));

        // |Jₙ(x)| ≤ 1.
        let y = j(5.0, 0.0, f64::INFINITY);
        assert!(y.sup() >= 0.37409290154514224);
        assert!(y.subset(M_ONE_TO_ONE));
        let y = j(10.5, 1.0, f64::INFINITY);
        assert!(y.sup() >= 0.2981786361663547);
        assert!(y.subset(M_ONE_TO_ONE));

        // Parity.
        let y = j(1.0, -2.0, 3.0);
        assert!(y.inf() <= -0.5818652242815964 && y.sup() >= 0.5818652242815964);
        assert!(y.subset(const_interval!(-0.9, 0.9)));
        assert_eq!(j(0.0, -40.0, -30.0), j(0.0, 30.0, 40.0));

        // Precision loss in Arb.
        let y = j(1000.0, 1018.6608809679079, 1018.6608809679079);
        assert!(y.contains(3.6133077132910515e-16));
        assert!(y.wid() < 1e-28);
        let y = j(0.0, 1e300, 1e300);
        assert!(y.contains(-7.860673062724093e-151));
        assert!(y.wid() < 1e-162);
    }

    #[test]
    fn bessel_k_tight() {
        // [K₀(21), K₀(20)].
        let y = bessel_k_single(0.0, const_interval!(20.0, 21.0));
        assert_eq!(y.decoration(), Decoration::Dac);
        let y = y.interval().unwrap();
        let lo = 2.0617679699853177e-10;
        let hi = 5.741237815336525e-10;
        assert!(lo * (1.0 - 1e-12) <= y.inf() && y.inf() <= lo);
        assert!(hi <= y.sup() && y.sup() <= hi * (1.0 + 1e-12));

        // [K₀(1), +∞].
        let y = bessel_k_single(0.0, const_interval!(0.0, 1.0));
        assert_eq!(y.decoration(), Decoration::Trv);
        let y = y.interval().unwrap();
        assert!(y.inf() <= 0.4210244382407083 && y.sup() == f64::INFINITY);

        // K₁₀₀₀(10^-301) ≈ 2.16 × 10^303865.
        let y = bessel_k_single(1000.0, const_interval!(1e-301, 1e-301));
        assert_eq!(
            y.interval().unwrap(),
            const_interval!(f64::MAX, f64::INFINITY)
        );
    }

    #[test]
    fn bessel_y() {
        fn y(n: f64, a: f64, b: f64) -> Interval {
            let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
            let x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            let ys = n.bessel_y(&x);
            assert_eq!(ys.len(), 1);
            let y = ys.iter().next().unwrap();
            assert_eq!(y.d, Decoration::Dac);
            y.x
        }

        // The extreme values are computed with mpmath.

        let r = y(0.0, 15.0, 15.01);
        assert!(r.contains(0.20524336263643614) && r.contains(0.20546429603891825));
        assert!(r.inf() >= 0.2052 && r.sup() <= 0.2055);

        let r = y(0.0, 2.0, 3.0);
        assert!(r.contains(0.3768500100127904) && r.contains(0.5207864124022675));
        assert!(r.inf() >= 0.25);

        let r = y(20.0, 5.0, 6.0);
        assert!(r.contains(-593396529.6914321) && r.contains(-17949460.944068983));
        assert!(r.inf() >= -5.934e8 && r.sup() <= -1.79e7);

        let r = y(-20.5, 10.0, 15.0);
        assert!(r.contains(5.824328368524615e-6) && r.contains(0.00477962054700446));
        assert!(r.inf() >= 5.8e-6 && r.sup() <= 0.0048);

        let r = y(100.0, 0.5, 2.0);
        assert!(r.contains(-4.776690378041764e215) && r.contains(-3.000826048857451e155));
        assert!(r.inf() >= -4.78e215 && r.sup() <= -3.0e155);

        // Precision loss in Arb.
        let r = y(1000.0, 1009.3418149978422, 1009.3418149978422);
        assert!(r.contains(-3.3149975700218006e-16));
        assert!(r.wid() <= 1e-27);
        let r = y(2.5, 1e305, 1e305);
        assert!(r.contains(-1.689642211383753e-153));
        assert!(r.wid() <= 1e-164);
    }

    #[test]
    fn bessel_m_sup() {
        // √[J₁₀₀(2)^2 + Y₁₀₀(2)^2] = 3.0008…e155
        let m = super::bessel_m_sup(100.0, 2.0);
        assert!((3.000826048857451e155..3.01e155).contains(&m));

        // √[J₁₀(15)^2 + Y₁₀(15)^2] = 0.2376…
        let m = super::bessel_m_sup(10.0, 15.0);
        assert!((0.23769803101298068..0.24).contains(&m));

        // √[J₀(5)^2 + Y₀(5)^2] = 0.3559…
        let m = super::bessel_m_sup(0.0, 5.0);
        assert!((0.35598277805335..0.357).contains(&m));

        // √[J_{7/2}(20)^2 + Y_{7/2}(20)^2] = 0.1797…
        let m = super::bessel_m_sup(-3.5, 20.0);
        assert!((0.17977073682616712..0.181).contains(&m));
    }
}
