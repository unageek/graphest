use super::*;

const FRAC_PI_2_RD: f64 = 1.5707963267948966; // π/2, rounded down.

impl TupperIntervalSet {
    impl_arb_op!(
        elliptic_e(x),
        if x.is_singleton() {
            elliptic_e_point(x.inf())
        } else {
            // E is decreasing on (-∞, 1]: E'(m) = (E(m) - K(m))/(2m) < 0 (DLMF 19.4.1 with m = k²).
            let a = x.inf();
            let b = x.sup();
            let inf = if b >= 1.0 {
                1.0
            } else {
                elliptic_e_point(b).inf()
            };
            let sup = if a == f64::NEG_INFINITY {
                f64::INFINITY
            } else {
                elliptic_e_point(a).sup()
            };
            interval!(inf, sup).unwrap()
        },
        le!(x, 1.0)
    );

    impl_arb_op!(
        elliptic_e_inc(phi, m),
        elliptic_inc(phi, m, elliptic_e_inc_nonneg),
        elliptic_inc_domain(phi, m, true)
    );

    impl_arb_op!(
        elliptic_f(phi, m),
        elliptic_inc(phi, m, elliptic_f_nonneg),
        elliptic_inc_domain(phi, m, false)
    );

    impl_arb_op!(
        elliptic_k(x),
        {
            let a = x.inf();
            let b = x.sup();
            // Evaluating over the ball takes one Arb call instead of two and is about as tight
            // as evaluating at the endpoints, unless the ball, whose radius is rounded up,
            // gets close to the singularity at 1.
            if x.wid() < 1.0 - b {
                arb_elliptic_k(x)
            } else {
                // K is increasing on (-∞, 1): K'(m) = (E(m) - (1 - m) K(m))/(2m(1 - m)) > 0
                // (DLMF 19.4.1 with m = k²).
                let inf = if a == f64::NEG_INFINITY {
                    0.0
                } else {
                    arb_elliptic_k_rd(i(a))
                };
                let sup = if b >= 1.0 {
                    f64::INFINITY
                } else {
                    arb_elliptic_k_ru(i(b))
                };
                interval!(inf, sup).unwrap()
            }
        },
        lt!(x, 1.0)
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

/// Returns an enclosure of E(`phi`, `m`), where `phi` ≥ 0.
fn elliptic_e_inc_point(phi: f64, m: f64) -> Interval {
    if phi == 0.0 {
        ZERO
    } else if phi == f64::INFINITY || m == f64::NEG_INFINITY {
        // E(φ, m) → +∞ as φ → +∞, and as m → -∞ for φ > 0.
        const_interval!(f64::MAX, f64::INFINITY)
    } else {
        acb_elliptic_inc(graphest_flint_sys::acb_elliptic_e_inc, phi, m)
    }
}

/// Returns an enclosure of E(φ, m) over the part of `phi` × `m` where it is defined,
/// where `phi` ⊆ [0, +∞].
fn elliptic_e_inc_nonneg(phi: Interval, m: Interval) -> Interval {
    use Ternary::*;
    let dom = |phi, m| elliptic_inc_point_domain(phi, m, true);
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
    // E(φ, m) is increasing in φ, since ∂E/∂φ = √(1 - m sin²φ) ≥ 0, and decreasing in m,
    // since ∂E/∂m = -∫₀^φ sin²θ/(2√(1 - m sin²θ)) dθ. It is defined for m ≤ μ(φ), where μ is
    // nonincreasing, and E(φ, μ(φ)) is increasing in φ. So E attains the infimum at (a, min(d, μ(a)))
    // and the supremum at (φ', c), where φ' is the largest φ ≤ b with μ(φ) ≥ c.
    // Where the domain test is uncertain, both candidates are taken.
    let inf_d = (dom(a, d) != False).then(|| elliptic_e_inc_point(a, d).inf());
    let inf_mu = (dom(a, d) != True).then(|| elliptic_inc_at_max_m(a, true).inf());
    let sup_b = (dom(b, c) != False).then(|| elliptic_e_inc_point(b, c).sup());
    let sup_mu = (dom(b, c) != True).then(|| elliptic_inc_at_max_phi(c, true).sup());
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

/// Returns an enclosure of F(`phi`, `m`), where `phi` ≥ 0.
fn elliptic_f_point(phi: f64, m: f64) -> Interval {
    if phi == 0.0 {
        ZERO
    } else if phi == f64::INFINITY {
        // F(φ, m) → +∞ as φ → +∞.
        const_interval!(f64::MAX, f64::INFINITY)
    } else if m == f64::NEG_INFINITY {
        // F(φ, m) → 0 as m → -∞.
        ZERO
    } else {
        acb_elliptic_inc(graphest_flint_sys::acb_elliptic_f, phi, m)
    }
}

/// Returns an enclosure of F(φ, m) over the part of `phi` × `m` where it is defined,
/// where `phi` ⊆ [0, +∞].
fn elliptic_f_nonneg(phi: Interval, m: Interval) -> Interval {
    use Ternary::*;
    let dom = |phi, m| elliptic_inc_point_domain(phi, m, false);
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
    // F(φ, m) is increasing in φ, since ∂F/∂φ = 1/√(1 - m sin²φ) > 0, and in m,
    // since ∂F/∂m = ∫₀^φ sin²θ/(2(1 - m sin²θ)^(3/2)) dθ. It is defined for m ≤ μ(φ), or m < μ(φ) = 1
    // for φ ≥ π/2, where μ is nonincreasing, and F(φ, μ(φ)), or its limit, is increasing in φ.
    // So F attains the infimum at (a, c) and the supremum at (φ', min(d, μ(φ'))),
    // where φ' is the largest φ ≤ b with μ(φ) ≥ c.
    // Where the domain test is uncertain, all candidates are taken.
    let inf = elliptic_f_point(a, c).inf();
    let sup_d = (dom(b, d) != False).then(|| elliptic_f_point(b, d).sup());
    let sup_mu_b =
        (dom(b, d) != True && dom(b, c) != False).then(|| elliptic_inc_at_max_m(b, false).sup());
    let sup_mu_c = (dom(b, c) != True).then(|| elliptic_inc_at_max_phi(c, false).sup());
    let sup = sup_d
        .into_iter()
        .chain(sup_mu_b)
        .chain(sup_mu_c)
        .fold(f64::NEG_INFINITY, f64::max);
    // The bounds are valid if F is defined somewhere on the box, so inf > sup implies that it is not.
    interval!(inf, sup).unwrap_or(Interval::EMPTY)
}

acb_fn_reals!(
    arb_elliptic_k(x),
    acb_elliptic_k(x, x, ARB_PREC),
    ZERO_TO_INF,
    arb_elliptic_k_rd,
    arb_elliptic_k_ru
);

/// Returns an enclosure of `f`(`phi`, `m`), where `f` is either `acb_elliptic_e_inc`
/// or `acb_elliptic_f`, and `phi` and `m` must be finite.
fn acb_elliptic_inc(
    f: unsafe extern "C" fn(
        *mut graphest_flint_sys::acb_struct,
        *const graphest_flint_sys::acb_struct,
        *const graphest_flint_sys::acb_struct,
        std::os::raw::c_int,
        graphest_flint_sys::slong,
    ),
    phi: f64,
    m: f64,
) -> Interval {
    use crate::arb::{Acb, Arb};
    // Arb reduces φ modulo π, which takes more precision as |φ| grows: at 64-bit precision,
    // it gives NaN for |φ| ≳ 10^18, and |φ| close to f64::MAX takes 2048 bits.
    // It also loses precision near φ = ±π/2 when m is close to 1. So we retry with higher precision.
    // Starting at a precision of at least log2|φ| + ARB_PREC skips the attempts that fail
    // to reduce φ, which can take long, e.g., about 5 ms for E(10^308, 1/2).
    let mut prec = ARB_PREC;
    while (prec as f64) < phi.abs().log2() + ARB_PREC as f64 {
        prec *= 2;
    }
    let phi = Acb::from(Arb::from_interval(i(phi)));
    let m = Acb::from(Arb::from_interval(i(m)));
    let mut y = Acb::new();
    eval_until_accurate(prec, 32 * ARB_PREC, |prec| {
        unsafe {
            f(y.as_mut_ptr(), phi.as_ptr(), m.as_ptr(), 0, prec);
        }
        y.real().to_interval()
    })
}

/// Returns an enclosure of E(φ, m) if `e` is `true` and F(φ, m) otherwise, where m sin²φ = 1
/// and 0 < φ < π/2, given a function that sets enclosures of sin φ and cos²φ at a precision.
fn elliptic_inc_boundary(
    e: bool,
    sin_cos2: impl Fn(&mut crate::arb::Arb, &mut crate::arb::Arb, graphest_flint_sys::slong),
) -> Interval {
    use crate::arb::{Acb, Arb};
    use graphest_flint_sys::*;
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
        // Since 1 - m sin²φ = 0, F(φ, m) = s R_F(c², 0, 1) and E(φ, m) = F(φ, m) - (s/3) R_D(c², 0, 1),
        // where s = sin φ and c² = cos²φ (DLMF §19.25(i)), and R_D(x, y, z) = R_J(x, y, z, z).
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
            if e {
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
            acb_mul_arb(y.as_mut_ptr(), y.as_ptr(), s.as_ptr(), prec);
        }
        y.real().to_interval()
    })
}

/// Evaluates E(φ, m) or F(φ, m), which is odd in φ, using `nonneg`, which evaluates it for φ ≥ 0.
fn elliptic_inc(
    phi: Interval,
    m: Interval,
    nonneg: fn(Interval, Interval) -> Interval,
) -> Interval {
    let y_neg = if phi.inf() < 0.0 {
        -nonneg((-phi).intersection(ZERO_TO_INF), m)
    } else {
        Interval::EMPTY
    };
    let y_pos = if phi.sup() >= 0.0 {
        nonneg(phi.intersection(ZERO_TO_INF), m)
    } else {
        Interval::EMPTY
    };
    y_neg.convex_hull(y_pos)
}

/// Returns an enclosure of E(φ, m) if `e` is `true` and F(φ, m) otherwise at the largest m
/// at which it is defined at φ = `phi` > 0, or of its limit as m tends to it from below.
fn elliptic_inc_at_max_m(phi: f64, e: bool) -> Interval {
    use graphest_flint_sys::{arb_sin_cos, arb_sqr};
    if phi > FRAC_PI_2_RD {
        // The largest m is 1, and F(φ, m) → +∞ as m → 1⁻.
        if e {
            elliptic_e_inc_point(phi, 1.0)
        } else {
            const_interval!(f64::MAX, f64::INFINITY)
        }
    } else {
        // The largest m is 1/sin²φ.
        let phi = crate::arb::Arb::from_interval(i(phi));
        elliptic_inc_boundary(e, |s, c2, prec| unsafe {
            arb_sin_cos(s.as_mut_ptr(), c2.as_mut_ptr(), phi.as_ptr(), prec);
            arb_sqr(c2.as_mut_ptr(), c2.as_ptr(), prec);
        })
    }
}

/// Returns an enclosure of E(φ, m) if `e` is `true` and F(φ, m) otherwise at the largest φ ≥ 0
/// at which it is defined at m = `m`, or of its limit as φ tends to it from below,
/// where `m` must be finite, and `m` > 1 for E and `m` ≥ 1 for F.
fn elliptic_inc_at_max_phi(m: f64, e: bool) -> Interval {
    use graphest_flint_sys::{arb_div, arb_rsqrt, arb_sub_ui};
    if m == 1.0 {
        // The largest φ is π/2, and F(φ, 1) → +∞ as φ → π/2⁻.
        const_interval!(f64::MAX, f64::INFINITY)
    } else {
        // The largest φ satisfies sin φ = 1/√m, and thus cos²φ = (m - 1)/m.
        let m = crate::arb::Arb::from_interval(i(m));
        elliptic_inc_boundary(e, |s, c2, prec| unsafe {
            arb_rsqrt(s.as_mut_ptr(), m.as_ptr(), prec);
            arb_sub_ui(c2.as_mut_ptr(), m.as_ptr(), 1, prec);
            arb_div(c2.as_mut_ptr(), c2.as_ptr(), m.as_ptr(), prec);
        })
    }
}

/// Returns whether E(φ, m) (if `e` is `true`) or F(φ, m) (otherwise) is defined on `phi` × `m`.
fn elliptic_inc_domain(phi: Interval, m: Interval, e: bool) -> Ternary {
    // The domain shrinks as |φ| or m grows.
    let p = phi.abs();
    Ternary::from((
        elliptic_inc_point_domain(p.sup(), m.sup(), e).certainly_true(),
        elliptic_inc_point_domain(p.inf(), m.inf(), e).possibly_true(),
    ))
}

/// Returns whether E(`phi`, `m`) (if `e` is `true`) or F(`phi`, `m`) (otherwise) is defined,
/// where `phi` ≥ 0.
fn elliptic_inc_point_domain(phi: f64, m: f64, e: bool) -> Ternary {
    if m < 1.0 || phi == 0.0 {
        Ternary::True
    } else if m == 1.0 {
        // F(φ, 1) = tanh⁻¹(sin φ) for |φ| < π/2, and F(φ, m) → ±∞ as m → 1⁻ for |φ| ≥ π/2.
        Ternary::from(e || phi <= FRAC_PI_2_RD)
    } else if phi > FRAC_PI_2_RD || m == f64::INFINITY {
        Ternary::False
    } else {
        // For m > 1, defined for |φ| ≤ π/2 with m sin²φ ≤ 1.
        let t = i(m) * i(phi).sin().sqr();
        le!(t, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::*;

    /// Checks that `f(x)` is a single interval with decoration `d` that contains `y`
    /// and exceeds it by a relative error of at most 1e-12 at each endpoint.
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
        let zs = zs.iter().collect::<Vec<_>>();
        assert_eq!(zs.len(), 1);
        let z = zs[0];
        assert_eq!(z.d, d);
        assert!(y.subset(z.x));
        assert!(z.x.inf() >= y.inf() - 1e-12 * y.inf().abs());
        assert!(z.x.sup() <= y.sup() + 1e-12 * y.sup().abs());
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
        let f: Op = TupperIntervalSet::elliptic_f;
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

        // m = 1, where F(φ, 1) = tanh⁻¹(sin φ) for |φ| < π/2.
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
}
