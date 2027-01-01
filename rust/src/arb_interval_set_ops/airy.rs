use crate::{
    arb::Acb,
    arb_interval_set_ops::{
        eval_until, eval_until_accurate, is_accurate, monotone_over, unimodal_over, ARB_PREC,
        MAX_TO_INF, ZERO, ZERO_TO_INF,
    },
    interval_set::TupperIntervalSet,
    interval_set_ops::{self, i},
};
use inari::{const_interval, interval, Interval};

// [Ai(a'_2), Ai(a'_1)], rounded outward.
const AI_RANGE: Interval = const_interval!(-0.419015478032564, 0.5356566560156999);

// [Bi(b'_1), +∞], rounded outward.
const BI_RANGE: Interval = const_interval!(-0.4549443836396574, f64::INFINITY);

impl TupperIntervalSet {
    impl_arb_op!(airy_ai(x), {
        // The first zero of Ai', rounded toward +∞.
        const ARGMAX_RU: f64 = -1.018792971647471;
        airy_split(
            x,
            ARGMAX_RU,
            |x| airy_osc(AiryFn::Ai, x),
            |x| {
                // Ai is positive and decreasing on [a'_1, +∞), and tends to 0 as x → +∞.
                monotone_over(x, false, |t| {
                    if t == f64::INFINITY {
                        ZERO
                    } else {
                        arb_airy_point(AiryFn::Ai, t)
                    }
                })
                .intersection(ZERO_TO_INF)
            },
        )
    });

    impl_arb_op!(airy_ai_prime(x), {
        // The first zero of Ai, rounded toward +∞.
        const ZERO_RU: f64 = -2.338107410459767;
        airy_split(
            x,
            ZERO_RU,
            |x| airy_osc(AiryFn::AiPrime, x),
            |x| {
                // Since Ai'' = x Ai and Ai > 0 on (a_1, +∞), Ai' is decreasing on [a_1, 0]
                // and increasing on [0, +∞), where it is negative and tends to 0.
                unimodal_over(x, 0.0, false, |t| {
                    if t == f64::INFINITY {
                        ZERO
                    } else {
                        arb_airy_point(AiryFn::AiPrime, t)
                    }
                })
            },
        )
    });

    impl_arb_op!(airy_bi(x), {
        // The first zero of Bi', rounded toward +∞.
        const ARGMIN_RU: f64 = -2.294439682614123;
        // Bi(x) > f64::MAX for x ≥ 105.
        const OVERFLOW_X: f64 = 105.0;
        airy_split(
            x,
            ARGMIN_RU,
            |x| airy_osc(AiryFn::Bi, x),
            |x| {
                // Bi is increasing on [b'_1, +∞).
                monotone_over(x, true, |t| {
                    if t >= OVERFLOW_X {
                        MAX_TO_INF
                    } else {
                        arb_airy_point(AiryFn::Bi, t)
                    }
                })
            },
        )
    });

    impl_arb_op!(airy_bi_prime(x), {
        // The first zero of Bi, rounded toward +∞.
        const ZERO_RU: f64 = -1.1737132227091278;
        // Bi'(x) > f64::MAX for x ≥ 105.
        const OVERFLOW_X: f64 = 105.0;
        airy_split(
            x,
            ZERO_RU,
            |x| airy_osc(AiryFn::BiPrime, x),
            |x| {
                // Since Bi'' = x Bi and Bi > 0 on (b_1, +∞), Bi' is decreasing on [b_1, 0]
                // and increasing on [0, +∞).
                unimodal_over(x, 0.0, false, |t| {
                    if t >= OVERFLOW_X {
                        MAX_TO_INF
                    } else {
                        arb_airy_point(AiryFn::BiPrime, t)
                    }
                })
            },
        )
    });
}

/// One of the Airy functions and their derivatives.
#[derive(Clone, Copy)]
enum AiryFn {
    Ai,
    AiPrime,
    Bi,
    BiPrime,
}

impl AiryFn {
    /// Returns an enclosure of the range of the function.
    fn range(self) -> Interval {
        match self {
            AiryFn::Ai => AI_RANGE,
            AiryFn::Bi => BI_RANGE,
            AiryFn::AiPrime | AiryFn::BiPrime => Interval::ENTIRE,
        }
    }
}

/// Returns an enclosure of f(`x`), where f is `f`, at precision `prec`.
fn arb_airy(f: AiryFn, x: Interval, prec: graphest_flint_sys::slong) -> Interval {
    use crate::arb::Arb;
    use std::ptr::null_mut as null;
    let x = Arb::from_interval(x);
    let mut y = Arb::new();
    let p = y.as_mut_ptr();
    let (ai, ai_prime, bi, bi_prime) = match f {
        AiryFn::Ai => (p, null(), null(), null()),
        AiryFn::AiPrime => (null(), p, null(), null()),
        AiryFn::Bi => (null(), null(), p, null()),
        AiryFn::BiPrime => (null(), null(), null(), p),
    };
    unsafe {
        graphest_flint_sys::arb_hypgeom_airy(ai, ai_prime, bi, bi_prime, x.as_ptr(), prec);
    }
    y.to_interval().intersection(f.range())
}

/// Returns enclosures of f(`x`) and f'(`x`), where f is `f`, at precision `prec`.
fn arb_airy_with_derivative(
    f: AiryFn,
    x: f64,
    prec: graphest_flint_sys::slong,
) -> (Interval, Interval) {
    use crate::arb::Arb;
    use std::ptr::null_mut as null;
    let x_arb = Arb::from_interval(i(x));
    // g = Ai or Bi, where f = g or g'.
    let mut g = Arb::new();
    let mut dg = Arb::new();
    let (gp, dgp) = (g.as_mut_ptr(), dg.as_mut_ptr());
    let (ai, ai_prime, bi, bi_prime) = match f {
        AiryFn::Ai | AiryFn::AiPrime => (gp, dgp, null(), null()),
        AiryFn::Bi | AiryFn::BiPrime => (null(), null(), gp, dgp),
    };
    unsafe {
        graphest_flint_sys::arb_hypgeom_airy(ai, ai_prime, bi, bi_prime, x_arb.as_ptr(), prec);
    }
    let (g, dg) = (g.to_interval(), dg.to_interval());
    match f {
        AiryFn::Ai | AiryFn::Bi => (g.intersection(f.range()), dg),
        // g'' = x g (DLMF 9.2.1).
        AiryFn::AiPrime | AiryFn::BiPrime => (dg, i(x) * g),
    }
}

/// Returns an enclosure of f(`x`), where f is `f`.
fn arb_airy_point(f: AiryFn, x: f64) -> Interval {
    // Arb loses precision near the zeros and for large |x|, e.g., it gives 22 bits of Ai(x)
    // at x ≈ a_1 and 18 bits of Ai(-10^12) at 64-bit precision. So we retry with higher precision.
    eval_until_accurate(ARB_PREC, 64 * ARB_PREC, |prec| arb_airy(f, i(x), prec))
}

/// Returns enclosures of f(`x`) and f'(`x`), where f is `f`.
fn arb_airy_point_with_derivative(f: AiryFn, x: f64) -> (Interval, Interval) {
    eval_until(
        ARB_PREC,
        64 * ARB_PREC,
        |prec| arb_airy_with_derivative(f, x, prec),
        |&(y, _)| is_accurate(y),
    )
}

/// Returns enclosures of Ai'(x) and Bi'(x).
fn arb_airy_ai_prime_bi_prime(x: Interval) -> (Interval, Interval) {
    use crate::arb::Arb;
    let mut x = Arb::from_interval(x);
    let mut ai_prime = Arb::new();
    let mut bi_prime = Arb::new();
    unsafe {
        use std::ptr::null_mut as null;
        graphest_flint_sys::arb_hypgeom_airy(
            null(),
            ai_prime.as_mut_ptr(),
            null(),
            bi_prime.as_mut_ptr(),
            x.as_mut_ptr(),
            ARB_PREC,
        );
    }
    (ai_prime.to_interval(), bi_prime.to_interval())
}

/// Returns enclosures of Ai(z), Ai'(z), Bi(z), and Bi'(z), where `z` consists of the real
/// and imaginary parts of z.
pub(crate) fn complex_airy_at(z: [f64; 2]) -> [Acb; 4] {
    use graphest_flint_sys::{acb_hypgeom_airy, acb_rel_accuracy_bits};
    let z = Acb::from_f64s(z[0], z[1]);
    let mut ws = [Acb::new(), Acb::new(), Acb::new(), Acb::new()];
    eval_until(
        ARB_PREC,
        16 * ARB_PREC,
        |prec| unsafe {
            let [ai, d_ai, bi, d_bi] = ws.each_mut().map(Acb::as_mut_ptr);
            acb_hypgeom_airy(ai, d_ai, bi, d_bi, z.as_ptr(), prec);
            ws.iter().map(|w| acb_rel_accuracy_bits(w.as_ptr())).min()
        },
        |&bits| bits >= Some(50),
    );
    ws
}

/// Evaluates a function on `x` using `osc` on the part in [-∞, t] and `mono` on the part in [t, +∞].
fn airy_split(
    x: Interval,
    t: f64,
    osc: impl Fn(Interval) -> Interval,
    mono: impl Fn(Interval) -> Interval,
) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if b <= t {
        osc(x)
    } else if a >= t {
        mono(x)
    } else {
        osc(interval!(a, t).unwrap()).convex_hull(mono(interval!(t, b).unwrap()))
    }
}

/// Returns an enclosure of f over `x` ⊆ [-∞, 0), where f is `f`.
fn airy_osc(f: AiryFn, x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if a == b {
        return arb_airy_point(f, a);
    }
    let m = airy_envelope(x);
    let env = match f {
        AiryFn::Ai | AiryFn::Bi => m,
        AiryFn::AiPrime | AiryFn::BiPrime => airy_prime_envelope(x),
    };
    if a == f64::NEG_INFINITY {
        return env.intersection(f.range());
    }
    // |f''| ≤ k on x by the Airy equation g'' = x g (DLMF 9.2.1), where g = Ai or Bi,
    // since |g| ≤ sup(m) and |f| ≤ sup(env) on x.
    let k = match f {
        AiryFn::Ai | AiryFn::Bi => i(-a) * i(m.sup()),
        // f = g', and f'' = g + x f.
        AiryFn::AiPrime | AiryFn::BiPrime => i(m.sup()) + i(-a) * i(env.sup()),
    };
    // f(t) ∈ f(c) + f'(c) (t - c) + [-k/2, k/2] (t - c)^2 for t ∈ x by Taylor's theorem.
    let c = x.mid();
    let d = x - i(c);
    let e = (k * i(d.mag()).sqr() / const_interval!(2.0, 2.0)).sup();
    let r = env.wid() / 2.0;
    if e >= r {
        // The Taylor form is no tighter than the envelope.
        return env.intersection(arb_airy(f, x, ARB_PREC));
    }
    let (y_c, dy_c) = arb_airy_point_with_derivative(f, c);
    let y = (y_c + dy_c * d + interval!(-e, e).unwrap()).intersection(env);
    if e <= r / 64.0 {
        y
    } else {
        // Over wide intervals, Arb's ball can be tighter.
        y.intersection(arb_airy(f, x, ARB_PREC))
    }
}

/// Returns [-m, m], where m is an upper bound of √[Ai(x)^2 + Bi(x)^2] on `x`,
/// which bounds |Ai| and |Bi| on `x`.
///
/// Panics if `x.sup() >= 0.0`.
fn airy_envelope(x: Interval) -> Interval {
    let b = x.sup();
    assert!(b < 0.0);
    // For x < 0, Ai(x)^2 + Bi(x)^2 = π^(-3/2) ∫_0^∞ exp(x t - t^3/12) t^(-1/2) dt
    // ≤ π^(-1) (-x)^(-1/2), which is increasing.
    let env = (Interval::FRAC_1_PI / i(-b).sqrt()).sqrt().sup();
    interval!(-env, env).unwrap()
}

/// Returns [-n, n], where n = √[Ai'(a)^2 + Bi'(a)^2] and a = inf(`x`),
/// which bounds |Ai'| and |Bi'| on `x`, or [-∞, +∞] if a = -∞.
///
/// Panics if `x.sup() > 0.0`.
fn airy_prime_envelope(x: Interval) -> Interval {
    let a = x.inf();
    assert!(x.sup() <= 0.0);
    if a == f64::NEG_INFINITY {
        return Interval::ENTIRE;
    }
    // Ai'(x)^2 + Bi'(x)^2 is decreasing on (-∞, 0], since its derivative is x (Ai(x)^2 + Bi(x)^2)',
    // and Ai(x)^2 + Bi(x)^2 is increasing.
    let (ai_prime, bi_prime) = arb_airy_ai_prime_bi_prime(i(a));
    let env = interval_set_ops::hypot(ai_prime, bi_prime).sup();
    interval!(-env, env).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::*;

    #[test]
    fn airy() {
        // Asserts [lo, hi] ⊆ f([a, b]) ⊆ [lo - tol, hi + tol].
        macro_rules! check {
            ($f:ident, [$a:expr, $b:expr] => [$lo:expr, $hi:expr], $tol:expr) => {{
                let x = TupperIntervalSet::from(dec_interval!($a, $b).unwrap());
                let y = x.$f();
                assert_eq!(y.len(), 1);
                let y = y.iter().next().unwrap().x;
                assert!(y.inf() <= $lo && $hi <= y.sup(), "{:?}", y);
                assert!($lo - $tol <= y.inf() && y.sup() <= $hi + $tol, "{:?}", y);
            }};
        }
        const INF: f64 = f64::INFINITY;
        const MAX: f64 = f64::MAX;

        check!(airy_ai, [0.0, 1.0] => [0.13529241631288141, 0.3550280538878173], 1e-15);
        check!(airy_ai, [0.0, 1e-3] => [0.35476923454317416, 0.3550280538878173], 1e-15);
        check!(airy_ai, [-0.5, INF] => [0.0, 0.47572809161053964], 1e-15);
        check!(airy_ai, [-INF, -10.0] => [-0.3131853909786818, 0.3065172938827772], 0.011);

        check!(airy_ai_prime, [0.0, 10.0] => [-0.2588194037928068, -3.520633676738923e-10], 1e-15);
        check!(airy_ai_prime, [-0.5, INF] => [-0.2588194037928068, 0.0], 1e-15);
        check!(airy_ai_prime, [-100.0, -50.0] => [-1.7834839315509237, 1.7820773977027804], 0.0021);
        check!(airy_ai_prime, [-10.0, 10.0] => [-0.9779228085694986, 0.9962650441327902], 0.026);

        check!(airy_bi, [-1.0, INF] => [0.1039973894969446, INF], 1e-15);
        check!(airy_bi, [-INF, 0.0] => [-0.4549443836396574, 0.6149266274460008], 1e-15);
        check!(airy_bi, [-INF, -10.0] => [-0.316934653707665, 0.3097259407690769], 0.008);
        check!(airy_bi, [100.0, 110.0] => [6.041223996670201e288, INF], 1e274);
        check!(airy_bi, [1e300, 1e300] => [MAX, INF], 0.0);
        check!(airy_bi, [1e300, INF] => [MAX, INF], 0.0);

        check!(airy_bi_prime, [-1.0, INF] => [0.44828835735382633, INF], 1e-15);
        check!(airy_bi_prime, [0.0, 1.0] => [0.44828835735382633, 0.9324359333927756], 1e-15);
        check!(airy_bi_prime, [-10.0, 10.0] => [-0.9632344301904239, 1429236134.4828658], 0.041);
        check!(airy_bi_prime, [1e300, INF] => [MAX, INF], 0.0);

        // Next to a zero, where Arb loses precision.
        check!(airy_ai, [-2.338107410459767, -2.338107410459767] => [2.7433193406662827e-17, 2.743319340666283e-17], 1e-32);

        // Around a maximum point, where Arb's ball is about 36 times as wide as the range.
        let y = TupperIntervalSet::from(dec_interval!(-2.4, -2.3).unwrap()).airy_ai_prime();
        let y = y.iter().next().unwrap().x;
        let inner = const_interval!(0.6980176015444418, 0.7012108227206915);
        assert!(inner.subset(y) && y.wid() <= 2.0 * inner.wid(), "{y:?}");
    }
}
