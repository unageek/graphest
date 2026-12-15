use super::*;

impl TupperIntervalSet {
    impl_arb_op!(airy_ai(x), {
        // The first zero of Ai', rounded toward +∞.
        const ARGMAX_RU: f64 = -1.018792971647471;
        airy_split(
            x,
            ARGMAX_RU,
            |x| arb_airy_ai(x).intersection(airy_envelope(x)),
            |a, b| {
                // Ai is positive and decreasing on [a'_1, +∞).
                let (ya, yb) = airy_endpoints(arb_airy_ai, a, b);
                interval!(yb.inf().max(0.0), ya.sup()).unwrap()
            },
        )
    });

    impl_arb_op!(airy_ai_prime(x), {
        // The first zero of Ai, rounded toward +∞.
        const ZERO_RU: f64 = -2.338107410459767;
        // Ai'(0), rounded toward -∞.
        const MIN_RD: f64 = -0.2588194037928068;
        airy_split(
            x,
            ZERO_RU,
            |x| airy_prime_osc(arb_airy_ai_prime(x), x),
            |a, b| {
                // Since Ai'' = x Ai and Ai > 0 on (a_1, +∞), Ai' is decreasing on [a_1, 0]
                // and increasing on [0, +∞), where it is negative and tends to 0.
                let (ya, yb) = airy_endpoints(arb_airy_ai_prime, a, b);
                let (inf, sup) = if a >= 0.0 {
                    (ya.inf(), yb.sup().min(0.0))
                } else if b <= 0.0 {
                    (yb.inf(), ya.sup())
                } else {
                    (MIN_RD, ya.sup().max(yb.sup().min(0.0)))
                };
                interval!(inf, sup).unwrap()
            },
        )
    });

    impl_arb_op!(airy_bi(x), {
        // The first zero of Bi', rounded toward +∞.
        const ARGMIN_RU: f64 = -2.294439682614123;
        // Bi(x) > f64::MAX for x ≥ 105.
        const X_OVERFLOW: f64 = 105.0;
        airy_split(
            x,
            ARGMIN_RU,
            |x| arb_airy_bi(x).intersection(airy_envelope(x)),
            |a, b| {
                // Bi is increasing on [b'_1, +∞).
                let (ya, yb) = airy_endpoints(arb_airy_bi, a, b);
                let inf = if a >= X_OVERFLOW { f64::MAX } else { ya.inf() };
                interval!(inf, yb.sup()).unwrap()
            },
        )
    });

    impl_arb_op!(airy_bi_prime(x), {
        // The first zero of Bi, rounded toward +∞.
        const ZERO_RU: f64 = -1.1737132227091278;
        // Bi'(0), rounded toward -∞.
        const MIN_RD: f64 = 0.44828835735382633;
        // Bi'(x) > f64::MAX for x ≥ 105.
        const X_OVERFLOW: f64 = 105.0;
        airy_split(
            x,
            ZERO_RU,
            |x| airy_prime_osc(arb_airy_bi_prime(x), x),
            |a, b| {
                // Since Bi'' = x Bi and Bi > 0 on (b_1, +∞), Bi' is decreasing on [b_1, 0]
                // and increasing on [0, +∞).
                let (ya, yb) = airy_endpoints(arb_airy_bi_prime, a, b);
                let (inf, sup) = if a >= 0.0 {
                    let inf = if a >= X_OVERFLOW { f64::MAX } else { ya.inf() };
                    (inf, yb.sup())
                } else if b <= 0.0 {
                    (yb.inf(), ya.sup())
                } else {
                    (MIN_RD, ya.sup().max(yb.sup()))
                };
                interval!(inf, sup).unwrap()
            },
        )
    });
}

arb_fn!(
    arb_airy_ai(x),
    arb_hypgeom_airy(x, null(), null(), null(), x, ARB_PREC),
    const_interval!(-0.419015478032564, 0.5356566560156999)
);

arb_fn!(
    arb_airy_ai_prime(x),
    arb_hypgeom_airy(null(), x, null(), null(), x, ARB_PREC),
    Interval::ENTIRE
);

arb_fn!(
    arb_airy_bi(x),
    arb_hypgeom_airy(null(), null(), x, null(), x, ARB_PREC),
    const_interval!(-0.4549443836396574, f64::INFINITY)
);

arb_fn!(
    arb_airy_bi_prime(x),
    arb_hypgeom_airy(null(), null(), null(), x, x, ARB_PREC),
    Interval::ENTIRE
);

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

/// Evaluates a function on `x` using `osc` on the part in (-∞, t] and `mono` on the part in [t, +∞).
///
/// `mono` is called with the finite lower bound and the upper bound of the part.
fn airy_split(
    x: Interval,
    t: f64,
    osc: impl Fn(Interval) -> Interval,
    mono: impl Fn(f64, f64) -> Interval,
) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if b <= t {
        osc(x)
    } else if a >= t {
        mono(a, b)
    } else {
        osc(interval!(a, t).unwrap()).convex_hull(mono(t, b))
    }
}

/// Returns enclosures of f(a) and f(b), evaluating f only once if a = b.
/// If b = +∞, [-∞, +∞] is returned in place of f(b).
fn airy_endpoints(f: fn(Interval) -> Interval, a: f64, b: f64) -> (Interval, Interval) {
    let ya = f(i(a));
    let yb = if b == a {
        ya
    } else if b == f64::INFINITY {
        Interval::ENTIRE
    } else {
        f(i(b))
    };
    (ya, yb)
}

/// Returns an upper bound of √[Ai(x)^2 + Bi(x)^2].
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

/// Given an enclosure `y` of Ai'(x) or Bi'(x), where `x.sup() ≤ 0`, returns a possibly tighter one.
fn airy_prime_osc(y: Interval, x: Interval) -> Interval {
    // The envelope costs an extra Arb call, so use it only if `y` exceeds
    // twice its asymptotic form π^(-1/2) (-x)^(1/4).
    if y.mag() > std::f64::consts::FRAC_2_SQRT_PI * (-x.inf()).sqrt().sqrt() {
        y.intersection(airy_prime_envelope(x))
    } else {
        y
    }
}

/// Returns √[Ai'(a)^2 + Bi'(a)^2], where a = inf(x), which bounds |Ai'| and |Bi'| on x.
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
    }
}
