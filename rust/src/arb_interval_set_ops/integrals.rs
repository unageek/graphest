use super::*;

// [-∞, Ci(π/2)], rounded outward.
pub(super) const CI_RANGE: Interval = const_interval!(f64::NEG_INFINITY, 0.47200065143956865);

// [Si(-π), Si(π)], rounded outward.
pub(super) const SI_RANGE: Interval = const_interval!(-1.8519370519824663, 1.8519370519824663);

impl TupperIntervalSet {
    impl_arb_op!(
        chi(x),
        {
            // Chi(x) > f64::MAX for x ≥ 718 (Chi(x) = f64::MAX at x ≈ 717.0496).
            const X_LIMIT: f64 = 718.0;
            let x = x.intersection(ZERO_TO_INF);
            let a = x.inf();
            let b = x.sup();
            if x == ZERO_TO_INF {
                Interval::ENTIRE
            } else if a == 0.0 {
                // [-∞, Chi(b)]
                interval!(f64::NEG_INFINITY, arb_chi_ru(i(b))).unwrap()
            } else if a >= X_LIMIT {
                const_interval!(f64::MAX, f64::INFINITY)
            } else if b == f64::INFINITY {
                // [Chi(a), +∞]
                interval!(arb_chi_rd(i(a)), f64::INFINITY).unwrap()
            } else if b - a <= 0.125 * a.min(1.0) {
                // Faster than two point evaluations and nearly as tight.
                arb_chi(x)
            } else {
                // [Chi(a), Chi(b)]
                interval!(arb_chi_rd(i(a)), arb_chi_ru(i(b))).unwrap()
            }
        },
        gt!(x, 0.0)
    );

    impl_arb_op!(
        ci(x),
        {
            let x = x.intersection(ZERO_TO_INF);
            let a = x.inf();
            let b = x.sup();
            let y = if let Some(cs) = first_pi_multiples(x, 0.5) {
                let mut inf = f64::INFINITY;
                let mut sup = f64::NEG_INFINITY;
                for y in [a, b]
                    .into_iter()
                    .filter(|&t| t > 0.0 && t < f64::INFINITY)
                    .dedup()
                    .map(|t| arb_ci(i(t)))
                {
                    inf = inf.min(y.inf());
                    sup = sup.max(y.sup());
                }
                if a == 0.0 {
                    inf = f64::NEG_INFINITY;
                }
                // Ci has local maxima at (2k + 1/2)π and local minima at (2k + 3/2)π,
                // where |Ci(x)| = f(x) decreases with k [DLMF 6.2.20, 6.7.13].
                for (k, c) in cs {
                    let y = eval_at_critical_point(arb_ci, c);
                    if k % 2.0 == 0.0 {
                        sup = sup.max(y.sup());
                    } else {
                        inf = inf.min(y.inf());
                    }
                }
                interval!(inf, sup).unwrap().intersection(CI_RANGE)
            } else {
                arb_ci(x)
            };
            y.intersection(ci_envelope(x))
        },
        gt!(x, 0.0)
    );

    impl_arb_op!(
        ei(x),
        {
            // The solution of Ei(x) = f64::MAX, rounded up.
            const OVERFLOW_X_RU: f64 = 716.3554905424518;
            // The zero of Ei, rounded up.
            const ZERO_RU: f64 = 0.3725074107813667;
            let a = x.inf();
            let b = x.sup();
            // Ei(x) < 0 for x < 0, whereas Arb's upper bound can be positive for x ≲ -10^40.
            let ei_neg_ru = |x: f64| arb_ei_ru(i(x)).min(0.0);
            if b <= 0.0 {
                // [Ei(b), Ei(a)]
                // When b = 0, inf(arb_ei([b, b])) = inf([-∞, +∞]) = -∞.
                let inf = arb_ei_rd(i(b));
                let sup = if a == f64::NEG_INFINITY {
                    0.0
                } else {
                    ei_neg_ru(a)
                };
                interval!(inf, sup).unwrap()
            } else if a >= 0.0 {
                // [Ei(a), Ei(b)]
                let inf = if a >= OVERFLOW_X_RU {
                    f64::MAX
                } else {
                    arb_ei_rd(i(a))
                };
                let sup = if b >= OVERFLOW_X_RU {
                    f64::INFINITY
                } else {
                    arb_ei_ru(i(b))
                };
                interval!(inf, sup).unwrap()
            } else {
                // [-∞, max(Ei(a), Ei(b))]
                let sup0 = if b >= ZERO_RU {
                    // Ei(a) < 0 < Ei(b).
                    f64::NEG_INFINITY
                } else if a == f64::NEG_INFINITY {
                    0.0
                } else {
                    ei_neg_ru(a)
                };
                let sup1 = if b >= OVERFLOW_X_RU {
                    f64::INFINITY
                } else {
                    arb_ei_ru(i(b))
                };
                interval!(f64::NEG_INFINITY, sup0.max(sup1)).unwrap()
            }
        },
        ne!(x, 0.0)
    );

    impl_arb_op!(
        li(x),
        {
            // The zero of li, rounded up.
            const ZERO_RU: f64 = 1.451369234883381;
            let x = x.intersection(ZERO_TO_INF);
            let a = x.inf();
            let b = x.sup();
            if b <= 1.0 {
                // [li(b), li(a)]
                interval!(arb_li_rd(i(b)), arb_li_ru(i(a))).unwrap()
            } else if a >= 1.0 {
                // [li(a), li(b)]
                let inf = arb_li_rd(i(a));
                let sup = if b == f64::INFINITY {
                    f64::INFINITY
                } else {
                    arb_li_ru(i(b))
                };
                interval!(inf, sup).unwrap()
            } else {
                // [-∞, max(li(a), li(b))]
                let sup0 = if b >= ZERO_RU {
                    // li(a) ≤ 0 < li(b).
                    f64::NEG_INFINITY
                } else {
                    arb_li_ru(i(a))
                };
                let sup1 = if b == f64::INFINITY {
                    f64::INFINITY
                } else {
                    arb_li_ru(i(b))
                };
                interval!(f64::NEG_INFINITY, sup0.max(sup1)).unwrap()
            }
        },
        ge!(x, 0.0) & ne!(x, 1.0)
    );

    impl_arb_op!(shi(x), {
        // Shi(x) > f64::MAX for x ≥ 718 (Shi(x) = f64::MAX at x ≈ 717.0496).
        const X_LIMIT: f64 = 718.0;
        let a = x.inf();
        let b = x.sup();
        let y = if x.is_entire() {
            x
        } else if a >= X_LIMIT {
            const_interval!(f64::MAX, f64::INFINITY)
        } else if b <= -X_LIMIT {
            const_interval!(f64::NEG_INFINITY, f64::MIN)
        } else if a == f64::NEG_INFINITY {
            // [-∞, Shi(b)]
            interval!(f64::NEG_INFINITY, arb_shi_ru(i(b))).unwrap()
        } else if b == f64::INFINITY {
            // [Shi(a), +∞]
            interval!(arb_shi_rd(i(a)), f64::INFINITY).unwrap()
        } else if b - a <= 0.125 {
            // Faster than two point evaluations and nearly as tight.
            arb_shi(x)
        } else {
            // [Shi(a), Shi(b)]
            interval!(arb_shi_rd(i(a)), arb_shi_ru(i(b))).unwrap()
        };
        // Shi is increasing, and Shi(0) = 0.
        clamp_increasing(a, b, y, 0.0, 0.0)
    });

    impl_arb_op!(si(x), {
        let a = x.inf();
        let b = x.sup();
        if a >= 0.0 {
            si_nonneg(a, b)
        } else if b <= 0.0 {
            -si_nonneg(-b, -a)
        } else {
            si_nonneg(0.0, b).convex_hull(-si_nonneg(0.0, -a))
        }
    });
}

arb_fn!(
    arb_chi(x),
    arb_hypgeom_chi(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_chi_rd,
    arb_chi_ru
);

arb_fn!(arb_ci(x), arb_hypgeom_ci(x, x, ARB_PREC), CI_RANGE);

arb_fn!(
    _arb_ei(x),
    arb_hypgeom_ei(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_ei_rd,
    arb_ei_ru
);

arb_fn!(
    _arb_li(x),
    arb_hypgeom_li(x, x, 0, ARB_PREC),
    Interval::ENTIRE,
    arb_li_rd,
    arb_li_ru
);

arb_fn!(
    arb_shi(x),
    arb_hypgeom_shi(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_shi_rd,
    arb_shi_ru
);

arb_fn!(arb_si(x), arb_hypgeom_si(x, x, ARB_PREC), SI_RANGE);

/// Returns an enclosure of Si on [a, b].
///
/// Panics if `a < 0.0`.
fn si_nonneg(a: f64, b: f64) -> Interval {
    assert!(a >= 0.0);
    let x = interval!(a, b).unwrap();
    let env = ci_envelope(x) + Interval::FRAC_PI_2;
    let Some(xs) = first_pi_multiples(x, 0.0) else {
        return arb_si(x).intersection(env);
    };
    let mut inf = f64::INFINITY;
    let mut sup = f64::NEG_INFINITY;
    for y in [a, b]
        .into_iter()
        .filter(|&t| t < f64::INFINITY)
        .dedup()
        .map(|t| arb_si(i(t)))
    {
        inf = inf.min(y.inf());
        sup = sup.max(y.sup());
    }
    // Si has local maxima at (2k + 1)π and local minima at (2k + 2)π,
    // where |Si(x) - π/2| = f(x) decreases with k [DLMF 6.2.19, 6.7.13].
    for (k, x) in xs.filter(|&(k, _)| k >= 1.0) {
        let y = eval_at_critical_point(arb_si, x);
        if k % 2.0 == 1.0 {
            sup = sup.max(y.sup());
        } else {
            inf = inf.min(y.inf());
        }
    }
    interval!(inf, sup)
        .unwrap()
        .intersection(SI_RANGE)
        .intersection(env)
}

/// Returns [-r, r], where r is an upper bound of √[Ci(x)^2 + si(x)^2] on `x`
/// and si(x) = Si(x) - π/2.
///
/// Panics if `x.inf() < 0.0`.
fn ci_envelope(x: Interval) -> Interval {
    let a = x.inf();
    assert!(a >= 0.0);
    if a == 0.0 {
        return Interval::ENTIRE;
    }
    // Ci(x)^2 + si(x)^2 = f(x)^2 + g(x)^2 [DLMF 6.2.19, 6.2.20],
    // where 0 < f(x) < 1/x and 0 < g(x) < 1/x^2 [DLMF 6.7.13, 6.7.14].
    let r = i(a).recip();
    let env = (r * (const_interval!(1.0, 1.0) + r.sqr()).sqrt()).sup();
    interval!(-env, env).unwrap()
}

/// Returns pairs `(k, Y)` of integers `k ≥ 0` and nonempty intervals `Y = x ∩ Z`,
/// where `Z` is an enclosure of (k + δ)π. The pairs include those for the first two points
/// of the form (k + δ)π in `x`.
///
/// Returns [`None`] if `x.inf()` is too large to locate the points.
fn first_pi_multiples(x: Interval, delta: f64) -> Option<impl Iterator<Item = (f64, Interval)>> {
    let t = i(x.inf()) / Interval::PI - i(delta);
    if t.wid() >= 1.0 {
        return None;
    }
    let k0 = t.inf().ceil().max(0.0);
    Some(
        (0..3)
            .map(move |j| {
                let k = k0 + j as f64;
                (k, ((i(k) + i(delta)) * Interval::PI).intersection(x))
            })
            .filter(|(_, y)| !y.is_empty()),
    )
}

/// Returns an enclosure of f(c), where c ∈ `x` and |f'(t)| ≤ |t - c|/t for all t ∈ `x`.
///
/// Panics if `x.inf() <= 0.0`.
fn eval_at_critical_point(f: fn(Interval) -> Interval, x: Interval) -> Interval {
    let a = i(x.inf());
    assert!(a.inf() > 0.0);
    // |f(c) - f(a)| ≤ ∫_a^c (c - t)/t dt ≤ (c - a)^2/(2a).
    let e = ((x - a).sqr() / a * ONE_HALF).sup();
    f(a) + interval!(-e, e).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks that `f(x)` is a single interval with decoration `d` that contains `y`
    /// and is contained in `y` widened by 4 ulps on each side.
    fn check_ci_si(
        f: fn(&TupperIntervalSet) -> TupperIntervalSet,
        x: Interval,
        y: Interval,
        d: Decoration,
    ) {
        let ys = f(&TupperIntervalSet::from(DecInterval::new(x)));
        let z = ys.iter().exactly_one().unwrap();
        let (mut a, mut b) = (y.inf(), y.sup());
        for _ in 0..4 {
            a = a.next_down();
            b = b.next_up();
        }
        assert!(
            a <= z.x.inf() && z.x.inf() <= y.inf() && y.sup() <= z.x.sup() && z.x.sup() <= b,
            "{:?}: {:?}",
            x,
            z.x
        );
        assert_eq!(z.d, d);
    }

    #[test]
    fn chi() {
        fn f(a: f64, b: f64) -> Interval {
            let x = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()));
            let y = x.chi().into_iter().exactly_one().unwrap();
            assert_eq!(y.d, Decoration::Dac);
            y.x
        }

        // `inner` is the exact range rounded outward to f64.
        let check = |y: Interval, inner: Interval, outer: Interval| {
            assert!(inner.subset(y) && y.subset(outer), "{y:?}");
        };

        check(
            f(1.0, 2.0),
            const_interval!(0.8378669409802082, 2.4526669226469147),
            const_interval!(0.83786694098, 2.45266692265),
        );
        check(
            f(1e-300, 1.0),
            const_interval!(-690.1983122333122, 0.8378669409802083),
            const_interval!(-690.19831224, 0.83786694099),
        );
        check(
            f(0.1, 10.0),
            const_interval!(-1.7228683861943337, 1246.1144860424545),
            const_interval!(-1.7228683862, 1246.1144861),
        );
        check(
            f(700.0, 710.0),
            const_interval!(7.254893680262804e300, 1.5754578441031007e305),
            const_interval!(7.2548936802e300, 1.5754578442e305),
        );
        check(
            f(1.0, 1.0078125),
            const_interval!(0.8378669409802082, 0.8499112118830858),
            const_interval!(0.8378, 0.85),
        );

        let overflow = const_interval!(f64::MAX, f64::INFINITY);
        assert_eq!(f(718.0, 718.0), overflow);
        assert_eq!(f(1e4, 1.001e4), overflow);
        assert_eq!(f(1e300, 1e300), overflow);
        assert_eq!(f(1e300, f64::INFINITY), overflow);
    }

    #[test]
    fn ci() {
        use Decoration::*;
        let f = TupperIntervalSet::ci;
        const INF: f64 = f64::INFINITY;
        // The ranges of Ci computed with mpmath and rounded outward.
        for (x, y, d) in [
            (
                const_interval!(0.0, 1.0),
                const_interval!(-INF, 0.33740392290096816),
                Trv,
            ),
            (
                const_interval!(1e-300, 1e-200),
                const_interval!(-690.1983122333122, -459.9398029339076),
                Dac,
            ),
            (
                const_interval!(1.0, 2.0),
                const_interval!(0.3374039229009681, 0.47200065143956865),
                Dac,
            ),
            (
                const_interval!(2.0, 3.0),
                const_interval!(0.11962978600800032, 0.42298082877486504),
                Dac,
            ),
            (
                const_interval!(4.7, 4.75),
                const_interval!(-0.19840756069235804, -0.19825827961239614),
                Dac,
            ),
            (
                const_interval!(4.0, INF),
                const_interval!(-0.19840756069235804, 0.12377227540325958),
                Dac,
            ),
            (
                const_interval!(10.0, 20.0),
                const_interval!(-0.08956402592847867, 0.07006507730931907),
                Dac,
            ),
            (
                const_interval!(2173.982072690537, 2173.982072690537),
                const_interval!(-2.3163870459116381e-7, -2.316387045911638e-7),
                Dac,
            ),
        ] {
            check_ci_si(f, x, y, d);
        }
        // Subsets of the ranges.
        for (x, y) in [
            (
                const_interval!(1e17, INF),
                const_interval!(-9.999999999999999e-18, 9.999999999999999e-18),
            ),
            (
                const_interval!(f64::MAX, INF),
                const_interval!(-5.562684646268003e-309, 5.562684646268003e-309),
            ),
        ] {
            check_ci_si(f, x, y, Dac);
        }
    }

    #[test]
    fn ei_li() {
        fn eval(f: fn(&TupperIntervalSet) -> TupperIntervalSet, a: f64, b: f64) -> Interval {
            let x = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()));
            let ys = f(&x);
            assert_eq!(ys.len(), 1);
            ys.iter().next().unwrap().x
        }

        // Whether `y` contains `[rd, ru]`.
        fn encloses(y: Interval, rd: f64, ru: f64) -> bool {
            y.inf() <= rd && y.sup() >= ru
        }

        assert!(eval(TupperIntervalSet::ei, -1e300, -1e299).sup() <= 0.0);

        let ei = TupperIntervalSet::ei;
        let li = TupperIntervalSet::li;
        let max_to_inf = const_interval!(f64::MAX, f64::INFINITY);

        // Ei(716.3554905424517) < f64::MAX
        let y = eval(ei, 716.3554905424517, 716.3554905424517);
        assert!(encloses(y, 1.79769313486215e308, 1.7976931348621503e308));
        // Ei(716.3554905424518) > f64::MAX
        assert_eq!(eval(ei, 716.3554905424518, 716.3554905424518), max_to_inf);
        assert_eq!(eval(ei, 1e40, 1e41), max_to_inf);
        assert_eq!(eval(ei, 1e40, f64::INFINITY), max_to_inf);
        let y = eval(ei, 700.0, 1e40);
        assert!(encloses(y, 1.4509787360525608e301, f64::INFINITY));
        assert!(y.inf() > 1.4509787360525e301);

        // Ei(0.3725074107813666) < 0 < Ei(0.3725074107813667)
        let y = eval(ei, 0.3725074107813666, 0.3725074107813666);
        assert!(encloses(y, -5.119698936555685e-17, -5.1196989365556847e-17));
        assert!(y.sup() < 0.0);
        let y = eval(ei, 0.3725074107813667, 0.3725074107813667);
        assert!(encloses(y, 1.650864314689701e-16, 1.6508643146897012e-16));
        assert!(y.inf() > 0.0);
        let y = eval(ei, -1.0, 0.3725074107813666);
        assert!(encloses(y, f64::NEG_INFINITY, -5.1196989365556847e-17));
        assert!(y.sup() < 0.0);
        let y = eval(ei, -1.0, 0.3725074107813667);
        assert!(encloses(y, f64::NEG_INFINITY, 1.6508643146897012e-16));
        assert!(y.sup() < 1e-15);

        // li(1.4513692348833809) < 0 < li(1.451369234883381)
        let y = eval(li, 1.4513692348833809, 1.4513692348833809);
        assert!(encloses(y, -4.664960632351544e-16, -4.664960632351543e-16));
        assert!(y.sup() < 0.0);
        let y = eval(li, 1.451369234883381, 1.451369234883381);
        assert!(encloses(y, 1.295849770299869e-16, 1.2958497702998693e-16));
        assert!(y.inf() > 0.0);
        let y = eval(li, 0.5, 1.4513692348833809);
        assert!(encloses(y, f64::NEG_INFINITY, -4.664960632351543e-16));
        assert!(y.sup() < 0.0);
        let y = eval(li, 0.5, 1.451369234883381);
        assert!(encloses(y, f64::NEG_INFINITY, 1.2958497702998693e-16));
        assert!(y.sup() < 1e-15);
    }

    #[test]
    fn shi() {
        fn f(a: f64, b: f64) -> Interval {
            let x = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()));
            let y = x.shi().into_iter().exactly_one().unwrap();
            assert_eq!(y.d, Decoration::Dac);
            y.x
        }

        // `inner` is the exact range rounded outward to f64.
        let check = |y: Interval, inner: Interval, outer: Interval| {
            assert!(inner.subset(y) && y.subset(outer), "{y:?}");
        };

        assert_eq!(f(0.0, 0.1).inf(), 0.0);
        assert_eq!(f(-0.1, 0.0).sup(), 0.0);

        check(
            f(-10.0, 10.0),
            const_interval!(-1246.1144901994235, 1246.1144901994235),
            const_interval!(-1246.1144902, 1246.1144902),
        );
        check(
            f(0.1, 10.0),
            const_interval!(0.100055572225057, 1246.1144901994235),
            const_interval!(0.10005557222, 1246.1144902),
        );
        check(
            f(-30.0, 30.0),
            const_interval!(-184486604703.63712, 184486604703.63712),
            const_interval!(-184486604703.64, 184486604703.64),
        );
        check(
            f(-710.0, -700.0),
            const_interval!(-1.5754578441031007e305, -7.254893680262804e300),
            const_interval!(-1.5754578442e305, -7.2548936802e300),
        );
        check(
            f(1.0, 1.0078125),
            const_interval!(1.0572508753757284, 1.0664433964493478),
            const_interval!(1.0557, 1.068),
        );

        let overflow = const_interval!(f64::MAX, f64::INFINITY);
        assert_eq!(f(1e4, 1.001e4), overflow);
        assert_eq!(f(1e300, 1e300), overflow);
        assert_eq!(f(1e300, f64::INFINITY), overflow);
        assert_eq!(f(-1.001e4, -1e4), -overflow);
        assert_eq!(f(-1e300, -1e300), -overflow);
        assert_eq!(f(f64::NEG_INFINITY, -1e300), -overflow);
    }

    #[test]
    fn si() {
        let f = TupperIntervalSet::si;
        const INF: f64 = f64::INFINITY;
        // The ranges of Si computed with mpmath and rounded outward.
        for (x, y) in [
            (
                const_interval!(-1.0, 1.0),
                const_interval!(-0.9460830703671831, 0.9460830703671831),
            ),
            (
                const_interval!(1.0, 2.0),
                const_interval!(0.946083070367183, 1.605412976802695),
            ),
            (
                const_interval!(3.1, 3.14),
                const_interval!(1.8516593076745198, 1.8519366481423114),
            ),
            (
                const_interval!(10.0, 20.0),
                const_interval!(1.4921612255844598, 1.6583475942188741),
            ),
            (
                const_interval!(-20.0, -10.0),
                const_interval!(-1.6583475942188741, -1.4921612255844598),
            ),
            (
                const_interval!(-INF, 1.0),
                const_interval!(-1.8519370519824663, 0.9460830703671831),
            ),
            (
                const_interval!(0.0, INF),
                const_interval!(0.0, 1.8519370519824663),
            ),
            (
                const_interval!(0.0, 4.0),
                const_interval!(0.0, 1.8519370519824663),
            ),
            (
                const_interval!(150.7964473723101, 150.7964473723101),
                const_interval!(1.5641654537779242, 1.5641654537779244),
            ),
            // The range π/2 ± 10^-17 is contained in `Interval::FRAC_PI_2`.
            (const_interval!(1e17, INF), Interval::FRAC_PI_2),
        ] {
            check_ci_si(f, x, y, Decoration::Dac);
        }
    }
}
