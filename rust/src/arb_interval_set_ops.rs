use crate::{
    interval_set::{BranchMap, Site, TupperInterval, TupperIntervalSet},
    interval_set_ops, Ternary,
};
use inari::{const_interval, interval, DecInterval, Decoration, Interval};
use itertools::Itertools;

macro_rules! ge {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from(($x.inf() >= $y, $x.sup() >= $y))
    }};
}

macro_rules! gt {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from(($x.inf() > $y, $x.sup() > $y))
    }};
}

macro_rules! le {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from(($x.sup() <= $y, $x.inf() <= $y))
    }};
}

macro_rules! lt {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from(($x.sup() < $y, $x.inf() < $y))
    }};
}

macro_rules! ne {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from((!$x.contains($y), $x != const_interval!($y, $y)))
    }};
}

macro_rules! impl_arb_op {
    ($op:ident($x:ident), $result:expr) => {
        impl_arb_op!($op($x), $result, Ternary::True);
    };

    ($op:ident($x:ident), $result:expr, $def:expr) => {
        pub fn $op(&self) -> Self {
            let mut rs = Self::new();
            for x in self {
                let $x = x.x;
                let def = $def;
                let y = if def.possibly_true() {
                    let dec = if def.certainly_true() {
                        // Assuming the restriction of f to x is continuous.
                        Decoration::Dac.min(x.d)
                    } else {
                        Decoration::Trv
                    };
                    DecInterval::set_dec($result, dec)
                } else {
                    // Lowers the decoration to Trv, since f is undefined on x.
                    DecInterval::EMPTY
                };
                rs.insert(TupperInterval::new(y, x.g));
            }
            rs.normalize(false);
            rs
        }
    };

    ($op:ident($x:ident, $y:ident), $result:expr, $def:expr) => {
        pub fn $op(&self, rhs: &Self) -> Self {
            let mut rs = Self::new();
            for x in self {
                for y in rhs {
                    if let Some(g) = x.g.union(y.g) {
                        let $x = x.x;
                        let $y = y.x;
                        let def = $def;
                        let z = if def.possibly_true() {
                            let dec = if def.certainly_true() {
                                // Assuming the restriction of f to x × y is continuous.
                                Decoration::Dac.min(x.d).min(y.d)
                            } else {
                                Decoration::Trv
                            };
                            DecInterval::set_dec($result, dec)
                        } else {
                            DecInterval::EMPTY
                        };
                        rs.insert(TupperInterval::new(z, g));
                    }
                }
            }
            rs.normalize(false);
            rs
        }
    };
}

fn i(x: f64) -> Interval {
    interval!(x, x).unwrap()
}

/// The precision in bits at which Arb evaluates functions.
const ARB_PREC: graphest_flint_sys::slong = 64;

// Arb's sin/cos return relatively wide intervals around extrema.
// In that case, we evaluate them at the endpoints instead.
const USE_ENDPOINTS_FOR_SIN_COS_ABOVE: f64 = 0.999999;

// Arb overestimates the range of a function on a wide ball, sometimes to [-∞, +∞].
// A monotone function is evaluated on the ball only if its width relative to the scale
// on which the function varies is at most this, and at the endpoints, which costs up to
// twice as much, otherwise. The range is then overestimated by a factor of at most 1.5.
const MAX_REL_WID_FOR_BALL: f64 = 0.5;

const FRAC_PI_2_RD: f64 = 1.5707963267948966; // π/2, rounded down.
const M_1_1_RU: f64 = 0.8966258919852895; // M₁(1) = √[J₁(1)^2 + Y₁(1)^2], rounded up.
const M_ONE_TO_ONE: Interval = const_interval!(-1.0, 1.0);
const N_INF_TO_ONE: Interval = const_interval!(f64::NEG_INFINITY, 1.0);
const N_INF_TO_ZERO: Interval = const_interval!(f64::NEG_INFINITY, 0.0);
const ONE_HALF: Interval = const_interval!(0.5, 0.5);
const ONE_TO_INF: Interval = const_interval!(1.0, f64::INFINITY);
const ZERO: Interval = const_interval!(0.0, 0.0);
const ZERO_TO_INF: Interval = const_interval!(0.0, f64::INFINITY);

impl TupperIntervalSet {
    // Mid-rad IA, which is used by Arb, cannot represent half-bounded intervals.
    // So we need to handle such inputs and unbounded functions explicitly.

    impl_arb_op!(
        acos(x),
        if x.interior(M_ONE_TO_ONE) && x.wid() <= MAX_REL_WID_FOR_BALL * (1.0 - x.mag()) {
            // acos(x) = atan2(√(1 - x²), x).
            arb_acos(x).intersection(atan2_quadrant_range(ZERO_TO_INF, x))
        } else {
            x.acos()
        },
        ge!(x, -1.0) & le!(x, 1.0)
    );

    impl_arb_op!(
        acosh(x),
        {
            let x = x.intersection(ONE_TO_INF);
            let a = x.inf();
            let b = x.sup();
            if x.wid() <= MAX_REL_WID_FOR_BALL * (a - 1.0) {
                arb_acosh(x)
            } else {
                // acosh is increasing.
                let sup = if b == f64::INFINITY {
                    b
                } else {
                    arb_acosh(i(b)).sup()
                };
                interval!(arb_acosh(i(a)).inf(), sup).unwrap()
            }
        },
        ge!(x, 1.0)
    );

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

    impl_arb_op!(
        asin(x),
        if x.interior(M_ONE_TO_ONE) && x.wid() <= MAX_REL_WID_FOR_BALL * (1.0 - x.mag()) {
            // asin(x) has the same sign as x.
            arb_asin(x).intersection(sign_range(x))
        } else {
            x.asin()
        },
        ge!(x, -1.0) & le!(x, 1.0)
    );

    impl_arb_op!(asinh(x), {
        let a = x.inf();
        let b = x.sup();
        let y = if x.is_common_interval() && x.wid() <= MAX_REL_WID_FOR_BALL * x.mag().max(1.0) {
            arb_asinh(x)
        } else {
            // asinh is increasing.
            let inf = if a == f64::NEG_INFINITY {
                a
            } else {
                arb_asinh(i(a)).inf()
            };
            let sup = if b == f64::INFINITY {
                b
            } else {
                arb_asinh(i(b)).sup()
            };
            interval!(inf, sup).unwrap()
        };
        // asinh(x) lies between 0 and x, since asinh(0) = 0 and 0 < asinh'(x) ≤ 1.
        y.intersection(x.convex_hull(ZERO))
    });

    impl_arb_op!(
        atan(x),
        if x.is_common_interval() {
            // atan(x) has the same sign as x.
            arb_atan(x).intersection(sign_range(x))
        } else {
            x.atan()
        }
    );

    pub fn atan2(&self, rhs: &Self, site: Option<Site>) -> Self {
        if self.iter().all(|x| x.x.is_common_interval())
            && rhs.iter().all(|x| x.x.is_common_interval())
            && self
                .iter()
                .cartesian_product(rhs.iter())
                .filter(|(x, y)| x.g.union(y.g).is_some())
                .all(|(y, x)| x.x.inf() > 0.0 || !y.x.contains(0.0))
        {
            let mut rs = Self::new();
            for x in self {
                for y in rhs {
                    if let Some(g) = x.g.union(y.g) {
                        let (y, x) = (x, y);
                        let dec = Decoration::Com.min(x.d).min(y.d);
                        let z = atan2_corners(y.x, x.x);
                        rs.insert(TupperInterval::new(DecInterval::set_dec(z, dec), g));
                    }
                }
            }
            rs.normalize(false);
            rs
        } else {
            self.atan2_impl(rhs, site)
        }
    }

    impl_arb_op!(
        atanh(x),
        if x.interior(M_ONE_TO_ONE) {
            let a = x.inf();
            let b = x.sup();
            let y = if x.wid() <= MAX_REL_WID_FOR_BALL * (1.0 - x.mag()) {
                arb_atanh_accurate(x)
            } else {
                // atanh is increasing.
                interval!(
                    arb_atanh_accurate(i(a)).inf(),
                    arb_atanh_accurate(i(b)).sup()
                )
                .unwrap()
            };
            // atanh(x) has the same sign as x.
            if a >= 0.0 {
                y.intersection(ZERO_TO_INF)
            } else if b <= 0.0 {
                y.intersection(N_INF_TO_ZERO)
            } else {
                y
            }
        } else {
            x.atanh()
        },
        gt!(x, -1.0) & lt!(x, 1.0)
    );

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

    impl_arb_op!(cos(x), {
        let y = arb_cos(x);
        if y.abs().inf() > USE_ENDPOINTS_FOR_SIN_COS_ABOVE && !x.is_singleton() {
            cos_from_endpoints(x)
        } else {
            y
        }
    });

    impl_arb_op!(cosh(x), {
        let a = x.inf();
        let b = x.sup();
        // cosh is decreasing on (-∞, 0] and increasing on [0, ∞), and cosh(0) = 1.
        if a <= 0.0 && b >= 0.0 {
            interval!(1.0, cosh_ru(b.max(-a))).unwrap()
        } else if a > -SINH_OVERFLOW_X
            && b < SINH_OVERFLOW_X
            && exp_ball_is_tight(a, b)
            // Arb bounds the variation over the ball by the radius times cosh(x) instead of |sinh(x)|,
            // which overestimates it by the factor coth|x|, at most coth(1) < 1.5 for |x| ≥ 1.
            && (a == b || x.mig() >= 1.0)
        {
            arb_cosh(x)
        } else if a > 0.0 {
            interval!(cosh_rd(a), cosh_ru(b)).unwrap()
        } else {
            interval!(cosh_rd(b), cosh_ru(a)).unwrap()
        }
    });

    pub fn digamma(&self, site: Option<Site>) -> Self {
        self.digamma_impl(arb_digamma_point, site)
    }

    impl_arb_op!(
        ei(x),
        {
            // The solution of Ei(x) = f64::MAX, rounded up.
            const OVERFLOW_X_RU: f64 = 716.3554905424518;
            // The zero of Ei, rounded up.
            const ZERO_RU: f64 = 0.3725074107813667;
            let a = x.inf();
            let b = x.sup();
            if b <= 0.0 {
                // [Ei(b), Ei(a)]
                // When b = 0, inf(arb_ei([b, b])) = inf([-∞, +∞]) = -∞.
                let inf = arb_ei_rd(i(b));
                let sup = if a == f64::NEG_INFINITY {
                    0.0
                } else {
                    arb_ei_ru(i(a))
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
                    arb_ei_ru(i(a))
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
        {
            // E(φ, m) is increasing in φ, since ∂E/∂φ = √(1 - m sin²φ) ≥ 0, and decreasing
            // (resp. increasing) in m for φ ≥ 0 (resp. φ ≤ 0),
            // since ∂E/∂m = -∫₀^φ sin²θ/(2√(1 - m sin²θ)) dθ.
            let m = m.intersection(N_INF_TO_ONE);
            let a = phi.inf();
            let b = phi.sup();
            let c = m.inf();
            let d = m.sup();
            if a == b && c == d {
                elliptic_e_inc_point(a, c)
            } else {
                let inf = elliptic_e_inc_point(a, if a >= 0.0 { d } else { c }).inf();
                let sup = elliptic_e_inc_point(b, if b >= 0.0 { c } else { d }).sup();
                interval!(inf, sup).unwrap()
            }
        },
        le!(m, 1.0)
    );

    impl_arb_op!(
        elliptic_f(phi, m),
        {
            // F(φ, m) is increasing in φ, since ∂F/∂φ = 1/√(1 - m sin²φ) > 0, and increasing
            // (resp. decreasing) in m for φ ≥ 0 (resp. φ ≤ 0),
            // since ∂F/∂m = ∫₀^φ sin²θ/(2(1 - m sin²θ)^(3/2)) dθ.
            let m = m.intersection(N_INF_TO_ONE);
            let a = phi.inf();
            let b = phi.sup();
            let c = m.inf();
            let d = m.sup();
            if a == b && c == d {
                elliptic_f_point(a, c)
            } else {
                let inf = elliptic_f_point(a, if a >= 0.0 { c } else { d }).inf();
                let sup = elliptic_f_point(b, if b >= 0.0 { d } else { c }).sup();
                interval!(inf, sup).unwrap()
            }
        },
        // F(φ, 1) = tanh⁻¹(sin φ) for |φ| < π/2, and F(φ, m) → ±∞ as m → 1⁻ for |φ| ≥ π/2.
        lt!(m, 1.0) | le!(m, 1.0) & le!(phi.abs(), FRAC_PI_2_RD)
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

    impl_arb_op!(
        erf(x),
        if erf_ball_is_tight(x) {
            arb_erf(x)
        } else {
            // erf is increasing.
            let a = x.inf();
            let b = x.sup();
            let inf = if a == f64::NEG_INFINITY {
                -1.0
            } else {
                arb_erf_rd(i(a))
            };
            let sup = if b == f64::INFINITY {
                1.0
            } else {
                arb_erf_ru(i(b))
            };
            interval!(inf, sup).unwrap()
        }
    );

    impl_arb_op!(
        erfc(x),
        if erf_ball_is_tight(x) {
            arb_erfc(x)
        } else {
            // erfc is decreasing.
            let a = x.inf();
            let b = x.sup();
            let inf = if b == f64::INFINITY {
                0.0
            } else {
                arb_erfc_rd(i(b))
            };
            let sup = if a == f64::NEG_INFINITY {
                2.0
            } else {
                arb_erfc_ru(i(a))
            };
            interval!(inf, sup).unwrap()
        }
    );

    impl_arb_op!(erfi(x), {
        // erfi(x) > f64::MAX ⟺ x > 26.714033109640936…
        const X_LIMIT: f64 = 27.0;
        let a = x.inf();
        let b = x.sup();
        if a > -X_LIMIT && b < X_LIMIT && erf_ball_is_tight(x) {
            arb_erfi(x)
        } else {
            // erfi is increasing.
            let inf = if a <= -X_LIMIT {
                f64::NEG_INFINITY
            } else if a >= X_LIMIT {
                f64::MAX
            } else {
                arb_erfi_rd(i(a))
            };
            let sup = if b <= -X_LIMIT {
                f64::MIN
            } else if b >= X_LIMIT {
                f64::INFINITY
            } else {
                arb_erfi_ru(i(b))
            };
            interval!(inf, sup).unwrap()
        }
    });

    impl_arb_op!(exp(x), {
        let a = x.inf();
        let b = x.sup();
        // exp is increasing, and exp(0) = 1.
        let y = if a > EXP_UNDERFLOW_X && b < EXP_OVERFLOW_X && exp_ball_is_tight(a, b) {
            arb_exp(x)
        } else {
            interval!(exp_rd(a), exp_ru(b)).unwrap()
        };
        clamp_increasing(a, b, y, 0.0, 1.0)
    });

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

    impl_arb_op!(fresnel_c(x), fresnel(x, arb_fresnel_c_accurate, 1));

    impl_arb_op!(fresnel_s(x), fresnel(x, arb_fresnel_s_accurate, 2));

    pub fn gamma(&self, site: Option<Site>) -> Self {
        if self.iter().all(|x| {
            let a = x.x.inf();
            let b = x.x.sup();
            b < 0.0 && a.ceil() > b.floor() || a > 0.0
        }) {
            let mut rs = Self::new();
            for x in self {
                let dec = Decoration::Com.min(x.d);
                let y = gamma_off_poles(x.x);
                rs.insert(TupperInterval::new(DecInterval::set_dec(y, dec), x.g));
            }
            rs.normalize(false);
            rs
        } else {
            self.gamma_impl(site)
        }
    }

    impl_arb_op!(
        gamma_inc(s, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(s),
            x,
            gamma_inc_value,
            gamma_inc_domain
        ),
        domain_over_kinds(GammaIncParamKind::possible_kinds(s), x, gamma_inc_domain)
    );

    impl_arb_op!(
        gamma_inc_lower(s, x),
        eval_over_kinds(
            GammaIncParamKind::possible_kinds(s),
            x,
            gamma_inc_lower_value,
            gamma_inc_lower_domain
        ),
        domain_over_kinds(
            GammaIncParamKind::possible_kinds(s),
            x,
            gamma_inc_lower_domain
        )
    );

    impl_arb_op!(
        inverse_erf(x),
        {
            let a = x.inf().max(-1.0);
            let b = x.sup().min(1.0);
            if a == b {
                arb_erfinv(x)
            } else {
                let inf = if a == -1.0 {
                    f64::NEG_INFINITY
                } else {
                    arb_erfinv_rd(i(a))
                };
                let sup = if b == 1.0 {
                    f64::INFINITY
                } else {
                    arb_erfinv_ru(i(b))
                };
                interval!(inf, sup).unwrap()
            }
        },
        gt!(x, -1.0) & lt!(x, 1.0)
    );

    impl_arb_op!(
        inverse_erfc(x),
        {
            let a = x.inf().max(0.0);
            let b = x.sup().min(2.0);
            if a == b {
                arb_erfcinv(x)
            } else {
                let inf = if b == 2.0 {
                    f64::NEG_INFINITY
                } else {
                    arb_erfcinv_rd(i(b))
                };
                let sup = if a == 0.0 {
                    f64::INFINITY
                } else {
                    arb_erfcinv_ru(i(a))
                };
                interval!(inf, sup).unwrap()
            }
        },
        gt!(x, 0.0) & lt!(x, 2.0)
    );

    pub fn lambert_w(&self, rhs: &Self) -> Self {
        const FRAC_M_ONE_E_RD: f64 = -0.36787944117144233;
        const FRAC_M_ONE_E_RU: f64 = -0.3678794411714423;
        let k = self.to_f64();
        let principal = if k == Some(0.0) {
            true
        } else if k == Some(-1.0) {
            false
        } else {
            panic!("`k` must be either 0 or -1 in `W(k, x)`");
        };
        let mut rs = Self::new();
        for k in self {
            for x in rhs {
                if let Some(g) = k.g.union(x.g) {
                    let a = x.x.inf();
                    let b = x.x.sup();
                    let dec = if a >= FRAC_M_ONE_E_RU && (principal || b < 0.0) {
                        Decoration::Com.min(k.d).min(x.d)
                    } else {
                        Decoration::Trv
                    };
                    // W_0 is increasing on [-1/e, ∞) and W_{-1} is decreasing on [-1/e, 0),
                    // with W_0(-1/e) = W_{-1}(-1/e) = -1.
                    let y = if b <= FRAC_M_ONE_E_RD || (!principal && a >= 0.0) {
                        Interval::EMPTY
                    } else if a == b {
                        if principal {
                            arb_lambert_w_0(i(a))
                        } else {
                            arb_lambert_w_m1(i(a))
                        }
                    } else if principal {
                        let inf = if a <= FRAC_M_ONE_E_RD {
                            -1.0
                        } else {
                            arb_lambert_w_0_rd(i(a))
                        };
                        let sup = if b == f64::INFINITY {
                            f64::INFINITY
                        } else {
                            arb_lambert_w_0_ru(i(b))
                        };
                        interval!(inf, sup).unwrap()
                    } else {
                        let inf = if b >= 0.0 {
                            f64::NEG_INFINITY
                        } else {
                            arb_lambert_w_m1_rd(i(b))
                        };
                        let sup = if a <= FRAC_M_ONE_E_RD {
                            -1.0
                        } else {
                            arb_lambert_w_m1_ru(i(a))
                        };
                        interval!(inf, sup).unwrap()
                    };
                    rs.insert(TupperInterval::new(DecInterval::set_dec(y, dec), g));
                }
            }
        }
        rs.normalize(false);
        rs
    }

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

    impl_arb_op!(ln(x), ln(x), gt!(x, 0.0));

    impl_arb_op!(
        ln_gamma(x),
        {
            const ARGMIN_RD: f64 = 1.4616321449683622;
            const ARGMIN_RU: f64 = 1.4616321449683625;
            // min_{x > 0} ln Γ(x), rounded down.
            const MIN_RD: f64 = -0.12148629053584961;
            let a = x.inf();
            let b = x.sup();
            let ru = |x: f64| {
                if x <= 0.0 || x == f64::INFINITY {
                    f64::INFINITY
                } else {
                    arb_ln_gamma_ru(i(x))
                }
            };
            if a == b {
                arb_ln_gamma(x)
            } else if b <= ARGMIN_RD {
                interval!(arb_ln_gamma_rd(i(b)), ru(a)).unwrap()
            } else if a >= ARGMIN_RU {
                interval!(arb_ln_gamma_rd(i(a)), ru(b)).unwrap()
            } else {
                let sup = if a <= 0.0 {
                    f64::INFINITY
                } else {
                    ru(a).max(ru(b))
                };
                interval!(MIN_RD, sup).unwrap()
            }
        },
        gt!(x, 0.0)
    );

    impl_arb_op!(
        polylog(n, x),
        {
            // Liₙ is increasing on (-∞, 1]: Liₙ(x) = x/Γ(n) ∫₀^∞ tⁿ⁻¹/(eᵗ - x) dt (DLMF 25.12.11),
            // where d/dx x/(eᵗ - x) = eᵗ/(eᵗ - x)² > 0.
            let n = n.inf();
            let x = x.intersection(N_INF_TO_ONE);
            let a = x.inf();
            let b = x.sup();
            let y = if a == b {
                arb_polylog(n, a)
            } else {
                // The ball is much looser than the endpoints, even when it is narrow.
                let inf = if a == f64::NEG_INFINITY {
                    a
                } else {
                    arb_polylog(n, a).inf()
                };
                let sup = if b == 1.0 && n <= 1.0 {
                    // Liₙ(x) → +∞ as x → 1⁻.
                    f64::INFINITY
                } else {
                    arb_polylog(n, b).sup()
                };
                interval!(inf, sup).unwrap()
            };
            // Liₙ(0) = 0.
            clamp_increasing(a, b, y, 0.0, 0.0)
        },
        {
            assert!(
                n.is_singleton()
                    && n.inf() > 0.0
                    && n.inf() < (1u64 << 63) as f64
                    && n.inf() % 0.5 == 0.0,
                "`n` must be a positive integer or a half-integer in `Li(n, x)`"
            );
            if n.inf() > 1.0 {
                le!(x, 1.0)
            } else {
                lt!(x, 1.0)
            }
        }
    );

    pub fn pow(&self, rhs: &Self, site: Option<Site>) -> Self {
        if self.iter().all(|x| {
            let a = x.x.inf();
            let b = x.x.sup();
            a > 0.0 && b < f64::INFINITY
        }) && rhs.iter().all(|y| y.x.is_common_interval())
        {
            self.pow_common(rhs)
        } else {
            self.pow_impl(rhs, site)
        }
    }

    pub fn pow_rational(&self, rhs: &Self, site: Option<Site>) -> Self {
        if self.iter().all(|x| {
            let a = x.x.inf();
            let b = x.x.sup();
            a > 0.0 && b < f64::INFINITY
        }) && rhs.iter().all(|y| y.x.is_common_interval())
        {
            self.pow_common(rhs)
        } else {
            self.pow_rational_impl(rhs, site)
        }
    }

    fn pow_common(&self, rhs: &Self) -> Self {
        let mut rs = Self::new();
        for x in self {
            for y in rhs {
                if let Some(g) = x.g.union(y.g) {
                    let dec = Decoration::Com.min(x.d).min(y.d);
                    let z = Self::pow_positive(x.x, y.x);
                    rs.insert(TupperInterval::new(DecInterval::set_dec(z, dec), g));
                }
            }
        }
        rs.normalize(false);
        rs
    }

    /// Returns an enclosure of x^y.
    ///
    /// Precondition: x ⊆ (0, +∞) and y is bounded.
    fn pow_positive(x: Interval, y: Interval) -> Interval {
        let a = x.inf();
        let b = x.sup();
        let c = y.inf();
        let d = y.sup();
        if b - a <= a / 64.0 && d - c <= 1.0 / 64.0 {
            // For such narrow boxes, Arb is nearly as tight as evaluating at the corners.
            return arb_pow(x, y);
        }
        // For wider boxes, Arb can be much wider, e.g., [0, +∞] for [1e-12, 1]^[2, 3],
        // whose range is [1e-36, 1]. Instead, evaluate x^y = exp(y ln(x)) at the corners
        // where y ln(x), a bilinear function of (ln(x), y), takes its extrema.
        let rd = |x: f64, y: f64| arb_pow_rd(i(x), i(y));
        let ru = |x: f64, y: f64| arb_pow_ru(i(x), i(y));
        if d <= 0.0 {
            if b <= 1.0 {
                interval!(rd(b, d), ru(a, c))
            } else if a >= 1.0 {
                interval!(rd(b, c), ru(a, d))
            } else {
                interval!(rd(b, c), ru(a, c))
            }
        } else if c >= 0.0 {
            if b <= 1.0 {
                interval!(rd(a, d), ru(b, c))
            } else if a >= 1.0 {
                interval!(rd(a, c), ru(b, d))
            } else {
                interval!(rd(a, d), ru(b, d))
            }
        } else {
            interval!(rd(a, d).min(rd(b, c)), ru(a, c).max(ru(b, d)))
        }
        .unwrap()
    }

    impl_arb_op!(shi(x), {
        // Shi(x) > f64::MAX for x ≥ 718 (Shi(x) = f64::MAX at x ≈ 717.0496).
        const X_LIMIT: f64 = 718.0;
        let a = x.inf();
        let b = x.sup();
        if x.is_entire() {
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
        }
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

    impl_arb_op!(sin(x), {
        let y = arb_sin(x);
        if y.abs().inf() > USE_ENDPOINTS_FOR_SIN_COS_ABOVE && !x.is_singleton() {
            sin_from_endpoints(x)
        } else {
            y
        }
    });

    impl_arb_op!(sinc(x), sinc(x));

    pub fn re_ln(&self, rhs: &Self) -> Self {
        self.re_ln_impl(rhs, ln)
    }

    pub fn re_sinc(&self, im_xs: &Self) -> Self {
        self.complex_part(
            im_xs,
            |x, y| [complex_sinc(x, y).0, Interval::EMPTY],
            |_, _| true,
        )
    }

    pub fn im_sinc(&self, im_xs: &Self) -> Self {
        self.complex_part(
            im_xs,
            |x, y| [complex_sinc(x, y).1, Interval::EMPTY],
            |_, _| true,
        )
    }

    impl_arb_op!(sinh(x), {
        let a = x.inf();
        let b = x.sup();
        // sinh is increasing, and sinh(0) = 0.
        let y = if a > -SINH_OVERFLOW_X && b < SINH_OVERFLOW_X && exp_ball_is_tight(a, b) {
            arb_sinh(x)
        } else {
            interval!(sinh_rd(a), sinh_ru(b)).unwrap()
        };
        clamp_increasing(a, b, y, 0.0, 0.0)
    });

    pub fn tan(&self, site: Option<Site>) -> Self {
        if self.iter().all(|x| {
            let a = x.x.inf();
            let b = x.x.sup();
            let q_nowrap = (x.x / Interval::FRAC_PI_2).floor();
            let qa = q_nowrap.inf();
            let qb = q_nowrap.sup();
            let n = if a == b { 0.0 } else { qb - qa };
            let q = qa.rem_euclid(2.0);
            q == 0.0 && n < 1.0 || q == 1.0 && n < 2.0
        }) {
            let mut rs = Self::new();
            for x in self {
                let dec = Decoration::Dac.min(x.d);
                let y = arb_tan(x.x);
                // Arb's enclosure can be unbounded if an endpoint of `x.x` is close to a pole.
                let y = if y.is_common_interval() { y } else { x.x.tan() };
                rs.insert(TupperInterval::new(DecInterval::set_dec(y, dec), x.g));
            }
            rs.normalize(false);
            rs
        } else {
            self.tan_impl(site)
        }
    }

    impl_arb_op!(
        tanh(x),
        if x.is_common_interval() {
            let a = x.inf();
            let b = x.sup();
            // Measured: the ball is at most 1.34 times as wide as the range.
            let y = if b - a <= 1.0 / 16.0 {
                arb_tanh(x)
            } else {
                interval!(arb_tanh_rd(i(a)), arb_tanh_ru(i(b))).unwrap()
            };
            // tanh is increasing, and tanh(0) = 0.
            clamp_increasing(a, b, y, 0.0, 0.0)
        } else {
            x.tanh()
        }
    );

    pub fn zeta(&self) -> Self {
        let mut rs = Self::new();
        for x in self {
            let dec = if x.x.sup() < 1.0 || x.x.inf() > 1.0 {
                Decoration::Dac.min(x.d)
            } else {
                Decoration::Trv
            };
            rs.insert_pieces(zeta_pieces(x.x), dec, x.g);
        }
        rs.normalize(false);
        rs
    }

    pub fn re_zeta(&self, im_xs: &Self) -> Self {
        self.complex_part(im_xs, |x, y| complex_zeta(x, y).0, zeta_is_continuous)
    }

    pub fn im_zeta(&self, im_xs: &Self) -> Self {
        self.complex_part(
            im_xs,
            |x, y| [complex_zeta(x, y).1, Interval::EMPTY],
            zeta_is_continuous,
        )
    }

    /// Evaluates a part of a complex function f(z) on each z = x + i y,
    /// where x and y are from `self` and `im_xs`, respectively.
    ///
    /// - `f(x, y)` must return enclosures of the part of f(x + i y), which may be empty.
    /// - `continuous(x, y)` must return `false` unless f is defined and continuous on x + i y.
    fn complex_part(
        &self,
        im_xs: &Self,
        f: impl Fn(Interval, Interval) -> [Interval; 2],
        continuous: impl Fn(Interval, Interval) -> bool,
    ) -> Self {
        let mut rs = Self::new();
        for re_x in self {
            for im_x in im_xs {
                if let Some(g) = re_x.g.union(im_x.g) {
                    let dec = if continuous(re_x.x, im_x.x) {
                        Decoration::Com.min(re_x.d).min(im_x.d)
                    } else {
                        Decoration::Trv
                    };
                    rs.insert_pieces(f(re_x.x, im_x.x), dec, g);
                }
            }
        }
        rs.normalize(false);
        rs
    }

    /// Inserts the nonempty intervals in `ys` with the decoration `d`, or an empty interval
    /// if all of them are empty, i.e., the function is undefined, to lower the decoration to Trv.
    fn insert_pieces(&mut self, ys: [Interval; 2], d: Decoration, g: BranchMap) {
        if ys.iter().all(|y| y.is_empty()) {
            self.insert(TupperInterval::new(DecInterval::EMPTY, g));
        }
        for y in ys {
            if !y.is_empty() {
                self.insert(TupperInterval::new(DecInterval::set_dec(y, d), g));
            }
        }
    }
}

// Real functions

macro_rules! arb_fn {
    (@body($x:ident $(,$y:ident)*), $arb_f:ident($($args:expr),*), $range:expr) => {{
        use crate::arb::Arb;
        let mut $x = Arb::from_interval($x);
        $(let mut $y = Arb::from_interval($y);)*
        unsafe {
            #[allow(unused_imports)]
            use std::ptr::null_mut as null;
            let $x = $x.as_mut_ptr();
            $(let $y = $y.as_mut_ptr();)*
            graphest_flint_sys::$arb_f($($args),*);
        }
        $x
    }};

    ($f:ident($x:ident $(,$y:ident)*), $arb_f:ident($($args:expr),*), $range:expr) => {
        fn $f($x: Interval, $($y: Interval,)*) -> Interval {
            arb_fn!(@body($x $(,$y)*), $arb_f($($args),*), $range)
                .to_interval().intersection($range)
        }
    };

    ($f:ident($x:ident $(,$y:ident)*), $arb_f:ident($($args:expr),*), $range:expr, $f_rd:ident, $f_ru:ident) => {
        arb_fn!($f($x $(,$y)*), $arb_f($($args),*), $range);

        fn $f_rd($x: Interval, $($y: Interval,)*) -> f64 {
            arb_fn!(@body($x $(,$y)*), $arb_f($($args),*), $range)
                .inf().max($range.inf())
        }

        fn $f_ru($x: Interval, $($y: Interval,)*) -> f64 {
            arb_fn!(@body($x $(,$y)*), $arb_f($($args),*), $range)
                .sup().min($range.sup())
        }
    }
}

macro_rules! acb_fn_reals {
    (@body($x:ident $(,$y:ident)*), $acb_f:ident($($args:expr),*), $range:expr) => {{
        use crate::arb::{Acb, Arb};
        let mut $x = Acb::from(Arb::from_interval($x));
        $(let mut $y = Acb::from(Arb::from_interval($y));)*
        unsafe {
            #[allow(unused_imports)]
            use std::ptr::null_mut as null;
            let $x = $x.as_mut_ptr();
            $(let $y = $y.as_mut_ptr();)*
            graphest_flint_sys::$acb_f($($args),*);
        }
        $x
    }};

    ($f:ident($x:ident $(,$y:ident)*), $acb_f:ident($($args:expr),*), $range:expr) => {
        fn $f($x: Interval, $($y: Interval,)*) -> Interval {
            acb_fn_reals!(@body($x $(,$y)*), $acb_f($($args),*), $range)
                .real().to_interval().intersection($range)
        }
    };

    ($f:ident($x:ident $(,$y:ident)*), $acb_f:ident($($args:expr),*), $range:expr, $f_rd:ident, $f_ru:ident) => {
        acb_fn_reals!($f($x $(,$y)*), $acb_f($($args),*), $range);

        fn $f_rd($x: Interval, $($y: Interval,)*) -> f64 {
            acb_fn_reals!(@body($x $(,$y)*), $acb_f($($args),*), $range)
                .real().inf().max($range.inf())
        }

        fn $f_ru($x: Interval, $($y: Interval,)*) -> f64 {
            acb_fn_reals!(@body($x $(,$y)*), $acb_f($($args),*), $range)
                .real().sup().min($range.sup())
        }
    }
}

arb_fn!(
    arb_acos(x),
    arb_acos(x, x, ARB_PREC),
    const_interval!(0.0, 3.1415926535897936) // [0, π]
);
arb_fn!(arb_acosh(x), arb_acosh(x, x, ARB_PREC), ZERO_TO_INF);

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

arb_fn!(
    arb_asin(x),
    arb_asin(x, x, ARB_PREC),
    const_interval!(-1.5707963267948968, 1.5707963267948968) // [-π/2, π/2]
);
arb_fn!(arb_asinh(x), arb_asinh(x, x, ARB_PREC), Interval::ENTIRE);
arb_fn!(
    arb_atan(x),
    arb_atan(x, x, ARB_PREC),
    const_interval!(-1.5707963267948968, 1.5707963267948968) // [-π/2, π/2]
);
arb_fn!(
    arb_atan2(y, x),
    arb_atan2(y, y, x, ARB_PREC),
    const_interval!(-3.1415926535897936, 3.1415926535897936) // [-π, π]
);

// Since `Arb::from_interval` rounds up the radius to 30 bits, the ball can contain numbers
// of the opposite sign if |x.inf()| ≪ |x.sup()| or vice versa; e.g., the ball of [1, 10^15]
// contains -3 × 10^5. The following functions are used to recover the sign of the result.

/// Returns `[0, +∞]` if `x ≥ 0`, `[-∞, 0]` if `x ≤ 0`, or `[-∞, +∞]` otherwise.
fn sign_range(x: Interval) -> Interval {
    if x.inf() >= 0.0 {
        ZERO_TO_INF
    } else if x.sup() <= 0.0 {
        N_INF_TO_ZERO
    } else {
        Interval::ENTIRE
    }
}

/// Returns an enclosure of atan2(`y`, `x`), where `y` × `x` must be bounded
/// and must not contain a point on (-∞, 0] × {0}.
fn atan2_corners(y: Interval, x: Interval) -> Interval {
    // atan2 has no critical points and is monotone along each edge of `y` × `x`,
    // so it attains the extrema at the corners. Evaluating it there avoids Arb's ball,
    // which can extend across the branch cut when `y` or `x` is close to 0.
    [y.inf(), y.sup()]
        .into_iter()
        .cartesian_product([x.inf(), x.sup()])
        .fold(Interval::EMPTY, |acc, (y, x)| {
            acc.convex_hull(arb_atan2(i(y), i(x)))
        })
        .intersection(atan2_quadrant_range(y, x))
}

/// Returns an enclosure of {atan2(y', x') | (y', x') ∈ `y` × `x` \ {(0, 0)}}
/// that only depends on the closed quadrants that `y` × `x` meets.
fn atan2_quadrant_range(y: Interval, x: Interval) -> Interval {
    let pi = Interval::PI;
    let pi_2 = Interval::FRAC_PI_2;
    if x.inf() >= 0.0 {
        (-pi_2).convex_hull(pi_2).intersection(sign_range(y))
    } else if y.inf() >= 0.0 {
        // This includes atan2(0, x') = π for x' < 0.
        if x.sup() <= 0.0 {
            pi_2.convex_hull(pi)
        } else {
            ZERO.convex_hull(pi)
        }
    } else if y.sup() < 0.0 {
        if x.sup() <= 0.0 {
            -pi_2.convex_hull(pi)
        } else {
            -ZERO.convex_hull(pi)
        }
    } else {
        Interval::ENTIRE
    }
}

arb_fn!(arb_atanh(x), arb_atanh(x, x, ARB_PREC), Interval::ENTIRE);

/// Returns an enclosure of atanh(x), where x ⊆ (-1, 1).
fn arb_atanh_accurate(x: Interval) -> Interval {
    // Unless the ball is very narrow, Arb computes log1p(-2x / (x - 1)) / 2, which overestimates
    // the range for x < 0, e.g., by a factor of 3.4 for [-0.995, -0.9925]. Since atanh is odd,
    // evaluate it on balls centered at x ≥ 0 instead.
    if x.mid() < 0.0 {
        -arb_atanh(-x)
    } else {
        arb_atanh(x)
    }
}

arb_fn!(
    arb_bessel_i(n, x),
    arb_hypgeom_bessel_i(n, n, x, ARB_PREC),
    Interval::ENTIRE,
    arb_bessel_i_rd,
    arb_bessel_i_ru
);

// Arb fails to enclose Iₙ(x) for |x| ≥ 2^900 ≈ 8.5 × 10^270. Where Iₙ is monotone,
// we evaluate it at ±`BESSEL_I_MAX_ARB_X` instead; |Iₙ(10^20)| > `f64::MAX` unless n is huge.
const BESSEL_I_MAX_ARB_X: f64 = 1e20;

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

/// Returns an upper bound of Mₙ(x) = √[Jₙ(x)^2 + Yₙ(x)^2], where `y` is an enclosure of Yₙ(x).
fn bessel_m_sup_at(n: f64, x: f64, y: Interval) -> f64 {
    interval_set_ops::hypot(arb_bessel_j_point(i(n), x), y).sup()
}

arb_fn!(
    arb_chi(x),
    arb_hypgeom_chi(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_chi_rd,
    arb_chi_ru
);
// [-∞, Ci(π/2)], rounded outward.
const CI_RANGE: Interval = const_interval!(f64::NEG_INFINITY, 0.47200065143956865);
arb_fn!(arb_ci(x), arb_hypgeom_ci(x, x, ARB_PREC), CI_RANGE);
arb_fn!(arb_cos(x), arb_cos(x, x, ARB_PREC), M_ONE_TO_ONE);

/// Returns an enclosure of cos(`x`) computed from enclosures at the endpoints,
/// in the same way as [`Interval::cos`].
fn cos_from_endpoints(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    let q_nowrap = (x / Interval::PI).floor();
    let qa = q_nowrap.inf();
    let qb = q_nowrap.sup();
    let n = if a == b { 0.0 } else { qb - qa };
    let q = qa.rem_euclid(2.0);

    // cos is decreasing on [2kπ, (2k + 1)π] and increasing on [(2k + 1)π, (2k + 2)π].
    if n == 0.0 && q == 0.0 {
        interval!(arb_cos(i(b)).inf(), arb_cos(i(a)).sup()).unwrap()
    } else if n == 0.0 && q == 1.0 {
        interval!(arb_cos(i(a)).inf(), arb_cos(i(b)).sup()).unwrap()
    } else if n == 1.0 && q == 0.0 {
        interval!(-1.0, arb_cos(i(a)).sup().max(arb_cos(i(b)).sup())).unwrap()
    } else if n == 1.0 && q == 1.0 {
        interval!(arb_cos(i(a)).inf().min(arb_cos(i(b)).inf()), 1.0).unwrap()
    } else {
        M_ONE_TO_ONE
    }
}

arb_fn!(
    arb_cosh(x),
    arb_cosh(x, x, ARB_PREC),
    ONE_TO_INF,
    arb_cosh_rd,
    arb_cosh_ru
);

/// Returns a lower bound of cosh(`x`), where `x` is not NaN.
fn cosh_rd(x: f64) -> f64 {
    if x.abs() >= SINH_OVERFLOW_X {
        f64::MAX
    } else {
        arb_cosh_rd(i(x))
    }
}

/// Returns an upper bound of cosh(`x`), where `x` is not NaN.
fn cosh_ru(x: f64) -> f64 {
    if x.abs() >= SINH_OVERFLOW_X {
        f64::INFINITY
    } else {
        arb_cosh_ru(i(x))
    }
}

/// Returns an enclosure of ψ(`x`).
///
/// `x` must be finite and must not be a pole.
fn arb_digamma_point(x: f64) -> Interval {
    use crate::arb::Arb;
    // Arb loses precision near the poles and the zeros, e.g., it gives only 12 bits
    // of ψ(-4 - 2^-50) at 64-bit precision. So we retry with higher precision.
    let x = Arb::from_interval(i(x));
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 16 * ARB_PREC, |prec| {
        unsafe {
            graphest_flint_sys::arb_digamma(y.as_mut_ptr(), x.as_ptr(), prec);
        }
        y.to_interval()
    })
}

/// Evaluates `f` at precision `prec`, doubling the precision up to `max_prec`
/// until the result is accurate to a few ulps, overflows or underflows.
fn eval_until_accurate(
    mut prec: graphest_flint_sys::slong,
    max_prec: graphest_flint_sys::slong,
    mut f: impl FnMut(graphest_flint_sys::slong) -> Interval,
) -> Interval {
    const REL_TOL: f64 = 4.0 * f64::EPSILON;
    loop {
        let y = f(prec);
        let overflows = y.inf() >= f64::MAX || y.sup() <= -f64::MAX;
        let underflows = y.mag() <= f64::MIN_POSITIVE;
        if overflows || underflows || y.wid() <= REL_TOL * y.mig() || prec >= max_prec {
            return y;
        }
        prec *= 2;
    }
}

arb_fn!(
    _arb_ei(x),
    arb_hypgeom_ei(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_ei_rd,
    arb_ei_ru
);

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

/// Returns an enclosure of E(`phi`, `m`), where `m` ≤ 1.
fn elliptic_e_inc_point(phi: f64, m: f64) -> Interval {
    if phi == 0.0 {
        ZERO
    } else if phi.is_infinite() || m == f64::NEG_INFINITY {
        // E(φ, m) → ±∞ as φ → ±∞, and as m → -∞ for φ ≠ 0.
        infinity_with_sign_of(phi)
    } else {
        acb_elliptic_inc(graphest_flint_sys::acb_elliptic_e_inc, phi, m)
    }
}

/// Returns an enclosure of F(`phi`, `m`), where `m` ≤ 1.
fn elliptic_f_point(phi: f64, m: f64) -> Interval {
    if phi.is_infinite() || m == 1.0 && phi.abs() > FRAC_PI_2_RD {
        // F(φ, m) → ±∞ as φ → ±∞, and as m → 1⁻ for |φ| > π/2.
        infinity_with_sign_of(phi)
    } else if m == f64::NEG_INFINITY {
        // F(φ, m) → 0 as m → -∞.
        ZERO
    } else {
        acb_elliptic_inc(graphest_flint_sys::acb_elliptic_f, phi, m)
    }
}

/// Returns an interval whose infimum or supremum is ±∞ with the sign of `x`, which must not be zero.
fn infinity_with_sign_of(x: f64) -> Interval {
    if x > 0.0 {
        const_interval!(f64::MAX, f64::INFINITY)
    } else {
        const_interval!(f64::NEG_INFINITY, f64::MIN)
    }
}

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

acb_fn_reals!(
    arb_elliptic_k(x),
    acb_elliptic_k(x, x, ARB_PREC),
    ZERO_TO_INF,
    arb_elliptic_k_rd,
    arb_elliptic_k_ru
);
arb_fn!(
    arb_erf(x),
    arb_hypgeom_erf(x, x, ARB_PREC),
    M_ONE_TO_ONE,
    arb_erf_rd,
    arb_erf_ru
);
arb_fn!(
    arb_erfc(x),
    arb_hypgeom_erfc(x, x, ARB_PREC),
    const_interval!(0.0, 2.0),
    arb_erfc_rd,
    arb_erfc_ru
);
arb_fn!(
    arb_erfcinv(x),
    arb_hypgeom_erfcinv(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_erfcinv_rd,
    arb_erfcinv_ru
);
arb_fn!(
    arb_erfi(x),
    arb_hypgeom_erfi(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_erfi_rd,
    arb_erfi_ru
);

/// Returns `true` if the derivatives of erf, erfc and erfi, which are ±(2/√π) exp(±t^2),
/// vary within a factor of exp(mag(x)^2 - mig(x)^2) ≤ exp(2 wid(x) mag(x)) ≤ e over `x`.
/// In that case, evaluating them over the ball is tight enough and cheaper than at the endpoints.
fn erf_ball_is_tight(x: Interval) -> bool {
    x.wid() * x.mag() <= 0.5
}

arb_fn!(
    arb_erfinv(x),
    arb_hypgeom_erfinv(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_erfinv_rd,
    arb_erfinv_ru
);
arb_fn!(
    arb_exp(x),
    arb_exp(x, x, ARB_PREC),
    ZERO_TO_INF,
    arb_exp_rd,
    arb_exp_ru
);

/// exp(x) > f64::MAX for x ≥ `EXP_OVERFLOW_X` (exp(710) ≈ 2.2e308), and
/// 0 < exp(x) < 2^-1074 for x ≤ `EXP_UNDERFLOW_X` (exp(-745) ≈ 2.8e-324).
/// These also keep Arb's arguments within |x| ≤ 2^128, beyond which it gives up.
const EXP_OVERFLOW_X: f64 = 710.0;
const EXP_UNDERFLOW_X: f64 = -745.0;

/// |sinh(x)| > f64::MAX and cosh(x) > f64::MAX for |x| ≥ `SINH_OVERFLOW_X` (sinh(711) ≈ 3.0e308).
const SINH_OVERFLOW_X: f64 = 711.0;

/// Returns a lower bound of exp(`x`), where `x` is not NaN.
fn exp_rd(x: f64) -> f64 {
    if x <= EXP_UNDERFLOW_X {
        0.0
    } else if x >= EXP_OVERFLOW_X {
        f64::MAX
    } else {
        arb_exp_rd(i(x))
    }
}

/// Returns an upper bound of exp(`x`), where `x` is not NaN.
fn exp_ru(x: f64) -> f64 {
    if x <= EXP_UNDERFLOW_X {
        f64::from_bits(1)
    } else if x >= EXP_OVERFLOW_X {
        f64::INFINITY
    } else {
        arb_exp_ru(i(x))
    }
}

/// Returns `true` if evaluating exp, sinh or cosh over the ball enclosing [`a`, `b`]
/// is about as tight as at the endpoints and cheaper.
/// Over wider inputs, the ball can lose the lower bound entirely: e.g., it gives [0, 1.8e308]
/// for exp([0, 709.78]).
fn exp_ball_is_tight(a: f64, b: f64) -> bool {
    b - a <= 1.0
}

/// Returns `y`, an enclosure of f([`a`, `b`]), tightened by the bound f(`c`) = `v`,
/// where f is increasing.
fn clamp_increasing(a: f64, b: f64, y: Interval, c: f64, v: f64) -> Interval {
    if a >= c {
        interval!(y.inf().max(v), y.sup().max(v)).unwrap()
    } else if b <= c {
        interval!(y.inf().min(v), y.sup().min(v)).unwrap()
    } else {
        y
    }
}

// [C(-1), C(1)], rounded outward.
const FRESNEL_C_RANGE: Interval = const_interval!(-0.7798934003768229, 0.7798934003768229);
arb_fn!(
    arb_fresnel_c(x),
    arb_hypgeom_fresnel(null(), x, x, 1, ARB_PREC),
    FRESNEL_C_RANGE
);
// [S(-√2), S(√2)], rounded outward.
const FRESNEL_S_RANGE: Interval = const_interval!(-0.7139722140219397, 0.7139722140219397);
arb_fn!(
    arb_fresnel_s(x),
    arb_hypgeom_fresnel(x, null(), x, 1, ARB_PREC),
    FRESNEL_S_RANGE
);

fn arb_fresnel_c_accurate(x: Interval) -> Interval {
    arb_fresnel_accurate(x, true)
}

fn arb_fresnel_s_accurate(x: Interval) -> Interval {
    arb_fresnel_accurate(x, false)
}

/// Returns an enclosure of C(`x`) if `c` is `true` and S(`x`) otherwise, where `x` ⊆ [0, +∞),
/// evaluated with higher precision if `x` is a point.
fn arb_fresnel_accurate(x: Interval, c: bool) -> Interval {
    use crate::arb::Arb;
    use std::ptr::null_mut;
    if !x.is_singleton() {
        return if c {
            arb_fresnel_c(x)
        } else {
            arb_fresnel_s(x)
        };
    }
    // Arb loses precision near x = 0 for S and as x grows for both, e.g., it gives only 2 bits
    // of S(10^-10) and 30 bits of C(10^7) at 64-bit precision. So we retry with higher precision,
    // unless the envelope is tight enough, which is the case for x ≳ 10^16.
    let range = if c { FRESNEL_C_RANGE } else { FRESNEL_S_RANGE };
    let range = if x.inf() > 0.0 {
        range.intersection(fresnel_envelope_centered(x) + ONE_HALF)
    } else {
        range
    };
    let x = Arb::from_interval(x);
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 16 * ARB_PREC, |prec| {
        let y_ptr = y.as_mut_ptr();
        let (s_ptr, c_ptr) = if c {
            (null_mut(), y_ptr)
        } else {
            (y_ptr, null_mut())
        };
        unsafe {
            graphest_flint_sys::arb_hypgeom_fresnel(s_ptr, c_ptr, x.as_ptr(), 1, prec);
        }
        y.to_interval().intersection(range)
    })
}
arb_fn!(
    arb_gamma(x),
    arb_gamma(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_gamma_rd,
    arb_gamma_ru
);

/// The kind of the parameter s of Γ(s, x) and γ(s, x), on which their domains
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
    /// Returns `None` if `s` contains more than one integer.
    fn possible_kinds(s: Interval) -> Option<impl Iterator<Item = (Self, Interval)>> {
        let a = s.inf();
        let b = s.sup();
        let m = a.ceil();
        let n = b.floor();
        if m < n {
            return None;
        }

        let is_integer_singleton = a == n && n == b;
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
                (!is_integer_singleton && a < 0.0)
                    .then(|| (Self::NegativeNonInteger, s.intersection(N_INF_TO_ZERO))),
            ]
            .into_iter()
            .flatten(),
        )
    }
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
        if y.wid() <= 4.0 * f64::EPSILON * y.mig() {
            // Arb takes long for large s, e.g., about 1 ms for s = 10^20 and x = 1.
            return y;
        }
        // Arb fails for some arguments, e.g., s = 10^6 and x = 10^-300.
        y.intersection(arb_expint(s, x))
    } else {
        arb_expint(s, x)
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

fn arb_gamma_inc(a: Interval, x: Interval) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::arb_hypgeom_gamma_upper;
    // Arb can lose all precision for tiny s, e.g., in Γ(10^-300, 10^-300),
    // or give up, e.g., in Γ(-10^250, 10^300). So we retry with higher precision.
    let a = Arb::from_interval(a);
    let x = Arb::from_interval(x);
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
        unsafe {
            arb_hypgeom_gamma_upper(y.as_mut_ptr(), a.as_ptr(), x.as_ptr(), 0, prec);
        }
        y.to_interval()
    })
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

/// Returns an enclosure of Γ(x), where `x` must be a subset of either (0, ∞)
/// or (k, k + 1) for some integer k < 0.
fn gamma_off_poles(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if a > 0.0 {
        // Arb's enclosure over a ball around the minimum point of Γ can be too narrow, since it
        // bounds the propagated error to first order in the radius, which vanishes where ψ = 0.
        if b < 128.0 && a == b {
            arb_gamma(x)
        } else {
            interval_set_ops::gamma_nonneg(a, b, |x| arb_gamma_rd(i(x)), |x| arb_gamma_ru(i(x)))
        }
    } else if a == b || b < -170.0 {
        // For x < -170, |Γ(x)| is tiny, whereas Γ(1 - x) in the reflection formula overflows.
        // Γ has the sign of (-1)^k on (k, k + 1).
        let sign = if a.floor() % 2.0 == 0.0 {
            ZERO_TO_INF
        } else {
            N_INF_TO_ZERO
        };
        arb_gamma(x).intersection(sign)
    } else {
        // Γ(x) = π / (sin(π x) Γ(1 - x)).
        let sin = interval_set_ops::sin_pi_unit(a, b, a.floor());
        Interval::PI / (sin * gamma_off_poles(const_interval!(1.0, 1.0) - x))
    }
}

arb_fn!(
    arb_lambert_w_0(x),
    arb_lambertw(x, x, 0, ARB_PREC),
    const_interval!(-1.0, f64::INFINITY),
    arb_lambert_w_0_rd,
    arb_lambert_w_0_ru
);
arb_fn!(
    arb_lambert_w_m1(x),
    arb_lambertw(x, x, 1, ARB_PREC),
    const_interval!(f64::NEG_INFINITY, -1.0),
    arb_lambert_w_m1_rd,
    arb_lambert_w_m1_ru
);
arb_fn!(
    arb_ln_gamma(x),
    arb_lgamma(x, x, ARB_PREC),
    const_interval!(-0.12148629053584961, f64::INFINITY),
    arb_ln_gamma_rd,
    arb_ln_gamma_ru
);
arb_fn!(
    _arb_li(x),
    arb_hypgeom_li(x, x, 0, ARB_PREC),
    Interval::ENTIRE,
    arb_li_rd,
    arb_li_ru
);
arb_fn!(
    arb_ln(x),
    arb_log(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_ln_rd,
    arb_ln_ru
);

/// Returns an enclosure of ln(`x`), which is cheaper than [`Interval::ln`].
fn ln(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if a > 0.0 && b < f64::INFINITY {
        // The ball is cheaper, but measured on plots, it is noticeably looser
        // unless x is narrow relative to its magnitude.
        let y = if b - a <= a / 16.0 {
            arb_ln(x)
        } else {
            interval!(arb_ln_rd(i(a)), arb_ln_ru(i(b))).unwrap()
        };
        // ln is increasing, and ln(1) = 0.
        clamp_increasing(a, b, y, 1.0, 0.0)
    } else {
        x.ln()
    }
}

/// Returns an enclosure of Liₙ(`x`), where n > 0 and `x` < 1, which is tight for large n.
fn polylog_bounds(n: f64, x: f64) -> Interval {
    // Liₙ(x) = x E[1/(1 - x e^(-T))], where T ~ Gamma(n, 1) and E[e^(-T)] = 2^(-n) (DLMF 25.12.11).
    // For x < 0, 1 - |x| e^(-T) ≤ 1/(1 + |x| e^(-T)) ≤ 1, so x ≤ Liₙ(x) ≤ x (1 - |x| 2^(-n)).
    // For 0 ≤ x < 1, 1 + x e^(-T) ≤ 1/(1 - x e^(-T)) ≤ 1 + x e^(-T)/(1 - x),
    // so x (1 + x 2^(-n)) ≤ Liₙ(x) ≤ x (1 + x 2^(-n)/(1 - x)).
    let one = const_interval!(1.0, 1.0);
    let x = i(x);
    let e = (-i(n)).exp2();
    if x.sup() < 0.0 {
        interval!(x.inf(), (x * (one + x * e)).sup().min(0.0)).unwrap()
    } else {
        let t = x * e;
        interval!((x * (one + t)).inf(), (x * (one + t / (one - x))).sup()).unwrap()
    }
}

/// Returns an enclosure of Liₙ(`x`), where `x` ≤ 1 must be finite, and n > 1 if `x` = 1.
fn arb_polylog(n: f64, x: f64) -> Interval {
    use crate::arb::Arb;
    use graphest_flint_sys::{arb_polylog, arb_zeta};
    let y = if x < 1.0 {
        polylog_bounds(n, x)
    } else {
        Interval::ENTIRE
    };
    if y.wid() <= 4.0 * f64::EPSILON * y.mig() {
        // Arb takes long for large n, e.g., about 0.1 s for Li₁₀₀₀(1/2), and still loses all precision.
        return y;
    }
    // Arb loses precision as n grows, e.g., it gives only 10 bits of Li₁₀(1/2)
    // at 64-bit precision. So we retry with higher precision.
    let n = Arb::from_interval(i(n));
    let x_is_one = x == 1.0;
    let x = Arb::from_interval(i(x));
    let mut y = Arb::new();
    eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
        unsafe {
            if x_is_one {
                // Liₙ(1) = ζ(n), at which Arb's polylog gives NaN.
                arb_zeta(y.as_mut_ptr(), n.as_ptr(), prec);
            } else {
                arb_polylog(y.as_mut_ptr(), n.as_ptr(), x.as_ptr(), prec);
            }
        }
        y.to_interval()
    })
}

arb_fn!(
    arb_pow(x, y),
    arb_pow(x, x, y, ARB_PREC),
    ZERO_TO_INF,
    arb_pow_rd,
    arb_pow_ru
);
arb_fn!(
    arb_shi(x),
    arb_hypgeom_shi(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_shi_rd,
    arb_shi_ru
);
// [Si(-π), Si(π)], rounded outward.
const SI_RANGE: Interval = const_interval!(-1.8519370519824663, 1.8519370519824663);
arb_fn!(arb_si(x), arb_hypgeom_si(x, x, ARB_PREC), SI_RANGE);
arb_fn!(arb_sin(x), arb_sin(x, x, ARB_PREC), M_ONE_TO_ONE);

/// Returns an enclosure of sin(`x`) computed from enclosures at the endpoints,
/// in the same way as [`Interval::sin`].
fn sin_from_endpoints(x: Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    let q_nowrap = (x / Interval::FRAC_PI_2).floor();
    let qa = q_nowrap.inf();
    let qb = q_nowrap.sup();
    let n = if a == b { 0.0 } else { qb - qa };
    let q = qa.rem_euclid(4.0);

    // sin is increasing on [(2k - 1/2)π, (2k + 1/2)π] and decreasing on [(2k + 1/2)π, (2k + 3/2)π].
    if q == 0.0 && n < 1.0 || q == 3.0 && n < 2.0 {
        interval!(arb_sin(i(a)).inf(), arb_sin(i(b)).sup()).unwrap()
    } else if q == 1.0 && n < 2.0 || q == 2.0 && n < 1.0 {
        interval!(arb_sin(i(b)).inf(), arb_sin(i(a)).sup()).unwrap()
    } else if q == 0.0 && n < 3.0 || q == 3.0 && n < 4.0 {
        interval!(arb_sin(i(a)).inf().min(arb_sin(i(b)).inf()), 1.0).unwrap()
    } else if q == 1.0 && n < 4.0 || q == 2.0 && n < 3.0 {
        interval!(-1.0, arb_sin(i(a)).sup().max(arb_sin(i(b)).sup())).unwrap()
    } else {
        M_ONE_TO_ONE
    }
}

arb_fn!(
    arb_sinc(x),
    arb_sinc(x, x, ARB_PREC),
    const_interval!(-0.21723362821122166, 1.0)
);

/// `x` must be nonempty.
fn sinc(x: Interval) -> Interval {
    interval_set_ops::sinc_with(x, |t| arb_sinc(i(t)), arb_sinc, arb_sin_cos)
}

fn arb_sin_cos(x: Interval) -> (Interval, Interval) {
    use crate::arb::Arb;
    let mut x = Arb::from_interval(x);
    let mut s = Arb::new();
    let mut c = Arb::new();
    unsafe {
        graphest_flint_sys::arb_sin_cos(s.as_mut_ptr(), c.as_mut_ptr(), x.as_mut_ptr(), ARB_PREC);
    }
    (
        s.to_interval().intersection(M_ONE_TO_ONE),
        c.to_interval().intersection(M_ONE_TO_ONE),
    )
}

arb_fn!(
    arb_sinh(x),
    arb_sinh(x, x, ARB_PREC),
    Interval::ENTIRE,
    arb_sinh_rd,
    arb_sinh_ru
);

/// Returns a lower bound of sinh(`x`), where `x` is not NaN.
fn sinh_rd(x: f64) -> f64 {
    if x <= -SINH_OVERFLOW_X {
        f64::NEG_INFINITY
    } else if x >= SINH_OVERFLOW_X {
        f64::MAX
    } else {
        arb_sinh_rd(i(x))
    }
}

/// Returns an upper bound of sinh(`x`), where `x` is not NaN.
fn sinh_ru(x: f64) -> f64 {
    if x <= -SINH_OVERFLOW_X {
        f64::MIN
    } else if x >= SINH_OVERFLOW_X {
        f64::INFINITY
    } else {
        arb_sinh_ru(i(x))
    }
}

arb_fn!(arb_tan(x), arb_tan(x, x, ARB_PREC), Interval::ENTIRE);
arb_fn!(
    arb_tanh(x),
    arb_tanh(x, x, ARB_PREC),
    M_ONE_TO_ONE,
    arb_tanh_rd,
    arb_tanh_ru
);
arb_fn!(arb_zeta(x), arb_zeta(x, x, ARB_PREC), Interval::ENTIRE);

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
    // The largest local maximum point of ζ(s) for s < 1, rounded up:
    //   FindRoot[Zeta'[s] == 0, {s, -2.7}] = -2.71726282920457410…
    // ζ(s) is decreasing on [ARGMAX_RU, 1).
    const ARGMAX_RU: f64 = -2.7172628292045737;
    let a = x.inf();
    let b = x.sup();
    let y0 = if a >= 1.0 {
        Interval::EMPTY
    } else if a == b {
        arb_zeta_point(a)
    } else if b <= ARGMAX_RU {
        arb_zeta(x)
    } else {
        let inf = if b >= 1.0 {
            f64::NEG_INFINITY
        } else {
            arb_zeta_point(b).inf()
        };
        let sup = arb_zeta_point(a.max(ARGMAX_RU)).sup();
        let y = interval!(inf, sup).unwrap();
        if a < ARGMAX_RU {
            y.convex_hull(arb_zeta(interval!(a, ARGMAX_RU).unwrap()))
        } else {
            y
        }
    };
    // ζ(s) > 1 and ζ'(s) = -∑_{n≥2} n^{-s} ln n < 0 for s > 1.
    let y1 = if b <= 1.0 {
        Interval::EMPTY
    } else if a == b {
        arb_zeta_point(a).intersection(ONE_TO_INF)
    } else {
        let inf = if b == f64::INFINITY {
            1.0
        } else {
            arb_zeta_point(b).inf().max(1.0)
        };
        let sup = if a <= 1.0 {
            f64::INFINITY
        } else {
            arb_zeta_point(a).sup()
        };
        interval!(inf, sup).unwrap()
    };
    if y0.disjoint(y1) {
        [y0, y1]
    } else {
        [y0.convex_hull(y1), Interval::EMPTY]
    }
}

/// Returns [-r, r] such that |ζ(s) - 1| ≤ r whenever Re(s) ∈ `re_x`.
fn zeta_minus_one_bound(re_x: Interval) -> Interval {
    let a = re_x.inf();
    if a > 1.0 {
        // For Re(s) ≥ a > 1, |ζ(s) - 1| ≤ ∑_{n≥2} n^{-a} ≤ 2^{-a} + ∫_2^∞ t^{-a} dt
        //                                                  = 2^{-a} (1 + 2/(a - 1)).
        let a = i(a);
        let one = const_interval!(1.0, 1.0);
        let r = ((-a).exp2() * (one + const_interval!(2.0, 2.0) / (a - one))).sup();
        interval!(-r, r).unwrap()
    } else {
        Interval::ENTIRE
    }
}

/// Returns `true` if `acb_zeta` is too slow to evaluate on `x` + i `y`.
fn acb_zeta_is_too_slow(x: Interval, y: Interval) -> bool {
    // At precision p, Arb uses the Riemann–Siegel formula if |Im(s)| ≥ 24 p^(3/2) and
    // |Re(s)| ≤ 10 + p/10 at the midpoint, which takes time roughly proportional to √|Im(s)|.
    // Otherwise, it uses the Euler–Maclaurin formula, which takes time roughly proportional
    // to |Im(s)|, and does not finish in reasonable time if |Im(s)| > 1000
    // and Re(s) spans more than about 0.5. The limits keep each evaluation within about 0.3 s.
    let p = ARB_PREC as f64;
    let riemann_siegel = y.mid().abs() >= 24.0 * p * p.sqrt() && x.mid().abs() <= 10.0 + p / 10.0;
    if riemann_siegel {
        y.mag() > 1099511627776.0 // 2^40
    } else {
        y.mag() > 1048576.0 /* 2^20 */ || y.mag() > 1000.0 && x.wid() > 0.5
    }
}

// Envelope functions for real functions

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

/// Returns [-r, r], where r is an upper bound of √[(C(x) - 1/2)^2 + (S(x) - 1/2)^2] on `x`.
///
/// Panics if `x.inf() <= 0.0`.
fn fresnel_envelope_centered(x: Interval) -> Interval {
    let a = x.inf();
    assert!(a > 0.0);
    let a = interval!(a, a).unwrap();
    // The envelope is √[f(x)^2 + g(x)^2], where the auxiliary functions are decreasing
    // and f(x) ≤ 1/(πx), g(x) ≤ 1/(π^2 x^3) for x > 0 (DLMF 7.5.3–4, 7.7.10–11).
    let pi_a = Interval::PI * a;
    let env = interval_set_ops::hypot(pi_a.recip(), (pi_a.sqr() * a).recip()).sup();
    interval!(-env, env).unwrap()
}

/// Evaluates `arb_f`, which is either C or S.
///
/// Both are odd. On [0, ∞), their critical points are √m, where m ≥ `m0` and m ≡ `m0` (mod 2).
/// They are local maxima 1/2 + f(√m) if m ≡ `m0` (mod 4) and local minima 1/2 - f(√m) otherwise,
/// where f is the auxiliary function, which is decreasing (DLMF 7.5.3–4, 7.7.10).
fn fresnel(x: Interval, arb_f: fn(Interval) -> Interval, m0: u64) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if b <= 0.0 {
        -fresnel_nonneg(-x, arb_f, m0)
    } else if a >= 0.0 {
        fresnel_nonneg(x, arb_f, m0)
    } else {
        let y_neg = -fresnel_nonneg(interval!(0.0, -a).unwrap(), arb_f, m0);
        let y_pos = fresnel_nonneg(interval!(0.0, b).unwrap(), arb_f, m0);
        y_neg.convex_hull(y_pos)
    }
}

/// The same as [`fresnel`], but `x` must be a subset of [0, ∞].
fn fresnel_nonneg(x: Interval, arb_f: fn(Interval) -> Interval, m0: u64) -> Interval {
    // Above this, the envelope is nearly as tight as the extrema.
    const ENVELOPE_FOR_EXTREMA_ABOVE: f64 = 32.0;
    // Below this, the indices m ≤ 2^52 of the critical points √m in `x` are exact in f64.
    const ENVELOPE_ONLY_ABOVE: f64 = 67108864.0; // 2^26

    let a = x.inf();
    let b = x.sup();
    let env = if a > 0.0 {
        fresnel_envelope_centered(x) + ONE_HALF
    } else {
        Interval::ENTIRE
    };
    let y = if a == b {
        arb_f(x)
    } else if a >= ENVELOPE_ONLY_ABOVE {
        env
    } else {
        // The first critical point √m that can be in `x`.
        let x2 = x.sqr();
        let mut m = (x2.inf().ceil() as u64).max(m0);
        m += (m - m0) % 2;
        let m_is_max = (m - m0) % 4 == 0;
        let arb_f_sqrt = |m: u64| arb_f(i(m as f64).sqrt());
        if m as f64 > x2.sup() {
            let fa = arb_f(i(a));
            let fb = arb_f(i(b));
            let (inf, sup) = if m_is_max {
                (fa.inf(), fb.sup())
            } else {
                (fb.inf(), fa.sup())
            };
            interval!(inf, sup).unwrap()
        } else if (m + 2) as f64 > x2.sup() {
            arb_f(i(a))
                .convex_hull(arb_f(i(b)))
                .convex_hull(arb_f_sqrt(m))
        } else if a < ENVELOPE_FOR_EXTREMA_ABOVE {
            let (first_max, first_min) = if m_is_max { (m, m + 2) } else { (m + 2, m) };
            let fa = arb_f(i(a));
            let inf = fa.inf().min(arb_f_sqrt(first_min).inf());
            let sup = fa.sup().max(arb_f_sqrt(first_max).sup());
            interval!(inf, sup).unwrap()
        } else {
            env
        }
    };
    // C, S ≥ 0 on [0, ∞): they increase from 0 to the first maximum, and the minima are positive.
    y.intersection(env).intersection(ZERO_TO_INF)
}

// Complex functions

macro_rules! acb_fn_parts {
    ($f:ident, $f_acb:ident) => {
        /// Returns enclosures of the real and imaginary parts of the function at `re_x + i im_x`.
        fn $f(re_x: Interval, im_x: Interval) -> (Interval, Interval) {
            use crate::arb::{Acb, Arb};
            let re_x = Arb::from_interval(re_x);
            let im_x = Arb::from_interval(im_x);
            let mut x = Acb::from_parts(re_x, im_x);
            let mut y = Acb::new();
            unsafe {
                graphest_flint_sys::$f_acb(y.as_mut_ptr(), x.as_mut_ptr(), ARB_PREC);
            }
            (y.real().to_interval(), y.imag().to_interval())
        }
    };
}

/// A cache of the results of a function f(x, y) of two intervals.
///
/// The real and imaginary parts of a complex function are evaluated by separate operations
/// on the same arguments, so caching the result of the first one saves the second evaluation.
type ComplexFnCache<T> = std::cell::RefCell<Vec<((Interval, Interval), T)>>;

fn cached<T: Copy>(
    cache: &'static std::thread::LocalKey<ComplexFnCache<T>>,
    x: Interval,
    y: Interval,
    f: impl FnOnce() -> T,
) -> T {
    const CAPACITY: usize = 8;
    if let Some(r) = cache.with_borrow(|c| c.iter().find(|(k, _)| *k == (x, y)).map(|(_, r)| *r)) {
        return r;
    }
    let r = f();
    cache.with_borrow_mut(|c| {
        if c.len() == CAPACITY {
            c.remove(0);
        }
        c.push(((x, y), r));
    });
    r
}

acb_fn_parts!(acb_sinc_parts, acb_sinc);

/// Returns enclosures of the real and imaginary parts of sinc(x + i y).
fn complex_sinc(x: Interval, y: Interval) -> (Interval, Interval) {
    thread_local! {
        static CACHE: ComplexFnCache<(Interval, Interval)> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if y == ZERO {
        return (sinc(x), ZERO);
    }
    cached(&CACHE, x, y, || {
        sinc_series(x, y).unwrap_or_else(|| acb_sinc_parts(x, y))
    })
}

/// Returns enclosures of the real and imaginary parts of sinc(x + i y)
/// computed with the series sinc(z) = ∑_{k ≥ 0} (-w)^k/(2k + 1)!, where w = z^2,
/// or [`None`] if |z|^2 is not small enough.
fn sinc_series(x: Interval, y: Interval) -> Option<(Interval, Interval)> {
    const ONE: Interval = const_interval!(1.0, 1.0);
    const TWO: Interval = const_interval!(2.0, 2.0);
    // For larger |w|, `acb_sinc` mostly gives tighter enclosures.
    const MAX_ABS_W: f64 = 4.0;
    // The series is truncated before the first term whose magnitude is bounded by this.
    const TOL: f64 = 8.673617379884035e-19; // 2^-60
    let abs_w = (x.sqr() + y.sqr()).sup();
    if abs_w > MAX_ABS_W {
        return None;
    }
    let abs_w = interval!(abs_w, abs_w).unwrap();
    let denom = |k: u32| {
        let d = (2 * k * (2 * k + 1)) as f64;
        interval!(d, d).unwrap()
    };
    // u ≥ |w|^n/(2n + 1)!.
    let mut n = 0;
    let mut u = ONE;
    while u.sup() > TOL {
        n += 1;
        u = u * abs_w / denom(n);
    }
    // |∑_{k ≥ n} (-w)^k/(2k + 1)!| ≤ |w|^n/(2n + 1)! / (1 - |w|/((2n + 2)(2n + 3))).
    let tail = (u / (ONE - abs_w / denom(n + 1))).sup();
    let w_re = x.sqr() - y.sqr();
    let w_im = TWO * x * y;
    let mut re = ONE;
    let mut im = ZERO;
    for k in (1..n).rev() {
        let d = denom(k);
        (re, im) = (
            ONE - (w_re * re - w_im * im) / d,
            -(w_re * im + w_im * re) / d,
        );
    }
    let tail = interval!(-tail, tail).unwrap();
    Some((re + tail, im + tail))
}

acb_fn_parts!(acb_zeta_parts, acb_zeta);

/// Returns enclosures of the real and imaginary parts of ζ(x + i y).
/// The real part can consist of two intervals.
fn complex_zeta(x: Interval, y: Interval) -> ([Interval; 2], Interval) {
    thread_local! {
        static CACHE: ComplexFnCache<([Interval; 2], Interval)> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if y == ZERO {
        let im = if x == const_interval!(1.0, 1.0) {
            Interval::EMPTY
        } else {
            ZERO
        };
        return (zeta_pieces(x), im);
    }
    cached(&CACHE, x, y, || {
        let bound = zeta_minus_one_bound(x);
        let (re, im) = if acb_zeta_is_too_slow(x, y) {
            (Interval::ENTIRE, Interval::ENTIRE)
        } else {
            let (re, im) = acb_zeta_parts(x, y);
            // Evaluating the derivatives of ζ takes time roughly proportional to |Im(s)|,
            // e.g., about 1.5 ms for |Im(s)| = 10^4.
            if x.is_singleton() && y.is_singleton() || y.mag() > 8192.0 {
                (re, im)
            } else {
                let (re_t, im_t) = zeta_taylor_parts(x, y);
                (re.intersection(re_t), im.intersection(im_t))
            }
        };
        (
            [
                re.intersection(const_interval!(1.0, 1.0) + bound),
                Interval::EMPTY,
            ],
            im.intersection(bound),
        )
    })
}

/// Returns enclosures of the real and imaginary parts of ζ over `x` + i `y` by
/// ζ(s) ∈ ζ(m) + ζ'(m) (s - m) + ζ''(m)/2 (s - m)^2 + ζ'''(B)/6 (s - m)^3,
/// where m is the midpoint of the box B.
///
/// For narrow boxes, this is much tighter than Arb's enclosure over the box,
/// which overestimates the variation of ζ by a factor of 10 to 1000.
fn zeta_taylor_parts(x: Interval, y: Interval) -> (Interval, Interval) {
    use crate::arb::{Acb, Arb};
    use graphest_flint_sys::{acb_add, acb_dirichlet_zeta_jet, acb_mul, acb_struct, acb_sub};
    let s = Acb::from_parts(Arb::from_interval(x), Arb::from_interval(y));
    let m = Acb::from_parts(
        Arb::from_interval(i(x.mid())),
        Arb::from_interval(i(y.mid())),
    );
    // [ζ(m), ζ'(m), ζ''(m)/2] and [ζ(B), ζ'(B), ζ''(B)/2, ζ'''(B)/6].
    let mut zm = [Acb::new(), Acb::new(), Acb::new()];
    let mut zb = [Acb::new(), Acb::new(), Acb::new(), Acb::new()];
    let mut ds = Acb::new();
    let mut t = Acb::new();
    unsafe {
        // `Acb` is a transparent wrapper of `acb_struct`.
        acb_dirichlet_zeta_jet(
            zm.as_mut_ptr().cast::<acb_struct>(),
            m.as_ptr(),
            0,
            3,
            ARB_PREC,
        );
        acb_dirichlet_zeta_jet(
            zb.as_mut_ptr().cast::<acb_struct>(),
            s.as_ptr(),
            0,
            4,
            ARB_PREC,
        );
        acb_sub(ds.as_mut_ptr(), s.as_ptr(), m.as_ptr(), ARB_PREC);
        acb_mul(t.as_mut_ptr(), zb[3].as_ptr(), ds.as_ptr(), ARB_PREC);
        acb_add(t.as_mut_ptr(), t.as_ptr(), zm[2].as_ptr(), ARB_PREC);
        acb_mul(t.as_mut_ptr(), t.as_ptr(), ds.as_ptr(), ARB_PREC);
        acb_add(t.as_mut_ptr(), t.as_ptr(), zm[1].as_ptr(), ARB_PREC);
        acb_mul(t.as_mut_ptr(), t.as_ptr(), ds.as_ptr(), ARB_PREC);
        acb_add(t.as_mut_ptr(), t.as_ptr(), zm[0].as_ptr(), ARB_PREC);
    }
    (t.real().to_interval(), t.imag().to_interval())
}

/// Returns `false` if x + i y contains the pole of ζ.
fn zeta_is_continuous(x: Interval, y: Interval) -> bool {
    !(x.contains(1.0) && y.contains(0.0))
}

#[cfg(test)]
mod precision;

#[cfg(test)]
mod tests {
    use super::*;
    use inari::*;

    #[test]
    fn digamma_point() {
        // (x, the tightest enclosure of ψ(x))
        let cases: [(f64, f64, f64); 10] = [
            (-7.25, 5.189977214956287, 5.189977214956288),
            (-5.0000000000009095, 1099511627777.706, 1099511627777.7063),
            (-4.999999999999999, -1125899906842622.4, -1125899906842622.2),
            (-3.0000000000000004, 2251799813685249.0, 2251799813685249.5),
            (
                -2.9999999999999996,
                -2251799813685246.8,
                -2251799813685246.5,
            ),
            (-2.0000009536743164, 1048576.922781574, 1048576.9227815743),
            (-1.0000000000000002, 4503599627370496.0, 4503599627370497.0),
            (
                -0.9999999999999999,
                -9007199254740992.0,
                -9007199254740991.0,
            ),
            (
                -0.4999999990686774,
                0.036489982299759506,
                0.03648998229975951,
            ),
            (0.25, -4.2274535333762655, -4.227453533376265),
        ];
        for (x, inf, sup) in cases {
            let y = arb_digamma_point(x);
            let (mut a, mut b) = (inf, sup);
            for _ in 0..4 {
                a = a.next_down();
                b = b.next_up();
            }
            assert!(a <= y.inf() && y.inf() <= inf, "{x}");
            assert!(sup <= y.sup() && y.sup() <= b, "{x}");
        }
    }

    #[test]
    fn arb_ops_sanity() {
        let xs = [
            TupperIntervalSet::from(const_dec_interval!(0.0, 0.0)),
            TupperIntervalSet::from(const_dec_interval!(0.0, 1.0)),
            TupperIntervalSet::from(const_dec_interval!(-1.0, 0.0)),
            TupperIntervalSet::from(const_dec_interval!(-1.0, 1.0)),
            TupperIntervalSet::from(const_dec_interval!(f64::NEG_INFINITY, 0.0)),
            TupperIntervalSet::from(const_dec_interval!(f64::NEG_INFINITY, 1.0)),
            TupperIntervalSet::from(const_dec_interval!(0.0, f64::INFINITY)),
            TupperIntervalSet::from(const_dec_interval!(1.0, f64::INFINITY)),
            TupperIntervalSet::from(DecInterval::ENTIRE),
        ];

        let fs = [
            TupperIntervalSet::airy_ai,
            TupperIntervalSet::airy_ai_prime,
            TupperIntervalSet::airy_bi,
            TupperIntervalSet::airy_bi_prime,
            TupperIntervalSet::chi,
            TupperIntervalSet::ci,
            TupperIntervalSet::ei,
            TupperIntervalSet::elliptic_e,
            TupperIntervalSet::elliptic_k,
            TupperIntervalSet::erfi,
            TupperIntervalSet::fresnel_c,
            TupperIntervalSet::fresnel_s,
            TupperIntervalSet::inverse_erf,
            TupperIntervalSet::inverse_erfc,
            TupperIntervalSet::li,
            TupperIntervalSet::ln_gamma,
            TupperIntervalSet::shi,
            TupperIntervalSet::si,
            TupperIntervalSet::zeta,
        ];
        for f in &fs {
            for x in &xs {
                f(x);
            }
        }

        let fs = [
            TupperIntervalSet::elliptic_e_inc,
            TupperIntervalSet::elliptic_f,
            TupperIntervalSet::im_sinc,
            TupperIntervalSet::im_zeta,
            TupperIntervalSet::re_sinc,
            TupperIntervalSet::re_zeta,
        ];
        for f in &fs {
            for x in &xs {
                for y in &xs {
                    f(x, y);
                }
            }
        }

        let fs = [
            TupperIntervalSet::bessel_i,
            TupperIntervalSet::bessel_j,
            TupperIntervalSet::bessel_k,
            TupperIntervalSet::bessel_y,
            TupperIntervalSet::gamma_inc,
        ];
        let ns = vec![-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
            .into_iter()
            .map(|n| TupperIntervalSet::from(dec_interval!(n, n).unwrap()))
            .collect::<Vec<_>>();
        for f in &fs {
            for n in &ns {
                for x in &xs {
                    f(n, x);
                }
            }
        }

        let ks = vec![-1.0, 0.0]
            .into_iter()
            .map(|k| TupperIntervalSet::from(dec_interval!(k, k).unwrap()))
            .collect::<Vec<_>>();
        for k in &ks {
            for x in &xs {
                TupperIntervalSet::lambert_w(k, x);
            }
        }

        let ns = vec![0.5, 1.0, 1.5, 2.0, 10.0]
            .into_iter()
            .map(|n| TupperIntervalSet::from(dec_interval!(n, n).unwrap()))
            .collect::<Vec<_>>();
        for n in &ns {
            for x in &xs {
                TupperIntervalSet::polylog(n, x);
            }
        }
    }

    #[test]
    fn inverse_erf() {
        use Decoration::{Dac, Trv};
        const INF: f64 = f64::INFINITY;
        let f = |a: f64, b: f64| {
            TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()))
                .inverse_erf()
                .iter()
                .map(|y| (y.x, y.d))
                .collect::<Vec<_>>()
        };

        for (a, b) in [
            (-INF, -1.0),
            (-2.0, -1.0),
            (-1.0, -1.0),
            (1.0, 1.0),
            (1.0, 2.0),
            (1.0, INF),
            (2.0, 3.0),
        ] {
            assert!(f(a, b).is_empty());
        }

        assert_eq!(
            f(0.5, 0.5),
            [(const_interval!(0.4769362762044698, 0.4769362762044699), Dac)]
        );
        assert_eq!(
            f(-0.5, -0.5),
            [(
                const_interval!(-0.4769362762044699, -0.4769362762044698),
                Dac
            )]
        );
        assert_eq!(
            f(0.9999999999999999, 0.9999999999999999),
            [(const_interval!(5.8635847487551676, 5.863584748755168), Dac)]
        );
        assert_eq!(
            f(0.25, 0.75),
            [(const_interval!(0.2253120550121781, 0.8134198475976187), Dac)]
        );
        assert_eq!(
            f(0.5, 1.0),
            [(const_interval!(0.4769362762044698, INF), Trv)]
        );
        assert_eq!(
            f(-1.0, 0.5),
            [(const_interval!(-INF, 0.4769362762044699), Trv)]
        );
        assert_eq!(
            f(0.5, 2.0),
            [(const_interval!(0.4769362762044698, INF), Trv)]
        );
        assert_eq!(f(-INF, INF), [(Interval::ENTIRE, Trv)]);
    }

    #[test]
    fn inverse_erfc() {
        use Decoration::{Dac, Trv};
        const INF: f64 = f64::INFINITY;
        let f = |a: f64, b: f64| {
            TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()))
                .inverse_erfc()
                .iter()
                .map(|y| (y.x, y.d))
                .collect::<Vec<_>>()
        };

        for (a, b) in [
            (-INF, 0.0),
            (-1.0, 0.0),
            (0.0, 0.0),
            (2.0, 2.0),
            (2.0, 3.0),
            (2.0, INF),
            (3.0, 4.0),
        ] {
            assert!(f(a, b).is_empty());
        }

        assert_eq!(f(1.0, 1.0), [(const_interval!(0.0, 0.0), Dac)]);
        assert_eq!(
            f(1.5, 1.5),
            [(
                const_interval!(-0.4769362762044699, -0.4769362762044698),
                Dac
            )]
        );
        assert_eq!(
            f(5e-324, 5e-324),
            [(const_interval!(27.213293210812946, 27.21329321081295), Dac)]
        );
        assert_eq!(
            f(1.9999999999999998, 1.9999999999999998),
            [(
                const_interval!(-5.805018683193453, -5.8050186831934525),
                Dac
            )]
        );
        assert_eq!(
            f(0.25, 0.75),
            [(const_interval!(0.2253120550121781, 0.8134198475976187), Dac)]
        );
        assert_eq!(
            f(0.0, 1.5),
            [(const_interval!(-0.4769362762044699, INF), Trv)]
        );
        assert_eq!(
            f(0.5, 2.0),
            [(const_interval!(-INF, 0.4769362762044699), Trv)]
        );
        assert_eq!(
            f(-1.0, 1.5),
            [(const_interval!(-0.4769362762044699, INF), Trv)]
        );
        assert_eq!(f(-INF, INF), [(Interval::ENTIRE, Trv)]);
    }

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
        assert!(eval(f, (0.0, 1.0), (1.5, 2.0)).is_empty());
        assert!(eval(e, (0.0, 1.0), (1.5, 2.0)).is_empty());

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
    fn accurate_at_points() {
        // `inner` is the exact value rounded outward to f64, and `outer` is 4 ulps wider on each side.
        fn check(y: TupperIntervalSet, inner: Interval, outer: Interval) {
            let y = y.into_iter().exactly_one().unwrap().x;
            assert!(inner.subset(y) && y.subset(outer), "{y:?}");
        }
        let p = |x: f64| TupperIntervalSet::from(dec_interval!(x, x).unwrap());

        check(
            p(-1e50).elliptic_e(),
            const_interval!(9.999999999999999e24, 1.0e25),
            const_interval!(9.99999999999999e24, 1.000000000000001e25),
        );
        check(
            p(-1e300).elliptic_e(),
            const_interval!(1.0e150, 1.0000000000000002e150),
            const_interval!(9.999999999999993e149, 1.0000000000000009e150),
        );
        check(
            p(1e-3).fresnel_s(),
            const_interval!(5.235987755982065e-10, 5.235987755982066e-10),
            const_interval!(5.235987755982061e-10, 5.23598775598207e-10),
        );
        check(
            p(1e-10).fresnel_s(),
            const_interval!(5.235987755982989e-31, 5.23598775598299e-31),
            const_interval!(5.2359877559829855e-31, 5.235987755982993e-31),
        );
        check(
            p(1e-100).fresnel_s(),
            const_interval!(5.2359877559829885e-301, 5.235987755982989e-301),
            const_interval!(5.235987755982985e-301, 5.235987755982993e-301),
        );
        check(
            p(-1e-8).zeta(),
            const_interval!(-0.4999999908106148, -0.49999999081061475),
            const_interval!(-0.499999990810615, -0.4999999908106145),
        );
        check(
            p(-1e-17).zeta(),
            const_interval!(-0.5, -0.49999999999999994),
            const_interval!(-0.5000000000000002, -0.4999999999999997),
        );
        check(
            p(-1e-300).zeta(),
            const_interval!(-0.5, -0.49999999999999994),
            const_interval!(-0.5000000000000002, -0.4999999999999997),
        );
        check(
            p(1e-300).gamma_inc(&p(1e-300)),
            const_interval!(690.1983122333121, 690.1983122333122),
            const_interval!(690.1983122333116, 690.1983122333127),
        );
    }

    #[test]
    fn gamma_near_minimum() {
        // `inner` is the exact range rounded outward to f64.
        fn check(y: TupperIntervalSet, inner: Interval) {
            let y = y.into_iter().exactly_one().unwrap().x;
            assert!(inner.subset(y), "{y:?}");
        }
        let x = |a: f64, b: f64| TupperIntervalSet::from(dec_interval!(a, b).unwrap());

        check(
            x(1.4616314141522897, 1.4616328757844348).gamma(None),
            const_interval!(0.8856031944108886, 0.8856031944111176),
        );
        check(
            x(1.4616314141522897, 1.4616328757844348).ln_gamma(),
            const_interval!(-0.12148629053584961, -0.1214862905355912),
        );
        // Γ(x) = π / (sin(π x) Γ(1 - x)), where 1 - x is close to the minimum point of Γ.
        check(
            x(-0.4616322449683622, -0.4616320449683622).gamma(None),
            const_interval!(-3.5733315150423666, -3.5733312430974165),
        );
    }

    #[test]
    fn polylog_large_order() {
        let p = |x: f64| TupperIntervalSet::from(dec_interval!(x, x).unwrap());
        let single = |y: TupperIntervalSet| y.into_iter().exactly_one().unwrap().x;

        // x ≤ Liₙ(x) ≤ x (1 + x 2^(-n)/(1 - x)) for 0 ≤ x < 1, and x ≤ Liₙ(x) ≤ x (1 - |x| 2^(-n)) for x < 0.
        let y = single(p(1000.0).polylog(&p(0.5)));
        assert!(y.subset(const_interval!(0.5, 0.5000000000000001)), "{y:?}");
        let y = single(p(100.0).polylog(&p(-1e10)));
        assert!(
            y.subset(const_interval!(-1e10, -9999999999.999998)),
            "{y:?}"
        );
        let y = single(p(1e15).polylog(&p(-1e170)));
        assert!(
            y.subset(interval!(-1e170, (-1e170f64).next_up()).unwrap()),
            "{y:?}"
        );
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
    fn lambert_w() {
        use Decoration::*;
        // -1/e rounded down and up.
        const RD: f64 = -0.36787944117144233;
        const RU: f64 = -0.3678794411714423;
        const INF: f64 = f64::INFINITY;
        const NEG_INF: f64 = f64::NEG_INFINITY;

        // (k, x, an interval that W_k(x) must contain or `None` for ∅, decoration)
        let cases = [
            (
                0.0,
                (RU, RU),
                Some((-0.9999999846957459, -0.9999999846957458)),
                Com,
            ),
            (0.0, (RD, RU), Some((-1.0, -0.9999999846957458)), Trv),
            (0.0, (RD, RD), None, Trv),
            (0.0, (NEG_INF, RD), None, Trv),
            (0.0, (-1.0, -0.5), None, Trv),
            (
                0.0,
                (-0.1, 1.0),
                Some((-0.11183255915896298, 0.567143290409784)),
                Com,
            ),
            (
                0.0,
                (f64::MAX, f64::MAX),
                Some((703.2270331047702, 703.2270331047703)),
                Com,
            ),
            (0.0, (0.0, INF), Some((0.0, INF)), Dac),
            (0.0, (NEG_INF, INF), Some((-1.0, INF)), Trv),
            (
                -1.0,
                (RU, RU),
                Some((-1.0000000153042543, -1.000000015304254)),
                Com,
            ),
            (-1.0, (RD, RU), Some((-1.0000000153042543, -1.0)), Trv),
            (-1.0, (RD, RD), None, Trv),
            (-1.0, (NEG_INF, RD), None, Trv),
            (-1.0, (-1.0, -0.5), None, Trv),
            (-1.0, (0.0, 0.0), None, Trv),
            (-1.0, (0.0, 1.0), None, Trv),
            (
                -1.0,
                (-0.2, -0.1),
                Some((-3.5771520639572976, -2.542641357773526)),
                Com,
            ),
            (-1.0, (-0.1, 0.0), Some((NEG_INF, -3.577152063957297)), Trv),
            (
                -1.0,
                (-5e-324, -5e-324),
                Some((-751.0615595398791, -751.061559539879)),
                Com,
            ),
            (-1.0, (NEG_INF, INF), Some((NEG_INF, -1.0)), Trv),
        ];
        for (k, (a, b), y, d) in cases {
            let k = TupperIntervalSet::from(dec_interval!(k, k).unwrap());
            let x = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()));
            let ys = k.lambert_w(&x);
            match y {
                Some((y0, y1)) => {
                    assert_eq!(ys.len(), 1);
                    assert!(interval!(y0, y1)
                        .unwrap()
                        .subset(ys.iter().next().unwrap().x));
                }
                None => assert!(ys.is_empty()),
            }
            assert_eq!(ys.decoration(), d);
        }
    }

    #[test]
    fn fresnel_enclosures() {
        let c = TupperIntervalSet::fresnel_c as fn(&TupperIntervalSet) -> TupperIntervalSet;
        let s = TupperIntervalSet::fresnel_s;
        let inf = f64::INFINITY;
        let ulp = 1.2e-16;
        // (f, x, y, tol), where y is the range of f over x rounded outward.
        let cases = [
            (c, (1e20, 1e20), (0.49999999999999994, 0.5), ulp),
            (s, (1e20, 1e20), (0.49999999999999994, 0.5), ulp),
            (c, (-1e20, -1e20), (-0.5, -0.49999999999999994), ulp),
            (
                c,
                (1e10, inf),
                (0.49999999996816896, 0.5000000000318311),
                1e-14,
            ),
            (
                s,
                (0.001, 0.0010001),
                (5.235987755982065e-10, 5.23755870939373e-10),
                1e-20,
            ),
            (s, (0.0, 1e-5), (0.0, 5.23598775598299e-16), 1e-22),
            (
                s,
                (-0.1, 0.1),
                (-0.0005235895476122108, 0.0005235895476122108),
                1e-18,
            ),
            (
                s,
                (-1.0, 1.0),
                (-0.4382591473903548, 0.4382591473903548),
                1e-15,
            ),
            (
                c,
                (0.99, 1.01),
                (0.7797358102198937, 0.7798934003768229),
                1e-15,
            ),
            (c, (2.0, 2.5), (0.457413009641777, 0.640806840445254), 1e-15),
            (
                s,
                (2.0, 2.5),
                (0.34341567836369824, 0.6289396585401118),
                1e-15,
            ),
            (
                c,
                (1.0, inf),
                (0.32105618641067807, 0.7798934003768229),
                1e-15,
            ),
            (
                s,
                (1.0, inf),
                (0.34341567836369824, 0.7139722140219397),
                1e-15,
            ),
            (c, (0.0, inf), (0.0, 0.7798934003768229), 0.0),
            (
                c,
                (-0.0038, 24.6),
                (-0.0037999999998044954, 0.7798934003768229),
                1e-15,
            ),
            (
                c,
                (-inf, inf),
                (-0.7798934003768229, 0.7798934003768229),
                0.0,
            ),
        ];
        for (f, (a, b), (y_inf, y_sup), tol) in cases {
            let x = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap()));
            let r = f(&x)
                .iter()
                .fold(Interval::EMPTY, |acc, r| acc.convex_hull(r.x));
            assert!(r.inf() <= y_inf && r.sup() >= y_sup, "{:?}", r);
            assert!(r.inf() >= y_inf - tol && r.sup() <= y_sup + tol, "{:?}", r);
        }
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
    fn zeta_complex() {
        use std::time::{Duration, Instant};

        fn re_im(a: f64, b: f64, c: f64, d: f64) -> (Vec<Interval>, Vec<Interval>) {
            let re_x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            let im_x = TupperIntervalSet::from(dec_interval!(c, d).unwrap());
            let re = re_x.re_zeta(&im_x).iter().map(|y| y.x).collect();
            let im = re_x.im_zeta(&im_x).iter().map(|y| y.x).collect();
            (re, im)
        }

        let inf = f64::INFINITY;

        let (re, im) = re_im(1.0, 1.0, 0.0, 0.0);
        assert!(re.is_empty() && im.is_empty());

        let (re, im) = re_im(0.5, 2.0, 0.0, 0.0);
        assert_eq!(re.len(), 2);
        assert!(re[0].sup() < -1.46 && re[0].contains(-1.4603545088095868));
        assert!(re[1].inf() > 1.64 && re[1].contains(1.6449340668482264));
        assert_eq!(im, [const_interval!(0.0, 0.0)]);

        // ζ(2 + i) = 1.15035570325490267… - 0.43753086591960788…i,
        // ζ(3 + i) = 1.10721440843140919… - 0.14829086717817534…i.
        let (re, im) = re_im(2.0, 3.0, 1.0, inf);
        assert_eq!(re.len(), 1);
        assert!(re[0].contains(1.1503557032549028) && re[0].contains(1.1072144084314093));
        assert!(re[0].subset(const_interval!(0.2499, 1.7501)));
        assert_eq!(im.len(), 1);
        assert!(im[0].contains(-0.4375308659196079) && im[0].contains(-0.14829086717817536));
        assert!(im[0].subset(const_interval!(-0.7501, 0.7501)));

        // ζ(2.5 + 50i) = 0.84080324990760171… + 0.07861886319559578…i.
        let (re, im) = re_im(2.5, 2.5, 50.0, 50.0);
        assert!(re[0].contains(0.8408032499076017) && re[0].wid() < 1e-14);
        assert!(im[0].contains(0.07861886319559579) && im[0].wid() < 1e-14);

        let start = Instant::now();
        let (re, im) = re_im(0.5, 0.5, 1e20, 1e20);
        assert_eq!(re, [Interval::ENTIRE]);
        assert_eq!(im, [Interval::ENTIRE]);
        let (re, im) = re_im(2.0, 2.0, 1e18, 1e18);
        assert!(re[0].subset(const_interval!(0.2499, 1.7501)));
        assert!(im[0].subset(const_interval!(-0.7501, 0.7501)));
        // Away from where Arb uses the Riemann–Siegel formula, it is slow for large |Im(s)|
        // and does not finish for wide Re(s). There, |ζ(s) - 1| ≤ 2^-17 (1 + 2/16) < 1e-5 for Re(s) ≥ 17.
        let (re, im) = re_im(17.0, 17.0, 1e10, 1e10);
        assert!(re[0].subset(const_interval!(0.99999, 1.00001)));
        assert!(im[0].subset(const_interval!(-0.00001, 0.00001)));
        let (re, im) = re_im(-50.0, -50.0, 1e10, 1e10);
        assert_eq!(re, [Interval::ENTIRE]);
        assert_eq!(im, [Interval::ENTIRE]);
        let (re, im) = re_im(0.0, 1.0, 5000.0, 5000.0);
        assert_eq!(re, [Interval::ENTIRE]);
        assert_eq!(im, [Interval::ENTIRE]);
        assert!(start.elapsed() < Duration::from_secs(1));

        // Narrow boxes, where Arb overestimates the variation of ζ by a factor of 14 and 1000.
        let (re, _) = re_im(0.5, 0.501, 14.13, 14.131);
        assert!(re[0].contains(0.00046878475944650826) && re[0].contains(0.001377976816763797));
        assert!(re[0].wid() < 1e-3, "{re:?}");
        let (re, _) = re_im(-0.001, -0.000999999999, -5e-13, 5e-13);
        assert!(re[0].contains(-0.499082063645237) && re[0].contains(-0.4990820636461539));
        assert!(re[0].wid() < 2e-12, "{re:?}");
    }

    fn bessel_k_single(n: f64, x: Interval) -> DecInterval {
        let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
        let x = TupperIntervalSet::from(DecInterval::new(x));
        let ys = n.bessel_k(&x);
        assert_eq!(ys.iter().count(), 1);
        let y = ys.iter().next().unwrap();
        DecInterval::set_dec(y.x, y.d)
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

    fn eval(f: fn(&TupperIntervalSet) -> TupperIntervalSet, x: Interval) -> Interval {
        let ys = f(&TupperIntervalSet::from(DecInterval::new(x)));
        assert_eq!(ys.len(), 1);
        ys.iter().next().unwrap().x
    }

    /// Asserts that `y` contains `[lo, hi]` and exceeds it by at most 4 ulps on each side.
    fn assert_tight(y: Interval, lo: f64, hi: f64) {
        let lo_min = (0..4).fold(lo, |x, _| x.next_down());
        let hi_max = (0..4).fold(hi, |x, _| x.next_up());
        assert!(
            lo_min <= y.inf() && y.inf() <= lo,
            "{y:?} ⊉ [{lo:e}, {hi:e}]"
        );
        assert!(
            hi <= y.sup() && y.sup() <= hi_max,
            "{y:?} ⊉ [{lo:e}, {hi:e}]"
        );
    }

    #[test]
    fn erf() {
        let f = TupperIntervalSet::erf;
        let inf = f64::INFINITY;
        assert_tight(
            eval(f, const_interval!(0.5, 0.5)),
            0.5204998778130465,
            0.5204998778130466,
        );
        assert_tight(eval(f, const_interval!(0.0, 5.0)), 0.0, 0.9999999999984626);
        assert_tight(
            eval(f, const_interval!(-1.0, 3.0)),
            -0.8427007929497149,
            0.9999779095030015,
        );
        assert_tight(
            eval(f, interval!(-inf, 5.0).unwrap()),
            -1.0,
            0.9999999999984626,
        );
        assert_tight(
            eval(f, interval!(5.0, inf).unwrap()),
            0.9999999999984625,
            1.0,
        );
        assert_tight(eval(f, Interval::ENTIRE), -1.0, 1.0);
    }

    #[test]
    fn erfc() {
        let f = TupperIntervalSet::erfc;
        let inf = f64::INFINITY;
        assert_tight(
            eval(f, const_interval!(0.0, 5.0)),
            1.5374597944280347e-12,
            1.0,
        );
        assert_tight(
            eval(f, const_interval!(-1.0, 3.0)),
            2.209049699858544e-5,
            1.842700792949715,
        );
        assert_tight(eval(f, const_interval!(27.0, 28.0)), 0.0, 5.2371e-319);
        assert_tight(
            eval(f, interval!(5.0, inf).unwrap()),
            0.0,
            1.537459794428035e-12,
        );
        assert_tight(eval(f, interval!(-inf, 0.0).unwrap()), 1.0, 2.0);
        assert_tight(eval(f, Interval::ENTIRE), 0.0, 2.0);
    }

    #[test]
    fn erfi() {
        let f = TupperIntervalSet::erfi;
        let inf = f64::INFINITY;
        let max = f64::MAX;

        // erfi(26.7) < MAX < erfi(27).
        assert!(arb_erfi_ru(const_interval!(26.7, 26.7)) < max);
        assert_eq!(arb_erfi_rd(const_interval!(27.0, 27.0)), max);

        assert_tight(
            eval(f, const_interval!(0.5, 0.5)),
            0.6149520946965109,
            0.614952094696511,
        );
        assert_tight(
            eval(f, const_interval!(1e-19, 1e-19)),
            1.1283791670955125e-19,
            1.1283791670955128e-19,
        );
        let y = eval(f, const_interval!(1e-20, 1e-19));
        assert!(y.inf() <= 1.1283791670955124e-20 && 1.1283791670955128e-19 <= y.sup());
        assert!(y.inf() > 0.0 && y.sup() < 1.2e-19);
        assert_tight(eval(f, const_interval!(0.0, 5.0)), 0.0, 8298273880.676804);
        assert_tight(
            eval(f, const_interval!(-2.0, 5.0)),
            -18.564802414575553,
            8298273880.676804,
        );
        assert_tight(
            eval(f, const_interval!(26.0, 27.0)),
            8.314637164730987e291,
            inf,
        );
        assert_eq!(
            eval(f, const_interval!(26.9, 27.1)),
            interval!(max, inf).unwrap()
        );
        assert_eq!(
            eval(f, const_interval!(1e3, 1e4)),
            interval!(max, inf).unwrap()
        );
        assert_eq!(
            eval(f, const_interval!(1e300, 1e300)),
            interval!(max, inf).unwrap()
        );
        assert_eq!(
            eval(f, const_interval!(-1e300, -1e300)),
            interval!(-inf, -max).unwrap()
        );
        assert_eq!(
            eval(f, interval!(1e300, inf).unwrap()),
            interval!(max, inf).unwrap()
        );
        assert_eq!(
            eval(f, interval!(-inf, -1e300).unwrap()),
            interval!(-inf, -max).unwrap()
        );
        assert_tight(
            eval(f, interval!(-inf, 5.0).unwrap()),
            -inf,
            8298273880.676804,
        );
        assert_tight(
            eval(f, interval!(-5.0, inf).unwrap()),
            -8298273880.676804,
            inf,
        );
        assert_eq!(eval(f, Interval::ENTIRE), Interval::ENTIRE);

        let y = eval(f, const_interval!(26.7, 26.71));
        assert!(y.inf() <= 8.499867261268985e307 && 1.4494591189327311e308 <= y.sup());
        assert!(y.sup() < inf);
    }

    #[test]
    fn re_im_sinc() {
        type Point<'a> = (f64, f64, &'a str, &'a str);
        // (x, y, the maximum allowed widths of the real and imaginary parts,
        //  points (x, y, Re sinc(x + i y), Im sinc(x + i y)) in the box)
        let cases: [(Interval, Interval, f64, f64, &[Point]); 9] = [
            (
                const_interval!(-0.01, 0.01),
                const_interval!(-0.01, 0.01),
                3.4e-5,
                6.7e-5,
                &[
                    (
                        -0.01,
                        -0.01,
                        "0.9999999996666666666710758",
                        "-3.333333333174603313381854e-5",
                    ),
                    (-0.01, 0.0, "0.9999833334166664682535499", "0"),
                    (
                        -0.01,
                        0.01,
                        "0.9999999996666666666710758",
                        "3.333333333174603313381854e-5",
                    ),
                    (0.0, -0.01, "1.000016666750000198413668", "0"),
                    (0.0, 0.0, "1", "0"),
                ],
            ),
            (
                const_interval!(0.0, 0.01),
                const_interval!(0.0, 0.01),
                3.4e-5,
                3.4e-5,
                &[
                    (0.0, 0.01, "1.000016666750000198413668", "0"),
                    (
                        0.005,
                        0.005,
                        "0.9999999999791666666666839",
                        "-8.333333333308532092976449e-6",
                    ),
                    (0.01, 0.0, "0.9999833334166664682535499", "0"),
                    (
                        0.01,
                        0.01,
                        "0.9999999996666666666710758",
                        "-3.333333333174603313381854e-5",
                    ),
                ],
            ),
            (
                const_interval!(0.6, 0.61),
                const_interval!(0.0, 0.01),
                2.1e-3,
                2.1e-3,
                &[
                    (0.6, 0.0, "0.9410707889917255996179709", "0"),
                    (
                        0.6,
                        0.01,
                        "0.9410856939445747282270612",
                        "-0.001928938722875607758367362",
                    ),
                    (0.61, 0.0, "0.9391269837712807586602551", "0"),
                    (
                        0.61,
                        0.01,
                        "0.939141830822950943604468",
                        "-0.001958691018178194006442998",
                    ),
                ],
            ),
            (
                const_interval!(-1.0, 1.0),
                const_interval!(-1.0, 1.0),
                0.43,
                0.75,
                &[
                    (
                        -1.0,
                        -1.0,
                        "0.9667107481003567015405623",
                        "-0.3317468333156205932854801",
                    ),
                    (-1.0, 0.0, "0.8414709848078965066525023", "0"),
                    (
                        -1.0,
                        1.0,
                        "0.9667107481003567015405623",
                        "0.3317468333156205932854801",
                    ),
                    (0.0, -1.0, "1.175201193643801456882382", "0"),
                ],
            ),
            (
                const_interval!(0.0, 0.0),
                const_interval!(-0.5, 0.5),
                0.043,
                1e-18,
                &[
                    (0.0, -0.5, "1.042190610987494723244851", "0"),
                    (0.0, 0.0, "1", "0"),
                ],
            ),
            (
                const_interval!(1.0, 1.25),
                const_interval!(0.5, 0.75),
                0.17,
                0.17,
                &[
                    (
                        1.0,
                        0.5,
                        "0.8717112232038682219481411",
                        "-0.1543066164665997171515089",
                    ),
                    (
                        1.0,
                        0.75,
                        "0.9105044085667251992700738",
                        "-0.2385786800061620335134283",
                    ),
                    (
                        1.25,
                        0.5,
                        "0.78332751618717367594086",
                        "-0.1818806042657713581591102",
                    ),
                    (
                        1.25,
                        0.75,
                        "0.8142420216622312880495035",
                        "-0.2811093293564085495070222",
                    ),
                ],
            ),
            (
                const_interval!(3.0, 3.01),
                const_interval!(1.0, 1.01),
                0.009,
                0.009,
                &[
                    (
                        3.0,
                        1.0,
                        "-0.05101617088367938624571919",
                        "-0.3708080642731903903617523",
                    ),
                    (
                        3.0,
                        1.01,
                        "-0.0531208461987986683478223",
                        "-0.3750410395514103336349099",
                    ),
                    (
                        3.01,
                        1.0,
                        "-0.05522790784110595893511114",
                        "-0.3687085384409697749196921",
                    ),
                    (
                        3.01,
                        1.01,
                        "-0.05734867518597444451150582",
                        "-0.3729150659019722659156538",
                    ),
                ],
            ),
            (
                const_interval!(0.0, 1.0),
                const_interval!(0.0, 0.0),
                0.159,
                0.0,
                &[
                    (0.0, 0.0, "1", "0"),
                    (1.0, 0.0, "0.8414709848078965066525023", "0"),
                ],
            ),
            (
                const_interval!(-2.0, 2.0),
                const_interval!(0.0, 0.0),
                0.546,
                0.0,
                &[
                    (0.0, 0.0, "1", "0"),
                    (2.0, 0.0, "0.4546487134128408476980099", "0"),
                ],
            ),
        ];
        for (x, y, re_tol, im_tol, pts) in cases {
            let xs = TupperIntervalSet::from(DecInterval::new(x));
            let ys = TupperIntervalSet::from(DecInterval::new(y));
            let re = xs.re_sinc(&ys);
            let im = xs.im_sinc(&ys);
            assert_eq!(re.decoration(), Decoration::Com);
            assert_eq!(im.decoration(), Decoration::Com);
            let re = re
                .iter()
                .map(|y| y.x)
                .fold(Interval::EMPTY, Interval::convex_hull);
            let im = im
                .iter()
                .map(|y| y.x)
                .fold(Interval::EMPTY, Interval::convex_hull);
            for &(px, py, re_exp, im_exp) in pts {
                assert!(x.contains(px) && y.contains(py));
                let re_exp = interval!(&format!("[{re_exp}]")).unwrap();
                let im_exp = interval!(&format!("[{im_exp}]")).unwrap();
                assert!(re_exp.subset(re), "{x:?} {y:?}: {re:?} ⊉ {re_exp:?}");
                assert!(im_exp.subset(im), "{x:?} {y:?}: {im:?} ⊉ {im_exp:?}");
            }
            assert!(re.wid() <= re_tol, "{x:?} {y:?}: {re:?} is too loose");
            assert!(im.wid() <= im_tol, "{x:?} {y:?}: {im:?} is too loose");
        }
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

    #[test]
    fn ln_gamma() {
        // Checks that ln Γ([a, b]) contains `inner` and is contained in `outer`.
        let check = |a: f64, b: f64, inner: Interval, outer: Interval, dec: Decoration| {
            let y = TupperIntervalSet::from(DecInterval::new(interval!(a, b).unwrap())).ln_gamma();
            let hull = y.iter().fold(Interval::EMPTY, |h, y| h.convex_hull(y.x));
            assert!(
                inner.subset(hull) && hull.subset(outer),
                "{a}, {b}: {hull:?}"
            );
            assert_eq!(y.decoration(), dec);
        };
        let iv = |a: f64, b: f64| interval!(a, b).unwrap();
        check(
            10.0,
            20.0,
            iv(12.8018274800815, 39.3398841871994),
            iv(12.8018, 39.34),
            Decoration::Dac,
        );
        check(
            1e-320,
            1e-300,
            iv(690.7755278982138, 736.827240890973),
            iv(690.77, 736.83),
            Decoration::Dac,
        );
        check(
            1e-12,
            1.0,
            iv(0.0, 27.63102111592797),
            iv(-1e-15, 27.6311),
            Decoration::Dac,
        );
        check(
            5.0,
            f64::INFINITY,
            iv(3.1780539, f64::MAX),
            iv(3.178, f64::INFINITY),
            Decoration::Dac,
        );
        check(
            0.0,
            2.0,
            iv(-0.12148629053584, f64::MAX),
            iv(-0.1214862905358497, f64::INFINITY),
            Decoration::Trv,
        );
        check(
            -1.0,
            1.0,
            iv(0.0, f64::MAX),
            iv(-1e-15, f64::INFINITY),
            Decoration::Trv,
        );
    }

    #[test]
    fn polylog() {
        use Decoration::{Dac, Trv};
        const INF: f64 = f64::INFINITY;
        fn f(n: f64, a: f64, b: f64) -> TupperIntervalSet {
            let n = TupperIntervalSet::from(dec_interval!(n, n).unwrap());
            let x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            n.polylog(&x)
        }

        // `inner` is the exact range rounded outward to f64.
        let check = |n: f64, a: f64, b: f64, inner: Interval, outer: Interval, d: Decoration| {
            let y = f(n, a, b).into_iter().exactly_one().unwrap();
            assert!(inner.subset(y.x) && y.x.subset(outer), "{y:?}");
            assert_eq!(y.d, d);
        };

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
            1.0,
            0.0,
            1.0,
            const_interval!(0.0, INF),
            const_interval!(0.0, INF),
            Trv,
        );

        // Undefined.
        for (n, a, b) in [(0.5, 1.0, 1.0), (1.0, 1.0, INF), (2.0, 1.5, 2.0)] {
            assert!(f(n, a, b).is_empty());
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
    }

    fn branched_set(xs: [f64; 2], d: Decoration) -> TupperIntervalSet {
        use crate::interval_set::Branch;
        xs.into_iter()
            .enumerate()
            .map(|(i, x)| {
                TupperInterval::new(
                    DecInterval::set_dec(interval!(x, x).unwrap(), d),
                    BranchMap::new().inserted(Site::new(0), Branch::new(i as u8)),
                )
            })
            .collect()
    }

    #[test]
    fn undefined_piece_lowers_decoration() {
        // The second piece is outside the domain of each function.
        let xs = branched_set([0.5, 1.5], Decoration::Def);
        for ys in [xs.acos(), xs.asin(), xs.atanh()] {
            assert_eq!(ys.len(), 1);
            assert_eq!(ys.decoration(), Decoration::Trv);
        }
        let xs = branched_set([1.0, -1.0], Decoration::Def);
        let ys = xs.ln();
        assert_eq!(ys.len(), 1);
        assert_eq!(ys.decoration(), Decoration::Trv);
        let n = TupperIntervalSet::from(const_dec_interval!(0.0, 0.0));
        let ys = n.bessel_k(&xs);
        assert_eq!(ys.len(), 1);
        assert_eq!(ys.decoration(), Decoration::Trv);
        // The second piece is a pole.
        let xs = branched_set([1.0, 0.0], Decoration::Def);
        let ys = xs.gamma(None);
        assert_eq!(ys.len(), 1);
        assert_eq!(ys.decoration(), Decoration::Trv);

        let xs = branched_set([0.5, -0.5], Decoration::Def);
        assert_eq!(xs.acos().decoration(), Decoration::Def);
        let xs = branched_set([1.0, 2.0], Decoration::Def);
        assert_eq!(n.bessel_k(&xs).decoration(), Decoration::Def);
    }

    #[test]
    fn zeta_pole_piece_lowers_decoration() {
        let im = TupperIntervalSet::from(const_dec_interval!(0.0, 0.0));

        // ζ is undefined at the pole s = 1.
        let re = branched_set([1.0, 2.0], Decoration::Com);
        for ys in [re.zeta(), re.re_zeta(&im), re.im_zeta(&im)] {
            assert_eq!(ys.len(), 1);
            assert_eq!(ys.decoration(), Decoration::Trv);
        }

        let re = branched_set([2.0, 3.0], Decoration::Com);
        assert_eq!(re.zeta().decoration(), Decoration::Dac);
        assert_eq!(re.re_zeta(&im).decoration(), Decoration::Com);
        assert_eq!(re.im_zeta(&im).decoration(), Decoration::Com);

        // The unused second piece of sinc must not lower the decoration.
        let im = TupperIntervalSet::from(const_dec_interval!(1.0, 1.0));
        assert_eq!(re.re_sinc(&im).decoration(), Decoration::Com);
        assert_eq!(re.im_sinc(&im).decoration(), Decoration::Com);
    }

    #[test]
    fn sin_cos_tan_tightness() {
        type F = fn(&TupperIntervalSet) -> TupperIntervalSet;
        let tan: F = |x| x.tan(None);
        // (f, x, the tightest enclosure of f(x))
        let cases: [(F, f64, f64, f64, f64); 9] = [
            (
                TupperIntervalSet::sin,
                1.5707962267948965,
                1.5707964267948966,
                0.9999999999999949,
                1.0,
            ),
            (
                TupperIntervalSet::sin,
                1.5707,
                1.57079,
                0.9999999953605743,
                0.9999999999799859,
            ),
            (
                TupperIntervalSet::sin,
                -1.5707964267948966,
                -1.5707962267948965,
                -1.0,
                -0.9999999999999949,
            ),
            (
                TupperIntervalSet::sin,
                1000001.9283594938,
                1000001.928361494,
                0.9999999999994998,
                1.0,
            ),
            (
                TupperIntervalSet::cos,
                -0.0001,
                0.0001,
                0.9999999949999999,
                1.0,
            ),
            (
                TupperIntervalSet::cos,
                0.0001,
                0.0002,
                0.99999998,
                0.999999995,
            ),
            (
                TupperIntervalSet::cos,
                3.14159,
                3.1416,
                -1.0,
                -0.999999999973015,
            ),
            (
                TupperIntervalSet::cos,
                999997.2159705134,
                999997.2159710135,
                -0.9999999999998751,
                -0.9999999999994998,
            ),
            // Arb's enclosure is unbounded.
            (
                tan,
                -11.00557428756428,
                -10.99557428756428,
                99.99666664441511,
                320093487876740.06,
            ),
        ];
        for (f, a, b, inf, sup) in cases {
            let y = f(&TupperIntervalSet::from(DecInterval::new(
                interval!(a, b).unwrap(),
            )));
            assert_eq!(y.len(), 1);
            let y = y.iter().next().unwrap().x;
            assert!(
                inf.next_down().next_down() <= y.inf() && y.inf() <= inf,
                "{a}, {b}: {y:?}"
            );
            assert!(
                sup <= y.sup() && y.sup() <= sup.next_up().next_up(),
                "{a}, {b}: {y:?}"
            );
        }
    }

    #[test]
    fn acosh() {
        let f = TupperIntervalSet::acosh;
        let iv = |a: f64, b: f64| interval!(a, b).unwrap();
        // Wide inputs.
        assert_tight(
            eval(f, iv(1.0000000000000002, 2.0)),
            2.1073424255447014e-8,
            1.3169578969248168,
        );
        assert_tight(
            eval(f, iv(1.5, 1e10)),
            0.9624236501192068,
            23.718998110500404,
        );
        assert_tight(eval(f, iv(2.0, 3.0)), 1.3169578969248166, 1.762747174039086);
        assert_tight(
            eval(f, iv(1e300, f64::MAX)),
            691.4686750787736,
            710.475860073944,
        );
        assert_tight(eval(f, iv(0.5, 2.0)), 0.0, 1.3169578969248168);
        assert_tight(eval(f, iv(1.0, f64::INFINITY)), 0.0, f64::INFINITY);
    }

    #[test]
    fn asinh() {
        let f = TupperIntervalSet::asinh;
        let iv = |a: f64, b: f64| interval!(a, b).unwrap();
        // Wide inputs.
        assert_tight(
            eval(f, iv(-1.0, 1.0)),
            -0.881373587019543,
            0.881373587019543,
        );
        assert_tight(eval(f, iv(0.0, 1e10)), 0.0, 23.718998110500404);
        assert_tight(
            eval(f, iv(-f64::MAX, f64::MAX)),
            -710.475860073944,
            710.475860073944,
        );
        assert_tight(eval(f, iv(2.0, 10.0)), 1.4436354751788103, 2.99822295029797);
        assert_tight(
            eval(f, iv(f64::NEG_INFINITY, 1.0)),
            f64::NEG_INFINITY,
            0.881373587019543,
        );
        // The sign of the input is preserved.
        let y = eval(f, iv(0.0, 1e-3));
        assert_eq!(y.inf(), 0.0);
        assert!(0.0009999998333334085 <= y.sup() && y.sup() <= 1e-3);
    }

    #[test]
    fn atanh() {
        let f = TupperIntervalSet::atanh;
        let iv = |a: f64, b: f64| interval!(a, b).unwrap();
        // For x < 0, where Arb's ball can be much wider than the range.
        let y = eval(f, iv(-0.995, -0.9925));
        assert!(
            iv(-2.9944807084449314, -2.7911211950610557).subset(y)
                && y.subset(iv(-2.9944808, -2.7911211)),
            "{y:?}"
        );
        // Wide inputs.
        assert_tight(
            eval(f, iv(-0.9999, -0.999)),
            -4.951718775643099,
            -3.8002011672501994,
        );
        assert_tight(
            eval(f, iv(-0.5, 0.25)),
            -0.5493061443340549,
            0.25541281188299536,
        );
        assert_tight(
            eval(f, iv(-0.9, 0.9)),
            -1.4722194895832204,
            1.4722194895832204,
        );
        // The sign of the input is preserved.
        let y = eval(f, iv(0.0, 1e-3));
        assert_eq!(y.inf(), 0.0);
        assert!(0.0010000003333335335 <= y.sup() && y.sup() <= 1.00001e-3);
    }

    fn iv(a: f64, b: f64) -> Interval {
        interval!(a, b).unwrap()
    }

    /// Asserts that the hull of `y` contains `inner` and is contained in `outer`,
    /// and that the decoration of `y` is `dec`.
    fn assert_between(y: TupperIntervalSet, inner: Interval, outer: Interval, dec: Decoration) {
        let hull = y.iter().fold(Interval::EMPTY, |h, y| h.convex_hull(y.x));
        assert!(
            inner.subset(hull) && hull.subset(outer),
            "{inner:?} ⊆ {hull:?} ⊆ {outer:?}"
        );
        assert_eq!(y.decoration(), dec);
    }

    #[test]
    fn asin() {
        let f = |a: f64, b: f64| TupperIntervalSet::from(DecInterval::new(iv(a, b))).asin();
        let pi_2 = Interval::FRAC_PI_2;
        assert_tight(
            eval(TupperIntervalSet::asin, iv(0.5, 0.5)),
            0.5235987755982988,
            0.5235987755982989,
        );
        // Arb's asin is accurate to several ulps.
        assert_between(
            f(-0.3, -0.3),
            iv(-0.3046926540153975, -0.30469265401539747),
            iv(-0.304692654015398, -0.304692654015397),
            Decoration::Dac,
        );
        assert_between(
            f(0.0, 0.9),
            iv(0.0, 1.1197695149986342),
            iv(0.0, 1.1198),
            Decoration::Dac,
        );
        assert_between(
            f(-0.9, 0.0),
            iv(-1.1197695149986342, 0.0),
            iv(-1.1198, 0.0),
            Decoration::Dac,
        );
        assert_between(
            f(-1.0, 1.0),
            (-pi_2).convex_hull(pi_2),
            (-pi_2).convex_hull(pi_2),
            Decoration::Dac,
        );
        assert_between(f(1.0, 1.0), pi_2, pi_2, Decoration::Dac);
        assert_between(
            f(0.5, 1.5),
            iv(0.5235987755982989, 1.5707963267948966),
            iv(0.5235987755982988, 1.5707963267948968),
            Decoration::Trv,
        );
        assert!(f(1.5, 2.0).is_empty());
    }

    #[test]
    fn acos() {
        let f = |a: f64, b: f64| TupperIntervalSet::from(DecInterval::new(iv(a, b))).acos();
        let pi = Interval::PI;
        assert_tight(
            eval(TupperIntervalSet::acos, iv(0.5, 0.5)),
            1.0471975511965976,
            1.0471975511965979,
        );
        assert_tight(
            eval(TupperIntervalSet::acos, iv(-0.3, -0.3)),
            1.875488980810294,
            1.8754889808102941,
        );
        assert_between(
            f(0.0, 0.9),
            iv(0.4510268117962624, 1.5707963267948966),
            iv(0.451, 1.5707963267948968),
            Decoration::Dac,
        );
        assert_between(
            f(-0.9, 0.0),
            iv(1.5707963267948968, 2.6905658417935308),
            iv(1.5707963267948966, 2.6906),
            Decoration::Dac,
        );
        assert_between(
            f(-1.0, 1.0),
            ZERO.convex_hull(pi),
            ZERO.convex_hull(pi),
            Decoration::Dac,
        );
        assert_between(f(-1.0, -1.0), pi, pi, Decoration::Dac);
        assert_between(
            f(0.5, 1.5),
            ZERO,
            iv(0.0, 1.0471975511965979),
            Decoration::Trv,
        );
        assert!(f(-2.0, -1.5).is_empty());
    }

    #[test]
    fn asin_acos_atan2_near_branch_points() {
        // `inner` is the exact range rounded outward to f64.
        fn check(y: TupperIntervalSet, inner: Interval, outer: Interval) {
            let y = y.into_iter().exactly_one().unwrap().x;
            assert!(inner.subset(y) && y.subset(outer), "{y:?}");
        }
        let x = |a: f64, b: f64| TupperIntervalSet::from(dec_interval!(a, b).unwrap());

        check(
            x(0.9999, 0.9999999999999).asin(),
            const_interval!(1.5566540733173844, 1.5707958795117771),
            const_interval!(1.556654073317384, 1.5707958795117776),
        );
        check(
            x(-0.9999999, -0.99).asin(),
            const_interval!(-1.5703491131957876, -1.4292568534704693),
            const_interval!(-1.570349113195788, -1.4292568534704688),
        );
        check(
            x(0.9999, 0.9999999999999).acos(),
            const_interval!(4.472831195534396e-7, 1.41422534775121e-2),
            const_interval!(4.4728311955343947e-7, 1.4142253477512103e-2),
        );
        check(
            x(1e-12, 0.01).atan2(&x(-1.0, -1.0), None),
            const_interval!(3.1315929869031276, 3.1415926535887935),
            const_interval!(3.1315929869031267, 3.1415926535887944),
        );
        check(
            x(1e-300, 1e-200).atan2(&x(-1.0, -1.0), None),
            const_interval!(3.141592653589793, 3.1415926535897936),
            const_interval!(3.1415926535897922, 3.1415926535897944),
        );
        check(
            x(-1.0, 1.0).atan2(&x(1e-12, 0.01), None),
            const_interval!(-1.5707963267938967, 1.5707963267938967),
            const_interval!(-1.5707963267938971, 1.5707963267938971),
        );
    }

    #[test]
    fn atan() {
        let f = |a: f64, b: f64| TupperIntervalSet::from(DecInterval::new(iv(a, b))).atan();
        let pi_2 = Interval::FRAC_PI_2;
        assert_tight(
            eval(TupperIntervalSet::atan, iv(1.0, 1.0)),
            0.7853981633974483,
            0.7853981633974484,
        );
        assert_tight(
            eval(TupperIntervalSet::atan, iv(-3.0, -3.0)),
            -1.2490457723982544,
            -1.2490457723982542,
        );
        // The balls of the following intervals contain numbers of the opposite sign.
        assert_between(
            f(1.0, 1e15),
            iv(0.7853981633974484, 1.5707963267948954),
            ZERO.convex_hull(pi_2),
            Decoration::Dac,
        );
        assert_between(
            f(-1e15, -1.0),
            iv(-1.5707963267948954, -0.7853981633974484),
            (-pi_2).convex_hull(ZERO),
            Decoration::Dac,
        );
        assert_between(
            f(1e-12, 1e-2),
            iv(1e-12, 0.009999666686665238),
            iv(0.0, 0.01),
            Decoration::Dac,
        );
        assert_between(
            f(1.0, f64::INFINITY),
            iv(0.7853981633974484, 1.5707963267948966),
            iv(0.7853981633974483, 1.5707963267948968),
            Decoration::Dac,
        );
        assert_between(
            f(f64::NEG_INFINITY, f64::INFINITY),
            (-pi_2).convex_hull(pi_2),
            (-pi_2).convex_hull(pi_2),
            Decoration::Dac,
        );
    }

    #[test]
    fn atan2_quadrant() {
        let f = |c: f64, d: f64, a: f64, b: f64| {
            let y = TupperIntervalSet::from(DecInterval::new(iv(c, d)));
            let x = TupperIntervalSet::from(DecInterval::new(iv(a, b)));
            y.atan2(&x, None)
        };
        let pi = Interval::PI;
        let pi_2 = Interval::FRAC_PI_2;
        let p40 = 1.0 + 2f64.powi(-40);
        // The balls of the following intervals contain numbers of the opposite sign.
        assert_between(
            f(-1.0, 1.0, 1e-300, p40),
            iv(-1.5707963267948966, 1.5707963267948966),
            (-pi_2).convex_hull(pi_2),
            Decoration::Com,
        );
        assert_between(
            f(1e-300, p40, -2.0, -1.0),
            iv(2.3561944901918905, 3.141592653589793),
            pi_2.convex_hull(pi),
            Decoration::Com,
        );
        assert_between(
            f(-p40, -1e-300, -2.0, -1.0),
            iv(-3.141592653589793, -2.3561944901918905),
            -pi_2.convex_hull(pi),
            Decoration::Com,
        );
        assert_between(
            f(1.0, 1.0, -1e15, -1.0),
            iv(2.3561944901923453, 3.1415926535897922),
            pi_2.convex_hull(pi),
            Decoration::Com,
        );
    }

    type SetFn = fn(&TupperIntervalSet) -> TupperIntervalSet;
    type IntervalFn = fn(Interval) -> Interval;

    #[test]
    fn exp_ln_hyperbolic_critical_points() {
        // (f, c, f(c)), where f is increasing.
        let cases: [(SetFn, f64, f64); 4] = [
            (TupperIntervalSet::exp, 0.0, 1.0),
            (TupperIntervalSet::ln, 1.0, 0.0),
            (TupperIntervalSet::sinh, 0.0, 0.0),
            (TupperIntervalSet::tanh, 0.0, 0.0),
        ];
        for (f, c, v) in cases {
            for h in [1e-9, 1e-3, 0.03, 0.5, 2.0] {
                assert_eq!(eval(f, interval!(c, c + h).unwrap()).inf(), v);
                assert_eq!(eval(f, interval!(c - h, c).unwrap()).sup(), v);
            }
            let x = c + 1e-20;
            assert!(eval(f, interval!(x, x).unwrap()).inf() >= v);
            let x = c - 1e-20;
            assert!(eval(f, interval!(x, x).unwrap()).sup() <= v);
        }

        let f = TupperIntervalSet::cosh;
        for h in [1e-9, 1e-3, 0.5, 2.0] {
            let x = interval!(-h, h).unwrap();
            assert_tight(eval(f, x), 1.0, x.cosh().sup());
        }
    }

    #[test]
    fn cosh_near_zero() {
        // `inner` is the exact range rounded outward to f64.
        let check = |a: f64, b: f64, inner: Interval, outer: Interval| {
            let x = TupperIntervalSet::from(dec_interval!(a, b).unwrap());
            let y = x.cosh().into_iter().exactly_one().unwrap().x;
            assert!(inner.subset(y) && y.subset(outer), "{y:?}");
        };

        check(
            1e-5,
            1.0001e-5,
            const_interval!(1.0000000000499998, 1.0000000000500102),
            const_interval!(1.0000000000499993, 1.0000000000500107),
        );
        check(
            0.5,
            0.50000005,
            const_interval!(1.1276259652063807, 1.1276259912611475),
            const_interval!(1.1276259652063803, 1.127625991261148),
        );
        check(
            -0.1,
            -0.0999999,
            const_interval!(1.0050041580391336, 1.0050041680558037),
            const_interval!(1.0050041580391331, 1.0050041680558042),
        );
    }

    #[test]
    fn exp_ln_hyperbolic_wide() {
        let fs: [(SetFn, IntervalFn); 5] = [
            (TupperIntervalSet::exp, Interval::exp),
            (TupperIntervalSet::ln, Interval::ln),
            (TupperIntervalSet::sinh, Interval::sinh),
            (TupperIntervalSet::cosh, Interval::cosh),
            (TupperIntervalSet::tanh, Interval::tanh),
        ];
        // Wide enough to be evaluated at the endpoints.
        let xs = [
            const_interval!(-500.0, -3.0),
            const_interval!(-20.0, 30.0),
            const_interval!(-1.0, 1.0),
            const_interval!(-0.1, 1.2),
            const_interval!(0.0, 10.0),
            const_interval!(0.5, 2.0),
            const_interval!(3.0, 500.0),
            const_interval!(1e-20, 2.0),
            const_interval!(5e-324, 1e300),
        ];
        for (f, g) in fs {
            for x in xs {
                let y = g(x);
                if !y.is_empty() {
                    assert_tight(eval(f, x), y.inf(), y.sup());
                }
            }
        }
    }

    #[test]
    fn exp_hyperbolic_huge() {
        let inf = f64::INFINITY;
        assert_eq!(
            eval(TupperIntervalSet::exp, const_interval!(1e39, 1e40)),
            const_interval!(f64::MAX, f64::INFINITY)
        );
        assert_eq!(
            eval(TupperIntervalSet::sinh, const_interval!(-1e40, -1e39)),
            const_interval!(f64::NEG_INFINITY, f64::MIN)
        );

        let fs: [(SetFn, IntervalFn); 4] = [
            (TupperIntervalSet::exp, Interval::exp),
            (TupperIntervalSet::sinh, Interval::sinh),
            (TupperIntervalSet::cosh, Interval::cosh),
            (TupperIntervalSet::tanh, Interval::tanh),
        ];
        let xs = [
            const_interval!(1e39, 1e40),
            const_interval!(-1e40, -1e39),
            const_interval!(-1e40, 1e39),
            const_interval!(1e300, 1e300),
            const_interval!(-1e300, -1e300),
            const_interval!(600.0, 800.0),
            const_interval!(-800.0, -600.0),
            const_interval!(709.0, 711.0),
            const_interval!(709.9, 709.9),
            const_interval!(710.2, 712.0),
            const_interval!(-712.0, -710.2),
            const_interval!(-747.0, -745.0),
            const_interval!(-745.5, -745.5),
            interval!(-inf, 0.0).unwrap(),
            interval!(0.0, inf).unwrap(),
            Interval::ENTIRE,
        ];
        for (f, g) in fs {
            for x in xs {
                let y = g(x);
                assert_tight(eval(f, x), y.inf(), y.sup());
            }
        }
    }

    #[test]
    fn log_base_near_one() {
        // ln([1, 2]) ≥ 0, so the division is not cut.
        let b = TupperIntervalSet::from(const_dec_interval!(1.0, 2.0));
        let x = TupperIntervalSet::from(const_dec_interval!(2.0, 3.0));
        let y = x.log(&b, Some(Site::new(0)));
        assert_eq!(y.len(), 1);
        let y = y.iter().next().unwrap().x;
        assert!(0.99 < y.inf() && y.inf() <= 1.0 && y.sup() == f64::INFINITY);
    }

    #[test]
    fn pow_positive() {
        let iv = |a: f64, b: f64| interval!(a, b).unwrap();
        let pow = |x: Interval, y: Interval| {
            let x = TupperIntervalSet::from(DecInterval::new(x));
            let y = TupperIntervalSet::from(DecInterval::new(y));
            let z = x.pow(&y, None);
            assert_eq!(z.decoration(), Decoration::Com);
            assert_eq!(z.len(), 1);
            z.iter().next().unwrap().x
        };

        assert_eq!(pow(iv(1.0, 2.0), iv(0.0, 10.0)), iv(1.0, 1024.0));
        assert_eq!(pow(iv(0.5, 2.0), iv(-1.0, 1.0)), iv(0.5, 2.0));
        // The minimum 1/2 is attained at the corner (1/4, 1/2).
        assert_eq!(pow(iv(0.25, 0.3125), iv(0.4375, 0.5)).inf(), 0.5);
        let z = pow(iv(1e-12, 1.0), iv(2.0, 3.0));
        assert!(z.inf() >= 0.0 && z.inf() <= 1e-36 && z.sup() == 1.0);
    }
}
