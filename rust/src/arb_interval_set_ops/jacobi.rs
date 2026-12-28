use super::*;
use crate::arb::{Acb, Arb};
use smallvec::SmallVec;
use std::array::from_fn;

impl TupperIntervalSet {
    // pq⁻¹(x | m) is the solution u of pq(u | m) = x that is the closest to 0, or the positive one
    // in the case of a tie. cd⁻¹(1 | 1) and dn⁻¹(1 | 0) are left undefined, since cd(u | 1) = 1 and
    // dn(u | 0) = 1 for any u.
    //
    // The integrals below are those in DLMF §22.15(ii), which are given for 0 ≤ m ≤ 1, or the same
    // ones with the limits swapped. They hold for any m for which the radicand is positive between
    // the limits.

    impl_arb_op!(
        inverse_jacobi_cd(x, m),
        {
            let mut y = Interval::EMPTY;
            if m.inf() < 1.0 {
                // cd⁻¹(x | m) = ∫_x^1 dt/√((1 - t²)(1 - m t²)) for m < 1.
                let x = x.intersection(M_ONE_TO_ONE);
                let m = m.intersection(N_INF_TO_ONE);
                y = y.convex_hull(inverse_jacobi(x, m, Letter::C, Letter::D, false, true));
            }
            if m.sup() > 1.0 {
                // cd⁻¹(x | m) = ∫_1^x dt/√((t² - 1)(m t² - 1)) for m > 1 and x ≥ 1.
                // For m > 1 and x ≤ -1, the integral is over [1, +∞) ∪ (-∞, x].
                let m = m.intersection(ONE_TO_INF);
                for x in [x.intersection(N_INF_TO_M_ONE), x.intersection(ONE_TO_INF)] {
                    y = y.convex_hull(inverse_jacobi(x, m, Letter::C, Letter::D, true, false));
                }
            }
            y
        },
        le!(x.abs(), 1.0) & lt!(m, 1.0) | ge!(x.abs(), 1.0) & gt!(m, 1.0)
    );

    impl_arb_op!(
        inverse_jacobi_cn(x, m),
        {
            // cn⁻¹(x | m) = ∫_x^1 dt/√((1 - t²)(1 - m (1 - t²)))
            let x_min = if m.inf() < 1.0 { -1.0 } else { 0.0 };
            let x = x.intersection(interval!(x_min, 1.0).unwrap());
            inverse_jacobi(x, m, Letter::C, Letter::N, false, true)
        },
        le!(x.abs(), 1.0) & (lt!(m, 1.0) | gt!(x, 0.0) & le!(m * (ONE - x.sqr()), 1.0))
    );

    impl_arb_op!(
        inverse_jacobi_dn(x, m),
        {
            let mut y = Interval::EMPTY;
            if m.inf() < 0.0 {
                // dn⁻¹(x | m) = ∫_1^x dt/√((t² - 1)(1 - m - t²)) for m < 0.
                let x = x.intersection(ONE_TO_INF);
                let m = m.intersection(N_INF_TO_ZERO);
                y = y.convex_hull(inverse_jacobi(x, m, Letter::D, Letter::N, true, true));
            }
            if m.sup() > 0.0 {
                // dn⁻¹(x | m) = ∫_x^1 dt/√((1 - t²)(t² - 1 + m)) for m > 0.
                let x_min = if m.sup() > 1.0 { -1.0 } else { 0.0 };
                let x = x.intersection(interval!(x_min, 1.0).unwrap());
                let m = m.intersection(ZERO_TO_INF);
                y = y.convex_hull(inverse_jacobi(x, m, Letter::D, Letter::N, false, false));
            }
            y
        },
        {
            let t = x.sqr() + m;
            lt!(m, 0.0) & ge!(x, 1.0) & le!(t, 1.0)
                | gt!(m, 0.0) & le!(x.abs(), 1.0) & (gt!(x, 0.0) & ge!(t, 1.0) | gt!(m, 1.0))
        }
    );

    impl_arb_op!(
        inverse_jacobi_sc(x, m),
        // sc⁻¹(x | m) = ∫_0^x dt/√((1 + t²)(1 + (1 - m) t²))
        odd_from_nonneg(x, |x| {
            inverse_jacobi(x, m, Letter::S, Letter::C, true, true)
        }),
        le!((m - ONE) * x.sqr(), 1.0)
    );

    impl_arb_op!(
        inverse_jacobi_sd(x, m),
        // sd⁻¹(x | m) = ∫_0^x dt/√((1 - (1 - m) t²)(1 + m t²))
        odd_from_nonneg(x, |x| {
            inverse_jacobi(x, m, Letter::S, Letter::D, true, false)
        }),
        le!((ONE - m) * x.sqr(), 1.0)
    );

    impl_arb_op!(
        inverse_jacobi_sn(x, m),
        // sn⁻¹(x | m) = ∫_0^x dt/√((1 - t²)(1 - m t²))
        odd_from_nonneg(x, |x| {
            inverse_jacobi(x, m, Letter::S, Letter::N, true, true)
        }),
        lt!(x.abs(), 1.0) & le!(m * x.sqr(), 1.0) | le!(x.abs(), 1.0) & lt!(m, 1.0)
    );

    pub fn jacobi_cd(&self, m: &Self, site: Option<Site>) -> Self {
        jacobi(self, m, Letter::C, Letter::D, site)
    }

    pub fn jacobi_cn(&self, m: &Self) -> Self {
        jacobi(self, m, Letter::C, Letter::N, None)
    }

    pub fn jacobi_cs(&self, m: &Self, site: Option<Site>) -> Self {
        jacobi(self, m, Letter::C, Letter::S, site)
    }

    pub fn jacobi_dc(&self, m: &Self, site: Option<Site>) -> Self {
        jacobi(self, m, Letter::D, Letter::C, site)
    }

    pub fn jacobi_dn(&self, m: &Self) -> Self {
        jacobi(self, m, Letter::D, Letter::N, None)
    }

    pub fn jacobi_ds(&self, m: &Self, site: Option<Site>) -> Self {
        jacobi(self, m, Letter::D, Letter::S, site)
    }

    pub fn jacobi_sc(&self, m: &Self, site: Option<Site>) -> Self {
        jacobi(self, m, Letter::S, Letter::C, site)
    }

    pub fn jacobi_sd(&self, m: &Self, site: Option<Site>) -> Self {
        jacobi(self, m, Letter::S, Letter::D, site)
    }

    pub fn jacobi_sn(&self, m: &Self) -> Self {
        jacobi(self, m, Letter::S, Letter::N, None)
    }
}

/// One of the amplitudes φ and χ, which give the Jacobi elliptic functions of (v, m'),
/// where (v, m') = (u, m) for m ≤ 1, and (√m u, 1/m) for m ≥ 1.
#[derive(Clone, Copy, PartialEq)]
enum Amplitude {
    /// χ = am(k' v | m''), where k' = √(1 - m') and m'' = m'/(m' - 1), for which
    /// sin χ = k' sd(v | m') and cos χ = cd(v | m') (DLMF 22.17.5–22.17.7).
    Chi,
    /// φ = am(v | m'), for which sin φ = sn(v | m') and cos φ = cn(v | m')
    /// (DLMF 22.16.12 and 22.16.13).
    Phi,
}

impl Amplitude {
    /// Returns the amplitude α' for which α(v + n K(m')) = α'(v) + n π/2, where α is `self`.
    fn shifted(self, n: i64) -> Self {
        // φ(v + K(m')) = χ(v) + π/2, since sn(v + K) = cd(v) and cn(v + K) = -k' sd(v)
        // (DLMF Table 22.4.3), and am(v + 2K) = am(v) + π (DLMF 22.16.2).
        match self {
            _ if n % 2 == 0 => self,
            Self::Chi => Self::Phi,
            Self::Phi => Self::Chi,
        }
    }
}

/// A letter in the name pq of a Jacobi elliptic function, where pq = pn/qn and nn = 1
/// (DLMF 22.2.10).
#[derive(Clone, Copy, PartialEq)]
enum Letter {
    C,
    D,
    N,
    S,
}

/// Returns an enclosure of am(r | m) over r ∈ `r` and m ∈ `m` with m < 1, which is tight at the
/// lower end if `lower` is `true` and at the upper end if `upper` is `true`, where `r` and `m` are
/// narrow real balls, and `x` approximates am(r | m).
fn am(r: &Arb, m: &Acb, mut x: f64, lower: bool, upper: bool) -> Interval {
    use graphest_flint_sys::{arb_gt, arb_lt, arb_sub};
    // am(· | m) is the inverse of F(· | m) (DLMF 22.16.10 and 22.16.11), which is increasing.
    let mut fx = elliptic_f_inc(x, m);
    // Refines x by Newton's method, where 1/F'(φ | m) = √(1 - m sin²φ).
    // The residual F(x | m) - r is computed before rounding, since am can magnify
    // the rounding errors of F(x | m) and r by up to r dn(r | m) / am(r | m), which is large
    // for large -m.
    let m_approx = m.real().to_interval().mid();
    let mut residual = Arb::new();
    for _ in 0..8 {
        unsafe {
            arb_sub(residual.as_mut_ptr(), fx.as_ptr(), r.as_ptr(), 2 * ARB_PREC);
        }
        let dx = residual.to_interval().mid() * (1.0 - m_approx * x.sin().powi(2)).sqrt();
        if dx.abs() <= f64::EPSILON * x.abs() {
            break;
        }
        x -= dx;
        fx = elliptic_f_inc(x, m);
    }

    // Moves away from x in the direction `dir` until `cmp`(F(φ | m), r) is verified if `tight`
    // is `true`, and to `dir` ∞ otherwise.
    let search = |tight: bool, dir: f64, cmp: unsafe extern "C" fn(_, _) -> _| {
        if !tight {
            return dir * f64::INFINITY;
        }
        let verified = |f: &Arb| unsafe { cmp(f.as_ptr(), r.as_ptr()) != 0 };
        if verified(&fx) {
            return x;
        }
        let mut d = f64::EPSILON * x.abs().max(f64::MIN_POSITIVE);
        loop {
            let phi = x + dir * d;
            if phi.is_infinite() || verified(&elliptic_f_inc(phi, m)) {
                return phi;
            }
            d *= 2.0;
        }
    };
    interval!(search(lower, -1.0, arb_lt), search(upper, 1.0, arb_gt)).unwrap()
}

/// Returns enclosures of the parts of `n`/`d`, the negative one first if there are two,
/// and `true` if `d` excludes 0.
fn div(n: Interval, d: Interval) -> ([Interval; 2], bool) {
    (d.mul_rev_to_pair(n), !d.contains(0.0))
}

/// Returns an enclosure of F(φ | m) over m ∈ `m`, which is accurate to about 60 bits
/// if |φ| ≲ π/4 and `m` is a narrow real ball.
fn elliptic_f_inc(phi: f64, m: &Acb) -> Arb {
    use graphest_flint_sys::acb_elliptic_f;
    let phi = Acb::from(Arb::from_interval(i(phi)));
    let mut y = Acb::new();
    unsafe {
        acb_elliptic_f(y.as_mut_ptr(), phi.as_ptr(), m.as_ptr(), 0, ARB_PREC);
    }
    y.real()
}

/// Returns an enclosure of pq⁻¹(x | m) over the part of `x` × `m` where it is defined, given
/// whether it is increasing in x and in m on that part. It is decreasing otherwise.
fn inverse_jacobi(
    x: Interval,
    m: Interval,
    p: Letter,
    q: Letter,
    increasing_in_x: bool,
    increasing_in_m: bool,
) -> Interval {
    if x.is_empty() {
        return Interval::EMPTY;
    }
    let ends = |x: Interval, increasing| {
        if increasing {
            [x.inf(), x.sup()]
        } else {
            [x.sup(), x.inf()]
        }
    };
    let [x_lo, x_hi] = ends(x, increasing_in_x);
    let [m_lo, m_hi] = ends(m, increasing_in_m);
    // If p = d, then ds² = x² ns² ≥ x². This is not used for x < 0, for which the lower bounds must
    // also hold at u = K, where ds² = 0.
    let min_ds2 = if p == Letter::D {
        x.max(ZERO).sqr()
    } else {
        ZERO
    };
    // For real u and m, cs², ds² ≥ 0 and ns² ≥ 1, where ds² - cs² = 1 - m and ns² - ds² = m.
    let min_squares = [
        (Letter::C, (m - ONE).inf().max(0.0)),
        (Letter::D, (ONE - m).max(min_ds2).inf()),
        (Letter::N, m.inf().max(1.0)),
    ];
    monotone_on_box(
        |(x, m)| inverse_jacobi_corner(x, m, p, q, min_squares),
        (x_lo, m_lo),
        (x_hi, m_hi),
    )
}

/// Returns an enclosure of pq⁻¹(x | m), or of its limit if (x, m) is on the boundary of the
/// domain. If (x, m) is outside the domain, the supremum of the result is an upper bound of
/// pq⁻¹ over the box with the corner (x, m), on which cs², ds² and ns² are not less than
/// `min_squares`.
fn inverse_jacobi_corner(
    x: f64,
    m: f64,
    p: Letter,
    q: Letter,
    min_squares: [(Letter, f64); 3],
) -> Interval {
    use {graphest_flint_sys::*, Letter::*};
    // K denotes the least u > 0 at which cs(u | m) or ds(u | m) is 0.
    if x < 0.0 {
        // If p ≠ s and pq(· | m) takes negative values, then pq(2K - u | m) = -pq(u | m), and
        // pq(K | m) is 0 or ∞.
        let pq_k = if q == D && m > 1.0 {
            f64::INFINITY
        } else {
            0.0
        };
        let [k, u] = [pq_k, -x].map(|x| inverse_jacobi_corner(x, m, p, q, min_squares));
        return i(2.0) * k - u;
    }
    let pq_0 = if p == S { 0.0 } else { 1.0 };
    if x == pq_0 || m.is_infinite() && matches!((p, q), (C, D) | (D, N)) {
        return ZERO;
    }

    let arb = |x: f64| {
        let mut y = Arb::new();
        unsafe { arb_set_d(y.as_mut_ptr(), x) };
        y
    };
    let is_pos_inf =
        |x: &Arb| unsafe { arb_is_positive(x.as_ptr()) != 0 && arb_is_finite(x.as_ptr()) == 0 };
    eval_until_accurate(ARB_PREC, 4 * ARB_PREC, |prec| {
        let op = |f: unsafe extern "C" fn(_, _, _, _), a: &Arb, b: &Arb| {
            let mut y = Arb::new();
            unsafe { f(y.as_mut_ptr(), a.as_ptr(), b.as_ptr(), prec) };
            y
        };
        // Returns rs² - ts² (DLMF 19.25.28 and 19.25.29).
        let diff = |r: Letter, t: Letter| match (r, t) {
            (C, D) => op(arb_sub, &arb(m), &arb(1.0)),
            (C, N) => arb(-1.0),
            (D, C) => op(arb_sub, &arb(1.0), &arb(m)),
            (D, N) => arb(-m),
            (N, C) => arb(1.0),
            (N, D) => arb(m),
            _ => arb(0.0),
        };
        // ts² is the smaller of ps² and qs² if p ≠ s, so that adding the difference between them
        // to it causes no cancellation.
        let x2 = op(arb_mul, &arb(x), &arb(x));
        let (t, ts2) = if p == S {
            (q, op(arb_div, &arb(1.0), &x2))
        } else {
            let qs2 = op(arb_div, &diff(p, q), &op(arb_sub, &x2, &arb(1.0)));
            if x < 1.0 {
                (p, op(arb_mul, &x2, &qs2))
            } else {
                (q, qs2)
            }
        };
        let [cs2, ds2, ns2] = min_squares.map(|(r, min)| {
            let rs2 = op(arb_add, &ts2, &diff(r, t));
            op(arb_max, &rs2, &arb(min))
        });
        if [&cs2, &ds2, &ns2].into_iter().any(is_pos_inf) {
            return ZERO;
        }
        // u = R_F(cs²(u | m), ds²(u | m), ns²(u | m)) for 0 ≤ u ≤ K (DLMF 19.25.31), which holds
        // for any real m.
        let [cs2, ds2, ns2] = [cs2, ds2, ns2].map(Acb::from);
        let mut u = Acb::new();
        unsafe {
            acb_elliptic_rf(
                u.as_mut_ptr(),
                cs2.as_ptr(),
                ds2.as_ptr(),
                ns2.as_ptr(),
                0,
                prec,
            );
        }
        u.real().to_interval()
    })
    .intersection(ZERO_TO_INF)
}

/// Evaluates pq(u | m) for u in `us` and m in `ms`.
fn jacobi(
    us: &TupperIntervalSet,
    ms: &TupperIntervalSet,
    p: Letter,
    q: Letter,
    site: Option<Site>,
) -> TupperIntervalSet {
    let mut rs = TupperIntervalSet::new();
    for u in us {
        for m in ms {
            let Some(g) = u.g.union(m.g) else {
                continue;
            };
            let part = |range| jacobi_part(u.x, m.x.intersection(range), p, q);
            let mut parts = SmallVec::<[([Interval; 2], bool); 2]>::new();
            if m.x.inf() < 1.0 || m.x == ONE {
                parts.push(part(N_INF_TO_ONE));
            }
            if m.x.sup() > 1.0 {
                parts.push(part(ONE_TO_INF));
            }
            if parts.iter().all(|&(_, defined)| defined) {
                // pq is continuous on `u` × `m`, so the hull is taken.
                let y = parts
                    .iter()
                    .fold(Interval::EMPTY, |y, (ys, _)| y.convex_hull(ys[0]));
                let dec = Decoration::Dac.min(u.d).min(m.d);
                rs.insert(TupperInterval::new(DecInterval::set_dec(y, dec), g));
                continue;
            }
            for (ys, _) in parts {
                // The two sides of the poles, where pq is negative and positive, are told apart.
                let site = site.filter(|_| ys.iter().all(|y| !y.is_empty()));
                for (k, y) in ys.into_iter().enumerate() {
                    let g = match site {
                        Some(site) => g.inserted(site, Branch::new(k as u8)),
                        _ => g,
                    };
                    let y = DecInterval::set_dec(y, Decoration::Trv);
                    rs.insert(TupperInterval::new(y, g));
                }
            }
        }
    }
    rs.normalize(false);
    rs
}

/// Returns enclosures of the parts of pq over `u` × `m`, the negative one first if there are two,
/// and `true` if pq is certainly defined there, where `m` ⊆ [-∞, 1] or `m` ⊆ [1, +∞].
fn jacobi_part(u: Interval, m: Interval, p: Letter, q: Letter) -> ([Interval; 2], bool) {
    use {Amplitude::*, Letter::*};
    let defined = |y| ([y, Interval::EMPTY], true);

    if m == ONE {
        // DLMF Table 22.5.4.
        return match (p, q) {
            (C, D) | (D, C) => defined(ONE),
            (C | D, N) => defined(ONE / u.cosh()),
            (C | D, S) => div(ONE, u.sinh()),
            (S, C | D) => defined(u.sinh()),
            (S, N) => defined(u.tanh()),
            _ => unreachable!(),
        };
    }

    let recip = m.sup() > 1.0;
    // cos φ is cn(u | m) for m ≤ 1, and dn(u | m) for m ≥ 1 (DLMF 22.17.4). `swap` exchanges C and
    // D for m ≥ 1, so that (C, N) always means cos φ. Accordingly, `cn`, `dn` and `sd` below stand
    // for dn(u | m), cn(u | m) and sc(u | m) for m ≥ 1.
    let swap = |p| match p {
        C if recip => D,
        D if recip => C,
        _ => p,
    };
    let m_diff = if recip { m - ONE } else { ONE - m };
    let sn_cn = || {
        let (s, c) = sin_cos(u, m, Phi);
        // sin φ = sn(v | m') = √m sn(u | m) for m ≥ 1 (DLMF 22.17.2).
        (if recip { s / m.sqrt() } else { s }, c)
    };
    let dn = |(sn, cn): (Interval, Interval)| {
        // dn² = 1 - m sn² = cn² + (1 - m) sn² for m ≤ 1, and cn² = 1 - sn² = dn² + (m - 1) sn²
        // for m ≥ 1 (DLMF 22.6.1), where the last forms have no cancellation.
        let sn2 = sn.sqr();
        (ONE - if recip { sn2 } else { m * sn2 })
            .intersection(cn.sqr() + m_diff * sn2)
            .sqrt()
    };
    let sd = || {
        // sd(u | m) = sin χ / √(1 - m) for m ≤ 1, and sc(u | m) = sd(v | m')/√m = sin χ / √(m - 1)
        // for m ≥ 1 (DLMF 22.17.2 and 22.17.3).
        let y = sin_cos(u, m, Chi).0 / m_diff.sqrt();
        if m.is_singleton() {
            y
        } else {
            // For m close to 1, `sn / dn` overestimates the dependence on m much less.
            let (sn, cn) = sn_cn();
            y.intersection(sn / dn((sn, cn)))
        }
    };
    match (swap(p), swap(q)) {
        (C, D) => defined(sin_cos(u, m, Chi).1),
        (C, N) => defined(sn_cn().1),
        (C, S) => {
            let (sn, cn) = sn_cn();
            div(cn, sn)
        }
        (D, C) => div(ONE, sin_cos(u, m, Chi).1),
        (D, N) => defined(dn(sn_cn())),
        (D, S) => div(ONE, sd()),
        (S, C) => {
            let (sn, cn) = sn_cn();
            div(sn, cn)
        }
        (S, D) => defined(sd()),
        (S, N) => defined(sn_cn().0),
        _ => unreachable!(),
    }
}

/// Returns an integer n and an enclosure of α - n π/2, where α is the amplitude `a` of (`u`, `m`),
/// or its limit as m → 1 if `m` = 1. The enclosure is tight at the lower end if `lower` is `true`
/// and at the upper end if `upper` is `true`. n is chosen so that |α - n π/2| ≲ π/4, so that sin α
/// and cos α can be computed accurately from it, unless `m` = 1. Returns [`None`] if α is infinite,
/// or |v/K(m')| ≥ 2⁵², where v and m' are as in [`Amplitude`].
///
/// Precondition: `u` ≥ 0.
fn reduced_amplitude(
    u: f64,
    m: f64,
    a: Amplitude,
    lower: bool,
    upper: bool,
) -> Option<(i64, Interval)> {
    use graphest_flint_sys::*;
    if u == 0.0 || (m == 1.0 && a == Amplitude::Chi) {
        // For m = 1, k' = 0, and χ → 0.
        return Some((0, ZERO));
    }
    if !(u.is_finite() && m.is_finite()) {
        return None;
    }
    if m == 1.0 {
        // am(u | 1) = gd(u) = tan⁻¹(sinh u) (DLMF 22.16.5 and 4.23.40).
        return Some((0, i(u).sinh().atan()));
    }

    // The relative error of r = v - n K(m') is about 2^-prec |v/r|. Since |r| can be as small as
    // about 2^-53 |v|, more than ARB_PREC bits are needed.
    let prec = 2 * ARB_PREC;
    let [mut v, mut m1, mut m2, mut k1, mut k, mut q] = from_fn(|_| Arb::new());
    unsafe {
        // m1 = m', m2 = m'', k1 = k', k = K(m') and q = v/K(m') at the end. Before that, k1 holds
        // m - 1 and then k'², and k holds √m if m > 1.
        arb_set_d(v.as_mut_ptr(), u);
        arb_set_d(m1.as_mut_ptr(), m);
        arb_sub_ui(k1.as_mut_ptr(), m1.as_ptr(), 1, prec);
        if m > 1.0 {
            // k'² = (m - 1)/m, which has no cancellation unlike 1 - 1/m.
            arb_div(k1.as_mut_ptr(), k1.as_ptr(), m1.as_ptr(), prec);
            arb_sqrt(k.as_mut_ptr(), m1.as_ptr(), prec);
            arb_mul(v.as_mut_ptr(), v.as_ptr(), k.as_ptr(), prec);
            arb_inv(m1.as_mut_ptr(), m1.as_ptr(), prec);
        } else {
            // k'² = 1 - m.
            arb_neg(k1.as_mut_ptr(), k1.as_ptr());
        }
        // m'' = -m'/k'².
        arb_div(m2.as_mut_ptr(), m1.as_ptr(), k1.as_ptr(), prec);
        arb_neg(m2.as_mut_ptr(), m2.as_ptr());
        arb_sqrt(k1.as_mut_ptr(), k1.as_ptr(), prec);
        // K(m') = (π/2) / M(1, k'), where M is the arithmetic-geometric mean (DLMF 19.8.5).
        let mut mean = Arb::new();
        arb_one(mean.as_mut_ptr());
        arb_agm(mean.as_mut_ptr(), mean.as_ptr(), k1.as_ptr(), prec);
        arb_const_pi(k.as_mut_ptr(), prec);
        arb_mul_2exp_si(k.as_mut_ptr(), k.as_ptr(), -1);
        arb_div(k.as_mut_ptr(), k.as_ptr(), mean.as_ptr(), prec);
        arb_div(q.as_mut_ptr(), v.as_ptr(), k.as_ptr(), prec);
    }
    let n = q.to_interval().mid().round();
    if n >= 2.0_f64.powi(52) {
        return None;
    }

    let k1_approx = k1.to_interval().mid();
    // Returns x, μ and an approximation of tan am(x | μ), where α - n π/2 = am(x | μ).
    let reduce = |n: i64| {
        let mut x = Arb::new();
        let (mu, k1_mu) = unsafe {
            arb_set(x.as_mut_ptr(), v.as_ptr());
            arb_submul_si(x.as_mut_ptr(), k.as_ptr(), n as slong, prec);
            match a.shifted(n) {
                Amplitude::Chi => {
                    arb_mul(x.as_mut_ptr(), x.as_ptr(), k1.as_ptr(), prec);
                    // √(1 - m'') = 1/k'.
                    (&m2, 1.0 / k1_approx)
                }
                Amplitude::Phi => (&m1, k1_approx),
            }
        };
        let t = sc_approx(x.to_interval().mid(), k1_mu);
        (x, mu, t)
    };
    let mut n = n as i64;
    let (mut x, mut mu, mut t) = reduce(n);
    if t.abs() > 1.0 {
        n += t.signum() as i64;
        (x, mu, t) = reduce(n);
    }
    let mut mu_acb = Acb::new();
    unsafe {
        acb_set_arb(mu_acb.as_mut_ptr(), mu.as_ptr());
    }
    Some((n, am(&x, &mu_acb, t.atan(), lower, upper)))
}

/// Returns an approximation of sc(u | m) = tan am(u | m), where |u| < K(m) and
/// `k1` = √(1 - m) > 0 are finite. It determines am(u | m), since |am(u | m)| < π/2.
fn sc_approx(u: f64, k1: f64) -> f64 {
    if k1 > 1.0 {
        // sc(u | m) = sc(√(1 - m) u | m/(m - 1)) / √(1 - m) (DLMF 22.17.5–22.17.7),
        // where √(1 - m/(m - 1)) = 1/√(1 - m).
        sc_approx(k1 * u, 1.0 / k1) / k1
    } else if k1 < 2.0_f64.powi(-13) {
        // For m close to 1, the method in the next branch is inaccurate, since am(u | m)
        // can be close to ±π/2. The relative error of this approximation is about (1 - m) |u| / 4.
        let s = u.sinh();
        s / (1.0 - (0.5 * k1 * s).powi(2))
    } else {
        // The arithmetic-geometric mean method (DLMF 22.20.1, 22.20.3 and 22.20.4).
        let mut a = 1.0;
        let mut b = k1;
        let mut c = (1.0 - k1 * k1).sqrt();
        let mut ratios = SmallVec::<[f64; 8]>::new();
        while c > f64::EPSILON * a {
            (a, b, c) = (0.5 * (a + b), (a * b).sqrt(), 0.5 * (a - b));
            ratios.push(c / a);
        }
        let mut phi = 2.0_f64.powi(ratios.len() as i32) * a * u;
        for r in ratios.into_iter().rev() {
            phi = 0.5 * (phi + (r * phi.sin()).asin());
        }
        phi.tan()
    }
}

/// Returns enclosures of sin α and cos α over `u` × `m`, where α is the amplitude `a`,
/// and `m` ⊆ [-∞, 1] or `m` ⊆ [1, +∞].
fn sin_cos(u: Interval, m: Interval, a: Amplitude) -> (Interval, Interval) {
    if u.inf() < 0.0 {
        // α is odd in u, since F(φ | m) is odd in φ.
        let u_neg = interval!((-u.sup()).max(0.0), -u.inf()).unwrap();
        let (s, c) = sin_cos(u_neg, m, a);
        if u.sup() <= 0.0 {
            return (-s, c);
        }
        let (s1, c1) = sin_cos(interval!(0.0, u.sup()).unwrap(), m, a);
        return ((-s).convex_hull(s1), c.convex_hull(c1));
    }

    // For u ≥ 0, φ and χ are increasing in u. They are decreasing in m for m ≤ 1,
    // since u is the integral of 1/√(1 - m sin²θ) over θ ∈ [0, φ], and of 1/√(1 - m cos²θ)
    // over θ ∈ [0, χ]. They are increasing in m for m ≥ 1, since u is the integral
    // of 1/√(m - sin²θ) over θ ∈ [0, φ], and of 1/√(m - cos²θ) over θ ∈ [0, χ].
    let (m_lo, m_hi) = if m.sup() > 1.0 {
        (m.inf(), m.sup())
    } else {
        (m.sup(), m.inf())
    };
    let is_point = u.is_singleton() && m.is_singleton();
    let Some((n, psi)) = reduced_amplitude(u.inf(), m_lo, a, true, is_point) else {
        return (M_ONE_TO_ONE, M_ONE_TO_ONE);
    };
    let sup = if is_point {
        psi.sup()
    } else {
        match reduced_amplitude(u.sup(), m_hi, a, false, true) {
            // α - n π/2 = (n' - n) π/2 + (α - n' π/2).
            Some((n1, psi1)) => (i((n1 - n) as f64) * Interval::FRAC_PI_2 + psi1).sup(),
            None => f64::INFINITY,
        }
    };
    let psi = interval!(psi.inf(), sup).unwrap();
    let s = psi.sin();
    let c = psi.cos();
    match n % 4 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arb_interval_set_ops::tests::assert_tight;

    type F = fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet;

    fn eval(f: F, u: Interval, m: Interval) -> Interval {
        let y = f(
            &TupperIntervalSet::from(DecInterval::new(u)),
            &TupperIntervalSet::from(DecInterval::new(m)),
        );
        let y = y.into_iter().exactly_one().unwrap();
        assert_eq!(y.d, Decoration::Dac);
        y.x
    }

    /// Checks that `f(u, m)` is a single interval with decoration Dac that contains `y`
    /// and exceeds it by at most 4 ulps at each endpoint.
    fn test_tight(f: F, u: Interval, m: Interval, y: &str) {
        let y = interval!(y).unwrap();
        assert_tight(eval(f, u, m), y.inf(), y.sup());
    }

    /// Checks that `f(u, m, site)` consists of `ys` with decoration Trv, labeled as the branches 0
    /// and 1 at `site`, each of which exceeds the expected one by at most 4 ulps at the endpoint.
    fn test_pole(
        f: fn(&TupperIntervalSet, &TupperIntervalSet, Option<Site>) -> TupperIntervalSet,
        u: Interval,
        m: Interval,
        ys: [&str; 2],
    ) {
        let site = Site::new(0);
        let zs = f(
            &TupperIntervalSet::from(DecInterval::new(u)),
            &TupperIntervalSet::from(DecInterval::new(m)),
            Some(site),
        );
        assert_eq!(zs.iter().count(), 2);
        for (k, (z, y)) in zs.iter().zip(ys).enumerate() {
            let y = interval!(y).unwrap();
            assert_tight(z.x, y.inf(), y.sup());
            assert_eq!(z.d, Decoration::Trv);
            assert_eq!(z.g, BranchMap::new().inserted(site, Branch::new(k as u8)));
        }
    }

    #[test]
    fn inverse_jacobi_cd() {
        let f = TupperIntervalSet::inverse_jacobi_cd;
        test_tight(f, i(0.5), i(0.75), "[1.614286537696090429854096]");
        test_tight(f, i(-0.5), i(0.75), "[2.698744757303196041023254]");
        test_tight(f, i(0.5), i(-3.0), "[0.6062983076274895600342234]");
        test_tight(f, i(1.5), i(4.0), "[0.4703319880498214085735621]");
        test_tight(f, i(-1.5), i(4.0), "[1.215418366762774634297642]");
        test_tight(f, i(-0.75), i(-1e300), "[6.927527511592295626786347e-148]");
        test_tight(
            f,
            const_interval!(-0.5, 0.5),
            const_interval!(0.25, 0.75),
            "[1.156321727760690225129851, 2.698744757303196041023254]",
        );
        test_tight(
            f,
            const_interval!(1.5, 2.5),
            const_interval!(2.0, 4.0),
            "[0.4703319880498214085735621, 1.015921184649740833482246]",
        );
        test_tight(
            f,
            const_interval!(-2.5, -1.5),
            const_interval!(2.0, 4.0),
            "[1.050063206049000360398470, 1.850070522270169418989700]",
        );
        test_tight(
            f,
            const_interval!(f64::NEG_INFINITY, -1.5),
            const_interval!(2.0, f64::INFINITY),
            "[0, 1.850070522270169418989700]",
        );
    }

    #[test]
    fn inverse_jacobi_cn() {
        let f = TupperIntervalSet::inverse_jacobi_cn;
        test_tight(f, i(0.5), i(0.75), "[1.212596615254979120068447]");
        test_tight(f, i(-0.5), i(0.75), "[3.100434679744307350808903]");
        test_tight(f, i(-0.5), i(-3.0), "[1.349372378651598020511627]");
        test_tight(f, i(0.9375), i(4.0), "[0.3938390797020273849230876]");
        test_tight(f, i(1e-310), i(1.0), "[714.4945260087141104100618]");
        test_tight(
            f,
            const_interval!(-0.5, 0.5),
            const_interval!(0.25, 0.75),
            "[1.089550670051885409256560, 3.100434679744307350808903]",
        );
        test_tight(
            f,
            const_interval!(-1.0, -0.5),
            const_interval!(f64::NEG_INFINITY, 0.5),
            "[0, 3.708149354602743836867701]",
        );
    }

    #[test]
    fn inverse_jacobi_dn() {
        let f = TupperIntervalSet::inverse_jacobi_dn;
        test_tight(f, i(0.75), i(0.75), "[0.9599228218595895548553281]");
        test_tight(f, i(1.5), i(-3.0), "[0.5982964128200268402916735]");
        test_tight(f, i(0.5), i(4.0), "[0.5447753350259427046282802]");
        test_tight(f, i(-0.5), i(4.0), "[1.140975019786653338242923]");
        test_tight(f, i(1e-310), i(1.0), "[714.4945260087141104100618]");
        test_tight(f, i(1e100), i(-1e250), "[2.309516564799645228385278e-123]");
        test_tight(
            f,
            const_interval!(0.75, 0.875),
            const_interval!(0.5, 0.75),
            "[0.6205783295030692608007103, 1.353288294703743673023747]",
        );
        test_tight(
            f,
            const_interval!(1.25, 1.5),
            const_interval!(-3.0, -2.0),
            "[0.4130344156830816291305499, 0.7717783888421814020842185]",
        );
    }

    #[test]
    fn inverse_jacobi_sc() {
        let f = TupperIntervalSet::inverse_jacobi_sc;
        test_tight(f, i(0.5), i(0.75), "[0.4764792530963712394051477]");
        test_tight(f, i(-0.5), i(0.75), "[-0.4764792530963712394051477]");
        test_tight(f, i(0.5), i(4.0), "[0.5781608638803451125649254]");
        test_tight(f, i(f64::MAX), i(0.75), "[2.156515647499643235438675]");
        test_tight(f, i(f64::MAX), i(1.0), "[710.4758600739439420416406]");
        test_tight(
            f,
            const_interval!(-0.5, 1.5),
            const_interval!(0.25, 0.75),
            "[-0.4764792530963712394051477, 1.117498676956174295417880]",
        );
    }

    #[test]
    fn inverse_jacobi_sd() {
        let f = TupperIntervalSet::inverse_jacobi_sd;
        test_tight(f, i(0.5), i(0.75), "[0.4906473147145036447123336]");
        test_tight(f, i(-0.5), i(0.75), "[-0.4906473147145036447123336]");
        test_tight(f, i(0.5), i(-2.0), "[0.6850858166334359739655114]");
        test_tight(f, i(f64::MAX), i(4.0), "[0.8428751774062980214356018]");
        test_tight(f, i(0.5), i(f64::MAX), "[1.171553422455404880545097e-154]");
        test_tight(
            f,
            const_interval!(-0.5, 1.5),
            const_interval!(0.75, 2.0),
            "[-0.4906473147145036447123336, 1.383121385535618559873609]",
        );
    }

    #[test]
    fn inverse_jacobi_sn() {
        let f = TupperIntervalSet::inverse_jacobi_sn;
        test_tight(f, i(0.5), i(0.75), "[0.5422291098035528055845790]");
        test_tight(f, i(-0.5), i(0.75), "[-0.5422291098035528055845790]");
        test_tight(f, i(1.0), i(0.75), "[2.156515647499643235438675]");
        test_tight(f, i(0.5), i(4.0), "[0.8428751774062980214356018]");
        test_tight(
            f,
            i(1.0 - f64::EPSILON / 2.0),
            i(1.0 - f64::EPSILON / 2.0),
            "[18.60847881117785296322419]",
        );
        test_tight(f, i(0.5), i(-f64::MAX), "[2.647417793912317675785029e-152]");
        test_tight(
            f,
            const_interval!(-0.5, 0.75),
            const_interval!(0.25, 1.5),
            "[-0.5651787055895250543076291, 1.108866191457314732556404]",
        );
    }

    #[test]
    fn inverse_jacobi_across_boundary_of_domain() {
        for (f, x, m, y) in [
            (
                TupperIntervalSet::inverse_jacobi_cd as F,
                const_interval!(0.5, 0.75),
                const_interval!(0.0, 1.0),
                "[0.7227342478134156111783774, +inf]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_cd,
                const_interval!(1.5, 2.0),
                const_interval!(0.5, 2.0),
                "[0.7719870320219503914751391, +inf]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_cn,
                const_interval!(0.25, 0.9375),
                i(4.0),
                "[0.3938390797020273849230876, 0.8428751774062980214356018]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_cn,
                const_interval!(0.0, 0.5),
                const_interval!(0.5, 1.0),
                "[1.142429058045777255501396, +inf]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_cn,
                const_interval!(-1.0, 1.0),
                const_interval!(2.0, 3.0),
                "[0, 1.311028777146059905232420]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_dn,
                const_interval!(0.25, 0.75),
                i(0.75),
                "[0.9599228218595895548553281, 2.156515647499643235438675]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_dn,
                const_interval!(-1.0, 1.0),
                i(0.5),
                "[0, 1.854074677301371918433850]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_dn,
                const_interval!(0.5, 1.0),
                const_interval!(0.0, 1.0),
                "[0, 2.156515647499643235438675]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_dn,
                const_interval!(0.9, 1.1),
                const_interval!(-0.5, 0.5),
                "[0, 1.654616667522526914545504]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_sc,
                const_interval!(0.5, 1.0),
                i(4.0),
                "[0.5781608638803451125649254, 0.8428751774062980214356018]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_sd,
                const_interval!(1.0, 3.0),
                i(0.75),
                "[0.9439190322446641153702282, 2.156515647499643235438675]",
            ),
            (
                TupperIntervalSet::inverse_jacobi_sn,
                const_interval!(0.25, 1.0),
                i(4.0),
                "[0.2647143135259529088706764, 0.8428751774062980214356018]",
            ),
        ] {
            let z = f(
                &TupperIntervalSet::from(DecInterval::new(x)),
                &TupperIntervalSet::from(DecInterval::new(m)),
            );
            let z = z.into_iter().exactly_one().unwrap();
            let y = interval!(y).unwrap();
            assert_tight(z.x, y.inf(), y.sup());
            assert_eq!(z.d, Decoration::Trv);
        }

        for (f, x, m) in [
            (TupperIntervalSet::inverse_jacobi_cd as F, 1.0, 1.0),
            (TupperIntervalSet::inverse_jacobi_cn, 0.0, 1.0),
            (TupperIntervalSet::inverse_jacobi_dn, 1.0, 0.0),
            (TupperIntervalSet::inverse_jacobi_sn, 1.0, 1.0),
        ] {
            let z = f(
                &TupperIntervalSet::from(DecInterval::new(i(x))),
                &TupperIntervalSet::from(DecInterval::new(i(m))),
            );
            assert!(z.is_empty());
        }
    }

    #[test]
    fn jacobi_cd() {
        let f: F = |u, m| u.jacobi_cd(m, None);
        let m = 1.0 - 2.0f64.powi(-10);
        test_tight(f, i(1.0), i(m), "[0.9993259661158270954151656]");
        test_tight(f, i(-3.0), i(m), "[0.9522148677264283964199448]");
        test_tight(f, i(2.0), i(-3.0), "[-0.9525516799003991964456581]");
        test_tight(f, i(750.0), i(1.0), "[1]");
        test_tight(
            f,
            i(1.42556342061536e-129),
            i(-2.234430597544426e261),
            "[1.085529930788819777056872e-29]",
        );
        test_tight(
            f,
            const_interval!(12.778285088154917, 12.778286038154917),
            const_interval!(0.99997781, 0.99999997),
            "[-0.9999933966568654622107295, -0.9915450479111100267665168]",
        );
        test_tight(f, i(2.0), i(3.0), "[-1.000004643019739211817691]");
        test_tight(
            f,
            i(1.0),
            const_interval!(0.5, 2.0),
            "[0.7240097216593705400505330, 2.382904016806988428346192]",
        );
        test_pole(
            TupperIntervalSet::jacobi_cd,
            const_interval!(1.25, 1.375),
            i(2.0),
            [
                "[-inf, -11.07612621438833989121116]",
                "[11.60802138378048907967444, +inf]",
            ],
        );
        test_pole(
            TupperIntervalSet::jacobi_cd,
            i(1.0),
            const_interval!(2.0, f64::INFINITY),
            ["[-inf, -1]", "[1, +inf]"],
        );
    }

    #[test]
    fn jacobi_cn() {
        let f = TupperIntervalSet::jacobi_cn;
        test_tight(f, i(1.0), i(0.5), "[0.5959765676721406740210599]");
        test_tight(f, i(-1.0), i(0.5), "[0.5959765676721406740210599]");
        test_tight(f, i(2.0), i(3.0), "[0.9999976785143824864541559]");
        test_tight(f, i(2.0), i(-3.0), "[-0.9874761573651182628582944]");
        test_tight(f, i(1.0), i(-1e16), "[-0.9999999958884473061272765]");
        test_tight(f, i(30.0), i(1.0), "[1.871524593768034920983166e-13]");
        test_tight(f, i(1e6), i(0.5), "[0.5189701834113255134768892]");
        test_tight(
            f,
            i(1.8540746773013719),
            i(0.5),
            "[2.984563820671769919906022e-17]",
        );
        test_tight(
            f,
            i(663360060657872.1),
            i(1.0000000000009095),
            "[0.002951431296252776693811279]",
        );
        // u is about 1.86 × 2⁵¹ quarter periods.
        test_tight(
            f,
            i(72164134246023456.0),
            i(1.0 + 72.0 * f64::EPSILON),
            "[0.001819629902798985280084132]",
        );
        test_tight(
            f,
            const_interval!(1.0, 2.0),
            i(0.5),
            "[-0.1031836155277618276381131, 0.5959765676721406740210599]",
        );
        assert_eq!(
            eval(f, Interval::ENTIRE, Interval::ENTIRE),
            const_interval!(-1.0, 1.0)
        );
    }

    #[test]
    fn jacobi_cs() {
        let f: F = |u, m| u.jacobi_cs(m, None);
        test_tight(f, i(1.0), i(0.5), "[0.7421858197515208646250531]");
        test_tight(f, i(2.0), i(3.0), "[464.0889706925202167221893]");
        test_tight(f, i(-1.0), i(1.0), "[-0.8509181282393215451338428]");
        test_pole(
            TupperIntervalSet::jacobi_cs,
            const_interval!(-0.125, 0.125),
            i(0.5),
            [
                "[-inf, -7.968737745288077954118006]",
                "[7.968737745288077954118006, +inf]",
            ],
        );
    }

    #[test]
    fn jacobi_dc() {
        let f: F = |u, m| u.jacobi_dc(m, None);
        test_tight(f, i(1.0), i(0.5), "[1.381196923306613225381243]");
        test_tight(f, i(2.0), i(3.0), "[-0.9999953570018183203889720]");
        test_tight(f, i(750.0), i(1.0), "[1]");
        // dc(u | 2) has a zero, where cd(u | 2) has a pole.
        test_tight(
            f,
            const_interval!(1.25, 1.375),
            i(2.0),
            "[-0.09028427273616286504945019, 0.08614732579639002832225929]",
        );
    }

    #[test]
    fn jacobi_dn() {
        let f = TupperIntervalSet::jacobi_dn;
        test_tight(f, i(1.0), i(0.5), "[0.8231610016315962694466316]");
        test_tight(f, i(-1.0), i(0.5), "[0.8231610016315962694466316]");
        test_tight(f, i(2.0), i(3.0), "[-0.9999930355269794603440386]");
        test_tight(f, i(2.0), i(-3.0), "[1.036664128783407156555625]");
        test_tight(f, i(3.0), i(-1e6), "[5.810365593269073540697725]");
        test_tight(f, i(1.0), i(-1e16), "[9068.134025719172997535932]");
        test_tight(
            f,
            i(18.373225184473696),
            i(1.0000000000011453),
            "[-1.363183304917075241194185e-5]",
        );
        test_tight(f, i(30.0), i(1.0), "[1.871524593768034920983166e-13]");
        test_tight(f, i(1e6), i(0.5), "[0.7966586631895698035924877]");
        test_tight(
            f,
            const_interval!(0.0, 3.0),
            i(0.5),
            "[0.7071067811865475244008444, 1]",
        );
        let y = eval(f, Interval::ENTIRE, Interval::ENTIRE);
        assert!(y.inf() == -1.0 && y.sup() == f64::INFINITY);
    }

    #[test]
    fn jacobi_ds() {
        let f: F = |u, m| u.jacobi_ds(m, None);
        test_tight(f, i(1.0), i(0.5), "[1.025104770762597230816659]");
        test_tight(f, i(2.0), i(3.0), "[-464.0868159282731537885303]");
        test_tight(f, i(2.0), i(-3.0), "[6.570800876984239999445152]");
        test_tight(f, i(-1.0), i(1.0), "[-0.8509181282393215451338428]");
    }

    #[test]
    fn jacobi_sc() {
        let f: F = |u, m| u.jacobi_sc(m, None);
        test_tight(f, i(1.0), i(0.5), "[1.347371471385418948368912]");
        test_tight(f, i(2.0), i(3.0), "[0.002154759244779693128283195]");
        test_tight(f, i(2.0), i(-3.0), "[-0.1597692315290353553877487]");
        test_tight(f, i(-1.0), i(1.0), "[-1.175201193643801456882382]");
    }

    #[test]
    fn jacobi_sd() {
        let f: F = |u, m| u.jacobi_sd(m, None);
        let m = 1.0 - 2.0f64.powi(-10);
        test_tight(f, i(1.0), i(m), "[1.174715356751943998389491]");
        test_tight(f, i(-3.0), i(m), "[-9.773726514338235976197620]");
        test_tight(f, i(2.0), i(-3.0), "[0.1521884498893784527104455]");
        test_tight(f, i(-1.0), i(1.0), "[-1.175201193643801456882382]");
        test_tight(f, i(2.0), i(3.0), "[-0.002154769249369399889547224]");
        // √(1 - m) varies by a factor of 32, but sd(3 | m) hardly does.
        let y = eval(
            f,
            i(3.0),
            const_interval!(0.9999990463256836, 0.9999999990686774),
        );
        assert!(const_interval!(10.01763042161906, 10.01787468862876).subset(y) && y.wid() < 1e-3);
    }

    #[test]
    fn jacobi_sn() {
        let f = TupperIntervalSet::jacobi_sn;
        test_tight(f, i(1.0), i(0.5), "[0.8030018248956438876393973]");
        test_tight(f, i(-1.0), i(0.5), "[-0.8030018248956438876393973]");
        test_tight(f, i(1e-10), i(0.5), "[9.999999999999999999975000e-11]");
        test_tight(f, i(2.0), i(3.0), "[0.002154754242537097167875609]");
        test_tight(f, i(3.0), i(1e6), "[0.0002199217267668790165609245]");
        test_tight(f, i(1e-7), i(-1e16), "[1.101323284130815811201606e-4]");
        test_tight(f, i(1.0), i(-1e16), "[-9.068133970581037621283250e-5]");
        test_tight(
            f,
            i(6.709417052929787e-16),
            i(-8.822515032786182e32),
            "[7.605688638290628988617125e-9]",
        );
        test_tight(f, i(2.0), i(-3.0), "[0.1577683068154697309295094]");
        test_tight(f, i(2.0), i(1.0), "[0.9640275800758168839464137]");
        test_tight(
            f,
            i(5.0),
            i(1.0 - 2.0f64.powi(-40)),
            "[0.9999092042628222778054979]",
        );
        test_tight(f, i(1e6), i(0.5), "[0.8547923424610302139410850]");
        test_tight(
            f,
            const_interval!(0.5, 1.0),
            i(0.5),
            "[0.4707504736556572833323919, 0.8030018248956438876393973]",
        );
        test_tight(
            f,
            i(1.0),
            const_interval!(0.0, 1.0),
            "[0.7615941559557648881194583, 0.8414709848078965066525023]",
        );
        assert_eq!(
            eval(f, const_interval!(0.0, 10.0), i(0.5)),
            const_interval!(-1.0, 1.0)
        );
        // Beyond 2⁵² quarter periods, the enclosure is [-1, 1].
        assert_eq!(eval(f, i(1e300), i(-1e16)), M_ONE_TO_ONE);
        assert_eq!(
            eval(f, i(1e307), const_interval!(0.107, 0.1391)),
            M_ONE_TO_ONE
        );
        assert_eq!(
            eval(f, Interval::ENTIRE, Interval::ENTIRE),
            const_interval!(-1.0, 1.0)
        );
    }
}
