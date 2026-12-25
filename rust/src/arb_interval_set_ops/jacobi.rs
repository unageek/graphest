use super::*;
use crate::arb::{Acb, Arb};
use smallvec::SmallVec;

impl TupperIntervalSet {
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
    /// χ = am(k' v, m''), where k' = √(1 - m') and m'' = m'/(m' - 1), for which
    /// sin χ = k' sd(v, m') and cos χ = cd(v, m') (DLMF 22.17.5–22.17.7).
    Chi,
    /// φ = am(v, m'), for which sin φ = sn(v, m') and cos φ = cn(v, m')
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
#[derive(Clone, Copy)]
enum Letter {
    C,
    D,
    N,
    S,
}

/// Returns an enclosure of am(r, m) over r ∈ `r` and m ∈ `m` with m < 1, which is tight at the
/// lower end if `lower` is `true` and at the upper end if `upper` is `true`, where `r` and `m` are
/// narrow real balls, and `x` approximates am(r, m).
fn am(r: &Arb, m: &Acb, mut x: f64, lower: bool, upper: bool) -> Interval {
    use graphest_flint_sys::{arb_gt, arb_lt, arb_sub};
    // am(·, m) is the inverse of F(·, m) (DLMF 22.16.10 and 22.16.11), which is increasing.
    let mut fx = elliptic_f(x, m);
    // Refines x by Newton's method, where 1/F'(φ, m) = √(1 - m sin²φ).
    // The residual F(x, m) - r is computed before rounding, since am can magnify
    // the rounding errors of F(x, m) and r by up to r dn(r, m) / am(r, m), which is large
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
        fx = elliptic_f(x, m);
    }

    // Moves away from x in the direction `dir` until `cmp`(F(φ, m), r) is verified if `tight`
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
            if phi.is_infinite() || verified(&elliptic_f(phi, m)) {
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

/// Returns an enclosure of F(`phi`, m) over m ∈ `m`, which is accurate to about 60 bits
/// if |`phi`| ≲ π/4 and `m` is a narrow real ball.
fn elliptic_f(phi: f64, m: &Acb) -> Arb {
    use graphest_flint_sys::acb_elliptic_f;
    let phi = Acb::from(Arb::from_interval(i(phi)));
    let mut y = Acb::new();
    unsafe {
        acb_elliptic_f(y.as_mut_ptr(), phi.as_ptr(), m.as_ptr(), 0, ARB_PREC);
    }
    y.real()
}

/// Evaluates pq(u, m) for u in `us` and m in `ms`.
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
    // cos φ is cn(u, m) for m ≤ 1, and dn(u, m) for m ≥ 1 (DLMF 22.17.4). `swap` exchanges C and D
    // for m ≥ 1, so that (C, N) always means cos φ. Accordingly, `cn`, `dn` and `sd` below stand
    // for dn(u, m), cn(u, m) and sc(u, m) for m ≥ 1.
    let swap = |p| match p {
        C if recip => D,
        D if recip => C,
        _ => p,
    };
    let m_diff = if recip { m - ONE } else { ONE - m };
    let sn_cn = || {
        let (s, c) = sin_cos(u, m, Phi);
        // sin φ = sn(v, m') = √m sn(u, m) for m ≥ 1 (DLMF 22.17.2).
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
        // sd(u, m) = sin χ / √(1 - m) for m ≤ 1, and sc(u, m) = sd(v, m')/√m = sin χ / √(m - 1)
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
        // am(u, 1) = gd(u) = tan⁻¹(sinh u) (DLMF 22.16.5 and 4.23.40).
        return Some((0, i(u).sinh().atan()));
    }

    // The relative error of r = v - n K(m') is about 2^-prec |v/r|. Since |r| can be as small as
    // about 2^-53 |v|, more than ARB_PREC bits are needed.
    let prec = 2 * ARB_PREC;
    let [mut v, mut m1, mut m2, mut k1, mut k, mut q] = std::array::from_fn(|_| Arb::new());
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
    // Returns x, μ and an approximation of tan am(x, μ), where α - n π/2 = am(x, μ).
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

/// Returns an approximation of sc(`u`, m) = tan am(`u`, m), where |`u`| < K(m) and
/// `k1` = √(1 - m) > 0 are finite. It determines am(`u`, m), since |am(`u`, m)| < π/2.
fn sc_approx(u: f64, k1: f64) -> f64 {
    if k1 > 1.0 {
        // sc(u, m) = sc(√(1 - m) u, m/(m - 1)) / √(1 - m) (DLMF 22.17.5–22.17.7),
        // where √(1 - m/(m - 1)) = 1/√(1 - m).
        sc_approx(k1 * u, 1.0 / k1) / k1
    } else if k1 < 2.0_f64.powi(-13) {
        // For m close to 1, the method in the next branch is inaccurate, since am(u, m)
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
        // α is odd in u, since F(φ, m) is odd in φ.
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
        // dc(u, 2) has a zero, where cd(u, 2) has a pole.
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
        // √(1 - m) varies by a factor of 32, but sd(3, m) hardly does.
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
