//! The elliptic integrals of the third kind Π(n | m) and Π(n; φ | m) for complex n, φ, and m.

use super::{
    arithmetic::{Complex, Disk},
    carlson::{carlson_fd, carlson_j, Jet},
    elliptic::{
        self, merge, pieces, position_of_complement, root, split_at_0, strips, Argument, Kind,
        Piece, Position, Side,
    },
    *,
};
use crate::arb_interval_set_ops::{cached, cos, sin, sinh, Cache};
use std::{array, cell::RefCell, iter::once};

impl TupperIntervalSet {
    /// Evaluates |Π(n + i ν | a + i b)|, where n is `self`.
    pub fn abs_elliptic_pi(&self, nu: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.elliptic_pi_part(nu, a, b, site, Complex::abs)
    }

    /// Evaluates |Π(n + i ν; x + i y | a + i b)|, where n is `self` and `xs` is (ν, x, y, a, b).
    pub fn abs_elliptic_pi_inc(&self, xs: [&Self; 5], site: Option<Site>) -> Self {
        self.elliptic_pi_inc_part(xs, site, Complex::abs)
    }

    /// Evaluates Im(Π(n + i ν | a + i b)), where n is `self`.
    pub fn im_elliptic_pi(&self, nu: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.elliptic_pi_part(nu, a, b, site, |w| w.im)
    }

    /// Evaluates Im(Π(n + i ν; x + i y | a + i b)), where n is `self` and `xs` is (ν, x, y, a, b).
    pub fn im_elliptic_pi_inc(&self, xs: [&Self; 5], site: Option<Site>) -> Self {
        self.elliptic_pi_inc_part(xs, site, |w| w.im)
    }

    /// Evaluates Re(Π(n + i ν | a + i b)), where n is `self`.
    pub fn re_elliptic_pi(&self, nu: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.elliptic_pi_part(nu, a, b, site, |w| w.re)
    }

    /// Evaluates Re(Π(n + i ν; x + i y | a + i b)), where n is `self` and `xs` is (ν, x, y, a, b).
    pub fn re_elliptic_pi_inc(&self, xs: [&Self; 5], site: Option<Site>) -> Self {
        self.elliptic_pi_inc_part(xs, site, |w| w.re)
    }

    /// Evaluates `part`(Π(n + i ν | a + i b)), where n is `self`.
    fn elliptic_pi_part(
        &self,
        nu: &Self,
        a: &Self,
        b: &Self,
        site: Option<Site>,
        part: fn(Complex) -> Interval,
    ) -> Self {
        Self::elliptic_if_real(|| self.elliptic_pi(a), a, &[nu, b], part).unwrap_or_else(|| {
            Self::map_n([self, nu, a, b], site, |[n, nu, a, b]| {
                let (ws, dec) = complete(Complex::new(n, nu), Complex::new(a, b));
                (ws.map(part), dec)
            })
        })
    }

    /// Evaluates `part`(Π(n + i ν; x + i y | a + i b)), where n is `self`.
    fn elliptic_pi_inc_part(
        &self,
        [nu, x, y, a, b]: [&Self; 5],
        site: Option<Site>,
        part: fn(Complex) -> Interval,
    ) -> Self {
        let real = || self.elliptic_pi_inc(x, a);
        Self::elliptic_if_real(real, a, &[nu, y, b], part).unwrap_or_else(|| {
            Self::map_n([self, nu, x, y, a, b], site, |[n, nu, x, y, a, b]| {
                let [n, phi, m] = [(n, nu), (x, y), (a, b)].map(|(x, y)| Complex::new(x, y));
                let (ws, dec) = incomplete(n, phi, m);
                (ws.map(part), dec)
            })
        })
    }
}

/// Returns the value of a function at `position` relative to its branch cut in n, where `f` returns
/// the limit from the given side of the branch cut, or the value away from it for [`None`].
fn at_position(position: Position, f: impl Fn(Option<Side>) -> Complex) -> Complex {
    match position {
        Position::Away => f(None),
        Position::On => (f(Some(Side::Below)) + f(Some(Side::Above))) * I_ONE_HALF,
        Position::OnSide(side) => f(Some(side)),
    }
}

/// Returns enclosures of Π(n | m) in the same way as [`incomplete`].
fn complete(n: Complex, m: Complex) -> ([Complex; 3], Decoration) {
    type Key = (Complex, Complex);
    thread_local! {
        static CACHE: Cache<Key, ([Complex; 3], Decoration)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (n, m), || {
        let pieces = iproduct!(split_at_0(n.im), split_at_0(m.im))
            .map(|(nu, mu)| {
                let (n, m) = (Complex::new(n.re, nu), Complex::new(m.re, mu));
                Piece {
                    n: position_of_complement(n),
                    m: position_of_complement(m).m_side(),
                    value: complete_on_side(n, m),
                }
            })
            .collect();
        merge(pieces, complete_can_be_undefined(n, m))
    })
}

/// Returns `true` if the box can contain a point at which Π(n | m) is undefined.
fn complete_can_be_undefined(n: Complex, m: Complex) -> bool {
    n.contains(1.0) || m.contains(1.0) || mean_can_be_undefined(&Argument::HALF_PERIOD, n, m)
}

/// Does the same as [`complete_on_side`], where 1 - n is on `n_side` of the branch cut of √w.
/// The enclosure is tight even if `m` contains the logarithmic singular point 1, or is unbounded.
/// Returns [`None`] if no bounded enclosure is found.
fn complete_for_wide_m(n: Complex, m: Complex, n_side: Option<Side>) -> Option<Complex> {
    // Let x = √(1 - n/m), y = √(1 - n), and g = n/(x y). By DLMF 19.21.6, 19.25.1, and 19.25.2,
    // Π(n | m) = K(m) + g (K(m)/m (R_F(x², y², 1) - n R_D(x², y², 1) / 3) - E(m)/m R_F(x², y², 1)),
    // where only K(m) is unbounded as m → 1. If x² < 0, it also holds for -x, since Π(n | m)
    // is analytic there. It also does if Im(x) and Im(y) have opposite signs: x² can be moved
    // to (-∞, 0) for fixed n without crossing the segment from y² to 1, where m ∈ [1, ∞), while
    // Im(-x + y) ≠ 0 and Im(-x + 1) ≠ 0. The root closer to y keeps x + y away from 0.
    let y2 = Complex::ONE - n;
    let y = root(y2, n_side, false);
    let m_recip = m.recip()?;
    let n_over_m = n * m_recip;
    let x2 = Complex::ONE - n_over_m;
    let x = x2
        .sqrt()
        .or_else(|| Disk::from(x2).root().map(Complex::from))?;
    let x = if (x * y.conj()).re.mid() < 0.0 { -x } else { x };
    let [rf, rd] = carlson_fd(x, y, Complex::ONE, n_over_m, n);
    let g = n * (x * y).recip()?;
    let [k, e] = [Kind::First, Kind::Second].map(|kind| elliptic::complete(kind, m));
    // |E(m)| ≤ (π/2) √(1 + |m|).
    let r = m_recip.abs();
    let e_over_m =
        (e * m_recip).intersection(Complex::square(Interval::FRAC_PI_2 * (r.sqr() + r).sqrt()));
    let third = I_ONE / point(3.0);
    Some(k * (Complex::ONE + g * m_recip * (rf - n * rd * third)) - g * e_over_m * rf)
}

/// Does the same as [`complete_on_side`], where 1 - m is on `m_side` of the branch cut of √w.
/// The enclosure is tight even if `n` contains the branch point 1, or is unbounded.
/// Returns [`None`] if no bounded enclosure is found.
fn complete_for_wide_n(n: Complex, m: Complex, m_side: Option<Side>) -> Option<Complex> {
    // Let u = m/(m - n), ω = u (1 - n), x = √(1 - ω), and y = √(1 - m). By DLMF 19.6.15, 19.7.10,
    // and 19.25.2,
    // Π(n | m) = u (K(m) - x² R_J(0, y², 1, x²) / 3) + (π/2) x / (y √(1 - n)),
    // where only the last term is unbounded as n → 1.
    let u = m * (m - n).recip()?;
    let omega = (u * (Complex::ONE - n)).intersection(m + (Complex::ONE - m) * u);
    let x2 = Complex::ONE - omega;
    let x = x2.sqrt()?;
    let y2 = Complex::ONE - m;
    let y = root(y2, m_side, false);
    let [zero, one] = [Complex::ZERO, Complex::ONE];
    let j = carlson_j(
        [zero, y, one, x].map(|z| Jet::new(z.into(), [])),
        [x2, m - omega, -omega].map(|z| Jet::new(z.into(), [])),
    )?;
    let k = elliptic::complete(Kind::First, m);
    let third = I_ONE / point(3.0);
    let w = u * (k - x2 * Complex::from(j.value) * third);
    if position_of_complement(n) == Position::On {
        // The values of the last term on both sides of the branch cut cancel out.
        return Some(w);
    }

    // If n contains 1, the real and imaginary parts of 1/√(1 - n) can be unbounded,
    // but its argument is bounded.
    let Complex { re: a, im: b } = Complex::ONE - n;
    let arg = if b.inf() < 0.0 {
        -atan2(-b, a)
    } else {
        atan2(b, a)
    };
    let c = x * y.recip()?;
    let abs = c.abs() * Interval::FRAC_PI_2 / hypot(a, b).sqrt();
    let arg = atan2(c.im, c.re) - arg * I_ONE_HALF;
    Some(w + Complex::new(abs * cos(arg), abs * sin(arg)))
}

/// Returns an enclosure of Π(n | m), where [1, ∞) does not intersect the interior of `n` or `m`.
///
/// For real n > 1, the mean of the limits from both sides of the branch cut is taken.
/// For real m > 1, the limit from Im(1 - m) > 0 is taken.
fn complete_on_side(n: Complex, m: Complex) -> Complex {
    type Key = (Complex, Complex);
    thread_local! {
        static CACHE: Cache<Key, Complex> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (n, m), || {
        if n == Complex::ONE || m == Complex::ONE {
            return Complex::EMPTY;
        }
        // Π(n | m) is unbounded as n → 1⁻, but bounded as n → 1⁺ along the branch cut.
        if n.im == I_ZERO && n.re.inf() < 1.0 && n.re.sup() > 1.0 {
            let [n1, n2] =
                [NEGATIVE, POSITIVE].map(|x| Complex::new((x + I_ONE).intersection(n.re), I_ZERO));
            return complete_on_side(n1, m).convex_hull(complete_on_side(n2, m));
        }
        let m_side = position_of_complement(m).m_side();
        let n_position = position_of_complement(n);
        let mut w = at_position(n_position, |n_side| {
            on_side(&Argument::HALF_PERIOD, n, m, n_side, m_side)
        });
        // Whether `z` is wide relative to its distance to the singular point 1.
        let is_wide = |z: Complex| (z - Complex::ONE).abs().inf() <= 4.0 * z.wid();
        // For large |n|, the terms of Π in `legendre` nearly cancel out.
        if is_wide(n) || n.abs().sup() > 1.0 {
            w = w.intersection(complete_for_wide_n(n, m, m_side).unwrap_or(Complex::ENTIRE));
        }
        if is_wide(m) {
            w = w.intersection(at_position(n_position, |n_side| {
                complete_for_wide_m(n, m, n_side).unwrap_or(Complex::ENTIRE)
            }));
        }
        if n.im == I_ZERO && m.im == I_ZERO && m_side.is_none() {
            w.im = I_ZERO;
        }
        w
    })
}

/// Returns the endpoint y₀ of y = Im(`phi`) nearer to 0, and [-s, s] for a number s such that
/// |∂Π/∂φ| ≤ s where |Im(φ)| ≥ |y₀|, and its integral over y ∈ [y₀, ±∞) is also at most s.
/// Returns [`None`] if both sides of `phi` are at most 1/2 long, y contains 0,
/// or |n| sinh²(y₀) or |m| sinh²(y₀) can be less than 2.
fn flat_end(n: Complex, phi: Complex, m: Complex) -> Option<(Interval, Interval)> {
    let y = phi.im;
    if y.wid().max(phi.re.wid()) <= 0.5 || y.contains(0.0) {
        return None;
    }
    let y0 = point(if y.inf() > 0.0 { y.inf() } else { y.sup() });
    let sinh2 = sinh(y0).sqr();
    let [a, b] = [n, m].map(|w| w.abs() * sinh2);
    // If |n| sinh²(y₀) ≥ 2, |m| sinh²(y₀) ≥ 2, and |y| ≥ |y₀|, then
    // |∂Π/∂φ| ≤ 1/((|n| sinh²(y) - 1) √(|m| sinh²(y) - 1)) ≤ (2/|n|) √(2/|m|) / sinh³|y|,
    // whose integral is at most (2/|n|) √(2/|m|) / sinh³|y₀|, since that of 1/sinh|y| is
    // ln(coth|y₀/2|) ≤ 1/sinh|y₀|.
    (a.inf() >= 2.0 && b.inf() >= 2.0).then(|| {
        let s = I_TWO / a * (I_TWO / b).sqrt();
        (y0, s.convex_hull(-s))
    })
}

/// Returns enclosures of Π(n; φ | m) for |Re(φ)| ≤ π/2 on each side of the branch cuts
/// where 1 - n sin²φ ∈ (-∞, 0] and where 1 - m sin²φ ∈ (-∞, 0].
///
/// If the box intersects a branch cut, none of Re(φ), Im(φ), Im(n), and Im(m) may contain 0
/// in its interior. If one of them has 0 as an endpoint, the value is the limit there.
fn in_strip(n: Complex, arg: &Argument, m: Complex) -> SmallVec<[Piece; 2]> {
    let (x, y) = (arg.sin.re, arg.phi.im);
    let m_sides = arg.positions(m).into_iter().map(Position::m_side).dedup();
    iproduct!(m_sides, arg.positions(n))
        .map(|(m_side, position)| {
            let mut value = at_position(position, |n_side| on_side(arg, n, m, n_side, m_side));
            // The values on both sides of the branch cut in n are complex conjugates for real n, φ,
            // and m, and also for imaginary φ if they are divided by i.
            if position == Position::On && n.im == I_ZERO && m.im == I_ZERO && m_side.is_none() {
                if y == I_ZERO {
                    value.im = I_ZERO;
                } else if x == I_ZERO {
                    value.re = I_ZERO;
                }
            }
            // For real n > 1, Π(n; φ | m) is continuous at Re(φ) = ±π/2, so the side is
            // determined by the sign of Im(φ), regardless of that of Re(φ).
            let n = match position {
                Position::OnSide(_) if n.im == I_ZERO && n.re.inf() > 1.0 => {
                    Position::OnSide(if y.sup() > 0.0 {
                        Side::Below
                    } else {
                        Side::Above
                    })
                }
                _ => position,
            };
            Piece {
                n,
                m: m_side,
                value,
            }
        })
        .collect()
}

/// Returns enclosures of Π(n; φ | m) on branches 0 and 1, and that of the values on the branch cut
/// in n, which are the means of those on both sides, and the decoration.
///
/// Π(n; φ | m) has branch cuts where 1 - n sin²φ ∈ (-∞, 0] and where 1 - m sin²φ ∈ (-∞, 0],
/// and others where 1 - n ∈ (-∞, 0] and where 1 - m ∈ (-∞, 0] for |Re(φ)| > π/2.
///
/// For real n and non-real φ with Re(φ) = π/2 + k π, where k ∈ ℤ, the value on the branch cut in n
/// is not the mean, but the limit as φ tends to the point from the side with Im(1 - n sin²φ) > 0.
///
/// For n = m, the mean is undefined, since one of the limits is infinite: the pole sin²θ = 1/n
/// and the branch point sin²θ = 1/m approach the path of integration from opposite sides.
fn incomplete(n: Complex, phi: Complex, m: Complex) -> ([Complex; 3], Decoration) {
    type Key = (Complex, Complex, Complex);
    thread_local! {
        static CACHE: Cache<Key, ([Complex; 3], Decoration)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (n, phi, m), || incomplete_impl(n, phi, m))
}

fn incomplete_impl(n: Complex, phi: Complex, m: Complex) -> ([Complex; 3], Decoration) {
    let pieces = pieces(
        n,
        phi,
        m,
        // Π(1 | m) and Π(n | 1) are undefined.
        |n, m| (n != Complex::ONE && m != Complex::ONE).then(|| complete_on_side(n, m)),
        flat_end,
        in_strip,
    );
    let is_undefined = strips(phi).0.iter().any(|&(k, phi)| {
        let arg = Argument::new(phi);
        // If `flat_end` returns [`Some`], |n sin²φ| ≥ |n| sinh²(Im(φ)) ≥ 2.
        let contains_pole = arg.radicand(n).contains(0.0) && flat_end(n, phi, m).is_none();
        contains_pole
            || mean_can_be_undefined(&arg, n, m)
            || k != I_ZERO && complete_can_be_undefined(n, m)
    });
    merge(pieces, is_undefined)
}

/// Returns an enclosure of Π(n; φ | m) and, if N = 2, those of ∂Π/∂n and ∂Π/∂m,
/// where |Re(φ)| ≤ π/2, or [`None`] if one of them is unbounded.
///
/// `p` and `d` are √(1 - n sin²φ) / cosh(Im(φ)) and √(1 - m sin²φ) / cosh(Im(φ)), which determine
/// the branch.
fn legendre<const N: usize>(
    arg: &Argument,
    [p, d]: [Complex; 2],
    n: Complex,
    m: Complex,
) -> Option<(Complex, [Complex; N])> {
    let (s, x, z) = (arg.sin, arg.cos, Complex::new(arg.sech, I_ZERO));
    let s2 = s.sqr();
    let one = Complex::ONE;
    let (n1, nm) = ((one - n) * s2, (m - n) * s2);

    let zero = Disk::from(0.0);
    let ds2 = Disk::from(s2);
    // Creates a variable, given the derivatives with respect to n and m.
    let jet = |w: Complex, dw: [Disk; 2]| Jet::<N>::new(w.into(), array::from_fn(|i| dw[i]));
    // The derivatives of `p` and `d` with respect to n and m, respectively.
    let (dp, dd) = if N > 0 {
        let derivative = |w: Complex| Some(-ds2 * Disk::from(w).recip()? / 2.0);
        (derivative(p)?, derivative(d)?)
    } else {
        (zero, zero)
    };
    let rj = carlson_j(
        [
            jet(x, [zero; 2]),
            jet(d, [zero, dd]),
            jet(z, [zero; 2]),
            jet(p, [dp, zero]),
        ],
        [
            jet(n1, [-ds2, zero]),
            jet(nm, [-ds2, ds2]),
            jet(-n * s2, [-ds2, zero]),
        ],
    )?;
    let is_real = [x, z, d, p].iter().all(|w| w.im == I_ZERO) && (s.re == I_ZERO || s.im == I_ZERO);
    let j = Complex::from(rj.value);
    let j = if is_real {
        Complex::new(j.re, I_ZERO)
    } else {
        j
    };

    // DLMF 19.25.14
    let [rf, rd] = carlson_fd(x, z, d, (one - m) * s2, -m * s2);
    let third = I_ONE / point(3.0);
    let s3 = s2 * s * third;
    let w = s * rf + s3 * n * j;
    let mut dw = [Complex::ZERO; N];
    let derivatives = rj.derivatives.map(Complex::from);
    if let ([dn, dm], [jn, jm]) = (&mut dw[..], &derivatives[..]) {
        *dn = s3 * (j + n * *jn);
        *dm = s3 * (n * *jm + rd * I_ONE_HALF);
    }
    Some((w, dw))
}

/// Returns `true` if the box can contain a point with n = m on the branch cut in n, where the mean
/// of the values on both sides is undefined.
fn mean_can_be_undefined(arg: &Argument, n: Complex, m: Complex) -> bool {
    let n = n.intersection(m);
    let p2 = arg.radicand(n);
    // For n ∈ (0, 1), 1 - n sin²φ ∈ (-∞, 0] only if |Re(φ)| = π/2, where the value is not the mean.
    let is_mean = n.im != I_ZERO || n.re.inf() <= 0.0 || n.re.sup() >= 1.0;
    p2.re.inf() <= 0.0 && p2.im.contains(0.0) && is_mean
}

/// Returns an enclosure of Π(n; φ | m) for |Re(φ)| ≤ π/2, where 1 - n sin²φ is on `n_side`
/// and 1 - m sin²φ is on `m_side` of the branch cut of √w. For [`None`], there must be no point
/// on the branch cut.
fn on_side(
    arg: &Argument,
    n: Complex,
    m: Complex,
    n_side: Option<Side>,
    m_side: Option<Side>,
) -> Complex {
    let [p2, d2] = [n, m].map(|z| arg.radicand(z));
    // `carlson_j` cannot be evaluated at a point on the other side of a branch cut.
    let is_on_side = |w: Complex, side: Option<Side>| match side {
        None => true,
        Some(Side::Below) => w.im.sup() <= 0.0,
        Some(Side::Above) => w.im.inf() >= 0.0,
    };
    let [n_is_crossed, m_is_crossed] =
        [(p2, n_side), (d2, m_side)].map(|(w, side)| !is_on_side(w, side));

    let value = |arg: &Argument, roots: [Complex; 2], n: Complex, m: Complex| {
        legendre::<0>(arg, roots, n, m).map_or(Complex::ENTIRE, |(w, _)| w)
    };
    let roots = [root(p2, n_side, false), root(d2, m_side, false)];
    let w = value(arg, roots, n, m);

    if n_is_crossed || m_is_crossed {
        // For fixed φ, the points (n, m) of the box on the sides form a convex set. If a corner
        // (n₀, m₀) is in the set for every φ, the path from (n₀, φ₀, m₀) to (n₀, φ, m₀)
        // to (n, φ, m) stays on the sides.
        let find_corner = |z: Complex, side: Option<Side>| {
            iproduct!([z.re.inf(), z.re.sup()], [z.im.inf(), z.im.sup()])
                .filter(|(x, y)| x.is_finite() && y.is_finite())
                .map(|(x, y)| Complex::new(point(x), point(y)))
                .find(|z| is_on_side(arg.radicand(*z), side))
        };
        if let (Some(n0), Some(m0)) = (find_corner(n, n_side), find_corner(m, m_side)) {
            let Some((_, [w_n, w_m])) = legendre::<2>(arg, roots, n, m) else {
                return w;
            };
            let w0 = on_side(arg, n0, m0, n_side, m_side);
            return w.intersection(w0 + w_n * (n - n0) + w_m * (m - m0));
        }
    }

    // Whether Π can be continued analytically from the side to the entire box.
    let [n_extended, m_extended] = [p2, d2].map(|w| w.re.sup() < 0.0);
    let roots = |arg: &Argument, n: Complex, m: Complex| {
        [
            root(arg.radicand(n), n_side, n_extended),
            root(arg.radicand(m), m_side, m_extended),
        ]
    };
    let (n0, m0) = (n.mid(), m.mid());
    let (dn, dm) = (n - n0, m - m0);
    if [arg.phi.mid() - arg.phi, dn, dm]
        .iter()
        .all(|d| *d == Complex::ZERO)
        || n_is_crossed && !n_extended
        || m_is_crossed && !m_extended
    {
        return w;
    }

    // The rest assumes that Π is analytic on the box.

    let find_point = |phi0: Complex, ys: &[f64]| {
        let x = arg.phi.re;
        let mid = if arg.phi == phi0 {
            *arg
        } else {
            Argument::new(phi0)
        };
        let ends = iproduct!([x.inf(), x.sup()], ys)
            .map(|(x, y)| Argument::new(Complex::new(point(x), point(*y))));
        once(mid).chain(ends).find(|arg| {
            is_on_side(arg.radicand(n0), n_side) && is_on_side(arg.radicand(m0), m_side)
        })
    };

    if let Some((y0, slope)) = flat_end(n, arg.phi, m) {
        let x = arg.phi.re;
        return match find_point(Complex::new(point(x.mid()), y0), &[y0.mid()]) {
            Some(arg0) => {
                // `r` contains the real and imaginary parts of the integral of ∂Π/∂φ
                // along the path from x₀ + i y₀ to x + i y₀ to x + i y.
                let r = slope * (I_ONE + (x - arg0.phi.re).abs());
                w.intersection(value(&arg0, roots(&arg0, n, m), n, m) + Complex::new(r, r))
            }
            _ => w,
        };
    }

    let y = arg.phi.im;
    let ys: &[_] = if y.is_common_interval() {
        &[y.inf(), y.sup()]
    } else {
        &[]
    };
    let Some(arg0) = find_point(arg.phi.mid(), ys) else {
        return w;
    };
    let dphi = arg.phi - arg0.phi;

    // The mean value form for the path from (n₀, φ₀, m₀) to (n, φ₀, m) to (n, φ, m) needs ∂Π/∂n
    // and ∂Π/∂m only at φ₀. Their enclosures over the box are unbounded if q = 0 in `carlson_j`
    // at a point of the box, though they are bounded there.
    let mean_value_form = || {
        let mut r = value(&arg0, roots(&arg0, n0, m0), n0, m0);
        if dn != Complex::ZERO || dm != Complex::ZERO {
            let (_, [w_n, w_m]) = legendre::<2>(&arg0, roots(&arg0, n, m), n, m)?;
            r = r + w_n * dn + w_m * dm;
        }
        if dphi != Complex::ZERO {
            // ∂Π/∂φ = 1/((1 - n sin²φ) √(1 - m sin²φ)) and
            // ∂²Π/∂φ² = sin(2 φ) (n/(1 - n sin²φ) + m/(2 (1 - m sin²φ))) ∂Π/∂φ.
            let slope = |arg: &Argument| {
                let [p_recip, d_recip] = roots(arg, n, m).map(Complex::recip);
                let (p2_recip, d_recip) = (p_recip?.sqr(), d_recip?);
                let t = arg.sech;
                Some((p2_recip * d_recip * (t * t.sqr()), p2_recip, d_recip.sqr()))
            };
            let (f, ..) = slope(&arg0)?;
            let (g, p2_recip, d2_recip) = slope(arg)?;
            let sc = arg.sin * arg.cos;
            let h = g * sc * (n * p2_recip + m * d2_recip * I_ONE_HALF);
            r = r + (f * dphi + h * dphi.sqr()).intersection(g * dphi);
        }
        Some(r)
    };
    mean_value_form().map_or(w, |r| w.intersection(r))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::rect;
    use std::f64::consts::FRAC_PI_2;

    const INF: f64 = f64::INFINITY;

    /// Returns the real part, the imaginary part, and the absolute value of Π(n; φ | m).
    fn eval(n: Complex, phi: Complex, m: Complex, site: Option<Site>) -> [TupperIntervalSet; 3] {
        let [n, nu, x, y, a, b] = [n.re, n.im, phi.re, phi.im, m.re, m.im]
            .map(|x| TupperIntervalSet::from(DecInterval::new(x)));
        [
            n.re_elliptic_pi_inc([&nu, &x, &y, &a, &b], site),
            n.im_elliptic_pi_inc([&nu, &x, &y, &a, &b], site),
            n.abs_elliptic_pi_inc([&nu, &x, &y, &a, &b], site),
        ]
    }

    /// Returns the real part, the imaginary part, and the absolute value of Π(n | m).
    fn eval_complete(n: Complex, m: Complex) -> [TupperIntervalSet; 3] {
        let [n, nu, a, b] =
            [n.re, n.im, m.re, m.im].map(|x| TupperIntervalSet::from(DecInterval::new(x)));
        [
            n.re_elliptic_pi(&nu, &a, &b, None),
            n.im_elliptic_pi(&nu, &a, &b, None),
            n.abs_elliptic_pi(&nu, &a, &b, None),
        ]
    }

    /// Evaluates in the same way as [`eval`] where Π(n; φ | m) is continuous.
    fn eval_continuous(n: Complex, phi: Complex, m: Complex) -> Complex {
        let [u, v, r] = eval(n, phi, m, None).map(|w| {
            let w = w.into_iter().exactly_one().unwrap();
            assert!(w.d >= Decoration::Dac, "{n:?} {phi:?} {m:?}");
            w.x
        });
        let w = Complex::new(u, v);
        assert_eq!(r, w.abs());
        w
    }

    fn real(x: f64) -> Complex {
        Complex::new(point(x), I_ZERO)
    }

    #[test]
    fn elliptic_pi_axes() {
        let zero = &TupperIntervalSet::from(DI_ZERO);
        let is_zero = |w: TupperIntervalSet| !w.is_empty() && w.iter().all(|w| w.x == I_ZERO);
        for (n, m, x, y) in [
            (0.5, 0.5, 1.25, 0.5),
            // On the branch cut on the imaginary axis:
            (-3.0, 0.75, 4.0, 1.25),
            (2.0, -3.0, 1.25, 0.5),
            (3.0, 0.5, -4.0, 0.5),
            // q < 0 in `carlson_j`.
            (10.0, 0.5, 1.25, 0.5),
            (0.5, 2.0, 0.5, 0.5),
        ] {
            // Π(n | m) and Π(n; φ | m) agree with the real functions on the real axis,
            // and the latter is imaginary on the imaginary axis.
            let set = |x: f64| TupperIntervalSet::from(DecInterval::new(point(x)));
            let (n_set, m_set, x_set) = (&set(n), &set(m), &set(x));
            let y = &TupperIntervalSet::from(DecInterval::new(interval!(y - 0.25, y).unwrap()));
            let pi = n_set.elliptic_pi_inc(x_set, m_set);
            let im = n_set.im_elliptic_pi_inc([zero, x_set, zero, m_set, zero], None);
            let re = n_set.re_elliptic_pi_inc([zero, x_set, zero, m_set, zero], None);
            assert_eq!(re, pi);
            assert!(is_zero(im));
            assert!(is_zero(
                n_set.re_elliptic_pi_inc([zero, zero, y, m_set, zero], None)
            ));

            let is_close = |[w, _, _]: [Complex; 3], pi: TupperIntervalSet| {
                let pi = pi.into_iter().exactly_one().unwrap().x;
                (w - Complex::new(pi, I_ZERO)).abs().sup() < 1e-12
            };
            assert!(is_close(incomplete(real(n), real(x), real(m)).0, pi));
            if m < 1.0 {
                let pi = n_set.elliptic_pi(m_set);
                assert_eq!(n_set.re_elliptic_pi(zero, m_set, zero, None), pi);
                assert!(is_zero(n_set.im_elliptic_pi(zero, m_set, zero, None)));
                assert!(is_close(complete(real(n), real(m)).0, pi));
            }
        }
    }

    #[test]
    fn elliptic_pi_bounds() {
        // The bounds are compared with the ranges of samples on the edges of the rectangles.
        let samples = |[x, y]: [f64; 2], r: f64| {
            (-2..=2)
                .map(|k| k as f64 / 2.0)
                .flat_map(|t| [[t, -1.0], [t, 1.0], [-1.0, t], [1.0, t]])
                .map(|[s, t]| rect([x + r * s, y + r * t], [0.0; 2]))
                .unique_by(|z| [z.re, z.im].map(|x| x.mid().to_bits()))
                .collect_vec()
        };
        for ((n, rn), (phi, rphi), (m, rm)) in [
            (([0.5, 0.25], 0.0), ([0.5, 0.75], 0.05), ([0.25, 0.5], 0.0)),
            (([0.5, 0.25], 0.05), ([0.5, 0.75], 0.0), ([0.25, 0.5], 0.0)),
            (([0.5, 0.25], 0.0), ([0.5, 0.75], 0.0), ([0.25, 0.5], 0.05)),
            (
                ([0.5, 0.25], 0.05),
                ([0.5, 0.75], 0.05),
                ([0.25, 0.5], 0.05),
            ),
            (([-3.0, 1.0], 0.0), ([4.0, 1.0], 0.05), ([2.0, -0.5], 0.0)),
            (([0.75, 2.0], 0.0), ([0.5, -2.0], 0.05), ([-1.25, 1.5], 0.0)),
            (
                ([0.75, 2.0], 1e-3),
                ([0.5, -2.0], 0.0),
                ([-1.25, 1.5], 1e-3),
            ),
            // q = 0 at a point of the box in `carlson_j`.
            (
                ([0.5, 1.0], 0.0),
                ([1.458901, -0.684628], 0.01),
                ([0.8, 0.0], 1e-9),
            ),
            // Near the singular points n = 1 and m = 1:
            (([1.0, 1e-6], 2e-7), ([4.0, 1.0], 0.0), ([0.5, 0.5], 0.0)),
            (([0.5, 0.5], 0.0), ([4.0, 1.0], 0.0), ([1.0, 1e-6], 2e-7)),
        ] {
            let mut range = Complex::EMPTY;
            for (n, phi, m) in iproduct!(samples(n, rn), samples(phi, rphi), samples(m, rm)) {
                range = range.convex_hull(eval_continuous(n, phi, m).mid());
            }
            let w = eval_continuous(rect(n, [rn; 2]), rect(phi, [rphi; 2]), rect(m, [rm; 2]));
            for (w, range) in [(w.re, range.re), (w.im, range.im)] {
                assert!(range.subset(w), "{n:?} {phi:?} {m:?}: {w:?}, {range:?}");
                assert!(
                    w.wid() < 3.0 * range.wid(),
                    "{n:?} {phi:?} {m:?}: {w:?}, {range:?}"
                );
            }
        }
    }

    #[test]
    fn elliptic_pi_branches() {
        use Decoration::*;

        let across_axis = |x: f64| rect([x, 0.0], [0.0, 0.001]);
        let test = |n: Complex, phi: Complex, m: Complex, expected: &[(f64, u8)], dec| {
            let site = Site::new(0);
            let [_, w, _] = eval(n, phi, m, Some(site));
            assert_eq!(w.len(), expected.len(), "{n:?} {phi:?} {m:?}: {w:?}");
            for (w, &(t, branch)) in w.iter().zip(expected) {
                assert!(w.x.contains(t) && w.x.wid() < 0.05, "{t}, {}", w.x);
                if expected.len() > 1 {
                    assert_eq!(w.g, BranchMap::new().inserted(site, Branch::new(branch)));
                }
            }
            assert_eq!(w.decoration(), dec);
        };

        // On the branch cut in n, the value is the mean of those on both sides.
        let m = real(0.5);
        let im = 1.2167336027920836;
        let expected = [(im, 0), (-im, 1), (0.0, 1)];
        for x in [1.25, -1.25, 1.625] {
            test(real(3.0), across_axis(x), m, &expected, Def);
        }
        test(
            real(3.0),
            rect([1.57, 0.0], [0.05, 0.001]),
            m,
            &expected,
            Def,
        );
        test(across_axis(3.0), real(1.25), m, &expected, Def);
        test(real(3.0), real(1.25), m, &[(0.0, 0)], Dac);
        // 1 - n sin²φ and 1 - n are on the same side for real φ.
        let im = 3.0 * 1.8137993642342179;
        let expected = [(im, 0), (-im, 1), (0.0, 1)];
        test(across_axis(2.0), real(4.0), m, &expected, Def);
        let expected = [
            (4.38380572119781, 0),
            (-2.871391735739062, 1),
            (0.7562069927293739, 1),
        ];
        let phi = rect([4.0, 1.0], [0.0; 2]);
        test(across_axis(2.0), phi, m, &expected, Def);
        // 1 - n is on the branch cut, but 1 - n sin²φ is not.
        let im = 2.0 * 1.8137993642342179;
        let expected = [(im, 0), (-im, 1), (0.0, 1)];
        test(across_axis(2.0), real(3.25), m, &expected, Def);

        // The branch cuts of Π(n | m):
        for (n, m, im) in [
            (across_axis(2.0), m, 1.8137993642342179),
            (m, across_axis(2.0), 2.104133395784599),
        ] {
            let ([w0, w1, w2], dec) = complete(n, m);
            assert!(w0.im.contains(im) && w1.im.contains(-im) && dec == Def);
            assert_eq!(w2.im.contains(0.0), n.im != I_ZERO);
        }

        // On the branch cut in m, the value is the limit from one side.
        for (x, im) in [(1.25, -1.4604803172676768), (4.25, -5.374309900502171)] {
            let (n, m) = (real(0.5), across_axis(2.0));
            test(n, real(x), m, &[(-im, 0), (im, 1)], Def);
            test(n, real(x), real(2.0), &[(im, 0)], Com);
        }
        let expected = [(5.120699699122511, 0), (-3.2958338839504386, 1)];
        test(real(0.5), phi, across_axis(2.0), &expected, Def);
        // 1 - m is on the branch cut, but 1 - m sin²φ is not.
        let im = 2.0 * 2.104133395784599;
        test(
            real(0.5),
            real(3.25),
            across_axis(2.0),
            &[(im, 0), (-im, 1)],
            Def,
        );

        // 1 - m sin²φ is on both sides, while 1 - m is only on one side.
        let expected = [(-3.04222368257078, 0), (-5.374309900502171, 1)];
        let z = rect([2.0, -0.001], [0.0, 0.001]);
        test(real(0.5), across_axis(4.25), z, &expected, Def);

        // On the branch cuts in both n and m:
        let im = 0.2807618919687952;
        let phi = rect([0.0, 1.5], [0.001, 0.0]);
        let (ws, _) = incomplete(real(-1.0), phi, real(-2.0));
        for (w, im) in ws.iter().zip([im, im, 1.3914826265083864]) {
            assert!(w.im.contains(im) && w.im.wid() < 0.05);
        }

        // The branch cuts in n and m for non-real φ:
        let (z, phi) = (
            rect([0.5878211838332048, -0.7555943739548874], [0.001; 2]),
            rect([1.0; 2], [0.0; 2]),
        );
        let expected = [
            (1.082793764726113, 0),
            (0.09524429555644781, 1),
            (0.5890190301412804, 1),
        ];
        test(z, phi, m, &expected, Def);
        let expected = [(0.9076975053407305, 0), (1.0924221770485059, 1)];
        test(rect([0.5, 1.0], [0.0; 2]), phi, z, &expected, Def);

        // Π(1; φ | m) and Π(n; φ | 1) are undefined for |Re(φ)| ≥ π/2.
        for (n, m) in [(real(1.0), m), (m, real(1.0))] {
            test(n, real(2.0), m, &[], Trv);
            assert!(eval_complete(n, m).iter().all(|w| w.is_empty()));
            let phi = Complex::new(const_interval!(1.0, 2.0), I_ZERO);
            let [u, _, _] = eval(n, phi, m, None);
            let u = u.into_iter().exactly_one().unwrap();
            assert!(u.x.inf() > 1.0 && u.x.sup() == INF && u.d == Trv, "{u:?}");
            let phi = Complex::new(const_interval!(1.0, 5.0), I_ONE);
            let [_, v, _] = eval(n, phi, m, None);
            assert!(!v.is_empty() && v.decoration() == Trv);
        }

        // 1 - n sin²φ = 0 at φ = π/4.
        let phi = rect([0.785, 0.0], [0.01; 2]);
        assert_eq!(eval(real(2.0), phi, m, None)[0].decoration(), Trv);
    }

    #[test]
    fn elliptic_pi_extreme_arguments() {
        let xs = [
            I_ZERO,
            point(5e-324),
            point(-f64::MAX),
            const_interval!(f64::MAX, INF),
            Interval::ENTIRE,
        ];
        let ms = [
            (I_ZERO, I_ZERO),
            (I_ZERO, point(5e-324)),
            (I_ZERO, const_interval!(f64::MAX, INF)),
            (I_ONE, I_ZERO),
            (I_ONE, point(5e-324)),
            (point(1.0_f64.next_up()), I_ZERO),
            (point(-f64::MAX), point(f64::MAX)),
            (const_interval!(-INF, -f64::MAX), I_ZERO),
            (const_interval!(f64::MAX, INF), I_ZERO),
            (Interval::ENTIRE, I_ZERO),
            (Interval::ENTIRE, Interval::ENTIRE),
        ]
        .map(|(a, b)| Complex::new(a, b));
        for (n, m) in iproduct!(ms, ms) {
            eval_complete(n, m);
            for (x, y) in iproduct!(xs, xs) {
                eval(n, Complex::new(x, y), m, None);
            }
        }

        // The limit of Π(n; φ | m) as Im(φ) → +∞ does not depend on Re(φ) for n, m < 1.
        let half = real(0.5);
        for y in [point(f64::MAX), const_interval!(40.0, INF)] {
            let phi = Complex::new(const_interval!(1.0, 1.25), y);
            let w = eval_continuous(half, phi, half);
            assert!((w - rect([0.0, 1.0068615925073928], [0.0; 2])).abs().sup() < 1e-13);
        }

        let phi = Complex::new(const_interval!(0.5, 0.6), const_interval!(2.0, INF));
        let w = eval_continuous(half, phi, half);
        let w0 = eval_continuous(half, rect([0.6, 2.0], [0.0; 2]), half);
        assert!(w0.im.subset(w.im) && w.im.wid() < 0.4, "{w0:?} {w:?}");

        // q is close to (-∞, 0) in `carlson_j`.
        let arg = Argument::new(Complex::new(point(FRAC_PI_2), point(40.0)));
        let pieces = in_strip(real(1e6), &arg, real(1e6));
        assert!(pieces.iter().all(|piece| piece.value.wid() < 1e-12));

        // Π(n; φ | m) = Π(n; φ - k π | m) + 2 k Π(n | m).
        for y in [const_interval!(0.25, 0.75), const_interval!(4.0, INF)] {
            let phi = Complex::new(const_interval!(1e6, INF), y);
            let [u, v, _] = eval(half, phi, half, None);
            assert!(u.iter().all(|u| u.x.inf() > 1.71e6 && u.x.sup() == INF));
            assert!(v.iter().all(|v| v.x.mag() < 8.0));
        }
    }

    #[test]
    fn elliptic_pi_singular_points() {
        let bounds = |n: Complex, m: Complex| {
            let (ws, dec) = complete(n, m);
            assert_eq!(dec, Decoration::Trv);
            let w = ws.into_iter().filter(|w| !w.is_empty()).exactly_one();
            let Complex { re, im } = w.ok().unwrap();
            (re, im)
        };
        let half = real(0.5);

        // Π(n | m) is unbounded as n → 1 except along the branch cut.
        let (u, v) = bounds(Complex::new(const_interval!(1.0, 1.001), I_ZERO), half);
        assert!(const_interval!(-0.847213084793979, -0.8457504337482689).subset(u));
        assert!(u.wid() < 0.05 && v == I_ZERO, "{u:?} {v:?}");
        let (u, v) = bounds(Complex::new(const_interval!(0.999, 1.0), I_ZERO), half);
        assert!(
            u.inf() > 60.0 && u.sup() == INF && v == I_ZERO,
            "{u:?} {v:?}"
        );
        let (u, _) = bounds(Complex::new(const_interval!(0.999, 1.001), I_ZERO), half);
        assert!(u.inf() < -0.8457 && u.sup() == INF, "{u:?}");
        let (u, v) = bounds(Complex::new(I_ONE, const_interval!(0.0, 0.001)), half);
        assert!(u.inf() > 40.0 && u.sup() == INF, "{u:?}");
        assert!(v.inf() > 40.0 && v.sup() == INF, "{v:?}");

        // Only Re(Π(n | m)) is unbounded as m → 1 for real n < 1.
        let (u, v) = bounds(half, Complex::new(const_interval!(0.999, 1.001), I_ZERO));
        assert!(u.inf() > 5.0 && u.sup() == INF, "{u:?}");
        assert!(v.mag() < 5.0, "{v:?}");
        let n = Complex::new(const_interval!(2.0, 2.001), I_ZERO);
        let (u, v) = bounds(n, Complex::new(const_interval!(0.99, 1.0), I_ZERO));
        assert!(
            u.inf() == -INF && u.sup() < -2.0 && v == I_ZERO,
            "{u:?} {v:?}"
        );

        // Π(n | m) and Π(n; φ | m) are undefined for n = m on their branch cuts.
        let two = real(2.0);
        assert_eq!(complete(two, two).1, Decoration::Trv);
        for (n, phi) in [
            (two, real(1.25)),
            (two, Complex::new(point(4.0), I_ONE)),
            (-two, Complex::new(I_ZERO, point(1.5))),
        ] {
            assert_eq!(incomplete(n, phi, n).1, Decoration::Trv);
        }

        // 1 - n sin²φ ≠ 0 where |Im(φ)| is large.
        let phi = Complex::new(const_interval!(0.0, 3.0), const_interval!(5.0, INF));
        assert_eq!(incomplete(half, phi, half).1, Decoration::Def);
    }

    #[test]
    fn elliptic_pi_values() {
        for (n, phi, m, expected) in [
            (
                [0.5, 0.25],
                [0.5, 0.75],
                [0.25, 0.5],
                [0.35706906064656546, 0.6717018159962245],
            ),
            (
                [-3.0, 1.0],
                [4.0, 1.0],
                [2.0, -0.5],
                [2.1944117855511536, -0.08078818348461893],
            ),
            // tan⁻¹(√e) - π is used in the first or the second step of `carlson_j`.
            (
                [0.75, 2.0],
                [0.5, -2.0],
                [-1.25, 1.5],
                [0.03960200122107257, -1.4337228665273536],
            ),
            (
                [2.0, 1.5],
                [-1.5, 1.75],
                [1.25, -0.25],
                [-1.724848546126071, -1.3634831016436462],
            ),
            (
                [1.0, 0.0],
                [1.0, 1.0],
                [0.5, 0.0],
                [0.10686193034324122, 1.021079351312612],
            ),
            (
                [0.5, 0.0],
                [1.0, 1.0],
                [1.0, 0.0],
                [0.18928452421558503, 1.133922173126728],
            ),
            // p ≈ -x in `carlson_j`.
            (
                [1.0, 1.0],
                [1.5703125, -8.0],
                [2.0, 0.0],
                [3.011708878729731, -0.6555143885374893],
            ),
            // arg(1 + e) = ±π in `carlson_j`.
            (
                [-2.2816023691415572, 0.697407711453271],
                [-0.05340380711498227, -1.4437524454882467],
                [-1.5080698411395255, -0.8895429553135736],
                [-1.000298543098491, -1.127565354283236],
            ),
            // On the branch cuts in n:
            (
                [2.0, 0.0],
                [4.0, 0.0],
                [0.5, 1.0],
                [1.718818483350925, -0.7225727123372778],
            ),
            (
                [-2.0, 0.0],
                [0.0, 2.0],
                [0.5, 1.0],
                [-0.05524414452551362, 0.5512684370073976],
            ),
            // On the branch cut in m:
            (
                [2.0, 1.0],
                [1.25, 0.0],
                [3.0, 0.0],
                [2.785950410209041, 0.30855557278956985],
            ),
            // On both of them:
            (
                [3.0, 0.0],
                [1.25, 0.0],
                [2.0, 0.0],
                [-0.3229500307481978, 1.2138292749562771],
            ),
            (
                [2.0, 0.0],
                [1.25, 0.0],
                [3.0, 0.0],
                [1.7818878725606668, -0.8160901903195296],
            ),
            // On both sides of Re(φ) = π/2:
            (
                [0.5, 0.0],
                [1.5, 1.0],
                [0.75, 0.0],
                [-0.7076097188838824, 1.3191289748698696],
            ),
            (
                [0.5, 0.0],
                [1.625, 1.0],
                [0.75, 0.0],
                [7.230101069068419, 1.2508060101802057],
            ),
        ] {
            let [n, phi, m, expected] = [n, phi, m, expected].map(|z| rect(z, [0.0; 2]));
            let w = eval_continuous(n, phi, m);
            let d = (w - expected).abs();
            assert!(
                d.sup() < 1e-12 * w.abs().inf(),
                "{n:?} {phi:?} {m:?}: {w:?}"
            );
        }
    }
}
