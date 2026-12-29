//! The incomplete elliptic integrals F(φ | m) and E(φ | m) for complex φ and m.

use super::{arithmetic::Complex, carlson::carlson_fd, *};
use crate::arb_interval_set_ops::{cached, cos, cosh, sin, sinh, tanh, Cache};
use std::cell::RefCell;

impl TupperIntervalSet {
    /// Evaluates |E(x + i y | a + i b)|, where x is `self`.
    pub fn abs_elliptic_e_inc(&self, y: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.elliptic_inc(y, a, b, site, Kind::Second, Complex::abs)
    }

    /// Evaluates |F(x + i y | a + i b)|, where x is `self`.
    pub fn abs_elliptic_f_inc(&self, y: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.elliptic_inc(y, a, b, site, Kind::First, Complex::abs)
    }

    /// Evaluates Im(E(x + i y | a + i b)), where x is `self`.
    pub fn im_elliptic_e_inc(&self, y: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.elliptic_inc(y, a, b, site, Kind::Second, |w| w.im)
    }

    /// Evaluates Im(F(x + i y | a + i b)), where x is `self`.
    pub fn im_elliptic_f_inc(&self, y: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.elliptic_inc(y, a, b, site, Kind::First, |w| w.im)
    }

    /// Evaluates Re(E(x + i y | a + i b)), where x is `self`.
    pub fn re_elliptic_e_inc(&self, y: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.elliptic_inc(y, a, b, site, Kind::Second, |w| w.re)
    }

    /// Evaluates Re(F(x + i y | a + i b)), where x is `self`.
    pub fn re_elliptic_f_inc(&self, y: &Self, a: &Self, b: &Self, site: Option<Site>) -> Self {
        self.elliptic_inc(y, a, b, site, Kind::First, |w| w.re)
    }

    /// Evaluates `part`(f(x + i y | a + i b)), where x is `self` and f is F or E.
    fn elliptic_inc(
        &self,
        y: &Self,
        a: &Self,
        b: &Self,
        site: Option<Site>,
        kind: Kind,
        part: fn(Complex) -> Interval,
    ) -> Self {
        let real = || match kind {
            Kind::First => self.elliptic_f_inc(a),
            Kind::Second => self.elliptic_e_inc(a),
        };
        Self::elliptic_if_real(real, a, &[y, b], part).unwrap_or_else(|| {
            Self::map_n([self, y, a, b], site, |[x, y, a, b]| {
                let (ws, dec) = incomplete(kind, Complex::new(x, y), Complex::new(a, b));
                (ws.map(part), dec)
            })
        })
    }

    /// Evaluates `part`(w), where w is an elliptic integral with the parameter `m`, if w is real
    /// or undefined. `ims` are the imaginary parts of the arguments, and `real` evaluates w
    /// as a function of the real parts.
    pub(super) fn elliptic_if_real(
        real: impl FnOnce() -> Self,
        m: &Self,
        ims: &[&Self],
        part: fn(Complex) -> Interval,
    ) -> Option<Self> {
        if ims.iter().any(|y| y.iter().any(|y| y.x != I_ZERO)) {
            return None;
        }
        let u = real();
        // For m ≤ 1, w is real or undefined.
        (u.decoration() >= Decoration::Def || m.iter().all(|m| m.x.sup() <= 1.0)).then(|| {
            // v is 0 with the decorations and branches of `ims`.
            let v = ims.iter().fold(u.clone(), |v, y| &v * y);
            u.map2_continuous(&v, |u, v| part(Complex::new(u, v)))
        })
    }
}

/// The argument φ of an elliptic integral, where |Re(φ)| ≤ π/2.
#[derive(Clone, Copy)]
pub(super) struct Argument {
    pub(super) phi: Complex,
    /// sin(φ) / cosh(Im(φ)).
    pub(super) sin: Complex,
    /// cos(φ) / cosh(Im(φ)).
    pub(super) cos: Complex,
    /// 1 / cosh(Im(φ)).
    pub(super) sech: Interval,
}

impl Argument {
    /// φ = π/2, where `phi` is 0, since only its width is used.
    pub(super) const HALF_PERIOD: Self = Self {
        phi: Complex::ZERO,
        sin: Complex::ONE,
        cos: Complex::ZERO,
        sech: I_ONE,
    };

    pub(super) fn new(phi: Complex) -> Self {
        let (sin, cos) = (sin(phi.re), cos(phi.re).max(I_ZERO));
        let tanh = tanh(phi.im);
        Self {
            phi,
            sin: Complex::new(sin, cos * tanh),
            cos: Complex::new(cos, -sin * tanh),
            sech: cosh(phi.im).recip(),
        }
    }

    /// Returns the positions of 1 - `z` sin²φ at the points of the box.
    ///
    /// If 1 - `z` sin²φ can be on the branch cut, none of Re(φ), Im(φ), and Im(`z`) may contain 0
    /// in its interior. If one of them has 0 as an endpoint, the position is that of the limit
    /// there.
    pub(super) fn positions(&self, z: Complex) -> SmallVec<[Position; 3]> {
        let w = self.radicand(z);
        if w.re.inf() > 0.0 {
            return smallvec![Position::Away];
        }
        // An interval of the same sign as Im(1 - z sin²φ) for |Re(φ)| < π/2. If |Re(φ)| = π/2 and
        // z is real, the adjacent strip gives the value on the branch cut.
        let sign = if z.im == I_ZERO {
            -z.re * self.sin.re * self.phi.im
        } else {
            w.im
        };
        let [below, above] = [Side::Below, Side::Above].map(Position::OnSide);
        match (sign.inf() < 0.0, sign.sup() > 0.0) {
            (true, false) => smallvec![below],
            (false, true) => smallvec![above],
            (false, false) => smallvec![Position::On],
            (true, true) => smallvec![below, above, Position::On],
        }
    }

    /// Returns (1 - m sin²φ) / cosh²(Im(φ)).
    pub(super) fn radicand(&self, m: Complex) -> Complex {
        let sin2 = self.sin.sqr();
        let z = Complex::new(self.sech.sqr(), I_ZERO) - m * sin2;
        // The second form is usually tighter if m is near 1 and Im(φ) is wide.
        z.intersection(self.cos.sqr() + (Complex::ONE - m) * sin2)
    }
}

/// The kind of an elliptic integral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kind {
    /// F(φ | m) and K(m).
    First,
    /// E(φ | m) and E(m).
    Second,
}

/// An enclosure of the values of an elliptic integral on a part of a box.
pub(super) struct Piece {
    /// The position of the part relative to the branch cut in n. It is [`Position::Away`]
    /// for the integrals of the first and second kinds.
    pub(super) n: Position,
    /// The side of the branch cut in m on which the part is, or [`None`] for [`Position::Away`].
    pub(super) m: Option<Side>,
    pub(super) value: Complex,
}

/// The position of w = 1 - z sin²φ or w = 1 - z, where z is n or m, relative to the branch cut
/// (-∞, 0] of √w.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Position {
    /// Re(w) > 0 or w = 0, where √w is continuous even if Im(w) changes its sign.
    Away,
    /// w ∈ (-∞, 0).
    On,
    /// Im(w) < 0 for [`Side::Below`], or Im(w) > 0 for [`Side::Above`],
    /// where Re(w) can be negative.
    OnSide(Side),
}

impl Position {
    /// Returns the side of the branch cut in m from which the value at the position is taken.
    pub(super) fn m_side(self) -> Option<Side> {
        match self {
            Self::Away => None,
            Self::On => Some(Side::Above),
            Self::OnSide(side) => Some(side),
        }
    }
}

/// The side of the branch cut (-∞, 0] of √z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Side {
    /// Im(z) < 0.
    Below,
    /// Im(z) ≥ 0.
    Above,
}

/// [-π/2, π/2], rounded outward.
const HALF_PERIODS: Interval = const_interval!(-1.5707963267948968, 1.5707963267948968);

/// The maximum number of bisections performed by [`refined`].
const MAX_BISECTIONS: usize = 64;

/// Returns an enclosure of f(m), where f is K or E. For real m > 1, the limit from Im(1 - m) > 0
/// is taken. `m` must not contain points on both sides of the branch cut.
pub(super) fn complete(kind: Kind, m: Complex) -> Complex {
    type Key = (Kind, Complex);
    thread_local! {
        static CACHE: Cache<Key, Complex> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (kind, m), || complete_impl(kind, m))
}

fn complete_impl(kind: Kind, m: Complex) -> Complex {
    if m != m.mid() {
        // f(m) = f(π/2 | m), which takes several times less time than the evaluation with Arb.
        let side = position_of_complement(m).m_side();
        let w = incomplete_on_side(kind, &Argument::HALF_PERIOD, m, side);
        if w.re != Interval::ENTIRE {
            return w;
        }
    }
    let f = match kind {
        Kind::First => BinaryComplexOp::EllipticK,
        Kind::Second => BinaryComplexOp::EllipticE,
    };
    let eval = |b: Interval| {
        let (u, v) = complex_elliptic_upper_half(f, m.re, b.intersection(POSITIVE));
        Complex::new(u, v)
    };
    let mut w = Complex::EMPTY;
    if m.im.sup() > 0.0 {
        w = eval(m.im);
    }
    if m.im.inf() < 0.0 || m.im == I_ZERO {
        w = w.convex_hull(eval(-m.im).conj());
    }
    w
}

/// Returns the endpoint y₀ of `y` nearer to 0, and [-s, s] for a number s such that
/// |∂F/∂φ| ≤ s where |Im(φ)| ≥ |y₀|, and its integral over y ∈ [y₀, ±∞) is also at most s.
/// Returns [`None`] if `y` is at most 1 wide or contains 0, or |m| sinh²(y₀) can be less than 2.
fn flat_end(y: Interval, m: Complex) -> Option<(Interval, Interval)> {
    if y.wid() <= 1.0 || y.contains(0.0) {
        return None;
    }
    let y0 = point(if y.inf() > 0.0 { y.inf() } else { y.sup() });
    let m_sinh2 = m.abs() * sinh(y0).sqr();
    // If |m| sinh²(y₀) ≥ 2 and |y| ≥ |y₀|, then |∂F/∂φ| = |1 - m sin²(x + i y)|^(-1/2)
    // ≤ (|m| sinh²(y) - 1)^(-1/2) ≤ √(2/|m|) / sinh|y|, whose integral is
    // √(2/|m|) ln(coth|y₀/2|) ≤ √(2/|m|) / sinh|y₀|.
    (m_sinh2.inf() >= 2.0).then(|| {
        let s = (I_TWO / m_sinh2).sqrt();
        (y0, s.convex_hull(-s))
    })
}

/// Returns enclosures of f(φ | m), where f is F or E, and the decoration in the form of [`merge`].
///
/// f has a branch cut where 1 - m sin²φ ∈ (-∞, 0], and another where 1 - m ∈ (-∞, 0]
/// for |Re(φ)| > π/2. Branches 0 and 1 are for the sides [`Side::Below`] and [`Side::Above`]
/// of the latter if both sides of it are contained, and of the former otherwise.
fn incomplete(kind: Kind, phi: Complex, m: Complex) -> ([Complex; 3], Decoration) {
    type Key = (Kind, Complex, Complex);
    thread_local! {
        static CACHE: Cache<Key, ([Complex; 3], Decoration)> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (kind, phi, m), || incomplete_impl(kind, phi, m))
}

fn incomplete_impl(kind: Kind, phi: Complex, m: Complex) -> ([Complex; 3], Decoration) {
    let pieces = pieces(
        Complex::ZERO,
        phi,
        m,
        // K(1) is undefined.
        |_, m| (kind != Kind::First || m != Complex::ONE).then(|| complete(kind, m)),
        |_, phi, m| match kind {
            Kind::First => flat_end(phi.im, m),
            Kind::Second => None,
        },
        |_, arg, m| {
            arg.positions(m)
                .into_iter()
                .map(Position::m_side)
                .dedup()
                .map(|side| Piece {
                    n: Position::Away,
                    m: side,
                    value: incomplete_on_side(kind, arg, m, side),
                })
                .collect()
        },
    );
    let uses_complete = strips(phi).0.iter().any(|(k, _)| *k != I_ZERO);
    let is_undefined = kind == Kind::First && uses_complete && m.contains(1.0);
    merge(pieces, is_undefined)
}

/// Returns an enclosure of f(φ | m), where f is F or E, and |Re(φ)| ≤ π/2.
///
/// If `side` is given, only the points where 1 - m sin²φ is on that side of the branch cut
/// are considered. Otherwise, there must be no point on the branch cut.
fn incomplete_on_side(kind: Kind, arg: &Argument, m: Complex, side: Option<Side>) -> Complex {
    // Whether f can be continued analytically from `side` to the entire box.
    let extended = arg.radicand(m).re.sup() < 0.0;
    // Returns enclosures of Δ = √(1 - m sin²φ), f(φ | m), and ∂f/∂m.
    let eval = |arg: &Argument, m: Complex| {
        let d = root(arg.radicand(m), side, extended);
        let [w, dw] = legendre(kind, arg, d, m);
        [d, w, dw]
    };
    let [d, w, dw_dm] = eval(arg, m);
    let Some(d_recip) = d.recip() else {
        return w;
    };

    // The rest assumes that f is analytic on the box. It is, since if there were points
    // on both sides of the branch cut while `extended` is `false`, the enclosure of 1 - m sin²φ,
    // and thus that of Δ, would contain 0.
    let Complex { re: x, im: y } = arg.phi;
    if let Some((y0, slope)) = flat_end(y, m) {
        // Let P be the path from φ₀ = x₀ + i y₀ to x + i y₀ to x + i y,
        // where |m sin²φ| ≥ |m| sinh²(y₀) ≥ 2.
        let x0 = point(x.mid());
        let arg0 = Argument::new(Complex::new(x0, y0));
        let [d0, w0, _] = eval(&arg0, m);
        let dw = match kind {
            Kind::First => Some(Complex::ZERO),
            Kind::Second => {
                // Let c be the root of -m such that Re(Δ / (c sin(φ))) > 0 at φ₀. The inequality
                // holds on P, since (Δ / (c sin(φ)))² = 1 - 1 / (m sin²φ). Therefore,
                // |∂E/∂φ - c sin(φ)| = |Δ - c sin(φ)| = 1 / |Δ + c sin(φ)| ≤ 1 / |Δ| = |∂F/∂φ|.
                // `dw` is the integral of c sin(φ) along P.
                [m.sqrt().map(|c| Complex::I * c), (-m).sqrt()]
                    .into_iter()
                    .flatten()
                    .flat_map(|c| [c, -c])
                    .find(|&c| (d0 * (c * arg0.sin).conj()).re.inf() > 0.0)
                    .map(|c| c * (arg0.cos * arg0.sech.recip() - arg.cos * arg.sech.recip()))
            }
        };
        if let Some(dw) = dw {
            // `r` contains the real and imaginary parts of the integral along P
            // of ∂F/∂φ for F, or ∂E/∂φ - c sin(φ) for E.
            let r = slope * (I_ONE + (x - x0).abs());
            return w.intersection(w0 + dw + Complex::new(r, r));
        }
    }

    let (phi0, m0) = (arg.phi.mid(), m.mid());
    let (dphi, dm) = (arg.phi - phi0, m - m0);
    if dphi == Complex::ZERO && dm == Complex::ZERO {
        return w;
    }
    // The mean value form for the path from (φ₀, m₀) to (φ₀, m) to (φ, m) needs ∂f/∂m only at φ₀.
    // Its enclosure over the box can be unbounded.
    let (arg0, [d0, mut w0, dw_dm]) = if dphi == Complex::ZERO {
        (*arg, [d, w, dw_dm])
    } else {
        let arg0 = Argument::new(phi0);
        (arg0, eval(&arg0, m))
    };
    if dm != Complex::ZERO {
        w0 = w0.intersection(eval(&arg0, m0)[1] + dw_dm * dm);
    }
    // ∂F/∂φ = 1/Δ, ∂²F/∂φ² = m sin(φ) cos(φ) / Δ³, ∂E/∂φ = Δ, and
    // ∂²E/∂φ² = -m sin(φ) cos(φ) / Δ.
    let msc = m * arg.sin * arg.cos;
    let (dw, d2w) = match kind {
        Kind::First => (
            d0.recip().unwrap_or(Complex::ENTIRE) * arg0.sech,
            msc * d_recip * d_recip.sqr() * arg.sech,
        ),
        Kind::Second => (d0 * arg0.sech.recip(), -msc * d_recip * arg.sech.recip()),
    };
    w.intersection(w0 + dw * dphi + d2w * dphi.sqr() * I_ONE_HALF)
}

/// Returns enclosures of f and ∂f/∂m, where f is F(φ | m) or E(φ | m) for |Re(φ)| ≤ π/2,
/// given √(1 - m sin²φ) / cosh(Im(φ)), which determines the branch of f.
fn legendre(kind: Kind, arg: &Argument, d: Complex, m: Complex) -> [Complex; 2] {
    let (s, c, t) = (arg.sin, arg.cos, Complex::new(arg.sech, I_ZERO));
    let s2 = s.sqr();
    let sixth = s2 * s * (I_ONE / point(6.0));
    match kind {
        Kind::First => {
            // DLMF 19.25.5, 19.25.6
            let [rf, rd] = carlson_fd(c, t, d, (Complex::ONE - m) * s2, -m * s2);
            [s * rf, sixth * rd]
        }
        Kind::Second => {
            // DLMF 19.25.9, 19.25.12
            let [rf, rd] = carlson_fd(c, d, t, s2, m * s2);
            let df = -sixth * rd;
            [s * rf + m * df * I_TWO, df]
        }
    }
}

/// Returns enclosures of a function on branches 0 and 1 and on the branch cut in n, any of which
/// can be empty, and the decoration, given those on the parts of a box, and whether the function
/// is undefined at a point of the box.
///
/// Branches 0 and 1 are for the sides [`Side::Below`] and [`Side::Above`] of the branch cut in m
/// if there are pieces on both sides of it, and of that in n otherwise. In the former case,
/// the enclosure on the branch cut in n is only for the side [`Side::Above`] of that in m,
/// since it is considered to be on branch 1.
pub(super) fn merge(pieces: Vec<Piece>, is_undefined: bool) -> ([Complex; 3], Decoration) {
    use {Position::*, Side::*};

    let any = |f: &dyn Fn(&Piece) -> bool| pieces.iter().any(f);
    let hull = |f: &dyn Fn(&Piece) -> bool| {
        pieces
            .iter()
            .filter(|piece| f(piece))
            .fold(Complex::EMPTY, |w, piece| w.convex_hull(piece.value))
    };
    let m_is_crossed = any(&|piece| piece.m == Some(Below)) && any(&|piece| piece.m == Some(Above));
    let n_positions = [OnSide(Below), OnSide(Above), On]
        .iter()
        .filter(|position| any(&|piece| piece.n == **position))
        .count();
    let (ws, dec) = if m_is_crossed {
        let ws = [
            hull(&|piece| piece.m != Some(Above)),
            hull(&|piece| piece.m == Some(Above) && piece.n != On),
            hull(&|piece| piece.m == Some(Above) && piece.n == On),
        ];
        (ws, Decoration::Def)
    } else if n_positions > 1 {
        let ws = [
            hull(&|piece| matches!(piece.n, Away | OnSide(Below))),
            hull(&|piece| piece.n == OnSide(Above)),
            hull(&|piece| piece.n == On),
        ];
        (ws, Decoration::Def)
    } else {
        let ws = [hull(&|_| true), Complex::EMPTY, Complex::EMPTY];
        (ws, Decoration::Com)
    };
    (ws, if is_undefined { Decoration::Trv } else { dec })
}

/// Returns enclosures of f(n, φ, m) on each side of its branch cuts, where f is Π(n; φ | m),
/// or F(φ | m) or E(φ | m) with `n` = 0.
///
/// `complete` must return an enclosure of f(n, π/2, m), or [`None`] if it is undefined,
/// and `in_strip` those of f(n, φ, m) on each side of the branch cuts for |Re(φ)| ≤ π/2.
/// The arguments of `in_strip` do not contain 0 in the interior of Im(n), Im(m), Re(φ), or Im(φ).
/// For `flat_end`, see [`refined`].
pub(super) fn pieces(
    n: Complex,
    phi: Complex,
    m: Complex,
    complete: impl Fn(Complex, Complex) -> Option<Complex>,
    flat_end: impl Fn(Complex, Complex, Complex) -> Option<(Interval, Interval)>,
    in_strip: impl Fn(Complex, &Argument, Complex) -> SmallVec<[Piece; 2]>,
) -> Vec<Piece> {
    // f(n, φ, m) = f(n, φ - k π, m) + 2 k f(n, π/2, m) for k ∈ ℤ.
    let (strips, contains_period) = strips(phi);
    let uses_complete = strips.iter().any(|(k, _)| *k != I_ZERO);
    // Whether the branch cuts of f(n, π/2, m) separate values in the box. The values on the branch
    // cut in n differ from those on its sides, while those on the branch cut in m belong
    // to the side with Im(1 - m) > 0.
    let intersects_cut = |z: Complex| uses_complete && z.re.sup() >= 1.0 && z.im.contains(0.0);
    let n_is_crossed = intersects_cut(n) && n.im != I_ZERO;
    let m_is_crossed = intersects_cut(m) && m.im.sup() > 0.0;

    let mut pieces = vec![];
    for ((k, phi), nu, mu) in iproduct!(strips, split_at_0(n.im), split_at_0(m.im)) {
        let (n, m) = (Complex::new(n.re, nu), Complex::new(m.re, mu));
        let period = (k != I_ZERO).then(|| complete(n, m)).flatten();
        let (k, period) = match period {
            Some(w) => (k, w * I_TWO),
            None => (k.intersection(I_ZERO), Complex::ZERO),
        };
        if k.is_empty() {
            continue;
        }
        let parts = if contains_period {
            refined(phi.im, flat_end(n, phi, m), period.abs().inf(), |phi| {
                in_strip(n, &Argument::new(phi), m)
            })
        } else {
            iproduct!(split_at_0(phi.re), split_at_0(phi.im))
                .flat_map(|(x, y)| in_strip(n, &Argument::new(Complex::new(x, y)), m))
                .collect()
        };
        pieces.extend(parts.into_iter().map(|mut piece| {
            // The branch cuts of f(n, π/2, m) take precedence over the others.
            if n_is_crossed {
                piece.n = position_of_complement(n);
            }
            if m_is_crossed {
                // The position for m = 1 is [`Position::Away`].
                piece.m = position_of_complement(m).m_side().or(Some(Side::Above));
            }
            piece.value = piece.value + period * k;
            piece
        }));
    }
    pieces
}

/// Returns the position of 1 - `z` relative to the branch cut (-∞, 0] of √w, where 1 - `z` is
/// on one side of it.
pub(super) fn position_of_complement(z: Complex) -> Position {
    let b = z.re.sup();
    if b < 1.0 || z.im == I_ZERO && b == 1.0 {
        Position::Away
    } else if z.im == I_ZERO {
        Position::On
    } else if z.im.sup() > 0.0 {
        Position::OnSide(Side::Below)
    } else {
        Position::OnSide(Side::Above)
    }
}

/// Returns enclosures of a function f of φ for |Re(φ)| ≤ π/2 and Im(φ) ∈ `y` on each side
/// of its branch cuts, bisecting the domain until they are not wider than `max_width`,
/// but at most [`MAX_BISECTIONS`] times.
///
/// `eval` must return those over a part of the domain. If `flat_end` is y₀ and [-s, s], |∂f/∂φ|
/// where |Im(φ)| ≥ |y₀|, and its integral over Im(φ) ∈ [y₀, ±∞) must be at most s.
fn refined(
    y: Interval,
    flat_end: Option<(Interval, Interval)>,
    max_width: f64,
    eval: impl Fn(Complex) -> SmallVec<[Piece; 2]>,
) -> Vec<Piece> {
    let (y, r) = match flat_end {
        // f can be continued analytically along the path from x + i y to x + i y₀, and then
        // to a point x' + i y₀ on the same side of the branch cuts as x + i y. `r` contains
        // the real and imaginary parts of the integral of ∂f/∂φ along it.
        Some((y0, slope)) => (y0, slope * (I_ONE + Interval::PI)),
        None => (y, I_ZERO),
    };
    let eval = |phi: Complex| {
        let pieces = eval(phi);
        let width = pieces
            .iter()
            .map(|piece| piece.value.wid())
            .fold(0.0, f64::max);
        (phi, width, pieces)
    };
    let mut parts = iproduct!(split_at_0(HALF_PERIODS), split_at_0(y))
        .map(|(x, y)| eval(Complex::new(x, y)))
        .collect_vec();
    for _ in 0..MAX_BISECTIONS {
        let i = parts
            .iter()
            .position_max_by(|(_, w1, _), (_, w2, _)| w1.total_cmp(w2))
            .unwrap();
        if parts[i].1 <= max_width {
            break;
        }
        let (phi, ..) = parts.swap_remove(i);
        parts.extend(phi.bisect().map(eval));
    }
    parts
        .into_iter()
        .flat_map(|(.., pieces)| pieces)
        .map(|piece| Piece {
            value: piece.value + Complex::new(r, r),
            ..piece
        })
        .collect()
}

/// Returns an enclosure of √z.
///
/// If `side` is given, only the points z on that side of the branch cut are considered.
/// However, if `extended` is `true`, Re(z) must be negative, and √z is continued analytically
/// from that side to the other side.
pub(super) fn root(z: Complex, side: Option<Side>, extended: bool) -> Complex {
    let Some(side) = side else {
        return z.sqrt().unwrap_or(Complex::ENTIRE);
    };
    let sign = match side {
        Side::Below => -I_ONE,
        Side::Above => I_ONE,
    };
    if extended {
        return (-z)
            .sqrt()
            .map_or(Complex::ENTIRE, |w| Complex::I * w * sign);
    }
    let y = (z.im * sign).max(I_ZERO);
    Complex::new(re_sqrt(z.re, y), re_sqrt(-z.re, y) * sign)
}

/// Splits `x` into the negative part, 0, and the positive part if it contains 0.
pub(super) fn split_at_0(x: Interval) -> SmallVec<[Interval; 3]> {
    if !x.contains(0.0) {
        return smallvec![x];
    }
    [NEGATIVE, I_ZERO, POSITIVE]
        .into_iter()
        .map(|y| x.intersection(y))
        .dedup()
        .collect()
}

/// Returns the pairs of k and φ - k π such that |Re(φ) - k π| ≤ π/2 for k ∈ ℤ, and `true`
/// if `phi` contains a period in Re(φ), in which case there is one pair for all k.
pub(super) fn strips(phi: Complex) -> (SmallVec<[(Interval, Complex); 2]>, bool) {
    let x_over_pi = phi.re / Interval::PI;
    let (k1, k2) = (x_over_pi.inf().round(), x_over_pi.sup().round());
    if k2 - k1 > 1.0 {
        let k = interval!(k1, k2).unwrap();
        return (smallvec![(k, Complex::new(HALF_PERIODS, phi.im))], true);
    }
    let strip = |k: f64| {
        let k = point(k);
        let x = (phi.re - k * Interval::PI).intersection(HALF_PERIODS);
        (k, Complex::new(x, phi.im))
    };
    let strips = [k1, k2]
        .into_iter()
        .dedup()
        .map(strip)
        // A strip can be empty, since `x_over_pi` is rounded outward.
        .filter(|(_, phi)| !phi.is_empty())
        .collect();
    (strips, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interval_set_ops::complex::tests::rect;

    const INF: f64 = f64::INFINITY;

    /// Returns the real part, the imaginary part, and the absolute value of f(φ | m),
    /// where f is F or E.
    fn eval(kind: Kind, phi: Complex, m: Complex, site: Option<Site>) -> [TupperIntervalSet; 3] {
        let [x, y, a, b] =
            [phi.re, phi.im, m.re, m.im].map(|x| TupperIntervalSet::from(DecInterval::new(x)));
        match kind {
            Kind::First => [
                x.re_elliptic_f_inc(&y, &a, &b, site),
                x.im_elliptic_f_inc(&y, &a, &b, site),
                x.abs_elliptic_f_inc(&y, &a, &b, site),
            ],
            Kind::Second => [
                x.re_elliptic_e_inc(&y, &a, &b, site),
                x.im_elliptic_e_inc(&y, &a, &b, site),
                x.abs_elliptic_e_inc(&y, &a, &b, site),
            ],
        }
    }

    /// Evaluates in the same way as [`eval`] where f(φ | m) is continuous.
    fn eval_continuous(kind: Kind, phi: Complex, m: Complex) -> Complex {
        let [u, v, r] = eval(kind, phi, m, None).map(|w| {
            let w = w.into_iter().exactly_one().unwrap();
            assert!(w.d >= Decoration::Dac, "{kind:?} {phi:?} {m:?}");
            w.x
        });
        let w = Complex::new(u, v);
        assert_eq!(r, w.abs());
        w
    }

    #[test]
    fn elliptic_inc_axes() {
        let zero = &TupperIntervalSet::from(DI_ZERO);
        let is_zero = |w: TupperIntervalSet| !w.is_empty() && w.iter().all(|w| w.x == I_ZERO);
        for (x, m) in [
            (const_dec_interval!(1.0, 2.0), 0.5),
            (const_dec_interval!(1.0, 2.0), -3.0),
            (const_dec_interval!(0.25, 0.5), 3.0),
        ] {
            // F(φ | m) and E(φ | m) agree with the real functions on the real axis,
            // and are imaginary on the imaginary axis near φ = 0.
            let x = TupperIntervalSet::from(x);
            let y = TupperIntervalSet::from(const_dec_interval!(0.25, 0.5));
            let m = &TupperIntervalSet::from(DecInterval::new(point(m)));
            let re = x.re_elliptic_f_inc(zero, m, zero, None);
            assert_eq!(re, x.elliptic_f_inc(m));
            let re = x.re_elliptic_e_inc(zero, m, zero, None);
            assert_eq!(re, x.elliptic_e_inc(m));
            assert!(is_zero(x.im_elliptic_f_inc(zero, m, zero, None)));
            assert!(is_zero(x.im_elliptic_e_inc(zero, m, zero, None)));
            assert!(is_zero(zero.re_elliptic_f_inc(&y, m, zero, None)));
            assert!(is_zero(zero.re_elliptic_e_inc(&y, m, zero, None)));
        }
    }

    #[test]
    fn elliptic_inc_bounds() {
        // The bounds are compared with the ranges of samples on the edges of the rectangles.
        let samples = |[x, y]: [f64; 2], [rx, ry]: [f64; 2]| {
            (-4..=4)
                .map(|k| k as f64 / 4.0)
                .flat_map(|t| [[t, -1.0], [t, 1.0], [-1.0, t], [1.0, t]])
                .map(|[s, t]| rect([x + rx * s, y + ry * t], [0.0; 2]))
                .unique_by(|z| [z.re, z.im].map(|x| x.mid().to_bits()))
                .collect_vec()
        };
        let small = [0.05; 2];
        for (kind, (phi, rphi, m, rm)) in
            [Kind::First, Kind::Second].into_iter().cartesian_product([
                ([0.5, 0.75], small, [0.25, 0.5], [0.0; 2]),
                ([0.5, 0.75], [0.0; 2], [0.25, 0.5], small),
                ([0.5, 0.75], small, [0.25, 0.5], small),
                // 1 - m sin²φ is on the other side of the branch cut from φ = 0.
                ([-1.25, 2.0], small, [0.5, 0.5], [0.0; 2]),
                ([4.0, 1.0], small, [-3.0, 1.0], [0.0; 2]),
                ([4.0, 1.0], [0.0; 2], [2.0, 1.0], small),
                ([10.0, 0.0], [0.1, 0.0], [0.5, 1.0], [0.0; 2]),
            ])
        {
            let mut range = Complex::EMPTY;
            for (phi, m) in samples(phi, rphi)
                .into_iter()
                .cartesian_product(samples(m, rm))
            {
                range = range.convex_hull(eval_continuous(kind, phi, m).mid());
            }
            let w = eval_continuous(kind, rect(phi, rphi), rect(m, rm));
            for (w, range) in [(w.re, range.re), (w.im, range.im)] {
                assert!(range.subset(w), "{kind:?} {phi:?} {m:?}: {w:?}, {range:?}");
                assert!(
                    w.wid() < 2.0 * range.wid(),
                    "{kind:?} {phi:?} {m:?}: {w:?}, {range:?}"
                );
            }
        }

        // For 0 < m < 1, the branch cut is at Re(φ) = π/2, and the bounds on one side of it
        // do not depend on whether the points on the other side are included.
        let width = |x: Interval| {
            let phi = Complex::new(x, const_interval!(0.5, 0.52));
            let m = Complex::new(point(0.8), I_ZERO);
            let [u, _, _] = eval(Kind::First, phi, m, Some(Site::new(0)));
            u.iter().next().unwrap().x.wid()
        };
        let one_side = width(const_interval!(1.5, 1.57));
        assert!(width(const_interval!(1.5, 1.6)) < 1.1 * one_side);

        // For wide φ, the bounds for an inexact constant m are as tight as for an exact one.
        for kind in [Kind::First, Kind::Second] {
            let [exact, inexact] =
                [point(-2.1), const_interval!(-2.1, -2.0999999999999996)].map(|a| {
                    let phi = Complex::new(const_interval!(0.0, 0.75), point(0.5));
                    eval_continuous(kind, phi, Complex::new(a, I_ZERO)).wid()
                });
            assert!(inexact < 1.1 * exact, "{kind:?}: {inexact:?}, {exact:?}");
        }

        // f(φ | m) = f(φ - π | m) + 2 f(m), and the bounds for 2 f(m) are finite for wide m ⊆ ℝ.
        for kind in [Kind::First, Kind::Second] {
            let m = Complex::new(const_interval!(-3.0, -0.125), I_ZERO);
            let w = eval_continuous(kind, rect([3.25, 0.25], [0.0; 2]), m);
            assert!(w.wid() < 4.0, "{kind:?}: {w:?}");
        }
    }

    #[test]
    fn elliptic_inc_branches() {
        use Decoration::*;

        let around = |x: f64| interval!(x - 0.001, x + 0.001).unwrap();
        let test = |kind: Kind, phi: Complex, m: Complex, expected: &[f64], dec: Decoration| {
            let site = Site::new(0);
            let [_, w, _] = eval(kind, phi, m, Some(site));
            assert_eq!(w.len(), expected.len(), "{kind:?} {phi:?} {m:?}: {w:?}");
            for (i, (w, &t)) in w.iter().zip(expected).enumerate() {
                assert!(w.x.contains(t) && w.x.wid() < 0.05, "{t}, {}", w.x);
                if expected.len() > 1 {
                    assert_eq!(w.g, BranchMap::new().inserted(site, Branch::new(i as u8)));
                }
            }
            assert_eq!(w.decoration(), dec);
        };

        // Im(1 - m sin²φ) changes its sign at Im(φ) = 0 or Im(m) = 0.
        let real = |x: f64| Complex::new(point(x), I_ZERO);
        let across_axis = |x: f64| Complex::new(point(x), around(0.0));
        for (kind, im) in [
            (Kind::First, -0.9783482668180918),
            (Kind::Second, 0.2894029791098482),
        ] {
            test(kind, across_axis(1.25), real(2.0), &[-im, im], Def);
            test(kind, across_axis(-1.25), real(2.0), &[im, -im], Def);
            test(kind, real(1.25), across_axis(2.0), &[-im, im], Def);
            test(kind, real(1.25), real(2.0), &[im], Com);
            test(kind, across_axis(0.75), real(2.0), &[0.0], Com);
        }
        // 1 - m sin²φ and 1 - m are on the same side for real φ.
        for (kind, im) in [
            (Kind::First, -3.4315004105402496),
            (Kind::Second, 1.3686457511882286),
        ] {
            test(kind, real(4.25), across_axis(2.0), &[-im, im], Def);
        }
        // 1 - m sin²φ is away from its branch cut.
        for (kind, im) in [
            (Kind::First, -2.6220575542921198),
            (Kind::Second, 1.1981402347355922),
        ] {
            test(kind, real(3.25), across_axis(2.0), &[-im, im], Def);
        }
        // E(φ | m) has a branch cut in φ in the box, which touches that of E(m) at m = 1.
        let phi = rect([1.572, 0.5], [0.001; 2]);
        let m = Complex::new(const_interval!(0.999, 1.0), const_interval!(0.0, 0.002));
        let [w, _, _] = eval(Kind::Second, phi, m, Some(Site::new(0)));
        assert_eq!(w.decoration(), Def);
        // The limits of K(m) as m → 1 from the two sides of the branch cut differ.
        let [_, w, _] = eval(Kind::First, real(2.0), across_axis(1.0), Some(Site::new(0)));
        assert_eq!(w.len(), 2);
        // K(1) is undefined.
        let [w, _, _] = eval(
            Kind::First,
            real(2.0),
            Complex::new(around(1.0), I_ZERO),
            None,
        );
        assert_eq!(w.decoration(), Trv);
        test(Kind::First, real(2.0), Complex::ONE, &[], Trv);
        test(Kind::Second, real(2.0), Complex::ONE, &[0.0], Dac);
    }

    #[test]
    fn elliptic_inc_extreme_arguments() {
        let xs = [
            I_ZERO,
            point(5e-324),
            point(-f64::MAX),
            const_interval!(f64::MAX, INF),
            const_interval!(-1.0, INF),
            Interval::ENTIRE,
        ];
        let ms = [
            (I_ZERO, I_ZERO),
            (I_ZERO, point(5e-324)),
            (I_ZERO, point(-f64::MAX)),
            (I_ZERO, const_interval!(f64::MAX, INF)),
            (I_ONE, I_ZERO),
            (I_ONE, point(5e-324)),
            (point(1.0_f64.next_down()), I_ZERO),
            (point(1.0_f64.next_up()), I_ZERO),
            (point(f64::MAX), point(f64::MAX)),
            (point(-f64::MAX), I_ONE),
            (Interval::ENTIRE, I_ZERO),
            (Interval::ENTIRE, Interval::ENTIRE),
        ];
        for ((kind, m), (x, y)) in [Kind::First, Kind::Second]
            .into_iter()
            .cartesian_product(ms)
            .cartesian_product(xs.into_iter().cartesian_product(xs))
        {
            eval(kind, Complex::new(x, y), Complex::new(m.0, m.1), None);
        }

        // F(φ | m) → i K(1 - m) as Im(φ) → +∞ for 0 < m < 1.
        let m = Complex::new(point(0.5), I_ZERO);
        for y in [point(f64::MAX), const_interval!(40.0, INF)] {
            let phi = Complex::new(const_interval!(1.0, 1.25), y);
            let w = eval_continuous(Kind::First, phi, m);
            assert!((w - rect([0.0, 1.8540746773013719], [0.0; 2])).abs().sup() < 1e-13);
        }

        // Re(E(φ | m)) ≥ 9.2638… and Im(E(φ | m)) ≥ 16.4191… on the box.
        let phi = Complex::new(const_interval!(0.5, 0.6), const_interval!(4.0, INF));
        let w = eval_continuous(Kind::Second, phi, m);
        assert!(const_interval!(9.1, 9.2638).contains(w.re.inf()) && w.re.sup() == INF);
        assert!(const_interval!(16.2, 16.4191).contains(w.im.inf()) && w.im.sup() == INF);

        // F(φ | m) = F(φ - k π | m) + 2 k K(m).
        for y in [const_interval!(0.25, 0.75), const_interval!(4.0, INF)] {
            let phi = Complex::new(const_interval!(1e6, INF), y);
            let [u, v, _] = eval(Kind::First, phi, m, None);
            assert!(u.iter().all(|u| u.x.inf() > 1.18e6 && u.x.sup() == INF));
            assert!(v.iter().all(|v| v.x.mag() < 8.0));
        }
    }

    #[test]
    fn elliptic_inc_values() {
        for ((phi, m), f, e) in [
            (
                ([0.5, 0.75], [0.25, 0.5]),
                [0.4583382968011714, 0.7063491972054446],
                [0.54844761734839, 0.7979521360561559],
            ),
            (
                ([0.75, 2.0], [1.25, -0.5]),
                [0.044900717751398006, 1.3139686128441252],
                [3.1933336836633552, 2.299437250050309],
            ),
            (
                ([1.25, -2.0], [1.5, -0.5]),
                [0.30918258078445215, -1.2932394839357053],
                [4.413487523286743, -1.7469087832131913],
            ),
            (
                ([-1.25, 2.0], [0.5, 0.5]),
                [-2.744721199870703, 1.0258702627931466],
                [1.003438009335304, 0.9594014027606476],
            ),
            (
                ([4.0, 1.0], [-3.0, 1.0]),
                [2.8957005002885285, 0.6917454940221396],
                [5.624036053755219, 1.4236942897724827],
            ),
            (
                ([2.0, -1.0], [3.0, 0.25]),
                [1.6460382366630146, 1.2535181139999076],
                [-0.9549807360723338, -2.1591328742716507],
            ),
            // On a branch cut:
            (
                ([1.25, 0.0], [3.0, 0.0]),
                [1.0010773804561062, -0.9384414895560426],
                [0.4752239353510171, 0.5710497715056788],
            ),
            (
                ([2.0, 0.0], [0.5, -1.0]),
                [1.8527616225718215, -0.6393914250353399],
                [1.8455352814005992, 0.6592479452385399],
            ),
            (
                ([0.0, 2.0], [-2.0, 0.0]),
                [0.977616479988782, 1.0010773804561062],
                [-3.2327027790968166, 0.5258534451050891],
            ),
            (
                ([-5.0, 0.5], [1.25, 0.0]),
                [-6.9811079323270615, 7.055505798159775],
                [-2.1814215224882387, -0.6861762227526838],
            ),
            // On both sides of Re(φ) = π/2:
            (
                ([1.5, 1.0], [0.75, 0.0]),
                [0.9238199363816397, 1.6062432353147607],
                [1.4461656898511375, 0.2810153653078333],
            ),
            (
                ([1.625, 1.0], [0.75, 0.0]),
                [3.3872085666822453, 1.6247652128052454],
                [0.9743575923199516, 0.26632385347484067],
            ),
            // The largest number less than 5π/2:
            (
                ([7.853981633974482, 1.0], [0.25, 0.0]),
                [8.428751774062978, 1.2544940201975823],
                [7.337311046697135, 0.802652362068295],
            ),
        ] {
            for (kind, expected) in [(Kind::First, f), (Kind::Second, e)] {
                let w = eval_continuous(kind, rect(phi, [0.0; 2]), rect(m, [0.0; 2]));
                let d = (w - rect(expected, [0.0; 2])).abs();
                assert!(
                    d.sup() < 1e-13 * w.abs().inf(),
                    "{kind:?} {phi:?} {m:?}: {w:?}"
                );
            }
        }
    }
}
