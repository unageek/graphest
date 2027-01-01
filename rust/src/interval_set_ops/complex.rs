//! The real and imaginary parts of complex functions.

use crate::{
    arb_interval_set_ops::{
        asinh, atan2, complex_elliptic_upper_half, complex_erf_fresnel,
        complex_integral_upper_half, complex_sinc, ln,
    },
    ast::{BinaryComplexOp, ComplexPart, QuaternaryComplexOp, SenaryComplexOp, TernaryComplexOp},
    interval_set::{BranchMap, Site, TupperIntervalSet},
    interval_set_ops::{
        hypot, insert_intervals, insert_on_branch, nonempty_pieces, scaled_sum_of_squares,
        sum_of_squares_is_safe, DI_ZERO, I_ONE, I_TWO, I_ZERO, SQR_SAFE_MAX,
    },
};
use inari::{const_interval, interval, DecInterval, Decoration, Interval};
use itertools::iproduct;
use smallvec::{smallvec, SmallVec};

mod airy;
mod arithmetic;
mod bessel;
mod beta_inc;
mod carlson;
mod disk;
mod elliptic;
mod elliptic_pi;
mod exp_integral;
mod expansion;
mod gamma;
mod gamma_inc;
mod jacobi;
mod polygamma;
mod polylog;
mod scaled;
mod taylor_model;
mod zeta;

pub(crate) use zeta::riemann_zeta;

impl TupperIntervalSet {
    /// Evaluates `part` of coth(x + i y), where s = sinh(x) is `self`, p = cos(y), and q = sin(y).
    pub fn coth_part(&self, p: &Self, q: &Self, site: Option<Site>, part: ComplexPart) -> Self {
        // coth(z) = tanh(z - i π/2).
        self.tanh_part(q, &-p, site, part)
    }

    /// Evaluates `part` of csch(x + i y), where s = sinh(x) is `self`, p = cos(y), and q = sin(y).
    pub fn csch_part(&self, p: &Self, q: &Self, site: Option<Site>, part: ComplexPart) -> Self {
        // csch(z) = -i sech(z - i π/2).
        match part {
            ComplexPart::Abs => unreachable!(),
            ComplexPart::Im => -&self.re_sech(q, site),
            ComplexPart::Re => self.im_sech(q, &-p, site),
        }
    }

    /// Evaluates `part` of f(x + i y), where x is `self`.
    /// `part` can be `Abs` only if f is Γ, 1/Γ, or one of the Airy functions and their derivatives.
    pub fn part2(
        &self,
        y: &Self,
        part: ComplexPart,
        f: BinaryComplexOp,
        site: Option<Site>,
    ) -> Self {
        use BinaryComplexOp::*;
        match f {
            AiryAi | AiryAiPrime | AiryBi | AiryBiPrime => self.airy_part(y, f, part),
            Acosh => self.acosh_part(y, site, part),
            Acoth => self.acoth_part(y, site, part),
            Acsch => self.acsch_part(y, site, part),
            Asech => self.asech_part(y, site, part),
            Asinh => self.asinh_part(y, site, part),
            Atanh => self.atanh_part(y, site, part),
            Chi => self.chi_part(y, site, part),
            Ci => self.ci_part(y, site, part),
            Ei => self.ei_part(y, site, part),
            EllipticE => self.elliptic_e_part(y, site, part),
            EllipticK => self.elliptic_k_part(y, site, part),
            Erf => self.erf_part(y, part),
            Erfc => self.erfc_part(y, part),
            FresnelC => self.fresnel_c_part(y, part),
            FresnelS => self.fresnel_s_part(y, part),
            Gamma => self.gamma_part(y, site, part),
            Li => self.li_part(y, site, part),
            LnGamma => self.ln_gamma_part(y, site, part),
            RecipGamma => self.recip_gamma_part(y, part),
            Shi => self.shi_part(y, site, part),
            Sinc => self.sinc_part(y, part),
            Sqrt => self.sqrt_part(y, site, part),
            UndefinedAt0 => self.undefined_at_0_part(y, part),
        }
    }

    /// Evaluates `part` of the value of `f`, whose operands are `self`, `p`, and `q`.
    /// `part` can be `Abs` only if f is coth, tanh, or ψ⁽ⁿ⁾.
    pub fn part3(
        &self,
        p: &Self,
        q: &Self,
        part: ComplexPart,
        f: TernaryComplexOp,
        site: Option<Site>,
    ) -> Self {
        use TernaryComplexOp::*;
        match f {
            Coth => self.coth_part(p, q, site, part),
            Csch => self.csch_part(p, q, site, part),
            LambertW => self.lambert_w_part(p, q, site, part),
            PolyGamma => self.polygamma_part(p, q, site, part),
            Sech => self.sech_part(p, q, site, part),
            Tanh => self.tanh_part(p, q, site, part),
        }
    }

    /// Evaluates `part` of f(x + i y, a + i b), where x is `self`.
    pub fn part4(
        &self,
        y: &Self,
        a: &Self,
        b: &Self,
        part: ComplexPart,
        f: QuaternaryComplexOp,
        site: Option<Site>,
    ) -> Self {
        use QuaternaryComplexOp::*;
        match f {
            BesselI | BesselJ | BesselK | BesselY => self.bessel_part(y, a, b, f, site, part),
            Beta => self.beta_part(y, a, b, site, part),
            EllipticEInc => self.elliptic_e_inc_part(y, a, b, site, part),
            EllipticFInc => self.elliptic_f_inc_part(y, a, b, site, part),
            EllipticPi => self.elliptic_pi_part(y, a, b, site, part),
            ExpIntegralE => self.exp_integral_e_part(y, a, b, site, part),
            GammaInc | GammaIncLower | GammaIncLowerRegularized | GammaIncRegularized => {
                self.gamma_inc_part(y, a, b, f, site, part)
            }
            HurwitzZeta => self.hurwitz_zeta_part(y, a, b, site, part),
            Jacobi(p, q) => self.jacobi_part(y, a, b, [p, q], site, part),
            PolyLog => self.polylog_part(y, a, b, site, part),
        }
    }

    /// Evaluates `part` of f(x + i y, a + i b, c + i d), where `xs` is (x, y, a, b, c, d).
    pub fn part6(
        xs: [&Self; 6],
        part: ComplexPart,
        f: SenaryComplexOp,
        site: Option<Site>,
    ) -> Self {
        use SenaryComplexOp::*;
        let [x, xs @ ..] = xs;
        match f {
            BetaInc | BetaIncRegularized => x.beta_inc_part(xs, f, site, part),
            EllipticPiInc => x.elliptic_pi_inc_part(xs, site, part),
        }
    }

    /// Evaluates f(x, y) = Re(1 / (x + i y)) = x / (x^2 + y^2), where x is `self`.
    ///
    /// Im(1 / (x + i y)) can be obtained as -f(y, x).
    pub fn re_recip(&self, y: &Self, site: Option<Site>) -> Self {
        self.map2(y, site, |x, y| split_at_pole(x, y, re_recip))
    }

    /// Evaluates f(x, y) = | Re(sgn(x + i y)) = x / √(x^2 + y^2)  if x > 0,
    ///                     | 0                                    otherwise,
    /// where x is `self`.
    pub fn re_sign_nonnegative(&self, y: &Self, site: Option<Site>) -> Self {
        self.map2(y, site, re_sign_nonnegative)
    }

    /// Evaluates `part` of sech(x + i y), where s = sinh(x) is `self`, p = cos(y), and q = sin(y).
    pub fn sech_part(&self, p: &Self, q: &Self, site: Option<Site>, part: ComplexPart) -> Self {
        match part {
            ComplexPart::Abs => unreachable!(),
            ComplexPart::Im => self.im_sech(p, q, site),
            ComplexPart::Re => self.re_sech(p, site),
        }
    }

    /// Evaluates `part` of tanh(x + i y), where s = sinh(x) is `self`, p = cos(y), and q = sin(y).
    pub fn tanh_part(&self, p: &Self, q: &Self, site: Option<Site>, part: ComplexPart) -> Self {
        match part {
            ComplexPart::Abs => self.map3(p, q, site, |s, p, q| (abs_tanh(s, p, q), None)),
            ComplexPart::Im => self.im_tanh(p, q, site),
            ComplexPart::Re => self.re_tanh(p, site),
        }
    }

    /// Evaluates `part` of x + i y, which is regarded as undefined at 0, where x is `self`.
    pub fn undefined_at_0_part(&self, y: &Self, part: ComplexPart) -> Self {
        self.map2(y, None, |x, y| {
            let z = match part {
                ComplexPart::Abs => unreachable!(),
                ComplexPart::Im => undefined_at_0(y, x),
                ComplexPart::Re => undefined_at_0(x, y),
            };
            (z, None)
        })
    }

    /// Evaluates `part` of f(x + i y), where x is `self`.
    fn branch_part(
        &self,
        y: &Self,
        f: &PrincipalBranch,
        site: Option<Site>,
        part: ComplexPart,
    ) -> Self {
        let (t, s) = match f.axis {
            Axis::Imaginary => (y, self),
            Axis::Real => (self, y),
        };
        match (part, &f.axis) {
            (ComplexPart::Abs, _) => unreachable!(),
            (ComplexPart::Im, Axis::Imaginary) | (ComplexPart::Re, Axis::Real) => {
                t.map2(s, None, |t, s| (f.even_part(t, s), None))
            }
            (ComplexPart::Im, Axis::Real) | (ComplexPart::Re, Axis::Imaginary) => {
                Self::map_n([t, s], site, |[t, s]| f.odd_part(t, s))
            }
        }
    }

    /// Evaluates Im(sech(x + i y)) = -q s / (p^2 + s^2), where s = sinh(x) is `self`,
    /// p = cos(y) and q = sin(y).
    ///
    /// |q| and |s| / (p^2 + s^2) are both decreasing in |p|, thus the bounds of the product
    /// are tight unless q changes its sign.
    fn im_sech(&self, p: &Self, q: &Self, site: Option<Site>) -> Self {
        &-q * &self.re_recip(p, site)
    }

    /// Evaluates Im(tanh(x + i y)) = p q / (p^2 + s^2), where s = sinh(x) is `self`,
    /// p = cos(y) and q = sin(y).
    fn im_tanh(&self, p: &Self, q: &Self, site: Option<Site>) -> Self {
        self.map3(p, q, site, im_tanh)
    }

    /// Applies `f` to each pair of intervals from `self` and `y` on compatible branches.
    fn map2(
        &self,
        y: &Self,
        site: Option<Site>,
        f: impl Fn(DecInterval, DecInterval) -> (DecInterval, Option<DecInterval>),
    ) -> Self {
        let mut rs = Self::new();
        for x in self {
            for y in y {
                if let Some(g) = x.g.union(y.g) {
                    insert_intervals(&mut rs, f(x.dec_interval(), y.dec_interval()), g, site);
                }
            }
        }
        rs.normalize(false);
        rs
    }

    /// Applies `f` to each pair of intervals from `self` and `y` on compatible branches.
    /// `f` must return an enclosure of a function that is continuous on ℝ^2.
    fn map2_continuous(&self, y: &Self, f: impl Fn(Interval, Interval) -> Interval) -> Self {
        self.map2(y, None, |x, y| {
            let z = f(x.interval().unwrap(), y.interval().unwrap());
            let dec = x.decoration().min(y.decoration());
            (DecInterval::set_dec(z, dec), None)
        })
    }

    /// Applies `f` to each triple of intervals from `self`, `y` and `z` on compatible branches.
    pub(crate) fn map3(
        &self,
        y: &Self,
        z: &Self,
        site: Option<Site>,
        f: impl Fn(DecInterval, DecInterval, DecInterval) -> (DecInterval, Option<DecInterval>),
    ) -> Self {
        let mut rs = Self::new();
        for x in self {
            for y in y {
                if let Some(g) = x.g.union(y.g) {
                    for z in z {
                        if let Some(g) = g.union(z.g) {
                            let r = f(x.dec_interval(), y.dec_interval(), z.dec_interval());
                            insert_intervals(&mut rs, r, g, site);
                        }
                    }
                }
            }
        }
        rs.normalize(false);
        rs
    }

    /// Applies `f` to each tuple of intervals from `xs` on compatible branches. `f` must return
    /// enclosures of a function for branches 0 and 1 and on the branch cut, any of which may be
    /// empty, and the decoration for operands decorated with [`Decoration::Com`].
    /// The branch cut is considered to be on branch 1.
    pub(crate) fn map_n<const N: usize>(
        xs: [&Self; N],
        site: Option<Site>,
        f: impl Fn([Interval; N]) -> ([Interval; 3], Decoration),
    ) -> Self {
        let mut tuples: SmallVec<[_; 2]> =
            smallvec![(BranchMap::new(), [Interval::EMPTY; N], Decoration::Com)];
        for (i, xs) in xs.iter().enumerate() {
            tuples = iproduct!(tuples, *xs)
                .filter_map(|((g, mut tuple, dec), x)| {
                    tuple[i] = x.x;
                    Some((g.union(x.g)?, tuple, dec.min(x.d)))
                })
                .collect();
        }
        let mut rs = Self::new();
        for (g, tuple, d) in tuples {
            let ([r0, r1, r2], dec) = f(tuple);
            let dec = dec.min(d);
            insert_intervals(&mut rs, nonempty_pieces(r0, r1, dec), g, site);
            if !r2.is_empty() {
                insert_on_branch(&mut rs, DecInterval::set_dec(r2, dec), g, site, 1);
            }
        }
        rs.normalize(false);
        rs
    }

    /// Evaluates `part` of a complex function by calling its tighter real version `real_fn`.
    /// Returns [`None`] if any of `imag_args` is not 0.
    ///
    /// `imag_args` must be the imaginary parts of the arguments.
    fn part_from_real_fn(
        real_fn: impl FnOnce() -> Self,
        imag_args: &[&Self],
        part: ComplexPart,
    ) -> Option<Self> {
        if imag_args.iter().any(|y| y.iter().any(|y| y.x != I_ZERO)) {
            return None;
        }
        let u = real_fn();
        // v is 0 with the decorations and branches of u and `imag_args`.
        let v = imag_args.iter().fold(u.clone(), |v, y| &v * y);
        let u = &u + &v;
        Some(match part {
            ComplexPart::Abs => u.abs(),
            ComplexPart::Im => v,
            ComplexPart::Re => u,
        })
    }

    /// Evaluates Re(sech(x + i y)) = p √(1 + s^2) / (p^2 + s^2), where s = sinh(x) is `self`
    /// and p = cos(y).
    fn re_sech(&self, p: &Self, site: Option<Site>) -> Self {
        self.map2(p, site, |s, p| split_at_pole(p, s, re_sech))
    }

    /// Evaluates Re(tanh(x + i y)) = s √(1 + s^2) / (p^2 + s^2), where s = sinh(x) is `self`
    /// and p = cos(y).
    fn re_tanh(&self, p: &Self, site: Option<Site>) -> Self {
        self.map2(p, site, |s, p| split_at_pole(s, p, re_tanh))
    }
}

macro_rules! impl_branch_part {
    ($op:ident, $f:ident) => {
        pub fn $op(&self, y: &Self, site: Option<Site>, part: ComplexPart) -> Self {
            self.branch_part(y, &$f, site, part)
        }
    };
}

impl TupperIntervalSet {
    impl_branch_part!(acosh_part, ACOSH);
    impl_branch_part!(acoth_part, ACOTH);
    impl_branch_part!(acsch_part, ACSCH);
    impl_branch_part!(asech_part, ASECH);
    impl_branch_part!(asinh_part, ASINH);
    impl_branch_part!(atanh_part, ATANH);
    impl_branch_part!(chi_part, CHI);
    impl_branch_part!(ci_part, CI);
    impl_branch_part!(ei_part, EI);
    impl_branch_part!(elliptic_e_part, ELLIPTIC_E);
    impl_branch_part!(elliptic_k_part, ELLIPTIC_K);
    impl_branch_part!(li_part, LI);
    impl_branch_part!(shi_part, SHI);
    impl_branch_part!(sqrt_part, SQRT);
}

macro_rules! impl_continuous_part {
    ($op:ident($x:ident, $y:ident), $result:expr) => {
        pub fn $op(&self, y: &Self, part: ComplexPart) -> Self {
            self.map2_continuous(y, |$x, $y| {
                let (re, im) = $result;
                match part {
                    ComplexPart::Abs => unreachable!(),
                    ComplexPart::Im => im,
                    ComplexPart::Re => re,
                }
            })
        }
    };
}

impl TupperIntervalSet {
    impl_continuous_part!(
        erf_part(x, y),
        complex_erf_fresnel(BinaryComplexOp::Erf, x, y)
    );
    impl_continuous_part!(
        erfc_part(x, y),
        complex_erf_fresnel(BinaryComplexOp::Erfc, x, y)
    );
    impl_continuous_part!(
        fresnel_c_part(x, y),
        complex_erf_fresnel(BinaryComplexOp::FresnelC, x, y)
    );
    impl_continuous_part!(
        fresnel_s_part(x, y),
        complex_erf_fresnel(BinaryComplexOp::FresnelS, x, y)
    );
    impl_continuous_part!(sinc_part(x, y), complex_sinc(x, y));
}

enum Axis {
    Imaginary,
    Real,
}

/// A function f(u, v) for u ≥ 0 and v ≥ 0, which is decreasing in v, increasing in u for u ≤ m(v)
/// and decreasing in u for u ≥ m(v).
struct PeakedFunction<F, M, P> {
    /// Returns an enclosure of f(u, v) for finite u and v.
    value: F,
    /// An enclosure of the limit of f(u, v) as u → +∞ or v → +∞.
    limit: Interval,
    /// The value of m(0) if f(u, v) → +∞ as (u, v) → (m(0), 0).
    pole: Option<f64>,
    /// Returns an enclosure of m(v), or [`Interval::EMPTY`] if f(u, v) is increasing in u.
    argmax: M,
    /// Returns an enclosure of f(m(v), v).
    max: P,
}

impl<F, M, P> PeakedFunction<F, M, P>
where
    F: Fn(Interval, Interval) -> Interval,
    M: Fn(Interval) -> Interval,
    P: Fn(Interval) -> Interval,
{
    /// Returns an enclosure of { f(u, v) | u ∈ `u`, v ∈ `v` },
    /// where `u` and `v` must be nonempty and nonnegative.
    fn range(&self, u: Interval, v: Interval) -> Interval {
        let (a, b, c, d) = (u.inf(), u.sup(), v.inf(), v.sup());
        let value = |u: f64, v: f64| {
            if u == f64::INFINITY || v == f64::INFINITY {
                self.limit
            } else if v == 0.0 && self.pole == Some(u) {
                MAX_TO_INF
            } else {
                (self.value)(interval!(u, u).unwrap(), interval!(v, v).unwrap())
            }
        };
        let argmax = |v: f64| (self.argmax)(interval!(v, v).unwrap());

        let inf = if d == f64::INFINITY {
            self.limit
        } else {
            let m = argmax(d);
            if b <= m.inf() {
                value(a, d)
            } else if a >= m.sup() {
                value(b, d)
            } else {
                value(a, d).convex_hull(value(b, d))
            }
        }
        .inf();
        let m = argmax(c);
        let sup = if b <= m.inf() {
            value(b, c)
        } else if a >= m.sup() {
            value(a, c)
        } else if c == 0.0 && self.pole.is_some() {
            MAX_TO_INF
        } else {
            (self.max)(interval!(c, c).unwrap())
        }
        .sup();
        interval!(inf, sup).unwrap()
    }
}

/// A function f, such as the principal branch of a multivalued function, whose branch cuts,
/// if any, are on `axis`.
///
/// Let t, s ∈ ℝ, and let z = t + i s if `axis` is real and z = s + i t otherwise.
/// The even part of f is Re(f(z)) if `axis` is real and Im(f(z)) otherwise, which is even in s
/// and continuous across the branch cuts. The odd part of f is the other part, which is odd in s
/// unless z is on the branch cuts.
struct PrincipalBranch {
    axis: Axis,
    /// Returns an enclosure of the even part at (t, s), where s ≥ 0.
    even: fn(Interval, Interval) -> Interval,
    /// Returns an enclosure of the limit of the odd part at (t, s') as s' → s⁺, where s ≥ 0.
    odd: fn(Interval, Interval) -> Interval,
    /// The interiors of these ranges of t are the branch cuts, except for the points
    /// in `undefined_at`.
    cuts: &'static [Interval],
    /// For t in this range but not in `zero_on_axis`, f is continuous at s = 0 from s < 0.
    continuous_from_neg: Interval,
    /// For t in this range but not in `zero_on_axis`, f is continuous at s = 0 from s > 0.
    continuous_from_pos: Interval,
    /// For t in this range, the odd part of f is 0 at s = 0, that is, f is the mean of the limits
    /// from both sides on the branch cuts. The union of the three ranges is ℝ.
    zero_on_axis: Interval,
    /// The values of t for which f is undefined at s = 0.
    undefined_at: &'static [f64],
}

impl PrincipalBranch {
    /// Returns an enclosure of the even part over `t` × `s`.
    fn even_part(&self, t: DecInterval, s: DecInterval) -> DecInterval {
        let dec = decoration_except_at(self.undefined_at, t, s);
        let t = t.interval().unwrap();
        let s = s.interval().unwrap().abs();
        if s == I_ZERO && self.is_undefined_on(t) {
            DecInterval::EMPTY
        } else {
            DecInterval::set_dec((self.even)(t, s), dec)
        }
    }

    /// Returns whether f is undefined on `t` × {0}.
    fn is_undefined_on(&self, t: Interval) -> bool {
        t.is_singleton() && self.undefined_at.contains(&t.inf())
    }

    /// Returns enclosures of the odd part over `t` × `s`, the first of which is for branch 0
    /// and the others for branch 1, and its decoration.
    ///
    /// The first two are for s < 0 and for s > 0, each of which includes s = 0 where f is
    /// continuous from that side. The value at s = 0 where f is continuous from neither side is
    /// included in the second one if that is empty without it or contains it, and is the last one
    /// otherwise.
    ///
    /// If `s` = {0}, the first two are for t > p and for t < p instead, where p is a point in `t`
    /// at which the odd part can jump.
    fn odd_part(&self, t: Interval, s: Interval) -> ([Interval; 3], Decoration) {
        let dec = decoration_except_at(self.undefined_at, DecInterval::new(t), DecInterval::new(s));
        let (c, d) = (s.inf(), s.sup());
        let on_axis = c <= 0.0 && d >= 0.0;

        // The ranges can share an endpoint, at which `zero_on_axis` takes precedence.
        let t_zero = t.intersection(self.zero_on_axis);
        let (t_neg, t_pos) = if t_zero == t {
            (Interval::EMPTY, Interval::EMPTY)
        } else {
            (
                t.intersection(self.continuous_from_neg),
                t.intersection(self.continuous_from_pos),
            )
        };

        let on_cut = |t: Interval| {
            on_axis
                && self
                    .cuts
                    .iter()
                    .any(|cut| t.inf() < cut.sup() && t.sup() > cut.inf())
        };
        let [on_neg, on_pos, on_zero] = [t_neg, t_pos, t_zero].map(on_cut);
        let dec = if on_neg && d > 0.0
            || on_pos && c < 0.0
            || on_zero && (c < 0.0 || d > 0.0 || on_neg || on_pos)
        {
            Decoration::Def
        } else if on_neg || on_pos || on_zero {
            Decoration::Dac
        } else {
            Decoration::Com
        }
        .min(dec);

        let odd_on_axis = |t: Interval| {
            if t.is_empty() || self.is_undefined_on(t) {
                Interval::EMPTY
            } else {
                (self.odd)(t, I_ZERO)
            }
        };
        let zero = if on_axis && !t_zero.is_empty() && !self.is_undefined_on(t) {
            I_ZERO
        } else {
            Interval::EMPTY
        };
        if c == 0.0 && d == 0.0 {
            let odd_in = |range: Interval| {
                let z0 = -odd_on_axis(t_neg.intersection(range));
                let z1 = odd_on_axis(t_pos.intersection(range));
                z0.convex_hull(z1)
            };
            let (z0, z1) = if !zero.is_empty() {
                (zero, odd_in(t))
            } else if let Some(&p) = self
                .undefined_at
                .iter()
                .find(|&&p| t.inf() < p && p < t.sup())
            {
                (
                    odd_in(interval!(p, t.sup()).unwrap()),
                    odd_in(interval!(t.inf(), p).unwrap()),
                )
            } else {
                (odd_in(t), Interval::EMPTY)
            };
            return ([z0, z1, Interval::EMPTY], dec);
        }
        let z0 = if c < 0.0 {
            -(self.odd)(t, interval!((-d).max(0.0), -c).unwrap())
        } else if c == 0.0 {
            -odd_on_axis(t_neg)
        } else {
            Interval::EMPTY
        };
        let z1 = if d > 0.0 {
            (self.odd)(t, interval!(c.max(0.0), d).unwrap())
        } else if d == 0.0 {
            odd_on_axis(t_pos)
        } else {
            Interval::EMPTY
        };
        if z1.is_empty() || !zero.disjoint(z1) {
            ([z0, z1.convex_hull(zero), Interval::EMPTY], dec)
        } else {
            ([z0, z1, zero], dec)
        }
    }
}

const ACOSH: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    // Re(cosh⁻¹(z)) = |Im(sin⁻¹(z))|.
    even: im_asin,
    // Im(cosh⁻¹(z)) = π/2 - Re(sin⁻¹(z)) for Im(z) ≥ 0.
    odd: |x, y| -re_asin(x, y, -1),
    cuts: &[const_interval!(f64::NEG_INFINITY, 1.0)],
    continuous_from_neg: Interval::EMPTY,
    continuous_from_pos: Interval::ENTIRE,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[],
};

const ACOTH: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    // Re(coth⁻¹(z)) = Re(tanh⁻¹(z)) for z ≠ 0.
    even: re_atanh,
    odd: |x, y| im_acoth(x, y, 0),
    cuts: &[const_interval!(-1.0, 1.0)],
    continuous_from_neg: NEGATIVE,
    continuous_from_pos: POSITIVE,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[-1.0, 0.0, 1.0],
};

const ACSCH: PrincipalBranch = PrincipalBranch {
    axis: Axis::Imaginary,
    // Im(csch⁻¹(x + i y)) = -Re(csc⁻¹(y + i x)).
    even: |y, x| -re_acsc(y, x, 0),
    // Re(csch⁻¹(x + i y)) = -Im(csc⁻¹(y + i x)) for x > 0.
    odd: |y, x| -im_acsc(y, x),
    cuts: &[const_interval!(-1.0, 1.0)],
    continuous_from_neg: POSITIVE,
    continuous_from_pos: NEGATIVE,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[0.0],
};

const ASECH: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    // Re(sech⁻¹(z)) = |Im(csc⁻¹(z))|.
    even: |x, y| -im_acsc(x, y),
    // Im(sech⁻¹(z)) = Re(csc⁻¹(z)) - π/2 for Im(z) > 0.
    odd: |x, y| re_acsc(x, y, -1),
    cuts: &[NEGATIVE, const_interval!(1.0, f64::INFINITY)],
    continuous_from_neg: Interval::ENTIRE,
    continuous_from_pos: Interval::EMPTY,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[0.0],
};

const ASINH: PrincipalBranch = PrincipalBranch {
    axis: Axis::Imaginary,
    // Im(sinh⁻¹(x + i y)) = Re(sin⁻¹(y + i x)).
    even: |y, x| re_asin(y, x, 0),
    // Re(sinh⁻¹(x + i y)) = Im(sin⁻¹(y + i x)) for x > 0.
    odd: im_asin,
    cuts: &[
        const_interval!(f64::NEG_INFINITY, -1.0),
        const_interval!(1.0, f64::INFINITY),
    ],
    continuous_from_neg: NEGATIVE,
    continuous_from_pos: POSITIVE,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[],
};

const ATANH: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    even: re_atanh,
    // Im(tanh⁻¹(z)) = Im(coth⁻¹(z)) + π/2 for Im(z) > 0.
    odd: |x, y| im_acoth(x, y, 1),
    cuts: ASINH.cuts,
    continuous_from_neg: POSITIVE,
    continuous_from_pos: NEGATIVE,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[-1.0, 1.0],
};

const CHI: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    even: |x, y| complex_integral_upper_half(BinaryComplexOp::Chi, x, y).0,
    odd: |x, y| complex_integral_upper_half(BinaryComplexOp::Chi, x, y).1,
    cuts: &[NEGATIVE],
    continuous_from_neg: Interval::EMPTY,
    continuous_from_pos: Interval::ENTIRE,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[0.0],
};

const CI: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    even: |x, y| complex_integral_upper_half(BinaryComplexOp::Ci, x, y).0,
    odd: |x, y| complex_integral_upper_half(BinaryComplexOp::Ci, x, y).1,
    cuts: &[NEGATIVE],
    continuous_from_neg: Interval::EMPTY,
    continuous_from_pos: Interval::ENTIRE,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[0.0],
};

const EI: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    even: |x, y| complex_integral_upper_half(BinaryComplexOp::Ei, x, y).0,
    odd: |x, y| complex_integral_upper_half(BinaryComplexOp::Ei, x, y).1,
    cuts: &[NEGATIVE],
    continuous_from_neg: Interval::EMPTY,
    continuous_from_pos: Interval::EMPTY,
    zero_on_axis: Interval::ENTIRE,
    undefined_at: &[0.0],
};

const ELLIPTIC_E: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    even: |x, y| complex_elliptic_upper_half(BinaryComplexOp::EllipticE, x, y).0,
    odd: |x, y| complex_elliptic_upper_half(BinaryComplexOp::EllipticE, x, y).1,
    cuts: &[const_interval!(1.0, f64::INFINITY)],
    continuous_from_neg: Interval::ENTIRE,
    continuous_from_pos: Interval::EMPTY,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[],
};

const ELLIPTIC_K: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    even: |x, y| complex_elliptic_upper_half(BinaryComplexOp::EllipticK, x, y).0,
    odd: |x, y| complex_elliptic_upper_half(BinaryComplexOp::EllipticK, x, y).1,
    cuts: &[const_interval!(1.0, f64::INFINITY)],
    continuous_from_neg: Interval::ENTIRE,
    continuous_from_pos: Interval::EMPTY,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[1.0],
};

const I_ONE_HALF: Interval = const_interval!(0.5, 0.5);

const LI: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    even: |x, y| complex_integral_upper_half(BinaryComplexOp::Li, x, y).0,
    odd: |x, y| complex_integral_upper_half(BinaryComplexOp::Li, x, y).1,
    cuts: &[const_interval!(f64::NEG_INFINITY, 1.0)],
    continuous_from_neg: Interval::EMPTY,
    continuous_from_pos: NEGATIVE,
    zero_on_axis: POSITIVE,
    undefined_at: &[1.0],
};

const MAX_TO_INF: Interval = const_interval!(f64::MAX, f64::INFINITY);

const NEGATIVE: Interval = const_interval!(f64::NEG_INFINITY, 0.0);

const POSITIVE: Interval = const_interval!(0.0, f64::INFINITY);

const SHI: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    even: |x, y| complex_integral_upper_half(BinaryComplexOp::Shi, x, y).0,
    odd: |x, y| complex_integral_upper_half(BinaryComplexOp::Shi, x, y).1,
    cuts: &[],
    continuous_from_neg: Interval::EMPTY,
    continuous_from_pos: Interval::ENTIRE,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[],
};

const SQRT: PrincipalBranch = PrincipalBranch {
    axis: Axis::Real,
    even: re_sqrt,
    // Im(√z) = Re(√(-conj(z))) for Im(z) ≥ 0.
    odd: |x, y| re_sqrt(-x, y),
    cuts: &[NEGATIVE],
    continuous_from_neg: Interval::EMPTY,
    continuous_from_pos: Interval::ENTIRE,
    zero_on_axis: Interval::EMPTY,
    undefined_at: &[],
};

/// Returns an enclosure of √((q^2 + s^2) / (p^2 + s^2)), where p^2 + q^2 = 1.
fn abs_tanh(s: DecInterval, p: DecInterval, q: DecInterval) -> DecInterval {
    let dec = decoration_except_at(&[0.0], s, p).min(q.decoration());
    let [s, p, q] = [s, p, q].map(|x| x.interval().unwrap());
    // The value is equal to √(2 / (1 + r) - 1), where r = (p^2 - q^2) / (1 + 2 s^2).
    // The bounds of this form are tight except near the zeros and the poles, where r is close
    // to 1 and -1, respectively, and the terms cancel. The other form avoids the cancellation.
    let r = (p.sqr() - q.sqr()) / (I_ONE + I_TWO * s.sqr());
    let z = (I_TWO / (I_ONE + r) - I_ONE).sqrt();
    DecInterval::set_dec(z.intersection(hypot(q, s) / hypot(p, s)), dec)
}

/// Returns an enclosure of atan2(`y`, `x`) + `k` π/2, where `k` is -1, 0 or 1.
///
/// `x` and `y` must be nonnegative.
fn angle(y: Interval, x: Interval, k: i32) -> Interval {
    match k {
        -1 => -atan2(x, y),
        0 => atan2(y, x),
        1 => atan2(x, -y),
        _ => panic!(),
    }
}

/// Returns the decoration of f(`x` + i `y`), where f is a function that is continuous
/// except at the real numbers `points`, where it is undefined.
fn decoration_except_at(points: &[f64], x: DecInterval, y: DecInterval) -> Decoration {
    if y.contains(0.0) && points.iter().any(|&p| x.contains(p)) {
        Decoration::Trv
    } else {
        x.decoration().min(y.decoration())
    }
}

/// Returns enclosures of f(`x`) + `k` π/2 for x < 0 and for x > 0, where f(-x) = -f(x).
/// If `x` = {0}, one of the results is an enclosure of `k` π/2.
///
/// `f(x, k)` must return an enclosure of f(x) + k π/2 for a nonempty interval x
/// of nonnegative numbers.
fn extend(x: Interval, k: i32, f: impl Fn(Interval, i32) -> Interval) -> [Interval; 2] {
    let (a, b) = (x.inf(), x.sup());
    if x == I_ZERO {
        return [half_pi_times(k), Interval::EMPTY];
    }
    let y0 = if a < 0.0 {
        // f(-x) + k π/2 = -(f(x) - k π/2).
        -f(interval!((-b).max(0.0), -a).unwrap(), -k)
    } else {
        Interval::EMPTY
    };
    let y1 = if b > 0.0 {
        f(interval!(a.max(0.0), b).unwrap(), k)
    } else {
        Interval::EMPTY
    };
    [y0, y1]
}

/// Returns an enclosure of `k` π/2, where `k` is -1, 0, 1 or 2.
fn half_pi_times(k: i32) -> Interval {
    match k {
        -1 => -Interval::FRAC_PI_2,
        0 => I_ZERO,
        1 => Interval::FRAC_PI_2,
        2 => Interval::PI,
        _ => panic!(),
    }
}

/// Returns an enclosure of f(`x`, `y`) + `k` π/2, where
/// f(x, y) = -atan2(2 y, x^2 + y^2 - 1) / 2, y ≥ 0, and `k` is 0 or 1.
///
/// For y > 0, f(x, y) = Im(coth⁻¹(x + i y)) and f(x, y) + π/2 = Im(tanh⁻¹(x + i y)).
///
/// `x` × `y` must be neither {-1} × {0} nor {1} × {0}.
fn im_acoth(x: Interval, y: Interval, k: i32) -> Interval {
    // atan2(y, x) / 2 - k π/2.
    let half_angle = |y: Interval, x: Interval| match k {
        0 => atan2(y, x) / I_TWO,
        1 => -atan2(y, -x) / I_TWO,
        _ => panic!(),
    };
    let limit = half_pi_times(-k);

    let x = x.abs();
    if y == I_ZERO {
        // f(x, 0) = -π/2 for |x| < 1, and f(x, 0) = 0 for |x| > 1.
        let mut z = Interval::EMPTY;
        if x.inf() < 1.0 {
            z = half_pi_times(k - 1);
        }
        if x.sup() > 1.0 {
            z = z.convex_hull(half_pi_times(k));
        }
        return z;
    }
    -PeakedFunction {
        value: |y: Interval, x: Interval| {
            if y == I_ZERO && x == I_ONE {
                // f(1, y) → -π/4 as y → 0⁺.
                half_angle(I_ONE, I_ZERO)
            } else if x.sup().max(y.sup()) <= SQR_SAFE_MAX {
                half_angle(I_TWO * y, (x - I_ONE) * (x + I_ONE) + y.sqr())
            } else {
                let r = hypot(x, y);
                half_angle(I_TWO * (y / r / r), I_ONE - r.recip().sqr())
            }
        },
        limit,
        pole: None,
        argmax: |x: Interval| (x - I_ONE).max(I_ZERO).sqrt() * (x + I_ONE).sqrt(),
        max: |x: Interval| half_angle((x + I_ONE).sqrt().recip(), (x - I_ONE).sqrt()),
    }
    .range(y, x)
}

/// Returns an enclosure of the limit of Im(csc⁻¹(`x` + i t)) as t → `y`⁺, where y ≥ 0.
fn im_acsc(x: Interval, y: Interval) -> Interval {
    -PeakedFunction {
        value: |y: Interval, x: Interval| {
            // sinh⁻¹(√(a^2 - x^2) / (a |z|)), where a = (|z + 1| + |z - 1|) / 2 and z = x + i y.
            let (x, y, c) = scale(x, y);
            let a = (hypot(x + c, y) + hypot(x - c, y)) / I_TWO;
            asinh(c * (sqrt_a2_minus_t2(x, y, x, c) / a / hypot(x, y)))
        },
        limit: I_ZERO,
        pole: Some(0.0),
        // √(x^2 - 1/2).
        argmax: |x: Interval| {
            (x - Interval::FRAC_1_SQRT_2).max(I_ZERO).sqrt() * (x + Interval::FRAC_1_SQRT_2).sqrt()
        },
        // coth⁻¹(2 x) = sinh⁻¹(1 / √(4 x^2 - 1)).
        max: |x: Interval| asinh(((I_TWO * x - I_ONE).sqrt() * (I_TWO * x + I_ONE).sqrt()).recip()),
    }
    .range(y, x.abs())
}

/// Returns an enclosure of the limit of Im(sin⁻¹(`x` + i t)) as t → `y`⁺, where y ≥ 0.
fn im_asin(x: Interval, y: Interval) -> Interval {
    // sinh⁻¹(√(a^2 - 1)), where a = (|z + 1| + |z - 1|) / 2 and z = x + i y.
    // It is increasing in |x| and y.
    let value = |x: f64, y: f64| {
        if x.max(y) == f64::INFINITY {
            MAX_TO_INF
        } else {
            let (x, y, c) = scale(interval!(x, x).unwrap(), interval!(y, y).unwrap());
            asinh(sqrt_a2_minus_t2(x, y, c, c) / c)
        }
    };
    let x = x.abs();
    interval!(value(x.inf(), y.inf()).inf(), value(x.sup(), y.sup()).sup()).unwrap()
}

/// Returns an enclosure of p q / (p^2 + s^2), where p^2 + q^2 = 1, split at p = 0
/// if p can be both negative and positive and s = 0.
fn im_tanh(s: DecInterval, p: DecInterval, q: DecInterval) -> (DecInterval, Option<DecInterval>) {
    // f(r, s) = r / (r^2 + s^2 (1 + r^2)), where r = p / q, r ≥ 0 and s ≥ 0.
    let f = |r: Interval, s: Interval| {
        PeakedFunction {
            value: |r: Interval, s: Interval| {
                if r == I_ZERO {
                    I_ZERO
                } else {
                    (r + s * (s * r + s / r)).recip()
                }
            },
            limit: I_ZERO,
            pole: Some(0.0),
            argmax: |s: Interval| s / hypot(I_ONE, s),
            max: |s: Interval| (I_TWO * s * hypot(I_ONE, s)).recip(),
        }
        .range(r, s)
    };

    let dec = p.decoration().min(q.decoration());
    let p = p.interval().unwrap();
    let q = q.interval().unwrap();
    let [r0, r1] = q.mul_rev_to_pair(p);
    if q == I_ZERO {
        (DecInterval::set_dec(I_ZERO, dec.min(s.decoration())), None)
    } else if r1.is_empty() {
        split_at_pole(DecInterval::set_dec(r0, dec), s, f)
    } else {
        // p ≠ 0, and f(r, s) → 0 as r → ±∞, that is, as q → 0.
        let dec = dec.min(s.decoration());
        let s = s.interval().unwrap().abs();
        let z = [r0, r1]
            .into_iter()
            .flat_map(|r| extend(r, 0, |r, _| f(r, s)))
            .fold(Interval::EMPTY, |z, w| z.convex_hull(w));
        (DecInterval::set_dec(z, dec), None)
    }
}

/// Returns an enclosure of { log(√(x^2 + y^2)) | x ∈ `x`, y ∈ `y`, (x, y) ≠ (0, 0) }.
///
/// As opposed to `ln(x.sqr() + y.sqr()) / 2`, the bounds are tight
/// even where the squares overflow or underflow.
fn ln_hypot(x: Interval, y: Interval) -> Interval {
    let ln_hypot_point = |x: f64, y: f64| {
        // log(√(4^k s)) = log(s) / 2 + k log(2).
        let (s, k) = scaled_sum_of_squares(x, y);
        ln(s) * const_interval!(0.5, 0.5) + Interval::LN_2 * interval!(k as f64, k as f64).unwrap()
    };

    if x.is_empty() || y.is_empty() {
        return Interval::EMPTY;
    }
    let x = x.abs();
    let y = y.abs();
    if sum_of_squares_is_safe(x, y) {
        ln(x.sqr() + y.sqr()) * const_interval!(0.5, 0.5)
    } else if x.sup().max(y.sup()) == 0.0 {
        Interval::EMPTY
    } else {
        let inf = if x.inf().max(y.inf()) == 0.0 {
            f64::NEG_INFINITY
        } else {
            ln_hypot_point(x.inf(), y.inf()).inf()
        };
        let sup = if x.sup().max(y.sup()) == f64::INFINITY {
            f64::INFINITY
        } else {
            ln_hypot_point(x.sup(), y.sup()).sup()
        };
        interval!(inf, sup).unwrap()
    }
}

/// Returns an enclosure of Re(csc⁻¹(`x` + i `y`)) + `k` π/2, where y ≥ 0, and `k` is -1, 0 or 1.
fn re_acsc(x: Interval, y: Interval, k: i32) -> Interval {
    let [z0, z1] = extend(x, k, |x, k| {
        PeakedFunction {
            value: |x: Interval, y: Interval| {
                let (x, y, c) = scale(x, y);
                let r = hypot(x, y);
                if r == I_ZERO {
                    // Re(csc⁻¹(x)) = π/2 for 0 < x < 1.
                    return angle(I_ONE, I_ZERO, k);
                }
                // atan2(x / |z|, √(a^2 - x^2 / |z|^2)), where a = (|z + 1| + |z - 1|) / 2,
                // z = x + i y and a^2 - x^2 / |z|^2 = (a^2 - 1) + y^2 / |z|^2.
                angle(
                    c * (x / r),
                    hypot(sqrt_a2_minus_t2(x, y, c, c), c * (y / r)),
                    k,
                )
            },
            limit: half_pi_times(k),
            pole: None,
            argmax: |y: Interval| hypot(Interval::FRAC_1_SQRT_2, y),
            max: |y: Interval| angle(I_ONE / I_TWO, y, k),
        }
        .range(x, y)
    });
    z0.convex_hull(z1)
}

/// Returns an enclosure of Re(sin⁻¹(`x` + i `y`)) + `k` π/2, where y ≥ 0, and `k` is -1, 0 or 1.
fn re_asin(x: Interval, y: Interval, k: i32) -> Interval {
    let value = |x: f64, y: f64, k: i32| {
        if x == f64::INFINITY {
            half_pi_times(k + 1)
        } else if y == f64::INFINITY {
            half_pi_times(k)
        } else {
            // sin⁻¹(x / a), where a = (|z + 1| + |z - 1|) / 2 and z = x + i y.
            let (x, y, c) = scale(interval!(x, x).unwrap(), interval!(y, y).unwrap());
            angle(x, sqrt_a2_minus_t2(x, y, x, c), k)
        }
    };
    // For x ≥ 0, Re(sin⁻¹(x + i y)) is increasing in x and decreasing in y.
    let [z0, z1] = extend(x, k, |x, k| {
        let inf = value(x.inf(), y.sup(), k).inf();
        let sup = value(x.sup(), y.inf(), k).sup();
        interval!(inf, sup).unwrap()
    });
    z0.convex_hull(z1)
}

/// Returns an enclosure of Re(tanh⁻¹(`x` + i `y`)), where y ≥ 0.
///
/// `x` × `y` must be neither {-1} × {0} nor {1} × {0}.
fn re_atanh(x: Interval, y: Interval) -> Interval {
    let f = PeakedFunction {
        value: |x: Interval, y: Interval| {
            // sinh⁻¹(2 x / (|z + 1| |z - 1|)) / 2, where z = x + i y.
            asinh(I_TWO * (x / hypot(x + I_ONE, y) / hypot(x - I_ONE, y))) / I_TWO
        },
        limit: I_ZERO,
        pole: Some(1.0),
        argmax: |y: Interval| hypot(I_ONE, y),
        max: |y: Interval| asinh(y.recip()) / I_TWO,
    };
    let [z0, z1] = extend(x, 0, |x, _| f.range(x, y));
    z0.convex_hull(z1)
}

/// Returns an enclosure of { x / (x^2 + y^2) | x ∈ `x`, y ∈ `y` }.
///
/// `x` and `y` must be nonnegative.
fn re_recip(x: Interval, y: Interval) -> Interval {
    PeakedFunction {
        value: re_recip_point,
        limit: I_ZERO,
        pole: Some(0.0),
        argmax: |y: Interval| y,
        max: |y: Interval| (I_TWO * y).recip(),
    }
    .range(x, y)
}

/// Returns an enclosure of x / (x^2 + y^2).
///
/// x^2 + y^2, which can overflow or underflow, is not computed.
///
/// `x` and `y` must be nonnegative singletons, at least one of which is nonzero.
fn re_recip_point(x: Interval, y: Interval) -> Interval {
    if x.inf() >= y.inf() {
        // x / (x^2 + y^2) = 1 / (x + y (y / x)).
        (x + y * (y / x)).recip()
    } else {
        // x / (x^2 + y^2) = (x / y) / (y + x (x / y)).
        let r = x / y;
        r / (y + x * r)
    }
}

/// Returns an enclosure of { p √(1 + s^2) / (p^2 + s^2) | p ∈ `p`, s ∈ `s` }.
///
/// `p` must be within [0, 1], and `s` must be nonnegative.
fn re_sech(p: Interval, s: Interval) -> Interval {
    PeakedFunction {
        value: |p: Interval, s: Interval| {
            if s.sup() <= 1.0 {
                re_recip_point(p, s) * (I_ONE + s.sqr()).sqrt()
            } else {
                // (p / s) √(1 + 1 / s^2) / (1 + (p / s)^2), where s^2, which can overflow,
                // is not computed.
                let r = p / s;
                r * (I_ONE + s.recip().sqr()).sqrt() / (I_ONE + r.sqr())
            }
        },
        limit: I_ZERO,
        pole: Some(0.0),
        argmax: |s: Interval| s,
        max: |s: Interval| (I_ONE + s.sqr()).sqrt() / (I_TWO * s),
    }
    .range(p, s)
}

/// Returns an enclosure of f(`x`, `y`), split at the discontinuity at (0, 0) if y = 0, where
/// f(x, y) = | x / √(x^2 + y^2)  if x > 0,
///           | 0                 otherwise.
fn re_sign_nonnegative(x: DecInterval, y: DecInterval) -> (DecInterval, Option<DecInterval>) {
    let x = x.max(DI_ZERO);
    let y = y.abs();
    // 0 ≤ a ∧ 0 ≤ c.
    let a = x.inf();
    let b = x.sup();
    let c = y.inf();
    let d = y.sup();
    let dec = if a == 0.0 && b > 0.0 && c == 0.0 {
        Decoration::Def
    } else {
        Decoration::Dac
    }
    .min(x.decoration())
    .min(y.decoration());
    if d == 0.0 {
        if b == 0.0 {
            let z = DecInterval::set_dec(I_ZERO, dec);
            (z, None)
        } else if a == 0.0 {
            let z0 = DecInterval::set_dec(I_ZERO, dec);
            let z1 = DecInterval::set_dec(I_ONE, dec);
            (z0, Some(z1))
        } else {
            let z = DecInterval::set_dec(I_ONE, dec);
            (z, None)
        }
    } else {
        // For x > 0, f is increasing in x and decreasing in y ≥ 0:
        // ∂f/∂x = y^2 / (x^2 + y^2)^(3/2) ≥ 0 and ∂f/∂y = -x y / (x^2 + y^2)^(3/2) ≤ 0.
        let inf = if a == 0.0 || d == f64::INFINITY {
            0.0
        } else {
            re_sign_point(a, d).inf()
        };
        let sup = if b == 0.0 {
            0.0
        } else if b == f64::INFINITY {
            1.0
        } else {
            re_sign_point(b, c).sup()
        };
        let z = DecInterval::set_dec(interval!(inf, sup).unwrap(), dec);
        (z, None)
    }
}

/// Returns an enclosure of x / sqrt(x^2 + y^2).
///
/// x^2 + y^2, which can overflow or underflow, is not computed.
/// The enclosure is within [0, 1], since the ratio and the square root are in [0, 1]
/// and [1, +∞), respectively, even after outward rounding.
///
/// Precondition: 0 < x < +∞ and 0 ≤ y < +∞.
fn re_sign_point(x: f64, y: f64) -> Interval {
    if x >= y {
        // x / sqrt(x^2 + y^2) = 1 / sqrt(1 + (y / x)^2).
        let r = interval!(y, y).unwrap() / interval!(x, x).unwrap();
        (I_ONE + r.sqr()).sqrt().recip()
    } else {
        // x / sqrt(x^2 + y^2) = (x / y) / sqrt(1 + (x / y)^2).
        let r = interval!(x, x).unwrap() / interval!(y, y).unwrap();
        r / (I_ONE + r.sqr()).sqrt()
    }
}

/// Returns an enclosure of { Re(√(x + i y)) | x ∈ `x`, y ∈ `y` }.
///
/// `x` and `y` must be nonempty, and `y` must be nonnegative.
fn re_sqrt(x: Interval, y: Interval) -> Interval {
    let re_sqrt_point = |x: f64, y: f64| {
        let abs_x = interval!(x.abs(), x.abs()).unwrap();
        let (abs_x, y, c) = scale(abs_x, interval!(y, y).unwrap());
        // |x| + |x + i y|.
        let s = abs_x + hypot(abs_x, y);
        let z = if x >= 0.0 {
            (s / I_TWO).sqrt()
        } else {
            y / (I_TWO * s).sqrt()
        };
        z / c.sqrt()
    };

    // Re(√(x + i y)) is increasing in x and y for y ≥ 0.
    let inf = if x.inf() == f64::NEG_INFINITY {
        0.0
    } else {
        re_sqrt_point(x.inf(), y.inf()).inf()
    };
    let sup = if x.sup().max(y.sup()) == f64::INFINITY {
        f64::INFINITY
    } else {
        re_sqrt_point(x.sup(), y.sup()).sup()
    };
    interval!(inf, sup).unwrap()
}

/// Returns an enclosure of { s √(1 + s^2) / (p^2 + s^2) | s ∈ `s`, p ∈ `p` }.
///
/// `s` must be nonnegative, and `p` must be within [0, 1].
fn re_tanh(s: Interval, p: Interval) -> Interval {
    PeakedFunction {
        value: |s: Interval, p: Interval| {
            if s.sup() <= 1.0 {
                re_recip_point(s, p) * (I_ONE + s.sqr()).sqrt()
            } else {
                // √(1 + 1 / s^2) / (1 + (p / s)^2), where s^2, which can overflow, is not computed.
                (I_ONE + s.recip().sqr()).sqrt() / (I_ONE + (p / s).sqr())
            }
        },
        limit: I_ONE,
        pole: Some(0.0),
        // p / √(1 - 2 p^2) if p^2 < 1/2.
        argmax: |p: Interval| p / (I_ONE - I_TWO * p.sqr()).max(I_ZERO).sqrt(),
        max: |p: Interval| (I_TWO * p * (I_ONE - p.sqr()).sqrt()).recip(),
    }
    .range(s, p)
}

/// Returns enclosures of Re(1/z) and Im(1/z) for nonzero z = `x` + i `y`,
/// each of which can consist of two intervals or be empty.
fn recip_parts(x: Interval, y: Interval) -> [[Interval; 2]; 2] {
    // Im(1/(x + i y)) = Re(1/(-y + i x)).
    [(x, y), (-y, x)].map(|(x, y)| {
        let (r0, r1) = split_at_pole(DecInterval::new(x), DecInterval::new(y), re_recip);
        [r0, r1.unwrap_or(DecInterval::EMPTY)].map(|r| r.interval().unwrap())
    })
}

/// Returns (c `x`, c `y`, c), where c is 1/16 if x or y is so large that 8 max{x, y} overflows,
/// and 1 otherwise.
fn scale(x: Interval, y: Interval) -> (Interval, Interval, Interval) {
    if x.sup().max(y.sup()) > f64::MAX / 8.0 {
        let c = const_interval!(0.0625, 0.0625);
        (c * x, c * y, c)
    } else {
        (x, y, I_ONE)
    }
}

/// Returns an enclosure of f(`x`, |`y`|), split at x = 0 if x can be both negative and positive
/// and y = 0, given a function that returns an enclosure of f over nonempty intervals
/// of nonnegative numbers.
///
/// f must be defined and continuous except at (0, 0), and f(-x, y) must be equal to -f(x, y).
fn split_at_pole(
    x: DecInterval,
    y: DecInterval,
    f: impl Fn(Interval, Interval) -> Interval,
) -> (DecInterval, Option<DecInterval>) {
    let dec = decoration_except_at(&[0.0], x, y);
    let x = x.interval().unwrap();
    let y = y.interval().unwrap().abs();
    if x == I_ZERO && y == I_ZERO {
        return (DecInterval::EMPTY, None);
    }
    let [z0, z1] = extend(x, 0, |x, _| f(x, y));
    if y == I_ZERO {
        nonempty_pieces(z0, z1, dec)
    } else {
        (DecInterval::set_dec(z0.convex_hull(z1), dec), None)
    }
}

/// Returns an enclosure of √(a^2 - t^2), where a = (|z + c| + |z - c|) / 2 and z = `x` + i `y`.
///
/// `x` and `y` must be nonnegative singletons, `c` must be a positive singleton,
/// and `t` must be either `x` or `c`.
fn sqrt_a2_minus_t2(x: Interval, y: Interval, t: Interval, c: Interval) -> Interval {
    let x1 = x + c;
    let x2 = (x - c).abs();
    let r = hypot(x1, y);
    let s = hypot(x2, y);
    let u = r + x1;
    let v = s + x2;
    // For r = |z + c| and s = |z - c|, r - (x + c) = y^2 / u and s - |x - c| = y^2 / v,
    // where the right-hand sides are free from cancellation. Therefore,
    //
    //   2 (a - t) = | y^2 / u + v        if t = min(x, c),
    //               | y^2 / u + y^2 / v  if t = max(x, c).
    let sqrt_2_a_plus_t = (r + s + I_TWO * t).sqrt();
    if t == x.min(c) {
        sqrt_2_a_plus_t * (y * (y / u) + v).sqrt() / I_TWO
    } else {
        // y √(1 / u + 1 / v), which can underflow, is not computed.
        sqrt_2_a_plus_t * (u.recip() + v.recip()).sqrt() * y / I_TWO
    }
}

/// Returns `x`, which is regarded as undefined at `x` = `y` = 0.
fn undefined_at_0(x: DecInterval, y: DecInterval) -> DecInterval {
    let dec = decoration_except_at(&[0.0], x, y);
    let x = x.interval().unwrap();
    if x == I_ZERO && y.interval().unwrap() == I_ZERO {
        DecInterval::EMPTY
    } else {
        DecInterval::set_dec(x, dec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        interval_set::{Branch, TupperInterval},
        interval_set_ops::{
            i,
            tests::{i, neg, test, test2},
        },
    };
    use inari::Decoration::*;
    use itertools::Itertools;
    use BinaryComplexOp::*;

    // `abs!(f(x, y, …))`, `im!(f(x, y, …))`, and `re!(f(x, y, …))` expand to
    // `x.f_part(y, …, part)`.
    macro_rules! abs {
        ($f:ident($x:expr $(, $y:expr)*)) => {
            $x.${concat($f, _part)}($($y,)* ComplexPart::Abs)
        };
    }

    macro_rules! im {
        ($f:ident($x:expr $(, $y:expr)*)) => {
            $x.${concat($f, _part)}($($y,)* ComplexPart::Im)
        };
    }

    macro_rules! re {
        ($f:ident($x:expr $(, $y:expr)*)) => {
            $x.${concat($f, _part)}($($y,)* ComplexPart::Re)
        };
    }

    pub(super) use {abs, im, re};

    /// A generator of pseudorandom numbers.
    pub(super) struct Random(u64);

    impl Random {
        pub(super) fn new() -> Self {
            Self(0x9e37_79b9_7f4a_7c15)
        }

        /// Returns a number in \[min, max).
        pub(super) fn number(&mut self, min: f64, max: f64) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            min + (max - min) * (self.0 >> 12) as f64 / (1u64 << 52) as f64
        }

        /// Returns a point of z, which is often on its edges or the real axis.
        pub(super) fn point(&mut self, z: arithmetic::Complex) -> arithmetic::Complex {
            let [x, y] = [z.re, z.im].map(|x| {
                if x.contains(0.0) && self.number(0.0, 1.0) < 0.2 {
                    return I_ZERO;
                }
                let t = self.number(-0.5, 1.5).clamp(0.0, 1.0);
                i((x.inf() + t * x.wid()).clamp(x.inf(), x.sup()))
            });
            arithmetic::Complex::new(x, y)
        }

        /// Returns a rectangle whose center is in the square with the center x and the side
        /// length 2 r. It is often on the real axis or has an edge on it.
        pub(super) fn rect(&mut self, x: f64, r: f64) -> arithmetic::Complex {
            let [x, y] = [x, 0.0].map(|x| self.number(x - r, x + r));
            let [rx, ry] = [(); 2].map(|_| 10.0f64.powf(self.number(-3.0, 0.5)));
            let half_integer = (2.0 * x).round() / 2.0;
            match self.number(0.0, 6.0) as u32 {
                0 => rect([x, 0.0], [rx, 0.0]),
                1 => rect([half_integer, 0.0], [rx, 0.0]),
                2 => rect([half_integer, 0.0], [0.0; 2]),
                3 => rect([x, ry], [rx, ry]),
                4 => rect([x, y], [0.0; 2]),
                _ => rect([x, y], [rx, ry]),
            }
        }
    }

    /// Returns equally spaced numbers from `x` - `r` to `x` + `r`.
    pub(super) fn grid(x: f64, r: f64) -> impl Iterator<Item = f64> + Clone {
        (-8..=8).map(move |k| x + r * f64::from(k) / 8.0)
    }

    pub(super) fn hull(x: &TupperIntervalSet) -> Interval {
        x.iter().fold(Interval::EMPTY, |x, y| x.convex_hull(y.x))
    }

    pub(super) fn number(re: f64, im: f64) -> arithmetic::Complex {
        arithmetic::Complex::new(i(re), i(im))
    }

    /// Returns the rectangle with the center (`x`, `y`), the width 2 `rx`, and the height 2 `ry`.
    pub(super) fn rect([x, y]: [f64; 2], [rx, ry]: [f64; 2]) -> arithmetic::Complex {
        let side = |x: f64, r: f64| interval!(x - r, x + r).unwrap();
        arithmetic::Complex::new(side(x, rx), side(y, ry))
    }

    /// Returns the center and points on the edges of the square with the center (`x`, `y`)
    /// and the side length 2 `r`.
    pub(super) fn samples([x, y]: [f64; 2], r: f64) -> Vec<arithmetic::Complex> {
        (-4..=4)
            .map(|k| k as f64 / 4.0)
            .flat_map(|t| [[t, -1.0], [t, 1.0], [-1.0, t], [1.0, t]])
            .chain([[0.0, 0.0]])
            .map(|[s, t]| number(x + r * s, y + r * t))
            .unique_by(|z| [z.re, z.im].map(|x| x.inf().to_bits()))
            .collect()
    }

    pub(super) fn set(x: Interval) -> TupperIntervalSet {
        TupperIntervalSet::from(DecInterval::new(x))
    }

    /// Asserts that f(`x`, `y`) consists of a single interval whose bounds are close
    /// to those of `expected`.
    fn test_bounds(
        f: impl Fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet,
        x: Interval,
        y: Interval,
        expected: Interval,
    ) {
        let z = f(&DecInterval::new(x).into(), &DecInterval::new(y).into());
        assert_eq!(z.len(), 1);
        let z = z.iter().next().unwrap().x;
        assert!(
            (z.inf() - expected.inf()).abs() <= 1e-15 && (z.sup() - expected.sup()).abs() <= 1e-15,
            "{z:?}"
        );
    }

    #[test]
    fn abs_tanh() {
        fn f(q: Interval) -> impl Fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet {
            move |p, s| abs!(tanh(s, p, &DecInterval::new(q).into(), None))
        }

        let q = i!(1.0);
        test!(&f(q), i!(0.0), i!(0.0), (vec![], Trv));
        test!(
            &f(q),
            i!(0.0),
            i!(-1.0, 1.0),
            (vec![i!(1.4142135623730947, f64::INFINITY)], Trv)
        );
        test!(&f(q), i!(0.0), @even i!(1e-200), (vec![i!(9.999999999999998e199, 1.0000000000000005e200)], Com));

        let q = i!(0.0);
        test!(&f(q), @even i!(1.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(&f(q), @even i!(1.0), @even i!(1e-200), (vec![i!(9.999999999999995e-201, 1.0000000000000001e-200)], Com));

        // The bound at 1 is attained only as |s| → ∞.
        let s = i!(1e200, f64::INFINITY);
        test!(&f(i!(0.0, 0.5)), i!(0.5, 1.0), @even s, (vec![i!(0.9999999999999997, 1.0)], Dac));
        test!(&f(i!(0.5, 1.0)), i!(0.0, 0.5), @even s, (vec![i!(1.0, 1.0000000000000002)], Dac));

        // For |s| = 1, the values are √(1.36 / 1.64) at p = 0.8 and √(1.64 / 1.36) at p = 0.6.
        let s = i!(-1.0, 1.0);
        test_bounds(
            f(i!(0.0, 0.6)),
            i!(0.8, 1.0),
            s,
            i!(0.0, 0.9106416928094864),
        );
        test_bounds(
            f(i!(0.8)),
            i!(0.6),
            s,
            i!(1.0981267472114393, 1.3333333333333333),
        );
    }

    #[test]
    fn im_acosh() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            im!(acosh(x, y, None))
        }

        test!(f, i!(-2.0), i!(0.0), (vec![Interval::PI], Dac));
        test!(f, i!(0.0), i!(0.0), (vec![Interval::FRAC_PI_2], Dac));
        test!(f, i!(1.0, 2.0), i!(0.0), (vec![i!(0.0)], Com));

        let x = i!(f64::NEG_INFINITY, 0.0);
        let y = i!(0.0, f64::INFINITY);
        let z = Interval::FRAC_PI_2.convex_hull(Interval::PI);
        test!(f, x, i!(0.0), (vec![z], Dac));
        test!(f, x, y, (vec![z], Dac));
        test!(f, x, -y, (vec![-z, z], Def));

        let x = i!(1.0, f64::INFINITY);
        let z = i!(0.0).convex_hull(Interval::FRAC_PI_2);
        test!(f, x, @odd y, (vec![z], Dac));
        test!(
            f,
            x,
            i!(f64::NEG_INFINITY, f64::INFINITY),
            (vec![z.convex_hull(-z)], Dac)
        );
    }

    #[test]
    fn im_acoth() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            im!(acoth(x, y, None))
        }

        test!(f, i!(2.0, 3.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(f, i!(0.0), i!(0.0), (vec![], Trv));
        test!(f, @odd i!(1.0), i!(0.0), (vec![], Trv));
        test!(f, @odd i!(0.25, 0.5), i!(0.0), (vec![-Interval::FRAC_PI_2], Dac));
        test!(f, i!(0.0), @odd i!(1.0), (vec![-Interval::FRAC_PI_4], Com));
        test!(
            f,
            @odd i!(0.5, 2.0),
            i!(0.0),
            (vec![-Interval::FRAC_PI_2, i!(0.0)], Trv)
        );
        test!(
            f,
            i!(f64::NEG_INFINITY, f64::INFINITY),
            i!(f64::NEG_INFINITY, f64::INFINITY),
            (
                vec![Interval::FRAC_PI_2.convex_hull(-Interval::FRAC_PI_2)],
                Trv
            )
        );

        // On the branch cuts.
        for (x, y, len, dec) in [
            (i!(0.25, 0.5), i!(0.0, 1.0), 1, Dac),
            (i!(0.25, 0.5), i!(-1.0, 0.0), 2, Def),
            (i!(-0.5, -0.25), i!(-1.0, 0.0), 1, Dac),
            (i!(-0.5, -0.25), i!(0.0, 1.0), 2, Def),
        ] {
            let z = f(&DecInterval::new(x).into(), &DecInterval::new(y).into());
            assert_eq!(z.len(), len);
            assert_eq!(z.decoration(), dec);
        }

        // |f(2, √3)| = π/12 is the maximum of |f(2, y)|, and |f(3, 1)| < |f(3, 2)|.
        let z = i!(0.10933447293697098, 0.26179938779914946);
        test_bounds(f, i!(2.0, 3.0), i!(1.0, 2.0), -z);
        test_bounds(f, i!(-3.0, -2.0), i!(-2.0, -1.0), z);
    }

    #[test]
    fn im_acsch() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            im!(acsch(x, y, None))
        }

        test!(f, i!(0.0), i!(0.0), (vec![], Trv));
        test!(f, i!(-1.0, 1.0), i!(0.0), (vec![i!(0.0)], Trv));
        test!(f, i!(0.0), @odd i!(0.0, 1.0), (vec![-Interval::FRAC_PI_2], Trv));
        test!(f, i!(0.0), @odd i!(0.5, 1.0), (vec![-Interval::FRAC_PI_2], Com));
        test!(
            f,
            Interval::ENTIRE,
            Interval::ENTIRE,
            (
                vec![Interval::FRAC_PI_2.convex_hull(-Interval::FRAC_PI_2)],
                Trv
            )
        );

        // f(1, √(3/2)) = -tan⁻¹(1/2) is the minimum of f(1, y).
        let z = i!(0.45192841207655963, 0.46364760900080615);
        test_bounds(f, i!(1.0), i!(1.0, 1.5), -z);
        test_bounds(f, i!(1.0), i!(-1.5, -1.0), z);
    }

    #[test]
    fn im_asech() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            im!(asech(x, y, None))
        }

        test!(f, i!(0.0), i!(0.0), (vec![], Trv));
        test!(f, i!(0.5, 1.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(f, i!(-1.0, -0.5), i!(0.0), (vec![Interval::PI], Dac));
        test!(f, i!(0.0), @odd i!(1.0), (vec![-Interval::FRAC_PI_2], Com));
        test!(
            f,
            i!(-1.0, 1.0),
            i!(0.0),
            (vec![i!(0.0), Interval::PI], Trv)
        );

        // On the branch cuts.
        for x in [i!(-2.0, -1.0), i!(2.0, 3.0)] {
            for (y, len, dec) in [(i!(-1.0, 0.0), 1, Dac), (i!(0.0, 1.0), 2, Def)] {
                let z = f(&DecInterval::new(x).into(), &DecInterval::new(y).into());
                assert_eq!(z.len(), len);
                assert_eq!(z.decoration(), dec);
            }
        }

        // f(√(3/2), -1) = π/2 - tan⁻¹(1/2) is the minimum of f(x, -1).
        let z = i!(1.1071487177940904, 1.118867914718337);
        test_bounds(f, i!(1.0, 1.5), i!(-1.0), z);
        test_bounds(f, i!(1.0, 1.5), i!(1.0), -z);
        test_bounds(f, i!(-1.5, -1.0), i!(-1.0), Interval::PI - z);
    }

    #[test]
    fn im_asinh() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            im!(asinh(x, y, None))
        }

        test!(f, i!(0.0), @odd i!(1.0), (vec![Interval::FRAC_PI_2], Com));
        test!(f, i!(0.0), @odd i!(2.0), (vec![Interval::FRAC_PI_2], Com));
        test!(f, i!(-1.0, 1.0), i!(0.0), (vec![i!(0.0)], Com));

        let z = Interval::FRAC_PI_2.convex_hull(-Interval::FRAC_PI_2);
        test!(f, i!(-1.0, 1.0), i!(-2.0, 1.0), (vec![z], Com));
        test!(f, Interval::ENTIRE, Interval::ENTIRE, (vec![z], Dac));
    }

    #[test]
    fn im_atanh() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            im!(atanh(x, y, None))
        }

        test!(f, i!(-0.5, 0.5), i!(0.0), (vec![i!(0.0)], Com));
        test!(f, @odd i!(1.0), i!(0.0), (vec![], Trv));
        test!(f, @odd i!(2.0, 3.0), i!(0.0), (vec![-Interval::FRAC_PI_2], Dac));
        test!(f, i!(0.0), @odd i!(1.0), (vec![Interval::FRAC_PI_4], Com));
        test!(
            f,
            i!(f64::NEG_INFINITY, f64::INFINITY),
            i!(f64::NEG_INFINITY, f64::INFINITY),
            (
                vec![Interval::FRAC_PI_2.convex_hull(-Interval::FRAC_PI_2)],
                Trv
            )
        );

        // f(2, √3) = 5π/12 is the minimum of f(2, y), and f(3, 1) > f(3, 2).
        let z = i!(1.3089969389957472, 1.4614618538579256);
        test_bounds(f, i!(2.0, 3.0), i!(1.0, 2.0), z);
        test_bounds(f, i!(-3.0, -2.0), i!(-2.0, -1.0), -z);

        let y = i!(f64::MAX, f64::INFINITY);
        test_bounds(f, i!(0.0), y, Interval::FRAC_PI_2);
        test_bounds(f, i!(0.0), -y, -Interval::FRAC_PI_2);
    }

    #[test]
    fn im_sqrt() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            im!(sqrt(x, y, None))
        }

        test!(f, i!(-4.0), i!(0.0), (vec![i!(2.0)], Dac));
        test!(f, i!(0.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(f, i!(4.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(f, i!(-3.0), @odd i!(4.0), (vec![i!(2.0)], Com));
        test!(f, i!(3.0), @odd i!(4.0), (vec![i!(1.0)], Com));
        test!(f, i!(-3.0, 3.0), @odd i!(4.0), (vec![i!(1.0, 2.0)], Com));
        test!(f, i!(0.0, 3.0), i!(-8.0, 8.0), (vec![i!(-2.0, 2.0)], Com));
        test!(f, i!(-4.0, -1.0), i!(0.0), (vec![i!(1.0, 2.0)], Dac));
        test!(
            f,
            i!(-3.0, -1.0),
            i!(-4.0, 4.0),
            (vec![i!(-2.0, -1.0), i!(1.0, 2.0)], Def)
        );
        test!(f, i!(-3.0, 3.0), i!(-4.0, 4.0), (vec![i!(-2.0, 2.0)], Def));
        test!(
            f,
            i!(f64::NEG_INFINITY, f64::INFINITY),
            i!(f64::NEG_INFINITY, f64::INFINITY),
            (vec![i!(f64::NEG_INFINITY, f64::INFINITY)], Def)
        );
    }

    #[test]
    fn im_sqrt_with_shared_site() {
        // If the branch of x was chosen at the same site, only the same branch is possible.
        let site = Site::new(0);
        let y = DecInterval::new(i!(-1.0, 1.0)).into();
        for (branch, expected) in [(0, i!(-2.1, -2.0)), (1, i!(2.0, 2.1))] {
            let mut x = TupperIntervalSet::new();
            x.insert(TupperInterval::new(
                DecInterval::new(i!(-4.0)),
                BranchMap::new().inserted(site, Branch::new(branch)),
            ));
            let z = im!(sqrt(x, &y, Some(site)));
            assert_eq!(z.len(), 1);
            assert!(z.iter().all(|z| z.x.subset(expected)));
        }
    }

    #[test]
    fn im_tanh() {
        fn f(q: Interval) -> impl Fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet {
            move |p, s| s.im_tanh(p, &DecInterval::new(q).into(), None)
        }

        let q = i!(1.0);
        test!(&f(q), i!(0.0), i!(0.0), (vec![], Trv));
        test!(&f(q), i!(0.0), @even i!(1.0), (vec![i!(0.0)], Com));

        let q = i!(0.0);
        test!(&f(q), @even i!(1.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(&f(q), @even i!(1.0), i!(-1.0, 1.0), (vec![i!(0.0)], Com));

        let q = i!(0.5, 1.0);
        test!(
            &f(q),
            i!(-0.5, 0.5),
            i!(0.0),
            (
                vec![i!(f64::NEG_INFINITY, -1.0), i!(1.0, f64::INFINITY)],
                Trv
            )
        );

        let q = i!(-0.5, 0.5);
        test!(&f(q), @even i!(0.5, 1.0), i!(0.0), (vec![i!(-1.0, 1.0)], Com));

        // For s = 1, the maximum is √2/4 at p/q = √2/2.
        let q = i!(0.0, 1.0);
        let z = i!(0.0, 0.3535533905932738);
        for s in [i!(1.0), i!(-1.0), i!(1.0, f64::INFINITY)] {
            test_bounds(f(q), i!(0.5, 1.0), s, z);
            test_bounds(f(q), i!(-1.0, -0.5), s, -z);
        }
    }

    #[test]
    fn im_undefined_at_0() {
        fn f(re_x: &TupperIntervalSet, im_x: &TupperIntervalSet) -> TupperIntervalSet {
            im!(undefined_at_0(re_x, im_x))
        }

        let re_x = i!(0.0);
        test!(f, re_x, i!(0.0), (vec![], Trv));
        test!(f, re_x, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, re_x, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, re_x, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Trv));

        let re_x = i!(1.0);
        test!(f, @even re_x, i!(0.0), (vec![i!(0.0)], Com));
        test!(f, @even re_x, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @even re_x, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Com));
        test!(f, @even re_x, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Com));

        let re_x = i!(0.0, 1.0);
        test!(f, @even re_x, i!(0.0), (vec![i!(0.0)], Trv));
        test!(f, @even re_x, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, @even re_x, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, @even re_x, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Trv));

        let re_x = i!(-1.0, 1.0);
        test!(f, re_x, i!(0.0), (vec![i!(0.0)], Trv));
        test!(f, re_x, @odd i!(1.0), (vec![i!(1.0)], Com));
        test!(f, re_x, @odd i!(0.0, 1.0), (vec![i!(0.0, 1.0)], Trv));
        test!(f, re_x, i!(-1.0, 1.0), (vec![i!(-1.0, 1.0)], Trv));
    }

    #[test]
    fn ln_hypot() {
        use super::ln_hypot;

        assert_eq!(ln_hypot(i!(0.0), i!(0.0)), Interval::EMPTY);
        assert_eq!(ln_hypot(i!(1.0), i!(0.0)), i!(0.0));
        assert_eq!(
            ln_hypot(i!(0.0, 1.0), i!(-1.0, 0.0)),
            i!(f64::NEG_INFINITY, 0.3465735902799727)
        );
        assert_eq!(
            ln_hypot(i!(1.0, f64::INFINITY), i!(0.0)),
            i!(0.0, f64::INFINITY)
        );

        // The squares overflow or underflow; (3, 4, 5) × 2^±600.
        for (x, y, expected) in [
            (
                1.2448546706642979e181,
                1.6598062275523972e181,
                417.49774624840126,
            ),
            (
                7.229759595308652e-181,
                9.639679460411536e-181,
                -414.2788704235331,
            ),
        ] {
            let z = ln_hypot(i(x), i(y));
            assert!(
                (z.mid() - expected).abs() < 1e-12 && z.wid() < 1e-12,
                "{z:?}"
            );
        }
    }

    #[test]
    fn re_acosh() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            re!(acosh(x, y, None))
        }

        test!(f, i!(-1.0, 1.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(
            f,
            i!(f64::NEG_INFINITY, f64::INFINITY),
            i!(f64::NEG_INFINITY, f64::INFINITY),
            (vec![i!(0.0, f64::INFINITY)], Dac)
        );
    }

    #[test]
    fn re_acsch() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            re!(acsch(x, y, None))
        }

        test!(f, i!(0.0), i!(1.0, 2.0), (vec![i!(0.0)], Com));
        test!(f, i!(0.0), i!(0.0), (vec![], Trv));
        test!(
            f,
            Interval::ENTIRE,
            i!(-1.0, 1.0),
            (vec![Interval::ENTIRE], Trv)
        );

        // On the branch cuts.
        for (x, y, len, dec) in [
            (i!(-1.0, 0.0), i!(0.25, 0.5), 1, Dac),
            (i!(0.0, 1.0), i!(0.25, 0.5), 2, Def),
            (i!(0.0, 1.0), i!(-0.5, -0.25), 1, Dac),
            (i!(-1.0, 0.0), i!(-0.5, -0.25), 2, Def),
        ] {
            let z = f(&DecInterval::new(x).into(), &DecInterval::new(y).into());
            assert_eq!(z.len(), len);
            assert_eq!(z.decoration(), dec);
        }

        // f(√(7/2), 2) = coth⁻¹(4) is the maximum of f(x, 2), and f(1, 3) < f(2, 3).
        let z = i!(0.10458149883937041, 0.25541281188299536);
        test_bounds(f, i!(1.0, 2.0), i!(2.0, 3.0), z);
        test_bounds(f, i!(-2.0, -1.0), i!(-3.0, -2.0), -z);
    }

    #[test]
    fn re_asech() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            re!(asech(x, y, None))
        }

        test!(f, i!(0.0), i!(0.0), (vec![], Trv));
        test!(f, i!(1.0, 2.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(
            f,
            Interval::ENTIRE,
            Interval::ENTIRE,
            (vec![i!(0.0, f64::INFINITY)], Trv)
        );
    }

    #[test]
    fn re_asinh() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            re!(asinh(x, y, None))
        }

        test!(f, i!(0.0), i!(-1.0, 1.0), (vec![i!(0.0)], Com));

        let x = i!(0.0, f64::INFINITY);
        let y = i!(1.0, f64::INFINITY);
        test!(f, i!(0.0), @odd y, (vec![i!(0.0, f64::INFINITY)], Dac));
        test!(f, x, y, (vec![i!(0.0, f64::INFINITY)], Dac));
        test!(f, -x, -y, (vec![i!(f64::NEG_INFINITY, 0.0)], Dac));
        for (x, y) in [(x, -y), (-x, y)] {
            test!(f, x, y, (vec![Interval::ENTIRE], Def));
        }
        test!(
            f,
            Interval::ENTIRE,
            i!(-1.0, 1.0),
            (vec![Interval::ENTIRE], Dac)
        );

        // On the branch cuts.
        for y in [i!(2.0, 3.0), i!(-3.0, -2.0)] {
            let z = f(
                &DecInterval::new(i!(-1.0, 1.0)).into(),
                &DecInterval::new(y).into(),
            );
            assert_eq!(z.len(), 2);
            assert_eq!(z.decoration(), Def);
        }
    }

    #[test]
    fn re_atanh() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            re!(atanh(x, y, None))
        }

        test!(f, i!(0.0), i!(-1.0, 1.0), (vec![i!(0.0)], Com));
        test!(f, @odd i!(1.0), i!(0.0), (vec![], Trv));
        test!(
            f,
            @odd i!(0.0, 1.0),
            i!(-1.0, 1.0),
            (vec![i!(0.0, f64::INFINITY)], Trv)
        );
        test!(
            f,
            i!(f64::NEG_INFINITY, f64::INFINITY),
            i!(f64::NEG_INFINITY, f64::INFINITY),
            (vec![Interval::ENTIRE], Trv)
        );

        // f(1, 1) = f(2, 1) = log(5) / 4, and f(√2, 1) = sinh⁻¹(1) / 2 is the maximum of f(x, 1).
        let z = i!(0.4023594781085251, 0.4406867935097715);
        test_bounds(f, i!(1.0, 2.0), i!(1.0), z);
        test_bounds(f, i!(-2.0, -1.0), i!(1.0), -z);
    }

    #[test]
    fn re_recip() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.re_recip(y, None)
        }

        let y = i!(0.0);
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, @odd i!(1.0), y, (vec![i!(1.0)], Com));
        test!(f, @odd i!(1.0, 2.0), y, (vec![i!(0.5, 1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), y, (vec![i!(1.0, f64::INFINITY)], Trv));
        test!(
            f,
            i!(-1.0, 1.0),
            y,
            (
                vec![i!(f64::NEG_INFINITY, -1.0), i!(1.0, f64::INFINITY)],
                Trv
            )
        );

        let y = i!(1.0);
        test!(f, i!(0.0), @even y, (vec![i!(0.0)], Com));
        test!(f, @odd i!(1.0), @even y, (vec![i!(0.5)], Com));
        test!(f, i!(-1.0, 1.0), @even y, (vec![i!(-0.5, 0.5)], Com));
        test!(f, @odd i!(1.0, f64::INFINITY), @even y, (vec![i!(0.0, 0.5)], Com));
        test!(f, i!(f64::NEG_INFINITY, f64::INFINITY), @even y, (vec![i!(-0.5, 0.5)], Com));

        let y = i!(1.0, 2.0);
        test!(f, @odd i!(1.0, 2.0), @even y, (vec![i!(0.19999999999999998, 0.5)], Com));

        let y = i!(1.0, f64::INFINITY);
        test!(f, @odd i!(1.0), @even y, (vec![i!(0.0, 0.5)], Com));

        let y = i!(-1.0, 1.0);
        test!(f, i!(0.0), y, (vec![i!(0.0)], Trv));
        test!(f, @odd i!(0.0, 2.0), y, (vec![i!(0.0, f64::INFINITY)], Trv));
        test!(f, @odd i!(1.0, 2.0), y, (vec![i!(0.39999999999999997, 1.0)], Com));
        test!(
            f,
            i!(f64::NEG_INFINITY, f64::INFINITY),
            i!(f64::NEG_INFINITY, f64::INFINITY),
            (vec![i!(f64::NEG_INFINITY, f64::INFINITY)], Trv)
        );
    }

    #[test]
    fn re_sech() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            y.re_sech(x, None)
        }

        let y = i!(0.0);
        test!(f, i!(0.0), y, (vec![], Trv));
        test!(f, @odd i!(0.5, 1.0), y, (vec![i!(1.0, 2.0)], Com));
        test!(
            f,
            i!(-1.0, 1.0),
            y,
            (
                vec![i!(f64::NEG_INFINITY, -1.0), i!(1.0, f64::INFINITY)],
                Trv
            )
        );

        // f(x, 1/2) has the maximum √5/2 at x = 1/2.
        test!(
            f,
            @odd i!(0.0, 1.0),
            @even i!(0.5),
            (vec![i!(0.0, 1.118033988749895)], Com)
        );

        // f(1, 1) = 1/√2.
        test!(
            f,
            i!(-1.0, 1.0),
            @even i!(1.0, f64::INFINITY),
            (vec![i!(-0.7071067811865476, 0.7071067811865476)], Com)
        );

        // y^2 overflows.
        test!(
            f,
            @odd i!(1.0),
            @even i!(1.3407807929942597e154, f64::INFINITY),
            (vec![i!(0.0, 7.458340731200208e-155)], Com)
        );
    }

    #[test]
    fn re_sign_nonnegative() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.re_sign_nonnegative(y, None)
        }

        let y = i!(0.0);
        test!(f, i!(-1.0), y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0), y, (vec![i!(0.0)], Dac));
        test!(f, i!(1.0), y, (vec![i!(1.0)], Dac));
        test!(f, i!(-1.0, 0.0), y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0, 1.0), y, (vec![i!(0.0), i!(1.0)], Def));
        test!(f, i!(-1.0, 1.0), y, (vec![i!(0.0), i!(1.0)], Def));

        let y = i!(1.0);
        test!(f, i!(-1.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(1.0), @even y, (vec![i!(0.7071067811865475, 0.7071067811865477)], Dac));
        test!(f, i!(-1.0, 0.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0, 1.0), @even y, (vec![i!(0.0, 0.7071067811865477)], Dac));
        test!(f, i!(-1.0, 1.0), @even y, (vec![i!(0.0, 0.7071067811865477)], Dac));

        let y = i!(0.0, 1.0);
        test!(f, i!(-1.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(1.0), @even y, (vec![i!(0.7071067811865475, 1.0)], Dac));
        test!(f, i!(-1.0, 0.0), @even y, (vec![i!(0.0)], Dac));
        test!(f, i!(0.0, 1.0), @even y, (vec![i!(0.0, 1.0)], Def));
        test!(f, i!(-1.0, 1.0), @even y, (vec![i!(0.0, 1.0)], Def));
    }

    #[test]
    fn re_sign_nonnegative_bounds() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            x.re_sign_nonnegative(y, None)
        }

        // The upper bound does not exceed 1.
        test!(
            f,
            i!(0.1),
            i!(-0.1, 0.1),
            (vec![i!(0.7071067811865475, 1.0)], Dac)
        );
        test!(f, i!(1e300), @even i!(0.0, 1e300), (vec![i!(0.7071067811865475, 1.0)], Dac));

        // x^2 + y^2 overflows or underflows.
        let r = (vec![i!(0.7071067811865475, 0.7071067811865477)], Dac);
        test!(f, i!(1e200), @even i!(1e200), r.clone());
        test!(f, i!(1e-200), @even i!(1e-200), r.clone());
        test!(f, i!(3e200), @even i!(4e200), (vec![i!(0.6, 0.6000000000000001)], Dac));
        test!(f, i!(4e-200), @even i!(3e-200), (vec![i!(0.7999999999999999, 0.8)], Dac));
    }

    #[test]
    fn re_sqrt() {
        fn f(x: &TupperIntervalSet, y: &TupperIntervalSet) -> TupperIntervalSet {
            re!(sqrt(x, y, None))
        }

        test!(f, i!(-4.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(f, i!(0.0), i!(0.0), (vec![i!(0.0)], Com));
        test!(f, i!(4.0), i!(0.0), (vec![i!(2.0)], Com));
        test!(f, i!(-3.0), @even i!(4.0), (vec![i!(1.0)], Com));
        test!(f, i!(3.0), @even i!(4.0), (vec![i!(2.0)], Com));
        test!(f, i!(-3.0, 3.0), @even i!(4.0), (vec![i!(1.0, 2.0)], Com));
        test!(f, i!(-3.0, 3.0), i!(-4.0, 4.0), (vec![i!(0.0, 2.0)], Com));
        test!(
            f,
            i!(f64::NEG_INFINITY, f64::INFINITY),
            i!(f64::NEG_INFINITY, f64::INFINITY),
            (vec![i!(0.0, f64::INFINITY)], Dac)
        );
    }

    #[test]
    fn re_tanh() {
        fn f(p: &TupperIntervalSet, s: &TupperIntervalSet) -> TupperIntervalSet {
            s.re_tanh(p, None)
        }

        test!(f, i!(0.0), i!(0.0), (vec![], Trv));
        test!(f, @even i!(0.5), i!(0.0), (vec![i!(0.0)], Com));
        let z = i!(1.414213562373095, f64::INFINITY);
        test!(f, i!(0.0), i!(-1.0, 1.0), (vec![-z, z], Trv));
        test!(f, @even i!(1.0), Interval::ENTIRE, (vec![i!(-1.0, 1.0)], Dac));

        // f(0.6, s) has the maximum 1/0.96, and f(0.8, s) is increasing in s.
        let s = i!(0.0, f64::INFINITY);
        let z = i!(0.0, 1.0416666666666667);
        test_bounds(f, i!(0.6), s, z);
        test_bounds(f, i!(-1.0, -0.6), -s, -z);
        test_bounds(f, i!(0.8, 1.0), s, i!(0.0, 1.0));
    }

    #[test]
    fn re_undefined_at_0() {
        fn f(re_x: &TupperIntervalSet, im_x: &TupperIntervalSet) -> TupperIntervalSet {
            re!(undefined_at_0(re_x, im_x))
        }

        let im_x = i!(0.0);
        test!(f, i!(0.0), im_x, (vec![], Trv));
        test!(f, @odd i!(1.0), im_x, (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), im_x, (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(-1.0, 1.0), im_x, (vec![i!(-1.0, 1.0)], Trv));

        let im_x = i!(1.0);
        test!(f, i!(0.0), @even im_x, (vec![i!(0.0)], Com));
        test!(f, @odd i!(1.0), @even im_x, (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), @even im_x, (vec![i!(0.0, 1.0)], Com));
        test!(f, i!(-1.0, 1.0), @even im_x, (vec![i!(-1.0, 1.0)], Com));

        let im_x = i!(0.0, 1.0);
        test!(f, i!(0.0), @even im_x, (vec![i!(0.0)], Trv));
        test!(f, @odd i!(1.0), @even im_x, (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), @even im_x, (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(-1.0, 1.0), @even im_x, (vec![i!(-1.0, 1.0)], Trv));

        let im_x = i!(-1.0, 1.0);
        test!(f, i!(0.0), im_x, (vec![i!(0.0)], Trv));
        test!(f, @odd i!(1.0), im_x, (vec![i!(1.0)], Com));
        test!(f, @odd i!(0.0, 1.0), im_x, (vec![i!(0.0, 1.0)], Trv));
        test!(f, i!(-1.0, 1.0), im_x, (vec![i!(-1.0, 1.0)], Trv));
    }

    #[test]
    fn sanity() {
        // Check that operations do not panic due to invalid construction of an interval.
        let sets = |xs: &[Interval]| -> Vec<TupperIntervalSet> {
            xs.iter().map(|&x| DecInterval::new(x).into()).collect()
        };
        let ps = sets(&[i!(0.0), i!(0.0, 1.0), i!(-1.0, 0.0), i!(-1.0, 1.0)]);
        let xs = sets(&[
            i!(0.0),
            i!(0.0, 1.0),
            i!(-1.0, 0.0),
            i!(-1.0, 1.0),
            i!(f64::NEG_INFINITY, 0.0),
            i!(f64::NEG_INFINITY, 1.0),
            i!(0.0, f64::INFINITY),
            i!(1.0, f64::INFINITY),
            Interval::ENTIRE,
        ]);
        for y in &xs {
            for x in &xs {
                for f in [Acosh, Acoth, Acsch, Asech, Asinh, Atanh, Sqrt, UndefinedAt0] {
                    x.part2(y, ComplexPart::Im, f, None);
                    x.part2(y, ComplexPart::Re, f, None);
                }
                x.re_recip(y, None);
                x.re_sign_nonnegative(y, None);
            }
            for p in &ps {
                for q in &ps {
                    y.im_tanh(p, q, None);
                }
                y.re_sech(p, None);
                y.re_tanh(p, None);
            }
        }
    }
}
