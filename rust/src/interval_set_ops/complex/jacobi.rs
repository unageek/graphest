//! The Jacobi elliptic functions pq(z | m) for complex z and m.

use super::*;
use crate::{
    arb_interval_set_ops::{cached, cos, cosh, exp, sin, sinh, Cache},
    ast::JacobiLetter as Letter,
};
use std::{
    cell::RefCell,
    ops::{Add, Mul, Neg, Sub},
    rc::Rc,
};

impl TupperIntervalSet {
    /// Evaluates |pq(x + i y | a + i b)|, where x is `self`.
    pub fn abs_jacobi(&self, y: &Self, a: &Self, b: &Self, p: Letter, q: Letter) -> Self {
        if let Some([u, v]) = self.jacobi_on_axes(y, a, b, p, q, None) {
            return (&u + &v).abs();
        }
        self.map4(y, a, b, |x, y, a, b| {
            let (z, m) = (Complex::new(x, y), Complex::new(a, b));
            if let Some((_, r)) = jacobi(p, q, z, m) {
                (r, true)
            } else if let Some((_, r)) = jacobi(q, p, z, m) {
                (r.recip(), false)
            } else {
                (POSITIVE, false)
            }
        })
    }

    /// Evaluates Im(pq(x + i y | a + i b)), where x is `self`.
    pub fn im_jacobi(
        &self,
        y: &Self,
        a: &Self,
        b: &Self,
        p: Letter,
        q: Letter,
        site: Option<Site>,
    ) -> Self {
        let [_, v] = self.jacobi_parts(y, a, b, p, q, site);
        v
    }

    /// Evaluates Re(pq(x + i y | a + i b)), where x is `self`.
    pub fn re_jacobi(
        &self,
        y: &Self,
        a: &Self,
        b: &Self,
        p: Letter,
        q: Letter,
        site: Option<Site>,
    ) -> Self {
        let [u, _] = self.jacobi_parts(y, a, b, p, q, site);
        u
    }

    /// Evaluates u and v such that u + i v = pq(x + i y | a + i b) with the real function,
    /// where x is `self`, or returns [`None`] if m is not real or z is not on an axis.
    fn jacobi_on_axes(
        &self,
        y: &Self,
        a: &Self,
        b: &Self,
        p: Letter,
        q: Letter,
        site: Option<Site>,
    ) -> Option<[Self; 2]> {
        use Letter::*;

        // The operands that are 0 are added to the result only to propagate their decorations
        // and branches.
        let [m_is_real, z_is_real, z_is_imaginary] =
            [b, y, self].map(|part| part.iter().all(|x| x.x == I_ZERO));
        if m_is_real && z_is_real {
            let u = self.jacobi(a, p, q, site);
            let zero = &(y + b) * &u;
            Some([&u + &zero, zero])
        } else if m_is_real && z_is_imaginary {
            // DLMF Table 22.6.1
            let [p1, q1] = [p, q].map(|l| l.exchange(C, N));
            let w = y.jacobi(&(&Self::from(DI_ONE) - a), p1, q1, site);
            let zero = &(self + b) * &w;
            let w = &w + &zero;
            Some(match (p, q) {
                (S, _) => [zero, w],
                (_, S) => [zero, -&w],
                _ => [w, zero],
            })
        } else {
            None
        }
    }

    /// Evaluates u and v such that u + i v = pq(x + i y | a + i b), where x is `self`.
    fn jacobi_parts(
        &self,
        y: &Self,
        a: &Self,
        b: &Self,
        p: Letter,
        q: Letter,
        site: Option<Site>,
    ) -> [Self; 2] {
        // The real function tells the two sides of a pole apart.
        if let Some(parts) = self.jacobi_on_axes(y, a, b, p, q, site) {
            return parts;
        }

        let part = |f: fn(Complex) -> Interval| {
            self.map4(y, a, b, |x, y, a, b| {
                match jacobi(p, q, Complex::new(x, y), Complex::new(a, b)) {
                    Some((w, _)) => (f(w), true),
                    // 0 is a pole for every m.
                    _ if q == Letter::S && x == I_ZERO && y == I_ZERO => (Interval::EMPTY, false),
                    _ => (Interval::ENTIRE, false),
                }
            })
        };
        [part(|w| w.re), part(|w| w.im)]
    }

    /// Applies `f` to each quadruple of intervals from `self`, `y`, `z` and `w`
    /// on compatible branches. `f` must return an enclosure of a function and `true`
    /// if the function is certainly defined and continuous.
    fn map4(
        &self,
        y: &Self,
        z: &Self,
        w: &Self,
        f: impl Fn(Interval, Interval, Interval, Interval) -> (Interval, bool),
    ) -> Self {
        let mut rs = Self::new();
        for x in self {
            for y in y {
                for z in z {
                    for w in w {
                        let g = x.g.union(y.g).and_then(|g| g.union(z.g));
                        if let Some(g) = g.and_then(|g| g.union(w.g)) {
                            let (r, defined) = f(x.x, y.x, z.x, w.x);
                            let dec = if defined {
                                x.d.min(y.d).min(z.d).min(w.d)
                            } else {
                                Decoration::Trv
                            };
                            rs.insert(TupperInterval::new(DecInterval::set_dec(r, dec), g));
                        }
                    }
                }
            }
        }
        rs.normalize(false);
        rs
    }
}

/// The rectangle { x + i y | x ∈ `re`, y ∈ `im` }.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Complex {
    re: Interval,
    im: Interval,
}

impl Complex {
    const I: Self = Self::new(I_ZERO, I_ONE);
    const ONE: Self = Self::new(I_ONE, I_ZERO);
    const ZERO: Self = Self::new(I_ZERO, I_ZERO);

    const fn new(re: Interval, im: Interval) -> Self {
        Self { re, im }
    }

    fn abs(self) -> Interval {
        hypot(self.re, self.im)
    }

    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    fn intersection(self, rhs: Self) -> Self {
        Self::new(self.re.intersection(rhs.re), self.im.intersection(rhs.im))
    }

    fn mid(self) -> Self {
        Self::new(point(self.re.mid()), point(self.im.mid()))
    }

    /// Returns 1/`self`, or [`None`] if `self` contains 0.
    fn recip(self) -> Option<Self> {
        Some(Self::new(
            unless_pole(self.re, self.im, re_recip)?,
            -unless_pole(self.im, self.re, re_recip)?,
        ))
    }

    fn sqr(self) -> Self {
        Self::new(self.re.sqr() - self.im.sqr(), I_TWO * self.re * self.im)
    }

    /// Returns a square that contains the disk of radius `r` centered at 0.
    fn square(r: Interval) -> Self {
        let x = interval!(-r.sup(), r.sup()).unwrap();
        Self::new(x, x)
    }
}

impl Add for Complex {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Mul for Complex {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Mul<Interval> for Complex {
    type Output = Self;

    fn mul(self, rhs: Interval) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

impl Neg for Complex {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl Sub for Complex {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

/// Enclosures of a holomorphic function and its derivative with respect to the variable
/// created by [`Jet::variable`].
#[derive(Clone, Copy, PartialEq)]
struct Jet {
    value: Complex,
    derivative: Complex,
}

impl Jet {
    fn constant(value: Complex) -> Self {
        Self::new(value, Complex::ZERO)
    }

    fn new(value: Complex, derivative: Complex) -> Self {
        Self { value, derivative }
    }

    /// Creates the variable with respect to which the functions are differentiated.
    fn variable(value: Complex) -> Self {
        Self::new(value, Complex::ONE)
    }

    /// Returns f(`self`), where `value` and `derivative` are enclosures of f and f'
    /// over `self.value`.
    fn compose(self, value: Complex, derivative: Complex) -> Self {
        Self::new(value, derivative * self.derivative)
    }

    fn double(self) -> Self {
        self * I_TWO
    }

    /// Returns ln(`self`), or [`None`] if `self` contains 0. `self` must not intersect (-∞, 0).
    fn ln(self) -> Option<Self> {
        let Complex { re, im } = self.value;
        let ln = Complex::new(ln_hypot(re, im), atan2(im, re));
        Some(self.compose(ln, self.value.recip()?))
    }

    /// Returns 1/`self`, or [`None`] if `self` contains 0.
    fn recip(self) -> Option<Self> {
        let recip = self.value.recip()?;
        Some(self.compose(recip, -recip.sqr()))
    }

    fn sqr(self) -> Self {
        self.compose(self.value.sqr(), self.value * I_TWO)
    }

    /// Returns √`self`, or [`None`] if `self` intersects (-∞, 0].
    fn sqrt(self) -> Option<Self> {
        let Complex { re, im } = self.value;
        if re.inf() <= 0.0 && im.contains(0.0) {
            return None;
        }
        // Im(√z) = Re(√(-conj(z))) for Im(z) ≥ 0.
        let [im0, im1] = extend(im, 0, |y, _| re_sqrt(-re, y));
        let sqrt = Complex::new(re_sqrt(re, im.abs()), im0.convex_hull(im1));
        Some(self.compose(sqrt, (sqrt * I_TWO).recip()?))
    }
}

impl Add for Jet {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.value + rhs.value, self.derivative + rhs.derivative)
    }
}

impl Mul for Jet {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.value * rhs.value,
            self.derivative * rhs.value + self.value * rhs.derivative,
        )
    }
}

impl Mul<Complex> for Jet {
    type Output = Self;

    fn mul(self, rhs: Complex) -> Self {
        Self::new(self.value * rhs, self.derivative * rhs)
    }
}

impl Mul<Interval> for Jet {
    type Output = Self;

    fn mul(self, rhs: Interval) -> Self {
        Self::new(self.value * rhs, self.derivative * rhs)
    }
}

impl Neg for Jet {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.value, -self.derivative)
    }
}

impl Sub for Jet {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.value - rhs.value, self.derivative - rhs.derivative)
    }
}

/// The powers of the nome q that appear in the theta functions.
struct Nome {
    /// |q|.
    abs: Interval,
    /// q^(k²) for k = 1, 2, 3.
    squares: [Jet; 3],
    /// q^(k (k + 1)) for k = 1, 2, 3.
    pronics: [Jet; 3],
}

impl Nome {
    fn new(q: Jet) -> Self {
        let q2 = q.sqr();
        let q4 = q2.sqr();
        let q6 = q4 * q2;
        Self {
            abs: q.value.abs(),
            squares: [q, q4, q6 * q2 * q],
            pronics: [q2, q6, q6.sqr()],
        }
    }

    /// Returns the theta function with the letter `l` divided by its first term, that is,
    ///
    ///   θ₂(ζ, q) / (2 q^(1/4) cos ζ)  for C,
    ///   θ₃(ζ, q)                      for D,
    ///   θ₄(ζ, q)                      for N,
    ///   θ₁(ζ, q) / (2 q^(1/4) sin ζ)  for S,
    ///
    /// or [`None`] if |Im ζ| can be greater than -ln |q|, given `cos` = cos 2ζ,
    /// `w` = exp(2 |Im ζ|), and the derivative of ζ. |q| must be at most 1/8.
    fn theta(&self, l: Letter, cos: Jet, w: Interval, zeta_derivative: Complex) -> Option<Jet> {
        let q = self.abs;
        let qw = q * w;
        if (q * qw).sup() > 1.0 {
            return None;
        }

        let one = Jet::constant(Complex::ONE);
        // cₖ = cos 2kζ for C and D. The functions for S and N are those at ζ + π/2.
        let c1 = match l {
            Letter::C | Letter::D => cos,
            Letter::N | Letter::S => -cos,
        };
        let c2 = c1.sqr().double() - one;
        let c3 = (c1 * c2).double() - c1;
        let mut sum = one;
        match l {
            Letter::D | Letter::N => {
                // 1 + 2 ∑_{k ≥ 1} q^(k²) cₖ (DLMF 20.2.3)
                for (q, c) in self.squares.into_iter().zip([c1, c2, c3]) {
                    sum = sum + (q * c).double();
                }
            }
            Letter::C | Letter::S => {
                // ∑_{k ≥ 0} q^(k (k + 1)) aₖ (DLMF 20.2.2), where
                // aₖ = cos((2k + 1)ζ) / cos ζ = 2 cₖ - aₖ₋₁.
                let mut a = one;
                for (q, c) in self.pronics.into_iter().zip([c1, c2, c3]) {
                    a = c.double() - a;
                    sum = sum + q * a;
                }
            }
        }

        // The remainder is the sum of the terms for k ≥ 4. Since |cₖ| ≤ w^k, |aₖ| ≤ (2k + 1) w^k,
        // and |q| ≤ 1/8, the k-th terms of both series are bounded by 2 |q|^(k²) w^k,
        // and their partial derivatives with respect to ζ and q by 2 k² |q|^(k² - 1) w^k.
        // Since |q|² w ≤ 1, these bounds decrease by a factor of more than 1000
        // as k increases by 1.
        let q3 = q * q.sqr();
        let q11_w4 = qw.sqr().sqr() * q * q3.sqr();
        let dx = zeta_derivative.abs() + self.squares[0].derivative.abs();
        Some(
            sum + Jet::new(
                Complex::square(point(3.0) * q11_w4 * q * q.sqr().sqr()),
                Complex::square(point(33.0) * q11_w4 * q.sqr().sqr() * dx),
            ),
        )
    }
}

/// The quantities determined by the parameter m.
///
/// pq(z | m) is a constant multiple of p'q'(λ z | μ), where p' and q' are p and q with two of
/// the letters exchanged, and μ is chosen such that |μ| ≤ 3/2 and Re μ ≤ 1/2 at the midpoint of m.
/// The nome q = exp(i π τ) for μ, where τ = i K(1 - μ) / K(μ), is at most 0.09 in absolute value
/// there, while [`Nome::theta`] requires |q| ≤ 1/8. p'q'(λ z | μ) is a constant multiple of
/// the quotient of the theta functions with the letters p' and q' at ζ = ω z,
/// where ω = λ / θ₃(0, q)² (DLMF 22.2.2–22.2.6).
struct Parameter {
    /// i π τ / 2 = ln(q) / 2, or [`None`] if q can be 0.
    half_ln_q: Option<Jet>,
    nome: Nome,
    omega: Jet,
    /// exp(i π τ / 2), if `half_ln_q` is not [`None`].
    sqrt_q: Jet,
    /// The letters exchanged in p and q, which are the same if p' = p and q' = q.
    exchanged: (Letter, Letter),
    /// The coefficients of the functions [`Nome::theta`] for the letters C, D, N, and S
    /// after the exchange, such that pq(z | m) is the quotient of the products
    /// multiplied by [`Trigonometric::quotient`].
    weights: [Jet; 4],
}

impl Parameter {
    /// Returns [`None`] if the enclosures would be too wide.
    fn new(m: Jet) -> Option<Self> {
        let one = Jet::constant(Complex::ONE);
        // 1/m is used only if |m| and |m - 1| are greater than 3/2 instead of 1,
        // since it makes the enclosures wider.
        let (a, b) = (m.value.re.mid(), m.value.im.mid());
        // `negative` is `true` if Re μ < 0 at the midpoint of m. It selects the branches of √m, √q,
        // and ln q, so that they are the same for a range of m and its midpoint.
        let (mu, lambda, exchanged, negative) = if a.hypot(b) <= 1.5 && a <= 0.5 {
            (m, one, (Letter::S, Letter::S), a < 0.0)
        } else if (a - 1.0).hypot(b) <= 1.5 {
            // DLMF Table 22.6.1
            let i = Jet::constant(Complex::I);
            (one - m, i, (Letter::C, Letter::N), a > 1.0)
        } else {
            // DLMF §22.17, which holds for either square root of m.
            let negative = a < 0.0;
            let sqrt_m = sqrt_off_cut(m, negative)?;
            (m.recip()?, sqrt_m, (Letter::C, Letter::D), negative)
        };

        // q = l + 2 l⁵ + 15 l⁹ + ⋯ (DLMF 19.5.6), where k' = √(1 - μ) and
        // l = (1 - √k') / (2 (1 + √k')) = μ / (2 (1 + k') (1 + √k')²) (DLMF 19.5.7).
        let k1 = (one - mu).sqrt()?;
        let l = mu * ((one + k1) * (one + k1.sqrt()?).sqr()).double().recip()?;
        let x = I_TWO * l.value.abs();
        // This ensures |q| ≤ 1/8, which `Nome::theta` requires.
        if x.sup() > 0.24 {
            return None;
        }
        let l4 = l.sqr().sqr();
        let mut q = Jet::constant(Complex::ZERO);
        for c in [1707.0, 150.0, 15.0, 2.0, 1.0] {
            q = q * l4 + one * point(c);
        }
        // q is a holomorphic function of l with |q| < 1 for |l| < 1/2, so by Cauchy's inequality,
        // the coefficient of lⁿ is at most 2ⁿ in absolute value. Thus the remainder
        // and its derivative with respect to l are bounded by ∑ xⁿ < 2 x²¹
        // and ∑ 2n xⁿ⁻¹ < 43 x²⁰, respectively, where n = 21, 25, 29, ….
        let x4 = x.sqr().sqr();
        let x20 = x4 * x4.sqr().sqr();
        let q = q * l
            + Jet::new(
                Complex::square(I_TWO * x20 * x),
                Complex::square(point(43.0) * x20 * l.derivative.abs()),
            );

        let nome = Nome::new(q);
        let theta_at_0 = |l| nome.theta(l, one, I_ONE, Complex::ZERO);
        // θ₂(0, q) = 2 q^(1/4) ψ.
        let psi = theta_at_0(Letter::C)?;
        let theta3 = theta_at_0(Letter::D)?;
        let theta4 = theta_at_0(Letter::N)?;
        let (half_ln_q, sqrt_q) = match sqrt_off_cut(q, negative) {
            Some(sqrt_q) => {
                let ln_q = if negative {
                    (-q).ln()? + Jet::constant(Complex::I * Interval::PI)
                } else {
                    q.ln()?
                };
                (Some(ln_q * I_ONE_HALF), sqrt_q)
            }
            _ => (None, one),
        };
        Some(Self {
            half_ln_q,
            omega: lambda * theta3.sqr().recip()?,
            sqrt_q,
            nome,
            exchanged,
            // The coefficients in cn, dn, 1, and sn for μ (DLMF 22.2.4–22.2.6), multiplied by
            // θ₃(0, q) ψ. The one in sn has the factor 1/λ, since λ = i and √m
            // in the transformations above.
            weights: [
                theta3 * theta4,
                psi * theta4,
                psi * theta3,
                theta3.sqr() * lambda.recip()?,
            ],
        })
    }

    /// Returns pq(z | m) as a function of `zeta` = ω z - n π τ / 2 and m, or [`None`]
    /// if there can be a pole or `zeta` is too wide.
    fn jacobi(&self, p: Letter, q: Letter, zeta: Jet, n: f64) -> Option<Jet> {
        use Letter::*;

        // Returns the theta function to be evaluated for the letter `l` and its coefficient.
        let factor = |l: Letter| {
            let (l1, l2) = self.exchanged;
            let l = l.exchange(l1, l2);
            let c = self.weights[l as usize];
            if n % 2.0 == 0.0 {
                return (l, c);
            }
            // DLMF 20.2.11–20.2.14, where the factor common to all the functions is omitted.
            match l {
                C => (D, c * -Complex::I),
                D => (C, c * self.sqrt_q * (Complex::I * point(-4.0))),
                N => (S, c * self.sqrt_q * point(4.0)),
                S => (N, c),
            }
        };
        let (p, a) = factor(p);
        let (q, b) = factor(q);
        let t = Trigonometric::new(zeta.value);
        let cos = zeta.compose(t.cos_double(), -t.sin() * t.cos() * point(4.0));
        let w = t.exp_double_abs_im();
        let num = a * self.nome.theta(p, cos, w, zeta.derivative)?;
        let den = b * self.nome.theta(q, cos, w, zeta.derivative)?;
        let (f, df) = t.quotient(p, q)?;
        let f = zeta.compose(f, df) * num * den.recip()?;
        // The shift by π τ changes the sign of the quotient if exactly one of the letters
        // is C or D (DLMF 20.2.6–20.2.9).
        let negated = n.rem_euclid(4.0) >= 2.0 && matches!(p, C | D) != matches!(q, C | D);
        Some(if negated { -f } else { f })
    }

    /// Returns n such that |Im(ω z - n π τ / 2)| is at most about Im(π τ) / 4.
    fn shift(&self, z: Complex) -> f64 {
        self.half_ln_q.map_or(0.0, |half_ln_q| {
            -((self.omega.value * z).im.mid() / half_ln_q.value.re.mid()).round()
        })
    }

    /// Returns ω z - n π τ / 2, or [`None`] if `n` ≠ 0 and q can be 0.
    fn zeta(&self, z: Jet, n: f64) -> Option<Jet> {
        let zeta = self.omega * z;
        if n == 0.0 {
            return Some(zeta);
        }
        Some(zeta + self.half_ln_q? * (Complex::I * point(n)))
    }
}

/// The trigonometric functions of ζ = x + i y, given sin x, cos x, sinh y, and cosh y.
struct Trigonometric {
    sin: Interval,
    cos: Interval,
    sinh: Interval,
    cosh: Interval,
}

impl Trigonometric {
    fn new(zeta: Complex) -> Self {
        Self {
            sin: sin(zeta.re),
            cos: cos(zeta.re),
            sinh: sinh(zeta.im),
            cosh: cosh(zeta.im),
        }
    }

    /// Returns the functions of π/2 - x + i y, whose sine and cosine are the complex conjugates
    /// of cos ζ and sin ζ.
    fn complement(&self) -> Self {
        Self {
            sin: self.cos,
            cos: self.sin,
            ..*self
        }
    }

    fn cos(&self) -> Complex {
        Complex::new(self.cos * self.cosh, -self.sin * self.sinh)
    }

    /// Returns cos 2ζ.
    fn cos_double(&self) -> Complex {
        let cos = I_ONE - I_TWO * self.sin.sqr();
        let cosh = I_ONE + I_TWO * self.sinh.sqr();
        Complex::new(
            cos * cosh,
            point(-4.0) * self.sin * self.cos * self.sinh * self.cosh,
        )
    }

    fn cot(&self) -> Option<Complex> {
        Some(self.complement().tan()?.conj())
    }

    fn csc(&self) -> Option<Complex> {
        Some(self.complement().sec()?.conj())
    }

    /// Returns exp(2 |y|).
    fn exp_double_abs_im(&self) -> Interval {
        (self.sinh.abs() + self.cosh).sqr()
    }

    /// Returns enclosures of p(ζ)/q(ζ) and its derivative, where c = cos, s = sin, and d = n = 1,
    /// or [`None`] if there can be a pole.
    fn quotient(&self, p: Letter, q: Letter) -> Option<(Complex, Complex)> {
        use Letter::*;
        Some(match (p, q) {
            (C, S) => (self.cot()?, -self.csc()?.sqr()),
            (S, C) => (self.tan()?, self.sec()?.sqr()),
            (C, _) => (self.cos(), -self.sin()),
            (S, _) => (self.sin(), self.cos()),
            (_, C) => {
                let sec = self.sec()?;
                (sec, sec * self.tan()?)
            }
            (_, S) => {
                let csc = self.csc()?;
                (csc, -csc * self.cot()?)
            }
            _ => (Complex::ONE, Complex::ZERO),
        })
    }

    fn sec(&self) -> Option<Complex> {
        // sec(x + i y) = sech(-y + i x).
        Some(Complex::new(
            unless_pole(self.cos, self.sinh, re_sech)?,
            self.sin * unless_pole(self.sinh, self.cos, re_recip)?,
        ))
    }

    fn sin(&self) -> Complex {
        Complex::new(self.sin * self.cosh, self.cos * self.sinh)
    }

    fn tan(&self) -> Option<Complex> {
        // tan(x + i y) = i tanh(y - i x).
        let v = unless_pole(self.sinh, self.cos, re_tanh)?;
        let [sin, cos, sinh] = [self.sin, self.cos, self.sinh].map(DecInterval::new);
        let (u, _) = im_tanh(sinh, cos, sin);
        Some(Complex::new(u.interval().unwrap(), v))
    }
}

const I_ONE_HALF: Interval = const_interval!(0.5, 0.5);

/// Returns a, b, and c such that f(z) = pq(z | m) satisfies (f')² = a + b f² + c f⁴
/// (DLMF §22.13(ii)).
fn coefficients(p: Letter, q: Letter, m: Complex) -> [Complex; 3] {
    use Letter::*;
    let one = Complex::ONE;
    let m1 = one - m;
    let b = match (p, q) {
        (S, N) | (N, S) | (C, D) | (D, C) => -(one + m),
        (S, C) | (C, S) | (D, N) | (N, D) => one + m1,
        _ => m - m1,
    };
    let c = |p, q| match (p, q) {
        (_, S) | (D, C) => one,
        (N, C) | (S, C) => m1,
        (D, N) => -one,
        (C, N) => -m,
        (S, N) | (C, D) => m,
        (N, D) => -m1,
        _ => -m * m1,
    };
    [c(q, p), b, c(p, q)]
}

/// Returns enclosures of pq(z | m) and |pq(z | m)|, or [`None`] if there can be a pole
/// or the enclosures would be too wide.
fn jacobi(p: Letter, q: Letter, z: Complex, m: Complex) -> Option<(Complex, Interval)> {
    type Key = (Letter, Letter, Complex, Complex);
    thread_local! {
        static CACHE: Cache<Key, Option<(Complex, Interval)>> =
            const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, (p, q, z, m), || jacobi_impl(p, q, z, m))
}

fn jacobi_impl(p: Letter, q: Letter, z: Complex, m: Complex) -> Option<(Complex, Interval)> {
    let (z0, m0) = (z.mid(), m.mid());
    let (dz, dm) = (z - z0, m - m0);
    let at_m0 = parameter(Jet::constant(m0))?;
    let at_m = if m == m0 {
        at_m0.clone()
    } else {
        parameter(Jet::variable(m))?
    };
    let n = at_m.shift(z);
    let zeta = at_m.zeta(Jet::constant(z), n)?;
    let zeta0 = at_m0.zeta(Jet::variable(z0), n)?;
    let mean_value_form = zeta0.value + zeta0.derivative * dz + zeta.derivative * dm;
    let zeta_value = zeta.value.intersection(mean_value_form);
    let g = at_m.jacobi(p, q, Jet::constant(zeta_value), n)?;
    let mut w = g.value;
    let mut r = w.abs();
    if z == z0 && m == m0 {
        return Some((w, r));
    }
    if let Some(f0) = at_m0.jacobi(p, q, zeta0, n) {
        // Let ζ = ω z - n π τ / 2, and let ζ₀ be its value for z₀ and m₀. With Δz = z - z₀,
        // Δm = m - m₀, and g such that f(z, m) = g(ζ, m),
        //
        //   f(z, m) - f(z₀, m₀) = (g(ζ, m₀) - g(ζ₀, m₀)) + (g(ζ, m) - g(ζ, m₀)).
        //
        // The second difference is small, since f depends on m mainly through ζ.
        // g(ζ, m₀) is equal to f(z₀ + δ, m₀), where δ = (ζ - ζ₀) / ω(m₀) = Δz + s Δm
        // and s = ∫₀¹ ∂ζ/∂m(z, m₀ + t Δm) dt / ω(m₀). Thus, with ' denoting the derivative
        // with respect to z,
        //
        //   f(z, m) = f(z₀, m₀) + f'(z₀, m₀) δ + ∫₀¹ (1 - t) f''(z₀ + t δ, m₀) dt δ²
        //             + ∫₀¹ ∂g/∂m(ζ, m₀ + t Δm) dt Δm.
        //
        // The same is true for ln f if f has no zeros, where |f| = exp(Re(ln f)).
        // With a, b, and c for m₀, (f')² = a + b f² + c f⁴, so the second derivatives
        // are f'' = b f + 2 c f³ and (ln f)'' = f''/f - (f'/f)² = c f² - a/f².
        // `g` is an enclosure of f(z₀ + t δ, m₀) = g(ζ₀ + t (ζ - ζ₀), m₀) for 0 ≤ t ≤ 1,
        // since the rectangle `zeta_value` contains both ζ₀ and ζ.
        let [a, b, c] = coefficients(p, q, m0);
        let s = zeta.derivative * zeta0.derivative.recip()?;
        let half_delta2 = (dz + s * dm).sqr() * I_ONE_HALF;
        let g2 = g.value.sqr();
        let d2f = g.value * (b + c * g2 * I_TWO);
        let df_dm = f0.derivative * s + g.derivative;
        w = w.intersection(f0.value + f0.derivative * dz + df_dm * dm + d2f * half_delta2);
        if let (Some(recip0), Some(recip)) = (f0.value.recip(), g.value.recip()) {
            let dln = recip0 * f0.derivative;
            let dln_dm = dln * s + recip * g.derivative;
            let d2ln = c * g2 - a * recip.sqr();
            let ln = dln * dz + dln_dm * dm + d2ln * half_delta2;
            r = r.intersection(f0.value.abs() * exp(ln.re));
        }
        r = r.intersection(w.abs());
    }
    Some((w, r))
}

fn parameter(m: Jet) -> Option<Rc<Parameter>> {
    thread_local! {
        static CACHE: Cache<Jet, Option<Rc<Parameter>>> = const { RefCell::new(Vec::new()) };
    }
    cached(&CACHE, m, || Parameter::new(m).map(Rc::new))
}

/// Returns i √(-`x`) if `negative` is `true` and √`x` otherwise, or [`None`] if it can be
/// discontinuous over `x`.
fn sqrt_off_cut(x: Jet, negative: bool) -> Option<Jet> {
    if negative {
        Some((-x).sqrt()? * Complex::I)
    } else {
        x.sqrt()
    }
}

/// Returns an enclosure of f(`x`, |`y`|), or [`None`] if `x` × `y` contains (0, 0);
/// see [`split_at_pole`] for `f`.
fn unless_pole(
    x: Interval,
    y: Interval,
    f: impl Fn(Interval, Interval) -> Interval,
) -> Option<Interval> {
    if x.contains(0.0) && y.contains(0.0) {
        return None;
    }
    let (z, _) = split_at_pole(DecInterval::new(x), DecInterval::new(y), f);
    Some(z.interval().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use itertools::Itertools;
    use Letter::*;

    const INF: f64 = f64::INFINITY;

    /// Returns the real part, the imaginary part, and the absolute value of pq(z | m).
    fn eval((p, q): (Letter, Letter), z: Complex, m: Complex) -> [TupperIntervalSet; 3] {
        let [x, y, a, b] =
            [z.re, z.im, m.re, m.im].map(|x| TupperIntervalSet::from(DecInterval::new(x)));
        [
            x.re_jacobi(&y, &a, &b, p, q, None),
            x.im_jacobi(&y, &a, &b, p, q, None),
            x.abs_jacobi(&y, &a, &b, p, q),
        ]
    }

    /// Evaluates in the same way as [`eval`] where pq(z | m) is defined and bounded.
    fn eval_bounded(f: (Letter, Letter), z: Complex, m: Complex) -> [Interval; 3] {
        eval(f, z, m).map(|w| {
            let w = w.into_iter().exactly_one().unwrap();
            assert_eq!(w.d, Decoration::Com, "{f:?} {z:?} {m:?}");
            w.x
        })
    }

    fn functions() -> impl Iterator<Item = (Letter, Letter)> {
        [C, D, N, S]
            .into_iter()
            .permutations(2)
            .map(|pq| (pq[0], pq[1]))
    }

    /// Returns the rectangle with the center (`x`, `y`), the width 2 `rx`, and the height 2 `ry`.
    fn rect([x, y]: [f64; 2], [rx, ry]: [f64; 2]) -> Complex {
        let side = |x: f64, r: f64| interval!(x - r, x + r).unwrap();
        Complex::new(side(x, rx), side(y, ry))
    }

    #[test]
    fn jacobi_axes() {
        // The real functions are used on the axes if m is real.
        for ((f, m), z) in functions()
            .cartesian_product([-3.0, 0.25, 0.75, 4.0])
            .cartesian_product([[1.25, 0.0], [0.0, 1.25]])
        {
            let (z, m) = (rect(z, [0.0; 2]), rect([m, 0.0], [0.0; 2]));
            let (w, r) = jacobi(f.0, f.1, z, m).unwrap();
            for (x, w) in eval(f, z, m).into_iter().zip([w.re, w.im, r]) {
                let x = x.into_iter().exactly_one().unwrap().x;
                assert!(
                    (x - w).mag() < 1e-13 * r.inf(),
                    "{f:?} {z:?} {m:?}: {x:?}, {w:?}"
                );
            }
        }

        // The two sides of a pole are told apart.
        let site = Some(Site::new(0));
        let [x, m, zero] = [
            const_dec_interval!(3.5, 4.0),
            const_dec_interval!(0.5, 0.5),
            DI_ZERO,
        ]
        .map(TupperIntervalSet::from);
        let cs = x.jacobi(&m, C, S, site);
        assert_eq!(cs.len(), 2);
        assert_eq!(x.re_jacobi(&zero, &m, &zero, C, S, site), cs);
        assert_eq!(x.im_jacobi(&zero, &m, &zero, C, S, site), &zero * &cs);
        // ns(i y | m) = -i cs(y | 1 - m).
        assert_eq!(zero.im_jacobi(&x, &m, &zero, N, S, site), -&cs);
        assert_eq!(zero.re_jacobi(&x, &m, &zero, N, S, site), &zero * &cs);

        // The same is true if an operand that is 0 can be undefined.
        for (o, len) in [
            (DecInterval::EMPTY, 0),
            (DecInterval::set_dec(I_ZERO, Decoration::Trv), 2),
        ] {
            let o = TupperIntervalSet::from(o);
            for w in [
                o.im_jacobi(&x, &m, &zero, N, S, site),
                zero.im_jacobi(&x, &m, &o, N, S, site),
                x.re_jacobi(&o, &m, &zero, C, S, site),
                x.re_jacobi(&zero, &m, &o, C, S, site),
            ] {
                assert_eq!((w.len(), w.decoration()), (len, Decoration::Trv));
            }
            let w = x.re_jacobi(&x, &o, &m, C, N, None);
            assert_eq!(w.decoration(), Decoration::Trv);
        }

        // The range over an unbounded interval is finite.
        let y = TupperIntervalSet::from(const_dec_interval!(1.0, INF));
        let cn = y.jacobi(&m, C, N, None).abs();
        assert_eq!(y.abs_jacobi(&zero, &m, &zero, C, N), cn);
        assert_eq!(zero.abs_jacobi(&y, &m, &zero, N, C), cn);
    }

    #[test]
    fn jacobi_bounds() {
        // The bounds are compared with the ranges of samples on the edges of the rectangles.
        let samples = |[x, y]: [f64; 2], r: f64| {
            (-2..=2)
                .map(|k| k as f64 / 2.0)
                .flat_map(|t| [[t, -1.0], [t, 1.0], [-1.0, t], [1.0, t]])
                .map(|[s, t]| rect([x + r * s, y + r * t], [0.0; 2]))
                .take(if r > 0.0 { usize::MAX } else { 1 })
                .collect_vec()
        };
        let cases = functions()
            .cartesian_product([[0.25, 0.5], [1.25, -0.5], [-3.0, 1.0]])
            .cartesian_product([(0.05, 0.0), (0.0, 0.001), (0.01, 0.001)])
            .map(|((f, m), r)| (f, [0.75, 1.0], m, r));
        // The points where the first derivative with respect to z is 0.
        // For m = (1 + i)/2, they are 0, K = a + i b, i K' = b + i a, and K + i K'.
        let [a, b] = [1.6959538484524712, 0.3222769785033624];
        let critical_cases = functions()
            .cartesian_product([(C, [a, b]), (D, [a + b; 2]), (N, [b, a]), (S, [0.0; 2])])
            .filter(|((p, q), (l, _))| l != p && l != q)
            .map(|(f, (_, z))| (f, z, [0.5; 2], (0.05, 0.0)));
        // For large |z|, the bounds over a range of m depend mainly on those of ζ.
        let large_cases = functions()
            .cartesian_product([
                ([5.0, 2.5], [-0.25, 0.0]),
                ([8.0, 1.0], [0.25, 0.5]),
                ([8.0, 1.0], [1.25, 0.0]),
                ([8.0, 1.0], [-3.0, 1.0]),
            ])
            .map(|(f, (z, m))| (f, z, m, (0.0, 0.005)));
        for (f, z, m, (rz, rm)) in cases.chain(critical_cases).chain(large_cases) {
            let mut ranges = [Interval::EMPTY; 3];
            for (z, m) in samples(z, rz).into_iter().cartesian_product(samples(m, rm)) {
                for (range, w) in ranges.iter_mut().zip(eval_bounded(f, z, m)) {
                    *range = range.convex_hull(point(w.mid()));
                }
            }
            let ws = eval_bounded(f, rect(z, [rz; 2]), rect(m, [rm; 2]));
            for (w, range) in ws.into_iter().zip(ranges) {
                let e = 1e-13 * range.mag();
                assert!(range.subset(w + interval!(-e, e).unwrap()));
                assert!(
                    w.wid() < 2.0 * range.wid(),
                    "{f:?} {z:?} {m:?} {rz} {rm}: {w:?}, {range:?}"
                );
            }
        }
    }

    #[test]
    fn jacobi_extreme_arguments() {
        let xs = [
            I_ZERO,
            point(5e-324),
            point(-f64::MAX),
            const_interval!(f64::MAX, INF),
            const_interval!(-1.0, INF),
            Interval::ENTIRE,
        ];
        let ms = [
            (I_ZERO, point(5e-324)),
            (I_ZERO, point(-f64::MAX)),
            (I_ZERO, const_interval!(f64::MAX, INF)),
            (I_ONE, I_ZERO),
            (I_ONE, point(5e-324)),
            (point(1.0_f64.next_down()), I_ZERO),
            (point(1.0_f64.next_up()), I_ZERO),
            (point(f64::MAX), point(f64::MAX)),
            (point(-f64::MAX), I_ONE),
            (Interval::ENTIRE, Interval::ENTIRE),
        ];
        for ((f, m), (x, y)) in functions()
            .cartesian_product(ms)
            .cartesian_product(xs.into_iter().cartesian_product(xs))
        {
            eval(f, Complex::new(x, y), Complex::new(m.0, m.1));
        }

        // sn(z | 0) = sin z, sn(z | 1) = tanh z, and sn(z | m) = sn(√m z | 1/m) / √m.
        for (z, m, re, im) in [
            (1.0, [0.0, 0.0], 1.2984575814159773, 0.6349639147847361),
            (1.0, [0.0, 1e-300], 1.2984575814159773, 0.6349639147847361),
            (1.0, [1.0, 0.0], 1.0839233273386946, 0.2717525853195117),
            (1.0, [1.0, 1e-300], 1.0839233273386946, 0.2717525853195117),
            (
                1e-150,
                [1e300, 1.0],
                1.2984575814159773e-150,
                6.34963914784736e-151,
            ),
        ] {
            let [u, v, _] = eval_bounded((S, N), rect([z, z], [0.0; 2]), rect(m, [0.0; 2]));
            assert!((u - point(re)).mag() < 1e-13 * re, "{m:?}: {u:?}");
            assert!((v - point(im)).mag() < 1e-13 * re, "{m:?}: {v:?}");
        }
    }

    #[test]
    fn jacobi_poles() {
        for f in [(C, S), (D, S), (N, S)] {
            let m = rect([0.25, 0.5], [0.05; 2]);
            let ws = eval(f, rect([0.0; 2], [0.25; 2]), m);
            let [u, v, r] = ws.map(|w| {
                let w = w.into_iter().exactly_one().unwrap();
                assert_eq!(w.d, Decoration::Trv);
                w.x
            });
            assert_eq!([u, v], [Interval::ENTIRE; 2]);
            assert!(r.inf() > 1.5 && r.sup() == INF, "{f:?}: {r:?}");
            assert!(eval(f, Complex::ZERO, m).iter().all(|w| w.is_empty()));
        }
    }

    #[test]
    fn jacobi_values() {
        // (m, z, sn(z | m), cn(z | m), dn(z | m)) for each combination of the transformation of m
        // and the value of n mod 4 in `Parameter::jacobi`.
        let values = [
            (
                [0.25, 0.5],
                [0.5, 0.75],
                [0.7048040546504034, 0.7556221127929683],
                [1.1373162465522906, -0.46826512018484795],
                [1.2488149826475399, -0.09175688820176708],
            ),
            (
                [0.25, 0.5],
                [0.5, 2.5],
                [-0.8671917590786926, -1.4062568652110297],
                [-1.6624238438743675, 0.7335640481531739],
                [-1.5893015680085258, -0.0009504897311410919],
            ),
            (
                [0.25, 0.5],
                [0.5, 4.25],
                [-0.5207854813155137, 0.6136855177488431],
                [-1.0913956878037203, -0.29283468068335355],
                [-0.8499274039573206, -0.12500800153755448],
            ),
            (
                [0.25, 0.5],
                [0.5, -2.25],
                [1.4558023210433686, -0.30175903080019295],
                [0.4026363304617324, 1.0910627387522116],
                [-0.6518936849427901, 0.6093786550450014],
            ),
            (
                [1.25, -0.5],
                [0.5, 0.75],
                [0.699844232862815, 0.5482916282100713],
                [0.9816505607984437, -0.39089137138339364],
                [0.8137248842400825, -0.5313329672097625],
            ),
            (
                [1.25, -0.5],
                [0.5, 4.25],
                [1.1628684540111993, 0.23778938208695174],
                [-0.4070722612916311, 0.6792842387500128],
                [-0.022934327366384056, 0.9469386560785542],
            ),
            (
                [1.25, -0.5],
                [3.5, 0.75],
                [-0.4015277098688084, 0.381571847004718],
                [1.0038265618718347, 0.15262763080558667],
                [-1.0800084487224042, -0.18094436614863338],
            ),
            (
                [1.25, -0.5],
                [-2.75, 4.25],
                [-0.8202470214008053, 0.11187135363917383],
                [0.6024218125598447, 0.15232208178632778],
                [-0.6656311894555299, -0.42031560310457794],
            ),
            (
                [-3.0, 1.0],
                [0.5, -2.25],
                [-0.1616438396305985, 0.5372581811155799],
                [1.12626079118711, 0.07710867318477575],
                [-0.3874250391704222, 0.33367645761792475],
            ),
            (
                [-3.0, 1.0],
                [0.5, 0.75],
                [0.16357834106876967, 1.0942129955959559],
                [1.478243954771944, -0.12108254934354798],
                [0.6917227284025275, 1.6223852372326615],
            ),
            (
                [-3.0, 1.0],
                [1.25, 4.25],
                [0.0728220961972933, -0.6675824320905531],
                [-1.2008339656241511, -0.040484158077634856],
                [-0.11321389001699309, -0.6566099503476419],
            ),
            (
                [-3.0, 1.0],
                [3.5, 0.75],
                [-0.8359449721890234, 0.6995201463123787],
                [1.0493229666720219, 0.5572739450365397],
                [1.4500271161351508, -1.2820579751879795],
            ),
        ];
        for (f, (m, z, sn, cn, dn)) in functions().cartesian_product(values) {
            let [p, q] = [f.0, f.1].map(|l| match l {
                C => cn,
                D => dn,
                N => [1.0, 0.0],
                S => sn,
            });
            let expected = rect(p, [0.0; 2]) * rect(q, [0.0; 2]).recip().unwrap();
            let r = expected.abs();
            let ws = eval_bounded(f, rect(z, [0.0; 2]), rect(m, [0.0; 2]));
            for (w, expected) in ws.into_iter().zip([expected.re, expected.im, r]) {
                assert!(
                    (w - expected).mag() < 1e-13 * r.inf(),
                    "{f:?} {m:?} {z:?}: {w:?}"
                );
            }
        }
    }

    #[test]
    fn theta_remainder() {
        // θ₃(ζ, q) and ∂θ₃(ζ, q)/∂q for q = 1/8 and exp(2 |Im ζ|) = 16.
        let nome = Nome::new(Jet::variable(Complex::new(point(0.125), I_ZERO)));
        let cos = Jet::constant(Complex::new(point(8.03125), I_ZERO));
        let theta = nome.theta(D, cos, point(16.0), Complex::ZERO).unwrap();
        let term = |k: i32, n: i32| (16f64.powi(k) + 16f64.powi(-k)) * 0.125f64.powi(n);
        let value = 1.0 + (1..8).map(|k| term(k, k * k)).sum::<f64>();
        let derivative = (1..8)
            .map(|k| (k * k) as f64 * term(k, k * k - 1))
            .sum::<f64>();
        assert!(theta.value.re.contains(value));
        assert!(theta.derivative.re.contains(derivative));
    }
}
