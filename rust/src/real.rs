use crate::{
    ast::{
        BinaryComplexOp, ComplexPart, JacobiLetter, QuaternaryComplexOp, SenaryComplexOp,
        TernaryComplexOp, UndefinedDomain,
    },
    interval_set::{TupperInterval, TupperIntervalSet},
    rational_ops, Ternary,
};
use inari::{const_interval, DecInterval, Decoration, Interval};
use rug::Rational;
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RealUnit {
    One,
    Pi,
}

/// Stores the value of an AST node of kind [`ExprKind::Constant`].
/// Values that are elements of ℚ ∪ π ℚ can be represented exactly.
///
/// [`ExprKind::Constant`]: crate::ast::ExprKind::Constant
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Real {
    x: TupperIntervalSet,
    q: Option<(Rational, RealUnit)>,
}

fn interval_set(x: Interval) -> TupperIntervalSet {
    // Always decorate with `Decoration::Dac` to avoid that, for example,
    // `Real::zero().floor().interval().decoration()` results in `Decoration::Com`,
    // which should actually be `Decoration::Dac`.
    TupperIntervalSet::from(DecInterval::set_dec(x, Decoration::Dac))
}

impl Real {
    /// Returns a [`Real`] representing 0, exactly.
    pub fn zero() -> Self {
        Self {
            x: interval_set(const_interval!(0.0, 0.0)),
            q: Some((Rational::new(), RealUnit::One)),
        }
    }

    /// Returns a [`Real`] representing 1, exactly.
    pub fn one() -> Self {
        Self {
            x: interval_set(const_interval!(1.0, 1.0)),
            q: Some((Rational::from(1), RealUnit::One)),
        }
    }

    /// Returns a [`Real`] representing π, exactly.
    pub fn pi() -> Self {
        Self {
            x: interval_set(Interval::PI),
            q: Some((Rational::from(1), RealUnit::Pi)),
        }
    }

    /// Returns a [`Real`] representing 2π, exactly.
    pub fn tau() -> Self {
        Self {
            x: interval_set(Interval::TAU),
            q: Some((Rational::from(2), RealUnit::Pi)),
        }
    }

    /// Returns a [`Real`] representing ¿, an undefined value.
    pub fn undefined() -> Self {
        Self {
            x: TupperIntervalSet::new(),
            q: None,
        }
    }

    /// Returns an enclosure of the value.
    pub fn interval_set(&self) -> &TupperIntervalSet {
        &self.x
    }

    /// Returns the value as [`Rational`] if the representation is exact.
    pub fn rational(&self) -> Option<&Rational> {
        match &self.q {
            Some((q, RealUnit::One)) => Some(q),
            Some((q, RealUnit::Pi)) if q.is_zero() => Some(q),
            _ => None,
        }
    }

    /// Returns the value as [`Rational`] multiple of π if the representation is exact.
    pub fn rational_pi(&self) -> Option<&Rational> {
        match &self.q {
            Some((q, RealUnit::Pi)) => Some(q),
            Some((q, RealUnit::One)) if q.is_zero() => Some(q),
            _ => None,
        }
    }

    /// Returns `true` if the value is exact, i.e., whether it is equal to another value
    /// with the same representation can be decided.
    ///
    /// A value is exact if it is represented as an element of ℚ ∪ π ℚ, or if it is undefined (¿).
    /// Exact values with the same representation are equal, except for ¿:
    /// any equation with ¿ on either side is false, thus ¿ = ¿ is false.
    /// Of any other value, only an enclosure is known, which distinct values can share.
    pub fn is_exact(&self) -> bool {
        self.q.is_some() || self.x.is_empty()
    }

    /// Returns whether the value is an integer.
    pub fn is_integer(&self) -> Ternary {
        match &self.q {
            Some((q, RealUnit::One)) => q.is_integer().into(),
            Some((q, RealUnit::Pi)) => q.is_zero().into(),
            None => {
                let can_be_integer = self.x.iter().any(|x| x.x.inf() <= x.x.sup().floor());
                (false, can_be_integer).into()
            }
        }
    }

    /// Returns the value as [`f64`] if the representation is exact.
    pub fn to_f64(&self) -> Option<f64> {
        self.x.to_f64()
    }
}

impl Default for Real {
    fn default() -> Self {
        Self::zero()
    }
}

impl From<DecInterval> for Real {
    fn from(x: DecInterval) -> Self {
        let x = TupperIntervalSet::from(x);
        Self::from(x)
    }
}

impl From<Rational> for Real {
    fn from(q: Rational) -> Self {
        Self {
            x: interval_set(rational_ops::to_interval(&q)),
            q: Some((q, RealUnit::One)),
        }
    }
}

impl From<(Rational, RealUnit)> for Real {
    fn from((q, unit): (Rational, RealUnit)) -> Self {
        if q.is_zero() {
            return Self::zero();
        }

        Self {
            x: match unit {
                RealUnit::One => interval_set(rational_ops::to_interval(&q)),
                RealUnit::Pi => interval_set(rational_ops::to_interval(&q) * Interval::PI),
            },
            q: Some((q, unit)),
        }
    }
}

impl From<TupperIntervalSet> for Real {
    fn from(x: TupperIntervalSet) -> Self {
        let q = x
            .to_f64()
            .and_then(Rational::from_f64)
            .map(|q| (q, RealUnit::One));
        Self { x, q }
    }
}

macro_rules! impl_op {
    ($op:ident($x:ident)) => {
        impl_op!($op($x), $x.$op());
    };

    ($op:ident($x:ident), $y:expr) => {
        pub fn $op(self) -> Self {
            let $x = self.x;
            $y.into()
        }
    };

    ($op:ident($x:ident), $y:expr, $y_q:expr, $y_q_pi:expr) => {
        pub fn $op(self) -> Self {
            let y_q = match self.q {
                Some(($x, RealUnit::One)) => $y_q.map(|q| (q, RealUnit::One)),
                Some(($x, RealUnit::Pi)) => $y_q_pi.map(|q| (q, RealUnit::Pi)),
                _ => None,
            };
            if let Some(y_q) = y_q {
                y_q.into()
            } else {
                let $x = self.x;
                $y.into()
            }
        }
    };

    ($op:ident($x:ident, $y:ident)) => {
        impl_op!($op($x, $y), $x.$op(&$y));
    };

    ($op:ident($x:ident, $y:ident), $z:expr) => {
        pub fn $op(self, rhs: Self) -> Self {
            let $x = self.x;
            let $y = rhs.x;
            $z.into()
        }
    };

    ($op:ident($x:ident, $y:ident), $z:expr, $z_q:expr, $z_q_pi:expr) => {
        pub fn $op(self, rhs: Self) -> Self {
            let z_q = match (self.q, rhs.q) {
                (Some(($x, RealUnit::One)), Some(($y, RealUnit::One))) => {
                    $z_q.map(|q| (q, RealUnit::One))
                }
                (Some(($x, RealUnit::Pi)), Some(($y, RealUnit::Pi))) => {
                    $z_q_pi.map(|q| (q, RealUnit::Pi))
                }
                _ => None,
            };
            if let Some(z_q) = z_q {
                z_q.into()
            } else {
                let $x = self.x;
                let $y = rhs.x;
                $z.into()
            }
        }
    };

    ($op:ident($x:ident, $y:ident, $z:ident)) => {
        impl_op!($op($x, $y, $z), $x.$op(&$y, &$z));
    };

    ($op:ident($x:ident, $y:ident, $z:ident), $result:expr) => {
        pub fn $op(self, $y: Self, $z: Self) -> Self {
            let $x = self.x;
            let $y = $y.x;
            let $z = $z.x;
            $result.into()
        }
    };
}

#[allow(unused_variables)]
impl Real {
    impl_op!(abs(x), x.abs(), Some(x.abs()), Some(x.abs()));

    pub fn acos(self) -> Self {
        let y_q = match self.q {
            Some((x, RealUnit::One)) => rational_ops::acos_pi(x).map(|q| (q, RealUnit::Pi)),
            _ => None,
        };
        if let Some(y_q) = y_q {
            y_q.into()
        } else {
            let x = self.x;
            x.acos().into()
        }
    }

    impl_op!(acosh(x));

    pub fn add(self, rhs: Self) -> Self {
        let z_q = match (self.q, rhs.q) {
            (Some((x, x_unit)), Some((y, y_unit))) if x_unit == y_unit => Some((x + y, x_unit)),
            (Some((x, _)), y_q) | (y_q, Some((x, _))) if x.is_zero() => y_q,
            _ => None,
        };
        if let Some(z_q) = z_q {
            z_q.into()
        } else {
            let x = self.x;
            let y = rhs.x;
            (&x + &y).into()
        }
    }

    impl_op!(airy_ai(x));
    impl_op!(airy_ai_prime(x));
    impl_op!(airy_bi(x));
    impl_op!(airy_bi_prime(x));

    pub fn asin(self) -> Self {
        let y_q = match self.q {
            Some((x, RealUnit::One)) => rational_ops::asin_pi(x).map(|q| (q, RealUnit::Pi)),
            _ => None,
        };
        if let Some(y_q) = y_q {
            y_q.into()
        } else {
            let x = self.x;
            x.asin().into()
        }
    }

    impl_op!(asinh(x));

    pub fn atan(self) -> Self {
        let y_q = match self.q {
            Some((x, RealUnit::One)) => rational_ops::atan_pi(x).map(|q| (q, RealUnit::Pi)),
            _ => None,
        };
        if let Some(y_q) = y_q {
            y_q.into()
        } else {
            let x = self.x;
            x.atan().into()
        }
    }

    impl_op!(atanh(x));
    impl_op!(atan2(y, x), y.atan2(&x, None));

    pub fn bessel_i(self, x: Self) -> Self {
        self.bessel_ij(x, QuaternaryComplexOp::BesselI, TupperIntervalSet::bessel_i)
    }

    pub fn bessel_j(self, x: Self) -> Self {
        self.bessel_ij(x, QuaternaryComplexOp::BesselJ, TupperIntervalSet::bessel_j)
    }

    impl_op!(bessel_k(n, x));
    impl_op!(bessel_y(n, x));
    impl_op!(beta(a, b), a.beta(&b, None));
    impl_op!(beta_inc(x, a, b));
    impl_op!(beta_inc_regularized(x, a, b));
    impl_op!(boole_eq_zero(x), x.boole_eq_zero(None));
    impl_op!(boole_le_zero(x), x.boole_le_zero(None));
    impl_op!(boole_lt_zero(x), x.boole_lt_zero(None));
    impl_op!(ceil(x), x.ceil(None), Some(x.ceil()), None);
    impl_op!(chi(x));
    impl_op!(ci(x));

    pub fn cos(self) -> Self {
        let y_q = match self.q {
            Some((x, RealUnit::Pi)) => rational_ops::cos_pi(x).map(|q| (q, RealUnit::One)),
            _ => None,
        };
        if let Some(y_q) = y_q {
            y_q.into()
        } else {
            let x = self.x;
            x.cos().into()
        }
    }

    impl_op!(cosh(x));

    pub fn cot(self) -> Self {
        let y_q = match self.q {
            Some((x, RealUnit::Pi)) => {
                if x.is_integer() {
                    // x π is a pole of cot.
                    return Self::undefined();
                }
                // cot(x π) = tan((1/2 - x) π).
                rational_ops::tan_pi(Rational::from((1, 2)) - x).map(|q| (q, RealUnit::One))
            }
            _ => None,
        };
        if let Some(y_q) = y_q {
            y_q.into()
        } else {
            let x = self.x;
            x.cot(None).into()
        }
    }

    impl_op!(digamma(x), x.digamma(None));

    pub fn div(self, rhs: Self) -> Self {
        let z_q = match (self.q, rhs.q) {
            (Some((x, x_unit)), Some((y, y_unit))) if x_unit == y_unit => {
                rational_ops::div(x, y).map(|q| (q, RealUnit::One))
            }
            (Some((x, RealUnit::Pi)), Some((y, RealUnit::One))) => {
                rational_ops::div(x, y).map(|q| (q, RealUnit::Pi))
            }
            _ => None,
        };
        if let Some(z_q) = z_q {
            z_q.into()
        } else {
            let x = self.x;
            let y = rhs.x;
            x.div(&y, None).into()
        }
    }

    impl_op!(ei(x));
    impl_op!(elliptic_e(x));
    impl_op!(elliptic_e_inc(phi, m));
    impl_op!(elliptic_f_inc(phi, m));
    impl_op!(elliptic_k(x));
    impl_op!(elliptic_pi(n, m));
    impl_op!(elliptic_pi_inc(n, phi, m));
    impl_op!(erf(x));
    impl_op!(erfc(x));
    impl_op!(erfi(x));
    impl_op!(exp(x));

    pub fn exp_integral_e(self, x: Self) -> Self {
        // If n = 0, -1, -2, …, Eₙ(x) is defined for x < 0 as well.
        let is_integer = self.is_integer();
        if is_integer.certainly_false()
            || self.x.iter().all(|n| n.x.inf() > 0.0)
            || x.x.iter().all(|x| x.x.inf() > 0.0)
        {
            return self.x.exp_integral_e(&x.x).into();
        }
        let [y, b] = [Self::zero(), Self::zero()];
        let z = self.part4(y, x, b, ComplexPart::Re, QuaternaryComplexOp::ExpIntegralE);
        if is_integer.certainly_true() {
            z
        } else {
            z.or_undefined()
        }
    }

    impl_op!(floor(x), x.floor(None), Some(x.floor()), None);
    impl_op!(fresnel_c(x));
    impl_op!(fresnel_s(x));
    impl_op!(gamma(x), x.gamma(None));

    pub fn gamma_inc(self, x: Self) -> Self {
        self.gamma_inc_impl(
            x,
            QuaternaryComplexOp::GammaInc,
            TupperIntervalSet::gamma_inc,
        )
    }

    pub fn gamma_inc_lower(self, x: Self) -> Self {
        self.gamma_inc_impl(
            x,
            QuaternaryComplexOp::GammaIncLower,
            TupperIntervalSet::gamma_inc_lower,
        )
    }

    pub fn gamma_inc_lower_regularized(self, x: Self) -> Self {
        self.gamma_inc_impl(
            x,
            QuaternaryComplexOp::GammaIncLowerRegularized,
            TupperIntervalSet::gamma_inc_lower_regularized,
        )
    }

    pub fn gamma_inc_regularized(self, x: Self) -> Self {
        self.gamma_inc_impl(
            x,
            QuaternaryComplexOp::GammaIncRegularized,
            TupperIntervalSet::gamma_inc_regularized,
        )
    }

    impl_op!(gcd(x, y), x.gcd(&y, None), rational_ops::gcd(x, y), None);

    pub fn hurwitz_zeta(self, a: Self) -> Self {
        // If s is an integer, ζ(s, a) is defined for a < 0 as well.
        let is_integer = self.is_integer();
        if is_integer.certainly_false() || a.x.iter().all(|a| a.x.inf() > 0.0) {
            return self.x.hurwitz_zeta(&a.x, None).into();
        }
        let [y, b] = [Self::zero(), Self::zero()];
        let z = self.part4(y, a, b, ComplexPart::Re, QuaternaryComplexOp::HurwitzZeta);
        if is_integer.certainly_true() {
            z
        } else {
            z.or_undefined()
        }
    }

    impl_op!(
        hypot(x, y),
        x.hypot(&y),
        rational_ops::hypot(x, y),
        rational_ops::hypot(x, y)
    );
    impl_op!(if_then_else(cond, t, f));

    impl_op!(inverse_erf(x));
    impl_op!(inverse_erfc(x));
    impl_op!(inverse_beta_inc_regularized(y, a, b));
    impl_op!(inverse_gamma_inc_lower_regularized(a, y));
    impl_op!(inverse_gamma_inc_regularized(a, y));
    impl_op!(inverse_jacobi_cd(x, m));
    impl_op!(inverse_jacobi_cn(x, m));
    impl_op!(inverse_jacobi_dn(x, m));
    impl_op!(inverse_jacobi_sc(x, m));
    impl_op!(inverse_jacobi_sd(x, m));
    impl_op!(inverse_jacobi_sn(x, m));

    pub fn jacobi(self, m: Self, p: JacobiLetter, q: JacobiLetter) -> Self {
        self.x.jacobi(&m.x, p, q, None).into()
    }

    impl_op!(
        intersect(x, y),
        x.intersect(&y),
        (x == y).then_some(x),
        (x == y).then_some(x)
    );
    impl_op!(lambert_w(k, x));
    impl_op!(lcm(x, y), x.lcm(&y, None), rational_ops::lcm(x, y), None);
    impl_op!(li(x));
    impl_op!(ln(x));
    impl_op!(ln_gamma(x));
    impl_op!(log(x, b), x.log(&b, None));
    impl_op!(
        max(x, y),
        x.max(&y),
        rational_ops::max(x, y),
        rational_ops::max(x, y)
    );
    impl_op!(
        min(x, y),
        x.min(&y),
        rational_ops::min(x, y),
        rational_ops::min(x, y)
    );
    impl_op!(
        modulo(x, y),
        x.modulo(&y, None),
        rational_ops::modulo(x, y),
        rational_ops::modulo(x, y)
    );
    impl_op!(
        modulo_centered(x, y),
        x.modulo_centered(&y, None),
        rational_ops::modulo_centered(x, y),
        rational_ops::modulo_centered(x, y)
    );

    pub fn mul(self, rhs: Self) -> Self {
        let z_q = match (self.q, rhs.q) {
            (Some((x, RealUnit::One)), Some((y, RealUnit::One))) => Some((x * y, RealUnit::One)),
            (Some((x, RealUnit::One)), Some((y, RealUnit::Pi)))
            | (Some((x, RealUnit::Pi)), Some((y, RealUnit::One))) => Some((x * y, RealUnit::Pi)),
            _ => None,
        };
        if let Some(z_q) = z_q {
            z_q.into()
        } else {
            let x = self.x;
            let y = rhs.x;
            (&x * &y).into()
        }
    }

    impl_op!(neg(x), -&x, Some(-x), Some(-x));

    /// Returns the value marked as possibly undefined.
    pub fn or_undefined(self) -> Self {
        self.x
            .iter()
            .map(|&x| TupperInterval {
                d: Decoration::Trv,
                ..x
            })
            .collect::<TupperIntervalSet>()
            .into()
    }

    pub fn part2(self, y: Self, part: ComplexPart, f: BinaryComplexOp) -> Self {
        self.x.part2(&y.x, part, f, None).into()
    }

    pub fn part3(self, p: Self, q: Self, part: ComplexPart, f: TernaryComplexOp) -> Self {
        self.x.part3(&p.x, &q.x, part, f, None).into()
    }

    pub fn part4(
        self,
        y: Self,
        a: Self,
        b: Self,
        part: ComplexPart,
        f: QuaternaryComplexOp,
    ) -> Self {
        self.x.part4(&y.x, &a.x, &b.x, part, f, None).into()
    }

    pub fn part6(xs: [Self; 6], part: ComplexPart, f: SenaryComplexOp) -> Self {
        TupperIntervalSet::part6(xs.each_ref().map(|x| &x.x), part, f, None).into()
    }

    impl_op!(polygamma(n, x), n.polygamma(&x, None));

    pub fn polylog(self, x: Self) -> Self {
        // If n = 0, -1, -2, …, Liₙ(x) is defined for x > 1 as well.
        let is_integer = self.is_integer();
        if is_integer.certainly_false()
            || self.x.iter().all(|n| n.x.inf() > 0.0)
            || x.x.iter().all(|x| x.x.sup() <= 1.0)
        {
            return self.x.polylog(&x.x).into();
        }
        let [y, b] = [Self::zero(), Self::zero()];
        let z = self.part4(y, x, b, ComplexPart::Re, QuaternaryComplexOp::PolyLog);
        if is_integer.certainly_true() {
            z
        } else {
            z.or_undefined()
        }
    }

    pub fn pow(self, rhs: Self) -> Self {
        self.pow_impl(rhs, false)
    }

    pub fn pow_rational(self, rhs: Self) -> Self {
        self.pow_impl(rhs, true)
    }

    /// Evaluates Iₙ(x) or Jₙ(x), where n is `self`, and `f_real` is the function for real
    /// operands.
    fn bessel_ij(
        self,
        x: Self,
        f: QuaternaryComplexOp,
        f_real: fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet,
    ) -> Self {
        // They are defined for x < 0 only if n is an integer, and for x = 0 if n is an integer
        // or n > 0.
        let is_integer = self.is_integer();
        let is_positive = self.x.iter().all(|n| n.x.inf() > 0.0);
        let is_nonnegative = x.x.iter().all(|x| x.x.inf() >= 0.0);
        let is_nonzero = x.x.iter().all(|x| !x.x.contains(0.0));
        if is_integer.certainly_false() || is_nonnegative && (is_positive || is_nonzero) {
            return f_real(&self.x, &x.x).into();
        }
        let [y, b] = [Self::zero(), Self::zero()];
        let z = self.part4(y, x, b, ComplexPart::Re, f);
        if is_integer.certainly_true() {
            z
        } else {
            z.or_undefined()
        }
    }

    /// Evaluates f(a, x), where a is `self`, f is one of the incomplete gamma functions,
    /// and `f_real` is the function for real operands.
    fn gamma_inc_impl(
        self,
        x: Self,
        f: QuaternaryComplexOp,
        f_real: fn(&TupperIntervalSet, &TupperIntervalSet) -> TupperIntervalSet,
    ) -> Self {
        use QuaternaryComplexOp::*;
        // P(a, x) and Q(a, x) are defined for x < 0 only if a is an integer,
        // and Γ(a, x) and γ(a, x) only if a is a positive integer.
        let is_integer = self.is_integer();
        let is_nonpositive = self.x.iter().all(|a| a.x.sup() <= 0.0);
        if is_integer.certainly_false()
            || matches!(f, GammaInc | GammaIncLower) && is_nonpositive
            || x.x.iter().all(|x| x.x.inf() >= 0.0)
        {
            return f_real(&self.x, &x.x).into();
        }
        let [y, b] = [Self::zero(), Self::zero()];
        let z = self.part4(y, x, b, ComplexPart::Re, f);
        if is_integer.certainly_true() {
            z
        } else {
            z.or_undefined()
        }
    }

    /// Returns x^^y if `rational` is `true`; otherwise, x^y.
    fn pow_impl(self, rhs: Self, rational: bool) -> Self {
        if let (Some(x), Some(y)) = (self.rational(), rhs.rational()) {
            let z = if rational {
                rational_ops::pow_rational(x.clone(), y.clone())
            } else {
                rational_ops::pow(x.clone(), y.clone())
            };
            if let Some(z) = z {
                return z.into();
            }
        }

        let x = self.x;
        if let Some(y) = rhs.rational() {
            if let (Some(p), Some(q)) = (y.numer().to_i32(), y.denom().to_u32()) {
                let nonnegative = x.iter().all(|x| x.x.inf() >= 0.0);
                if q != 1 && p.unsigned_abs() >= q && nonnegative {
                    // For x ≥ 0, where x^^(p/q) = x^(p/q), evaluate it as x^n (x^(1/q))^r,
                    // where p = n q + r and |r| < q, as `post_transform` does for a leaf x.
                    let (n, r) = (p.unsigned_abs() / q, p.unsigned_abs() % q);
                    let z = &x.pown(n as i32, None) * &x.rootn(q).pown(r as i32, None);
                    return if p < 0 { z.recip(None) } else { z }.into();
                }
                // Evaluate x^(p/q) as (x^(1/q))^p, in the same way as `PowRational` is evaluated.
                // x^(p/q) and x^^(p/q) are the same unless x < 0 and q is odd and greater than 1.
                if rational || q == 1 || q % 2 == 0 || nonnegative {
                    let root = if q == 1 { x } else { x.rootn(q) };
                    return root.pown(p, None).into();
                }
            }
        }

        let y = &rhs.x;
        if rational {
            // Same as `post_transform`.
            if rhs.rational_pi().is_some_and(|q| *q != 0) {
                // x^^y = x^y since y is irrational.
                return x.pow(y, None).into();
            }
            if let Some(q) = rhs.rational() {
                if q.denom().is_even() {
                    // x^^q = x^q.
                    return x.pow(y, None).into();
                } else if q.numer().is_even() {
                    // x^^q = |x|^q.
                    return x.abs().pow(y, None).into();
                }
            }
            x.pow_rational(y, None).into()
        } else {
            x.pow(y, None).into()
        }
    }

    pub fn ranked_max(xs: Vec<Real>, n: Real) -> Self {
        TupperIntervalSet::ranked_max(&xs.iter().map(|x| &x.x).collect::<Vec<_>>(), &n.x, None)
            .into()
    }

    pub fn ranked_min(xs: Vec<Real>, n: Real) -> Self {
        TupperIntervalSet::ranked_min(&xs.iter().map(|x| &x.x).collect::<Vec<_>>(), &n.x, None)
            .into()
    }

    impl_op!(
        re_recip(x, y),
        x.re_recip(&y, None),
        rational_ops::re_recip(x, y),
        None
    );
    impl_op!(re_sign_nonnegative(x, y), x.re_sign_nonnegative(&y, None));

    pub fn root(xs: Vec<Real>, k: Real) -> Self {
        TupperIntervalSet::root(&xs.iter().map(|x| &x.x).collect::<Vec<_>>(), &k.x, None).into()
    }

    impl_op!(shi(x));
    impl_op!(si(x));

    pub fn sin(self) -> Self {
        let y_q = match self.q {
            Some((x, RealUnit::Pi)) => rational_ops::sin_pi(x).map(|q| (q, RealUnit::One)),
            _ => None,
        };
        if let Some(y_q) = y_q {
            y_q.into()
        } else {
            let x = self.x;
            x.sin().into()
        }
    }

    impl_op!(sinc(x));
    impl_op!(sinh(x));

    pub fn sub(self, rhs: Self) -> Self {
        let z_q = match (self.q, rhs.q) {
            (Some((x, x_unit)), Some((y, y_unit))) if x_unit == y_unit => Some((x - y, x_unit)),
            (Some((x, _)), Some((y, unit))) if x.is_zero() => Some((-y, unit)),
            (x_q, Some((y, _))) if y.is_zero() => x_q,
            _ => None,
        };
        if let Some(z_q) = z_q {
            z_q.into()
        } else {
            let x = self.x;
            let y = rhs.x;
            (&x - &y).into()
        }
    }

    pub fn tan(self) -> Self {
        let y_q = match self.q {
            Some((x, RealUnit::Pi)) => {
                let two_x = Rational::from(2 * &x);
                if two_x.is_integer() && two_x.numer().is_odd() {
                    // x π is a pole of tan.
                    return Self::undefined();
                }
                rational_ops::tan_pi(x).map(|q| (q, RealUnit::One))
            }
            _ => None,
        };
        if let Some(y_q) = y_q {
            y_q.into()
        } else {
            let x = self.x;
            x.tan(None).into()
        }
    }

    impl_op!(tanh(x));

    pub fn undefined_for(self, u: UndefinedDomain) -> Self {
        match self.q {
            Some((q, unit)) if !(u.below_0 && q < 0 || u.at_0 && q == 0) => (q, unit).into(),
            _ => self.x.undefined_for(u).into(),
        }
    }

    impl_op!(zeta(x));
}

impl Neg for Real {
    type Output = Self;

    fn neg(self) -> Self::Output {
        self.neg()
    }
}

impl Add for Real {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        self.add(rhs)
    }
}

impl Sub for Real {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self.sub(rhs)
    }
}

impl Mul for Real {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        self.mul(rhs)
    }
}

impl Div for Real {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        self.div(rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inari::{const_dec_interval, const_interval};

    #[test]
    fn integer_orders() {
        let real = |p: i32, q: u32| Real::from(Rational::from((p, q)));
        let inexact = |n: i32| real(n, 1).exp().ln();
        let test = |y: Real, expected: f64, dec: Decoration| {
            let y = y.interval_set();
            assert!(y.iter().any(|y| y.x.contains(expected)), "{y:?}");
            assert_eq!(y.decoration(), dec);
        };
        // E₋₁(-2) = -e²/4.
        let e = -1.8472640247326626;
        test(real(-1, 1).exp_integral_e(real(-2, 1)), e, Decoration::Dac);
        test(inexact(-1).exp_integral_e(real(-2, 1)), e, Decoration::Trv);
        // ζ(2, -1/2) = π²/2 + 4.
        let zeta = 8.934802200544679;
        test(real(2, 1).hurwitz_zeta(real(-1, 2)), zeta, Decoration::Dac);
        test(inexact(2).hurwitz_zeta(real(-1, 2)), zeta, Decoration::Trv);
        // J₁(-2) = -J₁(2).
        let j = -0.5767248077568734;
        test(real(1, 1).bessel_j(real(-2, 1)), j, Decoration::Dac);
        test(inexact(1).bessel_j(real(-2, 1)), j, Decoration::Trv);
        let i = -1.590636854637329;
        test(real(1, 1).bessel_i(real(-2, 1)), i, Decoration::Dac);
        test(real(-2, 1).polylog(real(3, 1)), -1.5, Decoration::Dac);
        test(inexact(-2).polylog(real(3, 1)), -1.5, Decoration::Trv);
        // Γ(2, -2) = -e², γ(2, -2) = 1 + e², P(-1, -2) = 1, and Q(3, -2) = e².
        let e2 = 7.38905609893065;
        test(real(2, 1).gamma_inc(real(-2, 1)), -e2, Decoration::Dac);
        test(inexact(2).gamma_inc(real(-2, 1)), -e2, Decoration::Trv);
        let x = real(-2, 1);
        test(
            real(2, 1).gamma_inc_lower(x),
            8.38905609893065,
            Decoration::Dac,
        );
        let x = real(-2, 1);
        test(
            real(-1, 1).gamma_inc_lower_regularized(x),
            1.0,
            Decoration::Dac,
        );
        let x = real(-2, 1);
        test(real(3, 1).gamma_inc_regularized(x), e2, Decoration::Dac);
        // E₋₁(1), Γ(2, 0), J₂(0), ζ(2, 1/2), and Li₋₂(1/2) are defined even if the orders are not
        // integers.
        test(
            inexact(-1).exp_integral_e(Real::one()),
            0.7357588823428847,
            Decoration::Dac,
        );
        test(inexact(2).gamma_inc(Real::zero()), 1.0, Decoration::Dac);
        test(inexact(2).bessel_j(Real::zero()), 0.0, Decoration::Dac);
        test(
            inexact(2).hurwitz_zeta(real(1, 2)),
            4.934802200544679,
            Decoration::Dac,
        );
        test(inexact(-2).polylog(real(1, 2)), 6.0, Decoration::Dac);
        for y in [
            real(-1, 2).exp_integral_e(real(-1, 2)),
            real(1, 1).exp_integral_e(real(-1, 2)),
            real(1, 2).gamma_inc(real(-1, 2)),
            real(-1, 1).gamma_inc(real(-1, 2)),
            real(-1, 1).gamma_inc_lower(real(-1, 2)),
            real(-1, 2).gamma_inc_regularized(real(-1, 2)),
            real(1, 2).bessel_j(real(-1, 2)),
            real(1, 2).hurwitz_zeta(real(-1, 2)),
            real(-1, 2).polylog(real(3, 1)),
            real(2, 1).polylog(real(3, 1)),
        ] {
            assert!(y.interval_set().is_empty());
        }
    }

    #[test]
    fn is_exact() {
        assert!(Real::from(Rational::from((1, 3))).is_exact());
        assert!(Real::pi().is_exact());
        assert!(Real::undefined().is_exact());
        assert!(!Real::from(Rational::from(2)).ln().is_exact());
        // A rational value represented only by an enclosure.
        assert!(!Real::from(Rational::from(2)).ln().exp().is_exact());
    }

    #[test]
    fn is_integer() {
        use Ternary::*;
        assert_eq!(Real::one().is_integer(), True);
        assert_eq!(Real::from(Rational::from((1, 3))).is_integer(), False);
        assert_eq!(Real::pi().is_integer(), False);
        let ln_2 = Real::from(Rational::from(2)).ln();
        assert_eq!(ln_2.is_integer(), False);
        assert_eq!(ln_2.exp().is_integer(), Uncertain);
    }

    #[test]
    fn decoration() {
        let x = Real::zero();
        let y = x.floor();
        // Without the treatment explained in `interval_set`,
        // the decoration would be `Decoration::Com`, which is wrong.
        assert_eq!(y.interval_set().decoration(), Decoration::Dac);
    }

    #[test]
    fn from_dec_interval() {
        let x = Real::from(const_dec_interval!(1.5, 1.5));
        assert_eq!(x.rational(), Some(&(3, 2).into()));
        assert_eq!(x.to_f64(), Some(1.5));

        let x = Real::from(DecInterval::PI);
        assert_eq!(x.rational(), None);
        assert_eq!(x.to_f64(), None);
    }

    #[test]
    fn from_rational() {
        let x = Real::from(Rational::from((3, 2)));
        assert_eq!(
            *x.interval_set(),
            TupperIntervalSet::from(DecInterval::set_dec(
                const_interval!(1.5, 1.5),
                Decoration::Dac
            ))
        );
        assert_eq!(x.to_f64(), Some(1.5));
    }

    #[test]
    fn trig_pi() {
        let pi = |p: i32, q: u32| Real::from((Rational::from((p, q)), RealUnit::Pi));
        let r = |p: i32, q: u32| Some(Rational::from((p, q)));

        assert_eq!(pi(1, 3).cos().rational().cloned(), r(1, 2));
        assert_eq!(pi(2, 3).cos().rational().cloned(), r(-1, 2));
        assert_eq!(pi(1, 6).sin().rational().cloned(), r(1, 2));
        assert_eq!(pi(-1, 6).sin().rational().cloned(), r(-1, 2));
        assert_eq!(pi(1, 4).tan().rational().cloned(), r(1, 1));
        assert_eq!(pi(1, 2).cot().rational().cloned(), r(0, 1));
        assert_eq!(pi(3, 4).cot().rational().cloned(), r(-1, 1));

        for (p, q) in [(1, 2), (-1, 2), (3, 2), (7, 2)] {
            let y = pi(p, q).tan();
            assert!(y.interval_set().is_empty(), "{p}/{q}");
        }
        assert!(pi(1, 1).cot().interval_set().is_empty());
        assert!(!pi(1, 3).tan().interval_set().is_empty());
        assert!(!pi(1, 1).tan().interval_set().is_empty());
    }

    #[test]
    fn inverse_trig_pi() {
        let r = |p: i32, q: u32| Real::from(Rational::from((p, q)));
        let pi = |p: i32, q: u32| Some(Rational::from((p, q)));

        assert_eq!(r(1, 2).acos().rational_pi().cloned(), pi(1, 3));
        assert_eq!(r(-1, 2).acos().rational_pi().cloned(), pi(2, 3));
        assert_eq!(r(1, 2).asin().rational_pi().cloned(), pi(1, 6));
        assert_eq!(r(-1, 2).asin().rational_pi().cloned(), pi(-1, 6));
        assert_eq!(r(1, 1).atan().rational_pi().cloned(), pi(1, 4));

        assert!(r(2, 1).acos().interval_set().is_empty());
        assert!(r(-2, 1).asin().interval_set().is_empty());
        assert!(r(1, 3).acos().rational_pi().is_none());
        assert!(r(1, 2).atan().rational_pi().is_none());
    }

    #[test]
    fn pow_roots() {
        let r = |p: i32, q: u32| Real::from(Rational::from((p, q)));

        assert_eq!(r(8, 1).pow_rational(r(1, 3)).rational(), Some(&2.into()));
        assert_eq!(
            r(-8, 1).pow_rational(r(1, 3)).rational(),
            Some(&(-2).into())
        );
        assert_eq!(r(1, 8).pow_rational(r(-2, 3)).rational(), Some(&4.into()));
        assert_eq!(r(8, 1).pow(r(1, 3)).rational(), Some(&2.into()));
        assert!(r(-8, 1).pow(r(1, 3)).interval_set().is_empty());
        assert!(r(-4, 1).pow_rational(r(1, 2)).interval_set().is_empty());

        // Evaluated in the same way as `PowRational`.
        let x = TupperIntervalSet::from(DecInterval::set_dec(Interval::PI, Decoration::Dac));
        let y = Real::pi().pow_rational(r(-2, 3));
        assert_eq!(*y.interval_set(), x.rootn(3).pown(-2, None));
        let y = (-Real::pi()).pow_rational(r(1, 3));
        assert_eq!(*y.interval_set(), (-&x).rootn(3));
        assert!((-Real::pi()).pow(r(1, 3)).interval_set().is_empty());

        // For x ≥ 0, evaluated as x^n (x^(1/q))^r, as `post_transform` does for a leaf x.
        let y = Real::pi().pow(r(7, 2));
        assert_eq!(*y.interval_set(), &x.pown(3, None) * &x.rootn(2));
        let y = Real::pi().pow_rational(r(-7, 3));
        assert_eq!(
            *y.interval_set(),
            (&x.pown(2, None) * &x.rootn(3)).recip(None)
        );

        assert_eq!(r(2, 1).pow(r(i32::MIN, 1)).interval_set().len(), 1);
        assert_eq!(r(-1, 1).pow(r(i32::MIN, 1)).rational(), Some(&1.into()));

        // x^^y = x^y for irrational y, as `post_transform` does.
        assert!(r(-2, 1).pow_rational(Real::pi()).interval_set().is_empty());
        assert!(!r(2, 1).pow_rational(Real::pi()).interval_set().is_empty());
    }
}
