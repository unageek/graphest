use crate::{
    ast::{BinaryOp, Expr},
    constant,
};
use rug::Rational;
use std::ops::{Add, Mul};

/// A polynomial function P(x) = a₀ + a₁ x + … + aₙ x^n of a variable x, where n ≥ 0.
#[derive(Clone, PartialEq)]
pub struct PolynomialFunction(Vec<Expr>); // [a₀, …, aₙ]

impl PolynomialFunction {
    fn constant(a: Expr) -> Self {
        Self(vec![a])
    }

    fn one() -> Self {
        Self::constant(Expr::one())
    }

    /// Returns the function P(x) = x.
    fn var() -> Self {
        Self(vec![Expr::zero(), Expr::one()])
    }

    /// Returns the index n of the last coefficient, which is an upper bound of the true degree.
    pub fn degree(&self) -> usize {
        self.0.len() - 1
    }

    /// Returns the last coefficient aₙ.
    pub fn leading_coefficient(&self) -> &Expr {
        self.0.last().unwrap()
    }

    fn is_one(&self) -> bool {
        matches!(&self.0[..], [a] if is_one(a))
    }

    /// Returns `self`^`n` = a^n x^(d n) if `self` is a monomial a x^d.
    fn monomial_pow(&self, n: u32) -> Option<Self> {
        let (a, lower) = self.0.split_last().unwrap();
        if !lower.iter().all(Expr::is_certainly_zero) {
            return None;
        }
        let mut cs = vec![Expr::zero(); lower.len() * n as usize];
        cs.push(if n == 1 || is_one(a) {
            a.clone()
        } else {
            Expr::binary(
                BinaryOp::Pow,
                a.clone(),
                Expr::constant(Rational::from(n).into()),
            )
        });
        Some(Self(cs))
    }

    /// Returns w^n P(1/w) = aₙ + aₙ₋₁ w + … + a₀ w^n in Horner form, where w is `w`.
    fn reversed_horner_form(self, w: &Expr) -> Expr {
        let n = self.degree();
        let terms = self
            .0
            .into_iter()
            .enumerate()
            .rev()
            .filter(|(k, a)| *k == n || !a.is_certainly_zero())
            .map(|(k, a)| ((n - k) as u32, a))
            .collect();
        build_horner_form(w, terms)
    }

    /// Removes aₙ, aₙ₋₁, … as long as `is_zero` returns `true` for them. a₀ is always kept.
    fn trim(&mut self, mut is_zero: impl FnMut(&Expr) -> bool) {
        while self.0.len() > 1 && is_zero(self.0.last().unwrap()) {
            self.0.pop();
        }
    }
}

impl Add for &PolynomialFunction {
    type Output = PolynomialFunction;

    fn add(self, rhs: Self) -> PolynomialFunction {
        let (p, q) = (&self.0, &rhs.0);
        PolynomialFunction(
            (0..p.len().max(q.len()))
                .map(|i| match (p.get(i), q.get(i)) {
                    (Some(a), Some(b)) => Expr::sum(
                        [a, b]
                            .into_iter()
                            .filter(|a| !a.is_certainly_zero())
                            .cloned()
                            .collect(),
                    ),
                    (Some(a), None) | (None, Some(a)) => a.clone(),
                    (None, None) => unreachable!(),
                })
                .collect(),
        )
    }
}

impl Mul for &PolynomialFunction {
    type Output = PolynomialFunction;

    fn mul(self, rhs: Self) -> PolynomialFunction {
        if self.is_one() {
            return rhs.clone();
        }
        if rhs.is_one() {
            return self.clone();
        }
        let (p, q) = (&self.0, &rhs.0);
        // p[i] q[j] is dropped if p[i] or q[j] is certainly zero,
        // except when all p[i] or all q[j] are certainly zero.
        // Every coefficient that is not certainly zero thus occurs in the result,
        // so its domain is kept.
        let drop_zeros =
            !p.iter().all(Expr::is_certainly_zero) && !q.iter().all(Expr::is_certainly_zero);
        PolynomialFunction(
            (0..p.len() + q.len() - 1)
                .map(|k| {
                    Expr::sum(
                        (k.saturating_sub(q.len() - 1)..=k.min(p.len() - 1))
                            .filter(|&i| {
                                !drop_zeros
                                    || !p[i].is_certainly_zero() && !q[k - i].is_certainly_zero()
                            })
                            .map(|i| Expr::product(vec![p[i].clone(), q[k - i].clone()]))
                            .collect(),
                    )
                })
                .collect(),
        )
    }
}

/// A rational function f(x) = P(x) / Q(x) of a variable x.
///
/// The operations keep the zeros of the denominators: Q(x) of the result vanishes
/// wherever Q(x) of any operand does.
#[derive(Clone)]
pub struct RationalFunction {
    pub p: PolynomialFunction,
    pub q: PolynomialFunction,
}

impl RationalFunction {
    /// The maximum degree of P and Q.
    pub const MAX_DEGREE: usize = 16;

    pub fn constant(a: Expr) -> Self {
        Self {
            p: PolynomialFunction::constant(a),
            q: PolynomialFunction::one(),
        }
    }

    /// Returns the function f(x) = x.
    pub fn var() -> Self {
        Self {
            p: PolynomialFunction::var(),
            q: PolynomialFunction::one(),
        }
    }

    /// Returns p - q, where p and q are the degrees of P and Q.
    ///
    /// If the coefficients are constants and the leading ones are nonzero,
    /// f(x) ~ c x^(p - q) as |x| → ∞ for some constant c ≠ 0.
    pub fn asymptotic_exponent(&self) -> i64 {
        self.p.degree() as i64 - self.q.degree() as i64
    }

    /// Returns `self` + `rhs`, or `None` if the degree of the result exceeds [`Self::MAX_DEGREE`].
    pub fn checked_add(&self, rhs: &Self) -> Option<Self> {
        Some(if self.q == rhs.q {
            Self {
                p: &self.p + &rhs.p,
                q: self.q.clone(),
            }
        } else {
            let (p, q, r, s) = (
                self.p.degree(),
                self.q.degree(),
                rhs.p.degree(),
                rhs.q.degree(),
            );
            if (p + s).max(r + q).max(q + s) > Self::MAX_DEGREE {
                return None;
            }
            Self {
                p: &(&self.p * &rhs.q) + &(&rhs.p * &self.q),
                q: &self.q * &rhs.q,
            }
        })
    }

    /// Returns `self` `rhs`, or `None` if the degree of the result exceeds [`Self::MAX_DEGREE`].
    pub fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        if (self.p.degree() + rhs.p.degree()).max(self.q.degree() + rhs.q.degree())
            > Self::MAX_DEGREE
        {
            return None;
        }
        Some(Self {
            p: &self.p * &rhs.p,
            q: &self.q * &rhs.q,
        })
    }

    /// Returns `self`^`n`. The result is `None` in the following cases:
    ///
    /// - The degree of the result exceeds [`Self::MAX_DEGREE`].
    /// - n = 0. f(x)^0 is undefined at the zeros of P(x) and Q(x), but 1 is not.
    /// - n < 0 and Q(x) is not 1. f(x)^n is undefined at the zeros of Q(x),
    ///   but (Q(x) / P(x))^-n can be defined there.
    pub fn checked_pow(&self, n: i32) -> Option<Self> {
        let f = if n > 0 {
            self.clone()
        } else if n < 0 && self.q.is_one() {
            Self {
                p: self.q.clone(),
                q: self.p.clone(),
            }
        } else {
            return None;
        };
        let m = n.unsigned_abs();
        if f.degree().saturating_mul(m as usize) > Self::MAX_DEGREE {
            return None;
        }
        if let (Some(p), Some(q)) = (f.p.monomial_pow(m), f.q.monomial_pow(m)) {
            return Some(Self { p, q });
        }
        let mut g = f.clone();
        for _ in 1..m {
            g = g.checked_mul(&f)?;
        }
        Some(g)
    }

    /// Returns `self` with `f` applied to the coefficients of P and Q.
    pub fn map_coefficients(self, mut f: impl FnMut(Expr) -> Expr) -> Self {
        Self {
            p: PolynomialFunction(self.p.0.into_iter().map(&mut f).collect()),
            q: PolynomialFunction(self.q.0.into_iter().map(f).collect()),
        }
    }

    /// Returns f(x) as x^(p - q) Π(x) / Θ(x), where:
    ///
    /// - x is `x`.
    /// - p and q are the degrees of P and Q.
    /// - Π(x) = x^-p P(x) and Θ(x) = x^-q Q(x) are written as polynomials in 1/x.
    pub fn reversed_form(self, x: &Expr) -> Expr {
        use BinaryOp::*;

        let w = Expr::reciprocal(x.clone());
        let k = self.asymptotic_exponent();
        let mut factors = vec![];
        if k != 0 {
            factors.push(Expr::binary(
                Pow,
                x.clone(),
                Expr::constant(Rational::from(k).into()),
            ));
        }
        factors.push(self.p.reversed_horner_form(&w));
        factors.push(Expr::reciprocal(self.q.reversed_horner_form(&w)));
        Expr::product(factors)
    }

    /// Trims P and Q; see [`PolynomialFunction::trim`].
    pub fn trim(&mut self, mut is_zero: impl FnMut(&Expr) -> bool) {
        self.p.trim(&mut is_zero);
        self.q.trim(is_zero);
    }

    /// Returns the larger of the degrees of P and Q.
    fn degree(&self) -> usize {
        self.p.degree().max(self.q.degree())
    }
}

/// Returns a₀ x^k₀ + a₁ x^k₁ + … + aₙ x^kₙ in the Horner form
/// x^k₀ (a₀ + x^(k₁ - k₀) (a₁ + … + x^(kₙ - kₙ₋₁) aₙ)),
/// where `terms` is [(k₀, a₀), …, (kₙ, aₙ)].
///
/// Precondition: `terms` is not empty, and k₀ < k₁ < … < kₙ.
pub fn build_horner_form(x: &Expr, mut terms: Vec<(u32, Expr)>) -> Expr {
    use BinaryOp::*;

    let pow = |k: u32| match k {
        1 => x.clone(),
        _ => Expr::binary(Pow, x.clone(), Expr::constant(Rational::from(k).into())),
    };
    let (mut k, mut h) = terms.pop().unwrap();
    while let Some((k1, a)) = terms.pop() {
        h = Expr::sum(vec![a, Expr::product(vec![pow(k - k1), h])]);
        k = k1;
    }
    match k {
        0 => h,
        _ => Expr::product(vec![pow(k), h]),
    }
}

fn is_one(a: &Expr) -> bool {
    matches!(a, constant!(a) if a.to_f64() == Some(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_form() {
        let x = Expr::var("x");
        let test = |p: Vec<Expr>, q: Vec<Expr>, expected: &str| {
            let f = RationalFunction {
                p: PolynomialFunction(p),
                q: PolynomialFunction(q),
            };
            assert_eq!(format!("{}", f.reversed_form(&x).dump_short()), expected);
        };

        let c = |a: i32| Expr::constant(Rational::from(a).into());
        // (1 + 3x^2) / (2 + x)
        test(
            vec![c(1), c(0), c(3)],
            vec![c(2), c(1)],
            "(Times (Pow x 1) (Plus 3 (Times (Pow (Pow x -1) 2) 1)) (Pow (Plus 1 (Times (Pow x -1) 2)) -1))",
        );
        // 0 / (1 + x)
        test(
            vec![c(0)],
            vec![c(1), c(1)],
            "(Times (Pow x -1) 0 (Pow (Plus 1 (Times (Pow x -1) 1)) -1))",
        );
    }
}
