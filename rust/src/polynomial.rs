use crate::{
    ast::{BinaryOp, Expr},
    constant,
};
use rug::Rational;
use std::ops::{Add, Mul};

/// A polynomial in a variable x, given by its coefficients from the constant term.
#[derive(Clone, PartialEq)]
pub struct Polynomial(Vec<Expr>); // Never empty; the zero polynomial is [0].

impl Polynomial {
    fn constant(a: Expr) -> Self {
        Self(vec![a])
    }

    fn one() -> Self {
        Self::constant(Expr::one())
    }

    /// Returns the polynomial x.
    fn var() -> Self {
        Self(vec![Expr::zero(), Expr::one()])
    }

    /// Returns the index of the last coefficient, which is an upper bound of the degree.
    pub fn degree(&self) -> usize {
        self.0.len() - 1
    }

    /// Returns the last coefficient.
    pub fn leading_coefficient(&self) -> &Expr {
        self.0.last().unwrap()
    }

    fn is_one(&self) -> bool {
        matches!(&self.0[..], [a] if is_one(a))
    }

    /// Returns `self`^n if `self` is a monomial a x^d, which is a^n x^(d n).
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

    /// Returns a_p + a_(p-1) w + … + a_0 w^p in Horner form,
    /// where `self` is a_0 + a_1 x + … + a_p x^p, which is x^p times the former with w = 1/x.
    fn reversed_horner_form(self, w: &Expr) -> Expr {
        let p = self.degree();
        let terms = self
            .0
            .into_iter()
            .enumerate()
            .rev()
            .filter(|(k, a)| *k == p || !a.is_certainly_zero())
            .map(|(k, a)| ((p - k) as u32, a))
            .collect();
        horner_form(w, terms)
    }

    /// Returns the number of nodes in the coefficients.
    fn size(&self) -> usize {
        self.0.iter().map(Expr::node_count).sum()
    }

    /// Removes the leading coefficients for which `is_zero` returns `true`.
    fn trim(&mut self, mut is_zero: impl FnMut(&Expr) -> bool) {
        while self.0.len() > 1 && is_zero(self.0.last().unwrap()) {
            self.0.pop();
        }
    }
}

impl Add for &Polynomial {
    type Output = Polynomial;

    fn add(self, rhs: Self) -> Polynomial {
        let (p, q) = (&self.0, &rhs.0);
        Polynomial(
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

impl Mul for &Polynomial {
    type Output = Polynomial;

    fn mul(self, rhs: Self) -> Polynomial {
        if self.is_one() {
            return rhs.clone();
        }
        if rhs.is_one() {
            return self.clone();
        }
        let (p, q) = (&self.0, &rhs.0);
        // The products with a factor that is certainly zero are dropped, which keeps the domain
        // of the other factor, since it is also multiplied by a coefficient that is not,
        // unless all coefficients of either polynomial are certainly zero.
        let drop_zeros =
            !p.iter().all(Expr::is_certainly_zero) && !q.iter().all(Expr::is_certainly_zero);
        Polynomial(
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

/// A rational function P(x) / Q(x) in a variable x.
///
/// The operations keep the zeros of the denominators: Q(x) of the result vanishes
/// wherever Q(x) of any operand does.
#[derive(Clone)]
pub struct RationalFunction {
    pub p: Polynomial,
    pub q: Polynomial,
}

impl RationalFunction {
    /// The maximum degree of P and Q.
    pub const MAX_DEGREE: usize = 16;

    /// The maximum total number of nodes in the coefficients of P and Q.
    const MAX_SIZE: usize = 8192;

    pub fn constant(a: Expr) -> Self {
        Self {
            p: Polynomial::constant(a),
            q: Polynomial::one(),
        }
    }

    /// Returns the function x.
    pub fn var() -> Self {
        Self {
            p: Polynomial::var(),
            q: Polynomial::one(),
        }
    }

    /// Returns p - q, where p and q are the degrees of P and Q, which is the exponent k
    /// such that P(x) / Q(x) ~ c x^k as |x| → ∞, unless the leading coefficients vanish.
    pub fn asymptotic_exponent(&self) -> i64 {
        self.p.degree() as i64 - self.q.degree() as i64
    }

    /// Returns `self` + `rhs`, or `None` if the result exceeds the limits.
    pub fn checked_add(&self, rhs: &Self) -> Option<Self> {
        if self.q == rhs.q {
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
        }
        .checked()
    }

    /// Returns `self` `rhs`, or `None` if the result exceeds the limits.
    pub fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        if (self.p.degree() + rhs.p.degree()).max(self.q.degree() + rhs.q.degree())
            > Self::MAX_DEGREE
        {
            return None;
        }
        Self {
            p: &self.p * &rhs.p,
            q: &self.q * &rhs.q,
        }
        .checked()
    }

    /// Returns `self`^n, or `None` if the result exceeds the limits, n = 0, or n < 0 and Q is not one,
    /// since the zeros of P(x) or Q(x) would be lost in the latter two cases.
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
            return Self { p, q }.checked();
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
            p: Polynomial(self.p.0.into_iter().map(&mut f).collect()),
            q: Polynomial(self.q.0.into_iter().map(f).collect()),
        }
    }

    /// Returns x^(p - q) Π(x) / Θ(x), where `x` is the variable, p and q are the degrees of P and Q,
    /// and Π(x) = x^-p P(x) and Θ(x) = x^-q Q(x) are written as polynomials in 1/x.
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

    /// Removes the leading coefficients of P and Q for which `is_zero` returns `true`.
    pub fn trim(&mut self, mut is_zero: impl FnMut(&Expr) -> bool) {
        self.p.trim(&mut is_zero);
        self.q.trim(is_zero);
    }

    /// Returns `self` if the coefficients are within [`Self::MAX_SIZE`].
    fn checked(self) -> Option<Self> {
        (self.p.size() + self.q.size() <= Self::MAX_SIZE).then_some(self)
    }

    /// Returns the larger of the degrees of P and Q.
    fn degree(&self) -> usize {
        self.p.degree().max(self.q.degree())
    }
}

/// Returns x^k_0 (a_0 + x^(k_1 - k_0) (a_1 + … + x^(k_n - k_(n-1)) a_n)),
/// the Horner form of a_0 x^k_0 + a_1 x^k_1 + … + a_n x^k_n,
/// where `terms`, which must not be empty, are (k_i, a_i) in strictly ascending order of k_i.
pub fn horner_form(x: &Expr, mut terms: Vec<(u32, Expr)>) -> Expr {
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
                p: Polynomial(p),
                q: Polynomial(q),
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
