use crate::{
    ast::{BinaryOp, Expr, NaryOp, ValueType},
    binary, constant, nary,
    visit::{cmp_terms, simplify},
};
use std::{
    cmp::Ordering,
    collections::HashMap,
    ops::{Add, Div, Mul, Neg, Sub},
};

/// A complex number whose real and imaginary parts are real expressions without variables,
/// which are kept simplified.
#[derive(Clone)]
pub(crate) struct ComplexConstant {
    pub(crate) re: Expr,
    pub(crate) im: Expr,
}

impl ComplexConstant {
    pub(crate) fn new(mut re: Expr, mut im: Expr) -> Self {
        simplify(&mut re);
        simplify(&mut im);
        Self { re, im }
    }

    pub(crate) fn one() -> Self {
        Self::new(Expr::one(), Expr::zero())
    }

    pub(crate) fn zero() -> Self {
        Self::new(Expr::zero(), Expr::zero())
    }

    /// Returns the complex conjugate.
    pub(crate) fn conj(&self) -> Self {
        Self::new(self.re.clone(), Expr::negative(self.im.clone()))
    }

    /// Returns `true` if the real or imaginary part is certainly defined and nonzero.
    ///
    /// The value can still be undefined, since the other part can be undefined.
    pub(crate) fn is_certainly_nonzero(&self) -> bool {
        self.re.is_certainly_nonzero() || self.im.is_certainly_nonzero()
    }

    /// Returns `true` if the value is certainly zero.
    pub(crate) fn is_certainly_zero(&self) -> bool {
        self.re.is_certainly_zero() && self.im.is_certainly_zero()
    }

    /// Returns an expression with the value, which is real unless `complex` is `true`.
    /// The value is written as 0 if it is certainly zero, so that the products with it are dropped
    /// by [`RationalFunction`].
    ///
    /// [`RationalFunction`]: crate::rational_function::RationalFunction
    pub(crate) fn to_expr(&self, complex: bool) -> Expr {
        if self.is_certainly_zero() {
            Expr::zero()
        } else if complex {
            Expr::binary(BinaryOp::Complex, self.re.clone(), self.im.clone())
        } else {
            self.re.clone()
        }
    }
}

impl Add for ComplexConstant {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(
            Expr::sum(vec![self.re, rhs.re]),
            Expr::sum(vec![self.im, rhs.im]),
        )
    }
}

impl Neg for ComplexConstant {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(Expr::negative(self.re), Expr::negative(self.im))
    }
}

impl Sub for ComplexConstant {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl Mul for ComplexConstant {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let Self { re: a, im: b } = self;
        let Self { re: c, im: d } = rhs;
        // (a + i b) (c + i d) = (a c - b d) + i (a d + b c).
        Self::new(
            Expr::sum(vec![
                Expr::product(vec![a.clone(), c.clone()]),
                Expr::product(vec![Expr::minus_one(), b.clone(), d.clone()]),
            ]),
            Expr::sum(vec![Expr::product(vec![a, d]), Expr::product(vec![b, c])]),
        )
    }
}

impl Div for ComplexConstant {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let Self { re: a, im: b } = self;
        let Self { re: c, im: d } = rhs;
        if d.is_certainly_zero() {
            // (a + i b) / c = a / c + i b / c avoids c^2, which does not cancel out with c.
            return Self::new(
                Expr::product(vec![a, Expr::reciprocal(c.clone())]),
                Expr::product(vec![b, Expr::reciprocal(c)]),
            );
        }
        if c.is_certainly_zero() {
            // (a + i b) / (i d) = b / d - i a / d avoids d^2, which does not cancel out with d.
            return Self::new(
                Expr::product(vec![b, Expr::reciprocal(d.clone())]),
                Expr::product(vec![Expr::minus_one(), a, Expr::reciprocal(d)]),
            );
        }
        // (a + i b) / (c + i d) = ((a c + b d) + i (b c - a d)) / (c^2 + d^2).
        let n = Expr::reciprocal(Expr::sum(vec![
            Expr::product(vec![c.clone(), c.clone()]),
            Expr::product(vec![d.clone(), d.clone()]),
        ]));
        Self::new(
            Expr::product(vec![
                Expr::sum(vec![
                    Expr::product(vec![a.clone(), c.clone()]),
                    Expr::product(vec![b.clone(), d.clone()]),
                ]),
                n.clone(),
            ]),
            Expr::product(vec![
                Expr::sum(vec![
                    Expr::product(vec![b, c]),
                    Expr::product(vec![Expr::minus_one(), a, d]),
                ]),
                n,
            ]),
        )
    }
}

/// A polynomial with [`ComplexConstant`] coefficients whose indeterminates are expressions
/// treated as symbols.
///
/// Structurally equal expressions are the same symbol, which requires them to be [exact].
/// The arithmetic uses no relations among the symbols; e.g., w w^-1 is not reduced to 1.
/// The polynomial is undefined where any of its indeterminates is.
///
/// [exact]: crate::ast::ExprNode::exact
#[derive(Clone)]
pub(crate) struct Polynomial {
    /// x₁, …, xₖ, which are distinct and ordered as in [`cmp_terms`].
    indeterminates: Vec<Expr>,
    /// The terms c x₁^e₁ … xₖ^eₖ as (c, [e₁, …, eₖ]), where c is not certainly zero,
    /// ordered by the exponents as in [`cmp_exponents`].
    terms: Vec<(ComplexConstant, Vec<u32>)>,
}

impl Polynomial {
    /// The maximum exponent of each indeterminate.
    pub(crate) const MAX_DEGREE: u32 = 16;

    pub(crate) fn constant(c: ComplexConstant) -> Self {
        Self::from_terms(vec![], [(c, vec![])])
    }

    /// Returns p(`e`), where p maps an expression to a polynomial as follows:
    ///
    /// - p(c) = c for a real constant c.
    /// - p(x + i y) = p(x) + i p(y) for `(Complex x y)`.
    /// - p(x₁ + … + xₙ) = p(x₁) + … + p(xₙ).
    /// - p(x₁ … xₙ) = p(x₁) … p(xₙ).
    /// - p(x^n) = p(x)^n for a positive integer n.
    /// - p(x) = x as an indeterminate for any other x such that `is_indeterminate(x)`.
    ///
    /// The result is `None` in the following cases:
    ///
    /// - `is_indeterminate(x)` is `false` for some other x.
    /// - An indeterminate is not [exact].
    /// - An exponent exceeds [`Self::MAX_DEGREE`].
    ///
    /// The results are cached in `cache`, since subexpressions are shared.
    /// A cache is valid only for the same `is_indeterminate`.
    ///
    /// [exact]: crate::ast::ExprNode::exact
    pub(crate) fn from_expr(
        e: &Expr,
        cache: &mut HashMap<Expr, Option<Self>>,
        is_indeterminate: &mut impl FnMut(&Expr) -> bool,
    ) -> Option<Self> {
        if let Some(p) = cache.get(e) {
            return p.clone();
        }
        let p = Self::from_expr_impl(e, cache, is_indeterminate);
        cache.insert(e.clone(), p.clone());
        p
    }

    fn from_expr_impl(
        e: &Expr,
        cache: &mut HashMap<Expr, Option<Self>>,
        is_indeterminate: &mut impl FnMut(&Expr) -> bool,
    ) -> Option<Self> {
        use {BinaryOp::*, NaryOp::*};
        Some(match e {
            _ if e.constant && e.ty == ValueType::Real => {
                Self::constant(ComplexConstant::new(e.clone(), Expr::zero()))
            }
            binary!(Complex, x, y) => {
                let i = Self::constant(ComplexConstant::new(Expr::zero(), Expr::one()));
                let x = Self::from_expr(x, cache, is_indeterminate)?;
                let y = Self::from_expr(y, cache, is_indeterminate)?;
                &x + &i.checked_mul(&y)?
            }
            binary!(Pow, x, constant!(a))
                if let Some(n) = a
                    .rational()
                    .filter(|a| a.is_integer() && **a > 0)
                    .and_then(|a| a.numer().to_u32()) =>
            {
                Self::from_expr(x, cache, is_indeterminate)?.checked_pow(n)?
            }
            nary!(Plus, xs) => {
                let mut p = Self::zero(vec![]);
                for x in xs {
                    p = &p + &Self::from_expr(x, cache, is_indeterminate)?;
                }
                p
            }
            nary!(Times, xs) => {
                let mut p = Self::one();
                for x in xs {
                    p = p.checked_mul(&Self::from_expr(x, cache, is_indeterminate)?)?;
                }
                p
            }
            _ if is_indeterminate(e) => Self::indeterminate(e)?,
            _ => return None,
        })
    }

    /// Returns the polynomial in `indeterminates` with `terms`, where like terms are collected,
    /// and those whose coefficients are certainly zero are removed.
    fn from_terms(
        indeterminates: Vec<Expr>,
        terms: impl IntoIterator<Item = (ComplexConstant, Vec<u32>)>,
    ) -> Self {
        let mut collected: Vec<(ComplexConstant, Vec<u32>)> = vec![];
        for (c, e) in terms {
            match collected.iter_mut().find(|(_, f)| *f == e) {
                Some((d, _)) => *d = d.clone() + c,
                None => collected.push((c, e)),
            }
        }
        collected.retain(|(c, _)| !c.is_certainly_zero());
        collected.sort_by(|(_, e), (_, f)| cmp_exponents(e, f));
        Self {
            indeterminates,
            terms: collected,
        }
    }

    /// Returns `x` as an indeterminate, or `None` if `x` is not exact.
    pub(crate) fn indeterminate(x: &Expr) -> Option<Self> {
        x.exact.then(|| Self {
            indeterminates: vec![x.clone()],
            terms: vec![(ComplexConstant::one(), vec![1])],
        })
    }

    fn one() -> Self {
        Self::constant(ComplexConstant::one())
    }

    /// Returns zero in `indeterminates`.
    fn zero(indeterminates: Vec<Expr>) -> Self {
        Self {
            indeterminates,
            terms: vec![],
        }
    }

    /// Returns `(c, [a₁, …, aₙ])` such that `self` = c + a₁ x₁ + … + aₙ xₙ with constants
    /// c, a₁, …, aₙ, where `xs` is `[x₁, …, xₙ]`, if `self` is of that form
    /// and its indeterminates are among `xs`.
    pub(crate) fn affine_coefficients<const N: usize>(
        &self,
        xs: [&Expr; N],
    ) -> Option<(ComplexConstant, [ComplexConstant; N])> {
        let positions = self
            .indeterminates
            .iter()
            .map(|a| xs.iter().position(|x| *x == a))
            .collect::<Option<Vec<_>>>()?;
        let mut constant = ComplexConstant::zero();
        let mut coefficients = [(); N].map(|_| ComplexConstant::zero());
        for (c, e) in &self.terms {
            let mut powers = e.iter().enumerate().filter(|(_, &k)| k > 0);
            match (powers.next(), powers.next()) {
                (None, _) => constant = c.clone(),
                (Some((i, &1)), None) => coefficients[positions[i]] = c.clone(),
                _ => return None,
            }
        }
        Some((constant, coefficients))
    }

    /// Returns the constant if `self` has no indeterminates.
    pub(crate) fn as_constant(&self) -> Option<ComplexConstant> {
        self.indeterminates.is_empty().then(|| {
            self.terms
                .first()
                .map_or_else(ComplexConstant::zero, |(c, _)| c.clone())
        })
    }

    /// Returns `self` `rhs`, or `None` if an exponent exceeds [`Self::MAX_DEGREE`].
    pub(crate) fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        let xs = union(&self.indeterminates, &rhs.indeterminates);
        let (ts, us) = (self.terms_in(&xs), rhs.terms_in(&xs));
        let mut terms = vec![];
        for (c, e) in &ts {
            for (d, f) in &us {
                let g = e.iter().zip(f).map(|(k, l)| k + l).collect::<Vec<_>>();
                if g.iter().any(|&k| k > Self::MAX_DEGREE) {
                    return None;
                }
                terms.push((c.clone() * d.clone(), g));
            }
        }
        Some(Self::from_terms(xs, terms))
    }

    /// Returns `self`^`n`, or `None` if an exponent exceeds [`Self::MAX_DEGREE`].
    pub(crate) fn checked_pow(&self, n: u32) -> Option<Self> {
        let max_exponent = self.terms.iter().flat_map(|(_, e)| e).max().copied();
        if max_exponent.unwrap_or(0).saturating_mul(n) > Self::MAX_DEGREE {
            return None;
        }
        let mut p = &Self::zero(self.indeterminates.clone()) + &Self::one();
        for _ in 0..n {
            p = p.checked_mul(self)?;
        }
        Some(p)
    }

    /// Returns `[a₀, …, aₙ]` such that `self` = a₀ + a₁ `x` + … + aₙ `x`^n, where n is
    /// the degree in the indeterminate `x`, and a₀, …, aₙ are polynomials in the other
    /// indeterminates.
    pub(crate) fn coefficients(&self, x: &Expr) -> Vec<Self> {
        let Some(i) = self.indeterminates.iter().position(|a| a == x) else {
            return vec![self.clone()];
        };
        let mut xs = self.indeterminates.clone();
        xs.remove(i);
        (0..=self.degree(x))
            .map(|k| {
                Self::from_terms(
                    xs.clone(),
                    self.terms.iter().filter(|(_, e)| e[i] == k).map(|(c, e)| {
                        let mut e = e.clone();
                        e.remove(i);
                        (c.clone(), e)
                    }),
                )
            })
            .collect()
    }

    /// Returns the degree in the indeterminate `x`, which is 0 if `x` is not one.
    pub(crate) fn degree(&self, x: &Expr) -> u32 {
        self.indeterminates
            .iter()
            .position(|a| a == x)
            .and_then(|i| self.terms.iter().map(|(_, e)| e[i]).max())
            .unwrap_or(0)
    }

    /// Returns `(q, r)` such that `self` = q `w` + r, where q and r are constants, if they exist
    /// and `self` and `w` are in the same indeterminates, so that they have the same domain.
    pub(crate) fn divide(&self, w: &Self) -> Option<(ComplexConstant, ComplexConstant)> {
        if self.indeterminates != w.indeterminates {
            return None;
        }
        fn non_constant(p: &Polynomial) -> Vec<&(ComplexConstant, Vec<u32>)> {
            p.terms
                .iter()
                .filter(|(_, e)| e.iter().any(|&k| k > 0))
                .collect()
        }
        let (ts, ws) = (non_constant(self), non_constant(w));
        let (c, e) = ws.iter().find(|(c, _)| c.is_certainly_nonzero())?;
        let q = self.coefficient(e) / c.clone();
        // e is skipped; the test holds since c is nonzero, but would fail
        // unless (a / c) c is simplified to a, where a is the coefficient of e in `self`.
        let proportional = ts.iter().chain(&ws).all(|(_, f)| {
            f == e || (self.coefficient(f) - q.clone() * w.coefficient(f)).is_certainly_zero()
        });
        if !proportional {
            return None;
        }

        let zero = vec![0; self.indeterminates.len()];
        let r = self.coefficient(&zero) - q.clone() * w.coefficient(&zero);
        Some((q, r))
    }

    pub(crate) fn indeterminates(&self) -> &[Expr] {
        &self.indeterminates
    }

    /// Returns `true` if all coefficients are certainly zero.
    pub(crate) fn is_certainly_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns `self` with the indeterminate `x` replaced with `p`,
    /// or `None` if an exponent exceeds [`Self::MAX_DEGREE`].
    pub(crate) fn substitute(&self, x: &Expr, p: &Self) -> Option<Self> {
        if !self.indeterminates.contains(x) {
            return Some(self.clone());
        }
        let mut cs = self.coefficients(x);
        let mut q = cs.pop().unwrap();
        while let Some(c) = cs.pop() {
            q = &q.checked_mul(p)? + &c;
        }
        Some(&q + &Self::zero(p.indeterminates.clone()))
    }

    /// Returns `self` as an expression, which is not simplified.
    ///
    /// An indeterminate that occurs in no term is written as itself times 0
    /// unless it is totally defined, so that the domain is kept.
    pub(crate) fn to_expr(&self) -> Expr {
        let mut xs = self
            .terms
            .iter()
            .map(|(c, e)| {
                let c = c.to_expr(!c.im.is_certainly_zero());
                let powers = self.indeterminates.iter().zip(e).filter(|(_, &k)| k > 0);
                Expr::product(
                    [c].into_iter()
                        .chain(powers.map(|(a, &k)| match k {
                            1 => a.clone(),
                            _ => Expr::binary(
                                BinaryOp::Pow,
                                a.clone(),
                                Expr::constant(rug::Rational::from(k).into()),
                            ),
                        }))
                        .collect(),
                )
            })
            .collect::<Vec<_>>();
        for (i, a) in self.indeterminates.iter().enumerate() {
            if !a.totally_defined && self.terms.iter().all(|(_, e)| e[i] == 0) {
                xs.push(Expr::product(vec![Expr::zero(), a.clone()]));
            }
        }
        Expr::sum(xs)
    }

    /// Returns the coefficient of the term with exponents `e`, which is 0 if there is none.
    fn coefficient(&self, e: &[u32]) -> ComplexConstant {
        self.terms
            .iter()
            .find(|(_, f)| f == e)
            .map_or_else(ComplexConstant::zero, |(c, _)| c.clone())
    }

    /// Returns the terms with the exponents of the indeterminates `xs`,
    /// which contain those of `self`.
    fn terms_in(&self, xs: &[Expr]) -> Vec<(ComplexConstant, Vec<u32>)> {
        let positions = self
            .indeterminates
            .iter()
            .map(|a| xs.iter().position(|x| x == a).unwrap())
            .collect::<Vec<_>>();
        self.terms
            .iter()
            .map(|(c, e)| {
                let mut f = vec![0; xs.len()];
                for (&i, &k) in positions.iter().zip(e) {
                    f[i] = k;
                }
                (c.clone(), f)
            })
            .collect()
    }
}

impl Add for &Polynomial {
    type Output = Polynomial;

    fn add(self, rhs: Self) -> Polynomial {
        let xs = union(&self.indeterminates, &rhs.indeterminates);
        let terms = self.terms_in(&xs).into_iter().chain(rhs.terms_in(&xs));
        Polynomial::from_terms(xs, terms)
    }
}

impl Neg for &Polynomial {
    type Output = Polynomial;

    fn neg(self) -> Polynomial {
        Polynomial::from_terms(
            self.indeterminates.clone(),
            self.terms.iter().map(|(c, e)| (-c.clone(), e.clone())),
        )
    }
}

impl Sub for &Polynomial {
    type Output = Polynomial;

    fn sub(self, rhs: Self) -> Polynomial {
        self + &-rhs
    }
}

/// Compares exponents by their sums and then lexicographically.
fn cmp_exponents(e: &[u32], f: &[u32]) -> Ordering {
    let sum = |e: &[u32]| e.iter().sum::<u32>();
    sum(e).cmp(&sum(f)).then_with(|| e.cmp(f))
}

/// Returns the union of `xs` and `ys`, ordered as in [`cmp_terms`].
fn union(xs: &[Expr], ys: &[Expr]) -> Vec<Expr> {
    if xs == ys {
        return xs.to_vec();
    }
    let mut zs = xs.to_vec();
    zs.extend(ys.iter().filter(|y| !xs.contains(y)).cloned());
    zs.sort_by(cmp_terms);
    zs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ast::UnaryOp,
        context::Context,
        parse::parse_expr,
        real::Real,
        visit::{PreTransform, VisitMut},
    };
    use rug::Rational;

    fn parse(input: &str) -> Expr {
        let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
        PreTransform::default().visit_expr_mut(&mut e);
        e
    }

    fn read(input: &str) -> Option<Polynomial> {
        Polynomial::from_expr(&parse(input), &mut HashMap::new(), &mut |_| true)
    }

    fn dump(p: &Polynomial) -> String {
        let mut e = p.to_expr();
        simplify(&mut e);
        format!("{}", e.dump_short())
    }

    #[test]
    fn from_expr() {
        let test = |input, expected| {
            assert_eq!(
                read(input).map(|p| dump(&p)).as_deref(),
                Some(expected),
                "{input}"
            );
        };

        test("(x + 1)^2 - x^2", "(Plus 1 (Times 2 x))");
        test(
            "(x + i y)^2",
            "(Plus (Pow x 2) (Times x y (Complex 0 2)) (Times -1 (Pow y 2)))",
        );
        test("(1 + i) x - i x", "x");
        test("sin(x) (sin(x) + 1) - sin(x)^2", "(Sin x)");
        test("sqrt(2) x / y", "(Times (Pow 2 0.5) x (Pow y -1))");
        // The term is kept, since sin⁻¹(x) is undefined for |x| > 1.
        test("sin⁻¹(x) - sin⁻¹(x) + 1", "(Plus 1 (Times 0 (Asin x)))");
        test("sin⁻¹(x)^2 - sin⁻¹(x)^2 + sin⁻¹(x)", "(Asin x)");
        test(
            "sin⁻¹(x)^2 - sin⁻¹(x)^2 + sin⁻¹(x) - sin⁻¹(x)",
            "(Times 0 (Asin x))",
        );

        assert!(read("(x + 1)^16").is_some());
        assert!(read("x^17").is_none());
        assert!(read("x^8 x^9").is_none());

        // ln 2 is not exact.
        let ln2 = Expr::constant(Real::from(Rational::from(2)).ln());
        let ln2_x = Expr::product(vec![ln2, Expr::var("x")]);
        let mut any = |_: &Expr| true;
        assert!(Polynomial::from_expr(&ln2_x, &mut HashMap::new(), &mut any).is_some());
        let sin_ln2_x = Expr::unary(UnaryOp::Sin, ln2_x);
        assert!(Polynomial::from_expr(&sin_ln2_x, &mut HashMap::new(), &mut any).is_none());

        let x = Expr::var("x");
        let mut only_x = |e: &Expr| *e == x;
        let mut cache = HashMap::new();
        assert!(Polynomial::from_expr(&parse("x^2 + 1"), &mut cache, &mut only_x).is_some());
        let mut cache = HashMap::new();
        assert!(Polynomial::from_expr(&parse("x + y"), &mut cache, &mut only_x).is_none());
    }

    #[test]
    fn coefficients() {
        let x = Expr::var("x");
        let test = |input, expected: Vec<&str>| {
            let p = read(input).unwrap();
            let cs = p.coefficients(&x).iter().map(dump).collect::<Vec<_>>();
            assert_eq!(cs, expected, "{input}");
        };

        test(
            "(x + y + 1)^2",
            vec![
                "(Plus 1 (Times 2 y) (Pow y 2))",
                "(Plus 2 (Times 2 y))",
                "1",
            ],
        );
        test(
            "sin⁻¹(y) x^2 - sin⁻¹(y) x^2 + x",
            vec!["(Times 0 (Asin y))", "(Plus 1 (Times 0 (Asin y)))"],
        );
    }

    #[test]
    fn checked_pow() {
        let p = read("sin⁻¹(x)").unwrap().checked_pow(0).unwrap();
        assert_eq!(dump(&p), "(Plus 1 (Times 0 (Asin x)))");
        let p = read("x + 1").unwrap().checked_pow(2).unwrap();
        assert_eq!(dump(&p), "(Plus 1 (Times 2 x) (Pow x 2))");
    }

    #[test]
    fn substitute() {
        let x = Expr::var("x");
        let test = |input, by, expected| {
            let p = read(input).unwrap().substitute(&x, &read(by).unwrap());
            assert_eq!(p.map(|p| dump(&p)).as_deref(), Some(expected), "{input}");
        };

        test(
            "x^2 + 2 x y",
            "y - 1",
            "(Plus 1 (Times -4 y) (Times 3 (Pow y 2)))",
        );
        test("y", "2", "y");
        // The result is undefined where sin⁻¹(y) is.
        test("x - x + 1", "sin⁻¹(y)", "(Plus 1 (Times 0 (Asin y)))");
    }

    #[test]
    fn divide() {
        let test = |z, w, expected: Option<(&str, &str)>| {
            let qr = read(z).unwrap().divide(&read(w).unwrap()).map(|(q, r)| {
                (
                    dump(&Polynomial::constant(q)),
                    dump(&Polynomial::constant(r)),
                )
            });
            let qr = qr.as_ref().map(|(q, r)| (q.as_str(), r.as_str()));
            assert_eq!(qr, expected, "{z} / {w}");
        };

        test("2 x + 2 i y + 3", "x + i y", Some(("2", "3")));
        test("(x + 1)^2", "x^2 + 2 x", Some(("1", "1")));
        test("x + 2 y", "x + y", None);
        // The domains differ.
        test("sin⁻¹(x) - sin⁻¹(x) + y", "y", None);
    }
}
