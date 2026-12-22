use crate::{
    algebra::{ComplexConstant, Polynomial},
    ast::{BinaryOp, Expr, NaryOp, TernaryOp, UnaryOp, ValueType},
    binary, constant, nary,
    polynomial::RationalFunction,
    real::Real,
    unary, var, vars,
    vars::VarSet,
    visit::{
        replace_all, simplify, traverse_expr_mut, ExpandComplexFunctions, FoldSymbolicConstants,
        VisitCache, VisitMut,
    },
};
use inari::{interval, DecInterval, Decoration, Interval};
use rug::{Integer, Rational};
use std::collections::HashMap;

/// The parameters t, m, and n.
const PARAMS: VarSet = vars!(VarSet::M | VarSet::N | VarSet::T);

/// The name of the variable that stands for σ; see [`ChangeOfVariables`].
const SIGMA: &str = "#σ";

/// The name of the variable that stands for u; see [`ChangeOfVariables`].
const U: &str = "#u";

/// Rewrites an expression e that depends only on the parameters t, m, and n so that it can be
/// evaluated tightly whether or not they are large. e is viewed as a rational function of
/// a variable s, which is a parameter or a carefully chosen linear combination of two parameters.
/// Over a wide range where |s| is large, e evaluated as written can be as wide as ∞/∞ or ∞ − ∞,
/// so its numerator and denominator are divided by their highest powers of s,
/// which makes both of them bounded.
///
/// Precondition: [`NormalizePowers`] and then [`RewriteFractions`] have been applied
/// to the expression.
///
/// [`NormalizePowers`]: crate::visit::NormalizePowers
/// [`RewriteFractions`]: crate::visit::RewriteFractions
#[derive(Default)]
pub(crate) struct RewriteRationalFunctions {
    is_bounded: IsBounded,
    affine_polynomials: AffinePolynomials,
    sigma_polynomials: SigmaPolynomials,
    cache: VisitCache,
}

impl RewriteRationalFunctions {
    /// Returns `e` transformed, or `None` if `e` is not to be transformed.
    ///
    /// If `e` depends on exactly one parameter, s is that parameter. If `e` depends on exactly two,
    /// s is each of those given by [`complex_parameters`] in turn, until `e` is transformed.
    fn rewrite(&mut self, e: &Expr) -> Option<Expr> {
        if !has_parameters_in_denominator(e) {
            return None;
        }
        if [VarSet::T, VarSet::N, VarSet::M].contains(&e.vars) {
            let s = e.subexprs().find(|e| matches!(e, var!(_)))?;
            return self.rewrite_with(e, Parameter::Real(s));
        }
        complex_parameters(e, &mut |x| self.affine_polynomials.get(x))
            .into_iter()
            .find_map(|param| self.rewrite_with(e, Parameter::Complex(&param)))
    }

    /// Transforms the operands of the sum or the product `e` that depend only on the same
    /// parameters together, and visits the other operands. Returns `None` if no operands
    /// are transformed.
    ///
    /// Expressions are visited top-down, so `e` has been tried as a whole before.
    fn rewrite_partial(&mut self, e: &Expr) -> Option<Expr> {
        let nary!(op @ (NaryOp::Plus | NaryOp::Times), xs) = e else {
            return None;
        };
        // Nested sums or products are flattened only if some of the operands are transformed,
        // so that the structure is kept for the other transformations.
        let mut operands = vec![];
        flatten(*op, xs, &mut operands);
        let mut sets = vec![];
        for x in &operands {
            if !x.vars.is_empty() && PARAMS.contains(x.vars) && !sets.contains(&x.vars) {
                sets.push(x.vars);
            }
        }
        let mut rewritten = vec![];
        for s in sets {
            let group = operands
                .iter()
                .filter(|x| x.vars == s)
                .map(|&x| x.clone())
                .collect::<Vec<_>>();
            if group.len() < 2 || group.len() == operands.len() {
                // A single operand is visited on its own, and the whole has been tried.
                continue;
            }
            let g = Expr::nary(*op, group);
            if let Some(r) = self.rewrite(&g) {
                rewritten.push((s, r));
            }
        }
        if rewritten.is_empty() {
            return None;
        }

        let mut xs = operands
            .into_iter()
            .filter(|x| !rewritten.iter().any(|(s, _)| x.vars == *s))
            .cloned()
            .collect::<Vec<_>>();
        for x in &mut xs {
            self.visit_expr_mut(x);
        }
        xs.extend(rewritten.into_iter().map(|(_, r)| r));
        Some(Expr::nary(*op, xs))
    }

    /// Returns `if(|s| < 1, e, intersect(e, L(u)))`, where s is `s`, u = s^(1/d),
    /// and d is the root degree, or `None` if `e` is not to be transformed; see [`root_degree`].
    ///
    /// L(u) = B u^(p - q) Π(u) / Θ(u), where:
    ///
    /// - B is the product of the bounded factors of `e`, and R is that of the other factors;
    ///   see [`split_bounded_factors`].
    /// - P(u) / Q(u) is R as a single fraction that is undefined exactly where R is,
    ///   and P(u) and Q(u) are polynomials in u; see [`ChangeOfVariables`]
    ///   and [`RationalFunctions::get`].
    /// - p and q are the degrees of P(u) and Q(u).
    /// - Π(u) = u^-p P(u) and Θ(u) = u^-q Q(u) are written as polynomials in u^-1.
    ///
    /// L(u) is undefined exactly where `e` is, since Θ(u) vanishes exactly where Q(u) does
    /// if u ≠ 0. L(u) is intersected with `e`, since it can be looser than `e`,
    /// e.g., near the zeros of Q(u).
    ///
    /// `e` is transformed only if:
    ///
    /// - R is loose, since L(u) adds to the cost of evaluation;
    ///   see [`RationalFunctions::is_loose`]. If s is complex and R is a sum,
    ///   the leading terms of R must cancel out, so that the terms of R can be transformed
    ///   with different complex parameters otherwise.
    /// - q > 0.
    /// - If s is complex and the leading coefficient of Q(u) depends on σ = sgn(s̄)^2,
    ///   it is away from 0 for all σ on the unit circle, on which σ lies unless s = 0;
    ///   see [`SigmaPolynomials::is_away_from_zero`].
    fn rewrite_with(&mut self, e: &Expr, s: Parameter) -> Option<Expr> {
        use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
        let (bounded_factors, rest) = split_bounded_factors(e, &mut |x| self.is_bounded.get(x));

        let mut affine_polynomial = |x: &Expr| self.affine_polynomials.get(x);
        let root_degree =
            root_degree(&rest, &mut |x| s.is_s(x, &mut affine_polynomial)).to_i32()?;
        let mut change = ChangeOfVariables::new(s, root_degree, affine_polynomial);
        let rest = change.apply(&rest);

        let mut is_zero = |x: &Expr| self.sigma_polynomials.is_zero(x, |x| change.undo(x));
        let mut rational_functions =
            RationalFunctions::new(|x| self.is_bounded.get(x), &mut is_zero);
        let mut f = rational_functions.get(&rest)?;
        let loose = match (&rest, s) {
            (nary!(Plus, xs), Parameter::Complex(_)) => rational_functions.cancels(&rest, xs),
            _ => rational_functions.is_loose(&rest),
        };
        if !loose {
            return None;
        }

        f.trim(is_zero);
        let b_q = f.q.leading_coefficient();
        if b_q.subexprs().any(|x| matches!(x, var!(x) if x == SIGMA))
            && !self.sigma_polynomials.is_away_from_zero(b_q)
        {
            return None;
        }
        if f.q.degree() == 0 {
            // `e` is a polynomial.
            return None;
        }

        // |s| - 1 < 0
        let s_is_small = Expr::unary(
            BooleLtZero,
            Expr::sum(vec![Expr::unary(Abs, s.expr().clone()), Expr::minus_one()]),
        );
        if let Parameter::Complex(_) = s {
            f = f.map_coefficients(|a| self.sigma_polynomials.collect(a));
        }
        let l = f.reversed_form(&placeholder(U));
        let l = Expr::product(
            bounded_factors
                .into_iter()
                .chain([change.undo(&l)])
                .collect(),
        );
        Some(Expr::ternary(
            IfThenElse,
            s_is_small,
            e.clone(),
            Expr::binary(Intersect, e.clone(), l),
        ))
    }
}

impl VisitMut for RewriteRationalFunctions {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        if let binary!(BinaryOp::Intersect, _, y) = e {
            // A result of `RewriteFractions`: intersect(z/w, q + r/w).
            // For large values of the parameters, q + r/w is tighter than z/w,
            // so only its subexpressions are visited.
            traverse_expr_mut(self, y);
            y.update_metadata();
            return;
        }
        if let Some(new_e) = self.rewrite(e).or_else(|| self.rewrite_partial(e)) {
            *e = new_e;
        } else {
            traverse_expr_mut(self, e);
        }
    }
}

/// The change of variables from the parameters to u = s^(1/d) and σ, where d is the root degree;
/// see [`root_degree`] and [`ComplexParameter`]. u and σ are written as the variables [`U`]
/// and [`SIGMA`].
struct ChangeOfVariables<'a, A> {
    s: Parameter<'a>,
    root_degree: i32,
    affine_polynomial: A,
    /// The results of [`Self::apply`].
    cache: HashMap<Expr, Expr>,
}

impl<'a, A: FnMut(&Expr) -> Option<Polynomial>> ChangeOfVariables<'a, A> {
    fn new(s: Parameter<'a>, root_degree: i32, affine_polynomial: A) -> Self {
        Self {
            s,
            root_degree,
            affine_polynomial,
            cache: HashMap::new(),
        }
    }

    /// Returns `e` written in terms of u and σ:
    ///
    /// - s is replaced with u^d, and s^a with u^(a d) if a d is a nonzero [`i32`].
    /// - If s is complex, each other maximal subexpression λ s + μ s̄ + c that is affine
    ///   in the parameters is replaced with (λ + μ σ) u^d + c.
    ///
    /// Only the places that [`RationalFunctions::get`] looks into are searched: the operands
    /// of sums and products, the bases of nonzero integer powers, and the first operands
    /// of intersections.
    fn apply(&mut self, e: &Expr) -> Expr {
        if let Some(x) = self.cache.get(e) {
            return x.clone();
        }
        let x = self.apply_impl(e);
        self.cache.insert(e.clone(), x.clone());
        x
    }

    fn apply_impl(&mut self, e: &Expr) -> Expr {
        use {BinaryOp::*, NaryOp::*};
        if e.constant {
            return e.clone();
        }
        match self.s {
            Parameter::Real(_) if matches!(e, var!(_)) => {
                return Self::power_of_u(self.root_degree);
            }
            Parameter::Complex(param) => {
                if let Some(d) = (self.affine_polynomial)(e).and_then(|p| param.decompose(&p)) {
                    return d.in_terms_of(&Self::power_of_u(self.root_degree), &placeholder(SIGMA));
                }
            }
            _ => (),
        }
        match e {
            binary!(Intersect, x, y) => Expr::binary(Intersect, self.apply(x), y.clone()),
            binary!(Pow, x, constant!(a)) if self.s.is_s(x, &mut self.affine_polynomial) => a
                .rational()
                .and_then(|a| nonzero_integer(&Rational::from(a * self.root_degree).into()))
                .map_or_else(|| e.clone(), |k| Self::power_of_u(k)),
            binary!(Pow, x, constant!(a)) if nonzero_integer(a).is_some() => {
                Expr::binary(Pow, self.apply(x), Expr::constant(a.clone()))
            }
            nary!(op @ (Plus | Times), xs) => {
                Expr::nary(*op, xs.iter().map(|x| self.apply(x)).collect())
            }
            _ => e.clone(),
        }
    }

    /// Returns u^`k`.
    fn power_of_u(k: i32) -> Expr {
        match k {
            1 => placeholder(U),
            _ => Expr::binary(
                BinaryOp::Pow,
                placeholder(U),
                Expr::constant(Rational::from(k).into()),
            ),
        }
    }

    /// Returns `e` with u and σ replaced with the expressions in the parameters
    /// that they stand for. u^k is replaced as follows:
    ///
    /// - If d = 1, with s^k.
    /// - If d > 1 and s is real, with (s^(1/d))^k to keep the domain.
    ///   s^(k/d) is defined for s < 0 if k/d is an integer.
    /// - If d > 1 and s is complex, with s^(k/d).
    ///   (s^(1/d))^k has the same value but can be enclosed more loosely,
    ///   since the real and imaginary parts of s^(1/d) are enclosed independently.
    fn undo(&self, e: &Expr) -> Expr {
        use BinaryOp::*;
        let s = self.s.expr();
        let u = match self.root_degree {
            1 => s.clone(),
            d => Expr::binary(
                Pow,
                s.clone(),
                Expr::constant(Rational::from((1, d)).into()),
            ),
        };
        let mut e = e.clone();
        replace_all(&mut e, |x| match x {
            var!(x) if x == U => Some(u.clone()),
            var!(x) if x == SIGMA => self.s.sigma().cloned(),
            binary!(Pow, binary!(Pow, x, constant!(a)), constant!(n))
                if x == s && s.ty == ValueType::Complex =>
            {
                // (s^a)^n /; a ∉ ℤ ∧ n ∈ ℤ → s^(a n)
                let (a, n) = (a.rational()?, n.rational()?);
                (!a.is_integer() && n.is_integer()).then(|| {
                    Expr::binary(Pow, s.clone(), Expr::constant(Rational::from(a * n).into()))
                })
            }
            _ => None,
        });
        e
    }
}

/// Converts expressions in u and σ to rational functions of u,
/// and tests whether the converted expressions are loose; see [`ChangeOfVariables`].
struct RationalFunctions<B, Z> {
    is_bounded: B,
    is_zero: Z,
    /// The results of [`Self::get`].
    cache: HashMap<Expr, Option<RationalFunction>>,
}

impl<B: FnMut(&Expr) -> bool, Z: FnMut(&Expr) -> bool> RationalFunctions<B, Z> {
    fn new(is_bounded: B, is_zero: Z) -> Self {
        Self {
            is_bounded,
            is_zero,
            cache: HashMap::new(),
        }
    }

    /// Returns the asymptotic exponent of `e`; see [`RationalFunction::asymptotic_exponent`].
    ///
    /// Precondition: [`Self::get`] has returned a value for `e`.
    fn asymptotic_exponent(&self, e: &Expr) -> i64 {
        self.cache[e].as_ref().unwrap().asymptotic_exponent()
    }

    /// Returns `true` if the leading terms of the sum `e` of `xs` cancel out
    /// and two or more of them are non-constant.
    ///
    /// A single non-constant leading term cancelling out with constants is harmless if it is tight,
    /// as q + r/w from [`RewriteFractions`] is in (q + r/w) - q.
    ///
    /// Precondition: [`Self::get`] has returned a value for `e`.
    ///
    /// [`RewriteFractions`]: crate::visit::RewriteFractions
    fn cancels(&self, e: &Expr, xs: &[Expr]) -> bool {
        if e.constant {
            return false;
        }
        let Some(max_exponent) = xs.iter().map(|x| self.asymptotic_exponent(x)).max() else {
            return false;
        };
        let non_constant_leading = xs
            .iter()
            .filter(|x| !x.constant && self.asymptotic_exponent(x) == max_exponent)
            .count();
        self.asymptotic_exponent(e) < max_exponent && non_constant_leading > 1
    }

    /// Returns `e` as P(u) / Q(u) that is undefined exactly where `e` is, where P(u) and Q(u)
    /// are polynomials in u with bounded coefficients. Constants, σ, and bounded subexpressions
    /// become coefficients. If `e` is a sum, the leading coefficients that are zero are removed.
    ///
    /// Returns `None` if `e` contains any of the following:
    ///
    /// - An unbounded subexpression that is not a rational function of u.
    /// - A fraction raised to a negative power; see [`RationalFunction::checked_pow`].
    /// - A subexpression of a degree higher than [`RationalFunction::MAX_DEGREE`].
    fn get(&mut self, e: &Expr) -> Option<RationalFunction> {
        if let Some(f) = self.cache.get(e) {
            return f.clone();
        }
        let f = self.get_impl(e);
        self.cache.insert(e.clone(), f.clone());
        f
    }

    fn get_impl(&mut self, e: &Expr) -> Option<RationalFunction> {
        use {BinaryOp::*, NaryOp::*};
        Some(match e {
            _ if e.constant => RationalFunction::constant(e.clone()),
            var!(x) if x == SIGMA => RationalFunction::constant(e.clone()),
            var!(x) if x == U => RationalFunction::var(),
            // A result of `RewriteFractions`, intersect(z/w, q + r/w), which is undefined exactly
            // where z/w is, and is tight for large |s|.
            binary!(Intersect, x, _) => self.get(x)?,
            binary!(Pow, x, constant!(a)) if let Some(n) = nonzero_integer(a) => {
                self.get(x)?.checked_pow(n)?
            }
            nary!(Plus, xs) => {
                let mut f = self.get(&xs[0])?;
                for x in &xs[1..] {
                    f = f.checked_add(&self.get(x)?)?;
                }
                f.trim(&mut self.is_zero);
                f
            }
            nary!(Times, xs) => {
                let mut f = self.get(&xs[0])?;
                for x in &xs[1..] {
                    f = f.checked_mul(&self.get(x)?)?;
                }
                f
            }
            _ if (self.is_bounded)(e) => RationalFunction::constant(e.clone()),
            _ => return None,
        })
    }

    /// Returns `true` if `e` contains, as |s| → ∞, a product of the form ∞ · 0
    /// or a sum whose leading terms cancel out; see [`Self::cancels`].
    ///
    /// Precondition: [`Self::get`] has returned a value for `e`.
    fn is_loose(&self, e: &Expr) -> bool {
        use {BinaryOp::*, NaryOp::*};
        match e {
            _ if e.constant => false,
            binary!(Pow, x, constant!(a)) if nonzero_integer(a).is_some() => self.is_loose(x),
            nary!(Plus, xs) => self.cancels(e, xs) || xs.iter().any(|x| self.is_loose(x)),
            nary!(Times, xs) => {
                // ∞ · 0
                let infinity_times_zero = xs.iter().any(|x| self.asymptotic_exponent(x) < 0)
                    && xs.iter().any(|x| self.asymptotic_exponent(x) > 0);
                infinity_times_zero || xs.iter().any(|x| self.is_loose(x))
            }
            _ => false,
        }
    }
}

/// Tests whether expressions that depend only on the parameters are bounded.
#[derive(Default)]
struct IsBounded {
    expander: ExpandComplexFunctions,
    cache: HashMap<Expr, bool>,
}

impl IsBounded {
    fn get(&mut self, e: &Expr) -> bool {
        if let Some(&b) = self.cache.get(e) {
            return b;
        }
        let mut x = self.expander.expanded(e);
        let entire = Expr::constant(DecInterval::ENTIRE.into());
        replace_all(&mut x, |x| matches!(x, var!(_)).then(|| entire.clone()));
        FoldSymbolicConstants::default().visit_expr_mut(&mut x);
        simplify(&mut x);
        let bounded = |x: &Expr| matches!(x, constant!(a) if a.interval().iter().all(|x| x.x.is_common_interval()));
        let b = match &x {
            binary!(BinaryOp::Complex, re, im) => bounded(re) && bounded(im),
            _ => bounded(&x),
        };
        self.cache.insert(e.clone(), b);
        b
    }
}

/// Converts affine expressions to polynomials in their variables.
#[derive(Default)]
struct AffinePolynomials {
    expander: ExpandComplexFunctions,
    cache: HashMap<Expr, Option<Polynomial>>,
}

impl AffinePolynomials {
    /// Returns `e` as a polynomial in its variables if `e` is structurally affine in them;
    /// see [`is_structurally_affine`].
    fn get(&mut self, e: &Expr) -> Option<Polynomial> {
        if !is_structurally_affine(e) {
            return None;
        }
        if let Some(p) = self.cache.get(e) {
            return p.clone();
        }
        let p = Polynomial::from_expr(&self.expander.expanded(e), &mut HashMap::new(), &mut |x| {
            matches!(x, var!(_))
        });
        self.cache.insert(e.clone(), p.clone());
        p
    }
}

/// Tests and transforms the coefficients of rational functions as polynomials in σ;
/// see [`ComplexParameter`].
#[derive(Default)]
struct SigmaPolynomials {
    expander: ExpandComplexFunctions,
    /// The cache of [`Polynomial::from_expr`].
    cache: HashMap<Expr, Option<Polynomial>>,
}

impl SigmaPolynomials {
    /// Returns `a` collected into c_0 + c_1 σ + … + c_k σ^k with constants c_0, …, c_k,
    /// if `a` is a polynomial in σ; see [`Self::get`].
    /// If `a` is a product of degree 2 or higher in σ, it is intersected with the polynomial
    /// instead, since the magnitude of the product is tighter than that of the polynomial,
    /// while the polynomial keeps the correlation between the factors, e.g., 1 - σ^2
    /// for (1 + σ)(1 - σ).
    fn collect(&mut self, a: Expr) -> Expr {
        let Some(p) = self.get(&a) else {
            return a;
        };
        let collected = p.to_expr();
        if !matches!(a, nary!(NaryOp::Plus, _))
            && p.degree(&placeholder(SIGMA)) >= 2
            && !collected.is_certainly_zero()
        {
            Expr::binary(BinaryOp::Intersect, a, collected)
        } else {
            collected
        }
    }

    /// Returns `a` as a polynomial in σ if `a` is built from constants and σ by sums, products,
    /// positive integer powers, and intersections, which are replaced with their first operands.
    fn get(&mut self, a: &Expr) -> Option<Polynomial> {
        use BinaryOp::*;
        let mut a = a.clone();
        let expander = &mut self.expander;
        replace_all(&mut a, |x| match x {
            _ if x.constant
                && x.ty == ValueType::Complex
                && !matches!(x, binary!(Complex, _, _)) =>
            {
                Some(expander.expanded(x))
            }
            binary!(Intersect, x, _) => Some(x.clone()),
            _ => None,
        });
        Polynomial::from_expr(
            &a,
            &mut self.cache,
            &mut |x| matches!(x, var!(x) if x == SIGMA),
        )
    }

    /// Returns `true` if `a` is a polynomial in σ that is certainly away from 0 for all σ
    /// on the unit circle; see [`Self::get`].
    ///
    /// The factors of a product and the base of a positive integer power are tested first,
    /// since evaluating the expanded polynomial over an arc of the circle can overestimate
    /// its range much, e.g., for (5/4 - 3σ/4)^6.
    fn is_away_from_zero(&mut self, a: &Expr) -> bool {
        use {BinaryOp::*, NaryOp::*};
        match a {
            binary!(Pow, x, constant!(n))
                if n.rational().is_some_and(|n| n.is_integer() && *n > 0)
                    && self.is_away_from_zero(x) =>
            {
                true
            }
            nary!(Times, xs) if xs.iter().all(|x| self.is_away_from_zero(x)) => true,
            _ => self.get(a).is_some_and(|p| {
                p.coefficients(&placeholder(SIGMA))
                    .iter()
                    .map(Polynomial::as_constant)
                    .collect::<Option<Vec<_>>>()
                    .is_some_and(|cs| is_away_from_zero_on_unit_circle(&cs))
            }),
        }
    }

    /// Returns `true` if `a` is certainly zero. If `a` is a polynomial in σ,
    /// it is tested as one; see [`Self::get`]. Otherwise, `undo(a)` is tested,
    /// which is `a` with σ written in terms of the parameters.
    fn is_zero(&mut self, a: &Expr, undo: impl FnOnce(&Expr) -> Expr) -> bool {
        if let Some(p) = self.get(a) {
            return p.is_certainly_zero();
        }
        match &self.expander.expanded(&undo(a)) {
            binary!(BinaryOp::Complex, re, im) => re.is_certainly_zero() && im.is_certainly_zero(),
            x => x.is_certainly_zero(),
        }
    }
}

/// The real or complex parameter s; see [`RewriteRationalFunctions`].
#[derive(Clone, Copy)]
enum Parameter<'a> {
    /// One of t, m, and n.
    Real(&'a Expr),
    /// Made of two of t, m, and n.
    Complex(&'a ComplexParameter),
}

impl<'a> Parameter<'a> {
    fn expr(self) -> &'a Expr {
        match self {
            Self::Real(s) => s,
            Self::Complex(param) => &param.s,
        }
    }

    /// Returns `true` if `x` is s.
    fn is_s(
        self,
        x: &Expr,
        affine_polynomial: &mut impl FnMut(&Expr) -> Option<Polynomial>,
    ) -> bool {
        match self {
            Self::Real(_) => matches!(x, var!(_)),
            Self::Complex(param) => affine_polynomial(x)
                .and_then(|p| param.decompose(&p))
                .is_some_and(|d| d.is_s()),
        }
    }

    /// Returns σ if s is complex.
    fn sigma(self) -> Option<&'a Expr> {
        match self {
            Self::Real(_) => None,
            Self::Complex(param) => Some(&param.sigma),
        }
    }
}

/// A complex parameter s = α t₁ + β t₂ made of two parameters t₁ and t₂, where α and β
/// are constants such that Im(ᾱ β) ≠ 0, i.e., they are linearly independent over ℝ.
///
/// Since t₁ and t₂ are real, γ t₁ + δ t₂ + c, where γ, δ, and c are constants,
/// is λ s + μ s̄ + c for unique constants λ and μ, and |γ t₁ + δ t₂| → ∞
/// as |t₁| + |t₂| → ∞ if and only if |λ| ≠ |μ|.
///
/// With σ = sgn(s̄)^2 = sgn(s̄^2), which is on the unit circle unless s = 0, s̄ = σ s holds
/// everywhere, including at s = 0, thus λ s + μ s̄ + c = (λ + μ σ) s + c. σ introduces
/// no branch cut, since sgn has none.
struct ComplexParameter {
    s: Expr,
    conj_s: Expr,
    /// σ, which is evaluated as intersect(sgn(s̄)^2, sgn(s̄^2)), since sgn(s̄)^2 is tight
    /// where arg s varies little, and sgn(s̄^2) is tighter where it varies much.
    sigma: Expr,
    /// t₁ and t₂ with (β̄ s - β s̄) / d and (α s̄ - ᾱ s) / d, which they are equal to,
    /// as polynomials in s and s̄, where d = α β̄ - ᾱ β.
    params: [(Expr, Polynomial); 2],
}

impl ComplexParameter {
    /// Returns `p` with the constant term dropped as a complex parameter
    /// if it is α t₁ + β t₂ with Im(ᾱ β) certainly nonzero.
    fn new(p: &Polynomial) -> Option<Self> {
        use {BinaryOp::*, UnaryOp::*};
        let [t1, t2] = p.indeterminates() else {
            return None;
        };
        let (_, [alpha, beta]) = p.affine_coefficients([t1, t2])?;
        let alpha_conj_beta = alpha.conj() * beta.clone();
        if !alpha_conj_beta.im.is_certainly_nonzero() {
            return None;
        }
        let mut s = Expr::sum(
            [(&alpha, t1), (&beta, t2)]
                .into_iter()
                .map(|(c, t)| Expr::product(vec![c.to_expr(!c.im.is_certainly_zero()), t.clone()]))
                .collect(),
        );
        simplify(&mut s);
        let conj_s = Expr::unary(Conj, s.clone());
        let sigma = Expr::binary(
            Intersect,
            Expr::binary(Pow, Expr::unary(Sign, conj_s.clone()), Expr::two()),
            Expr::unary(Sign, Expr::binary(Pow, conj_s.clone(), Expr::two())),
        );
        // Cramer's rule applied to s = α t₁ + β t₂ and s̄ = ᾱ t₁ + β̄ t₂.
        let d = alpha_conj_beta.conj() - alpha_conj_beta;
        let s_poly = Polynomial::indeterminate(&s)?;
        let conj_s_poly = Polynomial::indeterminate(&conj_s)?;
        let form = |a: ComplexConstant, b: ComplexConstant| {
            let a_s = Polynomial::constant(a / d.clone()).checked_mul(&s_poly)?;
            let b_conj_s = Polynomial::constant(b / d.clone()).checked_mul(&conj_s_poly)?;
            Some(&a_s + &b_conj_s)
        };
        let params = [
            (t1.clone(), form(beta.conj(), -beta.clone())?),
            (t2.clone(), form(-alpha.conj(), alpha.clone())?),
        ];
        Some(Self {
            s,
            conj_s,
            sigma,
            params,
        })
    }

    /// Returns the decomposition of `p` if `p` is γ t₁ + δ t₂ + c.
    fn decompose(&self, p: &Polynomial) -> Option<Decomposition> {
        let [(t1, p1), (t2, p2)] = &self.params;
        let q = p.substitute(t1, p1)?.substitute(t2, p2)?;
        let (c, [lambda, mu]) = q.affine_coefficients([&self.s, &self.conj_s])?;
        Some(Decomposition { lambda, mu, c })
    }
}

/// A polynomial γ t₁ + δ t₂ + c written as λ s + μ s̄ + c; see [`ComplexParameter`].
struct Decomposition {
    lambda: ComplexConstant,
    mu: ComplexConstant,
    c: ComplexConstant,
}

impl Decomposition {
    /// Returns (λ + μ σ) s + c, where s is `s` and σ is `sigma`.
    /// Returns `s` if [`Self::is_s`] returns `true`.
    fn in_terms_of(&self, s: &Expr, sigma: &Expr) -> Expr {
        if self.is_s() {
            return s.clone();
        }
        let lambda = self.lambda.to_expr(true);
        let mu_sigma = Expr::product(vec![self.mu.to_expr(true), sigma.clone()]);
        let c = self.c.to_expr(true);
        let a = match (self.lambda.is_certainly_zero(), self.mu.is_certainly_zero()) {
            (true, true) => return c,
            (false, true) => lambda,
            (true, false) => mu_sigma,
            (false, false) => Expr::sum(vec![lambda, mu_sigma]),
        };
        Expr::sum(vec![Expr::product(vec![a, s.clone()]), c])
    }

    /// Returns `true` if (λ, μ, c) is certainly (1, 0, 0).
    fn is_s(&self) -> bool {
        (self.lambda.clone() - ComplexConstant::one()).is_certainly_zero()
            && self.mu.is_certainly_zero()
            && self.c.is_certainly_zero()
    }
}

/// Returns the [`ComplexParameter`]s made of the two parameters that `e` depends on,
/// which are the sums in `e` that are affine in them with the constant terms dropped.
/// Those from the denominators come first, so that the denominator can have constant coefficients.
fn complex_parameters(
    e: &Expr,
    affine_polynomial: &mut impl FnMut(&Expr) -> Option<Polynomial>,
) -> Vec<ComplexParameter> {
    let mut params: Vec<ComplexParameter> = vec![];
    for x in denominators(e).flat_map(Expr::subexprs).chain(e.subexprs()) {
        if !matches!(x, nary!(NaryOp::Plus, _)) || x.vars != e.vars {
            continue;
        }
        let Some(param) = affine_polynomial(x).and_then(|p| ComplexParameter::new(&p)) else {
            continue;
        };
        if !params.iter().any(|p| p.s == param.s) {
            params.push(param);
        }
    }
    params
}

/// Returns the bases of the powers in `e` with negative exponents, except constants.
fn denominators(e: &Expr) -> impl Iterator<Item = &Expr> {
    e.subexprs().filter_map(|x| match x {
        binary!(BinaryOp::Pow, x, constant!(a))
            if !x.constant && a.rational().is_some_and(|a| *a < 0) =>
        {
            Some(x)
        }
        _ => None,
    })
}

/// Appends the operands of `xs` to `operands`, flattening nested `op`s.
fn flatten<'a>(op: NaryOp, xs: &'a [Expr], operands: &mut Vec<&'a Expr>) {
    for x in xs {
        match x {
            nary!(op2, ys) if *op2 == op => flatten(op, ys, operands),
            _ => operands.push(x),
        }
    }
}

/// Returns `true` if `e` depends only on the parameters and has a denominator that depends on them.
fn has_parameters_in_denominator(e: &Expr) -> bool {
    !e.vars.is_empty() && PARAMS.contains(e.vars) && denominators(e).next().is_some()
}

/// Returns `true` if c_0 + c_1 σ + … + c_k σ^k, where `cs` is (c_0, …, c_k),
/// is certainly away from 0 for all σ on the unit circle.
fn is_away_from_zero_on_unit_circle(cs: &[ComplexConstant]) -> bool {
    const ARCS: u32 = 64;
    let hull = |x: &Expr| {
        let x = x.eval()?;
        let x = x.interval();
        (x.decoration() >= Decoration::Def).then(|| {
            x.iter()
                .fold(Interval::EMPTY, |acc, x| acc.convex_hull(x.x))
        })
    };
    let Some(cs) = cs
        .iter()
        .map(|c| Some((hull(&c.re)?, hull(&c.im)?)))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let Some((&leading, rest)) = cs.split_last() else {
        return false;
    };
    (0..ARCS).all(|k| {
        let theta = Interval::TAU
            * interval!(k as f64 / ARCS as f64, (k + 1) as f64 / ARCS as f64).unwrap();
        let (cos, sin) = (theta.cos(), theta.sin());
        let (re, im) = rest.iter().rev().fold(leading, |(re, im), &(a, b)| {
            (re * cos - im * sin + a, re * sin + im * cos + b)
        });
        !(re.contains(0.0) && im.contains(0.0))
    })
}

/// Returns `true` if `e` is built from constants and variables by sums, products with at most
/// one factor that is not constant, and complex conjugation, thus is affine in its variables.
fn is_structurally_affine(e: &Expr) -> bool {
    use {NaryOp::*, UnaryOp::*};
    match e {
        _ if e.constant => true,
        var!(_) => true,
        unary!(Conj, x) => is_structurally_affine(x),
        nary!(Plus, xs) => xs.iter().all(is_structurally_affine),
        nary!(Times, xs) => {
            xs.iter().filter(|x| !x.constant).count() <= 1 && xs.iter().all(is_structurally_affine)
        }
        _ => false,
    }
}

/// Returns `a` as an [`i32`] if it is a nonzero integer.
fn nonzero_integer(a: &Real) -> Option<i32> {
    a.rational()
        .filter(|a| a.is_integer())
        .and_then(|a| a.numer().to_i32())
        .filter(|&n| n != 0)
}

/// Returns the variable named `name`, which is [`U`] or [`SIGMA`].
fn placeholder(name: &str) -> Expr {
    let mut x = Expr::var(name);
    x.ty = ValueType::Complex;
    x
}

/// Returns the root degree d, the least common multiple of the denominators of the exponents
/// of the powers of s in `e`, where `is_s` returns `true` for s. Only the places
/// that [`RationalFunctions::get`] looks into are searched; see [`ChangeOfVariables::apply`].
///
/// u = s^(1/d) is used in place of s, so that each s^a in `e` is u^(a d), an integer power of u.
/// s = u^d holds wherever `e` is defined, since a non-integer power of s is undefined for s < 0
/// if s is real. If s is complex, s^a = u^(a d) holds for the principal powers
/// everywhere, since Log u = Log(s) / d, whose imaginary part is in (−π/d, π/d],
/// thus the transformed expression has the same branch cut as `e`.
fn root_degree(e: &Expr, is_s: &mut impl FnMut(&Expr) -> bool) -> Integer {
    use {BinaryOp::*, NaryOp::*};
    match e {
        binary!(Intersect, x, _) => root_degree(x, is_s),
        binary!(Pow, x, constant!(a)) if is_s(x) => {
            a.rational().map_or(Integer::from(1), |a| a.denom().clone())
        }
        binary!(Pow, x, constant!(a)) if nonzero_integer(a).is_some() => root_degree(x, is_s),
        nary!(Plus | Times, xs) => xs
            .iter()
            .fold(Integer::from(1), |acc, x| acc.lcm(&root_degree(x, is_s))),
        _ => Integer::from(1),
    }
}

/// Splits `e` into the factors that are bounded functions of the parameters and the product
/// of the other factors. Keeping a bounded factor such as exp(i s) as it is in L(u)
/// lets [`ExpandComplexFunctions::abs`] factor out |exp(i s)| = 1.
fn split_bounded_factors(
    e: &Expr,
    is_bounded: &mut impl FnMut(&Expr) -> bool,
) -> (Vec<Expr>, Expr) {
    let mut factors = vec![];
    flatten(NaryOp::Times, std::slice::from_ref(e), &mut factors);
    let (bounded, others): (Vec<Expr>, Vec<Expr>) = factors.into_iter().cloned().partition(|x| {
        // A function of the parameters, not a parameter itself, a power, or a sum.
        !matches!(
            x,
            var!(_) | binary!(BinaryOp::Pow, _, _) | nary!(NaryOp::Plus, _)
        ) && !x.constant
            && is_bounded(x)
    });
    (bounded, Expr::product(others))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        context::Context,
        parse::parse_expr,
        ternary,
        visit::{
            expand_complex_functions, NormalizePowers, Parametrize, PreTransform, RewriteFractions,
            Substitute,
        },
    };

    #[test]
    fn rewrite_rational_functions() {
        use inari::{interval, Interval};

        let transform = |input: &str| {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            NormalizePowers::default().visit_expr_mut(&mut e);
            let mut v = ExpandComplexFunctions::default();
            RewriteFractions::new(&mut v).visit_expr_mut(&mut e);
            RewriteRationalFunctions::default().visit_expr_mut(&mut e);
            e
        };
        // Returns whether the whole of `input` is transformed.
        let rewritten =
            |input: &str| matches!(transform(input), ternary!(TernaryOp::IfThenElse, _, _, _));
        // Returns the number of the subexpressions of `input` that are transformed.
        let rewritten_count = |input: &str| {
            format!("{}", transform(input).dump_short())
                .matches("IfThenElse")
                .count()
        };

        assert!(rewritten("3t/(1 + t^3)"));
        assert!(rewritten("(t + i)^3/(t + 2)"));
        assert!(rewritten("1/(t - 2) + t/(t^2 + 3)"));
        assert!(rewritten("n/(n^2 + i)"));
        assert!(rewritten("m/(m^2 + 1)"));
        assert!(rewritten("t/(t^(1 + 1) + 1)"));
        // Bounded coefficients.
        assert!(rewritten("2t exp(i t)/(t^2 + 1)"));
        assert!(rewritten("(t + sin(t))/(t^2 + 1)"));
        assert!(rewritten("t sin(t)^20000/(t^2 + 1)"));
        assert!(rewritten("(1/t)^0 t^2/(t + 1)"));
        // Non-integer powers.
        assert!(rewritten("sqrt(t)/(t + 1)"));
        assert!(rewritten("t^(4/3)/(t^2 + 1)"));
        assert!(rewritten("(t + 1) t^(-4/3)"));
        assert!(rewritten("t^9 sqrt(t)^0/(t^10 + 1)"));
        // Inside the fractions transformed by `RewriteFractions`.
        assert!(rewritten("t (sqrt(t) + 1)/(sqrt(t) + 2) - t"));
        assert!(rewritten("sqrt(t) exp(i t)/(t + 1)"));
        // Powers inside function arguments are not considered.
        assert!(rewritten("sin(sqrt(t)) t/(t^2 + 1)"));
        // Sums whose leading terms cancel out.
        assert!(rewritten("1/(t + 1) - 1/(t + 2)"));
        assert!(rewritten("(t + 1)^3 - t^3 + 1/(t^2 + 1)"));
        // Including the fractions transformed by `RewriteFractions`.
        assert!(rewritten("t (t + 1)/(t + 2) - t"));
        assert!(rewritten("t ((t + 1)/(t + 2) - 1)"));
        assert!(rewritten("t/(t + 1) - t/(t + 2)"));
        // The leading terms cancel out only with constants, where q + r/w is tight.
        assert!(!rewritten("(t^2 + 1)/(t^2 + 2) - 1"));
        assert!(!rewritten("(t + i n)^2/((t + i n)^2 + 3i) - 1"));
        // No such products or sums.
        assert!(!rewritten("1/(t - 2) + 1/(t + 3)"));
        assert!(!rewritten("1/(t + 1)^8"));
        assert!(!rewritten("sin(t)^2/(t^2 + 1)"));
        // Polynomials.
        assert!(!rewritten("t^3 + t"));
        assert!(!rewritten("t^3 + sin(t)"));
        // Constant denominators in t.
        assert!(!rewritten("t/(cos(t) + 2)"));
        // No parameters except in a bounded factor.
        assert!(!rewritten("(1 + i) sin(1/|t + i n|)"));
        // Not a parameter.
        assert!(!rewritten("x/(x + 1)"));
        // Complex parameters.
        assert!(rewritten("(t + i n)^3/(t + i n + 3i)"));
        assert!(rewritten("(2t + 2i n)^2/(t + i n + 3i)"));
        assert!(rewritten("(t + i n/5)^2/(t + (i + 1) n/5 + 3)"));
        assert!(rewritten("(t + i (n + 1))^3/(t + i (n + 1) + 3i)"));
        assert!(rewritten("(t + i pi n)^5/((t + i pi n)^6 + 1)"));
        // λ = 1 and μ = 0 hold exactly for s itself even if its coefficients are not exact when squared,
        // thus σ does not appear.
        assert!(!format!(
            "{}",
            transform("1/(t + i pi n + 1) - 1/(t + i pi n + 2)").dump_short()
        )
        .contains("Sign"));
        // t - i n = σ s.
        assert!(rewritten("(t + i n)/((t - i n)^2 + 1)"));
        assert!(rewritten("~(t + i n)/((t + i n)^2 + 1)"));
        // t = (1 + σ) s/2, n = (1 - σ) s/(2i), and t^2 + n^2 = σ s^2.
        assert!(rewritten("t/(t + i n)"));
        assert!(rewritten("t n/((t + i n)^2 + 1)"));
        assert!(rewritten("(t + i n)/(t^2 + n^2 + 1)"));
        // The leading terms cancel out as polynomials in σ.
        assert!(rewritten("(t + i n)/(t^2 + n^2 + 1) - 1/(t - i n)"));
        // Real sums are not complex parameters.
        assert!(!rewritten("t/(t + n)"));
        assert!(!rewritten("(t + n)/((t + n)^2 + 1)"));
        // The leading coefficient of Q(u) is (5/4 - 3σ/4)^3, which is tested factor by factor.
        assert!(rewritten("sqrt(t + i n)/((t/2 + 2i n)^3 + 1)"));
        // The leading coefficient of Q(u) is (1 - i)/2 + (1 + i) σ/2, which vanishes at σ = i.
        assert!(!rewritten("(t + i n)^2/(t + n + 1)"));
        // Non-integer powers, whose bases must be s itself.
        assert!(rewritten("(t + i n)^(1/2)/(t + i n + 1)"));
        assert!(rewritten("(t + i n)^(-1/3) (t + i n)^2/(t + i n + 1)"));
        assert!(rewritten("(t + i n + 1) (t + i n)^(-4/3)"));
        // s = t + i n is tried first, but it is not the base 2t + 2i n, thus s = 2t + 2i n is used.
        assert!(rewritten("sqrt(2t + 2i n)/(t + i n + 1)"));
        assert!(rewritten("sqrt(t + i pi n)/(t + i pi n + 1)"));
        assert!(!rewritten("sqrt(t + i n + 1)/(t + i n + 2)"));
        // L(u) is written with powers of s, not with powers of its cube root.
        assert!(!format!(
            "{}",
            transform("(t + i n + 1) (t + i n)^(-4/3)").dump_short()
        )
        .contains("(Pow (Pow "));
        // Other pairs of parameters.
        assert!(rewritten("(m + i n)^3/(m + i n + 3i)"));
        assert!(rewritten("(t + i m)^3/(t + i m + 3i)"));
        // Three parameters.
        assert!(!rewritten("(t + i m + 2n)^3/(t + i m + 2n + 3i)"));
        // Unbounded coefficients.
        assert!(!rewritten("t sqrt(t + 1)/(t^2 + 1)"));
        assert!(!rewritten("t exp(t)/(t^2 + 1)"));
        // Inverting t/(t - 2) would lose the zero of t - 2,
        // and t/(t - 2) is transformed by `RewriteFractions` into 1 + 2/(t - 2) instead.
        assert_eq!(rewritten_count("1/(t/(t - 2))"), 0);
        // The fraction inside is transformed if possible.
        assert_eq!(rewritten_count("1/(t/(t^2 + 1))"), 1);
        // Transformed by `RewriteFractions` into 1 + 2i/(n - i) instead.
        assert!(!rewritten("(n + i)/(n - i)"));
        // The fractions inside q + r/w of the results of `RewriteFractions` are transformed if possible.
        assert_eq!(
            rewritten_count("(t/(t^2 + 1) + i + 1)/(t/(t^2 + 1) + i)"),
            1
        );
        // High degrees.
        assert!(rewritten("t/(t + 1)^16"));
        assert!(rewritten("(t + sin(t))^16/(t^2 + 1)"));
        assert!(rewritten("t^15/((t + i n)^16 + 1)"));
        assert!(rewritten("(t + i n + 1)^15/((t - i n + 2)^16 + 1)"));
        // Too high degrees.
        assert!(!rewritten("t/(t + 1)^17"));
        assert!(!rewritten("t/(t^9 + 1) + t/(t^9 + 2)"));
        assert!(!rewritten("t^10000000000/(t + 1)"));
        // The operands that depend only on the same parameter are transformed together.
        assert_eq!(rewritten_count("exp(i t) n/(n^2 + i)"), 1);
        assert_eq!(rewritten_count("exp(i t) n (n + 1)/(n^3 + i)"), 1);
        assert_eq!(rewritten_count("t/(t^2 + 1) + n/(n^2 + 1) + x"), 2);
        // The other operands are visited one by one.
        assert_eq!(rewritten_count("t/(t^2 + 1) + n t"), 1);
        assert_eq!(rewritten_count("t/(t^9 + 1) + t/(t^9 + 2)"), 2);
        assert_eq!(rewritten_count("t/(t^2 + 1) + sqrt(t)"), 1);
        assert_eq!(rewritten_count("cos(t/(t^2 + 1)) + 1/t"), 1);
        // The terms are transformed with different complex parameters.
        assert_eq!(
            rewritten_count("(t + i n)^5/((t + i n)^6 + 1) + (2t + i n)^5/((2t + i n)^6 + 1)"),
            2
        );
        // (t^2 + 1)^-1 alone contains neither ∞ · 0 nor cancellation.
        assert_eq!(rewritten_count("(t + i n)/(t^2 + 1)"), 0);

        // Replaces each subexpression with its value, unlike `FoldConstant`,
        // even if the value consists of multiple intervals.
        #[derive(Default)]
        struct Evaluate {
            cache: VisitCache,
        }

        impl VisitMut for Evaluate {
            fn cache(&mut self) -> &mut VisitCache {
                &mut self.cache
            }

            fn visit(&mut self, e: &mut Expr) {
                use {BinaryOp::*, NaryOp::*};
                traverse_expr_mut(self, e);
                let x = match e {
                    nary!(op @ (Plus | Times), xs) => {
                        let op = if *op == Plus { Add } else { Mul };
                        xs.iter()
                            .map(|x| x.eval().cloned())
                            .reduce(|x, y| {
                                Expr::binary(op, Expr::constant(x?), Expr::constant(y?))
                                    .eval()
                                    .cloned()
                            })
                            .flatten()
                    }
                    _ => e.eval().cloned(),
                };
                if let Some(x) = x {
                    *e = Expr::constant(x);
                }
            }
        }

        // Returns `input` with t substituted by `t` if `t` is not `None`,
        // expanded with `expand_complex_functions` and simplified.
        let expand = |input: &str, t: Option<&Real>| {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            if let Some(t) = t {
                substitute(&mut e, t);
            }
            expand_complex_functions(&mut e);
            simplify(&mut e);
            e
        };
        fn substitute(e: &mut Expr, t: &Real) {
            Parametrize::new(&["t"]).visit_expr_mut(e);
            Substitute::new(vec![Expr::constant(t.clone())]).visit_expr_mut(e);
        }
        fn eval(mut e: Expr) -> crate::interval_set::TupperIntervalSet {
            Evaluate::default().visit_expr_mut(&mut e);
            e.eval()
                .unwrap_or_else(|| panic!("{}", e.dump_short()))
                .interval()
                .clone()
        }
        // Evaluates the transformed expression `e` at t = `t`.
        let eval_at = |e: &Expr, t: &Real| {
            let mut e = e.clone();
            substitute(&mut e, t);
            eval(e)
        };
        let hull = |x: &crate::interval_set::TupperIntervalSet| {
            x.iter()
                .fold(Interval::EMPTY, |acc, x| acc.convex_hull(x.x))
        };
        let point = |t: f64| Real::from(Rational::from_f64(t).unwrap());

        let samples = [
            -1e9, -1000.0, -10.0, -3.0, -2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75,
            1.0, 1.5, 2.0, 3.0, 10.0, 1000.0, 1e9,
        ];
        let blocks = [
            (f64::NEG_INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, -2.0),
            (-1.0, 0.0),
            (-1.0, 1.0),
            (-0.75, 1.5),
            (0.0, 1.0),
            (0.5, 1.0),
            (1.0, 2.0),
            (0.0, f64::INFINITY),
            (1.0, f64::INFINITY),
            (2.0, f64::INFINITY),
        ];
        for input in [
            "3t/(1 + t^3)",
            "Re((t + i)^3/(t + 2))",
            "Im((t + i)^3/(t + 2))",
            "(t^2 - 1)/(t - 1)",
            "1/(t - 2) + t/(t + 3)",
            "t/t",
            "(t + sin(t))/(t^2 + 1)",
            "t sqrt(sin(t))/(t^2 + 1)",
            "1/(t/(t - 2))",
            "0 t/(t + 1)",
            "t sin(t)^3/(t^2 + 1)",
            "1/(t + 1) - 1/(t + 2)",
            "(t + 1)^3 - t^3 + 1/(t^2 + 1)",
            "Re(1/(t + i) - 1/(t - i))",
            "Re(t^3/((t + i)(t - i)))",
            "Im(t^3/((t + i)(t - i)))",
            "Im((i t - i t)/t)",
            "t (t + 1)/(t + 2) - t",
            "sqrt(t)/(t + 1)",
            "t^(4/3)/(t^2 + 1)",
            "t^(-1/2) t^2/(t^2 + 1)",
            "Re(sqrt(t) exp(i t)/(t + 1))",
            "sin(sqrt(t)) t/(t^2 + 1)",
            "|(t^2 + 3 sin(4t)) exp(i t)/(t^2 + 4)|",
            "Im(sin(t) exp(i t) t/(t^2 + 1))",
        ] {
            let e = expand(input, None);
            let values = samples.map(|t| hull(&eval(expand(input, Some(&point(t))))));
            for (t, y) in samples.into_iter().zip(values) {
                let x = hull(&eval_at(&e, &point(t)));
                assert!(
                    x.is_empty() && y.is_empty() || !x.intersection(y).is_empty(),
                    "{input} at t = {t}: {x:?} vs. {y:?}"
                );
            }

            // The enclosure over each block contains the values at the points in it,
            // and it is not decorated with `Def` or stronger if any of the values is undefined.
            for (a, b) in blocks {
                let x = eval_at(&e, &DecInterval::new(interval!(a, b).unwrap()).into());
                for (t, y) in samples
                    .into_iter()
                    .zip(values)
                    .filter(|&(t, _)| a <= t && t <= b)
                {
                    assert!(
                        if y.is_empty() {
                            x.decoration() < Decoration::Def
                        } else {
                            x.iter().any(|x| x.x.contains(y.mid()))
                        },
                        "{input} over [{a}, {b}] at t = {t}: {x:?} vs. {y:?}"
                    );
                }
            }
        }

        // The enclosures over [10, ∞] are tight.
        for (input, a, b) in [
            ("3t/(1 + t^3)", 0.0, 0.031),
            ("1/(t + 1) - 1/(t + 2)", 0.0, 0.01),
            ("(t + 1)^3 - t^3 + 1/(t^2 + 1)", 250.0, f64::INFINITY),
            ("Re(1/(t + i) - 1/(t - i))", -0.001, 0.001),
            ("sqrt(t)/(t + 1)", 0.0, 0.32),
            ("t (t + 1)/(t + 2) - t", -1.01, -0.8),
            ("((t + 1)^2 - t^2 + 3)/((t + 1)^2 - t^2)", 0.99, 1.16),
            ("|(t^2 + 3 sin(4t)) exp(i t)/(t^2 + 4)|", 0.9, 1.1),
        ] {
            let x = hull(&eval_at(
                &expand(input, None),
                &DecInterval::new(interval!(10.0, f64::INFINITY).unwrap()).into(),
            ));
            assert!(x.subset(interval!(a, b).unwrap()), "{input}: {x:?}");
        }

        // The same for complex parameters s made of t and n, where n is fixed, over t ∈ [40, ∞],
        // where |s| ≥ 10, except that the real and imaginary parts are not tight,
        // since they multiply the parts of s^2 and of a bounded factor.
        // With n = 0, the points t < 0 are on the branch cut of the non-integer powers of s.
        let substitute_tn = |e: &mut Expr, t: &Real, n: &Real| {
            Parametrize::new(&["t", "n"]).visit_expr_mut(e);
            Substitute::new(vec![Expr::constant(t.clone()), Expr::constant(n.clone())])
                .visit_expr_mut(e);
        };
        let entire = (f64::NEG_INFINITY, f64::INFINITY);
        for (input, (a, b)) in [
            ("Re((t + i n/10)^3/(t + i n/10 + 3i))", entire),
            ("Im((t + i n/10)^3/(t + i n/10 + 3i))", entire),
            ("|(t + i n/10)^3/(t + i n/10 + 3i)|", (25.0, f64::INFINITY)),
            ("|(t + i n)/((t + i n)^2 + 1)|", (0.0, 0.11)),
            ("Re((t + i n/5)^2/(t + (i + 1) n/5 + 3))", entire),
            ("Im((t + i n/5)^2/(t + (i + 1) n/5 + 3))", entire),
            (
                "|(t + i n/5)^2/(t + (i + 1) n/5 + 3)|",
                (20.0, f64::INFINITY),
            ),
            ("|(t + i n)/((t - i n)^2 + 1)|", (0.0, 0.11)),
            ("|(t + i n)/(t^2 + n^2 + 1) - 1/(t - i n)|", (0.0, 1e-4)),
            ("Re(sqrt(t + i n/10)/(t + i n/10 + 3i))", entire),
            ("Im(sqrt(t + i n/10)/(t + i n/10 + 3i))", entire),
            (
                "|(t + i n/10)^(5/2)/((t + i n/10)^2 + 3i)|",
                (5.0, f64::INFINITY),
            ),
            (
                "Re((t + i n/10)^(-1/2) (t + i n/10)^2/(t + i n/10 + 1))",
                entire,
            ),
            (
                "Im((t + i n/10)^(-1/2) (t + i n/10)^2/(t + i n/10 + 1))",
                entire,
            ),
        ] {
            let e = expand(input, None);
            assert!(
                format!("{}", e.dump_short()).contains("IfThenElse"),
                "{input}"
            );
            let samples = [-1e9, -10.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 10.0, 1e9];
            for n in [-30.0, 0.0, 7.0] {
                let values = samples.map(|t| {
                    let mut y = parse_expr(input, &[Context::builtin()]).unwrap();
                    PreTransform::default().visit_expr_mut(&mut y);
                    substitute_tn(&mut y, &point(t), &point(n));
                    expand_complex_functions(&mut y);
                    simplify(&mut y);
                    hull(&eval(y))
                });
                // Where the value is undefined, the enclosure is not decorated with `Def`
                // or stronger, but can be nonempty, since non-integer powers are not exact,
                // e.g., Θ(u) = 1 + 3i u^-2 at u = (-3i)^(1/2).
                for (t, y) in samples.into_iter().zip(values) {
                    let mut x = e.clone();
                    substitute_tn(&mut x, &point(t), &point(n));
                    let x = eval(x);
                    assert!(
                        if y.is_empty() {
                            x.decoration() < Decoration::Def
                        } else {
                            x.iter().any(|x| !x.x.intersection(y).is_empty())
                        },
                        "{input} at (t, n) = ({t}, {n}): {x:?} vs. {y:?}"
                    );
                }
                // The blocks across the branch cut, which is at n = 0.
                for (a, b) in if n == 0.0 { &blocks[..] } else { &[] } {
                    let (a, b) = (*a, *b);
                    let mut x = e.clone();
                    substitute_tn(
                        &mut x,
                        &DecInterval::new(interval!(a, b).unwrap()).into(),
                        &point(n),
                    );
                    let x = eval(x);
                    for (t, y) in samples
                        .into_iter()
                        .zip(values)
                        .filter(|&(t, _)| a <= t && t <= b)
                    {
                        assert!(
                            if y.is_empty() {
                                x.decoration() < Decoration::Def
                            } else {
                                x.iter().any(|x| x.x.contains(y.mid()))
                            },
                            "{input} over [{a}, {b}] at (t, n) = ({t}, {n}): {x:?} vs. {y:?}"
                        );
                    }
                }
                let mut x = e.clone();
                substitute_tn(
                    &mut x,
                    &DecInterval::new(interval!(40.0, f64::INFINITY).unwrap()).into(),
                    &point(n),
                );
                let x = hull(&eval(x));
                assert!(
                    x.subset(interval!(a, b).unwrap()),
                    "{input} at n = {n}: {x:?}"
                );
            }
        }
    }
}
