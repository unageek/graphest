use crate::{
    ast::{BinaryOp, Expr, NaryOp, NullaryOp, TernaryOp, UnaryOp, UndefinedDomain, ValueType},
    binary, bool_constant, constant,
    context::{Context, Def, VarProps},
    error,
    interval_set::Site,
    nary, nullary,
    ops::{
        FormIndex, RankedMinMaxOp, RelOp, ScalarBinaryOp, ScalarTernaryOp, ScalarUnaryOp,
        StaticForm, StaticFormKind, StaticTerm, StaticTermKind, StoreIndex,
    },
    parse::parse_expr,
    polynomial::{horner_form, RationalFunction},
    pown,
    real::Real,
    rootn, ternary, unary, uninit, var, vars,
    vars::{VarIndex, VarSet, VarType},
};
use inari::{interval, DecInterval, Decoration, Interval};
use rug::{Integer, Rational};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap, HashSet},
    hash::{Hash, Hasher},
    iter,
    marker::Sized,
    mem::take,
    ops::{Add, Deref, Div, Mul, Neg, Sub},
    rc::Rc,
    slice,
    sync::LazyLock,
};

/// A visitor that visits AST nodes in depth-first order and possibly modifies them.
///
/// The metadata of each node are updated after the node is visited.
pub trait VisitMut
where
    Self: Sized,
{
    /// Visits `e`. Call [`VisitMut::visit_expr_mut`] instead.
    fn visit(&mut self, e: &mut Expr) {
        traverse_expr_mut(self, e);
    }

    /// Returns the cache of the results of visiting shared nodes, so that each of them
    /// is visited only once.
    ///
    /// The cache is valid only while the result of visiting a node depends only on the node,
    /// and a cache hit does not update the state of the visitor, such as a `modified` flag.
    /// Thus a visitor that is reused must clear the cache when its state is reset
    /// or changed in a way that affects the results.
    fn cache(&mut self) -> &mut VisitCache;

    /// Visits `e` with [`VisitMut::visit`] and updates its metadata.
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        let original = if e.is_shared() {
            if let Some(result) = self.cache().get(e) {
                *e = result.clone();
                return;
            }
            Some(e.clone())
        } else {
            None
        };
        self.visit(e);
        // The metadata of constants do not depend on their children, so they are up to date.
        if matches!(e, bool_constant!(_) | constant!(_)) {
            *e = take(e).intern();
        } else {
            e.update_metadata();
        }
        if let Some(original) = original {
            self.cache().insert(original, e.clone());
        }
    }
}

/// The results of visiting shared nodes; see [`VisitMut::cache`].
#[derive(Clone, Default)]
pub struct VisitCache(HashMap<usize, (Expr, Expr)>);

impl VisitCache {
    fn get(&self, e: &Expr) -> Option<&Expr> {
        self.0.get(&e.node_address()).map(|(_, result)| result)
    }

    /// Records `result` as the result of visiting `original`, which is kept alive,
    /// so that its address identifies it.
    fn insert(&mut self, original: Expr, result: Expr) {
        self.0.insert(original.node_address(), (original, result));
    }

    fn clear(&mut self) {
        self.0.clear();
    }
}

#[allow(clippy::many_single_char_names)]
fn traverse_expr_mut<V: VisitMut>(v: &mut V, e: &mut Expr) {
    match e {
        unary!(_, x) | pown!(x, _) | rootn!(x, _) => v.visit_expr_mut(x),
        binary!(_, x, y) => {
            v.visit_expr_mut(x);
            v.visit_expr_mut(y);
        }
        ternary!(_, x, y, z) => {
            v.visit_expr_mut(x);
            v.visit_expr_mut(y);
            v.visit_expr_mut(z);
        }
        nary!(_, xs) => {
            for x in xs {
                v.visit_expr_mut(x);
            }
        }
        bool_constant!(_) | constant!(_) | var!(_) | nullary!(_) | error!() => (),
        uninit!() => panic!(),
    };
}

/// A possibly dangling reference to a value.
/// All operations except `from` and `clone` are **unsafe** despite not being marked as so.
struct UnsafeRef<T: Eq + Hash> {
    ptr: *const T,
}

impl<T: Eq + Hash> UnsafeRef<T> {
    fn from(x: &T) -> Self {
        Self { ptr: x as *const T }
    }
}

impl<T: Eq + Hash> Clone for UnsafeRef<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Eq + Hash> Copy for UnsafeRef<T> {}

impl<T: Eq + Hash> Deref for UnsafeRef<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        unsafe { &*self.ptr }
    }
}

impl<T: Eq + Hash> PartialEq for UnsafeRef<T> {
    fn eq(&self, rhs: &Self) -> bool {
        unsafe { *self.ptr == *rhs.ptr }
    }
}

impl<T: Eq + Hash> Eq for UnsafeRef<T> {}

impl<T: Eq + Hash> Hash for UnsafeRef<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        unsafe { (*self.ptr).hash(state) }
    }
}

/// Replaces the name of each [`ExprKind::Var`] that matches `params[i]` with `"#i"`.
///
/// [`ExprKind::Var`]: crate::ast::ExprKind::Var
pub struct Parametrize<'a> {
    params: &'a [&'a str],
    cache: VisitCache,
}

impl<'a> Parametrize<'a> {
    pub fn new(params: &'a [&'a str]) -> Self {
        Self {
            params,
            cache: VisitCache::default(),
        }
    }
}

impl<'a> VisitMut for Parametrize<'a> {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        traverse_expr_mut(self, e);

        if let var!(x) = e {
            if let Some(i) = self.params.iter().position(|p| p == x) {
                *x = format!("#{}", i);
            }
        }
    }
}

/// Expands each product of factors without variables and a single sum with variables,
/// i.e., transforms `(Times a… (Plus x…))` into `(Plus (Times a… x)…)`,
/// where `a…` have no variables. Products with other factors with variables,
/// such as `(Times a… (Plus x…) y)`, are left unchanged.
///
/// Precondition: [`simplify`] has been applied to the expression.
#[derive(Default)]
struct ExpandConstantMultiplesOfSums {
    cache: VisitCache,
}

impl VisitMut for ExpandConstantMultiplesOfSums {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use NaryOp::*;
        traverse_expr_mut(self, e);

        let nary!(Times, xs) = e else {
            return;
        };
        let mut is = (0..xs.len()).filter(|&i| !xs[i].constant);
        let (Some(i), None) = (is.next(), is.next()) else {
            return;
        };
        let nary!(Plus, ys) = &mut xs[i] else {
            return;
        };
        let ys = take(ys);
        xs.remove(i);
        let terms = ys
            .into_iter()
            .map(|y| {
                let mut t = Expr::product(xs.iter().cloned().chain([y]).collect());
                self.visit_expr_mut(&mut t);
                t
            })
            .collect();
        *e = Expr::sum(terms);
    }
}

/// Returns `true` if `x` is constant and its value is certainly defined and within
/// the normal range of [`f64`], i.e., [`f64::MIN_POSITIVE`] ≤ |x| ≤ [`f64::MAX`].
fn is_certainly_normal(x: &Expr) -> bool {
    x.constant
        && x.eval().is_some_and(|a| {
            let a = a.interval();
            a.decoration() >= Decoration::Def
                && a.iter()
                    .all(|a| a.x.mig() >= f64::MIN_POSITIVE && a.x.mag() <= f64::MAX)
        })
}

/// What follows about the sign of a real value x where it is defined.
#[derive(Clone, Copy)]
struct RangeSign {
    /// ¬(x < 0) if `true`.
    nonnegative: bool,
    /// ¬(x > 0) if `true`.
    nonpositive: bool,
}

impl RangeSign {
    const NONNEGATIVE: Self = Self {
        nonnegative: true,
        nonpositive: false,
    };
    const UNKNOWN: Self = Self {
        nonnegative: false,
        nonpositive: false,
    };

    /// Returns the sign of |x|, where `self` is that of x.
    fn abs(self) -> Self {
        Self {
            nonnegative: true,
            // |x| > 0 only if x < 0 or x > 0
            // ⟺ ¬(|x| > 0) if ¬(x < 0) ∧ ¬(x > 0).
            nonpositive: self.nonnegative && self.nonpositive,
        }
    }
}

impl Mul for RangeSign {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self {
            // x y < 0 only if x < 0 < y or y < 0 < x
            // ⟺ ¬(x y < 0) if (¬(x < 0) ∨ ¬(y > 0)) ∧ (¬(x > 0) ∨ ¬(y < 0)).
            nonnegative: (self.nonnegative || rhs.nonpositive)
                && (self.nonpositive || rhs.nonnegative),
            // x y > 0 only if x, y > 0 or x, y < 0
            // ⟺ ¬(x y > 0) if (¬(x > 0) ∨ ¬(y > 0)) ∧ (¬(x < 0) ∨ ¬(y < 0)).
            nonpositive: (self.nonpositive || rhs.nonpositive)
                && (self.nonnegative || rhs.nonnegative),
        }
    }
}

/// Returns what follows about the sign of `x` from its value if constant,
/// and from its structure otherwise. `x` must be real.
fn structural_sign(x: &Expr) -> RangeSign {
    use {BinaryOp::*, NaryOp::*, UnaryOp::*};
    if x.constant {
        if let Some(a) = x.eval() {
            let a = a.interval();
            return RangeSign {
                nonnegative: a.iter().all(|a| a.x.inf() >= 0.0),
                nonpositive: a.iter().all(|a| a.x.sup() <= 0.0),
            };
        }
    }
    match x {
        unary!(Abs | Exp, _) => RangeSign::NONNEGATIVE,
        unary!(UndefinedFor(u), y) => {
            let s = structural_sign(y);
            RangeSign {
                nonnegative: s.nonnegative || u.below_0,
                ..s
            }
        }
        binary!(Hypot, _, _) => RangeSign::NONNEGATIVE,
        binary!(op @ (Pow | PowRational), y, b) => {
            let s = structural_sign(y);
            let b = match b {
                constant!(b) => b.rational(),
                _ => None,
            };
            match b {
                // y^b is an odd or an even function of y.
                Some(b) if b.is_integer() || *op == PowRational && b.denom().is_odd() => {
                    if b.numer().is_odd() {
                        s
                    } else {
                        s.abs()
                    }
                }
                // y^b is undefined for y < 0.
                Some(_) => RangeSign {
                    nonnegative: true,
                    ..s
                },
                None if s.nonnegative => s,
                None => RangeSign::UNKNOWN,
            }
        }
        nary!(Times, xs) => xs
            .iter()
            .map(structural_sign)
            .fold(RangeSign::NONNEGATIVE, |p, s| p * s),
        _ => RangeSign::UNKNOWN,
    }
}

/// Returns `true` if `x` is real and ¬(x < 0) follows from its structure,
/// or from its value if constant.
fn is_structurally_nonnegative(x: &Expr) -> bool {
    x.ty == ValueType::Real && structural_sign(x).nonnegative
}

/// Returns `true` if `x` is real and ¬(x > 0) follows from its structure,
/// or from its value if constant.
fn is_structurally_nonpositive(x: &Expr) -> bool {
    x.ty == ValueType::Real && structural_sign(x).nonpositive
}

/// Returns `true` if `e` has an operand that is ¿ and is undefined for all values of the others,
/// which is tested by evaluating `e` with ℝ in place of each operand that is not constant.
fn is_undefined_by_operand(e: &Expr) -> bool {
    if e.constant
        || e.ty != ValueType::Real
        || !e.children().all(|x| x.ty == ValueType::Real)
        || !e
            .children()
            .any(|x| matches!(x, constant!(a) if a.interval().is_empty()))
    {
        return false;
    }

    let probe = |x: &Expr| {
        if x.constant {
            x.clone()
        } else {
            Expr::constant(DecInterval::ENTIRE.into())
        }
    };
    let f = match e {
        binary!(op, x, y) => Expr::binary(*op, probe(x), probe(y)),
        ternary!(op, x, y, z) => Expr::ternary(*op, probe(x), probe(y), probe(z)),
        nary!(op, xs) => Expr::nary(*op, xs.iter().map(probe).collect()),
        _ => return false,
    };
    f.eval().is_some_and(|a| a.interval().is_empty())
}

/// A complex number whose real and imaginary parts are real expressions without variables,
/// which are kept simplified.
#[derive(Clone)]
struct ComplexConstant {
    re: Expr,
    im: Expr,
}

impl ComplexConstant {
    fn new(mut re: Expr, mut im: Expr) -> Self {
        simplify(&mut re);
        simplify(&mut im);
        Self { re, im }
    }

    fn zero() -> Self {
        Self::new(Expr::zero(), Expr::zero())
    }

    fn one() -> Self {
        Self::new(Expr::one(), Expr::zero())
    }

    /// Returns the complex conjugate.
    fn conj(&self) -> Self {
        Self::new(self.re.clone(), Expr::negative(self.im.clone()))
    }

    /// Returns `true` if the real or imaginary part is certainly defined and nonzero.
    ///
    /// The value can still be undefined, since the other part can be undefined.
    fn is_certainly_nonzero(&self) -> bool {
        self.re.is_certainly_nonzero() || self.im.is_certainly_nonzero()
    }

    /// Returns `true` if the value is certainly zero.
    fn is_certainly_zero(&self) -> bool {
        self.re.is_certainly_zero() && self.im.is_certainly_zero()
    }

    /// Returns an expression with the value, which is real unless `complex` is `true`.
    /// The value is written as 0 if it is certainly zero, so that the products with it are dropped
    /// by [`RationalFunction`].
    fn to_expr(&self, complex: bool) -> Expr {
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

/// A linear combination c + c₁ m₁ + … + cₙ mₙ, where c, c₁, …, cₙ are [`ComplexConstant`]s
/// and m₁, …, mₙ are structurally distinct real expressions that are products of factors
/// with variables. They are all exact, since structurally equal expressions that are not exact
/// can have different values.
struct LinearCombination {
    constant: ComplexConstant,
    terms: Vec<(ComplexConstant, Expr)>,
}

impl LinearCombination {
    /// Returns the linear combination equal to `e`, which is an expanded expression,
    /// or `None` if `e` is not exact.
    fn new(e: &Expr) -> Option<Self> {
        use BinaryOp::*;

        if !e.exact {
            return None;
        }
        let mut lc = Self {
            constant: ComplexConstant::zero(),
            terms: vec![],
        };
        match e {
            binary!(Complex, x, y) => {
                lc.add(x, false);
                lc.add(y, true);
            }
            _ => lc.add(e, false),
        }
        Some(lc)
    }

    /// Adds `e`, which is a real expression, times 1 or i if `imaginary` is `true`.
    fn add(&mut self, e: &Expr, imaginary: bool) {
        use NaryOp::*;

        let mut e = e.clone();
        simplify(&mut e);
        ExpandConstantMultiplesOfSums::default().visit_expr_mut(&mut e);
        simplify(&mut e);

        let terms = match &e {
            nary!(Plus, xs) => xs.clone(),
            _ => vec![e],
        };
        let is_zero = |x: &Expr| matches!(x, constant!(a) if a.to_f64() == Some(0.0));
        for term in terms {
            let (a, m) = if term.constant {
                (term, None)
            } else {
                let (a, mut m) = split_coefficient(term);
                let mut b = Expr::one();
                // a if(c, b t, 0) → a b if(c, t, 0)
                // a if(c, 0, b f) → a b if(c, 0, f)
                if let ternary!(TernaryOp::IfThenElse, _, t, f) = &mut m {
                    let branch = if is_zero(t) {
                        Some(f)
                    } else if is_zero(f) {
                        Some(t)
                    } else {
                        None
                    };
                    if let Some(branch) = branch {
                        let (c, u) = split_coefficient(branch.clone());
                        // b 0 = 0 holds only if b is defined.
                        if c.totally_defined {
                            (b, *branch) = (c, u);
                            m.update_metadata();
                        }
                    }
                }
                (Expr::product(vec![a, b]), Some(m))
            };
            let c = if imaginary {
                ComplexConstant::new(Expr::zero(), a)
            } else {
                ComplexConstant::new(a, Expr::zero())
            };
            match m {
                None => self.constant = self.constant.clone() + c,
                Some(m) => match self.terms.iter_mut().find(|(_, n)| *n == m) {
                    Some((d, _)) => *d = d.clone() + c,
                    None => self.terms.push((c, m)),
                },
            }
        }
    }

    fn coefficient(&self, m: &Expr) -> ComplexConstant {
        self.terms
            .iter()
            .find(|(_, n)| n == m)
            .map_or_else(ComplexConstant::zero, |(c, _)| c.clone())
    }

    /// Returns `(q, r)` such that `self` = q `w` + r, where q and r are constants, if they exist.
    fn divide(&self, w: &Self) -> Option<(ComplexConstant, ComplexConstant)> {
        // Having the same terms also ensures that `self` and `w` have the same domain.
        let same_terms = self.terms.len() == w.terms.len()
            && self
                .terms
                .iter()
                .all(|(_, m)| w.terms.iter().any(|(_, n)| n == m));
        if !same_terms {
            return None;
        }

        let (i, (c, m)) = w
            .terms
            .iter()
            .enumerate()
            .find(|(_, (c, _))| c.is_certainly_nonzero())?;
        let q = self.coefficient(m) / c.clone();
        // m is skipped; the test holds since c is nonzero, but would fail
        // unless (a / c) c is simplified to a, where a is the coefficient of m in `self`.
        let proportional = w.terms.iter().enumerate().all(|(j, (c, m))| {
            j == i || (self.coefficient(m) - q.clone() * c.clone()).is_certainly_zero()
        });
        if !proportional {
            return None;
        }

        let r = self.constant.clone() - q.clone() * w.constant.clone();
        Some((q, r))
    }
}

/// A combination s = α t₁ + β t₂ of two parameters t₁ and t₂, where α and β are constants
/// such that Im(ᾱ β) ≠ 0, i.e., they are linearly independent over ℝ.
///
/// Since t₁ and t₂ are real, γ t₁ + δ t₂ + c, where γ, δ, and c are constants,
/// is λ s + μ s̄ + c for unique constants λ and μ, and |γ t₁ + δ t₂| → ∞
/// as |t₁| + |t₂| → ∞ if and only if |λ| ≠ |μ|.
struct Combination {
    s: Expr,
    /// σ = intersect(sgn(s̄)^2, sgn(s̄^2)); see [`RewriteRationalFunctions`].
    sigma: Expr,
    params: [Expr; 2],
    /// The adjugate of the matrix that maps (λ, μ) to (γ, δ).
    adjugate: [[ComplexConstant; 2]; 2],
    /// The determinant of the matrix that maps (λ, μ) to (γ, δ).
    det: ComplexConstant,
}

impl Combination {
    /// Returns the combination of the terms of `lc`, which is `lc` with the constant term dropped,
    /// if they are α t₁ + β t₂ with Im(ᾱ β) certainly nonzero.
    fn new(lc: &LinearCombination) -> Option<Self> {
        use {BinaryOp::*, UnaryOp::*};
        let [(alpha, t1 @ var!(_)), (beta, t2 @ var!(_))] = &lc.terms[..] else {
            return None;
        };
        let alpha_conj_beta = alpha.conj() * beta.clone();
        if !alpha_conj_beta.im.is_certainly_nonzero() {
            return None;
        }
        // Cramer's rule applied to λ α + μ ᾱ = γ and λ β + μ β̄ = δ.
        let det = alpha_conj_beta.conj() - alpha_conj_beta;
        let adjugate = [[beta.conj(), -alpha.conj()], [-beta.clone(), alpha.clone()]];
        let mut s = Expr::sum(
            lc.terms
                .iter()
                .map(|(c, t)| Expr::product(vec![c.to_expr(!c.im.is_certainly_zero()), t.clone()]))
                .collect(),
        );
        simplify(&mut s);
        let conj_s = Expr::unary(Conj, s.clone());
        let sigma = Expr::binary(
            Intersect,
            Expr::binary(Pow, Expr::unary(Sign, conj_s.clone()), Expr::two()),
            Expr::unary(Sign, Expr::binary(Pow, conj_s, Expr::two())),
        );
        Some(Self {
            s,
            sigma,
            params: [t1.clone(), t2.clone()],
            adjugate,
            det,
        })
    }

    /// Returns `(λ, μ, c)` such that `e_lc` = λ s + μ s̄ + c if `e_lc` is of the form γ t₁ + δ t₂ + c.
    fn decompose(
        &self,
        e_lc: &LinearCombination,
    ) -> Option<(ComplexConstant, ComplexConstant, ComplexConstant)> {
        if !e_lc.terms.iter().all(|(_, m)| self.params.contains(m)) {
            return None;
        }
        let [gamma, delta] = self.params.each_ref().map(|t| e_lc.coefficient(t));
        // Dividing last keeps λ and μ exact for coefficients such as π, whose reciprocal is not.
        let [lambda, mu] = self.adjugate.each_ref().map(|[a, b]| {
            (a.clone() * gamma.clone() + b.clone() * delta.clone()) / self.det.clone()
        });
        Some((lambda, mu, e_lc.constant.clone()))
    }

    /// Returns λ s + μ s̄ + c as the polynomial (λ + μ σ) u^`b` + c in u = s^(1/`b`).
    fn polynomial(
        &self,
        (lambda, mu, c): (ComplexConstant, ComplexConstant, ComplexConstant),
        b: i32,
    ) -> Option<RationalFunction> {
        let c = c.to_expr(true);
        let w = match (lambda.is_certainly_zero(), mu.is_certainly_zero()) {
            (true, true) => return Some(RationalFunction::constant(c)),
            (false, true) => lambda.to_expr(true),
            (true, false) => Expr::product(vec![mu.to_expr(true), self.sigma.clone()]),
            (false, false) => Expr::sum(vec![
                lambda.to_expr(true),
                Expr::product(vec![mu.to_expr(true), self.sigma.clone()]),
            ]),
        };
        RationalFunction::constant(w)
            .checked_mul(&RationalFunction::var().checked_pow(b)?)?
            .checked_add(&RationalFunction::constant(c))
    }
}

/// Replaces each [`ExprKind::Var`] with name `"#i"` with `args[i]`.
///
/// [`ExprKind::Var`]: crate::ast::ExprKind::Var
pub struct Substitute {
    args: Vec<Expr>,
    cache: VisitCache,
}

impl Substitute {
    pub fn new(args: Vec<Expr>) -> Self {
        Self {
            args,
            cache: VisitCache::default(),
        }
    }
}

impl VisitMut for Substitute {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        traverse_expr_mut(self, e);

        if let var!(x) = e {
            if let Some(x) = x.strip_prefix('#') {
                if let Ok(i) = x.parse::<usize>() {
                    *e = self.args[i].clone()
                }
            }
        }
    }
}

pub struct ReplaceAll<Rule>
where
    Rule: Fn(&Expr) -> Option<Expr>,
{
    pub modified: bool,
    rule: Rule,
    cache: VisitCache,
}

impl<Rule> ReplaceAll<Rule>
where
    Rule: Fn(&Expr) -> Option<Expr>,
{
    pub fn new(rule: Rule) -> Self {
        Self {
            modified: false,
            rule,
            cache: VisitCache::default(),
        }
    }
}

impl<Rule> VisitMut for ReplaceAll<Rule>
where
    Rule: Fn(&Expr) -> Option<Expr>,
{
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        traverse_expr_mut(self, e);

        if let Some(replacement) = (self.rule)(e) {
            *e = replacement;
            self.modified = true;
        }
    }
}

/// Removes the source ranges from `e`, which are used only for reporting errors in the input,
/// so that all nodes can be interned; see [`Expr::intern`].
pub fn strip_source_ranges(e: &mut Expr) {
    ReplaceAll::new(|e| (!e.source_range.is_empty()).then(|| e.clone().with_source_range(0..0)))
        .visit_expr_mut(e);
}

/// Distributes [`UnaryOp::Not`] over [`NaryOp::AndN`] and [`NaryOp::OrN`],
/// and then eliminates double negations.
///
/// Precondition: [`PreTransform`] has been applied to the expression.
#[derive(Default)]
pub struct NormalizeNotExprs {
    cache: VisitCache,
}

impl VisitMut for NormalizeNotExprs {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {NaryOp::*, UnaryOp::*};

        let mut modified = false;

        if let unary!(Not, x) = e {
            match x {
                unary!(Not, x) => {
                    // (Not (Not x)) → x
                    *e = take(x);
                    modified = true;
                }
                nary!(AndN, xs) => {
                    // (Not (AndN x1 x2 …)) → (OrN (Not x1) (Not x2) …)
                    *e = Expr::nary(OrN, xs.drain(..).map(|x| Expr::unary(Not, x)).collect());
                    modified = true;
                }
                nary!(OrN, xs) => {
                    // (Not (OrN x1 x2 …)) → (AndN (Not x1) (Not x2) …)
                    *e = Expr::nary(AndN, xs.drain(..).map(|x| Expr::unary(Not, x)).collect());
                    modified = true;
                }
                _ => (),
            }
        }

        if modified {
            // `e` has not been visited yet.
            self.visit_expr_mut(e);
        } else {
            traverse_expr_mut(self, e);
        }
    }
}

/// Does the following tasks:
///
/// - Replace arithmetic expressions that contain [`UnaryOp::Neg`], [`UnaryOp::Sqrt`],
///   [`BinaryOp::Add`], [`BinaryOp::Div`], [`BinaryOp::Mul`] or [`BinaryOp::Sub`] with their equivalents
///   with [`BinaryOp::Pow`], [`NaryOp::Plus`] and [`NaryOp::Times`].
/// - Replace [`BinaryOp::And`], [`BinaryOp::Max`], [`BinaryOp::Min`], and [`BinaryOp::Or`]
///   with their n-ary counterparts.
/// - Replace e^x with exp(x) if x has variables or is complex, and e^^x, which is only real-valued,
///   with exp(x) if x has variables and with e^x otherwise, where e is [`NullaryOp::E`];
///   see also [`Transform`].
/// - Do some ad-hoc transformations, mainly for demonstrational purposes.
#[derive(Default)]
pub struct PreTransform {
    cache: VisitCache,
}

impl VisitMut for PreTransform {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*, NullaryOp::*, UnaryOp::*};
        traverse_expr_mut(self, e);

        let real_without_vars = |x: &Expr| x.ty == ValueType::Real && x.constant;
        match &*e {
            unary!(Neg, x) => {
                // (Neg x) → (Times -1 x)
                *e = Expr::negative(x.clone());
            }
            unary!(Sqrt, x) => {
                // (Sqrt x) → (Pow x 1/2)
                *e = Expr::binary(Pow, x.clone(), Expr::one_half());
            }
            binary!(op @ (Add | And | Max | Min | Or | Mul), x, y) => {
                let nary_op = match op {
                    Add => Plus,
                    And => AndN,
                    Max => MaxN,
                    Min => MinN,
                    Or => OrN,
                    Mul => Times,
                    _ => unreachable!(),
                };
                // (op x y) → (nary-op x y)
                *e = Expr::nary(nary_op, vec![x.clone(), y.clone()]);
            }
            binary!(Div, unary!(Sin, x), y) if x == y => {
                // Ad-hoc.
                // (Div (Sin x) x) → (Sinc (UndefinedFor(At0) x))
                *e = Expr::unary(
                    Sinc,
                    Expr::unary(UndefinedFor(UndefinedDomain::AT_0), x.clone()),
                );
            }
            binary!(Div, x, unary!(Sin, y)) if y == x => {
                // Ad-hoc.
                // (Div x (Sin x)) → (Pow (Sinc (UndefinedFor(At0) x)) -1)
                *e = Expr::reciprocal(Expr::unary(
                    Sinc,
                    Expr::unary(UndefinedFor(UndefinedDomain::AT_0), x.clone()),
                ));
            }
            binary!(Div, x, y) => {
                // (Div x y) → (Times x (Pow y -1))
                *e = Expr::product(vec![x.clone(), Expr::reciprocal(y.clone())]);
            }
            binary!(PowRational, nullary!(E), x) if real_without_vars(x) => {
                // (PowRational E x) → (Pow E x), since e > 0
                *e = Expr::binary(Pow, Expr::nullary(E), x.clone());
            }
            binary!(Pow | PowRational, nullary!(E), x) if !real_without_vars(x) => {
                // (Pow E x) → (Exp x)
                *e = Expr::unary(Exp, x.clone());
            }
            binary!(Sub, x, y) => {
                // (Sub x y) → (Plus x (Times -1 y))
                *e = Expr::difference(x.clone(), y.clone());
            }
            _ => (),
        }
    }
}

/// Normalizes powers as follows:
///
/// - Folds the constant exponents of powers, so that [`RewriteFractions`],
///   [`RewriteRationalFunctions`], and [`ExpandComplexFunctions`] recognize them.
/// - Transforms `(z^a)^-1` into `z^-a`, where `z` is complex and `a` is a positive rational number.
///   Near z = 0, z^a is enclosed in a small box around 0, whose reciprocal loses the argument of z^a,
///   whereas z^-a keeps it, as it is expanded via log(z), possibly in addition to products,
///   unless a = 1; see [`ExpandComplexFunctions`].
///
/// Precondition: [`PreTransform`] has been applied to the expression.
#[derive(Default)]
struct NormalizePowers {
    cache: VisitCache,
}

impl VisitMut for NormalizePowers {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use BinaryOp::*;
        traverse_expr_mut(self, e);

        if let binary!(Pow, _, y) = e {
            if y.constant && !matches!(y, constant!(_)) {
                let mut a = y.clone();
                simplify(&mut a);
                if let constant!(_) = a {
                    *y = a;
                }
            }
        }

        if let binary!(Pow, binary!(Pow, z, constant!(a)), constant!(b)) = e {
            if z.ty == ValueType::Complex
                && b.to_f64() == Some(-1.0)
                && a.rational().is_some_and(|q| *q > 0)
            {
                *e = Expr::binary(Pow, take(z), Expr::constant(-a.clone()));
            }
        }
    }
}

/// Transforms rational functions of the parameters so that they are also tight
/// where the parameters are large, keeping them as they are where the parameters are small.
///
/// An expression e that depends only on the parameters t, m, and n is transformed into
/// `if(|s| < 1, e, intersect(e, L(s)))`, where L(s) = s^(p - q) Π(s) / Θ(s), and:
///
/// - s is the parameter if e depends on exactly one, and a [`Combination`] of the parameters
///   if e depends on exactly two; see [`Self::combinations`].
/// - P(s) and Q(s) are the numerator and the denominator of e represented as a single fraction
///   that is undefined exactly where e is.
/// - P(s) = a_0(s) + a_1(s) s + … + a_p(s) s^p and Q(s) = b_0(s) + b_1(s) s + … + b_q(s) s^q.
/// - Π(s) = s^-p P(s) = a_p(s) + a_(p-1)(s) s^-1 + … + a_0(s) s^-p
///   and Θ(s) = s^-q Q(s) = b_q(s) + b_(q-1)(s) s^-1 + … + b_0(s) s^-q.
///
/// Π(s) and Θ(s) approach a_p(s) and b_q(s) as |s| → ∞, so L(s) is tight for the parameter blocks
/// where |s| is large, which are wide since unbounded ranges are subdivided by doubling,
/// e.g., [c, 2c] and [2c, ∞] if s is a parameter. There, e is already tight unless it contains
/// a product of the form ∞ · 0, such as s (s^2 + 1)^-1, or a sum whose leading terms cancel out,
/// such as (s + 1)^-1 - (s + 2)^-1. Thus e is transformed only if it contains one of them,
/// since L(s) adds to the cost of evaluation. L(s) can still be looser than e on some blocks,
/// e.g., near the zeros of Q(s), thus it is intersected with e.
///
/// Expressions are visited top-down. If a sum or a product is not transformed as a whole,
/// its operands that depend only on the same parameters are tried together,
/// and the other operands are visited one by one. If s is a combination, a sum is transformed
/// as a whole only if its leading terms cancel out, so that its terms can be transformed
/// with different combinations otherwise.
///
/// e is read as a rational function of s as follows:
///
/// - If s is raised to non-integer powers in e, u = s^(1/b) is used in place of s,
///   where b is the least common multiple of the denominators of the exponents,
///   e.g., s^(1/2) / (s + 1) = u / (u^2 + 1). If s is a combination, the bases of
///   non-integer powers must be s itself.
/// - If s is a combination, each subexpression that is affine in the parameters is λ s + μ s̄ + c
///   for some constants λ, μ, and c, and is read as (λ + μ σ) s + c,
///   where σ = sgn(s̄)^2 = sgn(s̄^2). Each coefficient of P(s) and Q(s) that is built from
///   constants and σ is then collected into a polynomial in σ with constant coefficients,
///   which is also used to test whether the coefficient is zero, e.g., whether the leading terms
///   of a sum cancel out. A coefficient that is a product of degree 2 or higher in σ,
///   such as (λ + μ σ)^2, is intersected with the polynomial instead.
///   For example, with s = t + i n, t - i n = σ s and t^2 + n^2 = σ s^2.
/// - If e is a product, its factors that are bounded functions of s, such as exp(i s),
///   are kept as they are, and the product of the other factors is read instead.
/// - The fractions z/w transformed by [`RewriteFractions`] beforehand into intersect(z/w, q + r/w)
///   are not transformed themselves, but are read as z/w, which counts neither as ∞ · 0
///   nor as a leading term that cancels out with constants, since q + r/w is tight for large |s|.
///
/// e is transformed only if:
///
/// - e contains, as |s| → ∞, a product of the form ∞ · 0 or a sum whose leading terms cancel out.
/// - a_i(s) and b_i(s) are bounded, e.g., constants, sin(s), and exp(i s).
/// - If s is a combination and b_q(s) contains σ, b_q(s) is a polynomial in σ that is away from 0
///   for all σ on the unit circle.
/// - No fraction is raised to a negative power in e, e.g., 1/(s/(s - 2)).
/// - q > 0.
///
/// Rationale for the details:
///
/// - Θ(s) vanishes exactly where Q(s) does if s ≠ 0, thus the transformed expression is undefined
///   exactly where e is.
/// - s = u^b holds wherever e is defined, since a non-integer power of s is undefined for s < 0
///   if s is a parameter. If s is a combination, s^a = u^(a b) holds for the principal powers
///   everywhere, since Log u = Log(s) / b, whose imaginary part is in (−π/b, π/b],
///   thus the transformed expression has the same branch cut as e.
/// - s̄ = σ s holds everywhere, including at s = 0, and sgn has no branch cut. Since σ is
///   on the unit circle unless s = 0, b_q(s) is away from 0 as |s| → ∞ if it is so for all σ there,
///   which is tested by evaluating it over arcs of the circle, factor by factor if it is a product
///   or a power.
/// - σ is evaluated as intersect(sgn(s̄)^2, sgn(s̄^2)), since sgn(s̄)^2 is tight where arg s
///   varies little, and sgn(s̄^2) is tighter where it varies much.
/// - The magnitude of a product such as (λ + μ σ)^2 is tighter than that of the polynomial,
///   while the polynomial keeps the correlation between the factors, e.g., 1 - σ^2
///   for (1 + σ)(1 - σ).
/// - Keeping exp(i s) as it is lets [`ExpandComplexFunctions::abs`] factor out |exp(i s)| = 1.
///
/// Precondition: [`NormalizePowers`] and then [`RewriteFractions`] have been applied
/// to the expression.
struct RewriteRationalFunctions<'a> {
    expander: &'a mut ExpandComplexFunctions,
    bounded: HashMap<Expr, bool>,
    linear_combinations: HashMap<Expr, Option<Rc<LinearCombination>>>,
    /// The results of [`Self::sigma_polynomial`] by the addresses of `a` and `sigma`,
    /// which are kept, so that their addresses identify them.
    #[allow(clippy::type_complexity)]
    sigma_polynomials: HashMap<(usize, usize), (Expr, Expr, Option<Vec<ComplexConstant>>)>,
    cache: VisitCache,
}

/// The variable s of the rational functions that [`RewriteRationalFunctions`] transforms.
#[derive(Clone, Copy)]
enum Variable<'a> {
    Parameter(&'a Expr),
    Combination(&'a Combination),
}

impl<'a> Variable<'a> {
    fn expr(self) -> &'a Expr {
        match self {
            Self::Parameter(s) => s,
            Self::Combination(comb) => &comb.s,
        }
    }
}

impl<'a> RewriteRationalFunctions<'a> {
    /// The parameters t, m, and n.
    const PARAMS: VarSet = vars!(VarSet::M | VarSet::N | VarSet::T);

    fn new(expander: &'a mut ExpandComplexFunctions) -> Self {
        Self {
            expander,
            bounded: HashMap::new(),
            linear_combinations: HashMap::new(),
            sigma_polynomials: HashMap::new(),
            cache: VisitCache::default(),
        }
    }

    /// Returns whether `e`, which depends only on the parameters, is bounded.
    fn is_bounded(&mut self, e: &Expr) -> bool {
        if let Some(&b) = self.bounded.get(e) {
            return b;
        }
        let mut x = self.expander.expanded(e);
        let entire = Expr::constant(DecInterval::ENTIRE.into());
        ReplaceAll::new(|x| matches!(x, var!(_)).then(|| entire.clone())).visit_expr_mut(&mut x);
        FoldSymbolicConstants::default().visit_expr_mut(&mut x);
        simplify(&mut x);
        let bounded = |x: &Expr| matches!(x, constant!(a) if a.interval().iter().all(|x| x.x.is_common_interval()));
        let b = match &x {
            binary!(BinaryOp::Complex, re, im) => bounded(re) && bounded(im),
            _ => bounded(&x),
        };
        self.bounded.insert(e.clone(), b);
        b
    }

    /// Returns whether `e` is a constant zero, which is tested as a polynomial in σ
    /// if s is a combination and `e` is one; see [`Self::sigma_polynomial`].
    fn is_zero(&mut self, e: &Expr, s: Variable) -> bool {
        if let Variable::Combination(comb) = s {
            if let Some(cs) = self.sigma_polynomial(e, &comb.sigma) {
                return cs.iter().all(ComplexConstant::is_certainly_zero);
            }
        }
        match &self.expander.expanded(e) {
            binary!(BinaryOp::Complex, re, im) => re.is_certainly_zero() && im.is_certainly_zero(),
            x => x.is_certainly_zero(),
        }
    }

    /// Returns `e` as a linear combination if `e` is structurally affine in the variables;
    /// see [`is_structurally_affine`].
    fn linear_combination(&mut self, e: &Expr) -> Option<Rc<LinearCombination>> {
        if !is_structurally_affine(e) {
            return None;
        }
        if let Some(lc) = self.linear_combinations.get(e) {
            return lc.clone();
        }
        let lc = LinearCombination::new(&self.expander.expanded(e)).map(Rc::new);
        self.linear_combinations.insert(e.clone(), lc.clone());
        lc
    }

    /// Returns `e` transformed, or `None` if `e` is not to be transformed.
    fn rewrite(&mut self, e: &Expr) -> Option<Expr> {
        if !has_parameters_in_denominator(e) {
            return None;
        }
        if [VarSet::T, VarSet::N, VarSet::M].contains(&e.vars) {
            let s = e.subexprs().find(|e| matches!(e, var!(_)))?;
            return self.rewrite_with(e, Variable::Parameter(s));
        }
        self.combinations(e)
            .into_iter()
            .find_map(|comb| self.rewrite_with(e, Variable::Combination(&comb)))
    }

    /// Returns `e` transformed with the variable `s`, or `None` if `e` is not to be transformed.
    fn rewrite_with(&mut self, e: &Expr, s: Variable) -> Option<Expr> {
        use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
        let (bounded_factors, rest) = self.split_bounded_factors(e);
        let b = root(&rest, &mut |x| self.is_variable(x, s)).to_i32()?;
        let (mut f, loose) = match (&rest, s) {
            (nary!(Plus, xs), Variable::Combination(_)) => {
                let (f, _, cancels) = self.combine(Plus, xs, b, s)?;
                (f, cancels)
            }
            _ => self.rational(&rest, b, s)?,
        };
        if !loose {
            return None;
        }
        if let Variable::Combination(comb) = s {
            f.trim(|a| self.is_zero(a, s));
            let b_q = f.q.leading_coefficient();
            if b_q.subexprs().any(|x| *x == comb.sigma) && !self.is_away_from_zero(b_q, &comb.sigma)
            {
                return None;
            }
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
        let u = match b {
            1 => s.expr().clone(),
            _ => Expr::binary(
                Pow,
                s.expr().clone(),
                Expr::constant(Rational::from((1, b)).into()),
            ),
        };
        let l = match s {
            Variable::Parameter(_) => f.reversed_form(&u),
            Variable::Combination(comb) => f
                .map_coefficients(|a| self.collect_sigma(a, &comb.sigma))
                .reversed_form(&u),
        };
        let l = Expr::product(bounded_factors.into_iter().chain([l]).collect());
        Some(Expr::ternary(
            IfThenElse,
            s_is_small,
            e.clone(),
            Expr::binary(Intersect, e.clone(), l),
        ))
    }

    /// Returns the [`Combination`]s of the two parameters that `e` depends on,
    /// which are the sums in `e` that are affine in them with the constant terms dropped,
    /// e.g., t + i n from t + i n + 1 and t + i (n + 1). Those from the denominators come first,
    /// so that the denominator can have constant coefficients.
    fn combinations(&mut self, e: &Expr) -> Vec<Combination> {
        let mut combs: Vec<Combination> = vec![];
        let denominators = e.subexprs().filter_map(|x| match x {
            binary!(BinaryOp::Pow, x, constant!(a))
                if !x.constant && a.to_f64().is_some_and(|a| a < 0.0) =>
            {
                Some(x)
            }
            _ => None,
        });
        for x in denominators.flat_map(Expr::subexprs).chain(e.subexprs()) {
            if !matches!(x, nary!(NaryOp::Plus, _)) || x.vars != e.vars {
                continue;
            }
            let Some(comb) = self
                .linear_combination(x)
                .and_then(|lc| Combination::new(&lc))
            else {
                continue;
            };
            if !combs.iter().any(|c| c.s == comb.s) {
                combs.push(comb);
            }
        }
        combs
    }

    /// Splits `e` into the factors that are bounded functions of the parameters, such as exp(i s),
    /// and the product of the other factors.
    fn split_bounded_factors(&mut self, e: &Expr) -> (Vec<Expr>, Expr) {
        let mut factors = vec![];
        flatten(NaryOp::Times, std::slice::from_ref(e), &mut factors);
        let (bounded, others): (Vec<Expr>, Vec<Expr>) =
            factors.into_iter().cloned().partition(|x| {
                // A function of the parameters, not a parameter itself, a power, or a sum.
                !matches!(
                    x,
                    var!(_) | binary!(BinaryOp::Pow, _, _) | nary!(NaryOp::Plus, _)
                ) && !x.constant
                    && self.is_bounded(x)
            });
        (bounded, Expr::product(others))
    }

    /// Returns P(u) / Q(u), trimmed with [`Self::is_zero`], that is undefined exactly where `e` is,
    /// if `e` is a rational function of u = s^(1/`b`) with bounded coefficients.
    ///
    /// Also returns whether `e` contains, as |s| → ∞, a product of the form ∞ · 0
    /// or a sum whose leading terms cancel out.
    fn rational(&mut self, e: &Expr, b: i32, s: Variable) -> Option<(RationalFunction, bool)> {
        use {BinaryOp::*, NaryOp::*};
        let nonzero_integer = |a: Rational| {
            a.is_integer()
                .then(|| a.numer().to_i32())
                .flatten()
                .filter(|&n| n != 0)
        };
        Some(match e {
            _ if e.constant => (RationalFunction::constant(e.clone()), false),
            // e = λ s + μ s̄ + c
            _ if let Variable::Combination(comb) = s
                && let Some(parts) = self
                    .linear_combination(e)
                    .and_then(|e_lc| comb.decompose(&e_lc)) =>
            {
                (comb.polynomial(parts, b)?, false)
            }
            // s = u^b
            var!(_) if matches!(s, Variable::Parameter(_)) => {
                (RationalFunction::var().checked_pow(b)?, false)
            }
            // s^a = u^(a b)
            binary!(Pow, x, constant!(a))
                if self.is_variable(x, s)
                    && let Some(k) = a
                        .rational()
                        .and_then(|a| nonzero_integer(Rational::from(a * b))) =>
            {
                (RationalFunction::var().checked_pow(k)?, false)
            }
            binary!(Pow, x, constant!(a))
                if let Some(n) = a.rational().and_then(|a| nonzero_integer(a.clone())) =>
            {
                let (f, loose) = self.rational(x, b, s)?;
                (f.checked_pow(n)?, loose)
            }
            nary!(op @ (Plus | Times), xs) => {
                let (f, loose, _) = self.combine(*op, xs, b, s)?;
                (f, loose)
            }
            // A result of `RewriteFractions`, intersect(z/w, q + r/w), which is undefined exactly
            // where z/w is, and is tight for large |s|.
            binary!(Intersect, x, _) => (self.rational(x, b, s)?.0, false),
            _ if self.is_bounded(e) => (RationalFunction::constant(e.clone()), false),
            _ => return None,
        })
    }

    /// Returns the sum of `xs` if `op` is [`NaryOp::Plus`], or their product otherwise,
    /// in the same way as [`Self::rational`], and whether the leading terms of the sum cancel out.
    fn combine(
        &mut self,
        op: NaryOp,
        xs: &[Expr],
        b: i32,
        s: Variable,
    ) -> Option<(RationalFunction, bool, bool)> {
        let parts = xs
            .iter()
            .map(|x| self.rational(x, b, s))
            .collect::<Option<Vec<_>>>()?;
        let exponents = parts
            .iter()
            .map(|(f, _)| f.asymptotic_exponent())
            .collect::<Vec<_>>();
        let min_exponent = *exponents.iter().min()?;
        let max_exponent = *exponents.iter().max()?;
        let non_constant_leading = xs
            .iter()
            .zip(&exponents)
            .filter(|(x, &k)| k == max_exponent && !x.constant)
            .count();
        let mut loose = parts.iter().any(|(_, loose)| *loose);
        let mut fs = parts.into_iter().map(|(f, _)| f);
        let mut f = fs.next()?;
        for g in fs {
            f = match op {
                NaryOp::Plus => f.checked_add(&g)?,
                _ => f.checked_mul(&g)?,
            };
        }
        let mut cancels = false;
        if op == NaryOp::Plus {
            f.trim(|a| self.is_zero(a, s));
            // The leading terms cancel out, unless all but one of them are constants,
            // e.g., in (q + r/w) - q, where q + r/w is tight.
            cancels = f.asymptotic_exponent() < max_exponent && non_constant_leading > 1;
            loose |= cancels;
        } else {
            // ∞ · 0
            loose |= min_exponent < 0 && max_exponent > 0;
        }
        Some((f, loose, cancels))
    }

    /// Returns `true` if `a` is a polynomial in σ that is certainly away from 0 for all σ
    /// on the unit circle, where σ is `sigma`; see [`Self::sigma_polynomial`].
    ///
    /// The factors of a product and the base of a positive integer power are tested first,
    /// since evaluating the expanded polynomial over an arc of the circle can overestimate
    /// its range much, e.g., for (5/4 - 3σ/4)^6.
    fn is_away_from_zero(&mut self, a: &Expr, sigma: &Expr) -> bool {
        use {BinaryOp::*, NaryOp::*};
        match a {
            binary!(Pow, x, constant!(n))
                if n.rational().is_some_and(|n| n.is_integer() && *n > 0)
                    && self.is_away_from_zero(x, sigma) =>
            {
                true
            }
            nary!(Times, xs) if xs.iter().all(|x| self.is_away_from_zero(x, sigma)) => true,
            _ => self
                .sigma_polynomial(a, sigma)
                .is_some_and(|cs| is_away_from_zero_on_unit_circle(&cs)),
        }
    }

    /// Returns `true` if `x` is s.
    fn is_variable(&mut self, x: &Expr, s: Variable) -> bool {
        match s {
            Variable::Parameter(_) => matches!(x, var!(_)),
            Variable::Combination(comb) => self
                .linear_combination(x)
                .and_then(|x_lc| comb.decompose(&x_lc))
                .is_some_and(|(lambda, mu, c)| {
                    (lambda - ComplexConstant::one()).is_certainly_zero()
                        && mu.is_certainly_zero()
                        && c.is_certainly_zero()
                }),
        }
    }

    /// Returns `(c_0, …, c_k)` such that `a` = c_0 + c_1 σ + … + c_k σ^k, where σ is `sigma`,
    /// if `a` is built from constants and σ by sums, products, positive integer powers,
    /// and intersections, of which the first operands are read.
    fn sigma_polynomial(&mut self, a: &Expr, sigma: &Expr) -> Option<Vec<ComplexConstant>> {
        let key = (a.node_address(), sigma.node_address());
        if let Some((_, _, p)) = self.sigma_polynomials.get(&key) {
            return p.clone();
        }
        let p = self.sigma_polynomial_of_node(a, sigma);
        self.sigma_polynomials
            .insert(key, (a.clone(), sigma.clone(), p.clone()));
        p
    }

    /// The same as [`Self::sigma_polynomial`], but without looking up the cache for `a`.
    fn sigma_polynomial_of_node(&mut self, a: &Expr, sigma: &Expr) -> Option<Vec<ComplexConstant>> {
        use {BinaryOp::*, NaryOp::*};
        fn add(p: Vec<ComplexConstant>, q: Vec<ComplexConstant>) -> Vec<ComplexConstant> {
            let (mut p, q) = if p.len() >= q.len() { (p, q) } else { (q, p) };
            for (a, b) in p.iter_mut().zip(q) {
                *a = a.clone() + b;
            }
            p
        }
        fn mul(p: &[ComplexConstant], q: &[ComplexConstant]) -> Vec<ComplexConstant> {
            let mut r = vec![ComplexConstant::zero(); p.len() + q.len() - 1];
            for (i, a) in p.iter().enumerate() {
                for (j, b) in q.iter().enumerate() {
                    r[i + j] = r[i + j].clone() + a.clone() * b.clone();
                }
            }
            r
        }
        Some(match a {
            _ if a == sigma => vec![ComplexConstant::zero(), ComplexConstant::one()],
            _ if a.constant => {
                let a_lc = self.linear_combination(a)?;
                if !a_lc.terms.is_empty() {
                    return None;
                }
                vec![a_lc.constant.clone()]
            }
            binary!(Intersect, x, _) => self.sigma_polynomial(x, sigma)?,
            binary!(Pow, x, constant!(n))
                if let Some(n) = n
                    .rational()
                    .filter(|n| n.is_integer() && **n > 0)
                    .and_then(|n| n.numer().to_usize())
                    .filter(|&n| n <= RationalFunction::MAX_DEGREE) =>
            {
                let x = self.sigma_polynomial(x, sigma)?;
                let mut p = vec![ComplexConstant::one()];
                for _ in 0..n {
                    p = mul(&p, &x);
                }
                p
            }
            nary!(Plus, xs) => {
                let mut p = vec![ComplexConstant::zero()];
                for x in xs {
                    p = add(p, self.sigma_polynomial(x, sigma)?);
                }
                p
            }
            nary!(Times, xs) => {
                let mut p = vec![ComplexConstant::one()];
                for x in xs {
                    p = mul(&p, &self.sigma_polynomial(x, sigma)?);
                }
                p
            }
            _ => return None,
        })
    }

    /// Returns `a` collected into c_0 + c_1 σ + … + c_k σ^k with constants c_0, …, c_k,
    /// where σ is `sigma`, if `a` is a polynomial in σ; see [`Self::sigma_polynomial`].
    /// If `a` is a product of degree 2 or higher in σ, it is intersected with the polynomial
    /// instead; see [`RewriteRationalFunctions`].
    fn collect_sigma(&mut self, a: Expr, sigma: &Expr) -> Expr {
        let Some(cs) = self.sigma_polynomial(&a, sigma) else {
            return a;
        };
        let collected = Expr::sum(
            cs.iter()
                .enumerate()
                .filter(|(_, c)| !c.is_certainly_zero())
                .map(|(k, c)| {
                    let pow = match k {
                        0 => return c.to_expr(true),
                        1 => sigma.clone(),
                        _ => Expr::binary(
                            BinaryOp::Pow,
                            sigma.clone(),
                            Expr::constant(Rational::from(k as u32).into()),
                        ),
                    };
                    Expr::product(vec![c.to_expr(true), pow])
                })
                .collect(),
        );
        if !matches!(a, nary!(NaryOp::Plus, _)) && cs.len() > 2 && !collected.is_certainly_zero() {
            Expr::binary(BinaryOp::Intersect, a, collected)
        } else {
            collected
        }
    }

    /// Transforms the operands of the sum or the product `e` that depend only on the same parameters
    /// together, and visits the other operands. Returns `None` if no operands are transformed.
    fn rewrite_operands(&mut self, e: &Expr) -> Option<Expr> {
        let nary!(op @ (NaryOp::Plus | NaryOp::Times), xs) = e else {
            return None;
        };
        // Nested sums or products are flattened only if some of the operands are transformed,
        // so that the structure is kept for the other transformations.
        let mut operands = vec![];
        flatten(*op, xs, &mut operands);
        let mut sets = vec![];
        for x in &operands {
            if !x.vars.is_empty() && Self::PARAMS.contains(x.vars) && !sets.contains(&x.vars) {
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
}

impl VisitMut for RewriteRationalFunctions<'_> {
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
        if let Some(new_e) = self.rewrite(e).or_else(|| self.rewrite_operands(e)) {
            *e = new_e;
        } else {
            traverse_expr_mut(self, e);
        }
    }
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
    !e.vars.is_empty()
        && RewriteRationalFunctions::PARAMS.contains(e.vars)
        && e.subexprs().any(|e| {
            matches!(e, binary!(BinaryOp::Pow, x, constant!(a))
                if !x.constant && a.to_f64().is_some_and(|a| a < 0.0))
        })
}

/// Returns `true` if `e` is built from constants and variables by sums, products with at most
/// one factor that is not constant, and complex conjugation, thus is affine in the variables.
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

/// Returns the least common multiple of the denominators of the exponents of the powers of s
/// in the operands of sums, products, and integer powers in `e`,
/// where `is_s` returns `true` for s.
fn root(e: &Expr, is_s: &mut impl FnMut(&Expr) -> bool) -> Integer {
    use {BinaryOp::*, NaryOp::*};
    match e {
        binary!(Pow, x, constant!(a)) if is_s(x) => {
            a.rational().map_or(Integer::from(1), |a| a.denom().clone())
        }
        binary!(Pow, x, constant!(a)) if a.rational().is_some_and(|a| a.is_integer()) => {
            root(x, is_s)
        }
        nary!(Plus | Times, xs) => xs
            .iter()
            .fold(Integer::from(1), |acc, x| acc.lcm(&root(x, is_s))),
        _ => Integer::from(1),
    }
}

/// Transforms `z 1/w` into `intersect(z 1/w, q + r 1/w)` if z = q w + r for some constants q and r.
///
/// Where both z and w are large, z 1/w is as wide as ∞/∞, whereas q + r 1/w is tight.
/// Near the zeros of z, the latter suffers from cancellation, whereas the former is tight.
///
/// z 1/w is sought among the factors of each product, including those of the products nested in it:
/// 1/w is one of them, and z is either the product of all the others or one of them.
/// 1/w is either `w^-1` or `u^-a` with w = u^a, where `u` is complex and `a` is a positive
/// rational number, into which [`NormalizePowers`] transforms `(u^a)^-1`.
/// Nested products are visited first, so the fraction in `(z / w) y` is found even if z is a product.
///
/// Whether z = q w + r is tested on z and w expanded by [`ExpandComplexFunctions`] and simplified.
///
/// Precondition: [`NormalizePowers`] has been applied to the expression.
struct RewriteFractions<'a> {
    expander: &'a mut ExpandComplexFunctions,
    cache: VisitCache,
}

impl<'a> RewriteFractions<'a> {
    fn new(expander: &'a mut ExpandComplexFunctions) -> Self {
        Self {
            expander,
            cache: VisitCache::default(),
        }
    }
}

impl VisitMut for RewriteFractions<'_> {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        traverse_expr_mut(self, e);

        while let Some(new_e) = self.rewrite_fraction(e) {
            *e = new_e;
        }
    }
}

impl RewriteFractions<'_> {
    /// Returns `e` with a fraction z 1/w among its factors transformed, if there is any.
    fn rewrite_fraction(&mut self, e: &Expr) -> Option<Expr> {
        use {BinaryOp::*, NaryOp::*};

        fn collect_factors<'a>(e: &'a Expr, xs: &mut Vec<&'a Expr>) {
            match e {
                nary!(Times, ys) => ys.iter().for_each(|y| collect_factors(y, xs)),
                _ => xs.push(e),
            }
        }
        let mut xs = vec![];
        collect_factors(e, &mut xs);

        for j in 0..xs.len() {
            let w = match xs[j] {
                binary!(Pow, w, constant!(a)) if a.to_f64() == Some(-1.0) => w.clone(),
                binary!(Pow, u, constant!(a))
                    if u.ty == ValueType::Complex && a.rational().is_some_and(|q| *q < 0) =>
                {
                    Expr::binary(Pow, u.clone(), Expr::constant(-a.clone()))
                }
                _ => continue,
            };
            let winv = xs[j];
            let others = (0..xs.len()).filter(|&i| i != j).collect::<Vec<_>>();
            let mut numerators = vec![others.clone()];
            if others.len() > 1 {
                numerators.extend(others.iter().map(|&i| vec![i]));
            }
            let mut w_lc = None;
            for zs in numerators {
                let z = Expr::product(zs.iter().map(|&i| xs[i].clone()).collect());
                // Skip z with a variable that w does not have,
                // for which z = q w + r holds only if the variable cancels out.
                if !w.vars.contains(z.vars) {
                    continue;
                }
                let Some(w_lc) =
                    w_lc.get_or_insert_with(|| LinearCombination::new(&self.expander.expanded(&w)))
                else {
                    continue;
                };
                let Some(z_lc) = LinearCombination::new(&self.expander.expanded(&z)) else {
                    continue;
                };
                let Some((q, r)) = z_lc.divide(w_lc) else {
                    continue;
                };
                let complex = z.ty == ValueType::Complex || w.ty == ValueType::Complex;
                let z_winv = Expr::product(vec![z, winv.clone()]);
                let r_winv = Expr::product(vec![r.to_expr(complex), winv.clone()]);
                let q_plus_r_winv = Expr::sum(vec![q.to_expr(complex), r_winv]);
                let inter = Expr::binary(Intersect, z_winv, q_plus_r_winv);

                let mut factors = (0..xs.len())
                    .filter(|i| *i != j && !zs.contains(i))
                    .map(|i| xs[i].clone())
                    .collect::<Vec<_>>();
                factors.push(inter);
                return Some(Expr::product(factors));
            }
        }
        None
    }
}

/// Replaces each complex-valued expression with `(Complex x y)`, where `x` and `y` are real-valued,
/// and the magnitude of each complex-valued expression with a real-valued one; see [`Self::abs`].
///
/// Precondition: [`PreTransform`] has been applied to the expression.
#[derive(Clone)]
struct ExpandComplexFunctions {
    ctx: Context,
    binary_ops: HashMap<BinaryOp, Expr>,   // f(z, w)
    unary_ops: HashMap<UnaryOp, Expr>,     // f(z)
    abs_unary_ops: HashMap<UnaryOp, Expr>, // |f(z)|
    real_pow: Expr,                        // z^a /; a ∈ ℝ
    sqr: Expr,                             // z^2
    cache: VisitCache,
}

impl ExpandComplexFunctions {
    fn new() -> Self {
        Self {
            ctx: Context::new()
                .def(
                    "u",
                    Def::var(
                        "u",
                        VarProps {
                            totally_defined: true,
                            ty: ValueType::Real,
                            ..Default::default()
                        },
                    ),
                )
                .def(
                    "v",
                    Def::var(
                        "v",
                        VarProps {
                            totally_defined: true,
                            ty: ValueType::Real,
                            ..Default::default()
                        },
                    ),
                )
                .def("complex", Def::binary(BinaryOp::Complex))
                .def("hypot", Def::binary(BinaryOp::Hypot))
                .def("intersect", Def::binary(BinaryOp::Intersect))
                .def("ReLog", Def::binary(BinaryOp::ReLn))
                .def("ReRecip", Def::binary(BinaryOp::ReRecip))
                .def(
                    "ReSignNonnegative",
                    Def::binary(BinaryOp::ReSignNonnegative),
                ),
            binary_ops: HashMap::new(),
            unary_ops: HashMap::new(),
            abs_unary_ops: HashMap::new(),
            real_pow: Expr::default(),
            sqr: Expr::default(),
            cache: VisitCache::default(),
        }
    }

    fn def_binary(&mut self, op: BinaryOp, body: &str) {
        let e = self.make_def(&["x", "y", "u", "v"], body);
        self.binary_ops.insert(op, e);
    }

    fn def_unary(&mut self, op: UnaryOp, body: &str) {
        let e = self.make_def(&["x", "y"], body);
        self.unary_ops.insert(op, e);
    }

    fn def_abs_unary(&mut self, op: UnaryOp, body: &str) {
        let e = self.make_def(&["x", "y"], body);
        self.abs_unary_ops.insert(op, e);
    }

    fn make_def(&mut self, params: &[&str], body: &str) -> Expr {
        let mut e = parse_expr(body, &[Context::builtin(), &self.ctx]).unwrap();
        strip_source_ranges(&mut e);
        PreTransform::default().visit_expr_mut(&mut e);
        NormalizeRelationalExprs::default().visit_expr_mut(&mut e);
        ExpandBoole::default().visit_expr_mut(&mut e);
        self.visit_expr_mut(&mut e);
        // Later definitions change the results of visiting the nodes visited here.
        self.cache.clear();
        simplify(&mut e);
        Parametrize::new(params).visit_expr_mut(&mut e);
        e
    }
}

impl Default for ExpandComplexFunctions {
    fn default() -> Self {
        thread_local! {
            // Building the definitions is costly.
            static DEFAULT: ExpandComplexFunctions = ExpandComplexFunctions::with_definitions();
        }
        DEFAULT.with(ExpandComplexFunctions::clone)
    }
}

impl ExpandComplexFunctions {
    fn with_definitions() -> Self {
        use {BinaryOp::*, UnaryOp::*};

        let mut v = Self::new();
        // Some of the definitions may depend on previous ones.
        // `complex(x, y)` is used instead of `x + i y`, which adds `0 y` to the real part
        // to preserve the domain of `y` unless `y` is totally defined.

        v.real_pow = v.make_def(
            &["x", "y", "u"],
            "if(x = 0 ∧ y = 0 ∧ u > 0, 0, complex(exp(u ReLog(x, y)) cos(u atan2(y, x)), exp(u ReLog(x, y)) sin(u atan2(y, x))))",
        );
        v.sqr = v.make_def(&["x", "y"], "x^2 - y^2 + 2 i x y");
        v.def_unary(Abs, "hypot(x, y)");
        v.def_unary(Cos, "cos(x) cosh(y) - i sin(x) sinh(y)");
        v.def_unary(Cosh, "cosh(x) cos(y) + i sinh(x) sin(y)");
        v.def_unary(Exp, "exp(x) cos(y) + i exp(x) sin(y)");
        v.def_unary(Ln, "complex(ReLog(x, y), atan2(y, x))");
        v.def_binary(
            Pow,
            "if(x = 0 ∧ y = 0 ∧ u > 0, 0, exp((u + i v) log(x + i y)))",
        );
        v.def_unary(Sin, "sin(x) cosh(y) + i cos(x) sinh(y)");
        v.def_unary(Sinh, "sinh(x) cos(y) + i cosh(x) sin(y)");

        // |cos(x + i y)|^2 = cos(x)^2 + sinh(y)^2, and so on, in which x and y occur once each,
        // whereas they occur twice in the parts.
        v.def_abs_unary(Cos, "hypot(cos(x), sinh(y))");
        v.def_abs_unary(Cosh, "hypot(sinh(x), cos(y))");
        v.def_abs_unary(Sin, "hypot(sin(x), sinh(y))");
        v.def_abs_unary(Sinh, "hypot(sinh(x), sin(y))");

        // In the following definitions, `intersect(f, g)` combines two forms of the same value,
        // each of which is tight where the other is not.

        // tan(x + i y) = (sin(2x) + i sinh(2y)) / (cos(2x) + cosh(2y))
        //              = (sin(2x) + i sinh(2y)) / (2 (cos(x)^2 + sinh(y)^2))
        // Every term is divided by cosh(2y) to keep it bounded, and sinh(y)^2 / cosh(2y)
        // is written as tanh(y)^2 / (1 + tanh(y)^2) to avoid overflow.
        // The former is tighter over wide regions, and the latter avoids cancellation near the poles.
        let tan_den = |x: &str, y: &str| {
            format!("intersect(1 + cos(2{x}) / cosh(2{y}), 2 (cos({x})^2 / cosh(2{y}) + tanh({y})^2 / (1 + tanh({y})^2)))")
        };
        v.def_unary(
            Tan,
            &format!(
                "complex(sin(2x) / cosh(2y), tanh(2y)) / {}",
                tan_den("x", "y")
            ),
        );

        // tanh(x + i y) = (sinh(2x) + i sin(2y)) / (cosh(2x) + cos(2y))
        //               = (sinh(2x) + i sin(2y)) / (2 (sinh(x)^2 + cos(y)^2))
        // Evaluated in the same way as tan.
        v.def_unary(
            Tanh,
            &format!(
                "complex(tanh(2x), sin(2y) / cosh(2x)) / {}",
                tan_den("y", "x")
            ),
        );

        // |tan(x + i y)|^2 = (cosh(2y) - cos(2x)) / (cosh(2y) + cos(2x))
        //                  = (sin(x)^2 + sinh(y)^2) / (cos(x)^2 + sinh(y)^2)
        // The numerator and the denominator are evaluated in the same way as the denominator of tan.
        // At the poles, the numerators of both parts of tan vanish along with the denominator,
        // thus |tan| computed from them is enclosed by [0, ∞], whereas this is tight.
        let abs_tan = |x: &str, y: &str| {
            let den = tan_den(x, y);
            format!("sqrt(intersect(1 - cos(2{x}) / cosh(2{y}), 2 (sin({x})^2 / cosh(2{y}) + tanh({y})^2 / (1 + tanh({y})^2))) / {den})")
        };
        v.def_abs_unary(Tan, &abs_tan("x", "y"));
        // |tanh(x + i y)| = |tan(y + i x)|.
        v.def_abs_unary(Tanh, &abs_tan("y", "x"));

        let z = "(x + i y)";
        // Re(acosh(z)) = acosh((|z + 1| + |z - 1|) / 2), which is tight even where arg(z) varies widely.
        let re_acosh = format!("cosh⁻¹((|{z} + 1| + |{z} - 1|) / 2)");

        // asin(z) = -i log(i z + sqrt(1 - z^2))
        //         = i log(sqrt(1 - z^2) - i z)
        // The arguments of the logarithms are the reciprocals of each other
        // and never negative real numbers.
        // |Im(asin(z))| = Re(acosh(z)). Its sign is sgn(y) if y ≠ 0, -sgn(x) otherwise,
        // written without `if`, which would also yield 0 where y spans 0.
        v.def_unary(
            Asin,
            &format!("complex(intersect(arg(i {z} + sqrt(1 - {z}^2)), -arg(sqrt(1 - {z}^2) - i {z})), intersect(intersect(-log(|i {z} + sqrt(1 - {z}^2)|), log(|sqrt(1 - {z}^2) - i {z}|)), sgn(2 sgn(y) - sgn(x)) {re_acosh}))"),
        );

        // acos(z) = π/2 + i log(i z + sqrt(1 - z^2))
        //         = π/2 - asin(z)
        v.def_unary(Acos, "π/2 - sin⁻¹(x + i y)");

        // acosh(z) = log(z + sqrt(z - 1) sqrt(z + 1))
        //          = 2 log(sqrt(z + 1) + sqrt(z - 1)) - log(2)
        // The latter (Kahan) is tight for large |z|. The two forms share the square roots,
        // and thus their branch cut sites; otherwise, the intersection would have too many branches.
        v.def_unary(
            Acosh,
            &format!("complex(intersect(intersect(log(|{z} + sqrt({z} - 1) sqrt({z} + 1)|), 2 log(|sqrt({z} + 1) + sqrt({z} - 1)|) - log(2)), {re_acosh}), intersect(arg({z} + sqrt({z} - 1) sqrt({z} + 1)), 2 arg(sqrt({z} + 1) + sqrt({z} - 1))))"),
        );

        // asinh(z) = log(z + sqrt(z^2 + 1))
        //          = -i asin(i z)
        v.def_unary(Asinh, "-i sin⁻¹(i (x + i y))");

        // atan(z) = i/2 (log(1 - i z) - log(1 + i z))
        //         = 1/2 (arg(1 + i z) - arg(1 - i z)) + i/2 (log|1 - i z| - log|1 + i z|)
        //         = s/2 arg(1 - |z|^2 + 2 i s x) + i/2 atanh(2 y / (1 + |z|^2)),
        // where s = -1 if y < 0 and 1 otherwise, so that π, which arg takes on the cut,
        // becomes -π on that of atan for y < -1. In the last form, the arguments of arg and atanh
        // are divided by 1 + |z|^2, which makes it tight except near the poles ±i,
        // where the second form is tight.
        let s = "(1 - 2 ReSignNonnegative(-y, 0))";
        v.def_unary(
            Atan,
            &format!("complex(intersect(1/2 (arg(1 + i {z}) - arg(1 - i {z})), {s} atan2({s} 2 ReRecip(x, hypot(1, y)), 2 ReRecip(1, hypot(x, y)) - 1) / 2), intersect(1/4 (log((1 + y)^2 + x^2) - log((1 - y)^2 + x^2)), 1/2 tanh⁻¹(2 ReRecip(y, hypot(1, x)))))"),
        );

        // atanh(z) = 1/2 (log(1 + z) - log(1 - z))
        //          = 1/2 (log|1 + z| - log|1 - z|) + i/2 (arg(1 + z) - arg(1 - z))
        //          = 1/2 atanh(2 x / (1 + |z|^2)) + i s/2 arg(1 - |z|^2 + 2 i s y),
        // where s = -1 if x > 0 and 1 otherwise, evaluated in the same way as atan.
        let s = "(1 - 2 ReSignNonnegative(x, 0))";
        v.def_unary(
            Atanh,
            &format!("complex(intersect(1/4 (log((1 + x)^2 + y^2) - log((1 - x)^2 + y^2)), 1/2 tanh⁻¹(2 ReRecip(x, hypot(1, y)))), intersect(1/2 (arg(1 + {z}) - arg(1 - {z})), {s} atan2({s} 2 ReRecip(y, hypot(1, x)), 2 ReRecip(1, hypot(x, y)) - 1) / 2))"),
        );

        v.def_binary(Log, "log(u + i v) / log(x + i y)");
        v
    }
}

impl VisitMut for ExpandComplexFunctions {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        match &*e {
            unary!(UnaryOp::Abs, z) if z.ty == ValueType::Complex => {
                *e = self.abs(z.clone());
            }
            _ => {
                traverse_expr_mut(self, e);
                self.expand(e);
            }
        }
    }
}

/// Returns `template` with its parameters replaced with `args`; see [`Parametrize`].
fn instantiate(template: &Expr, args: Vec<Expr>) -> Expr {
    let mut e = template.clone();
    Substitute::new(args).visit_expr_mut(&mut e);
    e
}

/// Returns the reciprocal of `z`, which has been expanded.
fn expanded_reciprocal(z: Expr) -> Expr {
    use BinaryOp::*;
    // 1 / (x + i y) = f(x, y) - i f(y, x), where f is `ReRecip`.
    let (x, y) = complex_parts(&z);
    Expr::binary(
        Complex,
        Expr::binary(ReRecip, x.clone(), y.clone()),
        Expr::negative(Expr::binary(ReRecip, y, x)),
    )
}

/// Returns the real and imaginary parts of `e`, which has been expanded.
fn complex_parts(e: &Expr) -> (Expr, Expr) {
    match e {
        binary!(BinaryOp::Complex, x, y) => (x.clone(), y.clone()),
        _ => {
            assert_eq!(e.ty, ValueType::Real);
            (e.clone(), Expr::zero())
        }
    }
}

impl ExpandComplexFunctions {
    /// The maximum n for which z^n is expanded only via products; see [`Self::integer_power`].
    const MAX_SMALL_EXPONENT: i32 = 4;

    /// Returns (n, log) if `a` is an integer n ≠ 0, where z^n is expanded via products,
    /// and `log` is whether they are intersected with the expansion via log(z).
    ///
    /// The products have no branch cut, unlike log(z), which keeps the signs of the parts
    /// for large |z|, and for n < 0, stays defined near z = 0, where the products underflow.
    /// The expansion via log(z) is omitted for n = -1 and 1 ≤ n ≤ [`Self::MAX_SMALL_EXPONENT`]
    /// to keep these common powers cheap.
    fn integer_power(a: &Real) -> Option<(i32, bool)> {
        let q = a.rational().filter(|q| q.is_integer())?;
        let n = q.numer().to_i32().filter(|&n| n != 0)?;
        Some((n, n != -1 && !(1..=Self::MAX_SMALL_EXPONENT).contains(&n)))
    }

    /// Returns a copy of `e` expanded and simplified.
    fn expanded(&mut self, e: &Expr) -> Expr {
        let mut e = e.clone();
        self.visit_expr_mut(&mut e);
        simplify(&mut e);
        e
    }

    /// Returns |`z`| expanded, where `z` has not been expanded.
    ///
    /// |z| is transformed recursively before `z` is expanded, since the real and imaginary parts
    /// of an expression are enclosed independently, and are wide where its arguments vary widely.
    /// The transformed expressions are undefined exactly where the original ones are.
    fn abs(&mut self, mut z: Expr) -> Expr {
        use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
        let is_positive_constant = |e: &Expr| {
            matches!(e, constant!(_) | nullary!(_))
                && e.eval()
                    .is_some_and(|a| a.interval().iter().all(|a| a.x.inf() > 0.0))
        };
        if z.ty != ValueType::Complex {
            self.visit_expr_mut(&mut z);
            return Expr::unary(Abs, z);
        }
        let has_coords = z.vars.intersects(VarSet::X | VarSet::Y);
        let mut e = match &z {
            unary!(Conj, z) => {
                // |conj(z)| → |z|
                self.abs(z.clone())
            }
            unary!(Exp, z) => {
                // |exp(z)| → exp(Re(z))
                Expr::unary(Exp, self.re(z.clone()))
            }
            unary!(Sign, z) => {
                // |sgn(z)| → sgn(|z|)
                Expr::unary(Sign, self.abs(z.clone()))
            }
            unary!(op, z) if self.abs_unary_ops.contains_key(op) => {
                // |f(x + i y)| → g(x, y) for some elementary functions f, such as cos and tan,
                // where g is defined in `abs_unary_ops`.
                let op = *op;
                let mut z = z.clone();
                self.visit_expr_mut(&mut z);
                let (x, y) = complex_parts(&z);
                instantiate(&self.abs_unary_ops[&op], vec![x, y])
            }
            binary!(Intersect, z, w) => {
                // |intersect(z, w)| → intersect(|z|, |w|)
                Expr::binary(Intersect, self.abs(z.clone()), self.abs(w.clone()))
            }
            binary!(Pow, z, w) if w.ty == ValueType::Real => {
                // |z^w| /; w ∈ ℝ → |z|^w, which is undefined at z = 0 with w ≤ 0, as z^w is.
                // Near z = 0, either part of z^w with w < 0 can be 0,
                // thus |z^w| is enclosed by [0, ∞], whereas |z|^w is tight.
                let mut w = w.clone();
                self.visit_expr_mut(&mut w);
                Expr::binary(Pow, self.abs(z.clone()), w)
            }
            binary!(Pow, a, z) if is_positive_constant(a) => {
                // |a^z| /; a > 0 → a^Re(z)
                Expr::binary(Pow, a.clone(), self.re(z.clone()))
            }
            ternary!(IfThenElse, c, z, w) => {
                // |if(c, z, w)| → if(c, |z|, |w|)
                let mut c = c.clone();
                self.visit_expr_mut(&mut c);
                Expr::ternary(IfThenElse, c, self.abs(z.clone()), self.abs(w.clone()))
            }
            nary!(Plus, zs)
                if !has_coords
                    && zs.iter().any(|z| z.constant)
                    && zs.iter().any(|z| !z.constant) =>
            {
                // |v + c| → intersect(hypot(Re(v + c), Im(v + c)),
                //   intersect(|v| + [−|c|, |c|], |c| + [−|v|, |v|])),
                // where c is the sum of the constant terms. The bound [||v| − |c||, |v| + |c|]
                // keeps |v + c| away from 0 where |v| dominates |c|, e.g., over the large blocks
                // of the parameters, or where |c| dominates |v|, e.g., |1 + 0.9 exp(i t)|.
                // The bound encloses only the values of |v + c|, not their continuity,
                // so [−1, 1] is decorated with `Def`, since `Intersect` takes the stronger decoration
                // of its operands.
                // The rule applies only if v has neither x nor y, since within the image,
                // the bound rarely helps but adds cost.
                let (cs, vs): (Vec<_>, Vec<_>) = zs.iter().cloned().partition(|z| z.constant);
                self.visit_expr_mut(&mut z);
                let abs_v = self.abs(Expr::sum(vs));
                let abs_c = self.abs(Expr::sum(cs));
                let plus_minus = |x: Expr, y: Expr| {
                    let unit = DecInterval::set_dec(interval!(-1.0, 1.0).unwrap(), Decoration::Def);
                    Expr::sum(vec![x, Expr::product(vec![Expr::constant(unit.into()), y])])
                };
                let bound = Expr::binary(
                    Intersect,
                    plus_minus(abs_v.clone(), abs_c.clone()),
                    plus_minus(abs_c, abs_v),
                );
                let mut exact = Expr::unary(Abs, take(&mut z));
                self.expand(&mut exact);
                Expr::binary(Intersect, exact, bound)
            }
            nary!(Times, zs) => {
                // |z₁ … zₙ| → |z₁| … |zₙ|, which is never wider than |z₁ … zₙ|
                // given the same enclosures of the zᵢ, unless some |zᵢ| exceeds f64::MAX.
                Expr::product(zs.iter().map(|z| self.abs(z.clone())).collect())
            }
            _ => {
                self.visit_expr_mut(&mut z);
                Expr::unary(Abs, z)
            }
        };
        self.expand(&mut e);
        e
    }

    /// Returns Re(`z`) expanded, where `z` has not been expanded.
    fn re(&mut self, mut z: Expr) -> Expr {
        self.visit_expr_mut(&mut z);
        let mut e = Expr::unary(UnaryOp::Re, z);
        self.expand(&mut e);
        e
    }

    /// Returns z^a expanded via log(z), where `z` has been expanded and `a` is real.
    fn real_power_via_log(&self, z: Expr, a: Expr) -> Expr {
        let (x, y) = complex_parts(&z);
        instantiate(&self.real_pow, vec![x, y, a])
    }

    /// Returns z^2, where `z` has been expanded.
    fn square(&self, z: Expr) -> Expr {
        let (x, y) = complex_parts(&z);
        instantiate(&self.sqr, vec![x, y])
    }

    /// Returns z w, where `z` and `w` have been expanded.
    fn multiply(&mut self, z: Expr, w: Expr) -> Expr {
        let mut e = Expr::product(vec![z, w]);
        self.expand(&mut e);
        e
    }

    /// Returns z^n, where `z` has been expanded and n ≥ 1, by repeated squaring.
    ///
    /// Each squaring or multiplication adds a few nodes that share the parts of its operands,
    /// thus the result has O(log n) more nodes than z.
    fn product_power(&mut self, mut z: Expr, mut n: u32) -> Expr {
        let mut result = None;
        loop {
            if n % 2 == 1 {
                result = Some(match result {
                    None => z.clone(),
                    Some(r) => self.multiply(z.clone(), r),
                });
            }
            n /= 2;
            if n == 0 {
                return result.unwrap();
            }
            z = self.square(z);
        }
    }

    /// Expands `e`, whose children have been expanded.
    fn expand(&mut self, e: &mut Expr) {
        use {
            BinaryOp::{Complex, *},
            NaryOp::*,
            TernaryOp::*,
            UnaryOp::*,
            ValueType::{Complex as ComplexT, *},
        };

        match &*e {
            unary!(Arg, binary!(Complex, x, y)) => {
                *e = Expr::binary(Atan2, y.clone(), x.clone());
            }
            unary!(Arg, x) => {
                assert_eq!(x.ty, Real);
                *e = Expr::binary(Atan2, Expr::zero(), x.clone());
            }
            unary!(Conj, binary!(Complex, x, y)) => {
                *e = Expr::binary(Complex, x.clone(), Expr::negative(y.clone()));
            }
            unary!(Conj, x) => {
                assert_eq!(x.ty, Real);
                *e = x.clone();
            }
            unary!(Im, binary!(Complex, x, y)) => {
                *e = Expr::sum(vec![
                    // Keep `x` to preserve the domain.
                    Expr::product(vec![Expr::zero(), x.clone()]),
                    y.clone(),
                ]);
            }
            unary!(Im, x) => {
                assert_eq!(x.ty, Real);
                // Keep `x` to preserve the domain.
                *e = Expr::product(vec![Expr::zero(), x.clone()]);
            }
            unary!(Re, binary!(Complex, x, y)) => {
                *e = Expr::sum(vec![
                    x.clone(),
                    // Keep `y` to preserve the domain.
                    Expr::product(vec![Expr::zero(), y.clone()]),
                ]);
            }
            unary!(Re, x) => {
                assert_eq!(x.ty, Real);
                *e = x.clone();
            }
            unary!(Sign, binary!(Complex, x, y)) => {
                // sgn(x + i y) = f(x, y) - f(-x, y) + i (f(y, x) - f(-y, x)), where f is `ReSignNonnegative`.
                *e = Expr::binary(
                    Complex,
                    Expr::difference(
                        Expr::binary(ReSignNonnegative, x.clone(), y.clone()),
                        Expr::binary(ReSignNonnegative, Expr::negative(x.clone()), y.clone()),
                    ),
                    Expr::difference(
                        Expr::binary(ReSignNonnegative, y.clone(), x.clone()),
                        Expr::binary(ReSignNonnegative, Expr::negative(y.clone()), x.clone()),
                    ),
                );
            }
            unary!(Sign, x) => {
                assert_eq!(x.ty, Real);
                // sgn(x) = f(x, 0) - f(-x, 0).
                *e = Expr::difference(
                    Expr::binary(ReSignNonnegative, x.clone(), Expr::zero()),
                    Expr::binary(ReSignNonnegative, Expr::negative(x.clone()), Expr::zero()),
                );
            }
            unary!(UndefinedFor(UndefinedDomain::NONE), x) => {
                // UndefinedFor(NONE)(x) → x
                *e = x.clone();
            }
            unary!(
                op @ (Sinc | UndefinedFor(UndefinedDomain::AT_0) | Zeta),
                binary!(Complex, x, y)
            ) => {
                let re_op = match op {
                    Sinc => ReSinc,
                    UndefinedFor(_) => ReUndefAt0,
                    Zeta => ReZeta,
                    _ => unreachable!(),
                };
                let im_op = match op {
                    Sinc => ImSinc,
                    UndefinedFor(_) => ImUndefAt0,
                    Zeta => ImZeta,
                    _ => unreachable!(),
                };
                *e = Expr::binary(
                    Complex,
                    Expr::binary(re_op, x.clone(), y.clone()),
                    Expr::binary(im_op, x.clone(), y.clone()),
                );
            }
            unary!(op, binary!(Complex, x, y)) => {
                if let Some(template) = self.unary_ops.get(op) {
                    *e = instantiate(template, vec![x.clone(), y.clone()]);
                }
            }
            binary!(Eq, z, w) if z.ty == ComplexT || w.ty == ComplexT => {
                let ((x, y), (u, v)) = (complex_parts(z), complex_parts(w));
                *e = Expr::nary(AndN, vec![Expr::binary(Eq, x, u), Expr::binary(Eq, y, v)]);
            }
            binary!(Intersect, binary!(Complex, x, y), binary!(Complex, u, v)) => {
                *e = Expr::binary(
                    Complex,
                    Expr::binary(Intersect, x.clone(), u.clone()),
                    Expr::binary(Intersect, y.clone(), v.clone()),
                );
            }
            binary!(Pow, z @ binary!(Complex, _, _), constant!(a))
                if let Some((n, log)) = Self::integer_power(a) =>
            {
                let z = z.clone();
                let polar =
                    log.then(|| self.real_power_via_log(z.clone(), Expr::constant(a.clone())));
                let mut prod = self.product_power(z, n.unsigned_abs());
                if n < 0 {
                    prod = expanded_reciprocal(prod);
                }
                *e = match polar {
                    Some(polar) => {
                        let mut new_e = Expr::binary(Intersect, polar, prod);
                        self.expand(&mut new_e);
                        new_e
                    }
                    None => prod,
                };
            }
            binary!(Pow, z, u) if e.ty == ComplexT && u.ty == Real => {
                *e = self.real_power_via_log(z.clone(), u.clone());
            }
            binary!(op, z, w) if e.ty == ComplexT => {
                if let Some(template) = self.binary_ops.get(op) {
                    let ((x, y), (u, v)) = (complex_parts(z), complex_parts(w));
                    *e = instantiate(template, vec![x, y, u, v]);
                }
            }
            ternary!(IfThenElse, cond, t, f) if e.ty == ComplexT => {
                let ((x, y), (u, v)) = (complex_parts(t), complex_parts(f));
                *e = Expr::binary(
                    Complex,
                    Expr::ternary(IfThenElse, cond.clone(), x, u),
                    Expr::ternary(IfThenElse, cond.clone(), y, v),
                );
            }
            nary!(Plus, zs) if e.ty == ComplexT => {
                let (xs, ys) = zs.iter().map(complex_parts).unzip();
                *e = Expr::binary(Complex, Expr::sum(xs), Expr::sum(ys));
            }
            nary!(Times, zs) if e.ty == ComplexT => {
                // The parts of each factor, where the imaginary part is `None` if it is zero.
                let mut parts = zs.iter().map(|z| match complex_parts(z) {
                    (x, y) if matches!(&y, constant!(a) if a.to_f64() == Some(0.0)) => (x, None),
                    (x, y) => (x, Some(y)),
                });
                let (mut x, mut y) = parts.next().unwrap();
                for (u, v) in parts {
                    // (x + i y) (u + i v) = (x u - y v) + i (y u + x v).
                    (x, y) = match (y, v) {
                        (None, None) => (Expr::product(vec![x, u]), None),
                        (None, Some(v)) => (
                            Expr::product(vec![x.clone(), u]),
                            Some(Expr::product(vec![x, v])),
                        ),
                        (Some(y), None) => (
                            Expr::product(vec![x, u.clone()]),
                            Some(Expr::product(vec![y, u])),
                        ),
                        (Some(y), Some(v)) => (
                            Expr::sum(vec![
                                Expr::product(vec![x.clone(), u.clone()]),
                                Expr::product(vec![Expr::minus_one(), y.clone(), v.clone()]),
                            ]),
                            Some(Expr::sum(vec![
                                Expr::product(vec![y, u]),
                                Expr::product(vec![x, v]),
                            ])),
                        ),
                    };
                }
                // If the product is real, keep its domain in the imaginary part.
                let y = y.unwrap_or_else(|| Expr::product(vec![Expr::zero(), x.clone()]));
                *e = Expr::binary(Complex, x, y);
            }
            _ => (),
        }
    }
}

/// Does the following tasks:
///
/// - Replaces [`BinaryOp::Ge`] and [`BinaryOp::Gt`] with [`BinaryOp::Le`] and [`BinaryOp::Lt`]
///   by flipping the signs of both sides of the inequalities.
/// - Transposes all terms to the left-hand sides of equations and inequalities,
///   leaving zeros on the right-hand sides.
#[derive(Default)]
pub struct NormalizeRelationalExprs {
    cache: VisitCache,
}

impl VisitMut for NormalizeRelationalExprs {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use BinaryOp::*;
        traverse_expr_mut(self, e);

        match e {
            binary!(op @ (Eq | Le | Lt), x, y) => {
                // (op x y) → (op (Plus x (Times -1 y)) 0)
                *e = Expr::binary(*op, Expr::difference(take(x), take(y)), Expr::zero())
            }
            binary!(op @ (Ge | Gt), x, y) => {
                // (op x y) → (inv-op (Plus y (Times -1 x)) 0)
                let inv_op = match op {
                    Ge => Le,
                    Gt => Lt,
                    _ => unreachable!(),
                };
                *e = Expr::binary(inv_op, Expr::difference(take(y), take(x)), Expr::zero())
            }
            _ => (),
        }
    }
}

/// Precondition: [`NormalizeRelationalExprs`] has been applied to the expression.
#[derive(Default)]
pub struct ExpandBoole {
    cache: VisitCache,
}

impl VisitMut for ExpandBoole {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*, UnaryOp::*};

        let mut modified = false;

        if let unary!(Boole, x) = &*e {
            match x {
                bool_constant!(false) => {
                    *e = Expr::zero();
                    modified = true;
                }
                bool_constant!(true) => {
                    *e = Expr::one();
                    modified = true;
                }
                unary!(Not, x) => {
                    *e = Expr::difference(Expr::one(), Expr::unary(Boole, x.clone()));
                    modified = true;
                }
                binary!(op @ (Eq | Le | Lt), x, y) => {
                    assert!(matches!(y, constant!(a) if a.to_f64() == Some(0.0)));
                    let op = match op {
                        Eq => BooleEqZero,
                        Le => BooleLeZero,
                        Lt => BooleLtZero,
                        _ => unreachable!(),
                    };
                    *e = Expr::unary(op, x.clone());
                    modified = true;
                }
                nary!(op @ (AndN | OrN), xs) => {
                    let arith_op = match op {
                        AndN => MinN,
                        OrN => MaxN,
                        _ => unreachable!(),
                    };
                    *e = Expr::nary(
                        arith_op,
                        xs.iter().map(|x| Expr::unary(Boole, x.clone())).collect(),
                    );
                    modified = true;
                }
                _ => (),
            }
        }

        if modified {
            // `e` has not been visited yet.
            self.visit_expr_mut(e);
        } else {
            traverse_expr_mut(self, e);
        }
    }
}

/// Transforms `M1 ... Mn = 0` into `M1' ... Mn' = 0`,
/// where `Mi = mod(xi, yi)` and `Mi' = mod_centered(xi, yi)`.
/// `mod_centered(x, y)` is a single operation that computes `mod(x + y / 2, y) - y / 2`.
/// It gives a tighter enclosure than evaluating that expression as written,
/// in which `y` occurs three times.
///
/// Precondition: [`PreTransform`], [`NormalizeRelationalExprs`], and then [`simplify`]
/// have been applied to the expression.
///
/// It might be better to also apply [`ExpandBoole`] before this one,
/// since transforming equations in the conditions of `if` expressions
/// is not likely to improve the quality of the output.
#[derive(Default)]
pub struct ModEqTransform {
    cache: VisitCache,
}

impl VisitMut for ModEqTransform {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*};
        traverse_expr_mut(self, e);

        if let binary!(Eq, z, _) = e {
            match &*z {
                binary!(Mod, _, _) => {
                    *z = Self::center(z);
                }
                nary!(Times, zs) if zs.iter().all(|z| matches!(z, binary!(Mod, _, _))) => {
                    *z = Expr::product(zs.iter().map(Self::center).collect());
                }
                _ => (),
            }
        }
    }
}

impl ModEqTransform {
    /// Returns `mod_centered(x, y)`, where `z` is `mod(x, y)`.
    fn center(z: &Expr) -> Expr {
        use BinaryOp::*;
        let binary!(Mod, x, y) = z else {
            unreachable!()
        };
        Expr::binary(ModCentered, x.clone(), y.clone())
    }
}

/// Flattens associative n-ary operations of the same kind.
///
/// If the expression has no arguments, it is replaced by the identity element of the operation.
/// If it has exactly one argument, it is replaced by that argument.
#[derive(Default)]
struct Flatten {
    modified: bool,
    cache: VisitCache,
}

impl VisitMut for Flatten {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use NaryOp::*;
        traverse_expr_mut(self, e);

        if let nary!(op @ (AndN | MaxN | MinN | OrN | Plus | Times), xs) = e {
            match &mut xs[..] {
                [] => {
                    *e = match op {
                        AndN => Expr::bool_constant(true),
                        OrN => Expr::bool_constant(false),
                        Plus => Expr::zero(),
                        Times => Expr::one(),
                        MaxN | MinN => panic!(),
                        _ => unreachable!(),
                    };
                    self.modified = true;
                }
                [x] => {
                    *e = take(x);
                    self.modified = true;
                }
                _ => {
                    *xs = xs.drain(..).fold(vec![], |mut acc, x| {
                        match &x {
                            nary!(opx, ys) if opx == op => {
                                acc.extend(ys.iter().cloned());
                                self.modified = true;
                            }
                            _ => acc.push(x),
                        }
                        acc
                    });
                }
            }
        }
    }
}

/// Sorts the operands of commutative n-ary operations in the order of [`cmp_terms`].
#[derive(Default)]
struct SortTerms {
    modified: bool,
    cache: VisitCache,
}

/// Compares terms in an order that mostly follows the canonical order of Wolfram Language.
///
/// Constants come first, ordered as in [`cmp_constants`]. The other terms c y₁ … yₖ x₁ … xₙ,
/// where c y₁ … yₖ is the coefficient as in [`monomial`], are ordered by x₁ … xₙ
/// and then by y₁ … yₖ, as in [`cmp_products`], and then by c, which is 1 if absent,
/// so that like terms, which differ only in their coefficients, are adjacent.
fn cmp_terms(x: &Expr, y: &Expr) -> Ordering {
    // Shared subexpressions are not compared node by node.
    if x.ptr_eq(y) {
        return Ordering::Equal;
    }
    match (x, y) {
        (constant!(x), constant!(y)) => cmp_constants(x, y),
        (constant!(_), _) => Ordering::Less,
        (_, constant!(_)) => Ordering::Greater,
        _ => {
            let (a, ys, xs) = monomial(x);
            let (b, ws, zs) = monomial(y);
            cmp_products(xs, zs)
                .then_with(|| cmp_products(ys, ws))
                .then_with(|| {
                    static ONE: LazyLock<Real> = LazyLock::new(Real::one);
                    cmp_constants(a.unwrap_or(&ONE), b.unwrap_or(&ONE))
                })
        }
    }
}

/// Compares products x₁ … xₙ by xₙ, xₙ₋₁, …, as in [`cmp_factors`], and then by n.
fn cmp_products<'a>(
    xs: impl DoubleEndedIterator<Item = &'a Expr> + Clone,
    ys: impl DoubleEndedIterator<Item = &'a Expr> + Clone,
) -> Ordering {
    cmp_seqs(xs.clone().rev(), ys.clone().rev(), cmp_factors)
        .then_with(|| xs.count().cmp(&ys.count()))
}

/// Compares factors, which are not products, in the following order:
///
/// 1. Constants, ordered as in [`cmp_constants`].
/// 2. Nullary operations, in the order of declaration.
/// 3. Variables, ordered by their names.
/// 4. The others, ordered by the numbers of operands, the operations as in [`cmp_operations`],
///    and then by the operands.
///
/// Except for constants, a power x^a is placed next to x, i.e., it is ordered by x and then by a,
/// where the other factors y are regarded as y^1. UndefinedFor(u)(x)^a is placed right after x^a,
/// so that [`simplify_product`] can collect them.
fn cmp_factors(x: &Expr, y: &Expr) -> Ordering {
    thread_local! {
        static ONE: &'static Expr = Box::leak(Box::new(Expr::one()));
    }
    // Returns (x, a, u) such that `e` = UndefinedFor(u)(x)^a, regarding x as
    // UndefinedFor(NONE)(x), or `None` if `e` is neither a power nor UndefinedFor,
    // where UndefinedFor(u)(x) is regarded as UndefinedFor(u)(x)^1.
    fn power(e: &Expr) -> Option<(&Expr, &Expr, UndefinedDomain)> {
        match e {
            binary!(BinaryOp::Pow, x, a) => {
                let (x, u) = strip_undefined_for(x);
                Some((x, a, u))
            }
            _ => match strip_undefined_for(e) {
                (_, UndefinedDomain::NONE) => None,
                (x, u) => Some((x, ONE.with(|one| *one), u)),
            },
        }
    }
    if x.ptr_eq(y) {
        return Ordering::Equal;
    }
    match (x, y) {
        (constant!(x), constant!(y)) => cmp_constants(x, y),
        (constant!(_), _) => Ordering::Less,
        (_, constant!(_)) => Ordering::Greater,
        _ if power(x).is_some() || power(y).is_some() => {
            let one = ONE.with(|one| *one);
            let (x1, x2, u) = power(x).unwrap_or((x, one, UndefinedDomain::NONE));
            let (y1, y2, v) = power(y).unwrap_or((y, one, UndefinedDomain::NONE));
            cmp_terms(x1, y1)
                .then_with(|| cmp_terms(x2, y2))
                .then_with(|| u.cmp(&v))
        }
        (nullary!(f), nullary!(g)) => f.cmp(g),
        (nullary!(_), _) => Ordering::Less,
        (_, nullary!(_)) => Ordering::Greater,
        (var!(x), var!(y)) => x.cmp(y),
        (var!(_), _) => Ordering::Less,
        (_, var!(_)) => Ordering::Greater,
        _ => x
            .children()
            .count()
            .cmp(&y.children().count())
            .then_with(|| cmp_operations(x, y))
            .then_with(|| cmp_seqs(x.children(), y.children(), cmp_terms)),
    }
}

/// Returns (c, [y₁, …, yₖ], [x₁, …, xₙ]) such that `e` = c y₁ … yₖ x₁ … xₙ,
/// where c y₁ … yₖ is the coefficient of `e`, i.e., c is the constant factor,
/// which is `None` if absent, and y₁, …, yₖ are the other factors without variables.
/// If `e` has no variables, k = 0; otherwise, all terms without variables would be like terms.
///
/// Precondition: `e` is not a constant.
fn monomial(
    e: &Expr,
) -> (
    Option<&Real>,
    impl DoubleEndedIterator<Item = &Expr> + Clone,
    impl DoubleEndedIterator<Item = &Expr> + Clone,
) {
    let (c, xs) = match e {
        nary!(NaryOp::Times, xs) => match &xs[..] {
            [constant!(c), xs @ ..] => (Some(c), xs),
            xs => (None, xs),
        },
        _ => (None, slice::from_ref(e)),
    };
    let has_vars = !e.constant;
    let in_coefficient = move |x: &&Expr| has_vars && x.constant;
    (
        c,
        xs.iter().filter(in_coefficient),
        xs.iter().filter(move |x| !in_coefficient(x)),
    )
}

/// Returns (a, u) such that `e` = a u, where a is the coefficient of `e`
/// and u is the product of the other factors; see [`monomial`].
fn split_coefficient(e: Expr) -> (Expr, Expr) {
    let has_vars = !e.constant;
    let mut xs = match &e {
        nary!(NaryOp::Times, xs) => xs.clone(),
        _ => vec![e],
    };
    let (a, u) = if has_vars {
        xs.into_iter().partition(|x| x.constant)
    } else if let Some(constant!(_)) = xs.first() {
        let u = xs.split_off(1);
        (xs, u)
    } else {
        (vec![], xs)
    };
    (Expr::product(a), Expr::product(u))
}

/// Compares constants: rational numbers come first, then rational multiples of π,
/// and then the others. The former two are ordered by their exact values,
/// and the others by the endpoints of their hulls.
fn cmp_constants(x: &Real, y: &Real) -> Ordering {
    match (x.rational(), y.rational()) {
        (Some(x), Some(y)) => return x.cmp(y),
        (Some(_), None) => return Ordering::Less,
        (None, Some(_)) => return Ordering::Greater,
        _ => (),
    }
    match (x.rational_pi(), y.rational_pi()) {
        (Some(x), Some(y)) => return x.cmp(y),
        (Some(_), None) => return Ordering::Less,
        (None, Some(_)) => return Ordering::Greater,
        _ => (),
    }
    let hull = |x: &Real| {
        let x = x.interval();
        let inf = x.iter().fold(f64::INFINITY, |inf, x| inf.min(x.x.inf()));
        let sup = x
            .iter()
            .fold(f64::NEG_INFINITY, |sup, x| sup.max(x.x.sup()));
        (inf, sup)
    };
    hull(x).partial_cmp(&hull(y)).unwrap_or(Ordering::Equal)
}

/// Compares the sequences lexicographically with `cmp`, without regard to their lengths.
fn cmp_seqs<'a>(
    xs: impl Iterator<Item = &'a Expr>,
    ys: impl Iterator<Item = &'a Expr>,
    cmp: impl Fn(&Expr, &Expr) -> Ordering,
) -> Ordering {
    xs.zip(ys)
        .map(|(x, y)| cmp(x, y))
        .find(|o| o.is_ne())
        .unwrap_or(Ordering::Equal)
}

/// Compares the operations of `x` and `y`, which have the same number of operands:
/// Boolean constants, unary operations, [`ExprKind::Pown`] by the exponents,
/// [`ExprKind::Rootn`] by the indices, binary, ternary, and then n-ary operations,
/// the operations of each kind in the order of declaration, which is alphabetical.
///
/// [`ExprKind::Pown`]: crate::ast::ExprKind::Pown
/// [`ExprKind::Rootn`]: crate::ast::ExprKind::Rootn
fn cmp_operations(x: &Expr, y: &Expr) -> Ordering {
    let kind = |e: &Expr| match e {
        bool_constant!(_) => 0,
        unary!(_, _) => 1,
        pown!(_, _) => 2,
        rootn!(_, _) => 3,
        binary!(_, _, _) => 4,
        ternary!(_, _, _, _) => 5,
        nary!(_, _) => 6,
        _ => 7,
    };
    match (x, y) {
        (bool_constant!(a), bool_constant!(b)) => a.cmp(b),
        (unary!(f, _), unary!(g, _)) => f.cmp(g),
        (pown!(_, m), pown!(_, n)) => m.cmp(n),
        (rootn!(_, m), rootn!(_, n)) => m.cmp(n),
        (binary!(f, _, _), binary!(g, _, _)) => f.cmp(g),
        (ternary!(f, _, _, _), ternary!(g, _, _, _)) => f.cmp(g),
        (nary!(f, _), nary!(g, _)) => f.cmp(g),
        _ => kind(x).cmp(&kind(y)),
    }
}

impl VisitMut for SortTerms {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use NaryOp::*;
        traverse_expr_mut(self, e);

        if let nary!(AndN | MaxN | MinN | OrN | Plus | Times, xs) = e {
            if xs
                .windows(2)
                .any(|xs| cmp_terms(&xs[0], &xs[1]) == Ordering::Greater)
            {
                // (op … y … x …) /; x ≺ y → (op … x … y …)
                xs.sort_by(cmp_terms);
                self.modified = true;
            }
        }
    }
}

/// Selectively merges consecutive expressions.
fn transform_vec<F>(xs: &mut Vec<Expr>, f: F) -> bool
where
    F: Fn(&mut Expr, &mut Expr) -> Option<Expr>,
{
    let mut modified = false;
    *xs = xs.drain(..).fold(vec![], |mut acc, mut next| {
        if acc.is_empty() {
            acc.push(next)
        } else {
            let last = acc.last_mut().unwrap();
            if let Some(x) = f(last, &mut next) {
                *last = x;
                modified = true;
            } else {
                acc.push(next);
            }
        }
        acc
    });
    modified
}

/// If `x` represents a rational number, returns `f` applied to the [`Rational`] value;
/// otherwise, returns `false`.
fn test_rational<F>(x: &Expr, f: F) -> bool
where
    F: Fn(&Rational) -> bool,
{
    if let constant!(x) = x {
        if let Some(x) = x.rational() {
            return f(x);
        }
    }
    false
}

/// Applies the rules of [`simplify`] other than flattening, sorting, and constant folding.
#[derive(Default)]
struct Transform {
    modified: bool,
    cache: VisitCache,
}

impl VisitMut for Transform {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
        traverse_expr_mut(self, e);

        self.modified |= match &*e {
            unary!(Abs, _) => simplify_abs(e),
            unary!(Cos | Sin | Tan, _) => simplify_trig_argument(e),
            unary!(Exp, x) if x.ty == ValueType::Real && x.constant && x.exact => {
                // exp(x) → e^x, so that it matches the powers of e written so
                *e = Expr::binary(Pow, Expr::nullary(NullaryOp::E), x.clone());
                true
            }
            unary!(UndefinedFor(u), unary!(UndefinedFor(v), x)) => {
                // UndefinedFor(u)(UndefinedFor(v)(x)) → UndefinedFor(u ∪ v)(x)
                *e = Expr::unary(UndefinedFor(*u | *v), x.clone());
                true
            }
            unary!(Ln, x) if is_structurally_nonpositive(x) => {
                // ln(x) /; ¬(x > 0) → ¿
                *e = Expr::undefined();
                true
            }
            binary!(Atan2, _, _) => simplify_atan2(e),
            binary!(Intersect, x, y) if x == y => {
                // intersect(x, x) → x
                *e = x.clone();
                true
            }
            binary!(Log, b, x)
                if b.ty == ValueType::Real
                    && x.ty == ValueType::Real
                    && (is_structurally_nonpositive(b) || is_structurally_nonpositive(x)) =>
            {
                // log_b(x) /; b, x ∈ ℝ ∧ (¬(b > 0) ∨ ¬(x > 0)) → ¿
                *e = Expr::undefined();
                true
            }
            binary!(Pow, x, constant!(a))
                if a.rational().is_some_and(|a| *a < 0 && !a.is_integer())
                    && is_structurally_nonpositive(x) =>
            {
                // x^a /; a < 0 ∧ a ∉ ℤ ∧ ¬(x > 0) → ¿
                *e = Expr::undefined();
                true
            }
            binary!(PowRational, x, constant!(a))
                if a.rational().is_some_and(|a| *a < 0 && a.denom().is_even())
                    && is_structurally_nonpositive(x) =>
            {
                // x^^(p/q) /; p < 0 ∧ q ∈ 2ℤ ∧ ¬(x > 0) → ¿
                *e = Expr::undefined();
                true
            }
            binary!(Pow | PowRational, x, constant!(a)) if a.to_f64() == Some(1.0) => {
                // x^1 → x
                *e = x.clone();
                true
            }
            binary!(Pow, _, _) => simplify_integer_power(e),
            binary!(ReRecip, _, _) => simplify_re_recip(e),
            ternary!(IfThenElse, _, _, _) => simplify_conditional(e),
            nary!(AndN | MaxN | MinN | OrN, _) => simplify_and_or(e),
            nary!(Plus, _) => simplify_sum(e),
            nary!(Times, _) => simplify_product(e),
            _ => false,
        };
    }
}

fn simplify_abs(e: &mut Expr) -> bool {
    use {NaryOp::*, UnaryOp::*};
    let unary!(Abs, x) = &*e else { unreachable!() };
    match x {
        _ if is_structurally_nonnegative(x) => {
            // |x| /; ¬(x < 0) → x
            *e = x.clone();
            true
        }
        nary!(Times, xs)
            if xs
                .iter()
                .any(|x| x.constant || is_structurally_nonnegative(x)) =>
        {
            // |c… x… y…| → |c|… x… |y…|,
            // where c… are constant and ¬(x < 0) for each of x…
            let mut factors = vec![];
            let mut others = vec![];
            for x in xs.clone() {
                if is_structurally_nonnegative(&x) {
                    factors.push(x);
                } else if x.constant {
                    factors.push(Expr::unary(Abs, x));
                } else {
                    others.push(x);
                }
            }
            if !others.is_empty() {
                factors.push(Expr::unary(Abs, Expr::product(others)));
            }
            *e = Expr::product(factors);
            true
        }
        _ => false,
    }
}

/// Reduces the constant term of the argument of `e`, which is cos, sin, or tan,
/// if it is a rational multiple of π. Returns `true` if `e` is modified.
fn simplify_trig_argument(e: &mut Expr) -> bool {
    use {NaryOp::*, UnaryOp::*};
    let unary!(op @ (Cos | Sin | Tan), x) = e else {
        unreachable!()
    };
    match x {
        nary!(Plus, xs) => {
            if let [constant!(a), ..] = &mut xs[..] {
                if a.rational_pi().is_some() {
                    // a + x… → (a mod p) + x…, where p is the period of `op`.
                    let a_reduced = match op {
                        Cos | Sin => a.clone().modulo(Real::tau()),
                        Tan => a.clone().modulo(Real::pi()),
                        _ => unreachable!(),
                    };
                    if a_reduced != *a {
                        *e = Expr::unary(
                            *op,
                            Expr::sum(
                                iter::once(Expr::constant(a_reduced))
                                    .chain(xs.drain(1..))
                                    .collect(),
                            ),
                        );
                        return true;
                    }
                }
            }
            false
        }
        nary!(Times, xs) => {
            if let [constant!(a), nary!(Plus, ys)] = &mut xs[..] {
                if let [constant!(b), ..] = &mut ys[..] {
                    // a (b + …) → a b + a (…) /; a b ∈ π ℚ
                    let c = a.clone() * b.clone();
                    if c.rational_pi().is_some() {
                        *e = Expr::unary(
                            *op,
                            Expr::sum(vec![
                                Expr::constant(c),
                                Expr::product(vec![
                                    Expr::constant(take(a)),
                                    Expr::sum(ys.drain(1..).collect()),
                                ]),
                            ]),
                        );
                        return true;
                    }
                }
            }
            false
        }
        _ => false,
    }
}

/// Transforms `e`, which is atan2(y, x), into a conditional
/// if y and x are proportional and have variables. Returns `true` if `e` is modified.
fn simplify_atan2(e: &mut Expr) -> bool {
    use {BinaryOp::*, TernaryOp::*, UnaryOp::*};
    let binary!(Atan2, y, x) = e else {
        unreachable!()
    };
    let (b, u) = split_coefficient(y.clone());
    let (a, v) = split_coefficient(x.clone());
    // See `simplify_sum` for why u must be exact.
    if u != v || u.constant || !u.exact {
        return false;
    }
    // atan2(b u, a u) → if(u > 0, atan2(b, a), if(u < 0, atan2(-b, -a), ¿))
    // The former is enclosed by a range of angles where u varies,
    // whereas the latter is a constant for each sign of u.
    *e = Expr::ternary(
        IfThenElse,
        Expr::unary(BooleLtZero, Expr::negative(u.clone())),
        Expr::binary(Atan2, b.clone(), a.clone()),
        Expr::ternary(
            IfThenElse,
            Expr::unary(BooleLtZero, u),
            Expr::binary(Atan2, Expr::negative(b), Expr::negative(a)),
            Expr::undefined(),
        ),
    );
    true
}

/// Transforms `e`, which is a power, if the exponent is an integer.
/// Returns `true` if `e` is modified.
fn simplify_integer_power(e: &mut Expr) -> bool {
    use {BinaryOp::*, NaryOp::*};
    let (x, Some(n), UndefinedDomain::NONE) = rational_power(e) else {
        return false;
    };
    if !n.is_integer() {
        return false;
    }
    let n = n.clone();
    match x {
        binary!(Pow, _, _) => {
            // See `FlattenAtomicPowers` for the case where y^a is regarded as a base.
            if is_atomic_fractional_power(x) {
                return false;
            }
            let (y, Some(a), u) = rational_power_raw(x) else {
                return false;
            };
            if !a.is_integer() && y.ty != ValueType::Real {
                return false;
            }
            // (y^a)^n → y^(a n) /; a ∈ ℚ ∧ n ∈ ℤ ∧ (a ∈ ℤ ∨ y ∈ ℝ),
            // where y^(a n) is made undefined wherever (y^a)^n is,
            // i.e., for y < 0 if a ∉ ℤ, and at y = 0 if a ≤ 0 or n ≤ 0,
            // e.g., (y^-1)^-1 → UndefinedFor(At0)(y) and (y^(1/2))^2 → UndefinedFor(Below0)(y);
            // see `make_power`.
            let undef = u | UndefinedDomain::of_power(a) | UndefinedDomain::of_power(&n);
            let Some(z) = make_power(y, a.clone() * n, undef) else {
                return false;
            };
            *e = z;
            true
        }
        nary!(Times, xs) if xs.iter().all(|x| x.constant) => {
            // (x y …)^n → x^n y^n … /; n ∈ ℤ, if x y … is constant
            // and x^n, y^n, … are certainly within the normal range of f64.
            // Otherwise, a factor can overflow or underflow even if the product does not,
            // e.g., (2 e^-1)^-1000 → 2^-1000 (e^-1)^-1000, where (e^-1)^-1000 overflows.
            // The powers of the same base can then be collected, e.g., (2 e)^-1 2 e → 1.
            let n = Expr::constant(n.into());
            let ys = xs
                .iter()
                .map(|x| Expr::binary(Pow, x.clone(), n.clone()))
                .collect::<Vec<_>>();
            if !ys.iter().all(is_certainly_normal) {
                return false;
            }
            *e = Expr::product(ys);
            true
        }
        _ => false,
    }
}

/// Transforms `e`, which is ReRecip(x, y), if x and y are proportional and have variables.
/// Returns `true` if `e` is modified.
fn simplify_re_recip(e: &mut Expr) -> bool {
    use BinaryOp::*;
    let binary!(ReRecip, x, y) = e else {
        unreachable!()
    };
    let (a, u) = split_coefficient(x.clone());
    let (b, v) = split_coefficient(y.clone());
    // See `simplify_sum` for why u must be exact.
    if u != v || u.constant || !u.exact {
        return false;
    }
    // ReRecip(a u, b u) → ReRecip(a, b) u^-1
    // The latter has a single occurrence of u.
    *e = Expr::product(vec![Expr::binary(ReRecip, a, b), Expr::reciprocal(u)]);
    true
}

/// Simplifies `e`, which is `if(c, t, f)`, if `c` is the constant 0 or 1, or `t` = `f`.
/// Returns `true` if `e` is modified.
fn simplify_conditional(e: &mut Expr) -> bool {
    let ternary!(TernaryOp::IfThenElse, c, t, f) = &*e else {
        unreachable!()
    };
    *e = match c {
        // if(0, t, f) → f
        constant!(a) if a.to_f64() == Some(0.0) => f.clone(),
        // if(1, t, f) → t
        constant!(a) if a.to_f64() == Some(1.0) => t.clone(),
        // if(c, t, t) → t
        _ if t == f => t.clone(),
        _ => return false,
    };
    true
}

/// Simplifies `e`, which is `(AndN …)`, `(OrN …)`, `(MaxN …)`, or `(MinN …)`:
///
/// - Drops the repeated operands that are exact, e.g., `(OrN x x)` → `(OrN x)`.
/// - Uses the absorbing and the identity elements of the operation,
///   e.g., `(AndN … false …)` → `false` and `(AndN … true …)` → `(AndN …)`,
///   but for `(MaxN …)` and `(MinN …)`, only if they are of 0s, 1s, and Boole-valued terms.
///
/// Returns `true` if `e` is modified.
fn simplify_and_or(e: &mut Expr) -> bool {
    use {NaryOp::*, UnaryOp::*};
    let nary!(op, xs) = e else { unreachable!() };
    let len = xs.len();

    // Structurally equal expressions that are not exact can have different values.
    let mut i = 1;
    while i < xs.len() {
        if xs[i].exact && xs[..i].contains(&xs[i]) {
            xs.remove(i);
        } else {
            i += 1;
        }
    }

    if matches!(op, MaxN | MinN)
        && !xs.iter().all(|x| match x {
            constant!(a) => a.to_f64().is_some_and(|a| a == 0.0 || a == 1.0),
            unary!(BooleEqZero | BooleLeZero | BooleLtZero, _) => true,
            _ => false,
        })
    {
        return xs.len() < len;
    }

    let (absorbing, identity) = match op {
        AndN => (Expr::bool_constant(false), Expr::bool_constant(true)),
        MaxN => (Expr::one(), Expr::zero()),
        MinN => (Expr::zero(), Expr::one()),
        OrN => (Expr::bool_constant(true), Expr::bool_constant(false)),
        _ => unreachable!(),
    };

    let is = |x: &Expr, y: &Expr| match (x, y) {
        (bool_constant!(a), bool_constant!(b)) => a == b,
        (constant!(a), constant!(b)) => a.to_f64().is_some() && a.to_f64() == b.to_f64(),
        _ => false,
    };

    if xs.iter().any(|x| is(x, &absorbing)) {
        *e = absorbing;
        return true;
    }

    xs.retain(|x| !is(x, &identity));
    if xs.is_empty() {
        *e = identity;
        return true;
    }

    xs.len() < len
}

/// Drops zeros, collects like terms, and distributes -1 over the negated sums in `e`,
/// which is a sum. Returns `true` if `e` is modified.
fn simplify_sum(e: &mut Expr) -> bool {
    use NaryOp::*;
    let nary!(Plus, xs) = e else { unreachable!() };
    let len = xs.len();

    // Drop zeros.
    xs.retain(|x| !matches!(x, constant!(a) if a.to_f64() == Some(0.0)));

    // a x… + b x… → (a + b) x…, where a and b are the coefficients; see `monomial`.
    // Like terms are adjacent; see `cmp_terms`.
    // Like terms are collected only if x… is exact,
    // since structurally equal expressions that are not exact can have different values.
    transform_vec(xs, |x, y| {
        if matches!(x, constant!(_)) || matches!(y, constant!(_)) {
            return None;
        }
        let (_, _, xs) = monomial(x);
        let (_, _, ys) = monomial(y);
        if !xs.clone().eq(ys) || !xs.into_iter().all(|x| x.exact) {
            return None;
        }
        let (a, u) = split_coefficient(take(x));
        let (b, _) = split_coefficient(take(y));
        Some(Expr::product(vec![Expr::sum(vec![a, b]), u]))
    });
    let mut modified = xs.len() < len;

    // -(x + y + …) → -x - y - …, as in Wolfram Language, so that the terms can be collected
    // with the other ones, unless another term is a like term of it, e.g., 2 (x + y + …).
    let negated_sum = |x: &Expr| match x {
        nary!(Times, ys) => match &ys[..] {
            [constant!(a), s @ nary!(Plus, _)] if a.to_f64() == Some(-1.0) => Some(s.clone()),
            _ => None,
        },
        _ => None,
    };
    for i in (0..xs.len()).rev() {
        let Some(s) = negated_sum(&xs[i]) else {
            continue;
        };
        let is_like_term = |x: &Expr| matches!(x, nary!(Times, _)) && monomial(x).2.eq([&s]);
        if xs
            .iter()
            .enumerate()
            .any(|(j, x)| j != i && is_like_term(x))
        {
            continue;
        }
        xs.remove(i);
        let nary!(Plus, ys) = &s else { unreachable!() };
        xs.extend(ys.iter().cloned().map(Expr::negative));
        modified = true;
    }

    modified
}

/// Drops ones, drops totally defined factors if there is a zero, collects powers,
/// and moves totally defined factors into a conditional with a zero branch
/// in `e`, which is a product. Returns `true` if `e` is modified.
fn simplify_product(e: &mut Expr) -> bool {
    let nary!(NaryOp::Times, xs) = e else {
        unreachable!()
    };
    let len = xs.len();

    // (Times … 0 … x …) → (Times … 0 …), where x is totally defined.
    // Do not drop x if it is not totally defined;
    // otherwise, the replacement will alter the domain of the expression.
    if xs.iter().any(|x| {
        matches!(x,
            constant!(a) if a.to_f64() == Some(0.0)
        )
    }) {
        xs.retain(|x| !x.totally_defined || matches!(x, constant!(a) if a.to_f64() == Some(0.0)));
    }

    // Drop ones.
    xs.retain(|x| !matches!(x, constant!(a) if a.to_f64() == Some(1.0)));

    // x^a x^b → x^(a + b) /; a, b ∈ ℚ ∧ (a, b ∈ ℤ ∨ x ∈ ℝ),
    // where x^(a + b) is made undefined wherever x^a x^b is,
    // i.e., for x < 0 if a ∉ ℤ or b ∉ ℤ, and at x = 0 if a ≤ 0 or b ≤ 0,
    // e.g., x^2 x^-1 → UndefinedFor(At0)(x) and x^(1/2) x^(1/2) → UndefinedFor(Below0)(x);
    // see `make_power`.
    // UndefinedFor(u)(x)^a is regarded as x^a that is also undefined wherever u says,
    // and a factor x that is not a rational power counts as x^1.
    // Some fractional powers are regarded as bases; see `is_atomic_fractional_power`.
    // Powers are collected only if the base is exact; see `simplify_sum`.
    // All pairs of factors are tried, since powers of the same base are not always adjacent,
    // e.g., √2 √3 (√2)^-1, where √2 is ordered by 2 and (√2)^-1 by √2.
    let mut i = 0;
    while i < xs.len() {
        let mut j = i + 1;
        while j < xs.len() {
            let (l, r) = xs.split_at_mut(j);
            match collect_powers(&l[i], &r[0]) {
                Some(z) => {
                    xs[i] = z;
                    xs.remove(j);
                }
                None => j += 1,
            }
        }
        i += 1;
    }

    // x… if(c, 0, f) → if(c, 0, x… f) and x… if(c, t, 0) → if(c, x… t, 0),
    // where x… are the totally defined factors that depend on variables,
    // so that they are evaluated only where needed.
    // Constant factors are kept outside so that like terms can be collected.
    let is_zero = |x: &Expr| matches!(x, constant!(a) if a.to_f64() == Some(0.0));
    if let Some(i) = xs.iter().position(
        |x| matches!(x, ternary!(TernaryOp::IfThenElse, _, t, f) if is_zero(t) || is_zero(f)),
    ) {
        let movable = |x: &Expr| x.totally_defined && !x.constant;
        if xs.iter().enumerate().any(|(j, x)| j != i && movable(x)) {
            let mut cond = xs.remove(i);
            let (moved, kept): (Vec<_>, Vec<_>) = xs.drain(..).partition(movable);
            let ternary!(TernaryOp::IfThenElse, c, t, f) = &mut cond else {
                unreachable!()
            };
            let product = |x: Expr| Expr::product(moved.into_iter().chain([x]).collect());
            let (t, f) = if is_zero(t) {
                (take(t), product(take(f)))
            } else {
                (product(take(t)), take(f))
            };
            *xs = kept;
            xs.push(Expr::ternary(TernaryOp::IfThenElse, take(c), t, f));
        }
    }

    xs.len() < len
}

/// Returns x^(a + b) if `x` and `y` are x^a and x^b, respectively; see [`simplify_product`].
fn collect_powers(x: &Expr, y: &Expr) -> Option<Expr> {
    let (x, a, u) = rational_power(x);
    let (y, b, v) = rational_power(y);
    if x != y || !x.exact {
        return None;
    }
    let one = || Rational::from(1);
    let a = a.cloned().unwrap_or_else(one);
    let b = b.cloned().unwrap_or_else(one);
    if !(a.is_integer() && b.is_integer()) && x.ty != ValueType::Real {
        return None;
    }
    let undef = u | v | UndefinedDomain::of_power(&a) | UndefinedDomain::of_power(&b);
    make_power(x, a + b, undef)
}

impl UndefinedDomain {
    /// Returns where x^a is undefined in addition to where x is, where x is real and a ∈ ℚ.
    fn of_power(a: &Rational) -> Self {
        Self {
            below_0: !a.is_integer(),
            at_0: *a <= 0,
        }
    }
}

/// Returns UndefinedFor(u ∪ Below0)(y) if `x` is UndefinedFor(u)(y),
/// and UndefinedFor(Below0)(x) otherwise.
fn undefined_below_0(mut x: Expr) -> Expr {
    if let unary!(UnaryOp::UndefinedFor(u), y) = &mut x {
        return Expr::unary(
            UnaryOp::UndefinedFor(*u | UndefinedDomain::BELOW_0),
            take(y),
        );
    }
    Expr::unary(UnaryOp::UndefinedFor(UndefinedDomain::BELOW_0), x)
}

/// Returns (x, u) such that `e` = UndefinedFor(u)(x), or (`e`, `UndefinedDomain::NONE`)
/// if `e` is not of this form.
fn strip_undefined_for(e: &Expr) -> (&Expr, UndefinedDomain) {
    match e {
        unary!(UnaryOp::UndefinedFor(u), x) => (x, *u),
        _ => (e, UndefinedDomain::NONE),
    }
}

/// Returns `true` if `e` is x^a, where a ∈ ℚ \ ℤ and x is constant or not real.
///
/// Such a power is regarded as a base rather than as a power of x, but for real constant x,
/// its powers are reduced to integer powers of x after all, e.g., √2 √2 → (√2)^2 → 2;
/// see [`FlattenAtomicPowers`]. For constant x, c^a c^b → c^(a + b) can be evaluated
/// less tightly, e.g., e^(1/3) e^100 → e^(301/3), and break like terms, e.g., 2 √2 → 2^(3/2),
/// which is not a like term of √2. For complex x, the domain of x^a is not described
/// by [`UndefinedDomain::of_power`].
fn is_atomic_fractional_power(e: &Expr) -> bool {
    matches!(e, binary!(BinaryOp::Pow, x, constant!(a))
        if (x.constant || x.ty != ValueType::Real) && a.rational().is_some_and(|a| !a.is_integer()))
}

/// Returns (x, a, u) such that `e` = UndefinedFor(u)(x)^a, where a ∈ ℚ,
/// and `None` in place of a if a = 1 is implicit, regarding x as UndefinedFor(NONE)(x),
/// e.g., (`e`, `None`, `UndefinedDomain::NONE`) if `e` is neither a power nor UndefinedFor.
/// Some fractional powers are regarded as bases; see [`is_atomic_fractional_power`].
fn rational_power(e: &Expr) -> (&Expr, Option<&Rational>, UndefinedDomain) {
    if is_atomic_fractional_power(e) {
        return (e, None, UndefinedDomain::NONE);
    }
    rational_power_raw(e)
}

/// The same as [`rational_power`], but no power is regarded as a base.
fn rational_power_raw(e: &Expr) -> (&Expr, Option<&Rational>, UndefinedDomain) {
    use BinaryOp::*;
    match e {
        binary!(Pow, x, constant!(a)) if a.rational().is_some() => {
            let (x, u) = strip_undefined_for(x);
            (x, a.rational(), u)
        }
        _ => {
            let (x, u) = strip_undefined_for(e);
            (x, None, u)
        }
    }
}

/// Returns x^a, where a ∈ ℚ, which is made undefined wherever `required` says,
/// in addition to where x^a is, i.e., UndefinedFor(u)(x)^a, where u includes:
///
/// - x = 0 if `required.at_0` is `true`, a > 0, and x can be zero.
/// - x < 0 if `required.below_0` is `true`, x can be negative,
///   and either a ∈ ℤ or u includes x = 0.
///
/// x must be real unless a ∈ ℤ and `required.below_0` is `false`.
/// x^0 is simplified to 1 if x is constant and certainly nonzero,
/// and certainly nonnegative if `required.below_0` is `true`.
///
/// Returns `None` unless the denominator of a fits in `u32`
/// and the numerator is exactly representable in f64, since [`PostTransform`] evaluates
/// x^(p/q) with integer powers of x^(1/q) and of x, such as (x^(1/q))^p,
/// which are evaluated with the enclosures of their exponents, which otherwise lose the parity.
fn make_power(x: &Expr, a: Rational, required: UndefinedDomain) -> Option<Expr> {
    use {BinaryOp::*, UnaryOp::*};
    if a.denom().to_u32().is_none() || Real::from(Rational::from(a.numer())).to_f64().is_none() {
        return None;
    }
    let inherent = UndefinedDomain::of_power(&a);
    let at_0 = required.at_0 && !inherent.at_0 && !x.is_certainly_nonzero();
    // With x = 0, x < 0 is included even if x^a is undefined there,
    // so that x^a is enclosed by ∅ rather than {0} for x ∈ [-δ, 0].
    let below_0 =
        required.below_0 && (!inherent.below_0 || at_0) && !is_structurally_nonnegative(x);
    if a == 0 && !below_0 && x.is_certainly_nonzero() {
        return Some(Expr::one());
    }
    let mut x = x.clone();
    if below_0 || at_0 {
        x = Expr::unary(UndefinedFor(UndefinedDomain { below_0, at_0 }), x);
    }
    Some(if a == 1 {
        x
    } else {
        Expr::binary(Pow, x, Expr::constant(a.into()))
    })
}

/// Performs constant folding; see [`simplify`] for which subexpressions are folded.
#[derive(Default)]
struct FoldConstant {
    modified: bool,
    /// The constant subexpressions that have been found to be kept symbolic.
    kept: HashSet<Expr>,
    cache: VisitCache,
}

impl VisitMut for FoldConstant {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use NaryOp::*;
        traverse_expr_mut(self, e);

        if let nary!(op @ (MaxN | MinN | Plus | Times), xs) = e {
            if let [_, constant!(_), ..] = &mut xs[..] {
                let f = match op {
                    MaxN => Real::max,
                    MinN => Real::min,
                    Plus => Real::add,
                    Times => Real::mul,
                    _ => unreachable!(),
                };
                self.modified |= transform_vec(xs, |x, y| {
                    let (constant!(a), constant!(b)) = (&*x, &*y) else {
                        return None;
                    };
                    let c = f(a.clone(), b.clone());
                    (c.is_exact() || !a.is_exact() || !b.is_exact()).then(|| Expr::constant(c))
                });
            }
        }

        if is_undefined_by_operand(e) {
            *e = Expr::undefined();
            self.modified = true;
            return;
        }
        if !e.constant || matches!(e, bool_constant!(_) | constant!(_) | nullary!(_)) {
            return;
        }
        // Update the hash, which is stale if the operands have been folded or combined,
        // before looking up `kept`.
        e.update_metadata();
        if self.kept.contains(e) {
            return;
        }
        match Self::fold(e) {
            Some(x) => {
                *e = x;
                self.modified = true;
            }
            None => {
                self.kept.insert(e.clone());
            }
        }
    }
}

impl FoldConstant {
    /// Returns `e` folded into a constant, or `None` if it is kept as it is.
    fn fold(e: &Expr) -> Option<Expr> {
        use {BinaryOp::*, NullaryOp::*, UnaryOp::*};
        match e {
            // ln(e) → 1
            unary!(Ln, nullary!(E)) => Some(Expr::one()),
            unary!(Not, bool_constant!(a)) => Some(Expr::bool_constant(!a)),
            binary!(op @ (Eq | Le | Lt), x, constant!(b)) if b.to_f64() == Some(0.0) => {
                let a = x.eval()?;
                let certainly_true = match op {
                    Eq => a.to_f64() == Some(0.0),
                    Le => {
                        a.interval().decoration() >= Decoration::Def
                            && a.interval().iter().all(|a| a.x.sup() <= 0.0)
                    }
                    Lt => {
                        a.interval().decoration() >= Decoration::Def
                            && a.interval().iter().all(|a| a.x.sup() < 0.0)
                    }
                    _ => unreachable!(),
                };
                let certainly_false = match op {
                    Eq => !a.interval().iter().any(|a| a.x.contains(0.0)),
                    Le => !a.interval().iter().any(|a| a.x.inf() <= 0.0),
                    Lt => !a.interval().iter().any(|a| a.x.inf() < 0.0),
                    _ => unreachable!(),
                };
                assert!(!(certainly_true && certainly_false));
                (certainly_true || certainly_false).then(|| Expr::bool_constant(certainly_true))
            }
            _ => {
                let x = e.eval()?.clone();
                // Only fold constants which evaluate to the empty or a single interval
                // since the branch cut tracking is not possible with the AST.
                (x.interval().len() <= 1
                    && (x.is_exact()
                        || e.children()
                            .any(|x| matches!(x, constant!(a) if !a.is_exact()))))
                .then(|| Expr::constant(x))
            }
        }
    }
}

/// Evaluates the subexpressions without variables that [`simplify`] keeps symbolic,
/// such as 1 + π, √2, and e, into constants, unless their values consist of multiple intervals.
/// Also combines the constant operands of each sum, product, maximum, or minimum into one,
/// which is placed first, since [`simplify`] does not combine exact constants, such as 1 and π,
/// into one that is not exact.
///
/// [`simplify`] keeps the subexpressions symbolic, so that they remain exact and like terms
/// that contain them can be collected, since structurally equal expressions that are not exact
/// can have different values; see [`Real::is_exact`].
#[derive(Default)]
pub struct FoldSymbolicConstants {
    cache: VisitCache,
}

impl VisitMut for FoldSymbolicConstants {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use NaryOp::*;
        match e {
            bool_constant!(_) | constant!(_) => (),
            // Evaluate the largest subexpression without variables as a whole. If e were
            // evaluated first, e^x would be evaluated as a power of an interval, not as exp(x).
            _ if e.constant
                && let Some(a) = e.eval().cloned()
                && a.interval().len() <= 1 =>
            {
                *e = Expr::constant(a);
            }
            _ => {
                if let binary!(BinaryOp::Pow, nullary!(NullaryOp::E), x) = e {
                    // e^x → exp(x), so that e is not evaluated by itself; see above.
                    *e = Expr::unary(UnaryOp::Exp, take(x));
                }
                traverse_expr_mut(self, e);
                if let nary!(op @ (MaxN | MinN | Plus | Times), xs) = e {
                    let (cs, others): (Vec<_>, Vec<_>) = take(xs)
                        .into_iter()
                        .partition(|x| matches!(x, constant!(_)));
                    *xs = match &cs[..] {
                        [] | [_] => cs,
                        _ => vec![Expr::constant(Expr::nary(*op, cs).eval().unwrap().clone())],
                    };
                    xs.extend(others);
                }
            }
        }
    }
}

/// Transforms `a n + b` into `a (n + b / a)`, where `n` is an integer parameter
/// and `a` and `b` are rational numbers such that b / a ∈ ℤ.
/// While `a n` is not evaluated exactly unless `a` is a dyadic rational,
/// the result is exactly zero at n = -b / a, which can be a pole or a branch point.
///
/// Precondition: [`simplify`] has been applied to the expression.
#[derive(Default)]
pub struct FactorIntegerParams {
    cache: VisitCache,
}

impl VisitMut for FactorIntegerParams {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use NaryOp::*;
        traverse_expr_mut(self, e);

        let nary!(Plus, xs) = e else {
            return;
        };
        // Constants come first in a simplified sum.
        let [constant!(b), ys @ ..] = &mut xs[..] else {
            return;
        };
        let Some(b) = b.rational() else {
            return;
        };
        let Some((y, c)) = ys.iter_mut().find_map(|y| {
            let c = match &*y {
                nary!(Times, zs) => match &zs[..] {
                    [constant!(a), n @ var!(_)] if n.vars.var_type() == VarType::Integer => {
                        let a = a.rational().filter(|a| **a != 0)?;
                        Rational::from(b / a)
                    }
                    _ => return None,
                },
                _ => return None,
            };
            (*c.denom() == 1).then_some((y, c))
        }) else {
            return;
        };

        let nary!(Times, zs) = y else { unreachable!() };
        let [a, n] = &mut zs[..] else { unreachable!() };
        *y = Expr::product(vec![
            take(a),
            Expr::sum(vec![Expr::constant(c.into()), take(n)]),
        ]);
        xs.remove(0);
        if let [x] = &mut xs[..] {
            *e = take(x);
        }
    }
}

/// Transforms `a_0 x^k_0 + a_1 x^k_1 + … + a_n x^k_n`, where `a_i` have no variables,
/// 0 < k_0 < k_1 < … < k_n are integers, and x is exact, into its Horner form
/// `x^k_0 (a_0 + x^(k_1 - k_0) (a_1 + … + x^(k_n - k_(n-1)) a_n))`.
/// More generally, a_0 x^r_0 + … + a_n x^r_n, where r_i ∈ ℚ are nonzero and have the same sign,
/// is regarded as a polynomial in w = x^(1/q) or x^(-1/q), where q is the least common
/// denominator of r_i, so that polynomials in x^-1 or √x are transformed as well.
/// If q > 1, the sum is undefined for x < 0, as is w. UndefinedFor(u)(x)^r is regarded as
/// x^r that is also undefined wherever u says, and w is made undefined wherever any term is;
/// see [`make_power`].
/// The Horner form can be wider than the original when x is bounded; for example, for x ∈ [-1, 1],
/// x^2 + x is enclosed in [-1, 2], whereas x (1 + x) is enclosed in [-2, 2].
///
/// Precondition: [`simplify`] has been applied to the expression.
#[derive(Default)]
pub struct HornerForm {
    cache: VisitCache,
}

impl VisitMut for HornerForm {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*};
        traverse_expr_mut(self, e);

        // Returns `(x, r, u, a)` if `term` is of the form `a UndefinedFor(u)(x)^r`,
        // where `a` has no variables and r ∈ ℚ is nonzero.
        fn power_monomial(term: &Expr) -> Option<(&Expr, Rational, UndefinedDomain, Expr)> {
            if term.constant {
                return None;
            }
            let (a, x) = match term {
                nary!(Times, ys) => {
                    let (cs, xs): (Vec<_>, Vec<_>) = ys.iter().partition(|y| y.constant);
                    match xs[..] {
                        [x] => (Expr::product(cs.into_iter().cloned().collect()), x),
                        _ => (Expr::one(), term),
                    }
                }
                _ => (Expr::one(), term),
            };
            let (x, r) = match x {
                binary!(Pow, x, constant!(r)) if r.rational().is_some_and(|r| *r != 0) => {
                    (x, r.rational()?.clone())
                }
                _ => (x, Rational::from(1)),
            };
            let (x, u) = strip_undefined_for(x);
            Some((x, r, u, a))
        }

        // Returns the Horner form of the sum of the terms with indices `is`, which are monomials
        // in `x` with exponents of the same sign as `sign`, and the indices of the terms
        // it includes, if they have at least two distinct degrees.
        // The terms whose degrees do not fit in `u32` are excluded, and so are the terms
        // with non-integer exponents if their common denominator does not fit in `u32`.
        fn horner(xs: &[Expr], x: &Expr, sign: i32, is: &[usize]) -> Option<(Expr, Vec<usize>)> {
            let mut ts = is
                .iter()
                .map(|&i| {
                    let (_, r, u, a) = power_monomial(&xs[i]).unwrap();
                    (i, r, u, a)
                })
                .collect::<Vec<_>>();
            let common_denom = |ts: &[(usize, Rational, UndefinedDomain, Expr)]| {
                ts.iter()
                    .fold(Integer::from(1), |q, (_, r, _, _)| q.lcm(r.denom()))
                    .to_u32()
            };
            let degree = |r: &Rational, q: u32| {
                let k = Rational::from(r * q);
                if k.is_integer() {
                    k.numer().as_abs().to_u32()
                } else {
                    None
                }
            };
            let q = common_denom(&ts).unwrap_or(1);
            ts.retain(|(_, r, _, _)| degree(r, q).is_some());
            // The common denominator of the remaining terms divides `q`.
            let q = common_denom(&ts).unwrap();
            let u = ts.iter().fold(UndefinedDomain::NONE, |u, (_, r, v, _)| {
                u | *v | UndefinedDomain::of_power(r)
            });
            let is = ts.iter().map(|(i, _, _, _)| *i).collect::<Vec<_>>();
            // Terms of the same degree, such as x^2 and UndefinedFor(At0)(x)^2, are combined.
            let mut cs = BTreeMap::<u32, Vec<Expr>>::new();
            for (_, r, _, a) in ts {
                cs.entry(degree(&r, q).unwrap()).or_default().push(a);
            }
            if cs.len() < 2 {
                return None;
            }
            let ts = cs.into_iter().map(|(k, cs)| (k, Expr::sum(cs))).collect();
            let w = make_power(x, Rational::from((sign, q)), u)?;
            Some((horner_form(&w, ts), is))
        }

        let nary!(Plus, xs) = e else {
            return;
        };
        let mut groups: Vec<((&Expr, i32), Vec<usize>)> = vec![];
        for (i, term) in xs.iter().enumerate() {
            match power_monomial(term) {
                // See `simplify_sum` for why x must be exact.
                Some((x, r, _, _)) if x.exact => {
                    let key = (x, r.cmp0() as i32);
                    match groups.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, is)) => is.push(i),
                        None => groups.push((key, vec![i])),
                    }
                }
                _ => (),
            }
        }
        let horners = groups
            .into_iter()
            .filter_map(|((x, sign), is)| horner(xs, x, sign, &is))
            .collect::<Vec<_>>();
        if horners.is_empty() {
            return;
        }

        let mut keep = vec![true; xs.len()];
        for (_, is) in &horners {
            for &i in is {
                keep[i] = false;
            }
        }
        let mut keep = keep.into_iter();
        xs.retain(|_| keep.next().unwrap());
        xs.extend(horners.into_iter().map(|(h, _)| h));
        if let [x] = &mut xs[..] {
            *e = take(x);
        }
    }
}

/// Replaces arithmetic expressions with [`UnaryOp::Neg`], [`BinaryOp::Sub`], [`UnaryOp::Recip`]
/// and [`BinaryOp::Div`], whenever appropriate.
#[derive(Default)]
pub struct SubDivTransform {
    cache: VisitCache,
}

impl VisitMut for SubDivTransform {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*, UnaryOp::*};
        traverse_expr_mut(self, e);

        match e {
            nary!(Plus, xs) => {
                let (lhs, rhs) =
                    xs.drain(..)
                        .fold((vec![], vec![]), |(mut lhs, mut rhs), mut e| {
                            match e {
                                nary!(Times, ref mut xs) => match &xs[..] {
                                    [constant!(a), ..] if a.to_f64() == Some(-1.0) => {
                                        rhs.push(Expr::product(xs.drain(1..).collect()));
                                    }
                                    _ => lhs.push(e),
                                },
                                _ => {
                                    lhs.push(e);
                                }
                            }
                            (lhs, rhs)
                        });

                *e = if lhs.is_empty() {
                    Expr::unary(Neg, Expr::sum(rhs))
                } else if rhs.is_empty() {
                    Expr::sum(lhs)
                } else {
                    Expr::binary(Sub, Expr::sum(lhs), Expr::sum(rhs))
                };
            }
            nary!(Times, xs) => {
                let (num, den) = xs
                    .drain(..)
                    .fold((vec![], vec![]), |(mut num, mut den), e| {
                        match &e {
                            binary!(Pow, x, y @ constant!(a)) if test_rational(y, |x| *x < 0.0) => {
                                let factor =
                                    Expr::binary(Pow, x.clone(), Expr::constant(-a.clone()));
                                den.push(factor)
                            }
                            _ => {
                                num.push(e);
                            }
                        }
                        (num, den)
                    });

                *e = if num.is_empty() {
                    Expr::unary(Recip, Expr::product(den))
                } else if den.is_empty() {
                    Expr::product(num)
                } else {
                    Expr::binary(Div, Expr::product(num), Expr::product(den))
                };
            }
            _ => (),
        }
    }
}

/// Does the following tasks:
///
/// - Replace arithmetic expressions with more optimal ones suitable for evaluation.
///   It completely removes [`NaryOp::Plus`] and [`NaryOp::Times`].
/// - Replace [`NaryOp::AndN`], [`NaryOp::MaxN`], [`NaryOp::MinN`], and [`NaryOp::OrN`]
///   with their binary counterparts.
#[derive(Default)]
pub struct PostTransform {
    cache: VisitCache,
}

impl VisitMut for PostTransform {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*, UnaryOp::*};
        traverse_expr_mut(self, e);

        match e {
            binary!(op @ (Pow | PowRational), x, constant!(a)) => {
                let q = a
                    .rational()
                    .cloned()
                    .or_else(|| a.to_f64().and_then(Rational::from_f64));
                if let Some(q) = q {
                    if let Some(d) = q.denom().to_u32() {
                        let is_pow = *op == Pow;
                        let power = |x: Expr, n: &Integer| match n.to_i32() {
                            Some(-1) => Expr::unary(Recip, x),
                            Some(1) => x,
                            Some(2) => Expr::unary(Sqr, x),
                            Some(n) => Expr::pown(x, n),
                            _ => Expr::binary(Pow, x, Expr::constant(Rational::from(n).into())),
                        };
                        let x = take(x);
                        let root = match d {
                            1 => x.clone(),
                            2 => Expr::unary(Sqrt, x.clone()),
                            // For x < 0, x^q is undefined unless q ∈ ℤ,
                            // whereas x^^q is defined if d is odd.
                            _ if is_pow && d % 2 == 1 => {
                                Expr::rootn(undefined_below_0(x.clone()), d)
                            }
                            _ => Expr::rootn(x.clone(), d),
                        };
                        let (n, r) = q.numer().clone().div_rem(Integer::from(d));
                        // Only a leaf is split, as x is duplicated.
                        let is_leaf = strip_undefined_for(&x).0.node_count() == 1;
                        *e = if is_pow && d != 1 && n != 0 && is_leaf {
                            // x^(p/d) → x^n (x^(1/d))^r, where p = n d + r, |r| < d,
                            // and n and r have the same sign,
                            // as the error of (x^(1/d))^p grows with |p|.
                            // x^n is evaluated for x ≥ 0, to which x^(1/d) restricts x.
                            let y = Expr::binary(
                                Mul,
                                power(undefined_below_0(x), &n.abs()),
                                power(root, &r.abs()),
                            );
                            if q < 0 {
                                Expr::unary(Recip, y)
                            } else {
                                y
                            }
                        } else {
                            power(root, q.numer())
                        };
                    } else if *op == PowRational {
                        if q.denom().is_even() {
                            // x^^q = x^q.
                            *op = Pow;
                        } else if q.numer().is_even() {
                            // x^^q = |x|^q.
                            *e = Expr::binary(
                                Pow,
                                Expr::unary(Abs, take(x)),
                                Expr::constant(take(a)),
                            );
                        }
                    }
                } else if *op == PowRational && a.rational_pi().is_some_and(|q| *q != 0) {
                    // x^^a = x^a since a is irrational.
                    *op = Pow;
                }
            }
            nary!(op @ (AndN | MaxN | MinN | OrN | Plus), xs) => {
                // Assuming `e` is flattened.
                let bin_op = match op {
                    AndN => And,
                    MaxN => Max,
                    MinN => Min,
                    OrN => Or,
                    Plus => Add,
                    _ => unreachable!(),
                };
                *e = xs
                    .drain(..)
                    .reduce(|x, y| Expr::binary(bin_op, x, y))
                    .unwrap()
            }
            nary!(Times, xs) => {
                let mut it = xs.drain(..);
                // Assuming `e` is flattened.
                let first = it.next().unwrap();
                let second = it.next().unwrap();
                let init = match &first {
                    constant!(a) if a.to_f64() == Some(-1.0) => Expr::unary(Neg, second),
                    _ => Expr::binary(BinaryOp::Mul, first, second),
                };
                *e = it.fold(init, |e, x| Expr::binary(BinaryOp::Mul, e, x))
            }
            _ => (),
        }
    }
}

/// Combines [`BinaryOp::Mul`] and [`BinaryOp::Add`] or [`BinaryOp::Sub`] into [`TernaryOp::MulAdd`].
#[derive(Default)]
pub struct FuseMulAdd {
    cache: VisitCache,
}

impl VisitMut for FuseMulAdd {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, TernaryOp::*, UnaryOp::*};
        traverse_expr_mut(self, e);

        match e {
            binary!(Add, binary!(Mul, x, y), z) | binary!(Add, z, binary!(Mul, x, y)) => {
                *e = Expr::ternary(MulAdd, take(x), take(y), take(z))
            }
            binary!(Sub, z, binary!(Mul, x, y)) => {
                *e = Expr::ternary(MulAdd, Expr::unary(Neg, take(x)), take(y), take(z))
            }
            binary!(Sub, binary!(Mul, x, y), z) => {
                *e = Expr::ternary(MulAdd, take(x), take(y), Expr::unary(Neg, take(z)))
            }
            _ => (),
        }
    }
}

type SiteMap = HashMap<UnsafeExprRef, Site>;
type UnsafeExprRef = UnsafeRef<Expr>;

/// Assigns a branch cut site to each sub-expression which appears multiple times
/// and can perform branch cut.
///
/// It also collects boolean-valued expressions in the topological order.
pub struct AssignSite {
    bool_exprs: Vec<UnsafeExprRef>,
    next_site: u8,
    real_exprs: Vec<UnsafeExprRef>,
    site_map: SiteMap,
    visited: HashSet<UnsafeExprRef>,
}

impl AssignSite {
    pub fn new(e: &Expr) -> Self {
        let mut v = AssignSite {
            bool_exprs: vec![],
            next_site: 0,
            real_exprs: vec![],
            site_map: HashMap::new(),
            visited: HashSet::new(),
        };
        // The number of the occurrences of each node in `e`, which is the number of the paths
        // from the root to it, up to 2. The parents come before the children in reverse post-order.
        let nodes = e.subexprs().collect::<Vec<_>>();
        let mut occurrences = HashMap::from([(e.node_address(), 1u8)]);
        for x in nodes.iter().rev() {
            let n = occurrences[&x.node_address()];
            for y in x.children() {
                let m = occurrences.entry(y.node_address()).or_default();
                *m = (*m + n).min(2);
            }
        }
        for e in nodes {
            let e_ref = UnsafeExprRef::from(e);
            let repeated = if v.visited.contains(&e_ref) {
                true
            } else {
                match e.ty {
                    ValueType::Boolean => v.bool_exprs.push(e_ref),
                    ValueType::Real => v.real_exprs.push(e_ref),
                    _ => (),
                }
                v.visited.insert(e_ref);
                occurrences[&e.node_address()] > 1
            };
            if repeated
                && !v.site_map.contains_key(&e_ref)
                && Self::expr_can_perform_cut(e)
                && v.next_site <= Site::MAX
            {
                v.site_map.insert(e_ref, Site::new(v.next_site));
                v.next_site += 1;
            }
        }
        v
    }

    /// Returns `true` if the expression can perform branch cut on evaluation.
    fn expr_can_perform_cut(e: &Expr) -> bool {
        use {BinaryOp::*, UnaryOp::*};
        match e {
            unary!(
                BooleEqZero
                    | BooleLeZero
                    | BooleLtZero
                    | Ceil
                    | Digamma
                    | Floor
                    | Gamma
                    | Recip
                    | Tan,
                _
            )
            | binary!(
                Atan2
                    | Beta
                    | Div
                    | Gcd
                    | Lcm
                    | Log
                    | Mod
                    | ModCentered
                    | Pow
                    | PowRational
                    | RankedMax
                    | RankedMin
                    | ReRecip
                    | ReSignNonnegative,
                _,
                _
            ) => true,
            binary!(PolyGamma, constant!(n), _) => n.to_f64().is_some_and(|n| n % 2.0 == 0.0),
            binary!(PolyLog, constant!(n), _) => {
                n.to_f64().is_some_and(|n| n <= 0.0 && n % 2.0 == 0.0)
            }
            pown!(_, n) if n % 2 == -1 => true,
            _ => false,
        }
    }
}

/// Collects real-valued expressions, ordered topologically.
pub struct CollectRealExprs {
    exprs: Vec<UnsafeExprRef>,
    index_map: HashMap<UnsafeExprRef, usize>,
}

impl CollectRealExprs {
    pub fn new(e: &Expr, vars: VarSet) -> Self {
        let mut exprs = vec![];
        let mut index_map = HashMap::new();
        for e in e.subexprs() {
            if e.ty == ValueType::Real && vars.contains(e.vars) {
                let e_ref = UnsafeExprRef::from(e);
                index_map.entry(e_ref).or_insert_with(|| {
                    let index = exprs.len();
                    exprs.push(e_ref);
                    index
                });
            }
        }
        Self { exprs, index_map }
    }
}

/// Collects [`StaticTerm`]s and [`StaticForm`]s.
pub struct CollectStatic<'a> {
    pub forms: Vec<StaticForm>,
    pub terms: Vec<StaticTerm>,
    bool_exprs: Vec<UnsafeExprRef>,
    form_index: HashMap<UnsafeExprRef, FormIndex>,
    real_expr_index_map: HashMap<UnsafeExprRef, usize>,
    real_exprs: Vec<UnsafeExprRef>,
    site_map: SiteMap,
    var_index: &'a HashMap<VarSet, VarIndex>,
}

impl<'a> CollectStatic<'a> {
    pub fn new(
        assign_site: AssignSite,
        collect_real_exprs: CollectRealExprs,
        var_index: &'a HashMap<VarSet, VarIndex>,
    ) -> Self {
        let mut slf = Self {
            forms: vec![],
            terms: vec![],
            bool_exprs: assign_site.bool_exprs,
            form_index: HashMap::new(),
            real_expr_index_map: collect_real_exprs.index_map,
            real_exprs: collect_real_exprs.exprs,
            site_map: assign_site.site_map,
            var_index,
        };
        slf.collect_terms();
        slf.collect_atomic_forms();
        slf.collect_compound_forms();
        slf
    }

    fn collect_terms(&mut self) {
        use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
        for (i, e) in self.real_exprs.iter().copied().enumerate() {
            let k = match &*e {
                bool_constant!(_) => None,
                constant!(x) => Some(StaticTermKind::Constant(Box::new(x.interval().clone()))),
                nullary!(_) => Some(StaticTermKind::Constant(Box::new(
                    e.eval().unwrap().interval().clone(),
                ))),
                var!(_) => self
                    .var_index
                    .get(&e.vars)
                    .map(|&i| StaticTermKind::Var(i, e.vars.var_type())),
                unary!(op, x) => (|| {
                    Some(match op {
                        Abs => ScalarUnaryOp::Abs,
                        Acos => ScalarUnaryOp::Acos,
                        Acosh => ScalarUnaryOp::Acosh,
                        AiryAi => ScalarUnaryOp::AiryAi,
                        AiryAiPrime => ScalarUnaryOp::AiryAiPrime,
                        AiryBi => ScalarUnaryOp::AiryBi,
                        AiryBiPrime => ScalarUnaryOp::AiryBiPrime,
                        Asin => ScalarUnaryOp::Asin,
                        Asinh => ScalarUnaryOp::Asinh,
                        Atan => ScalarUnaryOp::Atan,
                        Atanh => ScalarUnaryOp::Atanh,
                        BooleEqZero => ScalarUnaryOp::BooleEqZero,
                        BooleLeZero => ScalarUnaryOp::BooleLeZero,
                        BooleLtZero => ScalarUnaryOp::BooleLtZero,
                        Ceil => ScalarUnaryOp::Ceil,
                        Chi => ScalarUnaryOp::Chi,
                        Ci => ScalarUnaryOp::Ci,
                        Cos => ScalarUnaryOp::Cos,
                        Cosh => ScalarUnaryOp::Cosh,
                        Digamma => ScalarUnaryOp::Digamma,
                        Ei => ScalarUnaryOp::Ei,
                        EllipticE => ScalarUnaryOp::EllipticE,
                        EllipticK => ScalarUnaryOp::EllipticK,
                        Erf => ScalarUnaryOp::Erf,
                        Erfc => ScalarUnaryOp::Erfc,
                        Erfi => ScalarUnaryOp::Erfi,
                        Exp => ScalarUnaryOp::Exp,
                        Floor => ScalarUnaryOp::Floor,
                        FresnelC => ScalarUnaryOp::FresnelC,
                        FresnelS => ScalarUnaryOp::FresnelS,
                        Gamma => ScalarUnaryOp::Gamma,
                        InverseErf => ScalarUnaryOp::InverseErf,
                        InverseErfc => ScalarUnaryOp::InverseErfc,
                        Li => ScalarUnaryOp::Li,
                        Ln => ScalarUnaryOp::Ln,
                        LnGamma => ScalarUnaryOp::LnGamma,
                        Neg => ScalarUnaryOp::Neg,
                        Recip => ScalarUnaryOp::Recip,
                        Shi => ScalarUnaryOp::Shi,
                        Si => ScalarUnaryOp::Si,
                        Sin => ScalarUnaryOp::Sin,
                        Sinc => ScalarUnaryOp::Sinc,
                        Sinh => ScalarUnaryOp::Sinh,
                        Sqr => ScalarUnaryOp::Sqr,
                        Sqrt => ScalarUnaryOp::Sqrt,
                        Tan => ScalarUnaryOp::Tan,
                        Tanh => ScalarUnaryOp::Tanh,
                        UndefinedFor(u) => ScalarUnaryOp::UndefinedFor(*u),
                        Zeta => ScalarUnaryOp::Zeta,
                        Arg | Boole | Conj | Im | Re | Not | Sign => return None,
                    })
                })()
                .map(|op| StaticTermKind::Unary(op, self.store_index(x))),
                binary!(op @ (RankedMax | RankedMin), nary!(List, xs), n) => {
                    let op = match op {
                        RankedMax => RankedMinMaxOp::RankedMax,
                        RankedMin => RankedMinMaxOp::RankedMin,
                        _ => unreachable!(),
                    };
                    Some(StaticTermKind::RankedMinMax(
                        op,
                        xs.iter().map(|x| self.store_index(x)).collect(),
                        self.store_index(n),
                    ))
                }
                binary!(op, x, y) => (|| {
                    Some(match op {
                        Add => ScalarBinaryOp::Add,
                        Atan2 => ScalarBinaryOp::Atan2,
                        BesselI => ScalarBinaryOp::BesselI,
                        BesselJ => ScalarBinaryOp::BesselJ,
                        BesselK => ScalarBinaryOp::BesselK,
                        BesselY => ScalarBinaryOp::BesselY,
                        Beta => ScalarBinaryOp::Beta,
                        Div => ScalarBinaryOp::Div,
                        EllipticEInc => ScalarBinaryOp::EllipticEInc,
                        EllipticF => ScalarBinaryOp::EllipticF,
                        EllipticPi => ScalarBinaryOp::EllipticPi,
                        ExpIntegralE => ScalarBinaryOp::ExpIntegralE,
                        GammaInc => ScalarBinaryOp::GammaInc,
                        GammaIncLower => ScalarBinaryOp::GammaIncLower,
                        GammaIncLowerRegularized => ScalarBinaryOp::GammaIncLowerRegularized,
                        GammaIncRegularized => ScalarBinaryOp::GammaIncRegularized,
                        Gcd => ScalarBinaryOp::Gcd,
                        Hypot => ScalarBinaryOp::Hypot,
                        ImSinc => ScalarBinaryOp::ImSinc,
                        ImUndefAt0 => ScalarBinaryOp::ImUndefAt0,
                        ImZeta => ScalarBinaryOp::ImZeta,
                        Intersect => ScalarBinaryOp::Intersect,
                        InverseGammaIncLowerRegularized => {
                            ScalarBinaryOp::InverseGammaIncLowerRegularized
                        }
                        InverseGammaIncRegularized => ScalarBinaryOp::InverseGammaIncRegularized,
                        LambertW => ScalarBinaryOp::LambertW,
                        Lcm => ScalarBinaryOp::Lcm,
                        Log => ScalarBinaryOp::Log,
                        Max => ScalarBinaryOp::Max,
                        Min => ScalarBinaryOp::Min,
                        Mod => ScalarBinaryOp::Mod,
                        ModCentered => ScalarBinaryOp::ModCentered,
                        Mul => ScalarBinaryOp::Mul,
                        PolyGamma => ScalarBinaryOp::PolyGamma,
                        PolyLog => ScalarBinaryOp::PolyLog,
                        Pow => ScalarBinaryOp::Pow,
                        PowRational => ScalarBinaryOp::PowRational,
                        ReLn => ScalarBinaryOp::ReLn,
                        ReRecip => ScalarBinaryOp::ReRecip,
                        ReSignNonnegative => ScalarBinaryOp::ReSignNonnegative,
                        ReSinc => ScalarBinaryOp::ReSinc,
                        ReUndefAt0 => ScalarBinaryOp::ReUndefAt0,
                        ReZeta => ScalarBinaryOp::ReZeta,
                        Sub => ScalarBinaryOp::Sub,
                        And | Complex | Eq | ExplicitRel(_) | Ge | Gt | Le | Lt | Or
                        | RankedMax | RankedMin => return None,
                    })
                })()
                .map(|op| StaticTermKind::Binary(op, self.store_index(x), self.store_index(y))),
                ternary!(op, x, y, z) => Some(match op {
                    BetaInc => ScalarTernaryOp::BetaInc,
                    BetaIncRegularized => ScalarTernaryOp::BetaIncRegularized,
                    EllipticPiInc => ScalarTernaryOp::EllipticPiInc,
                    IfThenElse => ScalarTernaryOp::IfThenElse,
                    InverseBetaIncRegularized => ScalarTernaryOp::InverseBetaIncRegularized,
                    MulAdd => ScalarTernaryOp::MulAdd,
                })
                .map(|op| {
                    StaticTermKind::Ternary(
                        op,
                        self.store_index(x),
                        self.store_index(y),
                        self.store_index(z),
                    )
                }),
                nary!(AndN | List | MaxN | MinN | OrN | Plus | Times, _) => None,
                pown!(x, n) => Some(StaticTermKind::Pown(self.store_index(x), *n)),
                rootn!(x, n) => Some(StaticTermKind::Rootn(self.store_index(x), *n)),
                error!() => panic!(),
                uninit!() => panic!(),
            };
            if let Some(k) = k {
                self.terms.push(StaticTerm {
                    kind: k,
                    site: self.site_map.get(&UnsafeExprRef::from(&e)).copied(),
                    store_index: StoreIndex::new(i),
                    vars: e.vars,
                })
            }
        }
    }

    fn collect_atomic_forms(&mut self) {
        use BinaryOp::*;
        for e in self.bool_exprs.iter().copied() {
            let k = match &*e {
                binary!(op @ (Eq | Le | Lt), x, _) => {
                    let op = match op {
                        Eq => RelOp::EqZero,
                        Le => RelOp::LeZero,
                        Lt => RelOp::LtZero,
                        _ => unreachable!(),
                    };
                    Some(StaticFormKind::Atomic(op, self.store_index(x)))
                }
                _ => None,
            };
            if let Some(k) = k {
                self.form_index
                    .insert(UnsafeExprRef::from(&e), self.forms.len() as FormIndex);
                self.forms.push(StaticForm { kind: k })
            }
        }
    }

    fn collect_compound_forms(&mut self) {
        use {BinaryOp::*, UnaryOp::*};
        for e in self.bool_exprs.iter().copied() {
            let k = match &*e {
                bool_constant!(a) => Some(StaticFormKind::Constant(*a)),
                binary!(ExplicitRel(_), _, _) => Some(StaticFormKind::Constant(true)),
                unary!(Not, x) => Some(StaticFormKind::Not(self.form_index(x))),
                binary!(And, x, y) => {
                    Some(StaticFormKind::And(self.form_index(x), self.form_index(y)))
                }
                binary!(Or, x, y) => {
                    Some(StaticFormKind::Or(self.form_index(x), self.form_index(y)))
                }
                _ => None,
            };
            if let Some(k) = k {
                self.form_index
                    .insert(UnsafeExprRef::from(&e), self.forms.len() as FormIndex);
                self.forms.push(StaticForm { kind: k })
            }
        }
    }

    fn form_index(&self, e: &Expr) -> FormIndex {
        self.form_index[&UnsafeExprRef::from(e)]
    }

    fn store_index(&self, e: &Expr) -> StoreIndex {
        let e_ref = UnsafeExprRef::from(e);
        let index = self.real_expr_index_map[&e_ref];
        StoreIndex::new(index)
    }
}

/// Expands complex-valued expressions into their real and imaginary parts
/// after applying the following transformations in order:
///
/// 1. [`NormalizePowers`] folds the constant exponents of powers and rewrites the reciprocals of powers.
/// 2. [`RewriteFractions`] makes fractions tight where both the numerators and the denominators are large.
/// 3. [`RewriteRationalFunctions`] makes rational functions of parameters tight for large values.
///
/// The magnitudes of complex-valued expressions, including those of the results of 2 and 3,
/// are transformed during the expansion; see [`ExpandComplexFunctions::abs`].
///
/// Precondition: [`PreTransform`] has been applied to the expression.
pub fn expand_complex_functions(e: &mut Expr) {
    NormalizePowers::default().visit_expr_mut(e);
    let mut v = ExpandComplexFunctions::default();
    RewriteFractions::new(&mut v).visit_expr_mut(e);
    RewriteRationalFunctions::new(&mut v).visit_expr_mut(e);
    v.visit_expr_mut(e);
}

pub fn find_unknown_type_expr(e: &Expr) -> Option<&Expr> {
    e.subexprs().find(|e| e.ty == ValueType::Unknown)
}

/// Finds an expression that requires Arb.
#[cfg(not(feature = "arb"))]
pub fn find_arb_only_expr(e: &Expr) -> Option<&Expr> {
    use {BinaryOp::*, TernaryOp::*, UnaryOp::*};
    e.subexprs().find(|e| {
        matches!(
            e,
            unary!(
                AiryAi
                    | AiryAiPrime
                    | AiryBi
                    | AiryBiPrime
                    | Chi
                    | Ci
                    | Ei
                    | EllipticE
                    | EllipticK
                    | Erfi
                    | FresnelC
                    | FresnelS
                    | InverseErf
                    | InverseErfc
                    | Li
                    | LnGamma
                    | Shi
                    | Si
                    | Zeta,
                _
            ) | binary!(
                BesselI
                    | BesselJ
                    | BesselK
                    | BesselY
                    | Beta
                    | EllipticEInc
                    | EllipticF
                    | EllipticPi
                    | ExpIntegralE
                    | GammaInc
                    | GammaIncLower
                    | GammaIncLowerRegularized
                    | GammaIncRegularized
                    | ImSinc
                    | ImZeta
                    | InverseGammaIncLowerRegularized
                    | InverseGammaIncRegularized
                    | LambertW
                    | PolyGamma
                    | PolyLog
                    | ReSinc
                    | ReZeta,
                _,
                _
            ) | ternary!(
                BetaInc | BetaIncRegularized | EllipticPiInc | InverseBetaIncRegularized,
                _,
                _,
                _
            )
        )
    })
}

/// Finds an argument that must be a constant of a specific kind but is not,
/// and returns it along with the error message.
///
/// Precondition: [`find_unknown_type_expr`] has found no expression in the expression.
pub fn find_invalid_argument(e: &Expr) -> Option<(&Expr, &'static str)> {
    use {BinaryOp::*, TernaryOp::*};
    let eval = |x: &Expr| {
        let mut x = x.clone();
        PreTransform::default().visit_expr_mut(&mut x);
        simplify(&mut x);
        x.eval().cloned()
    };
    let value = |x: &Expr| eval(x).and_then(|x| x.to_f64());
    let is_real_constant = |x: &Expr| {
        eval(x).is_some_and(|x| {
            let x = x.interval();
            x.len() == 1
                && x.decoration() >= Decoration::Def
                && x.iter().all(|x| x.x.is_common_interval())
        })
    };
    e.subexprs().find_map(|e| match e {
        binary!(BesselI | BesselJ | BesselK | BesselY, n, _) => match value(n) {
            Some(n) if n % 0.5 == 0.0 => None,
            _ => Some((
                n,
                "the order must evaluate exactly to an integer or a half-integer",
            )),
        },
        binary!(EllipticPi, n, _) | ternary!(EllipticPiInc, n, _, _) => {
            if is_real_constant(n) {
                None
            } else {
                Some((n, "the characteristic must be a real constant"))
            }
        }
        binary!(ExpIntegralE, n, _) => {
            if is_real_constant(n) {
                None
            } else {
                Some((n, "the order must be a real constant"))
            }
        }
        binary!(
            GammaInc
                | GammaIncLower
                | GammaIncLowerRegularized
                | GammaIncRegularized
                | InverseGammaIncLowerRegularized
                | InverseGammaIncRegularized,
            a,
            _
        ) => {
            if is_real_constant(a) {
                None
            } else {
                Some((a, "the parameter must be a real constant"))
            }
        }
        binary!(LambertW, k, _) => match value(k) {
            Some(k) if k == 0.0 || k == -1.0 => None,
            _ => Some((k, "the branch index must be either 0 or -1")),
        },
        binary!(PolyGamma, n, _) => match value(n) {
            // Arb's cost grows with n, e.g., to about 0.1 s per evaluation for n = 2^52.
            Some(n) if n >= 0.0 && n < (1u64 << 32) as f64 && n % 1.0 == 0.0 => None,
            _ => Some((n, "the order must be a nonnegative integer")),
        },
        binary!(PolyLog, n, _) => {
            // FLINT aborts if n does not fit in `slong`.
            if is_real_constant(n)
                && eval(n)
                    .is_some_and(|c| c.interval().iter().all(|c| c.x.mag() < (1u64 << 63) as f64))
            {
                None
            } else {
                Some((n, "the order must be a real constant"))
            }
        }
        ternary!(
            BetaInc | BetaIncRegularized | InverseBetaIncRegularized,
            _,
            a,
            b
        ) => [a, b]
            .into_iter()
            .find(|x| !is_real_constant(x))
            .map(|x| (x, "the parameter must be a real constant")),
        _ => None,
    })
}

/// Returns the store index of the term `e` in `(ExplicitRel x e)`, which can be nested
/// in top-level [`BinaryOp::And`] operations, where `x` is the variable `variable`.
pub fn find_explicit_relation(
    collector: &CollectStatic,
    e: &Expr,
    variable: VarSet,
) -> Option<StoreIndex> {
    use BinaryOp::*;
    match e {
        binary!(And, x, y) => find_explicit_relation(collector, x, variable)
            .or_else(|| find_explicit_relation(collector, y, variable)),
        binary!(ExplicitRel(_), x @ var!(_), e) if x.vars == variable => {
            Some(collector.store_index(e))
        }
        _ => None,
    }
}

/// Simplifies the expression, preserving its value and its domain.
///
/// The result has the following properties, on which other transformations rely:
///
/// - Sums, products, and the other associative n-ary operations ([`NaryOp::AndN`], [`NaryOp::MaxN`],
///   [`NaryOp::MinN`], and [`NaryOp::OrN`]) have at least two operands,
///   none of which is the same operation.
/// - Their operands are sorted in the order of [`cmp_terms`],
///   thus constants come first and like terms are adjacent.
/// - Constant subexpressions are evaluated unless their values consist of multiple intervals,
///   and the constant operands of each sum, product, maximum, or minimum are combined into one.
///   However, exact operands are not evaluated into a constant that is not exact,
///   i.e., such a subexpression is kept symbolic; see [`FoldSymbolicConstants`].
/// - Like terms in sums and powers of the same base in products are collected if they are exact;
///   see [`simplify_sum`] and [`simplify_product`].
///
/// The other rules are applied by [`Transform`].
///
/// Precondition: [`PreTransform`] has been applied to the expression.
pub fn simplify(e: &mut Expr) {
    let mut f = FoldConstant::default();
    loop {
        let mut fl = Flatten::default();
        fl.visit_expr_mut(e);
        let mut s = SortTerms::default();
        s.visit_expr_mut(e);
        f.modified = false;
        // Cache hits would not set `modified`.
        f.cache.clear();
        f.visit_expr_mut(e);
        let mut t = Transform::default();
        t.visit_expr_mut(e);
        if !fl.modified && !s.modified && !f.modified && !t.modified {
            let mut fa = FlattenAtomicPowers::default();
            fa.visit_expr_mut(e);
            if !fa.modified {
                break;
            }
        }
    }
}

/// Rewrites (c^a)^n → c^(a n) /; a ∈ ℚ \ ℤ, n ∈ ℤ, a n ∈ ℤ, where c is a real constant,
/// e.g., (√2)^2 → 2.
///
/// This is applied only where the other rules of [`simplify`] no longer apply,
/// so that the powers of c^a in each product have been collected into one,
/// e.g., √2 √2 (√2)^-1 → √2 rather than 2 (√2)^-1; see [`is_atomic_fractional_power`].
#[derive(Default)]
struct FlattenAtomicPowers {
    modified: bool,
    cache: VisitCache,
}

impl VisitMut for FlattenAtomicPowers {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        traverse_expr_mut(self, e);

        let (x, Some(n), UndefinedDomain::NONE) = rational_power(e) else {
            return;
        };
        if !n.is_integer() || !is_atomic_fractional_power(x) {
            return;
        }
        let n = n.clone();
        let (c, Some(a), u) = rational_power_raw(x) else {
            return;
        };
        let an = a.clone() * &n;
        if !(c.constant && c.ty == ValueType::Real && an.is_integer()) {
            return;
        }
        let required = u | UndefinedDomain::of_power(a) | UndefinedDomain::of_power(&n);
        if let Some(z) = make_power(c, an, required) {
            *e = z;
            self.modified = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        context::{Context, VarProps},
        parse::parse_expr,
    };

    #[test]
    fn normalize_not_exprs() {
        let ctx = Context::new()
            .def("z", Def::var("z", VarProps::default()))
            .def("w", Def::var("w", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            NormalizeNotExprs::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("!(x = y)", "(Not (Eq x y))");
        test("!!(x = y)", "(Eq x y)");
        test("!!!(x = y)", "(Not (Eq x y))");
        test("!(x = y && z = w)", "(OrN (Not (Eq x y)) (Not (Eq z w)))");
        test("!(x = y || z = w)", "(AndN (Not (Eq x y)) (Not (Eq z w)))");
    }

    #[test]
    fn pre_transform() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("-x", "(Times -1 x)");
        test("sqrt(x)", "(Pow x 0.5)");
        test("x - y", "(Plus x (Times -1 y))");
        test("x/y", "(Times x (Pow y -1))");
        test("sin(x)/x", "(Sinc (UndefinedFor(At0) x))");
        test("x/sin(x)", "(Pow (Sinc (UndefinedFor(At0) x)) -1)");
        test("x y", "(Times x y)");
        test("e^^2", "(Pow E 2)");
        test("e^x", "(Exp x)");
        test("e^^x", "(Exp x)");
        test("exp(i)", "(Exp (Complex 0 1))");
    }

    #[test]
    fn expand_complex_functions() {
        let ctx = Context::new()
            .def(
                "u",
                Def::var(
                    "u",
                    VarProps {
                        totally_defined: true,
                        ty: ValueType::Real,
                        ..Default::default()
                    },
                ),
            )
            .def(
                "v",
                Def::var(
                    "v",
                    VarProps {
                        totally_defined: true,
                        ty: ValueType::Real,
                        ..Default::default()
                    },
                ),
            );

        let expand = |input| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            super::expand_complex_functions(&mut e);
            simplify(&mut e);
            format!("{}", e.dump_short())
        };
        let test = |input, expected| assert_eq!(expand(input), expected);

        test("|x + i y|", "(Hypot x y)");
        test("|0.6 + 0.8 i|", "1");
        test("log(x + i y)", "(Complex (ReLn x y) (Atan2 y x))");
        test("Re(log(0.6 + 0.8 i))", "0");
        test("arg(x + i y)", "(Atan2 y x)");
        test("arg(x)", "(Atan2 0 x)");
        test("~(x + i y)", "(Complex x (Times -1 y))");
        test(
            "1 / (x + i x)",
            "(Complex (Times 0.5 (Pow x -1)) (Times -0.5 (Pow x -1)))",
        );
        test(
            "1 / (x/5 + 2 i x/5)",
            "(Complex (Pow x -1) (Times -2 (Pow x -1)))",
        );
        // The domain of sqrt(x) is preserved.
        test("Re(1 / (i sqrt(x)))", "(Times 0 (Pow x -0.5))");
        test(
            "1 / ((1 + i) x y)",
            "(Complex (Times 0.5 (Pow (Times x y) -1)) (Times -0.5 (Pow (Times x y) -1)))",
        );
        test("~x", "x");
        test("Im(x + i y)", "y");
        test("Im(x)", "0");
        test("Re(x + i y)", "x");
        test("Re(x)", "x");
        test("u + i v = x + i y", "(AndN (Eq u x) (Eq v y))");
        test("u = x + i y", "(AndN (Eq 0 y) (Eq u x))");
        test("u + i v = x", "(AndN (Eq u x) (Eq v 0))");
        test("(u + i v) + (x + i y)", "(Complex (Plus u x) (Plus v y))");
        test("u + (x + i y)", "(Complex (Plus u x) y)");
        test("(u + i v) + x", "(Complex (Plus u x) v)");
        test(
            "(u + i v) (x + i y)",
            "(Complex (Plus (Times u x) (Times -1 v y)) (Plus (Times v x) (Times u y)))",
        );
        test("u (x + i y)", "(Complex (Times u x) (Times u y))");
        test("(u + i v) x", "(Complex (Times u x) (Times v x))");

        // z / w → intersect(z (1 / w), q + r (1 / w)), where z = q w + r.
        test(
            "(x + 1) / (x - 1)",
            "(Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1))))",
        );
        test(
            "(x^2 + 1) / (2 - x^2)",
            "(Intersect (Times (Plus 1 (Pow x 2)) (Pow (Plus 2 (Times -1 (Pow x 2))) -1)) (Plus -1 (Times 3 (Pow (Plus 2 (Times -1 (Pow x 2))) -1))))",
        );
        test(
            "((x + 1) / 2) / (x - 1)",
            "(Intersect (Times 0.5 (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 0.5 (Pow (Plus -1 x) -1)))",
        );
        test(
            "1 / (x - 1) * (x + 1)",
            "(Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1))))",
        );
        test(
            "u (x + 1) / (x - 1)",
            "(Times u (Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1)))))",
        );
        test(
            "(x + 1) / (x - 1) / (u + 2)",
            "(Times (Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1)))) (Pow (Plus 2 u) -1))",
        );
        test(
            "(x + 1) / (x - 1) / (x - 1)",
            "(Times (Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1)))) (Pow (Plus -1 x) -1))",
        );
        test(
            "((x + 1) / (x - 1)) ((u + 1) / (u - 1))",
            "(Times (Intersect (Times (Pow (Plus -1 u) -1) (Plus 1 u)) (Plus 1 (Times 2 (Pow (Plus -1 u) -1)))) (Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1)))))",
        );
        test(
            "((x + 1) (x + 2) / ((x + 1) (x + 2) + 1)) u",
            "(Times u (Intersect (Times (Plus 1 x) (Pow (Plus 1 (Times (Plus 1 x) (Plus 2 x))) -1) (Plus 2 x)) (Plus 1 (Times -1 (Pow (Plus 1 (Times (Plus 1 x) (Plus 2 x))) -1)))))",
        );
        test(
            "(1 / x) / (1 / x + 1)",
            "(Intersect (Times (Pow x -1) (Pow (Plus 1 (Pow x -1)) -1)) (Plus 1 (Times -1 (Pow (Plus 1 (Pow x -1)) -1))))",
        );
        test(
            "x y (x + i y + 1) / (x + i y - 1)",
            "(Complex (Times x y (Intersect (Plus (Times y (ReRecip y (Plus -1 x))) (Times (ReRecip (Plus -1 x) y) (Plus 1 x))) (Plus 1 (Times 2 (ReRecip (Plus -1 x) y))))) (Times x y (Intersect (Plus (Times y (ReRecip (Plus -1 x) y)) (Times -1 (ReRecip y (Plus -1 x)) (Plus 1 x))) (Times -2 (ReRecip y (Plus -1 x))))))",
        );
        test(
            "(x y + 1) / (2 x y - 1)",
            "(Intersect (Times (Pow (Plus -1 (Times 2 x y)) -1) (Plus 1 (Times x y))) (Plus 0.5 (Times 1.5 (Pow (Plus -1 (Times 2 x y)) -1))))",
        );
        test(
            "(sin(x) + 1) / (sin(x) - 1)",
            "(Intersect (Times (Pow (Plus -1 (Sin x)) -1) (Plus 1 (Sin x))) (Plus 1 (Times 2 (Pow (Plus -1 (Sin x)) -1))))",
        );
        test(
            "(π x + 1) / (x - 1)",
            "(Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 (Times @ x))) (Plus @ (Times (Pow (Plus -1 x) -1) (Plus 1 @))))",
        );
        test(
            "(e x + 1) / (x + 1)",
            "(Intersect (Times (Pow (Plus 1 x) -1) (Plus 1 (Times E x))) (Plus E (Times (Plus 1 (Times -1 E)) (Pow (Plus 1 x) -1))))",
        );
        test(
            "(e (x + 1) + 2) / (x + 1)",
            "(Intersect (Times (Pow (Plus 1 x) -1) (Plus 2 (Times E (Plus 1 x)))) (Plus E (Times 2 (Pow (Plus 1 x) -1))))",
        );
        // q and r are kept symbolic, so that like terms can be collected.
        test(
            "(x + e) / (x + 1) + (x + e) / (x + 1)",
            "(Times 2 (Intersect (Times (Pow (Plus 1 x) -1) (Plus E x)) (Plus 1 (Times (Plus -1 E) (Pow (Plus 1 x) -1)))))",
        );
        test(
            "(2 x + i) / (x - 3)",
            "(Complex (Intersect (Times 2 x (Pow (Plus -3 x) -1)) (Plus 2 (Times 6 (Pow (Plus -3 x) -1)))) (Pow (Plus -3 x) -1))",
        );
        test(
            "(x + i y + 1) / (x + i y - 1)",
            "(Complex (Intersect (Plus (Times y (ReRecip y (Plus -1 x))) (Times (ReRecip (Plus -1 x) y) (Plus 1 x))) (Plus 1 (Times 2 (ReRecip (Plus -1 x) y)))) (Intersect (Plus (Times y (ReRecip (Plus -1 x) y)) (Times -1 (ReRecip y (Plus -1 x)) (Plus 1 x))) (Times -2 (ReRecip y (Plus -1 x)))))",
        );
        test(
            "(x + i) / (x - i)",
            "(Complex (Intersect (Plus (ReRecip -1 x) (Times x (ReRecip x -1))) (Plus 1 (Times 2 (ReRecip -1 x)) (Times 0 (ReRecip x -1)))) (Intersect (Plus (Times -1 x (ReRecip -1 x)) (ReRecip x -1)) (Plus (Times 0 (ReRecip -1 x)) (Times 2 (ReRecip x -1)))))",
        );
        test(
            "((x + i) (x - i)) / (x^2 - 1)",
            "(Complex (Intersect (Times (Pow (Plus -1 (Pow x 2)) -1) (Plus 1 (Pow x 2))) (Plus 1 (Times 2 (Pow (Plus -1 (Pow x 2)) -1)))) (Times 0 (Pow (Plus -1 (Pow x 2)) -1)))",
        );
        // The value is real, but the type is complex.
        test(
            "((x + i) + ~(x + i)) / (x - 1)",
            "(Complex (Intersect (Times 2 x (Pow (Plus -1 x) -1)) (Plus 2 (Times 2 (Pow (Plus -1 x) -1)))) (Times 0 (Pow (Plus -1 x) -1)))",
        );
        // Not of the form (q w + r) / w.
        test(
            "x / (x + i y)",
            "(Complex (Times x (ReRecip x y)) (Times -1 x (ReRecip y x)))",
        );
        test("x / (x^2 + 1)", "(Times x (Pow (Plus 1 (Pow x 2)) -1))");

        let test_same = |input, expected| assert_eq!(expand(input), expand(expected));
        let test_different = |input, expected| assert_ne!(expand(input), expand(expected));

        test_same("1 / sqrt(x + i y)", "(x + i y)^(-1/2)");
        test_same("1 / (x + i y)^(3/2)", "(x + i y)^(-3/2)");
        test_same("1 / (x + i y)^3", "(x + i y)^(-3)");
        test_same("1 / (x + i y)^5", "(x + i y)^(-5)");
        test_same("1 / (x + i y)^2", "(x + i y)^(-2)");
        test_same("((((x + i y)^2)^-1)^3)^-1", "((x + i y)^-2)^-3");
        // Powers are expanded via products, and via log(z) as well unless n = -1 or 1 ≤ n ≤ 4.
        let e = expand("1 / (x + i y)^2");
        assert!(e.contains("ReRecip") && e.contains("ReLn"), "{e}");
        assert!(!expand("(x + i y)^4").contains("Intersect"));
        assert!(expand("(x + i y)^5").contains("Intersect"));
        assert!(expand("(x + i y)^100000").contains("Intersect"));
        test_different("1 / (x + i y)^(-1/2)", "(x + i y)^(1/2)");
        test_same("1 / sqrt(u)", "u^(-1/2)");
        test_same("(x + i y)^(-1)", "1 / (x + i y)");
        test_same("(x + i y)^(1 + 1)", "(x + i y)^2");
        test_same("(x + i y)^(2/2)", "x + i y");
        test_same("1 / (x + i y)^(4/2)", "1 / (x + i y)^2");
        test_same("(x + i y) (x + i y) (x + i y)", "(x + i y)^3");
        test_same("(x + i y)^4", "((x + i y)^2)^2");
        test_different("(x + i y)^5", "(x + i y)^4 (x + i y)");
        test_different("1 / (x + i y) / (x + i y)", "(x + i y)^(-2)");
    }

    #[test]
    fn expand_complex_function_values() {
        use {inari::Interval, BinaryOp::Complex};

        fn bounds(e: &Expr) -> Interval {
            let x = e.eval().unwrap();
            let x = x.interval();
            assert!(x.decoration() >= Decoration::Def);
            x.iter()
                .fold(Interval::EMPTY, |acc, x| acc.convex_hull(x.x))
        }

        fn expand(input: &str) -> Expr {
            let ctx = Context::new().def("complex", Def::binary(Complex));
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            super::expand_complex_functions(&mut e);
            simplify(&mut e);
            e
        }

        fn check(input: &str, z: Interval, expected: f64, tol: f64) {
            assert!(
                z.inf() - tol <= expected && expected <= z.sup() + tol && z.wid() <= tol,
                "{input}: {z:?}"
            );
        }

        let test = |input, re: f64, im: f64, tol: f64| {
            let e = expand(input);
            let binary!(Complex, x, y) = &e else {
                panic!("{}", e.dump_short());
            };
            check(input, bounds(x), re, tol);
            check(input, bounds(y), im, tol);
        };

        let test_real = |input, expected: f64, tol: f64| {
            let e = expand(input);
            assert_eq!(e.ty, ValueType::Real, "{}", e.dump_short());
            check(input, bounds(&e), expected, tol);
        };

        let test_undefined = |input: &str| {
            let e = expand(input);
            assert!(e.eval().unwrap().interval().is_empty(), "{input}");
        };

        test(
            "tan(0.3 + 0.7 i)",
            0.18971709151908686,
            0.63983593026318,
            1e-14,
        );
        test(
            "tanh(0.3 + 0.7 i)",
            0.46970516596755807,
            0.7270371862435199,
            1e-14,
        );
        // Exact on the branch cut of log(z).
        test("(-2 + 0 i)^5", -32.0, 0.0, 0.0);
        test("(-2 + 0 i)^-2", 0.25, 0.0, 0.0);
        test("(-2 + 0 i)^-3", -0.125, 0.0, 0.0);
        test("(-2 + 0 i)^-5", -0.03125, 0.0, 0.0);

        // cosh(1600) overflows.
        test("tan(1 + 800 i)", 0.0, 1.0, 1e-14);
        test("tanh(800 + i)", 1.0, 0.0, 1e-14);
        // Near the poles.
        test("tan(π/2 + 0.0000000001 + 0 i)", -1e10, 0.0, 1e6);
        test("tanh(0.0000000001 + π/2 i)", 1e10, 0.0, 1e6);

        test_real("|cos(0.3 + 0.7 i)|", 1.219884027336783, 1e-14);
        test_real("|cosh(0.3 + 0.7 i)|", 0.8232351915286751, 1e-14);
        test_real("|sin(0.3 + 0.7 i)|", 0.8141138896012836, 1e-14);
        test_real("|sinh(0.3 + 0.7 i)|", 0.7125651111800334, 1e-14);
        test_real("|tan(0.3 + 0.7 i)|", 0.6673699067760027, 1e-14);
        test_real("|tanh(0.3 + 0.7 i)|", 0.8655668738563798, 1e-14);
        test_real("|tan(1 + 800 i)|", 1.0, 1e-14);
        test_real("|tanh(800 + i)|", 1.0, 1e-14);
        test_real("|tan(π/2 + 0.0000000001 + 0 i)|", 1e10, 1e6);
        test_real("|tanh(0.0000000001 + π/2 i)|", 1e10, 1e6);
        test_undefined("|tan(π/2 + 0 i)|");
        test_undefined("|tanh(0 + π/2 i)|");
        // The domains of both parts are preserved.
        for f in ["cos", "cosh", "exp", "sin", "sinh", "sgn", "tan", "tanh"] {
            test_undefined(&format!("|{f}(complex(sqrt(-1), 1))|"));
            test_undefined(&format!("|{f}(complex(1, sqrt(-1)))|"));
        }

        test(
            "sin⁻¹(0.3 + 0.7 i)",
            0.2457320061010797,
            0.6703367429877897,
            1e-14,
        );
        test(
            "cos⁻¹(0.3 + 0.7 i)",
            1.3250643206938169,
            -0.6703367429877897,
            1e-14,
        );
        test(
            "sinh⁻¹(0.3 + 0.7 i)",
            0.38559098731817487,
            0.7089034409655052,
            1e-14,
        );
        test(
            "cosh⁻¹(-0.3 - 0.7 i)",
            0.6703367429877897,
            -1.8165283328959763,
            1e-14,
        );
        test(
            "cosh⁻¹(0.3 + 0.7 i)",
            0.6703367429877897,
            1.3250643206938169,
            1e-14,
        );
        test(
            "tan⁻¹(0.3 + 0.7 i)",
            0.480035181202844,
            0.7016804321523099,
            1e-14,
        );
        test(
            "tanh⁻¹(0.3 + 0.7 i)",
            0.19988189602962927,
            0.6396697661585148,
            1e-14,
        );
        // On the branch cuts.
        let a = 1.3169578969248166; // acosh(2)
        let b = 0.5493061443340549; // atanh(1/2)
        let p = std::f64::consts::FRAC_PI_2;
        test("sin⁻¹(2 + 0 i)", p, -a, 1e-14);
        test("sin⁻¹(-2 + 0 i)", -p, a, 1e-14);
        test("cos⁻¹(2 + 0 i)", 0.0, a, 1e-14);
        test("cos⁻¹(-2 + 0 i)", 2.0 * p, -a, 1e-14);
        test("sinh⁻¹(2 i)", a, p, 1e-14);
        test("sinh⁻¹(-2 i)", -a, -p, 1e-14);
        test("cosh⁻¹(0.5 + 0 i)", 0.0, 1.0471975511965979, 1e-14);
        test("sin⁻¹(1 + 0 i)", p, 0.0, 1e-14);
        test("sin⁻¹(-1 + 0 i)", -p, 0.0, 1e-14);
        test("cosh⁻¹(1 + 0 i)", 0.0, 0.0, 1e-14);
        test("cosh⁻¹(-1 + 0 i)", 0.0, 2.0 * p, 1e-14);
        test("tan⁻¹(2 i)", p, b, 1e-14);
        test("tan⁻¹(-2 i)", -p, -b, 1e-14);
        test("tanh⁻¹(2 + 0 i)", b, -p, 1e-14);
        test("tanh⁻¹(-2 + 0 i)", -b, p, 1e-14);
        // Between the branch points.
        test("tan⁻¹(0.5 i)", 0.0, b, 1e-14);
        test("tanh⁻¹(0.5 + 0 i)", b, 0.0, 1e-14);
        // Large arguments, where both parts are tight.
        test_real("Re(tan⁻¹(10^300 + 10^300 i))", p, 4e-16);
        test_real("Im(tan⁻¹(10^300 + 10^300 i))", 5e-301, 1e-310);
        test_real("Re(tanh⁻¹(10^300 + 10^300 i))", 5e-301, 1e-310);
        test_real("Im(tanh⁻¹(10^300 + 10^300 i))", p, 4e-16);
    }

    #[test]
    fn fold_constant() {
        let mut e = parse_expr("sin(1 + 1)", &[Context::builtin()]).unwrap();
        PreTransform::default().visit_expr_mut(&mut e);
        let mut v = FoldConstant::default();
        v.visit_expr_mut(&mut e);
        assert_eq!(format!("{}", e.dump_short()), "(Sin 2)");
        assert!(v.kept.contains(&e));
    }

    #[test]
    fn fold_symbolic_constants() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            FoldSymbolicConstants::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("e x", "(Times @ x)");
        test("γ", "@");
        test("e^2", "@");
        test("sqrt(2) + x", "(Plus @ x)");
        test("1 + π + x", "(Plus @ x)");
        test("1 + x + π", "(Plus @ x)");
        // Constants are placed first.
        test("x sin(1)", "(Times @ x)");
        // e^x is replaced with exp(x) if x evaluates to multiple intervals.
        test("exp(1/(e - 2.7182818284590452))", "(Exp (Pow @ -1))");

        // e^x is evaluated as exp(x), which is tighter than with an enclosure of e.
        let mut e = parse_expr("exp(0.123456789)", &[Context::builtin()]).unwrap();
        PreTransform::default().visit_expr_mut(&mut e);
        simplify(&mut e);
        FoldSymbolicConstants::default().visit_expr_mut(&mut e);
        let constant!(a) = &e else {
            panic!();
        };
        let expected = Real::from(Rational::from((123456789, 1000000000))).exp();
        assert_eq!(a.interval(), expected.interval());
    }

    #[test]
    fn factor_integer_params() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            FactorIntegerParams::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("n/3 - 1", "(Times @ (Plus -3 n))");
        test("x + n/3 - 1", "(Plus (Times @ (Plus -3 n)) x)");
        test("2/3 m + 4", "(Times @ (Plus 6 m))");
        test("n/3 - 1/2", "(Plus -0.5 (Times @ n))");
        test("t/3 - 1", "(Plus -1 (Times @ t))");
    }

    #[test]
    fn horner_form() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            HornerForm::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }
        fn test_folded(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            FoldSymbolicConstants::default().visit_expr_mut(&mut e);
            HornerForm::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("t^2 - 2 t", "(Times t (Plus -2 t))");
        test("t^3 - 3 t + 1", "(Plus 1 (Times t (Plus -3 (Pow t 2))))");
        test(
            "x^5 - 2 x^3 + x^2",
            "(Times (Pow x 2) (Plus 1 (Times x (Plus -2 (Pow x 2)))))",
        );
        test(
            "2 x^2 + y - x^2 + 3 y^2",
            "(Plus (Pow x 2) (Times y (Plus 1 (Times 3 y))))",
        );
        test("sin(x)^2 + sin(x)", "(Times (Sin x) (Plus 1 (Sin x)))");
        test("x^2 - y^2", "(Plus (Pow x 2) (Times -1 (Pow y 2)))");
        test("x^-1 + x", "(Plus (Pow x -1) x)");
        test("x^-3 - x^-2", "(Times (Pow x -2) (Plus -1 (Pow x -1)))");
        test(
            "(1/x)^3 - (1/x)^2",
            "(Times (Pow x -2) (Plus -1 (Pow x -1)))",
        );
        test("sqrt(x) + x", "(Times (Pow x 0.5) (Plus 1 (Pow x 0.5)))");
        test(
            "x^(-3/2) - x^(-1/2)",
            "(Times (Pow x -0.5) (Plus -1 (Pow (UndefinedFor(Below0) x) -1)))",
        );
        test(
            "1/sqrt(x)^3 - 1/sqrt(x)",
            "(Times (Pow x -0.5) (Plus -1 (Pow (UndefinedFor(Below0) x) -1)))",
        );
        test(
            "x^(1/3) + x^(1/2) + x",
            "(Times (Pow x @) (Plus 1 (Times (Pow x @) (Plus 1 (Pow x 0.5)))))",
        );
        test(
            "sqrt(x)^-2 - sqrt(x)^-1",
            "(Times (Pow x -0.5) (Plus -1 (Pow x -0.5)))",
        );
        // Terms of the same degree are combined.
        test(
            "x^3 + x^2 + x^3/x",
            "(Times (Pow (UndefinedFor(At0) x) 2) (Plus 2 (UndefinedFor(At0) x)))",
        );
        // w is undefined wherever any term is.
        test(
            "x^2/x + sqrt(x)",
            "(Times (Pow (UndefinedFor(AtOrBelow0) x) 0.5) (Plus 1 (Pow (UndefinedFor(AtOrBelow0) x) 0.5)))",
        );
        // Terms whose degrees do not fit in u32 are excluded.
        test(
            "x^5000000000 + x^2 + x",
            "(Plus (Pow x 5000000000) (Times x (Plus 1 x)))",
        );
        test(
            "x^(5000000001/2) + x^2 + x",
            "(Plus (Pow x 2500000000.5) (Times x (Plus 1 x)))",
        );
        // Terms with non-integer exponents are excluded
        // if their common denominator does not fit in u32.
        test("x^(1/65537) + x^(1/65539)", "(Plus (Pow x @) (Pow x @))");
        test(
            "x^(1/65537) + x^(1/65539) + x^2 + x",
            "(Plus (Pow x @) (Pow x @) (Times x (Plus 1 x)))",
        );
        test(
            "sqrt(2) x^2 + e x",
            "(Times x (Plus E (Times (Pow 2 0.5) x)))",
        );
        test(
            "sin(x + e)^2 + sin(x + e)",
            "(Times (Sin (Plus E x)) (Plus 1 (Sin (Plus E x))))",
        );
        test("e x + π x + x^2", "(Times x (Plus @ E x))");
        // Once they are folded, bases that are not exact are not regarded as equal,
        // since distinct constants can have the same enclosure.
        test_folded(
            "sin(x + e)^2 + sin(x + e)",
            "(Plus (Sin (Plus @ x)) (Pow (Sin (Plus @ x)) 2))",
        );
    }

    #[test]
    fn normalize_relational_exprs() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            NormalizeRelationalExprs::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("x = y", "(Eq (Plus x (Times -1 y)) 0)");
        test("x ≥ y", "(Le (Plus y (Times -1 x)) 0)");
        test("x > y", "(Lt (Plus y (Times -1 x)) 0)");
        test("x ≤ y", "(Le (Plus x (Times -1 y)) 0)");
        test("x < y", "(Lt (Plus x (Times -1 y)) 0)");
    }

    #[test]
    fn expand_boole() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(&format!("if({}, x, y)", input), &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            ExpandBoole::default().visit_expr_mut(&mut e);
            assert_eq!(
                format!("{}", e.dump_short()),
                format!("(IfThenElse {} x y)", expected)
            );
        }

        test("false", "0");
        test("true", "1");
        test("¬x", "(Plus 1 (Times -1 (Boole x)))");
        test("x ∧ y", "(MinN (Boole x) (Boole y))");
        test("x ∨ y", "(MaxN (Boole x) (Boole y))");
        test("x = 0", "(BooleEqZero x)");
        test("x ≤ 0", "(BooleLeZero x)");
        test("x < 0", "(BooleLtZero x)");
    }

    #[test]
    fn mod_eq_transform() {
        let ctx = Context::new()
            .def("z", Def::var("z", VarProps::default()))
            .def("w", Def::var("w", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            ModEqTransform::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("mod(x, y) = 0", "(Eq (ModCentered x y) 0)");
        test(
            "mod(x, y) mod(z, w) = 0",
            "(Eq (Times (ModCentered x y) (ModCentered z w)) 0)",
        );
    }

    #[test]
    fn flatten() {
        let ctx = Context::new().def("z", Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            Transform::default().visit_expr_mut(&mut e);
            let input = format!("{}", e.dump_short());
            let mut v = Flatten::default();
            v.visit_expr_mut(&mut e);
            let output = format!("{}", e.dump_short());
            assert_eq!(format!("{}", e.dump_short()), expected);
            assert_eq!(v.modified, input != output);
        };

        test("x + y + z", "(Plus x y z)");
        test("(x + y) + z", "(Plus x y z)");
        test("x + (y + z)", "(Plus x y z)");
        test("x y z", "(Times x y z)");
        test("(x y) z", "(Times x y z)");
        test("x (y z)", "(Times x y z)");
        test("0 + 0", "0");
        test("1 1", "1");
    }

    #[test]
    fn sort_terms() {
        let ctx = Context::new().def("z", Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            FoldConstant::default().visit_expr_mut(&mut e);
            Flatten::default().visit_expr_mut(&mut e);
            FoldConstant::default().visit_expr_mut(&mut e);
            let input = format!("{}", e.dump_short());
            let mut v = SortTerms::default();
            v.visit_expr_mut(&mut e);
            let output = format!("{}", e.dump_short());
            assert_eq!(output, expected);
            assert_eq!(v.modified, input != output);
        };

        // An undefined constant, which is not folded here, since `FoldConstant` would fold
        // the products and the sums that it is in.
        let test_undefined = |input, expected| {
            let ctx = Context::new().def(
                "u",
                Def::Constant {
                    body: Expr::undefined(),
                },
            );
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            Flatten::default().visit_expr_mut(&mut e);
            let input = format!("{}", e.dump_short());
            let mut v = SortTerms::default();
            v.visit_expr_mut(&mut e);
            let output = format!("{}", e.dump_short());
            assert_eq!(output, expected);
            assert_eq!(v.modified, input != output);
        };

        test("1 + x", "(Plus 1 x)");
        test("x + 1", "(Plus 1 x)");
        test("x + 2x", "(Plus x (Times 2 x))");
        test("2x + x", "(Plus x (Times 2 x))");
        test_undefined("x + u x", "(Plus x (Times @ x))");
        test_undefined("u x + x", "(Plus x (Times @ x))");
        test("2 x", "(Times 2 x)");
        test("x 2", "(Times 2 x)");
        test("x x^2", "(Times x (Pow x 2))");
        test("x^2 x", "(Times x (Pow x 2))");
        test("x x^-1", "(Times (Pow x -1) x)");
        test("x^-1 x", "(Times (Pow x -1) x)");

        test("x y", "(Times x y)");
        test("y x", "(Times x y)");

        test("y z + x y z", "(Plus (Times y z) (Times x y z))");
        test("x y z + y z", "(Plus (Times y z) (Times x y z))");

        test("x y + sin(z)", "(Plus (Times x y) (Sin z))");
        test("sin(z) + x y", "(Plus (Times x y) (Sin z))");

        // By the numbers of operands, and then by the operations.
        test("sin(x) + cos(x)", "(Plus (Cos x) (Sin x))");
        test("atan2(y, x) + sin(x)", "(Plus (Sin x) (Atan2 y x))");
        // Powers are placed next to their bases.
        test(
            "sin(x)^2 + cos(x) + sin(x)",
            "(Plus (Cos x) (Sin x) (Pow (Sin x) 2))",
        );
        // Like terms are adjacent, ordered by their coefficients.
        test(
            "2 sin(x) + cos(x) + sin(x) - sin(x)",
            "(Plus (Cos x) (Times -1 (Sin x)) (Sin x) (Times 2 (Sin x)))",
        );
        test(
            "x sin(2) + x y + π x",
            "(Plus (Times @ x) (Times x (Sin 2)) (Times x y))",
        );
        test("y = 1 && x = 0", "(AndN (Eq x 0) (Eq y 1))");
    }

    #[test]
    fn compare_constants() {
        use rug::ops::Pow;

        let third = Rational::from((1, 3));
        let a: Real = third.clone().into();
        let b: Real = (third + Rational::from((1, Integer::from(10).pow(30u32)))).into();
        assert_eq!(a.interval(), b.interval());
        assert_eq!(super::cmp_constants(&a, &b), Ordering::Less);
        // Rational numbers come before rational multiples of π.
        assert_eq!(
            super::cmp_constants(&Real::from(Rational::from(4)), &Real::pi()),
            Ordering::Less
        );
    }

    #[test]
    fn simplify_abs() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("||x||", "(Abs x)");
        test("|x^2|", "(Pow x 2)");
        test("|sqrt(x)|", "(Pow x 0.5)");
        test("|x^3|", "(Abs (Pow x 3))");
        test("|-x|", "(Abs x)");
        test("|-2 x|", "(Times 2 (Abs x))");
        test("|2 x y|", "(Times 2 (Abs (Times x y)))");
        test("|-π x|", "(Times @ (Abs x))");
        test("|sqrt(2) x|", "(Times (Pow 2 0.5) (Abs x))");
        test("|-sqrt(2) x|", "(Times (Pow 2 0.5) (Abs x))");
        test("|π - 3|", "(Plus -3 @)");
        test("|3 - π|", "(Abs (Plus 3 @))");
        test("|(π - 3) x|", "(Times (Abs x) (Plus -3 @))");
        // The enclosure of log(e^2) - 1 contains numbers greater than 1.
        test("|cos⁻¹(log(e^2) - 1)|", "(Acos (Plus -1 (Ln (Pow E 2))))");
        test("|i x|", "(Times (Abs x) (Abs (Complex 0 1)))");
        test("|x abs(y)|", "(Times (Abs x) (Abs y))");
        test(
            "|x abs(x + i y)|",
            "(Times (Abs x) (Abs (Plus x (Times y (Complex 0 1)))))",
        );
        test("|x y^2|", "(Times (Pow y 2) (Abs x))");
        test("|exp(x)|", "(Exp x)");
        test("|exp(i x)|", "(Abs (Exp (Times x (Complex 0 1))))");
        test("|2^x|", "(Pow 2 x)");
        test("|(-2)^x|", "(Abs (Pow -2 x))");
        test("|abs(x)^y|", "(Pow (Abs x) y)");
        test("|2^(i x)|", "(Abs (Pow 2 (Times x (Complex 0 1))))");
        // −(nonpositive) is nonnegative, and so is the product of two nonpositive factors.
        test("|(-abs(x))^3|", "(Abs (Pow (Times -1 (Abs x)) 3))");
        test("|-(-abs(x))^3|", "(Times -1 (Pow (Times -1 (Abs x)) 3))");
        test(
            "|-((-x^2)^2 (-x^2)^-1)|",
            "(Times -1 (UndefinedFor(At0) (Times -1 (Pow x 2))))",
        );
        test(
            "|(-abs(x))^^(1/3) (-abs(y))^^(5/3)|",
            "(Times (PowRational (Times -1 (Abs x)) @) (PowRational (Times -1 (Abs y)) @))",
        );
        test("|x^^(4/3)|", "(PowRational x @)");
        test("|x^^(1/2)|", "(PowRational x 0.5)");
        test("|x^^(1/3)|", "(Abs (PowRational x @))");
        test("|abs(x)^^y|", "(PowRational (Abs x) y)");
        test("|sqrt(x) sqrt(x)|", "(UndefinedFor(Below0) x)");
        test("|abs(x)^2/abs(x)|", "(UndefinedFor(At0) (Abs x))");
        test("|x^2/x|", "(Abs (UndefinedFor(At0) x))");
        test("|x / y|", "(Abs (Times x (Pow y -1)))");
        test("|x + i y|", "(Abs (Plus x (Times y (Complex 0 1))))");
    }

    #[test]
    fn simplify_like_terms() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }
        fn test_folded(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            FoldSymbolicConstants::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test(
            "sin(x) + cos(x) + sin(x)",
            "(Plus (Cos x) (Times 2 (Sin x)))",
        );
        test("2 x y + y + x y", "(Plus y (Times 3 x y))");
        test("x - x", "0");
        // Constant subexpressions are kept symbolic rather than evaluated into constants
        // that are not exact, so that like terms with them can cancel out.
        test(
            "2 sin(x + sqrt(2)) + 3 sin(x + sqrt(2))",
            "(Times 5 (Sin (Plus (Pow 2 0.5) x)))",
        );
        test("sin(x + sqrt(2)) - sin(x + sqrt(2))", "0");
        test("(1 + π) - (1 + π)", "0");
        test("π^2 x - π^2 x", "0");
        test("e^x + 1 - e^x", "1");
        test("sin(x + e) - sin(x + e)", "0");
        test("e x - exp(1) x", "0");
        test("2 e x + 3 e x", "(Times 5 E x)");
        test("γ - x + e - γ", "(Plus E (Times -1 x))");
        test("log(e) x", "x");
        test("x/e - x/e", "0");
        // Powers of a base without variables are collected into 1 if the base is nonzero.
        test("sin(2) x / sin(2)", "x");
        test("e^2 / e", "E");
        // Otherwise, into c^0, which is undefined at c = 0, as is c^-1 c.
        // Here, c can be zero, as it is in fact.
        test(
            "x (log(e^2) - 2) / (log(e^2) - 2)",
            "(Times x (Pow (Plus -2 (Ln (Pow E 2))) 0))",
        );
        test("x/e - e^-1 x + exp(-1) x", "(Times (Pow E -1) x)");
        test("sin(e) x - sin(e) x", "0");
        test(
            "atan2(2 x, x) + atan2(2 x, x)",
            "(Times 2 (IfThenElse (BooleLtZero (Times -1 x)) (Atan2 2 1) (IfThenElse (BooleLtZero x) (Atan2 -2 -1) @)))",
        );
        // The factors without variables are part of the coefficients.
        test("e x + π x", "(Times x (Plus @ E))");
        test("sqrt(2) x + x", "(Times x (Plus 1 (Pow 2 0.5)))");
        test("x sin(2) + x y - sin(2) x", "(Times x y)");
        test("e^0 x", "x");
        // -(x + y) is distributed, so that the terms can be collected,
        // unless it can be collected with another term as it is.
        test("(x + 1) - (x + 1)", "0");
        test("sin(x) + (1 + e) - (1 + e)", "(Sin x)");
        test("2 (x + 1) - (x + 1) - (x + 1)", "0");
        test("3 (x + 1) - (x + 1)", "(Times 2 (Plus 1 x))");
        test("-(x + 1) - (x + 1) - (x + 1)", "(Times -3 (Plus 1 x))");
        test("e (x + 1) - (x + 1)", "(Times (Plus -1 E) (Plus 1 x))");
        test("x - (x + 1) + y (x + 1)", "(Plus -1 (Times y (Plus 1 x)))");
        // The constant operands of a sum or a product without variables are combined as well.
        test("sin(2 3 e) x - sin(6 e) x", "0");
        test("(1 + π + 2) x - (3 + π) x", "0");
        // Products of exact constants that are not combined into one, such as π (2 π),
        // are like terms only if they differ only in the leading constant.
        test("2 π π + 3 π π", "(Times @ @)");
        test(
            "π (2 π) x - π (3 π) x",
            "(Times x (Plus (Times @ @) (Times @ @)))",
        );
        // Once they are folded, structurally equal expressions that are not exact
        // are not regarded as equal, since distinct constants can have the same enclosure.
        test_folded(
            "2 sin(x + sqrt(2)) + 3 sin(x + sqrt(2))",
            "(Plus (Times 2 (Sin (Plus @ x))) (Times 3 (Sin (Plus @ x))))",
        );
        test_folded(
            "(x + sqrt(2)) (x + sqrt(2))",
            "(Times (Plus @ x) (Plus @ x))",
        );
        test_folded(
            "atan2(x + sqrt(2), x + sqrt(2))",
            "(Atan2 (Plus @ x) (Plus @ x))",
        );
        test_folded(
            "sin(x + cos(10^-20)) - sin(x + cos(2 10^-20))",
            "(Plus (Times -1 (Sin (Plus @ x))) (Sin (Plus @ x)))",
        );
        // Undefined constants are all the same.
        test(
            "if(x < 0, sqrt(-1), x) - if(x < 0, sqrt(-1), x)",
            "(Times 0 (IfThenElse (Boole (Lt x 0)) @ x))",
        );
        // Constants are not moved into conditionals, so that like terms can be collected.
        test("if(x < 0, 0, sin(x)) - if(x < 0, 0, sin(x))", "0");
        test(
            "if(x < 0, 0, sin(x)) + if(x < 0, 0, sin(x)) - 2 if(x < 0, 0, sin(x))",
            "0",
        );
        test(
            "2 if(x < 0, 0, sin(x)) + 3 if(x < 0, 0, sin(x))",
            "(Times 5 (IfThenElse (Boole (Lt x 0)) 0 (Sin x)))",
        );
        test(
            "0 sqrt(x) if(x < 1, 0, sqrt(x - 1))",
            "(Times 0 (Pow x 0.5) (IfThenElse (Boole (Lt x 1)) 0 (Pow (Plus -1 x) 0.5)))",
        );
        // Not 1, since max and min are absorbed by 1 and 0 only for 0s and 1s.
        test("max(1, if(x < 0, 2, 2))", "2");
        test(
            "sqrt(sin(x) + cos(x)) - sqrt(cos(x) + sin(x))",
            "(Times 0 (Pow (Plus (Cos x) (Sin x)) 0.5))",
        );
    }

    #[test]
    fn transform() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            ExpandBoole::default().visit_expr_mut(&mut e);
            Flatten::default().visit_expr_mut(&mut e);
            FoldConstant::default().visit_expr_mut(&mut e);
            Flatten::default().visit_expr_mut(&mut e);
            let input = format!("{}", e.dump_short());
            let mut v = Transform::default();
            v.visit_expr_mut(&mut e);
            FoldConstant::default().visit_expr_mut(&mut e);
            Flatten::default().visit_expr_mut(&mut e);
            let output = format!("{}", e.dump_short());
            assert_eq!(output, expected);
            assert_eq!(v.modified, input != output);
        }

        fn test_folded(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            FoldSymbolicConstants::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("false && false", "False");
        test("false && true", "False");
        test("true && false", "False");
        test("true && true", "True");

        test("false && y = x", "False");
        test("y = x && false", "False");
        test("true && y = x", "(Eq y x)");
        test("y = x && true", "(Eq y x)");

        test("false || false", "False");
        test("false || true", "True");
        test("true || false", "True");
        test("true || true", "True");

        test("false || y = x", "(Eq y x)");
        test("y = x || false", "(Eq y x)");
        test("true || y = x", "True");
        test("y = x || true", "True");

        test("y = x && y = x", "(Eq y x)");
        test("y = x || y = x", "(Eq y x)");
        test("y = x || x = 1 || y = x", "(OrN (Eq y x) (Eq x 1))");
        test("max(x, x)", "x");
        test("min(x, y, x)", "(MinN x y)");
        // Once they are folded, structurally equal expressions that are not exact
        // are not regarded as equal, since distinct constants can have the same enclosure.
        test_folded(
            "y = x + sqrt(2) || y = x + sqrt(2)",
            "(OrN (Eq y (Plus @ x)) (Eq y (Plus @ x)))",
        );
        test_folded(
            "max(x + sqrt(2), x + sqrt(2))",
            "(MaxN (Plus @ x) (Plus @ x))",
        );

        test("x^1", "x");

        test("if(false, x, y)", "y");
        test("if(true, x, y)", "x");
        test("if(x < 0, y, y)", "y");

        test("0 + x", "x");
        test("x + x", "(Times 2 x)");
        test("x + 2x", "(Times 3 x)");
        test("2x + 3x", "(Times 5 x)");
        test("x y + x y", "(Times 2 x y)");
        test("x y + 2x y", "(Times 3 x y)");
        test("2x y + 3x y", "(Times 5 x y)");

        test("0 sin(x)", "0");
        test("0 sqrt(x)", "(Times 0 (Pow x 0.5))");
        test("0 sqrt(x) sin(x)", "(Times 0 (Pow x 0.5))");
        test("1 sqrt(x)", "(Pow x 0.5)");

        test("x x", "(Pow x 2)");
        test("x x^2", "(Pow x 3)");
        test("x^2 x^3", "(Pow x 5)");
        test("x^-2 x^-3", "(Pow x -5)");
        test("x^-2 x^3", "(UndefinedFor(At0) x)");
        test("x^2 x^2", "(Pow x 4)");
        test("sqrt(x) sqrt(x)", "(UndefinedFor(Below0) x)");

        // The constants are kept symbolic, so that like terms can be collected.
        test(
            "atan2(x, x)",
            "(IfThenElse (BooleLtZero (Times -1 x)) (Atan2 1 1) (IfThenElse (BooleLtZero x) (Atan2 -1 -1) @))",
        );
        test(
            "atan2(-2x, x)",
            "(IfThenElse (BooleLtZero (Times -1 x)) (Atan2 -2 1) (IfThenElse (BooleLtZero x) (Atan2 2 -1) @))",
        );
        test("atan2(sqrt(x), sqrt(x))", "(IfThenElse (BooleLtZero (Times -1 (Pow x 0.5))) (Atan2 1 1) (IfThenElse (BooleLtZero (Pow x 0.5)) (Atan2 -1 -1) @))");
        test("atan2(e x, x)", "(IfThenElse (BooleLtZero (Times -1 x)) (Atan2 E 1) (IfThenElse (BooleLtZero x) (Atan2 (Times -1 E) -1) @))");
        test("atan2(2, 1)", "(Atan2 2 1)");
        test("atan2(y, x)", "(Atan2 y x)");

        test(
            "y if(x < 0, 0, 1)",
            "(IfThenElse (BooleLtZero x) 0 (Times y 1))",
        );
        test(
            "if(x < 0, 0, 1) y",
            "(IfThenElse (BooleLtZero x) 0 (Times y 1))",
        );
        test(
            "y if(x < 0, 1, 0)",
            "(IfThenElse (BooleLtZero x) (Times y 1) 0)",
        );
        test(
            "if(x < 0, 1, 0) y",
            "(IfThenElse (BooleLtZero x) (Times y 1) 0)",
        );

        test("sin(4(π + x))", "(Sin (Plus @ (Times 4 x)))");
        test("cos(4(π + x))", "(Cos (Plus @ (Times 4 x)))");
        test("tan(3(π + x))", "(Tan (Plus @ (Times 3 x)))");
        test("sin(4π + 4x)", "(Sin (Plus 0 (Times 4 x)))");
        test("cos(4π + 4x)", "(Cos (Plus 0 (Times 4 x)))");
        test("tan(3π + 3x)", "(Tan (Plus 0 (Times 3 x)))");
    }

    #[test]
    fn transform_proportional_atan2() {
        use inari::Interval;

        // Evaluates `input` at the given value of x, substituted after or before simplification.
        let eval = |input: &str, x: Expr, simplified: bool| {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            if simplified {
                simplify(&mut e);
            }
            Parametrize::new(&["x"]).visit_expr_mut(&mut e);
            Substitute::new(vec![x]).visit_expr_mut(&mut e);
            simplify(&mut e);
            let y = e.eval().unwrap();
            y.interval()
                .iter()
                .fold(Interval::EMPTY, |acc, y| acc.convex_hull(y.x))
        };

        for input in [
            "atan2(x, x)",
            "atan2(-2x, x)",
            "atan2(3x, -x)",
            "atan2(0 sqrt(x), -sqrt(x))",
        ] {
            for x in [Expr::one(), Expr::minus_one(), Expr::zero()] {
                let label = format!("{input} at x = {}", x.dump_short());
                assert_eq!(
                    eval(input, x.clone(), true),
                    eval(input, x, false),
                    "{label}"
                );
            }
        }
    }

    #[test]
    fn post_transform() {
        let ctx = Context::new().def("z", Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            Flatten::default().visit_expr_mut(&mut e);
            FoldConstant::default().visit_expr_mut(&mut e);
            Flatten::default().visit_expr_mut(&mut e);
            PostTransform::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("x^-1", "(Recip x)");
        test("x^0", "(Pown x 0)");
        test("x^(1/2)", "(Sqrt x)");
        test("x^1", "x");
        test("x^2", "(Sqr x)");
        test("x^3", "(Pown x 3)");

        test("x^^-1", "(Recip x)");
        test("x^^0", "(Pown x 0)");
        test("x^^1", "x");
        test("x^^2", "(Sqr x)");
        test("x^^3", "(Pown x 3)");
        test("x^^(1/2)", "(Sqrt x)");
        test("x^^(3/2)", "(Pown (Sqrt x) 3)");
        test("x^^(-2/3)", "(Pown (Rootn x 3) -2)");
        test("x^^(-1/3)", "(Recip (Rootn x 3))");
        test("x^^(1/3)", "(Rootn x 3)");
        test("x^^(2/3)", "(Sqr (Rootn x 3))");

        test("x + y", "(Add x y)");
        test("x + y + z", "(Add (Add x y) z)");

        test("x y", "(Mul x y)");
        test("x y z", "(Mul (Mul x y) z)");
    }

    #[test]
    fn fuse_mul_add() {
        let ctx = Context::new().def("z", Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            PostTransform::default().visit_expr_mut(&mut e);
            FuseMulAdd::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("x y + z", "(MulAdd x y z)");
        test("z + x y", "(MulAdd x y z)");
    }

    #[test]
    fn fuse_mul_sub() {
        let ctx = Context::new().def("z", Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            SubDivTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            PostTransform::default().visit_expr_mut(&mut e);
            FuseMulAdd::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("z - x y", "(MulAdd (Neg x) y z)");
        test("x y - z", "(MulAdd x y (Neg z))");
        test("z - x sin(x y)", "(MulAdd (Neg x) (Sin (Mul x y)) z)");
        test("z - sin(z) x y", "(MulAdd (Neg (Mul x y)) (Sin z) z)");
    }

    #[test]
    fn rewrite_fractions_with_reciprocal_powers() {
        let ctx = Context::new().def("intersect", Def::binary(BinaryOp::Intersect));
        let mut v = ExpandComplexFunctions::default();
        let mut rewrite = |input: &str, rewrite_fractions: bool| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            NormalizePowers::default().visit_expr_mut(&mut e);
            if rewrite_fractions {
                RewriteFractions::new(&mut v).visit_expr_mut(&mut e);
            }
            e
        };

        // z / w = q + r / w, where 1 / u^a has been transformed into u^-a.
        for (input, expected) in [
            (
                "((x + i y)^2 + 1) / (x + i y)^2",
                "intersect(((x + i y)^2 + 1) (x + i y)^-2, 1 + (x + i y)^-2)",
            ),
            (
                "((x + y i)^2 + 1) / (x + i y)^2",
                "intersect(((x + y i)^2 + 1) (x + i y)^-2, 1 + (x + i y)^-2)",
            ),
            (
                "(sqrt(x + i y) + 1) / sqrt(x + i y)",
                "intersect((sqrt(x + i y) + 1) (x + i y)^(-1/2), 1 + (x + i y)^(-1/2))",
            ),
            (
                "(2 sqrt(x + i y) - 1) / sqrt(x + i y)",
                "intersect((2 sqrt(x + i y) - 1) (x + i y)^(-1/2), 2 - (x + i y)^(-1/2))",
            ),
            (
                "(2 if(x < 0, 0, 3 x) + 1) / (if(x < 0, 0, x) + i)",
                "intersect((2 if(x < 0, 0, 3 x) + 1) / (if(x < 0, 0, x) + i), 6 + (1 - 6 i) / (if(x < 0, 0, x) + i))",
            ),
            (
                "(x if(x < 0, 0, 1) + 3) / (if(x < 0, 0, x) + i)",
                "intersect((x if(x < 0, 0, 1) + 3) / (if(x < 0, 0, x) + i), 1 + (3 - i) / (if(x < 0, 0, x) + i))",
            ),
            (
                "(if(x < 0, 0, 2) + 3) / (if(x < 0, 0, 1) + i)",
                "intersect((if(x < 0, 0, 2) + 3) / (if(x < 0, 0, 1) + i), 2 + (3 - 2 i) / (if(x < 0, 0, 1) + i))",
            ),
            (
                "(if(x < 0, 0, 2 x) + 3) / (if(x < 0, 0, x) + i)",
                "intersect((if(x < 0, 0, 2 x) + 3) / (if(x < 0, 0, x) + i), 2 + (3 - 2 i) / (if(x < 0, 0, x) + i))",
            ),
            (
                "(2 if(x < 0, x + i y, 0) + 1) / if(x < 0, x + i y, 0)",
                "intersect((2 if(x < 0, x + i y, 0) + 1) / if(x < 0, x + i y, 0), 2 + 1 / if(x < 0, x + i y, 0))",
            ),
            (
                "(sin(x + e) + i y + 1) / (sin(x + e) + i y)",
                "intersect((sin(x + e) + i y + 1) / (sin(x + e) + i y), 1 + 1 / (sin(x + e) + i y))",
            ),
        ] {
            let mut actual = rewrite(input, true);
            let mut expected = rewrite(expected, false);
            for e in [&mut actual, &mut expected] {
                ExpandComplexFunctions::default().visit_expr_mut(e);
                simplify(e);
            }
            assert_eq!(actual, expected, "{input}");
        }

        // Terms and factors without variables are constants, which are kept symbolic,
        // even if their values consist of multiple intervals.
        for input in [
            "(x + i y + e) / (x + i y)",
            "(e (x + i y) + 1) / (x + i y)",
            "(x + i y + 1) / (log(2) (x + i y))",
            "(x + i y + floor(sin(1)/sin(1))) / (x + i y)",
            "(x + y + 1) / (-e x - e y + 1)",
        ] {
            let e = rewrite(input, true);
            assert!(
                format!("{}", e.dump_short()).contains("Intersect"),
                "{input}"
            );
        }

        // Not rewritten, since the coefficient of x in the denominator can be zero,
        // as it is in fact.
        let e = rewrite("(x + 1) / ((log(e^2) - 2) x + 1)", true);
        assert!(!format!("{}", e.dump_short()).contains("Intersect"));

        // Not rewritten, since distinct constants can have the same enclosure.
        let e = rewrite(
            "(sin(x + cos(10^-20)) + i y) / (sin(x + cos(2 10^-20)) + i y)",
            true,
        );
        assert!(!format!("{}", e.dump_short()).contains("Intersect"));

        // The same, where z has been transformed by `RewriteFractions` itself.
        let z = "((x + i y + 1) / (x + i y))";
        let e = rewrite(&format!("({z}^2 + 1) / {z}^2"), true);
        assert!(
            matches!(&e, binary!(BinaryOp::Intersect, _, _)),
            "{}",
            e.dump_short()
        );
    }

    #[test]
    fn expand_abs() {
        let ctx = Context::new().def("complex", Def::binary(BinaryOp::Complex));
        let expand = |input| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            super::expand_complex_functions(&mut e);
            simplify(&mut e);
            e
        };
        let test =
            |input, expected| assert_eq!(format!("{}", expand(input).dump_short()), expected);
        let test_same = |input, expected| assert_eq!(expand(input), expand(expected));
        let test_value = |input, expected: &[f64]| {
            let x = expand(input).eval().unwrap().clone();
            let x = x.interval();
            assert_eq!(x.len(), expected.len(), "{input}");
            for (x, &y) in x.iter().zip(expected) {
                assert!(x.x.contains(y) && x.x.wid() < 1e-15, "{input}: {:?}", x.x);
            }
        };

        test_same("|(x + i y)^-1|", "|x + i y|^-1");
        test_same("|1 / (x + i y)^2|", "|x + i y|^-2");
        test_same("|(x + i y)^(-1/2)|", "|x + i y|^(-1/2)");
        test("|x / (x + i y)|", "(Times (Abs x) (Pow (Hypot x y) -1))");
        test(
            "|(x + i y + 1) / (x + i y)|",
            "(Intersect (Times (Pow (Hypot x y) -1) (Hypot (Plus 1 x) y)) (Hypot (Plus 1 (ReRecip x y)) (Times -1 (ReRecip y x))))",
        );
        // The fraction inside exp is transformed in both forms.
        test(
            "|exp(x / (x + 1)) / (x + i y)|",
            "(Times (Exp (Intersect (Times x (Pow (Plus 1 x) -1)) (Plus 1 (Times -1 (Pow (Plus 1 x) -1))))) (Pow (Hypot x y) -1))",
        );
        test("|x / y|", "(Abs (Times x (Pow y -1)))");
        // |v + c| is bounded by [||v| − |c||, |v| + |c|], where v has no x or y and c is constant.
        test(
            "|i t + 1|",
            "(Intersect (Hypot 1 t) (Intersect (Plus @ (Abs t)) (Plus 1 (Times @ (Abs t)))))",
        );
        test("|x + i y + 1|", "(Hypot (Plus 1 x) y)");
        test_same("|(x + i y)^3|", "|x + i y|^3");
        test_same("|sqrt(x + i y)|", "sqrt(|x + i y|)");
        test_same("|(x + i y)^x|", "|x + i y|^x");
        test_same("|((x + i y) (x - i y))^x|", "(|x + i y| |x - i y|)^x");
        test_same("|x exp(i x)|", "|x|");
        test_same("|x e^(i x)|", "|x|");
        test_same("|2^(x + i y)|", "2^x");
        test_same("|exp(x + i y)|", "exp(x)");
        // The domain of the imaginary part is preserved.
        test_same("|exp(complex(x, sqrt(y)))|", "exp(x + 0 sqrt(y))");
        test_same("|sgn(x + i y)|", "sgn(|x + i y|)");
        test_same("|(x + i)^3 / (x + 2)|", "|x + i|^3 |1 / (x + 2)|");
        test_same(
            "|if(x < 0, x + i y, 1 + i x)|",
            "if(x < 0, |x + i y|, |1 + i x|)",
        );

        test_value("|(3 + 4 i)^-1|", &[0.2]);
        test_value("|2 i / (3 + 4 i)|", &[0.4]);
        test_value("|2^600 / (3 2^600 + 4 2^600 i)|", &[0.2]);
        test_value("|2^-600 / (3 2^-600 + 4 2^-600 i)|", &[0.2]);
        test_value("|(0 + 0 i)^-1|", &[]);
        test_value("|1 / (0 + 0 i)|", &[]);
        test_value("|(3 + 4 i)^3|", &[125.0]);
        test_value("|sgn(3 + 4 i)|", &[1.0]);
        test_value("|sgn(0 + 0 i)|", &[0.0]);
    }

    #[test]
    fn rewrite_rational_functions() {
        use inari::{interval, Interval};

        let transform = |input: &str| {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            NormalizePowers::default().visit_expr_mut(&mut e);
            let mut v = ExpandComplexFunctions::default();
            RewriteFractions::new(&mut v).visit_expr_mut(&mut e);
            RewriteRationalFunctions::new(&mut v).visit_expr_mut(&mut e);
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
        // Non-integer powers.
        assert!(rewritten("sqrt(t)/(t + 1)"));
        assert!(rewritten("t^(4/3)/(t^2 + 1)"));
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
        // Not a parameter.
        assert!(!rewritten("x/(x + 1)"));
        // Combinations s of two parameters.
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
        // Real sums are not combinations.
        assert!(!rewritten("t/(t + n)"));
        assert!(!rewritten("(t + n)/((t + n)^2 + 1)"));
        // b_q = (5/4 - 3σ/4)^3, which is tested factor by factor.
        assert!(rewritten("sqrt(t + i n)/((t/2 + 2i n)^3 + 1)"));
        // b_q = (1 - i)/2 + (1 + i) σ/2 vanishes at σ = i.
        assert!(!rewritten("(t + i n)^2/(t + n + 1)"));
        // Non-integer powers, whose bases must be s itself.
        assert!(rewritten("(t + i n)^(1/2)/(t + i n + 1)"));
        assert!(rewritten("(t + i n)^(-1/3) (t + i n)^2/(t + i n + 1)"));
        // s = 2t + 2i n, the terms with parameters of the first affine sum.
        assert!(rewritten("sqrt(2t + 2i n)/(t + i n + 1)"));
        assert!(rewritten("sqrt(t + i pi n)/(t + i pi n + 1)"));
        assert!(!rewritten("sqrt(t + i n + 1)/(t + i n + 2)"));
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
        // The operands that depend only on the same parameter are transformed together.
        assert_eq!(rewritten_count("exp(i t) n/(n^2 + i)"), 1);
        assert_eq!(rewritten_count("exp(i t) n (n + 1)/(n^3 + i)"), 1);
        assert_eq!(rewritten_count("t/(t^2 + 1) + n/(n^2 + 1) + x"), 2);
        // The other operands are visited one by one.
        assert_eq!(rewritten_count("t/(t^2 + 1) + n t"), 1);
        assert_eq!(rewritten_count("t/(t^9 + 1) + t/(t^9 + 2)"), 2);
        assert_eq!(rewritten_count("t/(t^2 + 1) + sqrt(t)"), 1);
        assert_eq!(rewritten_count("cos(t/(t^2 + 1)) + 1/t"), 1);
        // The terms are transformed with different combinations.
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
            super::expand_complex_functions(&mut e);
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

        // The same for affine combinations s of t and n, where n is fixed, over t ∈ [40, ∞],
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
                    super::expand_complex_functions(&mut y);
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

    #[test]
    fn simplify_pow() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        // x^(1/3) is undefined for x < 0.
        test("0 x^(1/3)", "(Times 0 (Pow x @))");
        test("x^(1/3) - x^(1/3)", "(Times 0 (Pow x @))");
        // x^0 is undefined at x = 0.
        test("0 x^0", "(Times 0 (Pow x 0))");
        test("x x^0", "(UndefinedFor(At0) x)");
        test("x^0 x^2", "(Pow (UndefinedFor(At0) x) 2)");
        // x^m x^n → x^(m + n) /; m, n ∈ ℤ, which is undefined at x = 0 if x^m x^n is.
        test("x^2/x", "(UndefinedFor(At0) x)");
        test("x x^-2", "(Pow x -1)");
        test("x^2 x^-1 x^-1", "(Pow x 0)");
        test("(x^2/x)^2 / x", "(UndefinedFor(At0) x)");
        // x^a x^b → x^(a + b) /; a, b ∈ ℚ, which is undefined for x < 0 if a ∉ ℤ or b ∉ ℤ.
        test("sqrt(x) sqrt(x)", "(UndefinedFor(Below0) x)");
        test("x^(1/3) x^(2/3)", "(UndefinedFor(Below0) x)");
        test("x^(3/2)/x", "(Pow (UndefinedFor(AtOrBelow0) x) 0.5)");
        test("x/sqrt(x)", "(Pow (UndefinedFor(AtOrBelow0) x) 0.5)");
        test("sqrt(x)/sqrt(x)", "(Pow (UndefinedFor(Below0) x) 0)");
        test("sqrt(2) sqrt(2) x", "(Times 2 x)");
        test("sqrt(2) sqrt(2) x - 2 x", "0");
        test("sqrt(e) sqrt(e)", "E");
        test("2 sqrt(2) - sqrt(2)", "(Pow 2 0.5)");
        // Fractional powers of a constant are collected as bases,
        // and then reduced to integer powers of the constant if possible.
        test("2/sqrt(2)", "(Times 2 (Pow (Pow 2 0.5) -1))");
        test("sqrt(2)^2", "2");
        test("sqrt(2) sqrt(2)/sqrt(2)", "(Pow 2 0.5)");
        // Powers of the same base are collected even if they are not adjacent.
        test("sqrt(2) sqrt(3)/sqrt(2)", "(Pow 3 0.5)");
        test("x^(1/3) x^(1/2) x^(2/3)", "(Pow x 1.5)");
        test("sqrt(2)^3 - sqrt(2) sqrt(2) sqrt(2)", "0");
        test("(2^(1/3))^2 (2^(1/3))^2 - 2^(1/3) (2^(1/3))^3", "0");
        test("2^(1/3) 2^(2/3) x", "(Times (Pow 2 @) (Pow 2 @) x)");
        test("2^(3/2)/2^(3/2) x", "x");
        test("sqrt(2)^3 sqrt(2)^-1 sqrt(2)^-2 x", "x");
        test("e^(1/3) e^100", "(Times (Pow E @) (Pow E 100))");
        test("2^(1/3) 2^(1/3)", "(Pow (Pow 2 @) 2)");
        test("2^(1/3) 2^(1/3) 2^(1/3) x", "(Times 2 x)");
        // Fractional powers of complex values are regarded as bases.
        test("i^(1/2) i^(1/2)", "(Pow (Pow (Complex 0 1) 0.5) 2)");
        test(
            "sqrt(i x) sqrt(i x)",
            "(Pow (Pow (Times x (Complex 0 1)) 0.5) 2)",
        );
        // x^(p/q) is evaluated as x^n (x^(1/q))^r, where p = n q + r and |r| < q;
        // see `PostTransform`.
        test("x sqrt(x)", "(Pow x 1.5)");
        test("sqrt(x)^2 sqrt(x) - sqrt(x)^3", "(Times 0 (Pow x 1.5))");
        test("x^(1/3) x^100", "(Pow x @)");
        test(
            "(x^(1/6))^2 (x^(1/6))^3 - (x^(1/6))^5",
            "(Times 0 (Pow x @))",
        );
        test("x (x^(2/3))^(-1) (x^(-1))^2 / sqrt(x)", "(Pow x @)");
        // The denominator of 1/65537 + 1/65539 does not fit in u32.
        test("x^(1/65537) x^(1/65539)", "(Times (Pow x @) (Pow x @))");
        test("0 x^^0", "(Times 0 (PowRational x 0))");
        test("0 x^^(-1/3)", "(Times 0 (PowRational x @))");
        test("0 x^^(1/3)", "0");
        test("0 x^3", "0");
        // (x^m)^n → x^(m n) /; m, n ∈ ℤ.
        test("((x^2)^3)^4", "(Pow x 24)");
        test("(x^2)^-1", "(Pow x -2)");
        test("(x^-1)^2", "(Pow x -2)");
        test("(x^0)^2", "(Pow x 0)");
        test("(e^-1)^-1", "E");
        test("(e^2)^3 e^-6 x", "x");
        // (x^-1)^-1 is undefined at x = 0, whereas x is not.
        test("(x^-1)^-1", "(UndefinedFor(At0) x)");
        // (x^a)^n → x^(a n) /; a ∈ ℚ, n ∈ ℤ, which is undefined for x < 0 if a ∉ ℤ.
        test("sqrt(x)^-1", "(Pow x -0.5)");
        test("(x^(1/3))^3", "(UndefinedFor(Below0) x)");
        test("(sqrt(i x))^2", "(Pow (Pow (Times x (Complex 0 1)) 0.5) 2)");
        test(
            "((log(e^2) - 2)^-1)^-1",
            "(UndefinedFor(At0) (Plus -2 (Ln (Pow E 2))))",
        );
        test("(x^(1/2))^2", "(UndefinedFor(Below0) x)");
        // ¬(y^a < 0) if a ∉ ℤ or a is even, and ¬(y^^(p/q) < 0) if p or q is even.
        // The same holds for |y|, exp(y), and powers and products of such expressions.
        test("sqrt(sqrt(x))^4", "(UndefinedFor(Below0) x)");
        test("sqrt(x^2)^2", "(Pow x 2)");
        test("sqrt(abs(x))^2", "(Abs x)");
        test("sqrt(exp(x))^2", "(Exp x)");
        test("sqrt(2^x)^2", "(Pow 2 x)");
        test("sqrt(2 abs(x) y^2)^2", "(Times 2 (Pow y 2) (Abs x))");
        test(
            "sqrt(-2 abs(x))^2",
            "(UndefinedFor(Below0) (Times -2 (Abs x)))",
        );
        test("sqrt(x^3)^2", "(UndefinedFor(Below0) (Pow x 3))");
        test("sqrt(x^^(2/3))^2", "(PowRational x @)");
        test(
            "sqrt(x^^(1/3))^2",
            "(UndefinedFor(Below0) (PowRational x @))",
        );
        // 3^34 is not exactly representable in f64, whereas 3^33 is.
        test("(x^3)^5559060566555523", "(Pow (Pow x 3) 5559060566555523)");
        // The same for x^m x^n → x^(m + n): 2^53 + 1 = 2^52 + (2^52 + 1).
        test(
            "x^4503599627370496 x^4503599627370497",
            "(Times (Pow x 4503599627370496) (Pow x 4503599627370497))",
        );
        // (x y …)^n → x^n y^n … only if x y … is constant and n ∈ ℤ.
        test("(2 e)^-1 2 e x", "x");
        test("(-e)^-1 (-e) x", "x");
        test("x/(2 e) + x e^-1/2 - x/e", "0");
        test("(2 e)^2", "(Times 4 (Pow E 2))");
        test("(2 e^-1)^-1 2 e^-1 x", "x");
        test("(exp(1)/exp(1))^3 x", "x");
        test("(2 e)^(1/2)", "(Pow (Times 2 E) 0.5)");
        test("(2 x)^-1", "(Pow (Times 2 x) -1)");
        // (e^-1)^-1000 overflows, whereas (2 e^-1)^-1000 does not.
        test("(2 e^-1)^-1000", "(Pow (Times 2 (Pow E -1)) -1000)");
    }

    #[test]
    fn simplify_undefined() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            NormalizeRelationalExprs::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        // Any relation with ¿ is false.
        test("log(-abs(x)) = y", "False");
        test("log((-abs(x))^2 (-abs(x))^-1) = y", "False");
        test("log((-abs(x))^3) = y", "False");
        test("log((-abs(x))^^(1/3)) = y", "False");
        test("log(-x^2) = y", "False");
        test("log(-2 abs(x) y^2) = y", "False");
        test(
            "log(-x) = y",
            "(Eq (Plus (Times -1 y) (Ln (Times -1 x))) 0)",
        );
        test("log(2, -abs(x)) = y", "False");
        test("log(-abs(x), 2) = y", "False");
        // Complex logarithms.
        test("log(i, -1)", "(Log (Complex 0 1) -1)");
        test("log(-1, i)", "(Log -1 (Complex 0 1))");
        test("(-abs(x))^(-1/2) = y", "False");
        // Defined at x = 0.
        test(
            "(-abs(x))^(1/2) = y",
            "(Eq (Plus (Times -1 y) (Pow (Times -1 (Abs x)) 0.5)) 0)",
        );
        test("(-abs(x))^^(-1/2) = y", "False");
        // Defined for x ≠ 0.
        test(
            "(-abs(x))^^(-1/3) = y",
            "(Eq (Plus (Times -1 y) (PowRational (Times -1 (Abs x)) @)) 0)",
        );
        test("sqrt(-1) + x = y", "False");
        test("max(sqrt(-1), x) = y", "False");
        // The value is x for x ≥ 0.
        test(
            "if(x < 0, sqrt(-1), x) = y",
            "(Eq (Plus (Times -1 y) (IfThenElse (Boole (Lt x 0)) @ x)) 0)",
        );
        test("log(-abs(x)) = y || x = y", "(Eq (Plus x (Times -1 y)) 0)");
        test("log(-abs(x)) = y && x = y", "False");
        test("log(-abs(x)) < y", "False");
        test("x < log(-abs(x))", "False");
        test("¬(log(-abs(x)) < y)", "True");
        test(
            "¬(log(-abs(x)) < y) && x = y",
            "(Eq (Plus x (Times -1 y)) 0)",
        );
    }

    #[test]
    fn post_transform_pow() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            FoldSymbolicConstants::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            PostTransform::default().visit_expr_mut(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("x^(1/3)", "(Rootn (UndefinedFor(Below0) x) 3)");
        test("x^(-2/3)", "(Pown (Rootn (UndefinedFor(Below0) x) 3) -2)");
        // x^(p/q) → x^n (x^(1/q))^r, where p = n q + r and |r| < q.
        test("x^(3/2)", "(Mul (UndefinedFor(Below0) x) (Sqrt x))");
        test("x^1.5", "(Mul (UndefinedFor(Below0) x) (Sqrt x))");
        test(
            "x^(-7/3)",
            "(Recip (Mul (Sqr (UndefinedFor(Below0) x)) (Rootn (UndefinedFor(Below0) x) 3)))",
        );
        // Only a leaf is split, as x is duplicated.
        test("(x - 1)^(5/2)", "(Pown (Sqrt (Add -1 x)) 5)");
        test("x^0.25", "(Rootn x 4)");
        test("x^5000000001", "(Pow x 5000000001)");
        test(
            "x^(5000000002/3)",
            "(Mul (Pown (UndefinedFor(Below0) x) 1666666667) (Rootn (UndefinedFor(Below0) x) 3))",
        );
        test("x^^(5000000002/3)", "(Pow (Rootn x 3) 5000000002)");
        test("x^^pi", "(Pow x @)");
        test("x^^(-pi/2)", "(Pow x @)");
        test("x^^sqrt(2)", "(PowRational x @)");
        // 1/10^10, 1/5^14 and 2/5^14, whose denominators exceed `u32::MAX`.
        test("x^^0.0000000001", "(Pow x @)");
        test("x^^0.00000000016384", "(PowRational x @)");
        test("x^^0.00000000032768", "(Pow (Abs x) @)");
    }
}
