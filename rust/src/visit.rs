use crate::{
    ast::{
        BinaryOp, Expr, JacobiLetter, NaryOp, QuaternaryOp, TernaryOp, UnaryOp, UndefinedDomain,
        ValueType,
    },
    binary, bool_constant, constant, error, nary, nullary,
    ops::StoreIndex,
    pown, quaternary,
    real::Real,
    rootn, ternary, unary, uninit, var,
    vars::VarSet,
};
use inari::Decoration;
use rug::Rational;
use std::{collections::HashMap, marker::Sized, mem::take, ops::Mul, slice};

mod collect_static;
mod expand_boole;
mod expand_complex_functions;
mod factor_integer_params;
mod flatten;
mod flatten_atomic_powers;
mod fold_constant;
mod fold_symbolic_constants;
mod fuse_mul_add;
mod horner_form;
mod mod_eq_transform;
mod normalize_not_exprs;
mod normalize_powers;
mod normalize_relational_exprs;
mod post_transform;
mod pre_transform;
mod rewrite_fractions;
mod rewrite_rational_functions;
mod sort_terms;
mod sub_div_transform;
mod transform;

pub use collect_static::{AssignSite, CollectRealExprs, CollectStatic};
pub use expand_boole::expand_boole;
pub(crate) use expand_complex_functions::ExpandComplexFunctions;
pub use factor_integer_params::factor_integer_params;
use flatten::flatten;
use flatten_atomic_powers::flatten_atomic_powers;
use fold_constant::fold_constant;
pub use fold_symbolic_constants::fold_symbolic_constants;
pub use fuse_mul_add::fuse_mul_add;
pub use horner_form::horner_form;
pub use mod_eq_transform::mod_eq_transform;
pub use normalize_not_exprs::normalize_not_exprs;
use normalize_powers::normalize_powers;
pub use normalize_relational_exprs::normalize_relational_exprs;
pub use post_transform::post_transform;
pub use pre_transform::pre_transform;
pub(crate) use rewrite_fractions::RewriteFractions;
use rewrite_rational_functions::rewrite_rational_functions;
pub(crate) use sort_terms::cmp_terms;
use sort_terms::sort_terms;
pub use sub_div_transform::sub_div_transform;
use transform::transform;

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
pub(crate) fn traverse_expr_mut<V: VisitMut>(v: &mut V, e: &mut Expr) {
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
        quaternary!(_, x, y, z, w) => {
            v.visit_expr_mut(x);
            v.visit_expr_mut(y);
            v.visit_expr_mut(z);
            v.visit_expr_mut(w);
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

/// Replaces the name of each [`ExprKind::Var`] that matches `params[i]` with `"#i"`.
///
/// [`ExprKind::Var`]: crate::ast::ExprKind::Var
pub fn parametrize(e: &mut Expr, params: &[&str]) {
    Parametrize::new(params).visit_expr_mut(e);
}

struct Parametrize<'a> {
    params: &'a [&'a str],
    cache: VisitCache,
}

impl<'a> Parametrize<'a> {
    fn new(params: &'a [&'a str]) -> Self {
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

/// Replaces each [`ExprKind::Var`] with name `"#i"` with `args[i]`.
///
/// [`ExprKind::Var`]: crate::ast::ExprKind::Var
pub fn substitute(e: &mut Expr, args: &[Expr]) {
    Substitute::new(args).visit_expr_mut(e);
}

struct Substitute<'a> {
    args: &'a [Expr],
    cache: VisitCache,
}

impl<'a> Substitute<'a> {
    fn new(args: &'a [Expr]) -> Self {
        Self {
            args,
            cache: VisitCache::default(),
        }
    }
}

impl<'a> VisitMut for Substitute<'a> {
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

/// Replaces each subexpression x of `e` with `rule(x)` if it is `Some`,
/// where the subexpressions of x have been replaced before x.
/// Returns `true` if any subexpression is replaced.
pub fn replace_all(e: &mut Expr, rule: impl FnMut(&Expr) -> Option<Expr>) -> bool {
    let mut v = ReplaceAll::new(rule);
    v.visit_expr_mut(e);
    v.modified
}

struct ReplaceAll<Rule>
where
    Rule: FnMut(&Expr) -> Option<Expr>,
{
    modified: bool,
    rule: Rule,
    cache: VisitCache,
}

impl<Rule> ReplaceAll<Rule>
where
    Rule: FnMut(&Expr) -> Option<Expr>,
{
    fn new(rule: Rule) -> Self {
        Self {
            modified: false,
            rule,
            cache: VisitCache::default(),
        }
    }
}

impl<Rule> VisitMut for ReplaceAll<Rule>
where
    Rule: FnMut(&Expr) -> Option<Expr>,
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
    replace_all(e, |e| {
        (!e.source_range.is_empty()).then(|| e.clone().with_source_range(0..0))
    });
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
    use {BinaryOp::*, NaryOp::*, QuaternaryOp::*, TernaryOp::*, UnaryOp::*};
    if x.constant {
        if let Some(a) = x.eval() {
            let a = a.interval_set();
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
        binary!(Abs2(_) | Hypot, _, _) => RangeSign::NONNEGATIVE,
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
        ternary!(Abs3(_), _, _, _) | quaternary!(Abs4(_), _, _, _, _) | nary!(Abs6(_), _) => {
            RangeSign::NONNEGATIVE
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

impl UndefinedDomain {
    /// Returns where x^a is undefined in addition to where x is, where x is real and a ∈ ℚ.
    fn of_power(a: &Rational) -> Self {
        Self {
            below_0: !a.is_integer(),
            at_0: *a <= 0,
        }
    }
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
/// see [`flatten_atomic_powers`]. For constant x, c^a c^b → c^(a + b) can be evaluated
/// less tightly, e.g., e^(1/3) e^100 → e^(301/3), and break like terms, e.g., 2 √2 → 2^(3/2),
/// which is not a like term of √2. For complex x, the domain of x^a is not described
/// by [`UndefinedDomain::of_power`].
///
/// [`flatten_atomic_powers`]: flatten_atomic_powers()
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
/// and the numerator is exactly representable in f64, since [`post_transform`] evaluates
/// x^(p/q) with integer powers of x^(1/q) and of x, such as (x^(1/q))^p,
/// which are evaluated with the enclosures of their exponents, which otherwise lose the parity.
///
/// [`post_transform`]: post_transform()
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

/// Transforms `e`, which is a Jacobi elliptic function pq(u | m), into its closed form
/// if m is 0 or 1 (DLMF Tables 22.5.3 and 22.5.4). Returns `true` if `e` is modified.
fn simplify_jacobi(e: &mut Expr) -> bool {
    use {JacobiLetter::*, UnaryOp::*};
    let binary!(BinaryOp::Jacobi(p, q), u, constant!(m)) = &*e else {
        return false;
    };
    let f = |op| Expr::unary(op, u.clone());
    *e = match m.to_f64() {
        Some(0.0) => match (p, q) {
            // cd(u | 0), cn(u | 0) → cos(u)
            (C, D | N) => f(Cos),
            // cs(u | 0) → cot(u)
            (C, S) => f(Cot),
            // dc(u | 0), nc(u | 0) → cos(u)^-1
            (D | N, C) => Expr::reciprocal(f(Cos)),
            // dn(u | 0), nd(u | 0) → 1, where u is totally defined
            (D, N) | (N, D) if u.totally_defined => Expr::one(),
            // ds(u | 0), ns(u | 0) → sin(u)^-1
            (D | N, S) => Expr::reciprocal(f(Sin)),
            // sc(u | 0) → tan(u)
            (S, C) => f(Tan),
            // sd(u | 0), sn(u | 0) → sin(u)
            (S, D | N) => f(Sin),
            _ => return false,
        },
        Some(1.0) => match (p, q) {
            // cd(u | 1), dc(u | 1) → 1, where u is totally defined
            (C, D) | (D, C) if u.totally_defined => Expr::one(),
            // cn(u | 1), dn(u | 1) → cosh(u)^-1
            (C | D, N) => Expr::reciprocal(f(Cosh)),
            // cs(u | 1), ds(u | 1) → sinh(u)^-1
            (C | D, S) => Expr::reciprocal(f(Sinh)),
            // nc(u | 1), nd(u | 1) → cosh(u)
            (N, C | D) => f(Cosh),
            // ns(u | 1) → coth(u)
            (N, S) => f(Coth),
            // sc(u | 1), sd(u | 1) → sinh(u)
            (S, C | D) => f(Sinh),
            // sn(u | 1) → tanh(u)
            (S, N) => f(Tanh),
            _ => return false,
        },
        _ => return false,
    };
    true
}

/// Expands complex-valued expressions into their real and imaginary parts
/// after applying the following transformations in order:
///
/// 1. [`normalize_powers`] folds the constant exponents of powers and rewrites the reciprocals of powers.
/// 2. [`RewriteFractions`] makes fractions tight where both the numerators and the denominators are large.
/// 3. [`rewrite_rational_functions`] makes rational functions of parameters tight for large values.
///
/// The magnitudes of complex-valued expressions, including those of the results of 2 and 3,
/// are transformed during the expansion; see [`ExpandComplexFunctions::abs`].
///
/// Precondition: [`pre_transform`] has been applied to the expression.
///
/// [`normalize_powers`]: normalize_powers()
/// [`pre_transform`]: pre_transform()
/// [`rewrite_rational_functions`]: rewrite_rational_functions()
pub fn expand_complex_functions(e: &mut Expr) {
    normalize_powers(e);
    let mut v = ExpandComplexFunctions::default();
    RewriteFractions::new(&mut v).visit_expr_mut(e);
    rewrite_rational_functions(e);
    v.visit_expr_mut(e);
}

pub fn find_unknown_type_expr(e: &Expr) -> Option<&Expr> {
    e.subexprs().find(|e| e.ty == ValueType::Unknown)
}

/// Finds an expression that requires Arb.
#[cfg(not(feature = "arb"))]
pub fn find_arb_only_expr(e: &Expr) -> Option<&Expr> {
    use crate::ast::{BinaryComplexOp, TernaryComplexOp};
    use {BinaryOp::*, QuaternaryOp::*, TernaryOp::*, UnaryOp::*};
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
                Abs2(_)
                    | BesselI
                    | BesselJ
                    | BesselK
                    | BesselY
                    | Beta
                    | EllipticEInc
                    | EllipticFInc
                    | EllipticPi
                    | ExpIntegralE
                    | GammaInc
                    | GammaIncLower
                    | GammaIncLowerRegularized
                    | GammaIncRegularized
                    | Im2(BinaryComplexOp::Chi
                        | BinaryComplexOp::Ci
                        | BinaryComplexOp::Ei
                        | BinaryComplexOp::EllipticE
                        | BinaryComplexOp::EllipticK
                        | BinaryComplexOp::Erf
                        | BinaryComplexOp::Erfc
                        | BinaryComplexOp::FresnelC
                        | BinaryComplexOp::FresnelS
                        | BinaryComplexOp::Gamma
                        | BinaryComplexOp::Li
                        | BinaryComplexOp::LnGamma
                        | BinaryComplexOp::RecipGamma
                        | BinaryComplexOp::Shi
                        | BinaryComplexOp::Sinc
                        | BinaryComplexOp::Zeta)
                    | InverseGammaIncLowerRegularized
                    | InverseGammaIncRegularized
                    | InverseJacobiCD
                    | InverseJacobiCN
                    | InverseJacobiDN
                    | InverseJacobiSC
                    | InverseJacobiSD
                    | InverseJacobiSN
                    | Jacobi(_, _)
                    | LambertW
                    | PolyGamma
                    | PolyLog
                    | Re2(BinaryComplexOp::Chi
                        | BinaryComplexOp::Ci
                        | BinaryComplexOp::Ei
                        | BinaryComplexOp::EllipticE
                        | BinaryComplexOp::EllipticK
                        | BinaryComplexOp::Erf
                        | BinaryComplexOp::Erfc
                        | BinaryComplexOp::FresnelC
                        | BinaryComplexOp::FresnelS
                        | BinaryComplexOp::Gamma
                        | BinaryComplexOp::Li
                        | BinaryComplexOp::LnGamma
                        | BinaryComplexOp::RecipGamma
                        | BinaryComplexOp::Shi
                        | BinaryComplexOp::Sinc
                        | BinaryComplexOp::Zeta),
                _,
                _
            ) | ternary!(
                Abs3(_)
                    | BetaInc
                    | BetaIncRegularized
                    | EllipticPiInc
                    | Im3(TernaryComplexOp::LambertW | TernaryComplexOp::PolyGamma)
                    | InverseBetaIncRegularized
                    | Re3(TernaryComplexOp::LambertW | TernaryComplexOp::PolyGamma),
                _,
                _,
                _
            ) | quaternary!(Abs4(_) | Im4(_) | Re4(_), _, _, _, _)
                | nary!(NaryOp::Abs6(_) | NaryOp::Im6(_) | NaryOp::Re6(_), _)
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
        pre_transform(&mut x);
        simplify(&mut x);
        x.eval().cloned()
    };
    let value = |x: &Expr| eval(x).and_then(|x| x.to_f64());
    let is_real_constant = |x: &Expr| {
        eval(x).is_some_and(|x| {
            let x = x.interval_set();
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
        binary!(PolyGamma, n, _) => match value(n) {
            // Arb's cost grows with n, e.g., to about 0.1 s per evaluation for n = 2^52.
            Some(n) if n >= 0.0 && n < (1u64 << 32) as f64 && n % 1.0 == 0.0 => None,
            _ => Some((n, "the order must be a nonnegative integer")),
        },
        binary!(PolyLog, n, _) => {
            // FLINT aborts if n does not fit in `slong`.
            if is_real_constant(n)
                && eval(n).is_some_and(|c| {
                    c.interval_set()
                        .iter()
                        .all(|c| c.x.mag() < (1u64 << 63) as f64)
                })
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
///   i.e., such a subexpression is kept symbolic; see [`fold_symbolic_constants`].
/// - Like terms in sums and powers of the same base in products are collected if they are exact;
///   see [`simplify_sum`] and [`simplify_product`].
///
/// The other rules are applied by [`transform`].
///
/// Precondition: [`pre_transform`] has been applied to the expression.
///
/// [`fold_symbolic_constants`]: fold_symbolic_constants()
/// [`pre_transform`]: pre_transform()
/// [`simplify_product`]: transform::simplify_product
/// [`simplify_sum`]: transform::simplify_sum
/// [`transform`]: transform()
pub fn simplify(e: &mut Expr) {
    loop {
        let mut modified = flatten(e);
        modified |= sort_terms(e);
        modified |= fold_constant(e);
        modified |= transform(e);
        // Powers of the same base must have been collected before `flatten_atomic_powers`.
        // Otherwise, (√2 √3)^2 (√2)^-1 would become 6 (√2)^-1 instead of 3 √2.
        if !modified && !flatten_atomic_powers(e) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{context::Context, parse::parse_expr};

    #[test]
    fn simplify_undefined() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            normalize_relational_exprs(&mut e);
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
            "(Eq (Plus (Times -1 y) (IfThenElse (Boole (Lt x 0)) ¿ x)) 0)",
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
}
