use crate::{
    ast::{
        BinaryComplexOp, BinaryOp, Expr, NaryOp, NullaryOp, TernaryOp, UnaryOp, UndefinedDomain,
        ValueType,
    },
    binary, bool_constant, constant, nary,
    real::Real,
    ternary, unary,
    visit::{
        is_atomic_fractional_power, is_structurally_nonnegative, is_structurally_nonpositive,
        make_power, monomial, rational_power, rational_power_raw, split_coefficient, transform_vec,
        traverse_expr_mut, VisitCache, VisitMut,
    },
};
use inari::Decoration;
use rug::Rational;
use std::{iter, mem::take};

/// Applies the rules of [`simplify`] other than flattening, sorting, and constant folding.
/// Returns `true` if `e` is modified.
///
/// [`simplify`]: crate::visit::simplify
pub(super) fn transform(e: &mut Expr) -> bool {
    let mut v = Transform::default();
    v.visit_expr_mut(e);
    v.modified
}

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
            unary!(Cos | Cot | Sin | Tan, _) => simplify_trig_argument(e),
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
            binary!(
                Im2(BinaryComplexOp::Sqrt) | Re2(BinaryComplexOp::Sqrt),
                _,
                _
            ) => simplify_sqrt_part(e),
            binary!(Intersect, x, y) if x == y => {
                // intersect(x, x) → x
                *e = x.clone();
                true
            }
            binary!(
                JacobiCD
                    | JacobiCN
                    | JacobiCS
                    | JacobiDC
                    | JacobiDN
                    | JacobiDS
                    | JacobiSC
                    | JacobiSD
                    | JacobiSN,
                _,
                _
            ) => simplify_jacobi(e),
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

/// Reduces the constant term of the argument of `e`, which is cos, cot, sin, or tan,
/// if it is a rational multiple of π. Returns `true` if `e` is modified.
fn simplify_trig_argument(e: &mut Expr) -> bool {
    use {NaryOp::*, UnaryOp::*};
    let unary!(op @ (Cos | Cot | Sin | Tan), x) = e else {
        unreachable!()
    };
    match x {
        nary!(Plus, xs) => {
            if let [constant!(a), ..] = &mut xs[..] {
                if a.rational_pi().is_some() {
                    // a + x… → (a mod p) + x…, where p is the period of `op`.
                    let a_reduced = match op {
                        Cos | Sin => a.clone().modulo(Real::tau()),
                        Cot | Tan => a.clone().modulo(Real::pi()),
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
            // See `flatten_atomic_powers` for the case where y^a is regarded as a base.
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

/// Transforms `e`, which is a Jacobi elliptic function pq(u | m), into its closed form
/// if m is 0 or 1 (DLMF Tables 22.5.3 and 22.5.4). Returns `true` if `e` is modified.
fn simplify_jacobi(e: &mut Expr) -> bool {
    use {BinaryOp::*, UnaryOp::*};
    let binary!(op, u, constant!(m)) = &*e else {
        return false;
    };
    let f = |op| Expr::unary(op, u.clone());
    *e = match m.to_f64() {
        Some(0.0) => match op {
            // cd(u | 0), cn(u | 0) → cos(u)
            JacobiCD | JacobiCN => f(Cos),
            // cs(u | 0) → cot(u)
            JacobiCS => f(Cot),
            // dc(u | 0) → cos(u)^-1
            JacobiDC => Expr::reciprocal(f(Cos)),
            // dn(u | 0) → 1 /; u is totally defined
            JacobiDN if u.totally_defined => Expr::one(),
            // ds(u | 0) → sin(u)^-1
            JacobiDS => Expr::reciprocal(f(Sin)),
            // sc(u | 0) → tan(u)
            JacobiSC => f(Tan),
            // sd(u | 0), sn(u | 0) → sin(u)
            JacobiSD | JacobiSN => f(Sin),
            _ => return false,
        },
        Some(1.0) => match op {
            // cd(u | 1), dc(u | 1) → 1 /; u is totally defined
            JacobiCD | JacobiDC if u.totally_defined => Expr::one(),
            // cn(u | 1), dn(u | 1) → cosh(u)^-1
            JacobiCN | JacobiDN => Expr::reciprocal(f(Cosh)),
            // cs(u | 1), ds(u | 1) → sinh(u)^-1
            JacobiCS | JacobiDS => Expr::reciprocal(f(Sinh)),
            // sc(u | 1), sd(u | 1) → sinh(u)
            JacobiSC | JacobiSD => f(Sinh),
            // sn(u | 1) → tanh(u)
            JacobiSN => f(Tanh),
            _ => return false,
        },
        _ => return false,
    };
    true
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
    *e = Expr::binary(ReRecip, a, b).over(u);
    true
}

/// Transforms `e`, which is Re(√(x + i y)) or Im(√(x + i y)), if x and y are proportional
/// and have variables. Returns `true` if `e` is modified.
fn simplify_sqrt_part(e: &mut Expr) -> bool {
    use {BinaryOp::*, NaryOp::*};
    let binary!(op, x, y) = e else { unreachable!() };
    let (a, u) = split_coefficient(x.clone());
    let (b, v) = split_coefficient(y.clone());
    // See `simplify_sum` for why u must be exact.
    if u != v || u.constant || !u.exact {
        return false;
    }
    // f(a u, b u) → f(a, b) √max(u, 0) + f(-a, -b) √max(-u, 0)
    // For unbounded u > 0, the former can be enclosed by a range containing 0,
    // since a u and b u vary independently in it, whereas the latter is not.
    let term = |a, b, u| {
        Expr::product(vec![
            Expr::binary(*op, a, b),
            Expr::binary(
                Pow,
                Expr::nary(MaxN, vec![u, Expr::zero()]),
                Expr::constant(Rational::from((1, 2)).into()),
            ),
        ])
    };
    *e = Expr::sum(vec![
        term(a.clone(), b.clone(), u.clone()),
        term(Expr::negative(a), Expr::negative(b), Expr::negative(u)),
    ]);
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
pub(super) fn simplify_sum(e: &mut Expr) -> bool {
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
pub(super) fn simplify_product(e: &mut Expr) -> bool {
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

/// Returns the product of `x` and `y` as a single factor if one of the following rules applies:
///
/// - x^a x^b /; a, b ∈ ℚ ∧ (a, b ∈ ℤ ∨ x ∈ ℝ) → x^(a + b),
///   where x^(a + b) is made undefined wherever x^a x^b is,
///   i.e., for x < 0 if a ∉ ℤ or b ∉ ℤ, and at x = 0 if a ≤ 0 or b ≤ 0,
///   e.g., x^2 x^-1 → UndefinedFor(At0)(x) and x^(1/2) x^(1/2) → UndefinedFor(Below0)(x);
///   see [`make_power`].
///   UndefinedFor(u)(x)^a is regarded as x^a that is also undefined wherever u says,
///   and a factor x that is not a rational power counts as x^1.
///   Some fractional powers are regarded as bases; see [`is_atomic_fractional_power`].
///   Powers are collected only if the base is exact; see [`simplify_sum`].
/// - (a π) (b π)^-1 /; a, b ∈ ℚ → a / b.
///   a b^-1 needs no such rule, since `fold_constant` evaluates b^-1, whose value is exact.
fn collect_powers(x: &Expr, y: &Expr) -> Option<Expr> {
    if let (constant!(a), binary!(BinaryOp::Pow, constant!(b), constant!(n))) = (x, y) {
        if a.rational_pi().is_some() && b.rational_pi().is_some() && n.to_f64() == Some(-1.0) {
            return Some(Expr::constant(a.clone() / b.clone()));
        }
    }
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

/// Returns `true` if `x` is constant and its value is certainly defined and within
/// the normal range of [`f64`], i.e., [`f64::MIN_POSITIVE`] ≤ |x| ≤ [`f64::MAX`].
fn is_certainly_normal(x: &Expr) -> bool {
    x.constant
        && x.eval().is_some_and(|a| {
            let a = a.interval_set();
            a.decoration() >= Decoration::Def
                && a.iter()
                    .all(|a| a.x.mig() >= f64::MIN_POSITIVE && a.x.mag() <= f64::MAX)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        context::Context,
        parse::parse_expr,
        visit::{
            expand_boole, flatten, fold_constant, fold_symbolic_constants, parametrize,
            pre_transform, simplify, substitute,
        },
    };

    #[test]
    fn transform() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            expand_boole(&mut e);
            flatten(&mut e);
            fold_constant(&mut e);
            flatten(&mut e);
            let input = format!("{}", e.dump_short());
            let modified = super::transform(&mut e);
            fold_constant(&mut e);
            flatten(&mut e);
            let output = format!("{}", e.dump_short());
            assert_eq!(output, expected);
            assert_eq!(modified, input != output);
        }

        fn test_folded(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            fold_symbolic_constants(&mut e);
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

        test("cd(x, 0)", "(Cos x)");
        test("cn(x, 0)", "(Cos x)");
        test("cs(x, 0)", "(Cot x)");
        test("dc(x, 0)", "(Pow (Cos x) -1)");
        test("dn(x, 0)", "1");
        test("dn(sqrt(x), 0)", "(JacobiDN (Pow x 0.5) 0)");
        test("ds(x, 0)", "(Pow (Sin x) -1)");
        test("sc(x, 0)", "(Tan x)");
        test("sd(x, 0)", "(Sin x)");
        test("sn(x, 0)", "(Sin x)");
        test("cd(x, 1)", "1");
        test("cd(sqrt(x), 1)", "(JacobiCD (Pow x 0.5) 1)");
        test("cn(x, 1)", "(Pow (Cosh x) -1)");
        test("cs(x, 1)", "(Pow (Sinh x) -1)");
        test("dc(x, 1)", "1");
        test("dn(x, 1)", "(Pow (Cosh x) -1)");
        test("ds(x, 1)", "(Pow (Sinh x) -1)");
        test("sc(x, 1)", "(Sinh x)");
        test("sd(x, 1)", "(Sinh x)");
        test("sn(x, 1)", "(Tanh x)");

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
            pre_transform(&mut e);
            if simplified {
                simplify(&mut e);
            }
            parametrize(&mut e, &["x"]);
            substitute(&mut e, &[x]);
            simplify(&mut e);
            let y = e.eval().unwrap();
            y.interval_set()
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
    fn simplify_abs() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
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
            pre_transform(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }
        fn test_folded(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            fold_symbolic_constants(&mut e);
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
    fn simplify_pow() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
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
        test("6 π/(3 π) x", "(Times 2 x)");
        // Fractional powers of a constant are collected as bases,
        // and then reduced to integer powers of the constant if possible.
        test("2/sqrt(2)", "(Times 2 (Pow (Pow 2 0.5) -1))");
        test("sqrt(2)^2", "2");
        test("sqrt(2) sqrt(2)/sqrt(2)", "(Pow 2 0.5)");
        test("(sqrt(2) sqrt(3))^2/sqrt(2)", "(Times 3 (Pow 2 0.5))");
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
        // see `post_transform`.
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
}
