use crate::{
    ast::{BinaryOp, Expr, NaryOp, UndefinedDomain},
    binary, bool_constant, constant, nary, nullary, pown, quaternary,
    real::Real,
    rootn, ternary, unary, var,
    visit::{monomial, strip_undefined_for, traverse_expr_mut, VisitCache, VisitMut},
};
use std::{cmp::Ordering, sync::LazyLock};

/// Sorts the operands of commutative n-ary operations in the order of [`cmp_terms`].
/// Returns `true` if `e` is modified.
pub(super) fn sort_terms(e: &mut Expr) -> bool {
    let mut v = SortTerms::default();
    v.visit_expr_mut(e);
    v.modified
}

#[derive(Default)]
struct SortTerms {
    modified: bool,
    cache: VisitCache,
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

/// Compares terms in an order that mostly follows the canonical order of Wolfram Language.
///
/// Constants come first, ordered as in [`cmp_constants`]. The other terms c y₁ … yₖ x₁ … xₙ,
/// where c y₁ … yₖ is the coefficient as in [`monomial`], are ordered by x₁ … xₙ
/// and then by y₁ … yₖ, as in [`cmp_products`], and then by c, which is 1 if absent,
/// so that like terms, which differ only in their coefficients, are adjacent.
pub(crate) fn cmp_terms(x: &Expr, y: &Expr) -> Ordering {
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
///
/// [`simplify_product`]: crate::visit::transform::simplify_product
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
        let x = x.interval_set();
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
/// [`ExprKind::Rootn`] by the indices, binary, ternary, quaternary, and then n-ary operations,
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
        quaternary!(_, _, _, _, _) => 6,
        nary!(_, _) => 7,
        _ => 8,
    };
    match (x, y) {
        (bool_constant!(a), bool_constant!(b)) => a.cmp(b),
        (unary!(f, _), unary!(g, _)) => f.cmp(g),
        (pown!(_, m), pown!(_, n)) => m.cmp(n),
        (rootn!(_, m), rootn!(_, n)) => m.cmp(n),
        (binary!(f, _, _), binary!(g, _, _)) => f.cmp(g),
        (ternary!(f, _, _, _), ternary!(g, _, _, _)) => f.cmp(g),
        (quaternary!(f, _, _, _, _), quaternary!(g, _, _, _, _)) => f.cmp(g),
        (nary!(f, _), nary!(g, _)) => f.cmp(g),
        _ => kind(x).cmp(&kind(y)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        context::{Context, Def, VarProps},
        parse::parse_expr,
        visit::{flatten, fold_constant, pre_transform},
    };
    use rug::{Integer, Rational};

    #[test]
    fn sort_terms() {
        let ctx = Context::new().def(["z"], Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            fold_constant(&mut e);
            flatten(&mut e);
            fold_constant(&mut e);
            let input = format!("{}", e.dump_short());
            let modified = super::sort_terms(&mut e);
            let output = format!("{}", e.dump_short());
            assert_eq!(output, expected);
            assert_eq!(modified, input != output);
        };

        // An undefined constant, which is not folded here, since `fold_constant` would fold
        // the products and the sums that it is in.
        let test_undefined = |input, expected| {
            let ctx = Context::new().def(
                ["u"],
                Def::Constant {
                    body: Expr::undefined(),
                },
            );
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            flatten(&mut e);
            let input = format!("{}", e.dump_short());
            let modified = super::sort_terms(&mut e);
            let output = format!("{}", e.dump_short());
            assert_eq!(output, expected);
            assert_eq!(modified, input != output);
        };

        test("1 + x", "(Plus 1 x)");
        test("x + 1", "(Plus 1 x)");
        test("x + 2x", "(Plus x (Times 2 x))");
        test("2x + x", "(Plus x (Times 2 x))");
        test_undefined("x + u x", "(Plus x (Times ¿ x))");
        test_undefined("u x + x", "(Plus x (Times ¿ x))");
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
        assert_eq!(a.interval_set(), b.interval_set());
        assert_eq!(super::cmp_constants(&a, &b), Ordering::Less);
        // Rational numbers come before rational multiples of π.
        assert_eq!(
            super::cmp_constants(&Real::from(Rational::from(4)), &Real::pi()),
            Ordering::Less
        );
    }
}
