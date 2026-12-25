use crate::{
    ast::{BinaryOp, Expr, NaryOp, NullaryOp, UnaryOp},
    binary, bool_constant, constant, nary, nullary,
    visit::{traverse_expr_mut, VisitCache, VisitMut},
};
use std::mem::take;

/// Evaluates the subexpressions without variables that [`simplify`] keeps symbolic,
/// such as 1 + π, √2, and e, into constants, unless their values consist of multiple intervals.
/// Also combines the constant operands of each sum, product, maximum, or minimum into one,
/// which is placed first, since [`simplify`] does not combine exact constants, such as 1 and π,
/// into one that is not exact.
///
/// [`simplify`] keeps the subexpressions symbolic, so that they remain exact and like terms
/// that contain them can be collected, since structurally equal expressions that are not exact
/// can have different values; see [`Real::is_exact`].
///
/// [`Real::is_exact`]: crate::real::Real::is_exact
/// [`simplify`]: crate::visit::simplify
pub fn fold_symbolic_constants(e: &mut Expr) {
    FoldSymbolicConstants::default().visit_expr_mut(e);
}

#[derive(Default)]
struct FoldSymbolicConstants {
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
                && a.interval_set().len() <= 1 =>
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        context::Context,
        parse::parse_expr,
        real::Real,
        visit::{pre_transform, simplify},
    };
    use rug::Rational;

    #[test]
    fn fold_symbolic_constants() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            simplify(&mut e);
            super::fold_symbolic_constants(&mut e);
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
        pre_transform(&mut e);
        simplify(&mut e);
        super::fold_symbolic_constants(&mut e);
        let constant!(a) = &e else {
            panic!();
        };
        let expected = Real::from(Rational::from((123456789, 1000000000))).exp();
        assert_eq!(a.interval_set(), expected.interval_set());
    }
}
