use crate::{
    ast::{Expr, NaryOp},
    constant, nary, var,
    vars::VarType,
    visit::{traverse_expr_mut, VisitCache, VisitMut},
};
use rug::Rational;
use std::mem::take;

/// Transforms `a n + b` into `a (n + b / a)`, where `n` is an integer parameter
/// and `a` and `b` are rational numbers such that b / a ∈ ℤ.
/// While `a n` is not evaluated exactly unless `a` is a dyadic rational,
/// the result is exactly zero at n = -b / a, which can be a pole or a branch point.
///
/// Precondition: [`simplify`] has been applied to the expression.
///
/// [`simplify`]: crate::visit::simplify
pub fn factor_integer_params(e: &mut Expr) {
    FactorIntegerParams::default().visit_expr_mut(e);
}

#[derive(Default)]
struct FactorIntegerParams {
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

#[cfg(test)]
mod tests {
    use crate::{
        context::Context,
        parse::parse_expr,
        visit::{pre_transform, simplify},
    };

    #[test]
    fn factor_integer_params() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            simplify(&mut e);
            super::factor_integer_params(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("n/3 - 1", "(Times @ (Plus -3 n))");
        test("x + n/3 - 1", "(Plus (Times @ (Plus -3 n)) x)");
        test("2/3 m + 4", "(Times @ (Plus 6 m))");
        test("n/3 - 1/2", "(Plus -0.5 (Times @ n))");
        test("t/3 - 1", "(Plus -1 (Times @ t))");
    }
}
