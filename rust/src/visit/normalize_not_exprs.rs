use crate::{
    ast::{Expr, NaryOp, UnaryOp},
    nary, unary,
    visit::{traverse_expr_mut, VisitCache, VisitMut},
};
use std::mem::take;

/// Distributes [`UnaryOp::Not`] over [`NaryOp::AndN`] and [`NaryOp::OrN`],
/// and then eliminates double negations.
///
/// Precondition: [`pre_transform`] has been applied to the expression.
///
/// [`pre_transform`]: crate::visit::pre_transform()
pub fn normalize_not_exprs(e: &mut Expr) {
    NormalizeNotExprs::default().visit_expr_mut(e);
}

#[derive(Default)]
struct NormalizeNotExprs {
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

#[cfg(test)]
mod tests {
    use crate::{
        context::{Context, Def, VarProps},
        parse::parse_expr,
        visit::pre_transform,
    };

    #[test]
    fn normalize_not_exprs() {
        let ctx = Context::new()
            .def(["z"], Def::var("z", VarProps::default()))
            .def(["w"], Def::var("w", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            super::normalize_not_exprs(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("!(x = y)", "(Not (Eq x y))");
        test("!!(x = y)", "(Eq x y)");
        test("!!!(x = y)", "(Not (Eq x y))");
        test("!(x = y && z = w)", "(OrN (Not (Eq x y)) (Not (Eq z w)))");
        test("!(x = y || z = w)", "(AndN (Not (Eq x y)) (Not (Eq z w)))");
    }
}
