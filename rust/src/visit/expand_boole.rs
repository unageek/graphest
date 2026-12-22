use crate::{
    ast::{BinaryOp, Expr, NaryOp, UnaryOp},
    binary, bool_constant, constant, nary, unary,
    visit::{traverse_expr_mut, VisitCache, VisitMut},
};

/// Precondition: [`normalize_relational_exprs`] has been applied to the expression.
///
/// [`normalize_relational_exprs`]: crate::visit::normalize_relational_exprs()
pub fn expand_boole(e: &mut Expr) {
    ExpandBoole::default().visit_expr_mut(e);
}

#[derive(Default)]
struct ExpandBoole {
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

#[cfg(test)]
mod tests {
    use crate::{context::Context, parse::parse_expr, visit::pre_transform};

    #[test]
    fn expand_boole() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(&format!("if({}, x, y)", input), &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            super::expand_boole(&mut e);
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
}
