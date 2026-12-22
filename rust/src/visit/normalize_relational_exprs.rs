use crate::{
    ast::{BinaryOp, Expr},
    binary,
    visit::{traverse_expr_mut, VisitCache, VisitMut},
};
use std::mem::take;

/// Does the following tasks:
///
/// - Replaces [`BinaryOp::Ge`] and [`BinaryOp::Gt`] with [`BinaryOp::Le`] and [`BinaryOp::Lt`]
///   by flipping the signs of both sides of the inequalities.
/// - Transposes all terms to the left-hand sides of equations and inequalities,
///   leaving zeros on the right-hand sides.
pub fn normalize_relational_exprs(e: &mut Expr) {
    NormalizeRelationalExprs::default().visit_expr_mut(e);
}

#[derive(Default)]
struct NormalizeRelationalExprs {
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

#[cfg(test)]
mod tests {
    use crate::{context::Context, parse::parse_expr, visit::pre_transform};

    #[test]
    fn normalize_relational_exprs() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            super::normalize_relational_exprs(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("x = y", "(Eq (Plus x (Times -1 y)) 0)");
        test("x ≥ y", "(Le (Plus y (Times -1 x)) 0)");
        test("x > y", "(Lt (Plus y (Times -1 x)) 0)");
        test("x ≤ y", "(Le (Plus x (Times -1 y)) 0)");
        test("x < y", "(Lt (Plus x (Times -1 y)) 0)");
    }
}
