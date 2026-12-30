use crate::{
    ast::{BinaryOp, Expr, TernaryOp, UnaryOp},
    binary,
    visit::{traverse_expr_mut, VisitCache, VisitMut},
};
use std::mem::take;

/// Combines [`BinaryOp::Mul`] and [`BinaryOp::Add`] or [`BinaryOp::Sub`] into [`TernaryOp::MulAdd`].
pub fn fuse_mul_add(e: &mut Expr) {
    FuseMulAdd::default().visit_expr_mut(e);
}

#[derive(Default)]
struct FuseMulAdd {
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

#[cfg(test)]
mod tests {
    use crate::{
        context::{Context, Def, VarProps},
        parse::parse_expr,
        visit::{post_transform, pre_transform, simplify, sub_div_transform},
    };

    #[test]
    fn fuse_mul_add() {
        let ctx = Context::new().def(["z"], Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            post_transform(&mut e);
            super::fuse_mul_add(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("x y + z", "(MulAdd x y z)");
        test("z + x y", "(MulAdd x y z)");
    }

    #[test]
    fn fuse_mul_sub() {
        let ctx = Context::new().def(["z"], Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            simplify(&mut e);
            sub_div_transform(&mut e);
            simplify(&mut e);
            post_transform(&mut e);
            super::fuse_mul_add(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("z - x y", "(MulAdd (Neg x) y z)");
        test("x y - z", "(MulAdd x y (Neg z))");
        test("z - x sin(x y)", "(MulAdd (Neg x) (Sin (Mul x y)) z)");
        test("z - sin(z) x y", "(MulAdd (Neg (Mul x y)) (Sin z) z)");
    }
}
