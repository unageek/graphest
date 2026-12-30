use crate::{
    ast::{Expr, NaryOp},
    nary,
    visit::{traverse_expr_mut, VisitCache, VisitMut},
};
use std::mem::take;

/// Flattens associative n-ary operations of the same kind.
///
/// If the expression has no arguments, it is replaced by the identity element of the operation.
/// If it has exactly one argument, it is replaced by that argument.
/// Returns `true` if `e` is modified.
pub(super) fn flatten(e: &mut Expr) -> bool {
    let mut v = Flatten::default();
    v.visit_expr_mut(e);
    v.modified
}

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

#[cfg(test)]
mod tests {
    use crate::{
        context::{Context, Def, VarProps},
        parse::parse_expr,
        visit::{pre_transform, transform},
    };

    #[test]
    fn flatten() {
        let ctx = Context::new().def(["z"], Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            transform(&mut e);
            let input = format!("{}", e.dump_short());
            let modified = super::flatten(&mut e);
            let output = format!("{}", e.dump_short());
            assert_eq!(format!("{}", e.dump_short()), expected);
            assert_eq!(modified, input != output);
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
}
