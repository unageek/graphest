use crate::{
    ast::{BinaryOp, Expr, NaryOp, UnaryOp, UndefinedDomain},
    binary, constant, nary, unary,
    visit::{strip_undefined_for, traverse_expr_mut, VisitCache, VisitMut},
};
use rug::{Integer, Rational};
use std::mem::take;

/// Does the following tasks:
///
/// - Replace arithmetic expressions with more optimal ones suitable for evaluation.
///   It completely removes [`NaryOp::Plus`] and [`NaryOp::Times`].
/// - Replace [`NaryOp::AndN`], [`NaryOp::MaxN`], [`NaryOp::MinN`], and [`NaryOp::OrN`]
///   with their binary counterparts.
pub fn post_transform(e: &mut Expr) {
    PostTransform::default().visit_expr_mut(e);
}

#[derive(Default)]
struct PostTransform {
    cache: VisitCache,
}

impl VisitMut for PostTransform {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*, UnaryOp::*};
        traverse_expr_mut(self, e);

        match e {
            binary!(op @ (Pow | PowRational), x, constant!(a)) => {
                let q = a
                    .rational()
                    .cloned()
                    .or_else(|| a.to_f64().and_then(Rational::from_f64));
                if let Some(q) = q {
                    if let Some(d) = q.denom().to_u32() {
                        let is_pow = *op == Pow;
                        let power = |x: Expr, n: &Integer| match n.to_i32() {
                            Some(-1) => Expr::unary(Recip, x),
                            Some(1) => x,
                            Some(2) => Expr::unary(Sqr, x),
                            Some(n) => Expr::pown(x, n),
                            _ => Expr::binary(Pow, x, Expr::constant(Rational::from(n).into())),
                        };
                        let x = take(x);
                        let root = match d {
                            1 => x.clone(),
                            2 => Expr::unary(Sqrt, x.clone()),
                            // For x < 0, x^q is undefined unless q ∈ ℤ,
                            // whereas x^^q is defined if d is odd.
                            _ if is_pow && d % 2 == 1 => {
                                Expr::rootn(undefined_below_0(x.clone()), d)
                            }
                            _ => Expr::rootn(x.clone(), d),
                        };
                        let (n, r) = q.numer().clone().div_rem(Integer::from(d));
                        // Only a leaf is split, as x is duplicated.
                        let is_leaf = strip_undefined_for(&x).0.node_count() == 1;
                        *e = if is_pow && d != 1 && n != 0 && is_leaf {
                            // x^(p/d) → x^n (x^(1/d))^r, where p = n d + r, |r| < d,
                            // and n and r have the same sign,
                            // as the error of (x^(1/d))^p grows with |p|.
                            // x^n is evaluated for x ≥ 0, to which x^(1/d) restricts x.
                            let y = Expr::binary(
                                Mul,
                                power(undefined_below_0(x), &n.abs()),
                                power(root, &r.abs()),
                            );
                            if q < 0 {
                                Expr::unary(Recip, y)
                            } else {
                                y
                            }
                        } else {
                            power(root, q.numer())
                        };
                    } else if *op == PowRational {
                        if q.denom().is_even() {
                            // x^^q = x^q.
                            *op = Pow;
                        } else if q.numer().is_even() {
                            // x^^q = |x|^q.
                            *e = Expr::binary(
                                Pow,
                                Expr::unary(Abs, take(x)),
                                Expr::constant(take(a)),
                            );
                        }
                    }
                } else if *op == PowRational && a.rational_pi().is_some_and(|q| *q != 0) {
                    // x^^a = x^a since a is irrational.
                    *op = Pow;
                }
            }
            nary!(op @ (AndN | MaxN | MinN | OrN | Plus), xs) => {
                // Assuming `e` is flattened.
                let bin_op = match op {
                    AndN => And,
                    MaxN => Max,
                    MinN => Min,
                    OrN => Or,
                    Plus => Add,
                    _ => unreachable!(),
                };
                *e = xs
                    .drain(..)
                    .reduce(|x, y| Expr::binary(bin_op, x, y))
                    .unwrap()
            }
            nary!(Times, xs) => {
                let mut it = xs.drain(..);
                // Assuming `e` is flattened.
                let first = it.next().unwrap();
                let second = it.next().unwrap();
                let init = match &first {
                    constant!(a) if a.to_f64() == Some(-1.0) => Expr::unary(Neg, second),
                    _ => Expr::binary(BinaryOp::Mul, first, second),
                };
                *e = it.fold(init, |e, x| Expr::binary(BinaryOp::Mul, e, x))
            }
            _ => (),
        }
    }
}

/// Returns UndefinedFor(u ∪ Below0)(y) if `x` is UndefinedFor(u)(y),
/// and UndefinedFor(Below0)(x) otherwise.
fn undefined_below_0(mut x: Expr) -> Expr {
    if let unary!(UnaryOp::UndefinedFor(u), y) = &mut x {
        return Expr::unary(
            UnaryOp::UndefinedFor(*u | UndefinedDomain::BELOW_0),
            take(y),
        );
    }
    Expr::unary(UnaryOp::UndefinedFor(UndefinedDomain::BELOW_0), x)
}

#[cfg(test)]
mod tests {
    use crate::{
        context::{Context, Def, VarProps},
        parse::parse_expr,
        visit::{flatten, fold_constant, fold_symbolic_constants, pre_transform, simplify},
    };

    #[test]
    fn post_transform() {
        let ctx = Context::new().def(["z"], Def::var("z", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            flatten(&mut e);
            fold_constant(&mut e);
            flatten(&mut e);
            super::post_transform(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("x^-1", "(Recip x)");
        test("x^0", "(Pown x 0)");
        test("x^(1/2)", "(Sqrt x)");
        test("x^1", "x");
        test("x^2", "(Sqr x)");
        test("x^3", "(Pown x 3)");

        test("x^^-1", "(Recip x)");
        test("x^^0", "(Pown x 0)");
        test("x^^1", "x");
        test("x^^2", "(Sqr x)");
        test("x^^3", "(Pown x 3)");
        test("x^^(1/2)", "(Sqrt x)");
        test("x^^(3/2)", "(Pown (Sqrt x) 3)");
        test("x^^(-2/3)", "(Pown (Rootn x 3) -2)");
        test("x^^(-1/3)", "(Recip (Rootn x 3))");
        test("x^^(1/3)", "(Rootn x 3)");
        test("x^^(2/3)", "(Sqr (Rootn x 3))");

        test("x + y", "(Add x y)");
        test("x + y + z", "(Add (Add x y) z)");

        test("x y", "(Mul x y)");
        test("x y z", "(Mul (Mul x y) z)");
    }

    #[test]
    fn post_transform_pow() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            fold_symbolic_constants(&mut e);
            simplify(&mut e);
            super::post_transform(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("x^(1/3)", "(Rootn (UndefinedFor(Below0) x) 3)");
        test("x^(-2/3)", "(Pown (Rootn (UndefinedFor(Below0) x) 3) -2)");
        // x^(p/q) → x^n (x^(1/q))^r, where p = n q + r and |r| < q.
        test("x^(3/2)", "(Mul (UndefinedFor(Below0) x) (Sqrt x))");
        test("x^1.5", "(Mul (UndefinedFor(Below0) x) (Sqrt x))");
        test(
            "x^(-7/3)",
            "(Recip (Mul (Sqr (UndefinedFor(Below0) x)) (Rootn (UndefinedFor(Below0) x) 3)))",
        );
        // Only a leaf is split, as x is duplicated.
        test("(x - 1)^(5/2)", "(Pown (Sqrt (Add -1 x)) 5)");
        test("x^0.25", "(Rootn x 4)");
        test("x^5000000001", "(Pow x 5000000001)");
        test(
            "x^(5000000002/3)",
            "(Mul (Pown (UndefinedFor(Below0) x) 1666666667) (Rootn (UndefinedFor(Below0) x) 3))",
        );
        test("x^^(5000000002/3)", "(Pow (Rootn x 3) 5000000002)");
        test("x^^pi", "(Pow x @)");
        test("x^^(-pi/2)", "(Pow x @)");
        test("x^^sqrt(2)", "(PowRational x @)");
        // 1/10^10, 1/5^14 and 2/5^14, whose denominators exceed `u32::MAX`.
        test("x^^0.0000000001", "(Pow x @)");
        test("x^^0.00000000016384", "(PowRational x @)");
        test("x^^0.00000000032768", "(Pow (Abs x) @)");
    }
}
