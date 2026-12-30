use crate::{
    ast::{BinaryOp, Expr, NaryOp, NullaryOp, UnaryOp, UndefinedDomain, ValueType},
    binary, constant, nullary, unary,
    visit::{simplify_jacobi, traverse_expr_mut, VisitCache, VisitMut},
};
use rug::{Integer, Rational};

/// Does the following tasks:
///
/// - Replace arithmetic expressions that contain [`UnaryOp::Neg`], [`UnaryOp::Sqrt`],
///   [`BinaryOp::Add`], [`BinaryOp::Div`], [`BinaryOp::Mul`] or [`BinaryOp::Sub`] with their equivalents
///   with [`BinaryOp::Pow`], [`NaryOp::Plus`] and [`NaryOp::Times`].
/// - Replace [`BinaryOp::And`], [`BinaryOp::Max`], [`BinaryOp::Min`], and [`BinaryOp::Or`]
///   with their n-ary counterparts.
/// - Replace e^x with exp(x) if x has variables or is complex, and e^^x, which is only real-valued,
///   with exp(x) if x has variables and with e^x otherwise, where e is [`NullaryOp::E`];
///   see also [`transform`].
/// - Replace ζ(n, a) for small integers n ≥ 2 with ψ(n - 1, a), whose enclosures are tighter for real a,
///   and which takes less time to evaluate for complex a.
/// - Replace the Jacobi elliptic functions with their closed forms if m is 0 or 1.
///   [`transform`] does the same for real functions after m has been simplified,
///   but complex functions have been expanded into their real and imaginary parts by then.
/// - Do some ad-hoc transformations, mainly for demonstrational purposes.
///
/// [`transform`]: crate::visit::transform()
pub fn pre_transform(e: &mut Expr) {
    PreTransform::default().visit_expr_mut(e);
}

#[derive(Default)]
struct PreTransform {
    cache: VisitCache,
}

impl VisitMut for PreTransform {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*, NullaryOp::*, UnaryOp::*};
        traverse_expr_mut(self, e);

        let real_without_vars = |x: &Expr| x.ty == ValueType::Real && x.constant;
        match &*e {
            unary!(Neg, x) => {
                // (Neg x) → (Times -1 x)
                *e = -x.clone();
            }
            unary!(Sqrt, x) => {
                // (Sqrt x) → (Pow x 1/2)
                *e = Expr::binary(Pow, x.clone(), Expr::one_half());
            }
            binary!(op @ (Add | And | Max | Min | Or | Mul), x, y) => {
                let nary_op = match op {
                    Add => Plus,
                    And => AndN,
                    Max => MaxN,
                    Min => MinN,
                    Or => OrN,
                    Mul => Times,
                    _ => unreachable!(),
                };
                // (op x y) → (nary-op x y)
                *e = Expr::nary(nary_op, vec![x.clone(), y.clone()]);
            }
            binary!(Div, unary!(Sin, x), y) if x == y => {
                // Ad-hoc.
                // (Div (Sin x) x) → (Sinc (UndefinedFor(At0) x))
                *e = Expr::unary(
                    Sinc,
                    Expr::unary(UndefinedFor(UndefinedDomain::AT_0), x.clone()),
                );
            }
            binary!(Div, x, unary!(Sin, y)) if y == x => {
                // Ad-hoc.
                // (Div x (Sin x)) → (Pow (Sinc (UndefinedFor(At0) x)) -1)
                *e = Expr::reciprocal(Expr::unary(
                    Sinc,
                    Expr::unary(UndefinedFor(UndefinedDomain::AT_0), x.clone()),
                ));
            }
            binary!(Div, x, y) => {
                // (Div x y) → (Times x (Pow y -1))
                *e = x.clone() / y.clone();
            }
            binary!(HurwitzZeta, constant!(n), a)
                if n.rational()
                    .is_some_and(|n| n.is_integer() && *n >= 2 && *n <= 50) =>
            {
                // ζ(n, a) /; n ∈ ℤ ∧ 2 ≤ n ≤ 50 → (-1)ⁿ ψ(n - 1, a) / (n - 1)! (DLMF 25.11.12)
                // For larger n, ψ(n - 1, a) overflows at many points where ζ(n, a) does not.
                let n = n.rational().unwrap().numer().to_u32().unwrap();
                let sign = if n % 2 == 0 { 1 } else { -1 };
                let c = Rational::from((sign, Integer::from(Integer::factorial(n - 1))));
                let m = Expr::constant(Rational::from(n - 1).into());
                *e = Expr::constant(c.into()) * Expr::binary(PolyGamma, m, a.clone());
            }
            binary!(Jacobi(_, _), _, _) => {
                simplify_jacobi(e);
            }
            binary!(PowRational, nullary!(E), x) if real_without_vars(x) => {
                // (PowRational E x) → (Pow E x), since e > 0
                *e = Expr::binary(Pow, Expr::nullary(E), x.clone());
            }
            binary!(Pow | PowRational, nullary!(E), x) if !real_without_vars(x) => {
                // (Pow E x) → (Exp x)
                *e = Expr::unary(Exp, x.clone());
            }
            binary!(Sub, x, y) => {
                // (Sub x y) → (Plus x (Times -1 y))
                *e = x.clone() - y.clone();
            }
            _ => (),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{context::Context, parse::parse_expr};

    #[test]
    fn pre_transform() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            super::pre_transform(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("-x", "(Times -1 x)");
        test("sqrt(x)", "(Pow x 0.5)");
        test("x - y", "(Plus x (Times -1 y))");
        test("x/y", "(Times x (Pow y -1))");
        test("sin(x)/x", "(Sinc (UndefinedFor(At0) x))");
        test("x/sin(x)", "(Pow (Sinc (UndefinedFor(At0) x)) -1)");
        test("x y", "(Times x y)");
        test("e^^2", "(Pow E 2)");
        test("e^x", "(Exp x)");
        test("e^^x", "(Exp x)");
        test("exp(i)", "(Exp (Complex 0 1))");
        test("ζ(1, x)", "(HurwitzZeta 1 x)");
        test("ζ(2, x)", "(Times 1 (PolyGamma 1 x))");
        test("ζ(3, i)", "(Times -0.5 (PolyGamma 2 (Complex 0 1)))");
        test("ζ(2.5, x)", "(HurwitzZeta 2.5 x)");
        test("ζ(51, x)", "(HurwitzZeta 51 x)");
        test("sn(i x, 0)", "(Sin (Times (Complex 0 1) x))");
    }
}
