use crate::{
    ast::{
        BinaryOp, ComplexPart, Expr, NaryOp, QuaternaryComplexOp, QuaternaryOp, TernaryOp, UnaryOp,
        UndefinedDomain,
    },
    binary, constant, nary, quaternary,
    real::Real,
    unary, var, vars,
    vars::VarSet,
    visit::{strip_undefined_for, traverse_expr_mut, VisitCache, VisitMut},
    Ternary,
};
use rug::{Integer, Rational};
use std::mem::take;

/// Does the following tasks:
///
/// - Replace arithmetic expressions with more optimal ones suitable for evaluation.
///   It completely removes [`NaryOp::Plus`] and [`NaryOp::Times`].
/// - Replace Eₙ(x), Iₙ(x), Jₙ(x), ζ(n, x), and Liₙ(x), where n is a constant that can be
///   an integer, with expressions that are defined on larger domains. The constants in n must have
///   been folded by [`fold_symbolic_constants`], so that as many integers as possible are known
///   to be ones.
/// - Replace n with |n| in Iₙ(z), Jₙ(z), and Yₙ(z) if n is an integer but not a constant.
/// - Replace [`NaryOp::AndN`], [`NaryOp::MaxN`], [`NaryOp::MinN`], and [`NaryOp::OrN`]
///   with their binary counterparts.
///
/// [`fold_symbolic_constants`]: crate::visit::fold_symbolic_constants()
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
        match &*e {
            // This precedes the transformation of n, since `Expr::eval` does not support
            // all of the operations that can result from it.
            binary!(
                BesselI | BesselJ | ExpIntegralE | HurwitzZeta | PolyLog,
                n,
                _
            ) if n.constant => {
                extend_to_integer_order(e);
            }
            binary!(BesselI | BesselJ | BesselY, n, _) if !n.constant && is_integer_expr(n) => {
                make_order_nonnegative(e);
            }
            quaternary!(
                QuaternaryOp::Part4(
                    _,
                    QuaternaryComplexOp::BesselI
                        | QuaternaryComplexOp::BesselJ
                        | QuaternaryComplexOp::BesselY
                ),
                n,
                constant!(y),
                _,
                _
            ) if !n.constant && is_integer_expr(n) && y.to_f64() == Some(0.0) => {
                make_order_nonnegative(e);
            }
            _ => (),
        }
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

/// Transforms `e`, which is Eₙ(x), Iₙ(x), Jₙ(x), ζ(n, x), or Liₙ(x) for a constant n
/// and real x, such that
///
/// - Eₙ(x) is also defined for x < 0 if n ∈ ℤ_{≤ 0},
/// - Iₙ(x) and Jₙ(x) are also defined for x ≤ 0 if n ∈ ℤ,
/// - ζ(n, x) is also defined for x < 0 if n ∈ ℤ, and
/// - Liₙ(x) is also defined for x > 1 if n ∈ ℤ_{≤ 0}.
fn extend_to_integer_order(e: &mut Expr) {
    use {BinaryOp::*, TernaryOp::*, UnaryOp::*};
    let binary!(op, n, x) = &*e else {
        unreachable!()
    };
    let value = n.eval();
    let is_integer = value.map_or(Ternary::Uncertain, Real::is_integer);
    let is_positive = value.is_some_and(|n| n.interval_set().iter().all(|n| n.x.inf() > 0.0));
    if is_integer.certainly_false() || matches!(op, ExpIntegralE | PolyLog) && is_positive {
        return;
    }
    // `is_in_domain` is the condition under which f(n, x) is defined even if n is not an integer.
    let (f, is_in_domain) = match op {
        BesselI | BesselJ => (
            if *op == BesselI {
                QuaternaryComplexOp::BesselI
            } else {
                QuaternaryComplexOp::BesselJ
            },
            // Iₙ(0) and Jₙ(0) are defined for n > 0.
            Expr::unary(
                if is_positive {
                    BooleLeZero
                } else {
                    BooleLtZero
                },
                -x.clone(),
            ),
        ),
        ExpIntegralE => (
            QuaternaryComplexOp::ExpIntegralE,
            Expr::unary(BooleLtZero, -x.clone()),
        ),
        HurwitzZeta => (
            QuaternaryComplexOp::HurwitzZeta,
            Expr::unary(BooleLtZero, -x.clone()),
        ),
        PolyLog => (
            QuaternaryComplexOp::PolyLog,
            Expr::unary(BooleLeZero, x.clone() + Expr::minus_one()),
        ),
        _ => unreachable!(),
    };
    // Eₙ(x) /; n ∈ ℤ_{≤ 0} → Re(Eₙ(x + 0 i))
    // Iₙ(x) /; n ∈ ℤ → Re(Iₙ(x + 0 i))
    // Jₙ(x) /; n ∈ ℤ → Re(Jₙ(x + 0 i))
    // ζ(n, x) /; n ∈ ℤ → Re(ζ(n, x + 0 i))
    // Liₙ(x) /; n ∈ ℤ_{≤ 0} → Re(Liₙ(x + 0 i))
    let y = Expr::quaternary(
        QuaternaryOp::Part4(ComplexPart::Re, f),
        n.clone(),
        Expr::zero(),
        x.clone(),
        Expr::zero(),
    );
    *e = if is_integer.certainly_true() {
        y
    } else {
        // y can be undefined outside the domain.
        let unit = Expr::constant(Real::one().or_undefined());
        y * Expr::ternary(IfThenElse, is_in_domain, Expr::one(), unit)
    };
}

/// Returns `true` if `e` is known to be an integer wherever it is defined.
fn is_integer_expr(e: &Expr) -> bool {
    use {BinaryOp::*, NaryOp::*, UnaryOp::*};
    match e {
        constant!(a) => a.is_integer().certainly_true(),
        var!(_) => vars!(VarSet::M | VarSet::N).contains(e.vars),
        unary!(Ceil | Floor, _) => true,
        unary!(Neg, x) => is_integer_expr(x),
        binary!(Pow, x, constant!(a)) => {
            is_integer_expr(x)
                && a.is_integer().certainly_true()
                && a.to_f64().is_some_and(|a| a >= 0.0)
        }
        binary!(Sub, x, y) => is_integer_expr(x) && is_integer_expr(y),
        nary!(Plus | Times, xs) => xs.iter().all(is_integer_expr),
        _ => false,
    }
}

/// Replaces n with |n| in `e`, which is Iₙ(z), Jₙ(z), Yₙ(z), or a part of them for n ∈ ℤ.
///
/// This makes it possible to rule out solutions for large |n|. As n → ∞, Iₙ(z) and Jₙ(z) tend
/// to 0, and |Yₙ(z)| tends to ∞. As n → -∞, this holds only for integers. An interval of n also
/// contains non-integers, for which the functions oscillate with increasing amplitudes.
fn make_order_nonnegative(e: &mut Expr) {
    use {BinaryOp::*, UnaryOp::*};
    let (n, changes_sign) = match e {
        binary!(op, n, _) => (n, *op != BesselI),
        quaternary!(QuaternaryOp::Part4(part, f), n, _, _, _) => (
            n,
            *f != QuaternaryComplexOp::BesselI && *part != ComplexPart::Abs,
        ),
        _ => unreachable!(),
    };
    let order = take(n);
    *n = Expr::unary(Abs, order.clone());
    if changes_sign {
        // J₋ₙ(z) = (-1)ⁿ Jₙ(z), and the same holds for Y (DLMF 10.4.1).
        let sign = Expr::binary(
            Pow,
            Expr::minus_one(),
            Expr::binary(Min, order, Expr::zero()),
        );
        *e = Expr::binary(BinaryOp::Mul, sign, take(e));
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
        visit::{
            expand_complex_functions, flatten, fold_constant, fold_symbolic_constants,
            pre_transform, simplify, sub_div_transform,
        },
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
    fn post_transform_integer_order() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            expand_complex_functions(&mut e);
            simplify(&mut e);
            fold_symbolic_constants(&mut e);
            sub_div_transform(&mut e);
            super::post_transform(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("En(-2, x)", "(ReExpIntegralE -2 0 x 0)");
        test("En(2, x)", "(ExpIntegralE 2 x)");
        test("I(2, x)", "(ReBesselI 2 0 x 0)");
        test("J(-2, x)", "(ReBesselJ -2 0 x 0)");
        test("J(1/2, x)", "(BesselJ 0.5 x)");
        test("ζ(-2, x)", "(ReHurwitzZeta -2 0 x 0)");
        test("ζ(1/2, x)", "(HurwitzZeta 0.5 x)");
        test("Li(-2, x)", "(RePolyLog -2 0 x 0)");
        test("Li(-sqrt(2)^2, x)", "(RePolyLog -2 0 x 0)");
        test("Li(-1/2, x)", "(PolyLog -0.5 x)");
        test("Li(2, x)", "(PolyLog 2 x)");

        test("J(n, x)", "(Mul (Pow -1 (Min n 0)) (BesselJ (Abs n) x))");
        test(
            "Im(J(n, x + i y))",
            "(Mul (Pow -1 (Min n 0)) (ImBesselJ (Abs n) 0 x y))",
        );
        test("|J(n, x + i y)|", "(AbsBesselJ (Abs n) 0 x y)");
        test("Y(n, x)", "(Mul (Pow -1 (Min n 0)) (BesselY (Abs n) x))");
        test("|Y(n, x + i y)|", "(AbsBesselY (Abs n) 0 x y)");
        test("I(2 m - n, x)", "(BesselI (Abs (Sub (Mul 2 m) n)) x)");
        test("I(3 - n^2, x)", "(BesselI (Abs (Sub 3 (Sqr n))) x)");
        test("I(⌊n/2⌋, x)", "(BesselI (Abs (Floor (Mul 0.5 n))) x)");
        test("J(n/2, x)", "(BesselJ (Mul 0.5 n) x)");
        test("J(n^-1, x)", "(BesselJ (Recip n) x)");
        test("Y(-3, x)", "(BesselY -3 x)");

        // The orders are not known to be integers.
        test(
            "J(log(10, 100), x)",
            "(Mul (ReBesselJ @ 0 x 0) (IfThenElse (BooleLeZero (Neg x)) 1 @))",
        );
        test(
            "J(-log(10, 100), x)",
            "(Mul (ReBesselJ @ 0 x 0) (IfThenElse (BooleLtZero (Neg x)) 1 @))",
        );
        test(
            "ζ(log(10, 100), x)",
            "(Mul (ReHurwitzZeta @ 0 x 0) (IfThenElse (BooleLtZero (Neg x)) 1 @))",
        );
        test(
            "Li(-log(10, 100), x)",
            "(Mul (RePolyLog @ 0 x 0) (IfThenElse (BooleLeZero (Add x -1)) 1 @))",
        );
        test("Li(log(10, 100), x)", "(PolyLog @ x)");
        // The enclosure of ⌊log(10, 100)⌋ consists of two intervals.
        test(
            "Li(-floor(log(10, 100)), x)",
            "(Mul (RePolyLog (Neg (Floor @)) 0 x 0) (IfThenElse (BooleLeZero (Add x -1)) 1 @))",
        );
        // `Expr::eval` does not support `BinaryOp::Div`.
        test(
            "Li(-2/floor(log(10, 100)), x)",
            "(Mul (RePolyLog (Div -2 (Floor @)) 0 x 0) (IfThenElse (BooleLeZero (Add x -1)) 1 @))",
        );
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
