use crate::{
    ast::{
        BinaryOp, ComplexPart, Expr, NaryOp, QuaternaryComplexOp, QuaternaryOp, SenaryComplexOp,
        TernaryOp, UnaryOp, UndefinedDomain,
    },
    binary, constant, nary, quaternary,
    real::Real,
    ternary, unary, var, vars,
    vars::VarSet,
    visit::{
        expand_complex_functions::quaternary_from_complex, strip_undefined_for, traverse_expr_mut,
        VisitCache, VisitMut,
    },
    Ternary,
};
use inari::Interval;
use rug::{Integer, Rational};
use std::mem::take;

/// Does the following tasks:
///
/// - Replace arithmetic expressions with more optimal ones suitable for evaluation.
///   It completely removes [`NaryOp::Plus`] and [`NaryOp::Times`].
/// - Replace Eₐ(x), Γ(a, x), γ(a, x), Iₐ(x), Jₐ(x), Liₐ(x), P(a, x), Q(a, x), and ζ(a, x), where a
///   is a constant that can be an integer, with expressions that are defined on larger domains.
///   The constants in a must have been folded by [`fold_symbolic_constants`], so that as many
///   integers as possible are known to be ones.
/// - Restrict the domains of Bₓ(a, b) and Iₓ(a, b), where a or b is not a constant, to those
///   for non-integer a and b, unless the other one is a constant that can extend them; see
///   [`restrict_to_noninteger_domain`].
/// - Replace n with |n| in Iₙ(z), Jₙ(z), and Yₙ(z), and with max(n, 0) in γ(n, z), P(n, z),
///   and Q(n, z), if n is an integer but not a constant. Replace a and b with max(a, 0) and
///   max(b, 0) in B_z(a, b) and I_z(a, b) in similar cases; see
///   [`make_beta_inc_orders_nonnegative`].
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
        use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
        match &*e {
            // This precedes the transformation of a, since `Expr::eval` does not support
            // all of the operations that can result from it.
            binary!(
                BesselI
                    | BesselJ
                    | ExpIntegralE
                    | GammaInc
                    | GammaIncLower
                    | GammaIncLowerRegularized
                    | GammaIncRegularized
                    | HurwitzZeta
                    | PolyLog,
                a,
                _
            ) if a.constant => {
                extend_to_integer_order(e);
            }
            binary!(
                BesselI
                    | BesselJ
                    | BesselY
                    | GammaIncLower
                    | GammaIncLowerRegularized
                    | GammaIncRegularized,
                n,
                _
            ) if !n.constant && is_integer_expr(n) => {
                make_order_nonnegative(e);
            }
            quaternary!(
                QuaternaryOp::Part4(
                    _,
                    QuaternaryComplexOp::BesselI
                        | QuaternaryComplexOp::BesselJ
                        | QuaternaryComplexOp::BesselY
                        | QuaternaryComplexOp::GammaIncLower
                        | QuaternaryComplexOp::GammaIncLowerRegularized
                        | QuaternaryComplexOp::GammaIncRegularized
                ),
                n,
                constant!(y),
                _,
                _
            ) if !n.constant && is_integer_expr(n) && y.to_f64() == Some(0.0) => {
                make_order_nonnegative(e);
            }
            ternary!(BetaInc | BetaIncRegularized, _, a, b) if !(a.constant && b.constant) => {
                restrict_to_noninteger_domain(e);
                make_beta_inc_orders_nonnegative(e);
            }
            nary!(
                Part6(
                    _,
                    SenaryComplexOp::BetaInc | SenaryComplexOp::BetaIncRegularized
                ),
                _
            ) => make_beta_inc_orders_nonnegative(e),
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

/// Transforms `e`, which is f(a, x) for a constant a and real x, such that it is also defined for
///
/// - x < 0 if f is E and a ∈ ℤ_{≤ 0}, f is Γ or γ and a ∈ ℤ_{> 0}, or f is P, Q, or ζ and a ∈ ℤ,
/// - x ≤ 0 if f is I or J and a ∈ ℤ, and
/// - x > 1 if f is Li and a ∈ ℤ_{≤ 0}.
fn extend_to_integer_order(e: &mut Expr) {
    use {BinaryOp::*, TernaryOp::*, UnaryOp::*};
    let binary!(op, a, x) = &*e else {
        unreachable!()
    };
    let value = a.eval();
    let is_integer = value.map_or(Ternary::Uncertain, Real::is_integer);
    let all =
        |f: fn(Interval) -> bool| value.is_some_and(|a| a.interval_set().iter().all(|a| f(a.x)));
    let is_positive = all(|a| a.inf() > 0.0);
    let is_excluded = match op {
        ExpIntegralE | PolyLog => is_positive,
        GammaInc | GammaIncLower => all(|a| a.sup() <= 0.0),
        _ => false,
    };
    if is_integer.certainly_false() || is_excluded {
        return;
    }
    // The condition under which f(a, x) is defined even if a is not an integer.
    let is_in_domain = match op {
        PolyLog => Expr::unary(BooleLeZero, x.clone() + Expr::minus_one()),
        // f(a, 0) is defined for a > 0.
        BesselI
        | BesselJ
        | GammaInc
        | GammaIncLower
        | GammaIncLowerRegularized
        | GammaIncRegularized
            if is_positive =>
        {
            Expr::unary(BooleLeZero, -x.clone())
        }
        _ => Expr::unary(BooleLtZero, -x.clone()),
    };
    // f(a, x) → Re(f(a, x + 0 i))
    let y = quaternary_from_complex(ComplexPart::Re, *op, a, x);
    *e = if is_integer.certainly_true() {
        y
    } else {
        // y can be undefined outside the domain.
        let unit = Expr::constant(Real::one().or_undefined());
        y * Expr::ternary(IfThenElse, is_in_domain, Expr::one(), unit)
    };
}

/// Returns q if `e` - q is known to be an integer wherever `e` is defined.
fn integer_offset(e: &Expr) -> Option<Rational> {
    use {BinaryOp::*, NaryOp::*, UnaryOp::*};
    match e {
        constant!(a) => a.rational().cloned(),
        unary!(Neg, x) => Some(-integer_offset(x)?),
        binary!(Sub, x, y) => Some(integer_offset(x)? - integer_offset(y)?),
        nary!(Plus, xs) => xs.iter().map(integer_offset).sum(),
        _ => is_integer_expr(e).then(Rational::new),
    }
}

/// Returns `true` if `e` is known to be an integer wherever it is defined.
fn is_integer_expr(e: &Expr) -> bool {
    use {BinaryOp::*, NaryOp::*, UnaryOp::*};
    match e {
        constant!(a) => a.is_integer().certainly_true(),
        var!(_) => vars!(VarSet::M | VarSet::N).contains(e.vars),
        unary!(Ceil | Floor, _) => true,
        unary!(Abs | Neg, x) => is_integer_expr(x),
        binary!(Gcd | Lcm | Max | Min | Mod | Sub, x, y) => {
            is_integer_expr(x) && is_integer_expr(y)
        }
        binary!(Pow, x, constant!(a)) => {
            is_integer_expr(x)
                && a.is_integer().certainly_true()
                && a.to_f64().is_some_and(|a| a >= 0.0)
        }
        nary!(MaxN | MinN | Plus | Times, xs) => xs.iter().all(is_integer_expr),
        _ => false,
    }
}

/// Replaces a and b with max(a, 0) and max(b, 0) in `e`, which is Bₓ(a, b), Iₓ(a, b), or a part
/// of B_z(a, b) or I_z(a, b), if they are integers but not constants, and if this preserves
/// the value. See [`make_order_nonnegative`] for the purpose.
fn make_beta_inc_orders_nonnegative(e: &mut Expr) {
    use {BinaryOp::*, TernaryOp::*, UnaryOp::*};
    let (x, a, b, [a_im, b_im], is_regularized) = match e {
        ternary!(op, x, a, b) => {
            let zeros = [Expr::zero(), Expr::zero()];
            (x, a, b, zeros, *op == BetaIncRegularized)
        }
        nary!(NaryOp::Part6(_, f), xs) => {
            let [x, _, a, a_im, b, b_im] = &mut xs[..] else {
                unreachable!()
            };
            let ims = [a_im.clone(), b_im.clone()];
            (x, a, b, ims, *f == SenaryComplexOp::BetaIncRegularized)
        }
        _ => unreachable!(),
    };
    let is_integer = |re: &Expr, im: &Expr| *im == Expr::zero() && is_integer_expr(re);
    let is_noninteger = |re: &Expr, im: &Expr| {
        let is_nonzero = |y: &Real| y.interval_set().iter().all(|y| !y.x.contains(0.0));
        re.eval().is_some_and(|x| x.is_integer().certainly_false())
            || im.eval().is_some_and(is_nonzero)
    };
    let make_nonnegative = |re: &mut Expr, im: &Expr| {
        if !re.constant && is_integer(re, im) {
            *re = Expr::binary(Max, take(re), Expr::zero());
        }
    };
    if !is_regularized {
        // B_z(a, b) is undefined for a ∈ ℤ_{≤ 0}.
        make_nonnegative(a, &a_im);
        return;
    }
    // If a + b ∈ ℤ_{≤ 0}, I_z(a, b) is undefined. Otherwise, it is 1 for a ∈ ℤ_{≤ 0},
    // and 0 for b ∈ ℤ_{≤ 0}.
    let are_real = [&a_im, &b_im].into_iter().all(|im| *im == Expr::zero());
    let offsets = [&*a, &*b].into_iter().map(integer_offset);
    if let Some(q) = offsets.sum::<Option<Rational>>().filter(|_| are_real) {
        if q.is_integer() && !(a.constant && b.constant) {
            // I_z(a, b) /; a + b ∈ ℤ → I_w(a, b), where w = if(a + b > 1/2, z, ¿), unless a and b are
            // constants. a + b is compared with 1/2, not 0, since it can have a rounding error.
            let half = Expr::constant(Rational::from((1, 2)).into());
            let cond = Expr::unary(BooleLtZero, half + -(a.clone() + b.clone()));
            *x = Expr::ternary(IfThenElse, cond, take(x), Expr::undefined());
        }
    } else if !is_noninteger(a, &a_im) && !is_noninteger(b, &b_im) {
        return;
    }
    make_nonnegative(a, &a_im);
    make_nonnegative(b, &b_im);
}

/// Replaces n with |n| in `e` if it is Iₙ(z), Jₙ(z), Yₙ(z), or a part of them for n ∈ ℤ,
/// and with max(n, 0) if it is γ(n, z), P(n, z), Q(n, z), or a part of them.
///
/// This makes it possible to rule out solutions for large |n|. As n → ∞, Iₙ(z) and Jₙ(z) tend
/// to 0, and |Yₙ(z)| tends to ∞. As n → -∞, this holds only for integers. An interval of n also
/// contains non-integers, for which the functions oscillate with increasing amplitudes.
/// The same applies to γ(n, z), P(n, z), and Q(n, z), which are undefined, 1, and 0, respectively,
/// for n ∈ ℤ_{≤ 0}.
fn make_order_nonnegative(e: &mut Expr) {
    use {BinaryOp::*, UnaryOp::*};
    let (n, is_gamma_inc, changes_sign) = match e {
        binary!(op, n, _) => (
            n,
            !matches!(op, BesselI | BesselJ | BesselY),
            matches!(op, BesselJ | BesselY),
        ),
        quaternary!(QuaternaryOp::Part4(part, f), n, _, _, _) => {
            use QuaternaryComplexOp::*;
            (
                n,
                !matches!(f, BesselI | BesselJ | BesselY),
                matches!(f, BesselJ | BesselY) && *part != ComplexPart::Abs,
            )
        }
        _ => unreachable!(),
    };
    if matches!(n, unary!(Abs, _)) {
        // n is already nonnegative. For J and Y, the result contains `e`, which is visited again.
        return;
    }
    let order = take(n);
    *n = if is_gamma_inc {
        Expr::binary(Max, order.clone(), Expr::zero())
    } else {
        Expr::unary(Abs, order.clone())
    };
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

/// Makes `e`, which is Bₓ(a, b) or Iₓ(a, b) for real x, undefined for x < 0 unless a can be
/// an integer constant, and for x > 1 unless b can be one. Iₓ(a, b) is left as is if a or b
/// can be a constant in ℤ_{≤ 0}, for which it does not depend on x.
fn restrict_to_noninteger_domain(e: &mut Expr) {
    let ternary!(op, x, a, b) = e else {
        unreachable!()
    };
    let can_be_integer =
        |a: &Expr| a.constant && !a.eval().is_some_and(|a| a.is_integer().certainly_false());
    let can_be_pole = |a: &Expr| {
        let is_positive = |a: &Real| a.interval_set().iter().all(|a| a.x.inf() > 0.0);
        can_be_integer(a) && !a.eval().is_some_and(is_positive)
    };
    if *op == TernaryOp::BetaIncRegularized && (can_be_pole(a) || can_be_pole(b)) {
        return;
    }
    if !can_be_integer(a) {
        *x = undefined_below_0(take(x));
    }
    if !can_be_integer(b) {
        *x = undefined_above_1(take(x));
    }
}

/// Returns an expression whose value is x for x ≤ 1 and that is undefined for x > 1.
fn undefined_above_1(x: Expr) -> Expr {
    let cond = Expr::unary(UnaryOp::BooleLeZero, x.clone() + Expr::minus_one());
    // The minimum excludes the numbers greater than 1 from an interval of x.
    let x = Expr::binary(BinaryOp::Min, x, Expr::one());
    Expr::ternary(TernaryOp::IfThenElse, cond, x, Expr::undefined())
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
        test("Γ(-2, x)", "(GammaInc -2 x)");
        test("Γ(2, x)", "(ReGammaInc 2 0 x 0)");
        test("γ(0, x)", "(GammaIncLower 0 x)");
        test("P(-2, x)", "(ReGammaIncLowerRegularized -2 0 x 0)");
        test("Q(1/2, x)", "(GammaIncRegularized 0.5 x)");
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
        test("γ(n, x)", "(GammaIncLower (Max n 0) x)");
        test(
            "|P(n, x + i y)|",
            "(AbsGammaIncLowerRegularized (Max n 0) 0 x y)",
        );
        test("Β(x, 2, 1/2)", "(BetaInc x 2 0.5)");
        test(
            "Β(x, n, 2)",
            "(BetaInc (UndefinedFor(Below0) x) (Max n 0) 2)",
        );
        test(
            "Β(x, 2, n)",
            "(BetaInc (IfThenElse (BooleLeZero (Add x -1)) (Min x 1) ¿) 2 n)",
        );
        test(
            "I(x, n, 2)",
            "(BetaIncRegularized (IfThenElse (BooleLtZero (Add 0.5 (Neg (Add n 2)))) (UndefinedFor(Below0) x) ¿) (Max n 0) 2)",
        );
        test(
            "|I(x + i y, n, 1/2)|",
            "(AbsBetaIncRegularized x y (Max n 0) 0 0.5 0)",
        );
        test(
            "|I(x + i y, 2 + i, n)|",
            "(AbsBetaIncRegularized x y 2 1 (Max n 0) 0)",
        );
        test(
            "|I(x + i y, n + i, 2)|",
            "(AbsBetaIncRegularized x y n 1 2 0)",
        );
        test(
            "|I(x + i y, n, m + 1/2)|",
            "(AbsBetaIncRegularized x y (Max n 0) 0 (Add 0.5 m) 0)",
        );
        test(
            "|I(x + i y, n + 1/2, m - 1/2)|",
            "(AbsBetaIncRegularized (IfThenElse (BooleLtZero (Add 0.5 (Neg (Add (Add 0.5 n) (Add -0.5 m))))) x ¿) y (Add 0.5 n) 0 (Add -0.5 m) 0)",
        );
        // Iₓ(-2, y) is 1 for all x ≠ 0.
        test("I(x, -2, y)", "(BetaIncRegularized x -2 y)");
        test("I(x, y, -2)", "(BetaIncRegularized x y -2)");
        // I_z(n, a) for n ∈ ℤ_{≤ 0} depends on whether a + n is an integer.
        test("|I(x + i y, n, x)|", "(AbsBetaIncRegularized x y n 0 x 0)");
        test(
            "|I(x + i y, m, n)|",
            "(AbsBetaIncRegularized (IfThenElse (BooleLtZero (Add 0.5 (Neg (Add m n)))) x ¿) y (Max m 0) 0 (Max n 0) 0)",
        );
        test("I(2 m - n, x)", "(BesselI (Abs (Sub (Mul 2 m) n)) x)");
        test("I(3 - n^2, x)", "(BesselI (Abs (Sub 3 (Sqr n))) x)");
        test("I(⌊n/2⌋, x)", "(BesselI (Abs (Floor (Mul 0.5 n))) x)");
        test("J(n/2, x)", "(BesselJ (Mul 0.5 n) x)");
        test("J(n^-1, x)", "(BesselJ (Recip n) x)");
        test(
            "J(gcd(m, n) - 3, x)",
            "(Mul (Pow -1 (Min (Add -3 (Gcd m n)) 0)) (BesselJ (Abs (Add -3 (Gcd m n))) x))",
        );
        test("J(|n|, x)", "(BesselJ (Abs n) x)");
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
            "Γ(log(10, 100), x)",
            "(Mul (ReGammaInc @ 0 x 0) (IfThenElse (BooleLeZero (Neg x)) 1 @))",
        );
        test("Γ(-log(10, 100), x)", "(GammaInc @ x)");
        test(
            "Q(-log(10, 100), x)",
            "(Mul (ReGammaIncRegularized @ 0 x 0) (IfThenElse (BooleLtZero (Neg x)) 1 @))",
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
