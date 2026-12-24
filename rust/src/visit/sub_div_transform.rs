use crate::{
    ast::{BinaryOp, Expr, NaryOp, UnaryOp},
    binary, constant, nary, vars,
    vars::VarSet,
    visit::{traverse_expr_mut, VisitCache, VisitMut},
};
use rug::Rational;

/// Replaces arithmetic expressions with [`UnaryOp::Neg`], [`BinaryOp::Sub`], [`UnaryOp::Recip`]
/// and [`BinaryOp::Div`], whenever appropriate.
pub fn sub_div_transform(e: &mut Expr) {
    SubDivTransform::default().visit_expr_mut(e);
}

#[derive(Default)]
struct SubDivTransform {
    cache: VisitCache,
}

impl VisitMut for SubDivTransform {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*, UnaryOp::*};
        traverse_expr_mut(self, e);

        match e {
            nary!(Plus, xs) => {
                let (lhs, rhs) =
                    xs.drain(..)
                        .fold((vec![], vec![]), |(mut lhs, mut rhs), mut e| {
                            match e {
                                nary!(Times, ref mut xs) => match &xs[..] {
                                    [constant!(a), ..] if a.to_f64() == Some(-1.0) => {
                                        rhs.push(Expr::product(xs.drain(1..).collect()));
                                    }
                                    _ => lhs.push(e),
                                },
                                _ => {
                                    lhs.push(e);
                                }
                            }
                            (lhs, rhs)
                        });

                *e = if lhs.is_empty() {
                    Expr::unary(Neg, Expr::sum(rhs))
                } else if rhs.is_empty() {
                    Expr::sum(lhs)
                } else {
                    Expr::binary(Sub, Expr::sum(lhs), Expr::sum(rhs))
                };
            }
            nary!(Times, xs) => {
                const INTEGER_PARAMS: VarSet = vars!(VarSet::M | VarSet::N);
                let is_integer_param_term = xs.iter().all(|x| INTEGER_PARAMS.contains(x.vars));
                let (num, den) = xs
                    .drain(..)
                    .fold((vec![], vec![]), |(mut num, mut den), e| {
                        match &e {
                            binary!(Pow, x, y @ constant!(a)) if test_rational(y, |x| *x < 0.0) => {
                                let factor =
                                    Expr::binary(Pow, x.clone(), Expr::constant(-a.clone()));
                                den.push(factor)
                            }
                            // Let u ≠ 0 be the product of the factors other than `e`.
                            // If u is a multiple of q, (p u)/q is evaluated exactly.
                            // (p/q) u is not, unless q is an integer power of 2.
                            constant!(a)
                                if is_integer_param_term
                                    && test_rational(&e, |x| !x.denom().is_power_of_two()) =>
                            {
                                let (p, q) = a.rational().unwrap().clone().into_numer_denom();
                                num.push(Expr::constant(Rational::from(p).into()));
                                den.push(Expr::constant(Rational::from(q).into()));
                            }
                            _ => {
                                num.push(e);
                            }
                        }
                        (num, den)
                    });

                *e = if num.is_empty() {
                    Expr::unary(Recip, Expr::product(den))
                } else if den.is_empty() {
                    Expr::product(num)
                } else {
                    Expr::binary(Div, Expr::product(num), Expr::product(den))
                };
            }
            _ => (),
        }
    }
}

/// If `x` represents a rational number, returns `f` applied to the [`Rational`] value;
/// otherwise, returns `false`.
fn test_rational<F>(x: &Expr, f: F) -> bool
where
    F: Fn(&Rational) -> bool,
{
    if let constant!(x) = x {
        if let Some(x) = x.rational() {
            return f(x);
        }
    }
    false
}
