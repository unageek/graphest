use crate::{
    ast::{BinaryOp, Expr, NaryOp, NullaryOp, UnaryOp, ValueType},
    binary, bool_constant, constant, nary, nullary, quaternary,
    real::Real,
    ternary, unary,
    visit::{transform_vec, traverse_expr_mut, VisitCache, VisitMut},
};
use inari::{DecInterval, Decoration};

/// Performs constant folding; see [`simplify`] for which subexpressions are folded.
/// Returns `true` if `e` is modified.
///
/// [`simplify`]: crate::visit::simplify
pub(super) fn fold_constant(e: &mut Expr) -> bool {
    let mut v = FoldConstant::default();
    v.visit_expr_mut(e);
    v.modified
}

#[derive(Default)]
struct FoldConstant {
    modified: bool,
    cache: VisitCache,
}

impl VisitMut for FoldConstant {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use NaryOp::*;
        traverse_expr_mut(self, e);

        if let nary!(op @ (MaxN | MinN | Plus | Times), xs) = e {
            if let [_, constant!(_), ..] = &mut xs[..] {
                let f = match op {
                    MaxN => Real::max,
                    MinN => Real::min,
                    Plus => Real::add,
                    Times => Real::mul,
                    _ => unreachable!(),
                };
                self.modified |= transform_vec(xs, |x, y| {
                    let (constant!(a), constant!(b)) = (&*x, &*y) else {
                        return None;
                    };
                    let c = f(a.clone(), b.clone());
                    (c.is_exact() || !a.is_exact() || !b.is_exact()).then(|| Expr::constant(c))
                });
            }
        }

        if is_undefined_by_operand(e) {
            *e = Expr::undefined();
            self.modified = true;
            return;
        }
        if !e.constant || matches!(e, bool_constant!(_) | constant!(_) | nullary!(_)) {
            return;
        }
        if let Some(x) = Self::fold(e) {
            *e = x;
            self.modified = true;
        }
    }
}

impl FoldConstant {
    /// Returns `e` folded into a constant, or `None` if it is kept as it is.
    fn fold(e: &Expr) -> Option<Expr> {
        use {BinaryOp::*, NullaryOp::*, UnaryOp::*};
        match e {
            // log(e) → 1
            unary!(Ln, nullary!(E)) => Some(Expr::one()),
            unary!(Not, bool_constant!(a)) => Some(Expr::bool_constant(!a)),
            binary!(op @ (Eq | Le | Lt), x, constant!(b)) if b.to_f64() == Some(0.0) => {
                let a = x.eval()?;
                let certainly_true = match op {
                    Eq => a.to_f64() == Some(0.0),
                    Le => {
                        a.interval_set().decoration() >= Decoration::Def
                            && a.interval_set().iter().all(|a| a.x.sup() <= 0.0)
                    }
                    Lt => {
                        a.interval_set().decoration() >= Decoration::Def
                            && a.interval_set().iter().all(|a| a.x.sup() < 0.0)
                    }
                    _ => unreachable!(),
                };
                let certainly_false = match op {
                    Eq => !a.interval_set().iter().any(|a| a.x.contains(0.0)),
                    Le => !a.interval_set().iter().any(|a| a.x.inf() <= 0.0),
                    Lt => !a.interval_set().iter().any(|a| a.x.inf() < 0.0),
                    _ => unreachable!(),
                };
                assert!(!(certainly_true && certainly_false));
                (certainly_true || certainly_false).then(|| Expr::bool_constant(certainly_true))
            }
            _ => {
                let x = e.eval()?;
                // Only fold constants which evaluate to the empty or a single interval
                // since the branch cut tracking is not possible with the AST.
                (x.interval_set().len() <= 1
                    && (x.is_exact()
                        || e.children()
                            .any(|x| matches!(x, constant!(a) if !a.is_exact()))))
                .then(|| Expr::constant(x.clone()))
            }
        }
    }
}

/// Returns `true` if `e` has an operand that is ¿ and is undefined for all values of the others,
/// which is tested by evaluating `e` with ℝ in place of each operand that is not constant.
fn is_undefined_by_operand(e: &Expr) -> bool {
    if e.constant
        || e.ty != ValueType::Real
        || !e.children().all(|x| x.ty == ValueType::Real)
        || !e
            .children()
            .any(|x| matches!(x, constant!(a) if a.interval_set().is_empty()))
    {
        return false;
    }

    let probe = |x: &Expr| {
        if x.constant {
            x.clone()
        } else {
            Expr::constant(DecInterval::ENTIRE.into())
        }
    };
    let f = match e {
        binary!(op, x, y) => Expr::binary(*op, probe(x), probe(y)),
        ternary!(op, x, y, z) => Expr::ternary(*op, probe(x), probe(y), probe(z)),
        quaternary!(op, x, y, z, w) => {
            Expr::quaternary(*op, probe(x), probe(y), probe(z), probe(w))
        }
        nary!(op, xs) => Expr::nary(*op, xs.iter().map(probe).collect()),
        _ => return false,
    };
    f.eval().is_some_and(|a| a.interval_set().is_empty())
}

#[cfg(test)]
mod tests {
    use crate::{context::Context, parse::parse_expr, visit::pre_transform};

    #[test]
    fn fold_constant() {
        let mut e = parse_expr("sin(1 + 1)", &[Context::builtin()]).unwrap();
        pre_transform(&mut e);
        assert!(super::fold_constant(&mut e));
        assert_eq!(format!("{}", e.dump_short()), "(Sin 2)");
        assert!(!super::fold_constant(&mut e));
    }
}
