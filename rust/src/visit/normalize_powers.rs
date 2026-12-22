use crate::{
    ast::{BinaryOp, Expr, ValueType},
    binary, constant,
    visit::{simplify, traverse_expr_mut, VisitCache, VisitMut},
};
use std::mem::take;

/// Normalizes powers as follows:
///
/// - Folds the constant exponents of powers, so that [`RewriteFractions`],
///   [`rewrite_rational_functions`], and [`ExpandComplexFunctions`] recognize them.
/// - Transforms `(z^a)^-1` into `z^-a`, where `z` is complex and `a` is a positive rational number.
///   Near z = 0, z^a is enclosed in a small box around 0, whose reciprocal loses the argument of z^a,
///   whereas z^-a keeps it, as it is expanded via log(z), possibly in addition to products,
///   unless a = 1; see [`ExpandComplexFunctions`].
///
/// Precondition: [`pre_transform`] has been applied to the expression.
///
/// [`ExpandComplexFunctions`]: crate::visit::ExpandComplexFunctions
/// [`pre_transform`]: crate::visit::pre_transform()
/// [`RewriteFractions`]: crate::visit::RewriteFractions
/// [`rewrite_rational_functions`]: crate::visit::rewrite_rational_functions()
pub(super) fn normalize_powers(e: &mut Expr) {
    NormalizePowers::default().visit_expr_mut(e);
}

#[derive(Default)]
struct NormalizePowers {
    cache: VisitCache,
}

impl VisitMut for NormalizePowers {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use BinaryOp::*;
        traverse_expr_mut(self, e);

        if let binary!(Pow, _, y) = e {
            if y.constant && !matches!(y, constant!(_)) {
                let mut a = y.clone();
                simplify(&mut a);
                if let constant!(_) = a {
                    *y = a;
                }
            }
        }

        if let binary!(Pow, binary!(Pow, z, constant!(a)), constant!(b)) = e {
            if z.ty == ValueType::Complex
                && b.to_f64() == Some(-1.0)
                && a.rational().is_some_and(|q| *q > 0)
            {
                *e = Expr::binary(Pow, take(z), Expr::constant(-a.clone()));
            }
        }
    }
}
