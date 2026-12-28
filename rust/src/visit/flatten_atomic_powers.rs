use crate::{
    ast::{Expr, UndefinedDomain, ValueType},
    visit::{
        is_atomic_fractional_power, make_power, rational_power, rational_power_raw,
        traverse_expr_mut, VisitCache, VisitMut,
    },
};

/// Rewrites (c^a)^n /; a ∈ ℚ \ ℤ ∧ n ∈ ℤ ∧ a n ∈ ℤ → c^(a n), where c is a real constant,
/// e.g., (√2)^2 → 2. Returns `true` if `e` is modified.
///
/// This is applied only where the other rules of [`simplify`] no longer apply,
/// so that the powers of c^a in each product have been collected into one,
/// e.g., √2 √2 (√2)^-1 → √2 rather than 2 (√2)^-1; see [`is_atomic_fractional_power`].
///
/// [`simplify`]: crate::visit::simplify
pub(super) fn flatten_atomic_powers(e: &mut Expr) -> bool {
    let mut v = FlattenAtomicPowers::default();
    v.visit_expr_mut(e);
    v.modified
}

#[derive(Default)]
struct FlattenAtomicPowers {
    modified: bool,
    cache: VisitCache,
}

impl VisitMut for FlattenAtomicPowers {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        traverse_expr_mut(self, e);

        let (x, Some(n), UndefinedDomain::NONE) = rational_power(e) else {
            return;
        };
        if !n.is_integer() || !is_atomic_fractional_power(x) {
            return;
        }
        let n = n.clone();
        let (c, Some(a), u) = rational_power_raw(x) else {
            return;
        };
        let an = a.clone() * &n;
        if !(c.constant && c.ty == ValueType::Real && an.is_integer()) {
            return;
        }
        let required = u | UndefinedDomain::of_power(a) | UndefinedDomain::of_power(&n);
        if let Some(z) = make_power(c, an, required) {
            *e = z;
            self.modified = true;
        }
    }
}
