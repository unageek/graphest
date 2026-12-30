use crate::{
    ast::{BinaryOp, Expr, NaryOp},
    binary, nary,
    visit::{traverse_expr_mut, VisitCache, VisitMut},
};

/// Transforms `M1 ... Mn = 0` into `M1' ... Mn' = 0`,
/// where `Mi = mod(xi, yi)` and `Mi' = mod_centered(xi, yi)`.
/// `mod_centered(x, y)` is a single operation that computes `mod(x + y / 2, y) - y / 2`.
/// It gives a tighter enclosure than evaluating that expression as written,
/// in which `y` occurs three times.
///
/// Precondition: [`pre_transform`], [`normalize_relational_exprs`], and then [`simplify`]
/// have been applied to the expression.
///
/// It might be better to also apply [`expand_boole`] before this one,
/// since transforming equations in the conditions of `if` expressions
/// is not likely to improve the quality of the output.
///
/// [`expand_boole`]: crate::visit::expand_boole()
/// [`normalize_relational_exprs`]: crate::visit::normalize_relational_exprs()
/// [`pre_transform`]: crate::visit::pre_transform()
/// [`simplify`]: crate::visit::simplify
pub fn mod_eq_transform(e: &mut Expr) {
    ModEqTransform::default().visit_expr_mut(e);
}

#[derive(Default)]
struct ModEqTransform {
    cache: VisitCache,
}

impl VisitMut for ModEqTransform {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*};
        traverse_expr_mut(self, e);

        if let binary!(Eq, z, _) = e {
            match &*z {
                binary!(Mod, _, _) => {
                    *z = Self::center(z);
                }
                nary!(Times, zs) if zs.iter().all(|z| matches!(z, binary!(Mod, _, _))) => {
                    *z = Expr::product(zs.iter().map(Self::center).collect());
                }
                _ => (),
            }
        }
    }
}

impl ModEqTransform {
    /// Returns `mod_centered(x, y)`, where `z` is `mod(x, y)`.
    fn center(z: &Expr) -> Expr {
        use BinaryOp::*;
        let binary!(Mod, x, y) = z else {
            unreachable!()
        };
        Expr::binary(ModCentered, x.clone(), y.clone())
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        context::{Context, Def, VarProps},
        parse::parse_expr,
        visit::pre_transform,
    };

    #[test]
    fn mod_eq_transform() {
        let ctx = Context::new()
            .def(["z"], Def::var("z", VarProps::default()))
            .def(["w"], Def::var("w", VarProps::default()));

        let test = |input, expected| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            super::mod_eq_transform(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        };

        test("mod(x, y) = 0", "(Eq (ModCentered x y) 0)");
        test(
            "mod(x, y) mod(z, w) = 0",
            "(Eq (Times (ModCentered x y) (ModCentered z w)) 0)",
        );
    }
}
