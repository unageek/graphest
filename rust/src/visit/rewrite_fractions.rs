use crate::{
    algebra::Polynomial,
    ast::{BinaryOp, Expr, NaryOp, TernaryOp, ValueType},
    binary, constant, nary, ternary,
    visit::{
        replace_all, split_coefficient, traverse_expr_mut, ExpandComplexFunctions, VisitCache,
        VisitMut,
    },
};
use std::collections::HashMap;

/// Transforms `z 1/w` into `intersect(z 1/w, q + r 1/w)` if z = q w + r for some constants q and r.
///
/// Where both z and w are large, z 1/w is as wide as ∞/∞, whereas q + r 1/w is tight.
/// Near the zeros of z, the latter suffers from cancellation, whereas the former is tight.
///
/// z 1/w is sought among the factors of each product, including those of the products nested in it:
/// 1/w is one of them, and z is either the product of all the others or one of them.
/// 1/w is either `w^-1` or `u^-a` with w = u^a, where `u` is complex and `a` is a positive
/// rational number, into which [`normalize_powers`] transforms `(u^a)^-1`.
/// Nested products are visited first, so the fraction in `(z / w) y` is found even if z is a product.
///
/// Whether z = q w + r is tested on z and w expanded by [`ExpandComplexFunctions`]
/// and converted to polynomials; see [`Self::polynomial`].
///
/// Precondition: [`normalize_powers`] has been applied to the expression.
///
/// [`normalize_powers`]: crate::visit::normalize_powers()
pub(crate) struct RewriteFractions<'a> {
    expander: &'a mut ExpandComplexFunctions,
    polynomials: HashMap<Expr, Option<Polynomial>>,
    cache: VisitCache,
}

impl<'a> RewriteFractions<'a> {
    pub(crate) fn new(expander: &'a mut ExpandComplexFunctions) -> Self {
        Self {
            expander,
            polynomials: HashMap::new(),
            cache: VisitCache::default(),
        }
    }
}

impl VisitMut for RewriteFractions<'_> {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        traverse_expr_mut(self, e);

        while let Some(new_e) = self.rewrite_fraction(e) {
            *e = new_e;
        }
    }
}

impl RewriteFractions<'_> {
    /// Returns `e` with a fraction z 1/w among its factors transformed, if there is any.
    fn rewrite_fraction(&mut self, e: &Expr) -> Option<Expr> {
        use {BinaryOp::*, NaryOp::*};

        fn collect_factors<'a>(e: &'a Expr, xs: &mut Vec<&'a Expr>) {
            match e {
                nary!(Times, ys) => ys.iter().for_each(|y| collect_factors(y, xs)),
                _ => xs.push(e),
            }
        }
        let mut xs = vec![];
        collect_factors(e, &mut xs);

        for j in 0..xs.len() {
            let w = match xs[j] {
                binary!(Pow, w, constant!(a)) if a.to_f64() == Some(-1.0) => w.clone(),
                binary!(Pow, u, constant!(a))
                    if u.ty == ValueType::Complex && a.rational().is_some_and(|q| *q < 0) =>
                {
                    Expr::binary(Pow, u.clone(), Expr::constant(-a.clone()))
                }
                _ => continue,
            };
            let winv = xs[j];
            let others = (0..xs.len()).filter(|&i| i != j).collect::<Vec<_>>();
            let mut numerators = vec![others.clone()];
            if others.len() > 1 {
                numerators.extend(others.iter().map(|&i| vec![i]));
            }
            let mut w_poly = None;
            for zs in numerators {
                let z = Expr::product(zs.iter().map(|&i| xs[i].clone()).collect());
                // Skip z with a variable that w does not have,
                // for which z = q w + r holds only if the variable cancels out.
                if !w.vars.contains(z.vars) {
                    continue;
                }
                let Some(w_poly) = w_poly.get_or_insert_with(|| self.polynomial(&w)) else {
                    continue;
                };
                let Some(z_poly) = self.polynomial(&z) else {
                    continue;
                };
                let Some((q, r)) = z_poly.divide(w_poly) else {
                    continue;
                };
                let complex = z.ty == ValueType::Complex || w.ty == ValueType::Complex;
                let z_winv = Expr::product(vec![z, winv.clone()]);
                let r_winv = Expr::product(vec![r.to_expr(complex), winv.clone()]);
                let q_plus_r_winv = Expr::sum(vec![q.to_expr(complex), r_winv]);
                let inter = Expr::binary(Intersect, z_winv, q_plus_r_winv);

                let mut factors = (0..xs.len())
                    .filter(|i| *i != j && !zs.contains(i))
                    .map(|i| xs[i].clone())
                    .collect::<Vec<_>>();
                factors.push(inter);
                return Some(Expr::product(factors));
            }
        }
        None
    }

    /// Returns `e` expanded and converted to a polynomial, whose indeterminates are
    /// the subexpressions other than constants, sums, products, and positive integer powers.
    fn polynomial(&mut self, e: &Expr) -> Option<Polynomial> {
        use TernaryOp::*;
        let mut e = self.expander.expanded(e);
        let is_zero = |x: &Expr| matches!(x, constant!(a) if a.to_f64() == Some(0.0));
        replace_all(&mut e, |x| {
            let ternary!(IfThenElse, cond, t, f) = x else {
                return None;
            };
            // if(c, b t, 0) → b if(c, t, 0)
            // if(c, 0, b f) → b if(c, 0, f)
            let (b, t, f) = if is_zero(f) {
                let (b, t) = split_coefficient(t.clone());
                (b, t, f.clone())
            } else if is_zero(t) {
                let (b, f) = split_coefficient(f.clone());
                (b, t.clone(), f)
            } else {
                return None;
            };
            // b 0 = 0 holds only if b is defined.
            b.totally_defined
                .then(|| Expr::product(vec![b, Expr::ternary(IfThenElse, cond.clone(), t, f)]))
        });
        Polynomial::from_expr(&e, &mut self.polynomials, &mut |_| true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        context::{Context, Def},
        parse::parse_expr,
        visit::{normalize_powers, pre_transform, simplify},
    };

    #[test]
    fn rewrite_fractions_with_reciprocal_powers() {
        let ctx = Context::new().def("intersect", Def::binary(BinaryOp::Intersect));
        let mut v = ExpandComplexFunctions::default();
        let mut rewrite = |input: &str, rewrite_fractions: bool| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            normalize_powers(&mut e);
            if rewrite_fractions {
                RewriteFractions::new(&mut v).visit_expr_mut(&mut e);
            }
            e
        };

        // z / w = q + r / w, where 1 / u^a has been transformed into u^-a.
        for (input, expected) in [
            (
                "((x + i y)^2 + 1) / (x + i y)^2",
                "intersect(((x + i y)^2 + 1) (x + i y)^-2, 1 + (x + i y)^-2)",
            ),
            (
                "((x + y i)^2 + 1) / (x + i y)^2",
                "intersect(((x + y i)^2 + 1) (x + i y)^-2, 1 + (x + i y)^-2)",
            ),
            (
                "(sqrt(x + i y) + 1) / sqrt(x + i y)",
                "intersect((sqrt(x + i y) + 1) (x + i y)^(-1/2), 1 + (x + i y)^(-1/2))",
            ),
            (
                "(2 sqrt(x + i y) - 1) / sqrt(x + i y)",
                "intersect((2 sqrt(x + i y) - 1) (x + i y)^(-1/2), 2 - (x + i y)^(-1/2))",
            ),
            (
                "(2 if(x < 0, 0, 3 x) + 1) / (if(x < 0, 0, x) + i)",
                "intersect((2 if(x < 0, 0, 3 x) + 1) / (if(x < 0, 0, x) + i), 6 + (1 - 6 i) / (if(x < 0, 0, x) + i))",
            ),
            (
                "(x if(x < 0, 0, 1) + 3) / (if(x < 0, 0, x) + i)",
                "intersect((x if(x < 0, 0, 1) + 3) / (if(x < 0, 0, x) + i), 1 + (3 - i) / (if(x < 0, 0, x) + i))",
            ),
            (
                "(if(x < 0, 0, 2) + 3) / (if(x < 0, 0, 1) + i)",
                "intersect((if(x < 0, 0, 2) + 3) / (if(x < 0, 0, 1) + i), 2 + (3 - 2 i) / (if(x < 0, 0, 1) + i))",
            ),
            (
                "(if(x < 0, 0, 2 x) + 3) / (if(x < 0, 0, x) + i)",
                "intersect((if(x < 0, 0, 2 x) + 3) / (if(x < 0, 0, x) + i), 2 + (3 - 2 i) / (if(x < 0, 0, x) + i))",
            ),
            (
                "(2 if(x < 0, x + i y, 0) + 1) / if(x < 0, x + i y, 0)",
                "intersect((2 if(x < 0, x + i y, 0) + 1) / if(x < 0, x + i y, 0), 2 + 1 / if(x < 0, x + i y, 0))",
            ),
            (
                "(sin(x + e) + i y + 1) / (sin(x + e) + i y)",
                "intersect((sin(x + e) + i y + 1) / (sin(x + e) + i y), 1 + 1 / (sin(x + e) + i y))",
            ),
        ] {
            let mut actual = rewrite(input, true);
            let mut expected = rewrite(expected, false);
            for e in [&mut actual, &mut expected] {
                ExpandComplexFunctions::default().visit_expr_mut(e);
                simplify(e);
            }
            assert_eq!(actual, expected, "{input}");
        }

        // Terms and factors without variables are constants, which are kept symbolic,
        // even if their values consist of multiple intervals.
        for input in [
            "(x + i y + e) / (x + i y)",
            "(e (x + i y) + 1) / (x + i y)",
            "(x + i y + 1) / (log(2) (x + i y))",
            "(x + i y + floor(sin(1)/sin(1))) / (x + i y)",
            "(x + y + 1) / (-e x - e y + 1)",
        ] {
            let e = rewrite(input, true);
            assert!(
                format!("{}", e.dump_short()).contains("Intersect"),
                "{input}"
            );
        }

        // Not rewritten, since the coefficient of x in the denominator can be zero,
        // as it is in fact.
        let e = rewrite("(x + 1) / ((log(e^2) - 2) x + 1)", true);
        assert!(!format!("{}", e.dump_short()).contains("Intersect"));

        // Not rewritten, since distinct constants can have the same enclosure.
        let e = rewrite(
            "(sin(x + cos(10^-20)) + i y) / (sin(x + cos(2 10^-20)) + i y)",
            true,
        );
        assert!(!format!("{}", e.dump_short()).contains("Intersect"));

        // The same, where z has been transformed by `RewriteFractions` itself.
        let z = "((x + i y + 1) / (x + i y))";
        let e = rewrite(&format!("({z}^2 + 1) / {z}^2"), true);
        assert!(
            matches!(&e, binary!(BinaryOp::Intersect, _, _)),
            "{}",
            e.dump_short()
        );
    }
}
