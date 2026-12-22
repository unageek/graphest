use crate::{
    ast::{BinaryOp, Expr, NaryOp, UndefinedDomain},
    binary, constant, nary,
    rational_function::build_horner_form,
    visit::{make_power, strip_undefined_for, traverse_expr_mut, VisitCache, VisitMut},
};
use rug::{Integer, Rational};
use std::{collections::BTreeMap, mem::take};

/// Transforms `a₀ x^k₀ + a₁ x^k₁ + … + aₙ x^kₙ`, where `aᵢ` have no variables,
/// 0 < k₀ < k₁ < … < kₙ are integers, and x is exact, into its Horner form
/// `x^k₀ (a₀ + x^(k₁ - k₀) (a₁ + … + x^(kₙ - kₙ₋₁) aₙ))`.
/// More generally, a₀ x^r₀ + … + aₙ x^rₙ, where rᵢ ∈ ℚ are nonzero and have the same sign,
/// is regarded as a polynomial in w = x^(1/q) or x^(-1/q), where q is the least common
/// denominator of rᵢ, so that polynomials in x^-1 or √x are transformed as well.
/// If q > 1, the sum is undefined for x < 0, as is w. UndefinedFor(u)(x)^r is regarded as
/// x^r that is also undefined wherever u says, and w is made undefined wherever any term is;
/// see [`make_power`].
/// The Horner form can be wider than the original when x is bounded; for example, for x ∈ [-1, 1],
/// x^2 + x is enclosed in [-1, 2], whereas x (1 + x) is enclosed in [-2, 2].
///
/// Precondition: [`simplify`] has been applied to the expression.
///
/// [`simplify`]: crate::visit::simplify
pub fn horner_form(e: &mut Expr) {
    HornerForm::default().visit_expr_mut(e);
}

#[derive(Default)]
struct HornerForm {
    cache: VisitCache,
}

impl VisitMut for HornerForm {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        use {BinaryOp::*, NaryOp::*};
        traverse_expr_mut(self, e);

        // Returns `(x, r, u, a)` if `term` is of the form `a UndefinedFor(u)(x)^r`,
        // where `a` has no variables and r ∈ ℚ is nonzero.
        fn power_monomial(term: &Expr) -> Option<(&Expr, Rational, UndefinedDomain, Expr)> {
            if term.constant {
                return None;
            }
            let (a, x) = match term {
                nary!(Times, ys) => {
                    let (cs, xs): (Vec<_>, Vec<_>) = ys.iter().partition(|y| y.constant);
                    match xs[..] {
                        [x] => (Expr::product(cs.into_iter().cloned().collect()), x),
                        _ => (Expr::one(), term),
                    }
                }
                _ => (Expr::one(), term),
            };
            let (x, r) = match x {
                binary!(Pow, x, constant!(r)) if r.rational().is_some_and(|r| *r != 0) => {
                    (x, r.rational()?.clone())
                }
                _ => (x, Rational::from(1)),
            };
            let (x, u) = strip_undefined_for(x);
            Some((x, r, u, a))
        }

        // Returns the Horner form of the sum of the terms with indices `is`, which are monomials
        // in `x` with exponents of the same sign as `sign`, and the indices of the terms
        // it includes, if they have at least two distinct degrees.
        // The terms whose degrees do not fit in `u32` are excluded, and so are the terms
        // with non-integer exponents if their common denominator does not fit in `u32`.
        fn horner(xs: &[Expr], x: &Expr, sign: i32, is: &[usize]) -> Option<(Expr, Vec<usize>)> {
            let mut ts = is
                .iter()
                .map(|&i| {
                    let (_, r, u, a) = power_monomial(&xs[i]).unwrap();
                    (i, r, u, a)
                })
                .collect::<Vec<_>>();
            let common_denom = |ts: &[(usize, Rational, UndefinedDomain, Expr)]| {
                ts.iter()
                    .fold(Integer::from(1), |q, (_, r, _, _)| q.lcm(r.denom()))
                    .to_u32()
            };
            let degree = |r: &Rational, q: u32| {
                let k = Rational::from(r * q);
                if k.is_integer() {
                    k.numer().as_abs().to_u32()
                } else {
                    None
                }
            };
            let q = common_denom(&ts).unwrap_or(1);
            ts.retain(|(_, r, _, _)| degree(r, q).is_some());
            // The common denominator of the remaining terms divides `q`.
            let q = common_denom(&ts).unwrap();
            let u = ts.iter().fold(UndefinedDomain::NONE, |u, (_, r, v, _)| {
                u | *v | UndefinedDomain::of_power(r)
            });
            let is = ts.iter().map(|(i, _, _, _)| *i).collect::<Vec<_>>();
            // Terms of the same degree, such as x^2 and UndefinedFor(At0)(x)^2, are combined.
            let mut cs = BTreeMap::<u32, Vec<Expr>>::new();
            for (_, r, _, a) in ts {
                cs.entry(degree(&r, q).unwrap()).or_default().push(a);
            }
            if cs.len() < 2 {
                return None;
            }
            let ts = cs.into_iter().map(|(k, cs)| (k, Expr::sum(cs))).collect();
            let w = make_power(x, Rational::from((sign, q)), u)?;
            Some((build_horner_form(&w, ts), is))
        }

        let nary!(Plus, xs) = e else {
            return;
        };
        let mut groups: Vec<((&Expr, i32), Vec<usize>)> = vec![];
        for (i, term) in xs.iter().enumerate() {
            match power_monomial(term) {
                // See `simplify_sum` for why x must be exact.
                Some((x, r, _, _)) if x.exact => {
                    let key = (x, r.cmp0() as i32);
                    match groups.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, is)) => is.push(i),
                        None => groups.push((key, vec![i])),
                    }
                }
                _ => (),
            }
        }
        let horners = groups
            .into_iter()
            .filter_map(|((x, sign), is)| horner(xs, x, sign, &is))
            .collect::<Vec<_>>();
        if horners.is_empty() {
            return;
        }

        let mut keep = vec![true; xs.len()];
        for (_, is) in &horners {
            for &i in is {
                keep[i] = false;
            }
        }
        let mut keep = keep.into_iter();
        xs.retain(|_| keep.next().unwrap());
        xs.extend(horners.into_iter().map(|(h, _)| h));
        if let [x] = &mut xs[..] {
            *e = take(x);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        context::Context,
        parse::parse_expr,
        visit::{fold_symbolic_constants, pre_transform, simplify},
    };

    #[test]
    fn horner_form() {
        fn test(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            simplify(&mut e);
            super::horner_form(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }
        fn test_folded(input: &str, expected: &str) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            simplify(&mut e);
            fold_symbolic_constants(&mut e);
            super::horner_form(&mut e);
            simplify(&mut e);
            assert_eq!(format!("{}", e.dump_short()), expected);
        }

        test("t^2 - 2 t", "(Times t (Plus -2 t))");
        test("t^3 - 3 t + 1", "(Plus 1 (Times t (Plus -3 (Pow t 2))))");
        test(
            "x^5 - 2 x^3 + x^2",
            "(Times (Pow x 2) (Plus 1 (Times x (Plus -2 (Pow x 2)))))",
        );
        test(
            "2 x^2 + y - x^2 + 3 y^2",
            "(Plus (Pow x 2) (Times y (Plus 1 (Times 3 y))))",
        );
        test("sin(x)^2 + sin(x)", "(Times (Sin x) (Plus 1 (Sin x)))");
        test("x^2 - y^2", "(Plus (Pow x 2) (Times -1 (Pow y 2)))");
        test("x^-1 + x", "(Plus (Pow x -1) x)");
        test("x^-3 - x^-2", "(Times (Pow x -2) (Plus -1 (Pow x -1)))");
        test(
            "(1/x)^3 - (1/x)^2",
            "(Times (Pow x -2) (Plus -1 (Pow x -1)))",
        );
        test("sqrt(x) + x", "(Times (Pow x 0.5) (Plus 1 (Pow x 0.5)))");
        test(
            "x^(-3/2) - x^(-1/2)",
            "(Times (Pow x -0.5) (Plus -1 (Pow (UndefinedFor(Below0) x) -1)))",
        );
        test(
            "1/sqrt(x)^3 - 1/sqrt(x)",
            "(Times (Pow x -0.5) (Plus -1 (Pow (UndefinedFor(Below0) x) -1)))",
        );
        test(
            "x^(1/3) + x^(1/2) + x",
            "(Times (Pow x @) (Plus 1 (Times (Pow x @) (Plus 1 (Pow x 0.5)))))",
        );
        test(
            "sqrt(x)^-2 - sqrt(x)^-1",
            "(Times (Pow x -0.5) (Plus -1 (Pow x -0.5)))",
        );
        // Terms of the same degree are combined.
        test(
            "x^3 + x^2 + x^3/x",
            "(Times (Pow (UndefinedFor(At0) x) 2) (Plus 2 (UndefinedFor(At0) x)))",
        );
        // w is undefined wherever any term is.
        test(
            "x^2/x + sqrt(x)",
            "(Times (Pow (UndefinedFor(AtOrBelow0) x) 0.5) (Plus 1 (Pow (UndefinedFor(AtOrBelow0) x) 0.5)))",
        );
        // Terms whose degrees do not fit in u32 are excluded.
        test(
            "x^5000000000 + x^2 + x",
            "(Plus (Pow x 5000000000) (Times x (Plus 1 x)))",
        );
        test(
            "x^(5000000001/2) + x^2 + x",
            "(Plus (Pow x 2500000000.5) (Times x (Plus 1 x)))",
        );
        // Terms with non-integer exponents are excluded
        // if their common denominator does not fit in u32.
        test("x^(1/65537) + x^(1/65539)", "(Plus (Pow x @) (Pow x @))");
        test(
            "x^(1/65537) + x^(1/65539) + x^2 + x",
            "(Plus (Pow x @) (Pow x @) (Times x (Plus 1 x)))",
        );
        test(
            "sqrt(2) x^2 + e x",
            "(Times x (Plus E (Times (Pow 2 0.5) x)))",
        );
        test(
            "sin(x + e)^2 + sin(x + e)",
            "(Times (Sin (Plus E x)) (Plus 1 (Sin (Plus E x))))",
        );
        test("e x + π x + x^2", "(Times x (Plus @ E x))");
        // Once they are folded, bases that are not exact are not regarded as equal,
        // since distinct constants can have the same enclosure.
        test_folded(
            "sin(x + e)^2 + sin(x + e)",
            "(Plus (Sin (Plus @ x)) (Pow (Sin (Plus @ x)) 2))",
        );
    }
}
