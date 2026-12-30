use crate::{
    ast::{
        BinaryOp, ComplexPart, Expr, JacobiLetter, NaryOp, QuaternaryComplexOp, QuaternaryOp,
        SenaryComplexOp, TernaryComplexOp, TernaryOp, UnaryOp,
    },
    binary, constant, error, nary, pown, quaternary, rational_ops,
    real::Real,
    rootn, ternary, unary, uninit, var,
    vars::VarSet,
    visit::{expand_boole, normalize_relational_exprs, simplify},
};
use inari::{const_interval, interval, Interval};
use itertools::Itertools;
use rug::{Integer, Rational};
use std::{collections::HashMap, slice};

/// The ranges of the parameters that need to be covered to plot the graph of a relation.
pub struct ParamRanges {
    pub m_range: Interval,
    pub n_range: Interval,
    pub n_theta_range: Interval,
    pub t_range: Interval,
}

impl ParamRanges {
    /// Returns ranges such that restricting all the parameters to them
    /// does not change the graph of `e`.
    ///
    /// Precondition: [`pre_transform`] has been applied to `e`.
    ///
    /// [`pre_transform`]: crate::visit::pre_transform()
    pub fn new(e: &Expr) -> Self {
        Self {
            m_range: integer_param_range(e, VarSet::M),
            n_range: integer_param_range(e, VarSet::N),
            n_theta_range: integer_param_range(e, VarSet::N_THETA),
            t_range: real_param_range(e),
        }
    }
}

/// Returns a range such that restricting the integer parameter `param` to it
/// does not change the graph of `e` for any fixed values of the other integer parameters.
/// Each endpoint of the range is either an integer or ±∞.
///
/// Precondition: [`pre_transform`] has been applied to `e`.
///
/// [`pre_transform`]: crate::visit::pre_transform()
fn integer_param_range(e: &Expr, param: VarSet) -> Interval {
    let (mut lower, mut upper, others) = extract_bounds(e, param);

    if param == VarSet::N_THETA {
        // `expand_polar_coords` will replace θ with 2π n_θ + φ, where φ ∈ [-π, 2π].
        // Therefore, n_θ = θ / 2π - φ / 2π, where φ / 2π ∈ [-1/2, 1].
        let to_n_theta = |a| a / Interval::TAU - const_interval!(-0.5, 1.0);
        lower = lower.map(to_n_theta);
        upper = upper.map(to_n_theta);
    }

    // The least integer n that satisfies n ≥ a or n > a is in [a, a + 1].
    // The greatest integer n that satisfies n ≤ b or n < b is in [b - 1, b].
    const UNIT: Interval = const_interval!(0.0, 1.0);
    let first = lower.map(|a| a + UNIT);
    let last = upper.map(|b| b - UNIT);

    // Let p be the period. Every n differs by a multiple of p from one of any p consecutive integers.
    // If fewer than p integers satisfy the bounds, the range contains all of them.
    let period = integer_param_period(&others, param);
    let width = period.map(|p| rational_ops::to_interval(&Rational::from(p - 1)));
    range_of_width(first, last, width).trunc()
}

/// Returns an integer p > 0 such that (e /. n → n + p) ~ e,
/// where n is the integer parameter `param`, or [`None`] if no such p is found.
/// e₁ ~ e₂ means that the relations e₁ and e₂ have the same graph for any fixed values
/// of the integer parameters.
///
/// Precondition: [`pre_transform`] has been applied to `e`.
///
/// [`pre_transform`]: crate::visit::pre_transform()
fn integer_param_period(e: &Expr, param: VarSet) -> Option<Integer> {
    // Let S(p) denote the substitution {n → n + p, t → t + r p} for some r ∈ ℝ.
    // As t takes every real value, so does t + r p. Thus (e /. n → n + p) ~ (e /. S(p)).
    // Therefore, if (e /. S(p)) = e, then (e /. n → n + p) ~ e.
    //
    // Some p > 0 can satisfy (e /. S(p)) = e for another r even if no p > 0 satisfies it for r = 0.
    // If r = -a / b, S(p) does not change a sum a n + b t.
    // For example, r = -1 for the sum n + t in e = (x = cosh(n + t) ∧ y = sin(π/5 n)):
    //
    // - No p > 0 satisfies the equation for r = 0.
    // - p = 10 satisfies the equation for r = -1.

    // `expand_polar_coords` will replace θ with 2π n_θ + …,
    // thus n_θ → n_θ + 1 has the same effect on `e` as θ → θ + 2π.
    let c = if param == VarSet::N_THETA {
        Expr::tau()
    } else {
        Expr::one()
    };

    let mut rs = vec![Expr::zero()];
    let mut n_quasi_periods = QuasiPeriods::new(vec![(param, c.clone())]);
    let mut t_quasi_periods = QuasiPeriods::new(vec![(VarSet::T, Expr::one())]);
    for x in e.subexprs() {
        match x {
            nary!(NaryOp::Plus, _) => match (n_quasi_periods.get(x), t_quasi_periods.get(x)) {
                (Some((a, _)), Some((b, _))) if b.is_certainly_nonzero() => {
                    let r = simplified(-a / b);
                    if !rs.contains(&r) {
                        rs.push(r);
                    }
                }
                _ => (),
            },
            _ => (),
        }
    }

    rs.into_iter()
        .filter_map(|r| {
            let shift = vec![(param, c.clone()), (VarSet::T, r)];
            let (_, period) = QuasiPeriods::new(shift).get(e)?;
            let period = period.eval()?.rational()?;
            let p = if period.is_zero() {
                1.into()
            } else {
                period.numer().clone().abs()
            };
            // `p` is a multiple of `period`, or `period` is 0.
            // In both cases, (e /. S(p)) = e.
            Some(p)
        })
        // (e /. n → n + p) ~ e and (e /. n → n + q) ~ e imply (e /. n → n + p - q) ~ e.
        // Repeating the subtraction as in the Euclidean algorithm gives
        // (e /. n → n + gcd(p, q)) ~ e.
        .reduce(|p, q| p.gcd(&q))
}

/// Returns a range such that restricting the real parameter t to it
/// does not change the graph of `e` for any fixed values of the integer parameters.
///
/// Precondition: [`pre_transform`] has been applied to `e`.
///
/// [`pre_transform`]: crate::visit::pre_transform()
fn real_param_range(e: &Expr) -> Interval {
    let (lower, upper, others) = extract_bounds(e, VarSet::T);

    let bounded = lower.is_some() || upper.is_some();
    let period = QuasiPeriods::new(vec![(VarSet::T, Expr::one())])
        .get(&others)
        .and_then(|(_, p)| {
            // Any number is a period of `others` if p = 0. 0 cannot be used here,
            // since `range_of_width` would return [a, a] for the bound 0 < a < t.
            if p.is_certainly_zero() && bounded {
                Some(const_interval!(1.0, 1.0))
            } else {
                p.eval().map(|p| interval(p).abs())
            }
        });

    // Let a ≤ t ≤ b be the bounds, where each ≤ can be < instead.
    // Let p > 0 be the period of `others`.
    //
    // - If b - a ≤ p, the range is [a, b].
    // - If b - a > p, the range is [s, s + p], which contains at most one of a and b.
    //   Therefore, a < t and t < b exclude at most one of t = s and t = s + p.
    //   The other one is enough, since substituting them into `others` gives equivalent relations.
    range_of_width(lower, upper, period)
}

/// Returns (a, b, e') such that `e` is equivalent to a ≤ t ∧ t ≤ b ∧ e', where t is
/// the parameter `param`, or θ if `param` is [`VarSet::N_THETA`]. Each ≤ can be < instead.
/// a and b are given by intervals that contain them, or [`None`] if there is no such bound.
/// Only the conjuncts of `e` that compare t with a constant are included in the bounds.
///
/// Precondition: [`pre_transform`] has been applied to `e`.
///
/// [`pre_transform`]: crate::visit::pre_transform()
fn extract_bounds(e: &Expr, param: VarSet) -> (Option<Interval>, Option<Interval>, Expr) {
    use {BinaryOp::*, NaryOp::*};

    let conjuncts = match e {
        nary!(AndN, es) => &es[..],
        _ => slice::from_ref(e),
    };
    let is_param = |x: &Expr| matches!(x, var!(_)) && x.vars.contains(param);
    let constant = |x: &Expr| x.eval().map(interval).filter(|x| !x.is_empty());

    let mut lower = None;
    let mut upper = None;
    let mut others = vec![];
    for e in conjuncts {
        let (a, b) = match e {
            binary!(Ge | Gt, t, c) | binary!(Le | Lt, c, t) if is_param(t) => (constant(c), None),
            binary!(Le | Lt, t, c) | binary!(Ge | Gt, c, t) if is_param(t) => (None, constant(c)),
            binary!(Eq, t, c) | binary!(Eq, c, t) if is_param(t) => (constant(c), constant(c)),
            _ => (None, None),
        };
        if a.is_none() && b.is_none() {
            others.push(e.clone());
        }
        lower = lower.into_iter().chain(a).reduce(Interval::max);
        upper = upper.into_iter().chain(b).reduce(Interval::min);
    }
    let mut others = Expr::nary(AndN, others);
    normalize_relational_exprs(&mut others);
    expand_boole(&mut others);
    simplify(&mut others);
    (lower, upper, others)
}

/// Returns the tightest interval that encloses `x`.
fn interval(x: &Real) -> Interval {
    x.interval_set()
        .iter()
        .fold(Interval::EMPTY, |acc, x| acc.convex_hull(x.x))
}

/// Returns a range that contains [a, b] ∩ [s, s + w], where s = max(a, min(0, b - w)),
/// a ∈ `inf`, b ∈ `sup`, and w ∈ `width`.
/// a = -∞, b = ∞, and w = ∞ if `inf`, `sup`, and `width` are not given, respectively.
///
/// If b - a ≥ w, s is the number in [a, b - w] that is closest to 0,
/// and the intersection is [s, s + w]. Otherwise, the intersection is [a, b].
fn range_of_width(
    inf: Option<Interval>,
    sup: Option<Interval>,
    width: Option<Interval>,
) -> Interval {
    let mut x = inf.map_or(f64::NEG_INFINITY, |a| a.inf());
    let mut y = sup.map_or(f64::INFINITY, |b| b.sup());
    if let Some(w) = width {
        let mut s = const_interval!(0.0, 0.0);
        if let Some(b) = sup {
            s = s.min(b - w);
        }
        if let Some(a) = inf {
            s = s.max(a);
        }
        x = s.inf();
        y = y.min((s + w).sup());
    }
    // Empty ranges are not supported.
    interval!(x, y).unwrap_or(const_interval!(0.0, 0.0))
}

/// Finds the quasi-periods of expressions.
/// A quasi-period of a function f is a number p such that f(t + p) - f(t) is constant.
struct QuasiPeriods {
    shift: Vec<(VarSet, Expr)>,
    cache: HashMap<Expr, Option<(Expr, Expr)>>,
}

impl QuasiPeriods {
    fn new(shift: Vec<(VarSet, Expr)>) -> Self {
        Self {
            shift,
            cache: HashMap::new(),
        }
    }

    /// Returns the result for a function of several operands from the results for the operands.
    fn combine(operands: impl IntoIterator<Item = Option<(Expr, Expr)>>) -> Option<(Expr, Expr)> {
        let p = operands.into_iter().try_fold(Expr::zero(), |p, x| {
            let (a, q) = x?;
            if !a.is_certainly_zero() {
                return None;
            }
            Self::common_period(p, q)
        })?;
        Some((Expr::zero(), p))
    }

    /// Returns a common period of two functions with the periods `p` and `q`.
    fn common_period(p: Expr, q: Expr) -> Option<Expr> {
        if p.is_certainly_zero() {
            return Some(q);
        }
        if q.is_certainly_zero() {
            return Some(p);
        }
        // If p / q = a / b, where a and b are integers, b p = a q is a multiple of both p and q.
        let ratio = simplified(p.clone() / q);
        let b = Rational::from(ratio.eval()?.rational()?.denom());
        Some(simplified(Expr::constant(b.into()) * p))
    }

    /// Returns (a, p) such that (e /. S(h)) = e + a h for any h ∈ p ℤ,
    /// where S(h) is the substitution that applies v → v + c h for each (v, c) in `shift`.
    /// If p = 0, the equation holds for any h ∈ ℝ. p can be negative.
    /// If `e` is Boolean, a = 0 and the equation is (e /. S(h)) = e.
    ///
    /// Precondition: [`pre_transform`] has been applied to `e`.
    ///
    /// [`pre_transform`]: crate::visit::pre_transform()
    fn get(&mut self, e: &Expr) -> Option<(Expr, Expr)> {
        if let Some(result) = self.cache.get(e) {
            return result.clone();
        }
        let result = self.get_impl(e);
        self.cache.insert(e.clone(), result.clone());
        result
    }

    fn get_impl(&mut self, e: &Expr) -> Option<(Expr, Expr)> {
        use {BinaryOp::*, NaryOp::*, QuaternaryOp::*, TernaryOp::*, UnaryOp::*};

        match e {
            var!(_) => {
                let c = self
                    .shift
                    .iter()
                    .find(|(v, _)| e.vars.contains(*v))
                    .map_or(Expr::zero(), |(_, c)| c.clone());
                Some((c, Expr::zero()))
            }
            unary!(Cos | Sin, x) => self.get_impl_periodic(x, Expr::tau()),
            unary!(Cot | Tan, x) => self.get_impl_periodic(x, Expr::pi()),
            binary!(Jacobi(p, q), u, m) if let Some(period) = jacobi_period(*p, *q, m) => {
                self.get_impl_periodic(u, period)
            }
            binary!(Mod | ModCentered, x, y) if y.constant => self.get_impl_periodic(x, y.clone()),
            binary!(Pow | PowRational, constant!(a), x) if a.to_f64() == Some(-1.0) => {
                self.get_impl_periodic(x, Expr::two())
            }
            // `e` has the same value as x. The other operand can be just a bound for x,
            // and a quasi-period of the bound is not always that of x.
            binary!(Intersect, x, _) => self.get(x),
            ternary!(
                Part3(_, TernaryComplexOp::Coth | TernaryComplexOp::Tanh),
                s,
                unary!(Cos, y),
                _
            ) => {
                // These functions have the period π in y, although cos(y) and sin(y) have 2π.
                Self::combine([self.get(s), self.get_impl_periodic(y, Expr::pi())])
            }
            quaternary!(
                Part4(_, QuaternaryComplexOp::Jacobi(p, q)),
                x,
                y,
                m,
                constant!(b)
            ) if b.to_f64() == Some(0.0) => {
                // pq(i z | m) is p'q'(z | 1 - m) up to a constant factor, where p'q' is pq with
                // c and n exchanged (DLMF Table 22.6.1).
                let [p1, q1] = [p, q].map(|l| l.exchange(JacobiLetter::C, JacobiLetter::N));
                let mut get = |x, period| match period {
                    Some(period) => self.get_impl_periodic(x, period),
                    None => self.get(x),
                };
                Self::combine([
                    get(x, jacobi_period(*p, *q, m)),
                    get(y, jacobi_period(p1, q1, &(Expr::one() - m.clone()))),
                    get(m, None),
                ])
            }
            nary!(Plus, xs) => xs
                .iter()
                .try_fold((Expr::zero(), Expr::zero()), |(a, p), x| {
                    let (b, q) = self.get(x)?;
                    let a = simplified(a + b);
                    Some((a, Self::common_period(p, q)?))
                }),
            nary!(Times, xs) => match xs.iter().filter(|x| !x.vars.is_empty()).exactly_one() {
                Ok(x) => {
                    let (a, p) = self.get(x)?;
                    if a.is_certainly_zero() {
                        return Some((a, p));
                    }
                    let cs = xs.iter().filter(|x| x.vars.is_empty()).cloned();
                    Some((Expr::product(cs.chain([a]).collect()), p))
                }
                _ => self.get_impl_generic(e),
            },
            pown!(_, _) | rootn!(_, _) | error!() | uninit!() => {
                panic!("unexpected kind of expression")
            }
            _ if let Some((x, y, c)) = elliptic_increment(e) => {
                let (a, p) = self.get_impl_quasi_periodic(&x, Expr::pi(), c)?;
                let (_, q) = Self::combine([self.get(&y)])?;
                Some((a, Self::common_period(p, q)?))
            }
            _ => self.get_impl_generic(e),
        }
    }

    /// Returns the result for `e`, assuming only that it is a function of its operands.
    fn get_impl_generic(&mut self, e: &Expr) -> Option<(Expr, Expr)> {
        Self::combine(e.children().map(|x| self.get(x)))
    }

    /// Returns the result for f(`x`), where f is a function with the period `period`.
    fn get_impl_periodic(&mut self, x: &Expr, period: Expr) -> Option<(Expr, Expr)> {
        self.get_impl_quasi_periodic(x, period, Expr::zero())
    }

    /// Returns the result for f(`x`), where f is a function such that
    /// f(x + `period`) = f(x) + `increment` for any x.
    fn get_impl_quasi_periodic(
        &mut self,
        x: &Expr,
        period: Expr,
        increment: Expr,
    ) -> Option<(Expr, Expr)> {
        let (a, p) = self.get(x)?;
        if a.is_certainly_zero() {
            return Some((a, p));
        }
        if !a.is_certainly_nonzero() {
            return None;
        }
        // f(x + a h) = f(x) + (h / q) `increment` if h is a multiple of q = `period` / a.
        let q = simplified(period / a);
        let b = simplified(increment / q.clone());
        Some((b, Self::common_period(p, q)?))
    }
}

/// Returns (Re(φ), Im(φ), c) such that `e` increases by c when φ increases by π, where `e` is
/// an incomplete elliptic integral E(φ | m), F(φ | m), or Π(n; φ | m),
/// or its real or imaginary part.
/// Returns [`None`] for other expressions, or if the complete integral E(m), K(m), or Π(n | m)
/// is not certainly a nonzero real constant.
fn elliptic_increment(e: &Expr) -> Option<(Expr, Expr, Expr)> {
    use {BinaryOp::*, NaryOp::*, QuaternaryOp::*, TernaryOp::*, UnaryOp::*};

    let complete_e = |m: &Expr| Expr::unary(EllipticE, m.clone());
    let complete_k = |m: &Expr| Expr::unary(EllipticK, m.clone());
    let complete_pi = |n: &Expr, m: &Expr| Expr::binary(EllipticPi, n.clone(), m.clone());
    let (x, y, complete) = match e {
        binary!(EllipticEInc, x, m) => (x, None, complete_e(m)),
        binary!(EllipticFInc, x, m) => (x, None, complete_k(m)),
        ternary!(EllipticPiInc, n, x, m) => (x, None, complete_pi(n, m)),
        quaternary!(Part4(ComplexPart::Im | ComplexPart::Re, f), x, y, m, b)
            if b.is_certainly_zero() =>
        {
            match f {
                QuaternaryComplexOp::EllipticEInc => (x, Some(y), complete_e(m)),
                QuaternaryComplexOp::EllipticFInc => (x, Some(y), complete_k(m)),
                _ => return None,
            }
        }
        nary!(
            Part6(
                ComplexPart::Im | ComplexPart::Re,
                SenaryComplexOp::EllipticPiInc
            ),
            xs
        ) => match &xs[..] {
            [n, a, x, y, m, b] if a.is_certainly_zero() && b.is_certainly_zero() => {
                (x, Some(y), complete_pi(n, m))
            }
            _ => return None,
        },
        _ => return None,
    };
    if !complete.is_certainly_nonzero() {
        return None;
    }
    // The integrands are even and have period π (cf. DLMF 19.2.10).
    let c = match e {
        quaternary!(Part4(ComplexPart::Im, _), _, _, _, _)
        | nary!(Part6(ComplexPart::Im, _), _) => Expr::zero(),
        _ => Expr::two() * complete,
    };
    Some((x.clone(), y.cloned().unwrap_or(Expr::zero()), c))
}

/// Returns the real period in u of the Jacobi elliptic function pq(u | m),
/// or [`None`] if m is not constant or m = 1 cannot be ruled out.
fn jacobi_period(p: JacobiLetter, q: JacobiLetter, m: &Expr) -> Option<Expr> {
    use {BinaryOp::*, JacobiLetter::*, UnaryOp::*};
    let x = interval(m.eval()?);
    if x.sup() < 1.0 {
        // DLMF Table 22.4.3
        let c = match (p, q) {
            (C, S) | (S, C) | (D, N) | (N, D) => 2,
            _ => 4,
        };
        Some(Expr::constant(Rational::from(c).into()) * Expr::unary(EllipticK, m.clone()))
    } else if x.inf() > 1.0 {
        // pq(u | m) is expressed with a function of √m u and 1/m; see DLMF §22.17(i).
        let c = match (p, q) {
            (C, N) | (N, C) | (D, S) | (S, D) => 2,
            _ => 4,
        };
        Some(
            Expr::constant(Rational::from(c).into())
                * Expr::unary(EllipticK, Expr::reciprocal(m.clone()))
                / Expr::binary(Pow, m.clone(), Expr::one_half()),
        )
    } else {
        None
    }
}

fn simplified(mut e: Expr) -> Expr {
    simplify(&mut e);
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::Relation;

    #[test]
    fn n_range() {
        fn f(rel: &str) -> Interval {
            rel.parse::<Relation>().unwrap().n_range()
        }

        assert_eq!(f("y = x + t"), const_interval!(0.0, 0.0));
        assert_eq!(f("y = x + n"), Interval::ENTIRE);
        assert_eq!(f("y = x + sin(3/5 π n)"), const_interval!(0.0, 9.0));
        assert_eq!(f("y = x + (-1)^n"), const_interval!(0.0, 1.0));
        assert_eq!(f("y = x + (-1)^^n"), const_interval!(0.0, 1.0));

        // See `integer_param_period` for r, p, and S(p).

        // r = -1.
        assert_eq!(f("x = n + t ∧ y = n + t"), const_interval!(0.0, 0.0));
        assert_eq!(f("x = n + t ∧ y = n + t ∧ t > 0"), Interval::ENTIRE);
        // r = π/20.
        assert_eq!(
            f("x + i y = tan((t + i π/10 n)/(1 + 2 i))"),
            const_interval!(0.0, 19.0)
        );
        // p = 3 for r = 0 and p = 2 for r = -π/3.
        assert_eq!(
            f("x = sin(2 t + 2/3 π n) ∧ y = sin(3 t)"),
            const_interval!(0.0, 0.0)
        );
        // r = -1/2.
        assert_eq!(
            f("x = cosh(n + 2 (t + 1)) ∧ y = sin(π/5 n)"),
            const_interval!(0.0, 9.0)
        );
        // r = -1.
        assert_eq!(
            f("x = t + n ∧ y = sin((t + n)^2 + π/5 n)"),
            const_interval!(0.0, 9.0)
        );
        assert_eq!(
            f("x = t + n ∧ y = sin(t + (1 + π/5) n)"),
            const_interval!(0.0, 9.0)
        );
        // r = -1.
        assert_eq!(
            f("mod(t + n/2, 3) = 0 ∧ x = cosh(t + n)"),
            const_interval!(0.0, 5.0)
        );
        // For r = 1, S(p) changes cos(n + t) to cos(n + t + 2 p).
        // They are equal only if p ∈ π ℤ, thus for no integer p > 0.
        assert_eq!(f("x = cos(n + t) ∧ y = sinh(n - t)"), Interval::ENTIRE);

        assert_eq!(f("y = sin(π/5 n) ∧ n > 5/2"), const_interval!(2.0, 12.0));
        assert_eq!(f("y = sin(π/5 n) ∧ n ≤ -3"), const_interval!(-13.0, -3.0));
        assert_eq!(f("y = sin(π/5 n) ∧ 3 < n < 8"), const_interval!(3.0, 8.0));

        #[cfg(feature = "arb")]
        {
            // r = -2/21 K(0.9).
            assert_eq!(
                f("x = cosh(t + 2/21 K(0.9) n) ∧ y = sn(t, 0.9)"),
                const_interval!(0.0, 41.0)
            );
            assert_eq!(f("x = sn(t, 1 - 2^n)"), Interval::ENTIRE);
            // r = -π/5.
            assert_eq!(
                f("x = F(t, 0.9) + 2/5 K(0.9) n ∧ y = cos(5 t)"),
                const_interval!(0.0, 9.0)
            );
        }
    }

    #[test]
    fn n_theta_range() {
        fn f(rel: &str) -> Interval {
            rel.parse::<Relation>().unwrap().n_theta_range()
        }

        assert_eq!(f("x y r t = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("r = θ"), Interval::ENTIRE);
        assert_eq!(f("r = θ ∧ 0 ≤ θ < 2 π"), const_interval!(-1.0, 1.0));
        assert_eq!(f("sin(θ/2) = 0 ∧ θ ≥ 0"), const_interval!(0.0, 2.0));
        assert_eq!(
            f("r + 2 i θ = 5 + cos(t/5) + i t"),
            const_interval!(0.0, 4.0)
        );
        assert_eq!(f("sin(θ) = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("cos(θ) = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("tan(θ) = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("sin(3/5θ) = 0"), const_interval!(0.0, 4.0));
        assert_eq!(f("sin(-3/5θ) = 0"), const_interval!(0.0, 4.0));
        assert_eq!(f("cos(3/5θ) = 0"), const_interval!(0.0, 4.0));
        assert_eq!(f("cos(2 - 3/5θ) = 0"), const_interval!(0.0, 4.0));
        assert_eq!(f("tan(3/5θ) = 0"), const_interval!(0.0, 4.0));
        assert_eq!(f("sin(5/6θ) = 0"), const_interval!(0.0, 5.0));
        assert_eq!(f("cos(5/6θ) = 0"), const_interval!(0.0, 5.0));
        assert_eq!(f("tan(5/6θ) = 0"), const_interval!(0.0, 2.0));
        assert_eq!(f("sin(0 θ) = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("tan(0 θ + 1) = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("sqrt(sin(θ)) = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("sin(θ) + θ = 0"), Interval::ENTIRE);
        assert_eq!(f("min(sin(θ), θ) = 0"), Interval::ENTIRE);
        assert_eq!(f("r = sin(θ) = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("sin(3θ/5) = 0"), const_interval!(0.0, 4.0));
        assert_eq!(f("sin(3θ/5 + 2) = 0"), const_interval!(0.0, 4.0));
        assert_eq!(f("sin(3/5 (θ + 1)) = 0"), const_interval!(0.0, 4.0));
        assert_eq!(f("sin(θ/2) + cos(θ/3) = 0"), const_interval!(0.0, 5.0));
        assert_eq!(f("min(sin(θ/2), cos(θ/3)) = 0"), const_interval!(0.0, 5.0));
        // See `integer_param_period` for r and p. r = -2π and p = 3.
        assert_eq!(
            f("cosh(θ + t) = 2 ∧ r = 5 + sin(t/3)"),
            const_interval!(0.0, 2.0)
        );
        #[cfg(feature = "arb")]
        assert_eq!(f("r = sn(K(1/2)/π θ, 1/2)"), const_interval!(0.0, 1.0));
    }

    #[test]
    fn t_range() {
        fn f(rel: &str) -> Interval {
            rel.parse::<Relation>().unwrap().t_range()
        }

        assert_eq!(f("x y r θ = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("t = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("y = x ∧ t > 5"), const_interval!(5.0, 6.0));
        assert_eq!(f("x = sin(2 π t) ∧ t ≥ 5"), const_interval!(5.0, 6.0));
        assert_eq!(f("x = sin(2 π t) ∧ t > -10^20"), const_interval!(0.0, 1.0));
        assert_eq!(f("x = sin(2 π t) ∧ 3 - 2 t ≥ 1"), const_interval!(0.0, 1.0));
        assert_eq!(
            f("x + cosh(t) = sin(2 π t) + cosh(t)"),
            const_interval!(0.0, 1.0)
        );
        assert_eq!(
            f("x = if(t < t + 1, sin(2 π t), t)"),
            const_interval!(0.0, 1.0)
        );
        assert_eq!(
            f("x = sin(2 π t) ∧ t ≥ 5 ∧ t < 4"),
            const_interval!(0.0, 0.0)
        );
        assert_eq!(
            f("sin(t) = 0"),
            interval!(0.0, Interval::TAU.sup()).unwrap()
        );
        assert_eq!(
            f("sin(3/5t) = 0"),
            interval!(
                0.0,
                (const_interval!(5.0, 5.0) / const_interval!(3.0, 3.0) * Interval::TAU).sup()
            )
            .unwrap()
        );
        assert_eq!(
            f("mod(2/3 t, 5/7) = 0"),
            interval!(
                0.0,
                (const_interval!(15.0, 15.0) / const_interval!(14.0, 14.0)).sup()
            )
            .unwrap()
        );
        assert_eq!(
            f("mod(2/3 π t, 5/7 π) = 0"),
            interval!(
                0.0,
                (const_interval!(15.0, 15.0) / const_interval!(14.0, 14.0)).sup()
            )
            .unwrap()
        );
        assert_eq!(
            f("mod(2/3 t, 5/7 π) = 0"),
            interval!(
                0.0,
                (const_interval!(15.0, 15.0) / const_interval!(14.0, 14.0) * Interval::PI).sup()
            )
            .unwrap()
        );
        assert_eq!(
            f("mod(2/3 π t, 5/7) = 0"),
            interval!(
                0.0,
                (const_interval!(5.0, 5.0) / const_interval!(7.0, 7.0)
                    * (const_interval!(2.0, 2.0) / const_interval!(3.0, 3.0) * Interval::PI)
                        .recip())
                .sup()
            )
            .unwrap()
        );
        // The numerators of the coefficients do not fit in 32 bits.
        assert_eq!(
            f("x = cos(10000000000 t) ∧ y = sin(20000000000 t)"),
            interval!(
                0.0,
                (const_interval!(2.0, 2.0) / const_interval!(1e10, 1e10) * Interval::PI).sup()
            )
            .unwrap()
        );
        assert_eq!(
            f("mod(t, 2 sqrt(2)) = 0 ∧ mod(t, 3 sqrt(2)) = 0"),
            interval!(
                0.0,
                (const_interval!(6.0, 6.0) * const_interval!(2.0, 2.0).sqrt()).sup()
            )
            .unwrap()
        );
        assert_eq!(f("mod(t, 1) = 0 ∧ mod(t, π) = 0"), Interval::ENTIRE);
        assert_eq!(
            f("x = sin(-t)"),
            interval!(0.0, Interval::TAU.sup()).unwrap()
        );
        assert_eq!(
            f("x = cos(2 - 3t)"),
            interval!(
                0.0,
                (const_interval!(2.0, 2.0) / const_interval!(3.0, 3.0) * Interval::PI).sup()
            )
            .unwrap()
        );
        assert_eq!(
            f("x = cos(2 (t + 1))"),
            interval!(0.0, Interval::PI.sup()).unwrap()
        );
        assert_eq!(
            f("x = sin(t + cos(2 t))"),
            interval!(0.0, Interval::TAU.sup()).unwrap()
        );
        assert_eq!(
            f("x = |2 + exp(i t)|"),
            interval!(0.0, Interval::TAU.sup()).unwrap()
        );
        assert_eq!(
            f("x = cos(min(1, e) t) && y = sin(min(1, e) t)"),
            interval!(0.0, Interval::TAU.sup()).unwrap()
        );
        assert_eq!(
            f("x = t && y = t && t >= 0 && t <= 2 e"),
            interval!(0.0, (const_interval!(2.0, 2.0) * Interval::E).sup()).unwrap()
        );
        assert_eq!(f("mod(-t, 1) = 0"), interval!(0.0, 1.0).unwrap());
        assert_eq!(f("mod(t, -1) = 0"), interval!(0.0, 1.0).unwrap());
        assert_eq!(f("mod(-t, -1) = 0"), interval!(0.0, 1.0).unwrap());
        assert_eq!(f("mod(-t, -1) < 1/2"), interval!(0.0, 1.0).unwrap());
        assert_eq!(f("mod(sin(π t), 1) = 0"), interval!(0.0, 2.0).unwrap());
        assert_eq!(f("mod(sin(π t), 1) < 1/2"), interval!(0.0, 2.0).unwrap());
        assert_eq!(f("mod(x sin(π t), 1) = 0"), interval!(0.0, 2.0).unwrap());
        assert_eq!(f("mod(y + sin(π t), 1) = 0"), interval!(0.0, 2.0).unwrap());
        assert_eq!(
            f("mod(y + x sin(π t), 1) = 0"),
            interval!(0.0, 2.0).unwrap()
        );
        assert_eq!(f("cos(sin(π t)) = 0"), interval!(0.0, 2.0).unwrap());
        assert_eq!(f("cos(x sin(π t)) = 0"), interval!(0.0, 2.0).unwrap());
        assert_eq!(f("cos(y + sin(π t)) = 0"), interval!(0.0, 2.0).unwrap());
        assert_eq!(f("cos(y + x sin(π t)) = 0"), interval!(0.0, 2.0).unwrap());
        assert_eq!(
            f("x + i y = coth(1 + i t)"),
            interval!(0.0, Interval::PI.sup()).unwrap()
        );
        assert_eq!(
            f("x = Re(csch(1 + i t))"),
            interval!(0.0, Interval::TAU.sup()).unwrap()
        );
        assert_eq!(
            f("x = Re(sec(t + i))"),
            interval!(0.0, Interval::TAU.sup()).unwrap()
        );
        assert_eq!(
            f("x + i y = tan(t + i)"),
            interval!(0.0, Interval::PI.sup()).unwrap()
        );
        assert_eq!(
            f("x + i y = tanh(1 + i t)"),
            interval!(0.0, Interval::PI.sup()).unwrap()
        );

        // The periods of pq(t | m) for m < 1 and m > 1, and those of pq(i t | m) for m > 0
        // and m < 0, divided by the quarter periods.
        #[cfg(feature = "arb")]
        for (pq, p, q, p1, q1) in [
            ("cd", 4.0, 4.0, 2.0, 4.0),
            ("cn", 4.0, 2.0, 4.0, 2.0),
            ("cs", 2.0, 4.0, 4.0, 4.0),
            ("dc", 4.0, 4.0, 2.0, 4.0),
            ("dn", 2.0, 4.0, 4.0, 4.0),
            ("ds", 4.0, 2.0, 4.0, 2.0),
            ("sc", 2.0, 4.0, 4.0, 4.0),
            ("sd", 4.0, 2.0, 4.0, 2.0),
            ("sn", 4.0, 4.0, 2.0, 4.0),
        ] {
            assert_eq!(
                f(&format!("x = {pq}(K(0.9) t, 0.9)")),
                interval!(0.0, p).unwrap()
            );
            assert_eq!(
                f(&format!("x = {pq}(K(1/2)/sqrt(2) t, 2)")),
                interval!(0.0, q).unwrap()
            );
            assert_eq!(
                f(&format!("x + i y = {pq}(K(0.9) t + i, 0.9)")),
                interval!(0.0, p).unwrap()
            );
            assert_eq!(
                f(&format!("x + i y = {pq}(1 + i K(0.9) t, 0.1)")),
                interval!(0.0, p1).unwrap()
            );
            assert_eq!(
                f(&format!("x + i y = {pq}(1 + i K(1/2)/sqrt(2) t, -1)")),
                interval!(0.0, q1).unwrap()
            );
        }
        #[cfg(feature = "arb")]
        {
            // The enclosure of m contains 1.
            assert_eq!(f("x = sn(t, 1 - 10^-20)"), Interval::ENTIRE);
            // The periods are not real in general.
            assert_eq!(f("x + i y = sn(t, 1/2 + i)"), Interval::ENTIRE);
            // The functions are not periodic in m.
            assert_eq!(f("x + i y = sn(1 + i, t)"), Interval::ENTIRE);
            assert_eq!(f("x + i y = sn(1 + i, i t)"), Interval::ENTIRE);
            // The periods in x and y are both 4 K(-1).
            assert_eq!(
                f("x + i y = sn((1 + i) K(-1) t, -1)"),
                interval!(0.0, 4.0).unwrap()
            );
        }

        // f(π t) increases by 2 c as t increases by 1.
        #[cfg(feature = "arb")]
        for (f_t, c) in [
            ("E(π t, 0.9)", "E(0.9)"),
            ("E(π t, 1)", "1"),
            ("F(π t, 0.9)", "K(0.9)"),
            ("F(π t, -1)", "K(-1)"),
            ("Π(1/2, π t, 0.9)", "Π(1/2, 0.9)"),
            ("Π(2, π t, 0.9)", "Π(2, 0.9)"),
            ("Re(E(π t + i, 0.9))", "E(0.9)"),
            ("Re(F(π t + i, 0.9))", "K(0.9)"),
            ("Re(Π(1/2, π t + i, 0.9))", "Π(1/2, 0.9)"),
        ] {
            assert_eq!(
                f(&format!("x = sin(π/3 {f_t}/{c})")),
                interval!(0.0, 3.0).unwrap()
            );
        }
        #[cfg(feature = "arb")]
        {
            for f_t in ["E(π t + i, 0.9)", "F(π t + i, 0.9)", "Π(1/2, π t + i, 0.9)"] {
                assert_eq!(f(&format!("x = Im({f_t})")), interval!(0.0, 1.0).unwrap());
            }
            assert_eq!(f("x = F(t, 0.9)"), Interval::ENTIRE);
            assert_eq!(f("x = Im(F(1 + i t, 0.9))"), Interval::ENTIRE);
            // K(m) is not real.
            assert_eq!(f("x = Im(F(t + i, 2))"), Interval::ENTIRE);
            assert_eq!(f("x = Im(F(t + i, 1/2 + i))"), Interval::ENTIRE);
            assert_eq!(f("x = Im(Π(1/2 + i, t + i, 1/2))"), Interval::ENTIRE);
            assert_eq!(f("x = Im(Π(1/2, t + i, 1/2 + i))"), Interval::ENTIRE);
        }
    }
}
