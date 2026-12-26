use crate::{
    ast::{BinaryOp, Expr, NaryOp, TernaryComplexOp, TernaryOp, UnaryOp},
    binary, constant, error, nary, pown, rational_ops,
    real::{Real, RealUnit},
    rootn, ternary, unary, uninit, var,
    vars::VarSet,
    visit::{expand_boole, normalize_relational_exprs, simplify},
};
use inari::{const_interval, interval, Interval};
use itertools::Itertools;
use rug::{Integer, Rational};
use std::{
    collections::HashMap,
    ops::{Add, Neg},
    slice,
};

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
        Rate(0.into(), 2.into())
    } else {
        Rate::one()
    };

    let mut rs = vec![Rate::zero()];
    let mut n_shift = QuasiPeriods::new(vec![(param, c.clone())]);
    let mut t_shift = QuasiPeriods::new(vec![(VarSet::T, Rate::one())]);
    for x in e.subexprs() {
        let nary!(NaryOp::Plus, _) = x else {
            continue;
        };
        let (Some((a, _)), Some((b, _))) = (n_shift.get(x), t_shift.get(x)) else {
            continue;
        };
        let Some(r) = (-a).checked_div(b) else {
            continue;
        };
        if !rs.contains(&r) {
            rs.push(r);
        }
    }

    rs.into_iter()
        .filter_map(|r| {
            let shift = vec![(param, c.clone()), (VarSet::T, r)];
            let (_, period) = QuasiPeriods::new(shift).get(e)?;
            let period = period.rational()?;
            let p = if period.is_zero() {
                1.into()
            } else {
                period.numer().clone()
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
    let period = QuasiPeriods::new(vec![(VarSet::T, Rate::one())])
        .get(&others)
        .map(|(_, p)| match p.rational() {
            // Any number is a period of `others`. 0 cannot be used here,
            // since `range_of_width` would return [a, a] for the bound 0 < a < t.
            Some(q) if q.is_zero() && bounded => const_interval!(1.0, 1.0),
            _ => interval(&p),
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
    shift: Vec<(VarSet, Rate)>,
    cache: HashMap<Expr, Option<(Rate, Real)>>,
}

impl QuasiPeriods {
    fn new(shift: Vec<(VarSet, Rate)>) -> Self {
        Self {
            shift,
            cache: HashMap::new(),
        }
    }

    /// Returns the result for a function of several operands from the results for the operands.
    fn combine(operands: impl IntoIterator<Item = Option<(Rate, Real)>>) -> Option<(Rate, Real)> {
        let p = operands.into_iter().try_fold(Real::zero(), |p, x| {
            let (a, q) = x?;
            if !a.is_zero() {
                return None;
            }
            Self::common_period(p, q)
        })?;
        Some((Rate::zero(), p))
    }

    /// Returns a common period of two functions with the periods `p` and `q`.
    fn common_period(p: Real, q: Real) -> Option<Real> {
        match (p.rational_unit()?, q.rational_unit()?) {
            ((p, _), _) if p.is_zero() => Some(q),
            (_, (q, _)) if q.is_zero() => Some(p),
            ((p, p_unit), (q, q_unit)) if p_unit == q_unit => Some(Real::from((
                rational_ops::lcm(p.clone(), q.clone()).unwrap(),
                p_unit,
            ))),
            _ => None,
        }
    }

    /// Returns (a, p) such that (e /. S(h)) = e + a h for any h ∈ p ℤ,
    /// where S(h) is the substitution that applies v → v + c h for each (v, c) in `shift`.
    /// If p = 0, the equation holds for any h ∈ ℝ.
    /// If `e` is Boolean, a = 0 and the equation is (e /. S(h)) = e.
    ///
    /// Precondition: [`pre_transform`] has been applied to `e`.
    ///
    /// [`pre_transform`]: crate::visit::pre_transform()
    fn get(&mut self, e: &Expr) -> Option<(Rate, Real)> {
        if let Some(result) = self.cache.get(e) {
            return result.clone();
        }
        let result = self.get_impl(e);
        self.cache.insert(e.clone(), result.clone());
        result
    }

    fn get_impl(&mut self, e: &Expr) -> Option<(Rate, Real)> {
        use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};

        match e {
            var!(_) => {
                let c = self
                    .shift
                    .iter()
                    .find(|(v, _)| e.vars.contains(*v))
                    .map_or(Rate::zero(), |(_, c)| c.clone());
                Some((c, Real::zero()))
            }
            unary!(Cos | Sin, x) => self.get_impl_periodic(x, Real::tau()),
            unary!(Cot | Tan, x) => self.get_impl_periodic(x, Real::pi()),
            binary!(Mod | ModCentered, x, constant!(y)) => {
                self.get_impl_periodic(x, y.clone().abs())
            }
            binary!(Pow | PowRational, constant!(a), x) if a.to_f64() == Some(-1.0) => {
                self.get_impl_periodic(x, Real::from(Rational::from(2)))
            }
            // `e` has the same value as x. The other operand can be just a bound for x,
            // and a quasi-period of the bound is not always that of x.
            binary!(Intersect, x, _) => self.get(x),
            ternary!(
                Im3(TernaryComplexOp::Coth | TernaryComplexOp::Tanh)
                    | Re3(TernaryComplexOp::Coth | TernaryComplexOp::Tanh),
                s,
                unary!(Cos, y),
                _
            ) => {
                // These functions have the period π in y, although cos(y) and sin(y) have 2π.
                Self::combine([self.get(s), self.get_impl_periodic(y, Real::pi())])
            }
            nary!(Plus, xs) => xs
                .iter()
                .try_fold((Rate::zero(), Real::zero()), |(a, p), x| {
                    let (b, q) = self.get(x)?;
                    Some((a + b, Self::common_period(p, q)?))
                }),
            nary!(Times, xs) => match xs.iter().filter(|x| !x.vars.is_empty()).exactly_one() {
                Ok(x) => {
                    let (a, p) = self.get(x)?;
                    if a.is_zero() {
                        return Some((a, p));
                    }
                    let a = xs
                        .iter()
                        .filter(|x| x.vars.is_empty())
                        .try_fold(a, |a, c| a.checked_mul(Rate::from_expr(c)?))?;
                    Some((a, p))
                }
                _ => self.get_impl_generic(e),
            },
            pown!(_, _) | rootn!(_, _) | error!() | uninit!() => {
                panic!("unexpected kind of expression")
            }
            _ => self.get_impl_generic(e),
        }
    }

    /// Returns the result for `e`, assuming only that it is a function of its operands.
    fn get_impl_generic(&mut self, e: &Expr) -> Option<(Rate, Real)> {
        Self::combine(e.children().map(|x| self.get(x)))
    }

    /// Returns the result for f(`x`), where f is a function with the period `period`.
    fn get_impl_periodic(&mut self, x: &Expr, period: Real) -> Option<(Rate, Real)> {
        let (a, p) = self.get(x)?;
        if a.is_zero() {
            return Some((a, p));
        }
        // f(x + a h) = f(x) if a h is a multiple of `period`.
        let q = period / a.to_real()?.abs();
        Some((Rate::zero(), Self::common_period(p, q)?))
    }
}

/// A rate of change. `Rate(u, v)` is the number u + v π, where u, v ∈ ℚ.
/// Two such numbers are equal only if both u and v are equal, since π is irrational.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Rate(Rational, Rational);

impl Rate {
    /// Returns the value of `e` if it is an element of ℚ ∪ π ℚ or a sum of such constants.
    fn from_expr(e: &Expr) -> Option<Self> {
        match e {
            constant!(a) => match a.rational_unit()? {
                (q, RealUnit::One) => Some(Self(q.clone(), 0.into())),
                (q, RealUnit::Pi) => Some(Self(0.into(), q.clone())),
            },
            nary!(NaryOp::Plus, xs) => xs
                .iter()
                .try_fold(Self::zero(), |sum, x| Some(sum + Self::from_expr(x)?)),
            _ => None,
        }
    }

    fn one() -> Self {
        Self(1.into(), 0.into())
    }

    fn zero() -> Self {
        Self(0.into(), 0.into())
    }

    /// Returns the quotient if it is an element of ℚ + π ℚ.
    fn checked_div(self, rhs: Self) -> Option<Self> {
        if rhs.is_zero() {
            None
        } else if rhs.1.is_zero() {
            Some(Self(self.0 / &rhs.0, self.1 / &rhs.0))
        } else {
            let q = self.1 / rhs.1;
            (self.0 == Rational::from(&q * &rhs.0)).then(|| Self(q, 0.into()))
        }
    }

    /// Returns the product if it is an element of ℚ + π ℚ.
    fn checked_mul(self, rhs: Self) -> Option<Self> {
        (self.1.is_zero() || rhs.1.is_zero()).then(|| {
            Self(
                Rational::from(&self.0 * &rhs.0),
                self.0 * rhs.1 + self.1 * rhs.0,
            )
        })
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero() && self.1.is_zero()
    }

    /// Returns the number as [`Real`] if it is an element of ℚ ∪ π ℚ.
    fn to_real(&self) -> Option<Real> {
        if self.1.is_zero() {
            Some(Real::from(self.0.clone()))
        } else if self.0.is_zero() {
            Some(Real::from((self.1.clone(), RealUnit::Pi)))
        } else {
            None
        }
    }
}

impl Add for Rate {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }
}

impl Neg for Rate {
    type Output = Self;

    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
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
        assert_eq!(f("mod(2/3 π t, 5/7) = 0"), Interval::ENTIRE);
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
    }
}
