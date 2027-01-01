use crate::{
    ast::{
        BinaryComplexOp, BinaryOp, ComplexPart, Expr, JacobiLetter, NaryOp, QuaternaryComplexOp,
        QuaternaryOp, SenaryComplexOp, TernaryComplexOp, TernaryOp, UnaryOp, ValueType,
    },
    binary, bool_constant, constant, error,
    interval_set::Site,
    nary, nullary,
    ops::{
        FormIndex, RankedMinMaxOp, RelOp, ScalarBinaryOp, ScalarQuaternaryOp, ScalarSenaryOp,
        ScalarTernaryOp, ScalarUnaryOp, StaticForm, StaticFormKind, StaticTerm, StaticTermKind,
        StoreIndex,
    },
    pown, quaternary, rootn, ternary, unary, uninit, var,
    vars::{VarIndex, VarSet},
};
use std::{
    array,
    collections::{HashMap, HashSet},
};

type SiteMap<'a> = HashMap<&'a Expr, Site>;

/// Assigns a branch cut site to each [`CutRule`] of the sub-expressions
/// which can perform branch cut, if sub-expressions with the rule appear multiple times.
///
/// It also collects boolean-valued expressions in the topological order.
pub struct AssignSite<'a> {
    bool_exprs: Vec<&'a Expr>,
    real_exprs: Vec<&'a Expr>,
    site_map: SiteMap<'a>,
    visited: HashSet<&'a Expr>,
}

impl<'a> AssignSite<'a> {
    pub fn new(e: &'a Expr) -> Self {
        let mut v = AssignSite {
            bool_exprs: vec![],
            real_exprs: vec![],
            site_map: HashMap::new(),
            visited: HashSet::new(),
        };

        // The number of the occurrences of each node in `e`, which is the number of the paths
        // from the root to it, up to 2. The parents come before the children in reverse post-order.
        let nodes = e.subexprs().collect::<Vec<_>>();
        let mut occurrences = HashMap::from([(e.node_address(), 1u8)]);
        for x in nodes.iter().rev() {
            let n = occurrences[&x.node_address()];
            for y in x.children() {
                let m = occurrences.entry(y.node_address()).or_default();
                *m = (*m + n).min(2);
            }
        }

        let mut rules = vec![];
        for e in nodes {
            if v.visited.insert(e) {
                match e.ty {
                    ValueType::Boolean => v.bool_exprs.push(e),
                    ValueType::Real => v.real_exprs.push(e),
                    _ => (),
                }
            }
            if Self::expr_can_perform_cut(e) {
                rules.push((e, CutRule::new(e)));
            }
        }

        // `Atan2Like(y, None)` can share a site with only one of `Atan2Like(y, Some(x))`
        // with different x, which cannot share a site with each other.
        let mut atan2_xs = HashMap::new();
        for (_, rule) in &rules {
            if let CutRule::Atan2Like(y, Some(x)) = rule {
                atan2_xs.entry(*y).or_insert(*x);
            }
        }

        let mut rule_occurrences = HashMap::<_, u8>::new();
        for (e, rule) in &mut rules {
            if let CutRule::Atan2Like(y, x @ None) = rule {
                *x = atan2_xs.get(y).copied();
            }
            let n = rule_occurrences.entry(*rule).or_default();
            *n = (*n + occurrences[&e.node_address()]).min(2);
        }

        let mut sites = HashMap::new();
        for (e, rule) in rules {
            let next_site = sites.len();
            if rule_occurrences[&rule] > 1
                && (next_site <= Site::MAX as usize || sites.contains_key(&rule))
            {
                let site = sites
                    .entry(rule)
                    .or_insert_with(|| Site::new(next_site as u8));
                v.site_map.insert(e, *site);
            }
        }
        v
    }

    /// Returns `true` if the expression can perform branch cut on evaluation.
    fn expr_can_perform_cut(e: &Expr) -> bool {
        use {BinaryOp::*, QuaternaryOp::*, TernaryOp::*, UnaryOp::*};
        match e {
            unary!(
                BooleEqZero
                    | BooleLeZero
                    | BooleLtZero
                    | Ceil
                    | Cot
                    | Digamma
                    | Floor
                    | Gamma
                    | Recip
                    | Tan,
                _
            )
            | binary!(
                Atan2
                    | Beta
                    | Div
                    | Gcd
                    | HurwitzZeta
                    | Jacobi(_, JacobiLetter::C | JacobiLetter::D | JacobiLetter::S)
                    | Lcm
                    | Log
                    | Mod
                    | ModCentered
                    | Part2(
                        ComplexPart::Im,
                        BinaryComplexOp::Acosh
                            | BinaryComplexOp::Acoth
                            | BinaryComplexOp::Asech
                            | BinaryComplexOp::Atanh
                            | BinaryComplexOp::Chi
                            | BinaryComplexOp::Ci
                            | BinaryComplexOp::Ei
                            | BinaryComplexOp::EllipticE
                            | BinaryComplexOp::EllipticK
                            | BinaryComplexOp::Li
                            | BinaryComplexOp::LnGamma
                            | BinaryComplexOp::Sqrt
                    )
                    | Part2(
                        ComplexPart::Re,
                        BinaryComplexOp::Acsch | BinaryComplexOp::Asinh | BinaryComplexOp::Gamma
                    )
                    | Pow
                    | PowRational
                    | RankedMax
                    | RankedMin
                    | ReRecip
                    | ReSignNonnegative
                    | Root,
                _,
                _
            ) => true,
            binary!(PolyGamma, constant!(n), _) => n.to_f64().is_some_and(|n| n % 2.0 == 0.0),
            ternary!(Part3(ComplexPart::Im | ComplexPart::Re, _), _, _, _) => true,
            quaternary!(
                Part4(
                    ComplexPart::Abs,
                    QuaternaryComplexOp::BesselI
                        | QuaternaryComplexOp::BesselJ
                        | QuaternaryComplexOp::BesselK
                        | QuaternaryComplexOp::BesselY
                        | QuaternaryComplexOp::Beta
                        | QuaternaryComplexOp::EllipticEInc
                        | QuaternaryComplexOp::EllipticFInc
                        | QuaternaryComplexOp::EllipticPi
                        | QuaternaryComplexOp::ExpIntegralE
                        | QuaternaryComplexOp::GammaInc
                        | QuaternaryComplexOp::GammaIncLower
                        | QuaternaryComplexOp::GammaIncLowerRegularized
                        | QuaternaryComplexOp::GammaIncRegularized
                        | QuaternaryComplexOp::HurwitzZeta
                        | QuaternaryComplexOp::PolyLog
                ) | Part4(ComplexPart::Im | ComplexPart::Re, _),
                _,
                _,
                _,
                _
            ) => true,
            nary!(NaryOp::Part6(_, _), _) => true,
            pown!(_, n) if n % 2 == -1 => true,
            _ => false,
        }
    }
}

/// The rule by which a sub-expression chooses a branch when it performs branch cut.
///
/// Sub-expressions with the same rule choose the same branch at each point,
/// thus they can share a branch cut site.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum CutRule<'a> {
    /// `Atan2Like(y, x)` means that branch 0 is chosen if y < 0 and branch 1 is chosen if y ≥ 0,
    /// unless the interval of y is {0}. In that case, branch 0 is chosen if x > 0 and branch 1
    /// is chosen if x < 0, or no branch cut is performed if `x` is [`None`].
    Atan2Like(&'a Expr, Option<&'a Expr>),
    /// The rule common to the real part, the imaginary part, and the absolute value
    /// of a function of the given arguments.
    Quaternary(QuaternaryComplexOp, [&'a Expr; 4]),
    /// Does the same as [`CutRule::Quaternary`] for a function of six arguments.
    Senary(SenaryComplexOp, &'a [Expr]),
    /// A rule unique to the sub-expression.
    Unique(&'a Expr),
}

impl<'a> CutRule<'a> {
    /// Returns the rule of `e`, which must be able to perform branch cut.
    fn new(e: &'a Expr) -> Self {
        use {BinaryOp::*, NaryOp::*, QuaternaryOp::*, TernaryOp::*};
        match e {
            binary!(Atan2, y, x) => Self::Atan2Like(y, Some(x)),
            // Im(cosh⁻¹(x + i y)), Im(Ei(x + i y)) and Im(√(x + i y)), which are continuous in x
            // for y = 0.
            binary!(
                Part2(
                    ComplexPart::Im,
                    BinaryComplexOp::Acosh | BinaryComplexOp::Ei | BinaryComplexOp::Sqrt
                ),
                _,
                y
            ) => Self::Atan2Like(y, None),
            // For y = 0, Im(log Γ(x + i y)) performs branch cut at a pole p = 0, -1, …; branch 0 is
            // chosen if x > p and branch 1 is chosen if x < p. If p < 0, the interval of x contains
            // only negative numbers, so the others do not perform branch cut.
            binary!(
                Part2(
                    ComplexPart::Im,
                    BinaryComplexOp::Chi
                        | BinaryComplexOp::Ci
                        | BinaryComplexOp::Li
                        | BinaryComplexOp::LnGamma
                ),
                x,
                y
            ) => Self::Atan2Like(y, Some(x)),
            // W₀(x + i y) is continuous in x for y = 0, unlike the other branches.
            ternary!(Part3(_, TernaryComplexOp::LambertW), k, x, y) => {
                Self::Atan2Like(y, (!k.is_certainly_zero()).then_some(x))
            }
            quaternary!(Part4(_, f), x, y, a, b) => Self::Quaternary(*f, [x, y, a, b]),
            nary!(Part6(_, f), xs) => Self::Senary(*f, xs),
            _ => Self::Unique(e),
        }
    }
}

/// Collects real-valued expressions, ordered topologically.
pub struct CollectRealExprs<'a> {
    exprs: Vec<&'a Expr>,
    index_map: HashMap<&'a Expr, usize>,
}

impl<'a> CollectRealExprs<'a> {
    pub fn new(e: &'a Expr, vars: VarSet) -> Self {
        let mut exprs = vec![];
        let mut index_map = HashMap::new();
        for e in e.subexprs() {
            if e.ty == ValueType::Real && vars.contains(e.vars) {
                index_map.entry(e).or_insert_with(|| {
                    let index = exprs.len();
                    exprs.push(e);
                    index
                });
            }
        }
        Self { exprs, index_map }
    }
}

/// Collects [`StaticTerm`]s and [`StaticForm`]s.
pub struct CollectStatic<'a> {
    pub forms: Vec<StaticForm>,
    pub terms: Vec<StaticTerm>,
    bool_exprs: Vec<&'a Expr>,
    form_index: HashMap<&'a Expr, FormIndex>,
    real_expr_index_map: HashMap<&'a Expr, usize>,
    real_exprs: Vec<&'a Expr>,
    site_map: SiteMap<'a>,
    var_index: &'a HashMap<VarSet, VarIndex>,
}

impl<'a> CollectStatic<'a> {
    pub fn new(
        assign_site: AssignSite<'a>,
        collect_real_exprs: CollectRealExprs<'a>,
        var_index: &'a HashMap<VarSet, VarIndex>,
    ) -> Self {
        let mut slf = Self {
            forms: vec![],
            terms: vec![],
            bool_exprs: assign_site.bool_exprs,
            form_index: HashMap::new(),
            real_expr_index_map: collect_real_exprs.index_map,
            real_exprs: collect_real_exprs.exprs,
            site_map: assign_site.site_map,
            var_index,
        };
        slf.collect_terms();
        slf.collect_atomic_forms();
        slf.collect_compound_forms();
        slf
    }

    fn collect_terms(&mut self) {
        use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
        for (i, e) in self.real_exprs.iter().copied().enumerate() {
            let k = match e {
                bool_constant!(_) => None,
                constant!(x) => Some(StaticTermKind::Constant(Box::new(x.interval_set().clone()))),
                nullary!(_) => Some(StaticTermKind::Constant(Box::new(
                    e.eval().unwrap().interval_set().clone(),
                ))),
                var!(_) => self
                    .var_index
                    .get(&e.vars)
                    .map(|&i| StaticTermKind::Var(i, e.vars.var_type())),
                unary!(op, x) => (|| {
                    Some(match op {
                        Abs => ScalarUnaryOp::Abs,
                        Acos => ScalarUnaryOp::Acos,
                        Acosh => ScalarUnaryOp::Acosh,
                        AiryAi => ScalarUnaryOp::AiryAi,
                        AiryAiPrime => ScalarUnaryOp::AiryAiPrime,
                        AiryBi => ScalarUnaryOp::AiryBi,
                        AiryBiPrime => ScalarUnaryOp::AiryBiPrime,
                        Asin => ScalarUnaryOp::Asin,
                        Asinh => ScalarUnaryOp::Asinh,
                        Atan => ScalarUnaryOp::Atan,
                        Atanh => ScalarUnaryOp::Atanh,
                        BooleEqZero => ScalarUnaryOp::BooleEqZero,
                        BooleLeZero => ScalarUnaryOp::BooleLeZero,
                        BooleLtZero => ScalarUnaryOp::BooleLtZero,
                        Ceil => ScalarUnaryOp::Ceil,
                        Chi => ScalarUnaryOp::Chi,
                        Ci => ScalarUnaryOp::Ci,
                        Cos => ScalarUnaryOp::Cos,
                        Cosh => ScalarUnaryOp::Cosh,
                        Cot => ScalarUnaryOp::Cot,
                        Digamma => ScalarUnaryOp::Digamma,
                        Ei => ScalarUnaryOp::Ei,
                        EllipticE => ScalarUnaryOp::EllipticE,
                        EllipticK => ScalarUnaryOp::EllipticK,
                        Erf => ScalarUnaryOp::Erf,
                        Erfc => ScalarUnaryOp::Erfc,
                        Erfi => ScalarUnaryOp::Erfi,
                        Exp => ScalarUnaryOp::Exp,
                        Floor => ScalarUnaryOp::Floor,
                        FresnelC => ScalarUnaryOp::FresnelC,
                        FresnelS => ScalarUnaryOp::FresnelS,
                        Gamma => ScalarUnaryOp::Gamma,
                        InverseErf => ScalarUnaryOp::InverseErf,
                        InverseErfc => ScalarUnaryOp::InverseErfc,
                        Li => ScalarUnaryOp::Li,
                        Ln => ScalarUnaryOp::Ln,
                        LnGamma => ScalarUnaryOp::LnGamma,
                        Neg => ScalarUnaryOp::Neg,
                        Recip => ScalarUnaryOp::Recip,
                        Shi => ScalarUnaryOp::Shi,
                        Si => ScalarUnaryOp::Si,
                        Sin => ScalarUnaryOp::Sin,
                        Sinc => ScalarUnaryOp::Sinc,
                        Sinh => ScalarUnaryOp::Sinh,
                        Sqr => ScalarUnaryOp::Sqr,
                        Sqrt => ScalarUnaryOp::Sqrt,
                        Tan => ScalarUnaryOp::Tan,
                        Tanh => ScalarUnaryOp::Tanh,
                        UndefinedFor(u) => ScalarUnaryOp::UndefinedFor(*u),
                        Zeta => ScalarUnaryOp::Zeta,
                        Arg | Boole | Conj | Coth | Im | Re | Not | Sign => return None,
                    })
                })()
                .map(|op| StaticTermKind::Unary(op, self.store_index(x))),
                binary!(op @ (RankedMax | RankedMin), nary!(List, xs), n) => {
                    let op = match op {
                        RankedMax => RankedMinMaxOp::RankedMax,
                        RankedMin => RankedMinMaxOp::RankedMin,
                        _ => unreachable!(),
                    };
                    Some(StaticTermKind::RankedMinMax(
                        op,
                        xs.iter().map(|x| self.store_index(x)).collect(),
                        self.store_index(n),
                    ))
                }
                binary!(Root, nary!(List, xs), k) => Some(StaticTermKind::Root(
                    xs.iter().map(|x| self.store_index(x)).collect(),
                    self.store_index(k),
                )),
                binary!(op, x, y) => (|| {
                    Some(match op {
                        Add => ScalarBinaryOp::Add,
                        Atan2 => ScalarBinaryOp::Atan2,
                        BesselI => ScalarBinaryOp::BesselI,
                        BesselJ => ScalarBinaryOp::BesselJ,
                        BesselK => ScalarBinaryOp::BesselK,
                        BesselY => ScalarBinaryOp::BesselY,
                        Beta => ScalarBinaryOp::Beta,
                        Div => ScalarBinaryOp::Div,
                        EllipticEInc => ScalarBinaryOp::EllipticEInc,
                        EllipticFInc => ScalarBinaryOp::EllipticFInc,
                        EllipticPi => ScalarBinaryOp::EllipticPi,
                        ExpIntegralE => ScalarBinaryOp::ExpIntegralE,
                        GammaInc => ScalarBinaryOp::GammaInc,
                        GammaIncLower => ScalarBinaryOp::GammaIncLower,
                        GammaIncLowerRegularized => ScalarBinaryOp::GammaIncLowerRegularized,
                        GammaIncRegularized => ScalarBinaryOp::GammaIncRegularized,
                        Gcd => ScalarBinaryOp::Gcd,
                        HurwitzZeta => ScalarBinaryOp::HurwitzZeta,
                        Hypot => ScalarBinaryOp::Hypot,
                        Intersect => ScalarBinaryOp::Intersect,
                        InverseGammaIncLowerRegularized => {
                            ScalarBinaryOp::InverseGammaIncLowerRegularized
                        }
                        InverseGammaIncRegularized => ScalarBinaryOp::InverseGammaIncRegularized,
                        InverseJacobiCD => ScalarBinaryOp::InverseJacobiCD,
                        InverseJacobiCN => ScalarBinaryOp::InverseJacobiCN,
                        InverseJacobiDN => ScalarBinaryOp::InverseJacobiDN,
                        InverseJacobiSC => ScalarBinaryOp::InverseJacobiSC,
                        InverseJacobiSD => ScalarBinaryOp::InverseJacobiSD,
                        InverseJacobiSN => ScalarBinaryOp::InverseJacobiSN,
                        Jacobi(p, q) => ScalarBinaryOp::Jacobi(*p, *q),
                        LambertW => ScalarBinaryOp::LambertW,
                        Lcm => ScalarBinaryOp::Lcm,
                        Log => ScalarBinaryOp::Log,
                        Max => ScalarBinaryOp::Max,
                        Min => ScalarBinaryOp::Min,
                        Mod => ScalarBinaryOp::Mod,
                        ModCentered => ScalarBinaryOp::ModCentered,
                        Mul => ScalarBinaryOp::Mul,
                        Part2(part, f) => ScalarBinaryOp::Part2(*part, *f),
                        PolyGamma => ScalarBinaryOp::PolyGamma,
                        PolyLog => ScalarBinaryOp::PolyLog,
                        Pow => ScalarBinaryOp::Pow,
                        PowRational => ScalarBinaryOp::PowRational,
                        ReRecip => ScalarBinaryOp::ReRecip,
                        ReSignNonnegative => ScalarBinaryOp::ReSignNonnegative,
                        Sub => ScalarBinaryOp::Sub,
                        And | Complex | Eq | ExplicitRel(_) | Ge | Gt | Le | Lt | Or
                        | RankedMax | RankedMin | Root => return None,
                    })
                })()
                .map(|op| StaticTermKind::Binary(op, self.store_index(x), self.store_index(y))),
                ternary!(op, x, y, z) => Some(match op {
                    BetaInc => ScalarTernaryOp::BetaInc,
                    BetaIncRegularized => ScalarTernaryOp::BetaIncRegularized,
                    EllipticPiInc => ScalarTernaryOp::EllipticPiInc,
                    IfThenElse => ScalarTernaryOp::IfThenElse,
                    InverseBetaIncRegularized => ScalarTernaryOp::InverseBetaIncRegularized,
                    MulAdd => ScalarTernaryOp::MulAdd,
                    Part3(part, f) => ScalarTernaryOp::Part3(*part, *f),
                })
                .map(|op| {
                    StaticTermKind::Ternary(
                        op,
                        self.store_index(x),
                        self.store_index(y),
                        self.store_index(z),
                    )
                }),
                quaternary!(QuaternaryOp::Part4(part, f), x, y, z, w) => {
                    Some(StaticTermKind::Quaternary(
                        ScalarQuaternaryOp::Part4(*part, *f),
                        self.store_index(x),
                        self.store_index(y),
                        self.store_index(z),
                        self.store_index(w),
                    ))
                }
                nary!(Part6(part, f), xs) => Some(StaticTermKind::Senary(
                    ScalarSenaryOp::Part6(*part, *f),
                    array::from_fn(|i| self.store_index(&xs[i])),
                )),
                nary!(AndN | List | MaxN | MinN | OrN | Plus | Times, _) => None,
                pown!(x, n) => Some(StaticTermKind::Pown(self.store_index(x), *n)),
                rootn!(x, n) => Some(StaticTermKind::Rootn(self.store_index(x), *n)),
                error!() => panic!(),
                uninit!() => panic!(),
            };
            if let Some(k) = k {
                self.terms.push(StaticTerm {
                    kind: k,
                    site: self.site_map.get(e).copied(),
                    store_index: StoreIndex::new(i),
                    vars: e.vars,
                })
            }
        }
    }

    fn collect_atomic_forms(&mut self) {
        use BinaryOp::*;
        for e in self.bool_exprs.iter().copied() {
            let k = match e {
                binary!(op @ (Eq | Le | Lt), x, _) => {
                    let op = match op {
                        Eq => RelOp::EqZero,
                        Le => RelOp::LeZero,
                        Lt => RelOp::LtZero,
                        _ => unreachable!(),
                    };
                    Some(StaticFormKind::Atomic(op, self.store_index(x)))
                }
                _ => None,
            };
            if let Some(k) = k {
                self.form_index.insert(e, self.forms.len() as FormIndex);
                self.forms.push(StaticForm { kind: k })
            }
        }
    }

    fn collect_compound_forms(&mut self) {
        use {BinaryOp::*, UnaryOp::*};
        for e in self.bool_exprs.iter().copied() {
            let k = match e {
                bool_constant!(a) => Some(StaticFormKind::Constant(*a)),
                binary!(ExplicitRel(_), _, _) => Some(StaticFormKind::Constant(true)),
                unary!(Not, x) => Some(StaticFormKind::Not(self.form_index(x))),
                binary!(And, x, y) => {
                    Some(StaticFormKind::And(self.form_index(x), self.form_index(y)))
                }
                binary!(Or, x, y) => {
                    Some(StaticFormKind::Or(self.form_index(x), self.form_index(y)))
                }
                _ => None,
            };
            if let Some(k) = k {
                self.form_index.insert(e, self.forms.len() as FormIndex);
                self.forms.push(StaticForm { kind: k })
            }
        }
    }

    fn form_index(&self, e: &Expr) -> FormIndex {
        self.form_index[e]
    }

    pub(super) fn store_index(&self, e: &Expr) -> StoreIndex {
        StoreIndex::new(self.real_expr_index_map[e])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{context::Context, parse::parse_expr, visit::*};
    use std::collections::BTreeMap;

    #[test]
    fn assign_site() {
        // Tests which expressions share a branch cut site.
        fn test(input: &str, expected: &[&[&str]]) {
            let mut e = parse_expr(input, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            expand_complex_functions(&mut e);
            simplify(&mut e);
            let mut groups = BTreeMap::<_, Vec<_>>::new();
            for (e, site) in AssignSite::new(&e).site_map {
                let group = groups.entry(format!("{site:?}")).or_default();
                group.push(format!("{}", e.dump_short()));
                group.sort();
            }
            assert_eq!(groups.into_values().collect::<Vec<_>>(), expected);
        }

        test(
            "log(x + i y) + sqrt(x + i y) + cosh⁻¹(x + i y - 1)",
            &[&["(Atan2 y x)", "(ImAcosh (Plus -1 x) y)", "(ImSqrt x y)"]],
        );
        test(
            "W(x + i y + 1) + W(1, x + i y) + log(x + i y)",
            &[&[
                "(Atan2 y x)",
                "(ImLambertW 0 (Plus 1 x) y)",
                "(ImLambertW 1 x y)",
                "(ReLambertW 0 (Plus 1 x) y)",
                "(ReLambertW 1 x y)",
            ]],
        );
        test(
            "Chi(x + i y) + Ci(x + i y) + Ei(x + i y + 1) + li(x + i y) + log(x + i y)",
            &[&[
                "(Atan2 y x)",
                "(ImChi x y)",
                "(ImCi x y)",
                "(ImEi (Plus 1 x) y)",
                "(ImLi x y)",
            ]],
        );
        test(
            "logΓ(x + i y) + log(x + i y)",
            &[&["(Atan2 y x)", "(ImLnGamma x y)"]],
        );
        test(
            "F(x + i y, 3) + Π(2, x + i y, 3)",
            &[
                &["(ImEllipticFInc x y 3 0)", "(ReEllipticFInc x y 3 0)"],
                &[
                    "(ImEllipticPiInc 2 0 x y 3 0)",
                    "(ReEllipticPiInc 2 0 x y 3 0)",
                ],
            ],
        );
        test(
            "|J(x, i y)| + Re(J(x, i y))",
            &[&["(AbsBesselJ x 0 0 y)", "(ReBesselJ x 0 0 y)"]],
        );
        test(
            "|ζ(x, i y)| + Re(ζ(x, i y))",
            &[&["(AbsHurwitzZeta x 0 0 y)", "(ReHurwitzZeta x 0 0 y)"]],
        );
        test(
            "|Li(x, i y)| + Re(Li(x, i y))",
            &[&["(AbsPolyLog x 0 0 y)", "(RePolyLog x 0 0 y)"]],
        );
        // Im(sech⁻¹(x + i y)) is continuous at y = 0 from y < 0.
        test("sech⁻¹(x + i y) + sqrt(x + i y)", &[]);
        // For y = 0 and -1 < x < 0, the branches of the two `Atan2` are different.
        test("log(x + i y) + log(x + i y + 1)", &[]);
    }
}
