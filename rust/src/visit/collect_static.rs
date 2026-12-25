use crate::{
    ast::{BinaryOp, Expr, NaryOp, TernaryOp, UnaryOp, ValueType},
    binary, bool_constant, constant, error,
    interval_set::Site,
    nary, nullary,
    ops::{
        FormIndex, RankedMinMaxOp, RelOp, ScalarBinaryOp, ScalarTernaryOp, ScalarUnaryOp,
        StaticForm, StaticFormKind, StaticTerm, StaticTermKind, StoreIndex,
    },
    pown, rootn, ternary, unary, uninit, var,
    vars::{VarIndex, VarSet},
};
use std::{
    collections::{HashMap, HashSet},
    hash::{Hash, Hasher},
    ops::Deref,
};

/// A possibly dangling reference to a value.
/// All operations except `from` and `clone` are **unsafe** despite not being marked as so.
struct UnsafeRef<T: Eq + Hash> {
    ptr: *const T,
}

impl<T: Eq + Hash> UnsafeRef<T> {
    fn from(x: &T) -> Self {
        Self { ptr: x as *const T }
    }
}

impl<T: Eq + Hash> Clone for UnsafeRef<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Eq + Hash> Copy for UnsafeRef<T> {}

impl<T: Eq + Hash> Deref for UnsafeRef<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        unsafe { &*self.ptr }
    }
}

impl<T: Eq + Hash> PartialEq for UnsafeRef<T> {
    fn eq(&self, rhs: &Self) -> bool {
        unsafe { *self.ptr == *rhs.ptr }
    }
}

impl<T: Eq + Hash> Eq for UnsafeRef<T> {}

impl<T: Eq + Hash> Hash for UnsafeRef<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        unsafe { (*self.ptr).hash(state) }
    }
}

type SiteMap = HashMap<UnsafeExprRef, Site>;
type UnsafeExprRef = UnsafeRef<Expr>;

/// Assigns a branch cut site to each sub-expression which appears multiple times
/// and can perform branch cut.
///
/// It also collects boolean-valued expressions in the topological order.
pub struct AssignSite {
    bool_exprs: Vec<UnsafeExprRef>,
    next_site: u8,
    real_exprs: Vec<UnsafeExprRef>,
    site_map: SiteMap,
    visited: HashSet<UnsafeExprRef>,
}

impl AssignSite {
    pub fn new(e: &Expr) -> Self {
        let mut v = AssignSite {
            bool_exprs: vec![],
            next_site: 0,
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
        for e in nodes {
            let e_ref = UnsafeExprRef::from(e);
            let repeated = if v.visited.contains(&e_ref) {
                true
            } else {
                match e.ty {
                    ValueType::Boolean => v.bool_exprs.push(e_ref),
                    ValueType::Real => v.real_exprs.push(e_ref),
                    _ => (),
                }
                v.visited.insert(e_ref);
                occurrences[&e.node_address()] > 1
            };
            if repeated
                && !v.site_map.contains_key(&e_ref)
                && Self::expr_can_perform_cut(e)
                && v.next_site <= Site::MAX
            {
                v.site_map.insert(e_ref, Site::new(v.next_site));
                v.next_site += 1;
            }
        }
        v
    }

    /// Returns `true` if the expression can perform branch cut on evaluation.
    fn expr_can_perform_cut(e: &Expr) -> bool {
        use {BinaryOp::*, UnaryOp::*};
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
                    | JacobiCD
                    | JacobiCS
                    | JacobiDC
                    | JacobiDS
                    | JacobiSC
                    | JacobiSD
                    | Lcm
                    | Log
                    | Mod
                    | ModCentered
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
            binary!(PolyLog, constant!(n), _) => {
                n.to_f64().is_some_and(|n| n <= 0.0 && n % 2.0 == 0.0)
            }
            pown!(_, n) if n % 2 == -1 => true,
            _ => false,
        }
    }
}

/// Collects real-valued expressions, ordered topologically.
pub struct CollectRealExprs {
    exprs: Vec<UnsafeExprRef>,
    index_map: HashMap<UnsafeExprRef, usize>,
}

impl CollectRealExprs {
    pub fn new(e: &Expr, vars: VarSet) -> Self {
        let mut exprs = vec![];
        let mut index_map = HashMap::new();
        for e in e.subexprs() {
            if e.ty == ValueType::Real && vars.contains(e.vars) {
                let e_ref = UnsafeExprRef::from(e);
                index_map.entry(e_ref).or_insert_with(|| {
                    let index = exprs.len();
                    exprs.push(e_ref);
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
    bool_exprs: Vec<UnsafeExprRef>,
    form_index: HashMap<UnsafeExprRef, FormIndex>,
    real_expr_index_map: HashMap<UnsafeExprRef, usize>,
    real_exprs: Vec<UnsafeExprRef>,
    site_map: SiteMap,
    var_index: &'a HashMap<VarSet, VarIndex>,
}

impl<'a> CollectStatic<'a> {
    pub fn new(
        assign_site: AssignSite,
        collect_real_exprs: CollectRealExprs,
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
            let k = match &*e {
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
                        Arg | Boole | Conj | Im | Re | Not | Sign => return None,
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
                        EllipticF => ScalarBinaryOp::EllipticF,
                        EllipticPi => ScalarBinaryOp::EllipticPi,
                        ExpIntegralE => ScalarBinaryOp::ExpIntegralE,
                        GammaInc => ScalarBinaryOp::GammaInc,
                        GammaIncLower => ScalarBinaryOp::GammaIncLower,
                        GammaIncLowerRegularized => ScalarBinaryOp::GammaIncLowerRegularized,
                        GammaIncRegularized => ScalarBinaryOp::GammaIncRegularized,
                        Gcd => ScalarBinaryOp::Gcd,
                        Hypot => ScalarBinaryOp::Hypot,
                        ImSinc => ScalarBinaryOp::ImSinc,
                        ImUndefAt0 => ScalarBinaryOp::ImUndefAt0,
                        ImZeta => ScalarBinaryOp::ImZeta,
                        Intersect => ScalarBinaryOp::Intersect,
                        InverseGammaIncLowerRegularized => {
                            ScalarBinaryOp::InverseGammaIncLowerRegularized
                        }
                        InverseGammaIncRegularized => ScalarBinaryOp::InverseGammaIncRegularized,
                        JacobiCD => ScalarBinaryOp::JacobiCD,
                        JacobiCN => ScalarBinaryOp::JacobiCN,
                        JacobiCS => ScalarBinaryOp::JacobiCS,
                        JacobiDC => ScalarBinaryOp::JacobiDC,
                        JacobiDN => ScalarBinaryOp::JacobiDN,
                        JacobiDS => ScalarBinaryOp::JacobiDS,
                        JacobiSC => ScalarBinaryOp::JacobiSC,
                        JacobiSD => ScalarBinaryOp::JacobiSD,
                        JacobiSN => ScalarBinaryOp::JacobiSN,
                        LambertW => ScalarBinaryOp::LambertW,
                        Lcm => ScalarBinaryOp::Lcm,
                        Log => ScalarBinaryOp::Log,
                        Max => ScalarBinaryOp::Max,
                        Min => ScalarBinaryOp::Min,
                        Mod => ScalarBinaryOp::Mod,
                        ModCentered => ScalarBinaryOp::ModCentered,
                        Mul => ScalarBinaryOp::Mul,
                        PolyGamma => ScalarBinaryOp::PolyGamma,
                        PolyLog => ScalarBinaryOp::PolyLog,
                        Pow => ScalarBinaryOp::Pow,
                        PowRational => ScalarBinaryOp::PowRational,
                        ReLn => ScalarBinaryOp::ReLn,
                        ReRecip => ScalarBinaryOp::ReRecip,
                        ReSignNonnegative => ScalarBinaryOp::ReSignNonnegative,
                        ReSinc => ScalarBinaryOp::ReSinc,
                        ReUndefAt0 => ScalarBinaryOp::ReUndefAt0,
                        ReZeta => ScalarBinaryOp::ReZeta,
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
                })
                .map(|op| {
                    StaticTermKind::Ternary(
                        op,
                        self.store_index(x),
                        self.store_index(y),
                        self.store_index(z),
                    )
                }),
                nary!(AndN | List | MaxN | MinN | OrN | Plus | Times, _) => None,
                pown!(x, n) => Some(StaticTermKind::Pown(self.store_index(x), *n)),
                rootn!(x, n) => Some(StaticTermKind::Rootn(self.store_index(x), *n)),
                error!() => panic!(),
                uninit!() => panic!(),
            };
            if let Some(k) = k {
                self.terms.push(StaticTerm {
                    kind: k,
                    site: self.site_map.get(&UnsafeExprRef::from(&e)).copied(),
                    store_index: StoreIndex::new(i),
                    vars: e.vars,
                })
            }
        }
    }

    fn collect_atomic_forms(&mut self) {
        use BinaryOp::*;
        for e in self.bool_exprs.iter().copied() {
            let k = match &*e {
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
                self.form_index
                    .insert(UnsafeExprRef::from(&e), self.forms.len() as FormIndex);
                self.forms.push(StaticForm { kind: k })
            }
        }
    }

    fn collect_compound_forms(&mut self) {
        use {BinaryOp::*, UnaryOp::*};
        for e in self.bool_exprs.iter().copied() {
            let k = match &*e {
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
                self.form_index
                    .insert(UnsafeExprRef::from(&e), self.forms.len() as FormIndex);
                self.forms.push(StaticForm { kind: k })
            }
        }
    }

    fn form_index(&self, e: &Expr) -> FormIndex {
        self.form_index[&UnsafeExprRef::from(e)]
    }

    pub(super) fn store_index(&self, e: &Expr) -> StoreIndex {
        let e_ref = UnsafeExprRef::from(e);
        let index = self.real_expr_index_map[&e_ref];
        StoreIndex::new(index)
    }
}
