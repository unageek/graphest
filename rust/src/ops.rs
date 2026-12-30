use crate::{
    ast::{
        BinaryComplexOp, JacobiLetter, QuaternaryComplexOp, SenaryComplexOp, TernaryComplexOp,
        UndefinedDomain,
    },
    interval_set::{DecSignSet, Site, TupperIntervalSet},
    vars::{VarIndex, VarSet, VarType},
};
use smallvec::SmallVec;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct StoreIndex(u32);

impl StoreIndex {
    pub fn new(i: usize) -> Self {
        Self(u32::try_from(i).unwrap())
    }

    pub fn get(&self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Debug)]
pub struct OptionalValueStore<T: Clone>(Vec<Option<T>>);

impl<T: Clone> OptionalValueStore<T> {
    pub fn new(size: usize) -> Self {
        Self(vec![None; size])
    }

    pub fn get(&self, index: StoreIndex) -> Option<&T> {
        self.0[index.get()].as_ref()
    }

    pub fn insert(&mut self, index: StoreIndex, value: T) -> Option<T> {
        self.0[index.get()].replace(value)
    }

    pub fn remove(&mut self, index: StoreIndex) -> Option<T> {
        self.0[index.get()].take()
    }
}

pub type FormIndex = u32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarUnaryOp {
    Abs,
    Acos,
    Acosh,
    AiryAi,
    AiryAiPrime,
    AiryBi,
    AiryBiPrime,
    Asin,
    Asinh,
    Atan,
    Atanh,
    BooleEqZero,
    BooleLeZero,
    BooleLtZero,
    Ceil,
    Chi,
    Ci,
    Cos,
    Cosh,
    Cot,
    Digamma,
    Ei,
    EllipticE,
    EllipticK,
    Erf,
    Erfc,
    Erfi,
    Exp,
    Floor,
    FresnelC,
    FresnelS,
    Gamma,
    InverseErf,
    InverseErfc,
    Li,
    Ln,
    LnGamma,
    Neg,
    Recip,
    Shi,
    Si,
    Sin,
    Sinc,
    Sinh,
    Sqr,
    Sqrt,
    Tan,
    Tanh,
    UndefinedFor(UndefinedDomain),
    Zeta,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarBinaryOp {
    Abs2(BinaryComplexOp),
    Add,
    Atan2,
    BesselI,
    BesselJ,
    BesselK,
    BesselY,
    Beta,
    Div,
    EllipticEInc,
    EllipticFInc,
    EllipticPi,
    ExpIntegralE,
    GammaInc,
    GammaIncLower,
    GammaIncLowerRegularized,
    GammaIncRegularized,
    Gcd,
    Hypot,
    Im2(BinaryComplexOp),
    Intersect,
    InverseGammaIncLowerRegularized,
    InverseGammaIncRegularized,
    InverseJacobiCD,
    InverseJacobiCN,
    InverseJacobiDN,
    InverseJacobiSC,
    InverseJacobiSD,
    InverseJacobiSN,
    Jacobi(JacobiLetter, JacobiLetter),
    LambertW,
    Lcm,
    Log,
    Max,
    Min,
    Mod,
    ModCentered,
    Mul,
    PolyGamma,
    PolyLog,
    Pow,
    PowRational,
    Re2(BinaryComplexOp),
    ReRecip,
    ReSignNonnegative,
    Sub,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarTernaryOp {
    Abs3(TernaryComplexOp),
    BetaInc,
    BetaIncRegularized,
    EllipticPiInc,
    IfThenElse,
    Im3(TernaryComplexOp),
    InverseBetaIncRegularized,
    MulAdd,
    Re3(TernaryComplexOp),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarQuaternaryOp {
    Abs4(QuaternaryComplexOp),
    Im4(QuaternaryComplexOp),
    Re4(QuaternaryComplexOp),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarSenaryOp {
    Abs6(SenaryComplexOp),
    Im6(SenaryComplexOp),
    Re6(SenaryComplexOp),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankedMinMaxOp {
    RankedMax,
    RankedMin,
}

#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RelOp {
    EqZero,
    LeZero,
    LtZero,
}

#[derive(Clone, Debug)]
pub enum StaticTermKind {
    Constant(Box<TupperIntervalSet>),
    Var(VarIndex, VarType),
    Unary(ScalarUnaryOp, StoreIndex),
    Binary(ScalarBinaryOp, StoreIndex, StoreIndex),
    Ternary(ScalarTernaryOp, StoreIndex, StoreIndex, StoreIndex),
    Quaternary(
        ScalarQuaternaryOp,
        StoreIndex,
        StoreIndex,
        StoreIndex,
        StoreIndex,
    ),
    Senary(ScalarSenaryOp, [StoreIndex; 6]),
    Pown(StoreIndex, i32),
    Rootn(StoreIndex, u32),
    RankedMinMax(RankedMinMaxOp, Vec<StoreIndex>, StoreIndex),
    Root(Vec<StoreIndex>, StoreIndex),
}

/// A term in a cache-efficient representation.
#[derive(Clone, Debug)]
pub struct StaticTerm {
    pub kind: StaticTermKind,
    pub site: Option<Site>,
    pub store_index: StoreIndex,
    pub vars: VarSet,
}

impl StaticTerm {
    pub fn put(&self, store: &mut OptionalValueStore<TupperIntervalSet>, value: TupperIntervalSet) {
        store.insert(self.store_index, value);
    }

    /// Evaluates the term and puts the result in the value store.
    ///
    /// Panics if the term is of the kind [`StaticTermKind::Var`].
    pub fn put_eval(&self, terms: &[Self], ts: &mut OptionalValueStore<TupperIntervalSet>) {
        use {
            RankedMinMaxOp::*, ScalarBinaryOp::*, ScalarQuaternaryOp::*, ScalarSenaryOp::*,
            ScalarTernaryOp::*, ScalarUnaryOp::*, StaticTermKind::*,
        };

        if ts.get(self.store_index).is_some() {
            return;
        }

        match &self.kind {
            Unary(_, x) | Pown(x, _) | Rootn(x, _) => {
                if ts.get(*x).is_none() {
                    terms[x.get()].put_eval(terms, ts);
                }
            }
            Binary(_, x, y) => {
                if ts.get(*x).is_none() {
                    terms[x.get()].put_eval(terms, ts);
                }
                if ts.get(*y).is_none() {
                    terms[y.get()].put_eval(terms, ts);
                }
            }
            Ternary(IfThenElse, cond, t, f) => {
                if ts.get(*cond).is_none() {
                    terms[cond.get()].put_eval(terms, ts);
                }
                let c = &ts.get(*cond).unwrap();
                let eval_t = c.iter().any(|x| x.x.contains(1.0));
                let eval_f = c.iter().any(|x| x.x.contains(0.0));
                if eval_t && ts.get(*t).is_none() {
                    terms[t.get()].put_eval(terms, ts);
                }
                if eval_f && ts.get(*f).is_none() {
                    terms[f.get()].put_eval(terms, ts);
                }
            }
            Ternary(_, x, y, z) => {
                if ts.get(*x).is_none() {
                    terms[x.get()].put_eval(terms, ts);
                }
                if ts.get(*y).is_none() {
                    terms[y.get()].put_eval(terms, ts);
                }
                if ts.get(*z).is_none() {
                    terms[z.get()].put_eval(terms, ts);
                }
            }
            Quaternary(_, x, y, z, w) => {
                for x in [x, y, z, w] {
                    if ts.get(*x).is_none() {
                        terms[x.get()].put_eval(terms, ts);
                    }
                }
            }
            Senary(_, xs) => {
                for x in xs {
                    if ts.get(*x).is_none() {
                        terms[x.get()].put_eval(terms, ts);
                    }
                }
            }
            RankedMinMax(_, xs, n) | Root(xs, n) => {
                for x in xs {
                    if ts.get(*x).is_none() {
                        terms[x.get()].put_eval(terms, ts);
                    }
                }
                if ts.get(*n).is_none() {
                    terms[n.get()].put_eval(terms, ts);
                }
            }
            Constant(_) | Var(_, _) => (),
        }

        let dummy_interval_set = TupperIntervalSet::new();

        match &self.kind {
            Constant(x) => self.put(ts, *x.clone()),
            Unary(Abs, x) => self.put(ts, ts.get(*x).unwrap().abs()),
            Unary(Acos, x) => self.put(ts, ts.get(*x).unwrap().acos()),
            Unary(Acosh, x) => self.put(ts, ts.get(*x).unwrap().acosh()),
            Unary(AiryAi, x) => self.put(ts, ts.get(*x).unwrap().airy_ai()),
            Unary(AiryAiPrime, x) => self.put(ts, ts.get(*x).unwrap().airy_ai_prime()),
            Unary(AiryBi, x) => self.put(ts, ts.get(*x).unwrap().airy_bi()),
            Unary(AiryBiPrime, x) => self.put(ts, ts.get(*x).unwrap().airy_bi_prime()),
            Unary(Asin, x) => self.put(ts, ts.get(*x).unwrap().asin()),
            Unary(Asinh, x) => self.put(ts, ts.get(*x).unwrap().asinh()),
            Unary(Atan, x) => self.put(ts, ts.get(*x).unwrap().atan()),
            Unary(Atanh, x) => self.put(ts, ts.get(*x).unwrap().atanh()),
            Unary(BooleEqZero, x) => self.put(ts, ts.get(*x).unwrap().boole_eq_zero(self.site)),
            Unary(BooleLeZero, x) => self.put(ts, ts.get(*x).unwrap().boole_le_zero(self.site)),
            Unary(BooleLtZero, x) => self.put(ts, ts.get(*x).unwrap().boole_lt_zero(self.site)),
            Unary(Ceil, x) => self.put(ts, ts.get(*x).unwrap().ceil(self.site)),
            Unary(Chi, x) => self.put(ts, ts.get(*x).unwrap().chi()),
            Unary(Ci, x) => self.put(ts, ts.get(*x).unwrap().ci()),
            Unary(Cos, x) => self.put(ts, ts.get(*x).unwrap().cos()),
            Unary(Cosh, x) => self.put(ts, ts.get(*x).unwrap().cosh()),
            Unary(Cot, x) => self.put(ts, ts.get(*x).unwrap().cot(self.site)),
            Unary(Digamma, x) => self.put(ts, ts.get(*x).unwrap().digamma(self.site)),
            Unary(Ei, x) => self.put(ts, ts.get(*x).unwrap().ei()),
            Unary(EllipticE, x) => self.put(ts, ts.get(*x).unwrap().elliptic_e()),
            Unary(EllipticK, x) => self.put(ts, ts.get(*x).unwrap().elliptic_k()),
            Unary(Erf, x) => self.put(ts, ts.get(*x).unwrap().erf()),
            Unary(Erfc, x) => self.put(ts, ts.get(*x).unwrap().erfc()),
            Unary(Erfi, x) => self.put(ts, ts.get(*x).unwrap().erfi()),
            Unary(Exp, x) => self.put(ts, ts.get(*x).unwrap().exp()),
            Unary(Floor, x) => self.put(ts, ts.get(*x).unwrap().floor(self.site)),
            Unary(FresnelC, x) => self.put(ts, ts.get(*x).unwrap().fresnel_c()),
            Unary(FresnelS, x) => self.put(ts, ts.get(*x).unwrap().fresnel_s()),
            Unary(Gamma, x) => self.put(ts, ts.get(*x).unwrap().gamma(self.site)),
            Unary(InverseErf, x) => self.put(ts, ts.get(*x).unwrap().inverse_erf()),
            Unary(InverseErfc, x) => self.put(ts, ts.get(*x).unwrap().inverse_erfc()),
            Unary(Li, x) => self.put(ts, ts.get(*x).unwrap().li()),
            Unary(Ln, x) => self.put(ts, ts.get(*x).unwrap().ln()),
            Unary(LnGamma, x) => self.put(ts, ts.get(*x).unwrap().ln_gamma()),
            Unary(Neg, x) => self.put(ts, -ts.get(*x).unwrap()),
            Unary(Recip, x) => self.put(ts, ts.get(*x).unwrap().recip(self.site)),
            Unary(Shi, x) => self.put(ts, ts.get(*x).unwrap().shi()),
            Unary(Si, x) => self.put(ts, ts.get(*x).unwrap().si()),
            Unary(Sin, x) => self.put(ts, ts.get(*x).unwrap().sin()),
            Unary(Sinc, x) => self.put(ts, ts.get(*x).unwrap().sinc()),
            Unary(Sinh, x) => self.put(ts, ts.get(*x).unwrap().sinh()),
            Unary(Sqr, x) => self.put(ts, ts.get(*x).unwrap().sqr()),
            Unary(Sqrt, x) => self.put(ts, ts.get(*x).unwrap().sqrt()),
            Unary(Tan, x) => self.put(ts, ts.get(*x).unwrap().tan(self.site)),
            Unary(Tanh, x) => self.put(ts, ts.get(*x).unwrap().tanh()),
            Unary(UndefinedFor(u), x) => self.put(ts, ts.get(*x).unwrap().undefined_for(*u)),
            Unary(Zeta, x) => self.put(ts, ts.get(*x).unwrap().zeta()),
            Binary(Abs2(f), x, y) => {
                self.put(ts, ts.get(*x).unwrap().abs2(ts.get(*y).unwrap(), *f))
            }
            Binary(Add, x, y) => self.put(ts, ts.get(*x).unwrap() + ts.get(*y).unwrap()),
            Binary(Atan2, y, x) => self.put(
                ts,
                ts.get(*y).unwrap().atan2(ts.get(*x).unwrap(), self.site),
            ),
            Binary(BesselI, n, x) => {
                self.put(ts, ts.get(*n).unwrap().bessel_i(ts.get(*x).unwrap()))
            }
            Binary(BesselJ, n, x) => {
                self.put(ts, ts.get(*n).unwrap().bessel_j(ts.get(*x).unwrap()))
            }
            Binary(BesselK, n, x) => {
                self.put(ts, ts.get(*n).unwrap().bessel_k(ts.get(*x).unwrap()))
            }
            Binary(BesselY, n, x) => {
                self.put(ts, ts.get(*n).unwrap().bessel_y(ts.get(*x).unwrap()))
            }
            Binary(Beta, a, b) => {
                self.put(ts, ts.get(*a).unwrap().beta(ts.get(*b).unwrap(), self.site))
            }
            Binary(Div, x, y) => {
                self.put(ts, ts.get(*x).unwrap().div(ts.get(*y).unwrap(), self.site))
            }
            Binary(EllipticEInc, phi, m) => self.put(
                ts,
                ts.get(*phi).unwrap().elliptic_e_inc(ts.get(*m).unwrap()),
            ),
            Binary(EllipticFInc, phi, m) => self.put(
                ts,
                ts.get(*phi).unwrap().elliptic_f_inc(ts.get(*m).unwrap()),
            ),
            Binary(EllipticPi, n, m) => {
                self.put(ts, ts.get(*n).unwrap().elliptic_pi(ts.get(*m).unwrap()))
            }
            Binary(ExpIntegralE, n, x) => {
                self.put(ts, ts.get(*n).unwrap().exp_integral_e(ts.get(*x).unwrap()))
            }
            Binary(GammaInc, a, x) => {
                self.put(ts, ts.get(*a).unwrap().gamma_inc(ts.get(*x).unwrap()))
            }
            Binary(GammaIncLower, a, x) => {
                self.put(ts, ts.get(*a).unwrap().gamma_inc_lower(ts.get(*x).unwrap()))
            }
            Binary(GammaIncLowerRegularized, a, x) => self.put(
                ts,
                ts.get(*a)
                    .unwrap()
                    .gamma_inc_lower_regularized(ts.get(*x).unwrap()),
            ),
            Binary(GammaIncRegularized, a, x) => self.put(
                ts,
                ts.get(*a)
                    .unwrap()
                    .gamma_inc_regularized(ts.get(*x).unwrap()),
            ),
            Binary(Gcd, x, y) => {
                self.put(ts, ts.get(*x).unwrap().gcd(ts.get(*y).unwrap(), self.site))
            }
            Binary(Hypot, x, y) => self.put(ts, ts.get(*x).unwrap().hypot(ts.get(*y).unwrap())),
            Binary(Im2(f), x, y) => self.put(
                ts,
                ts.get(*x).unwrap().im2(ts.get(*y).unwrap(), *f, self.site),
            ),
            Binary(Intersect, x, y) => {
                self.put(ts, ts.get(*x).unwrap().intersect(ts.get(*y).unwrap()))
            }
            Binary(InverseGammaIncLowerRegularized, a, y) => self.put(
                ts,
                ts.get(*a)
                    .unwrap()
                    .inverse_gamma_inc_lower_regularized(ts.get(*y).unwrap()),
            ),
            Binary(InverseGammaIncRegularized, a, y) => self.put(
                ts,
                ts.get(*a)
                    .unwrap()
                    .inverse_gamma_inc_regularized(ts.get(*y).unwrap()),
            ),
            Binary(InverseJacobiCD, x, m) => self.put(
                ts,
                ts.get(*x).unwrap().inverse_jacobi_cd(ts.get(*m).unwrap()),
            ),
            Binary(InverseJacobiCN, x, m) => self.put(
                ts,
                ts.get(*x).unwrap().inverse_jacobi_cn(ts.get(*m).unwrap()),
            ),
            Binary(InverseJacobiDN, x, m) => self.put(
                ts,
                ts.get(*x).unwrap().inverse_jacobi_dn(ts.get(*m).unwrap()),
            ),
            Binary(InverseJacobiSC, x, m) => self.put(
                ts,
                ts.get(*x).unwrap().inverse_jacobi_sc(ts.get(*m).unwrap()),
            ),
            Binary(InverseJacobiSD, x, m) => self.put(
                ts,
                ts.get(*x).unwrap().inverse_jacobi_sd(ts.get(*m).unwrap()),
            ),
            Binary(InverseJacobiSN, x, m) => self.put(
                ts,
                ts.get(*x).unwrap().inverse_jacobi_sn(ts.get(*m).unwrap()),
            ),
            Binary(Jacobi(p, q), u, m) => self.put(
                ts,
                ts.get(*u)
                    .unwrap()
                    .jacobi(ts.get(*m).unwrap(), *p, *q, self.site),
            ),
            Binary(LambertW, k, x) => {
                self.put(ts, ts.get(*k).unwrap().lambert_w(ts.get(*x).unwrap()))
            }
            Binary(Lcm, x, y) => {
                self.put(ts, ts.get(*x).unwrap().lcm(ts.get(*y).unwrap(), self.site))
            }
            // Beware the order of arguments.
            Binary(Log, b, x) => {
                self.put(ts, ts.get(*x).unwrap().log(ts.get(*b).unwrap(), self.site))
            }
            Binary(Max, x, y) => self.put(ts, ts.get(*x).unwrap().max(ts.get(*y).unwrap())),
            Binary(Min, x, y) => self.put(ts, ts.get(*x).unwrap().min(ts.get(*y).unwrap())),
            Binary(Mod, x, y) => self.put(
                ts,
                ts.get(*x).unwrap().modulo(ts.get(*y).unwrap(), self.site),
            ),
            Binary(ModCentered, x, y) => self.put(
                ts,
                ts.get(*x)
                    .unwrap()
                    .modulo_centered(ts.get(*y).unwrap(), self.site),
            ),
            Binary(Mul, x, y) => self.put(ts, ts.get(*x).unwrap() * ts.get(*y).unwrap()),
            Binary(PolyGamma, n, x) => self.put(
                ts,
                ts.get(*n)
                    .unwrap()
                    .polygamma(ts.get(*x).unwrap(), self.site),
            ),
            Binary(PolyLog, n, x) => self.put(
                ts,
                ts.get(*n).unwrap().polylog(ts.get(*x).unwrap(), self.site),
            ),
            Binary(Pow, x, y) => {
                self.put(ts, ts.get(*x).unwrap().pow(ts.get(*y).unwrap(), self.site))
            }
            Binary(PowRational, x, y) => self.put(
                ts,
                ts.get(*x)
                    .unwrap()
                    .pow_rational(ts.get(*y).unwrap(), self.site),
            ),
            Binary(Re2(f), x, y) => self.put(
                ts,
                ts.get(*x).unwrap().re2(ts.get(*y).unwrap(), *f, self.site),
            ),
            Binary(ReRecip, x, y) => self.put(
                ts,
                ts.get(*x).unwrap().re_recip(ts.get(*y).unwrap(), self.site),
            ),
            Binary(ReSignNonnegative, x, y) => self.put(
                ts,
                ts.get(*x)
                    .unwrap()
                    .re_sign_nonnegative(ts.get(*y).unwrap(), self.site),
            ),
            Binary(Sub, x, y) => self.put(ts, ts.get(*x).unwrap() - ts.get(*y).unwrap()),
            Ternary(Abs3(f), x, y, z) => self.put(
                ts,
                ts.get(*x)
                    .unwrap()
                    .abs3(ts.get(*y).unwrap(), ts.get(*z).unwrap(), *f),
            ),
            Ternary(BetaInc, x, a, b) => self.put(
                ts,
                ts.get(*x)
                    .unwrap()
                    .beta_inc(ts.get(*a).unwrap(), ts.get(*b).unwrap()),
            ),
            Ternary(BetaIncRegularized, x, a, b) => self.put(
                ts,
                ts.get(*x)
                    .unwrap()
                    .beta_inc_regularized(ts.get(*a).unwrap(), ts.get(*b).unwrap()),
            ),
            Ternary(EllipticPiInc, n, phi, m) => self.put(
                ts,
                ts.get(*n)
                    .unwrap()
                    .elliptic_pi_inc(ts.get(*phi).unwrap(), ts.get(*m).unwrap()),
            ),
            Ternary(IfThenElse, cond, t, f) => self.put(
                ts,
                ts.get(*cond).unwrap().if_then_else(
                    ts.get(*t).unwrap_or(&dummy_interval_set),
                    ts.get(*f).unwrap_or(&dummy_interval_set),
                ),
            ),
            Ternary(Im3(f), x, y, z) => self.put(
                ts,
                ts.get(*x)
                    .unwrap()
                    .im3(ts.get(*y).unwrap(), ts.get(*z).unwrap(), *f, self.site),
            ),
            Ternary(InverseBetaIncRegularized, y, a, b) => self.put(
                ts,
                ts.get(*y)
                    .unwrap()
                    .inverse_beta_inc_regularized(ts.get(*a).unwrap(), ts.get(*b).unwrap()),
            ),
            Ternary(MulAdd, x, y, z) => self.put(
                ts,
                ts.get(*x)
                    .unwrap()
                    .mul_add(ts.get(*y).unwrap(), ts.get(*z).unwrap()),
            ),
            Ternary(Re3(f), x, y, z) => self.put(
                ts,
                ts.get(*x)
                    .unwrap()
                    .re3(ts.get(*y).unwrap(), ts.get(*z).unwrap(), *f, self.site),
            ),
            Quaternary(op, x, y, a, b) => {
                let [x, y, a, b] = [x, y, a, b].map(|x| ts.get(*x).unwrap());
                let z = match *op {
                    Abs4(f) => x.abs4(y, a, b, f, self.site),
                    Im4(f) => x.im4(y, a, b, f, self.site),
                    Re4(f) => x.re4(y, a, b, f, self.site),
                };
                self.put(ts, z);
            }
            Senary(op, xs) => {
                let xs = xs.each_ref().map(|x| ts.get(*x).unwrap());
                let z = match *op {
                    Abs6(f) => TupperIntervalSet::abs6(xs, f, self.site),
                    Im6(f) => TupperIntervalSet::im6(xs, f, self.site),
                    Re6(f) => TupperIntervalSet::re6(xs, f, self.site),
                };
                self.put(ts, z);
            }
            Pown(x, n) => self.put(ts, ts.get(*x).unwrap().pown(*n, self.site)),
            Rootn(x, n) => self.put(ts, ts.get(*x).unwrap().rootn(*n)),
            RankedMinMax(op, xs, n) => {
                let y = {
                    let xs = xs
                        .iter()
                        .map(|x| ts.get(*x).unwrap())
                        .collect::<SmallVec<[_; 8]>>();
                    let n = ts.get(*n).unwrap();
                    match op {
                        RankedMax => TupperIntervalSet::ranked_max(&xs, n, self.site),
                        RankedMin => TupperIntervalSet::ranked_min(&xs, n, self.site),
                    }
                };
                self.put(ts, y);
            }
            Root(xs, k) => {
                let y = {
                    let xs = xs
                        .iter()
                        .map(|x| ts.get(*x).unwrap())
                        .collect::<SmallVec<[_; 8]>>();
                    TupperIntervalSet::root(&xs, ts.get(*k).unwrap(), self.site)
                };
                self.put(ts, y);
            }
            Var(_, _) => panic!("variables cannot be evaluated"),
        }
    }
}

#[derive(Clone, Debug)]
pub enum StaticFormKind {
    Constant(bool),
    Atomic(RelOp, StoreIndex),
    Not(FormIndex),
    And(FormIndex, FormIndex),
    Or(FormIndex, FormIndex),
}

/// A formula in a cache-efficient representation.
#[derive(Clone, Debug)]
pub struct StaticForm {
    pub kind: StaticFormKind,
}

impl StaticForm {
    /// Evaluates the formula.
    ///
    /// Panics if the formula is *not* of the kind [`StaticFormKind::Atomic`].
    pub fn eval(&self, ts: &OptionalValueStore<TupperIntervalSet>) -> DecSignSet {
        use {RelOp::*, StaticFormKind::*};
        match &self.kind {
            Atomic(EqZero, x) => ts.get(*x).unwrap().eq_zero(),
            Atomic(LeZero, x) => ts.get(*x).unwrap().le_zero(),
            Atomic(LtZero, x) => ts.get(*x).unwrap().lt_zero(),
            Constant(_) | Not(_) | And(_, _) | Or(_, _) => {
                panic!("constant or non-atomic formulas cannot be evaluated")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn struct_size() {
        assert_eq!(size_of::<StaticTermKind>(), 32);
        assert_eq!(size_of::<StaticTerm>(), 40);
        assert_eq!(size_of::<StaticFormKind>(), 12);
        assert_eq!(size_of::<StaticForm>(), 12);
    }
}
