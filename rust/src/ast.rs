use crate::{real::Real, vars::VarSet};
use inari::{const_dec_interval, DecInterval, Decoration};
use rug::Rational;
use std::{
    collections::hash_map::DefaultHasher,
    fmt,
    hash::{Hash, Hasher},
    mem::take,
    ops::{BitOr, Range},
};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ExplicitRelOp {
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum NullaryOp {
    E,
    EulerGamma,
}

/// Where [`UnaryOp::UndefinedFor`] makes its operand x undefined in addition to where x is:
/// for x < 0 if `below_0` is `true` and at x = 0 if `at_0` is `true`.
#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct UndefinedDomain {
    pub below_0: bool,
    pub at_0: bool,
}

impl UndefinedDomain {
    pub const NONE: Self = Self {
        below_0: false,
        at_0: false,
    };
    pub const AT_0: Self = Self {
        below_0: false,
        at_0: true,
    };
    pub const BELOW_0: Self = Self {
        below_0: true,
        at_0: false,
    };
}

impl BitOr for UndefinedDomain {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self {
            below_0: self.below_0 || rhs.below_0,
            at_0: self.at_0 || rhs.at_0,
        }
    }
}

impl fmt::Debug for UndefinedDomain {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let name = match (self.below_0, self.at_0) {
            (false, false) => "None",
            (false, true) => "At0",
            (true, false) => "Below0",
            (true, true) => "AtOrBelow0",
        };
        write!(f, "{}", name)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum UnaryOp {
    Abs,
    Acos,
    Acosh,
    AiryAi,
    AiryAiPrime,
    AiryBi,
    AiryBiPrime,
    Arg,
    Asin,
    Asinh,
    Atan,
    Atanh,
    Boole, // Iverson bracket
    BooleEqZero,
    BooleLeZero,
    BooleLtZero,
    Ceil,
    Chi,
    Ci,
    Conj,
    Cos,
    Cosh,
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
    Im,
    InverseErf,
    InverseErfc,
    Li,
    Ln,
    LnGamma,
    Neg,
    Not,
    Re,
    Recip,
    Shi,
    Si,
    Sign,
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

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum BinaryOp {
    Add,
    And,
    Atan2,
    BesselI,
    BesselJ,
    BesselK,
    BesselY,
    Beta,
    Complex,
    Div,
    EllipticEInc,
    EllipticF,
    EllipticPi,
    Eq,
    ExpIntegralE,
    ExplicitRel(ExplicitRelOp),
    GammaInc,
    GammaIncLower,
    GammaIncLowerRegularized,
    GammaIncRegularized,
    Gcd,
    Ge,
    Gt,
    Hypot,
    ImSinc,
    ImUndefAt0,
    ImZeta,
    Intersect,
    InverseGammaIncLowerRegularized,
    InverseGammaIncRegularized,
    LambertW,
    Lcm,
    Le,
    Log,
    Lt,
    Max,
    Min,
    Mod,
    ModCentered,
    Mul,
    Or,
    PolyGamma,
    PolyLog,
    Pow,
    PowRational,
    RankedMax,
    RankedMin,
    ReLn,
    ReRecip,
    ReSignNonnegative,
    ReSinc,
    ReUndefAt0,
    ReZeta,
    Sub,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TernaryOp {
    BetaInc,
    BetaIncRegularized,
    EllipticPiInc,
    IfThenElse,
    InverseBetaIncRegularized,
    MulAdd,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum NaryOp {
    AndN,
    List,
    MaxN,
    MinN,
    OrN,
    Plus,
    Times,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum ExprKind {
    BoolConstant(bool),
    Constant(Box<Real>),
    Var(String),
    Nullary(NullaryOp),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Ternary(TernaryOp, Box<Expr>, Box<Expr>, Box<Expr>),
    Nary(NaryOp, Vec<Expr>),
    Pown(Box<Expr>, i32),
    Rootn(Box<Expr>, u32),
    Error,
    Uninit,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ValueType {
    Boolean,
    Complex,
    Real,
    RealVector,
    Unknown,
}

impl fmt::Display for ValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ValueType::*;
        match self {
            Boolean => write!(f, "boolean"),
            Complex => write!(f, "complex"),
            Real => write!(f, "real"),
            RealVector => write!(f, "real vector"),
            Unknown => write!(f, "unknown"),
        }
    }
}

/// An AST node for an expression.
#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub constant: bool,
    pub exact: bool,
    pub source_range: Range<usize>,
    pub totally_defined: bool,
    pub ty: ValueType,
    pub vars: VarSet,
    internal_hash: u64,
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Binary`].
#[macro_export]
macro_rules! binary {
    ($op:pat, $x:pat, $y:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Binary($op, deref!($x), deref!($y)),
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::BoolConstant`].
#[macro_export]
macro_rules! bool_constant {
    ($a:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::BoolConstant($a),
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Constant`].
#[macro_export]
macro_rules! constant {
    ($a:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Constant(deref!($a)),
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Error`].
#[macro_export]
macro_rules! error {
    () => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Error,
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Nary`].
#[macro_export]
macro_rules! nary {
    ($op:pat, $xs:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Nary($op, $xs),
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Nullary`].
#[macro_export]
macro_rules! nullary {
    ($op:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Nullary($op),
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Pown`].
#[macro_export]
macro_rules! pown {
    ($x:pat, $n:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Pown(deref!($x), $n),
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Rootn`].
#[macro_export]
macro_rules! rootn {
    ($x:pat, $n:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Rootn(deref!($x), $n),
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Ternary`].
#[macro_export]
macro_rules! ternary {
    ($op:pat, $x:pat, $y:pat, $z:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Ternary($op, deref!($x), deref!($y), deref!($z)),
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Unary`].
#[macro_export]
macro_rules! unary {
    ($op:pat, $x:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Unary($op, deref!($x)),
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Uninit`].
#[macro_export]
macro_rules! uninit {
    () => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Uninit,
            ..
        }
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Var`].
#[macro_export]
macro_rules! var {
    ($name:pat) => {
        $crate::ast::Expr {
            kind: $crate::ast::ExprKind::Var($name),
            ..
        }
    };
}

impl Expr {
    /// Creates a new expression, whose metadata are computed from those of the subexpressions.
    pub fn new(kind: ExprKind) -> Self {
        let mut e = Self {
            kind,
            ..Default::default()
        };
        e.update_metadata();
        e
    }

    /// Creates a new expression of kind [`ExprKind::Binary`].
    pub fn binary(op: BinaryOp, x: Expr, y: Expr) -> Self {
        Self::new(ExprKind::Binary(op, Box::new(x), Box::new(y)))
    }

    /// Creates a new expression of kind [`ExprKind::BoolConstant`].
    pub fn bool_constant(x: bool) -> Self {
        Self::new(ExprKind::BoolConstant(x))
    }

    /// Creates a new expression of kind [`ExprKind::Constant`].
    pub fn constant(x: Real) -> Self {
        Self::new(ExprKind::Constant(Box::new(x)))
    }

    /// Creates the difference `x` − `y`.
    pub fn difference(x: Expr, y: Expr) -> Self {
        Self::sum(vec![x, Self::negative(y)])
    }

    /// Creates a new expression of kind [`ExprKind::Error`].
    pub fn error() -> Self {
        Self::new(ExprKind::Error)
    }

    /// Creates a constant node with value -1.
    pub fn minus_one() -> Self {
        Self::constant(Rational::from(-1).into())
    }

    /// Creates a new expression of kind [`ExprKind::Nary`].
    pub fn nary(op: NaryOp, xs: Vec<Expr>) -> Self {
        Self::new(ExprKind::Nary(op, xs))
    }

    /// Creates the negative of `x`, which is written as −1 `x`.
    pub fn negative(x: Expr) -> Self {
        Self::product(vec![Self::minus_one(), x])
    }

    /// Creates a new expression of kind [`ExprKind::Nullary`].
    pub fn nullary(op: NullaryOp) -> Self {
        Self::new(ExprKind::Nullary(op))
    }

    /// Creates a constant node with value 1.
    pub fn one() -> Self {
        Self::constant(Real::one())
    }

    /// Creates a constant node with value 1/2.
    pub fn one_half() -> Self {
        Self::constant(Rational::from((1, 2)).into())
    }

    /// Creates a constant node with value π.
    pub fn pi() -> Self {
        Self::constant(Real::pi())
    }

    /// Creates a new expression of kind [`ExprKind::Pown`].
    pub fn pown(x: Expr, n: i32) -> Self {
        Self::new(ExprKind::Pown(Box::new(x), n))
    }

    /// Creates the product of `xs`, which is 1 if `xs` is empty and `x` if `xs` is `[x]`.
    pub fn product(mut xs: Vec<Expr>) -> Self {
        match &mut xs[..] {
            [] => Self::one(),
            [x] => take(x),
            _ => Self::nary(NaryOp::Times, xs),
        }
    }

    /// Creates the reciprocal of `x`, which is written as `x`^−1.
    pub fn reciprocal(x: Expr) -> Self {
        Self::binary(BinaryOp::Pow, x, Self::minus_one())
    }

    /// Creates a new expression of kind [`ExprKind::Rootn`].
    pub fn rootn(x: Expr, n: u32) -> Self {
        Self::new(ExprKind::Rootn(Box::new(x), n))
    }

    /// Creates the sum of `xs`, which is 0 if `xs` is empty and `x` if `xs` is `[x]`.
    pub fn sum(mut xs: Vec<Expr>) -> Self {
        match &mut xs[..] {
            [] => Self::zero(),
            [x] => take(x),
            _ => Self::nary(NaryOp::Plus, xs),
        }
    }

    /// Creates a constant node with value 2π.
    pub fn tau() -> Self {
        Self::constant(Real::tau())
    }

    /// Creates a new expression of kind [`ExprKind::Ternary`].
    pub fn ternary(op: TernaryOp, x: Expr, y: Expr, z: Expr) -> Self {
        Self::new(ExprKind::Ternary(op, Box::new(x), Box::new(y), Box::new(z)))
    }

    /// Creates a constant node with value 2.
    pub fn two() -> Self {
        Self::constant(Rational::from(2).into())
    }

    /// Creates a new expression of kind [`ExprKind::Unary`].
    pub fn unary(op: UnaryOp, x: Expr) -> Self {
        Self::new(ExprKind::Unary(op, Box::new(x)))
    }

    /// Creates a constant node with an undefined value.
    pub fn undefined() -> Self {
        Self::constant(Real::undefined())
    }

    /// Creates a new expression of kind [`ExprKind::Var`].
    pub fn var(name: &str) -> Self {
        Self::new(ExprKind::Var(name.into()))
    }

    /// Creates a constant node with value 0.
    pub fn zero() -> Self {
        Self::constant(Real::zero())
    }

    /// Returns an iterator over the children of the expression.
    pub fn children(&self) -> impl Iterator<Item = &Expr> + '_ {
        (0..).map_while(|i| self.child(i))
    }

    /// Formats the AST in a fashion similar to an S-expression.
    ///
    /// A real constant is formatted either as a decimal number
    /// or as a set of hexadecimal interval literals, so it is not necessarily human-readable.
    ///
    /// The representation can change across versions;
    /// thus, you _must not_ use the output for serialization, etc.
    pub fn dump_full(&self) -> impl fmt::Display + '_ {
        self.dump(DumpKind::Full)
    }

    /// Formats the AST in a fashion similar to an S-expression.
    ///
    /// When a real constant is convertible to a [`f64`] number with [`TupperIntervalSet::to_f64`],
    /// it is formatted as a decimal number; otherwise, as an `@`.
    ///
    /// [`TupperIntervalSet::to_f64`]: crate::interval_set::TupperIntervalSet::to_f64
    pub fn dump_short(&self) -> impl fmt::Display + '_ {
        self.dump(DumpKind::Short)
    }

    /// Evaluates `self` if it is a real-valued constant expression.
    ///
    /// Returns [`None`] if the expression is not both real-valued and constant,
    /// or constant evaluation is not implemented for the operation.
    pub fn eval(&self) -> Option<Real> {
        // TODO: Evaluate each node from the values of its children rather than recursively;
        // deeply nested symbolic constants, such as sin(sin(…sin(e)…)), overflow the stack.
        use {BinaryOp::*, NaryOp::*, NullaryOp::*, TernaryOp::*, UnaryOp::*};
        match self {
            bool_constant!(_) => None,
            constant!(x) => Some(x.clone()),
            var!(_) => None,
            nullary!(E) => Some(DecInterval::E.into()),
            nullary!(EulerGamma) => {
                Some(const_dec_interval!(0.5772156649015328, 0.5772156649015329).into())
            }
            unary!(Abs, x) => Some(x.eval()?.abs()),
            unary!(Acos, x) => Some(x.eval()?.acos()),
            unary!(Acosh, x) => Some(x.eval()?.acosh()),
            unary!(AiryAi, x) => Some(x.eval()?.airy_ai()),
            unary!(AiryAiPrime, x) => Some(x.eval()?.airy_ai_prime()),
            unary!(AiryBi, x) => Some(x.eval()?.airy_bi()),
            unary!(AiryBiPrime, x) => Some(x.eval()?.airy_bi_prime()),
            unary!(Asin, x) => Some(x.eval()?.asin()),
            unary!(Asinh, x) => Some(x.eval()?.asinh()),
            unary!(Atan, x) => Some(x.eval()?.atan()),
            unary!(Atanh, x) => Some(x.eval()?.atanh()),
            unary!(BooleEqZero, x) => Some(x.eval()?.boole_eq_zero()),
            unary!(BooleLeZero, x) => Some(x.eval()?.boole_le_zero()),
            unary!(BooleLtZero, x) => Some(x.eval()?.boole_lt_zero()),
            unary!(Ceil, x) => Some(x.eval()?.ceil()),
            unary!(Chi, x) => Some(x.eval()?.chi()),
            unary!(Ci, x) => Some(x.eval()?.ci()),
            unary!(Cos, x) => Some(x.eval()?.cos()),
            unary!(Cosh, x) => Some(x.eval()?.cosh()),
            unary!(Digamma, x) => Some(x.eval()?.digamma()),
            unary!(Ei, x) => Some(x.eval()?.ei()),
            unary!(EllipticE, x) => Some(x.eval()?.elliptic_e()),
            unary!(EllipticK, x) => Some(x.eval()?.elliptic_k()),
            unary!(Erf, x) => Some(x.eval()?.erf()),
            unary!(Erfc, x) => Some(x.eval()?.erfc()),
            unary!(Erfi, x) => Some(x.eval()?.erfi()),
            unary!(Exp, x) => Some(x.eval()?.exp()),
            unary!(Floor, x) => Some(x.eval()?.floor()),
            unary!(FresnelC, x) => Some(x.eval()?.fresnel_c()),
            unary!(FresnelS, x) => Some(x.eval()?.fresnel_s()),
            unary!(Gamma, x) => Some(x.eval()?.gamma()),
            unary!(InverseErf, x) => Some(x.eval()?.inverse_erf()),
            unary!(InverseErfc, x) => Some(x.eval()?.inverse_erfc()),
            unary!(Li, x) => Some(x.eval()?.li()),
            unary!(Ln, x) => Some(x.eval()?.ln()),
            unary!(LnGamma, x) => Some(x.eval()?.ln_gamma()),
            unary!(Shi, x) => Some(x.eval()?.shi()),
            unary!(Si, x) => Some(x.eval()?.si()),
            unary!(Sin, x) => Some(x.eval()?.sin()),
            unary!(Sinc, x) => Some(x.eval()?.sinc()),
            unary!(Sinh, x) => Some(x.eval()?.sinh()),
            unary!(Tan, x) => Some(x.eval()?.tan()),
            unary!(Tanh, x) => Some(x.eval()?.tanh()),
            unary!(UndefinedFor(u), x) => Some(x.eval()?.undefined_for(*u)),
            unary!(Zeta, x) => Some(x.eval()?.zeta()),
            unary!(
                Arg | Boole | Conj | Im | Neg | Not | Re | Recip | Sign | Sqr | Sqrt,
                _
            ) => None,
            binary!(Add, x, y) => Some(x.eval()? + y.eval()?),
            binary!(Atan2, y, x) => Some(y.eval()?.atan2(x.eval()?)),
            binary!(BesselI, n, x) => Some(n.eval()?.bessel_i(x.eval()?)),
            binary!(BesselJ, n, x) => Some(n.eval()?.bessel_j(x.eval()?)),
            binary!(BesselK, n, x) => Some(n.eval()?.bessel_k(x.eval()?)),
            binary!(BesselY, n, x) => Some(n.eval()?.bessel_y(x.eval()?)),
            binary!(Beta, a, b) => Some(a.eval()?.beta(b.eval()?)),
            binary!(EllipticEInc, phi, m) => Some(phi.eval()?.elliptic_e_inc(m.eval()?)),
            binary!(EllipticF, phi, m) => Some(phi.eval()?.elliptic_f(m.eval()?)),
            binary!(EllipticPi, n, m) => Some(n.eval()?.elliptic_pi(m.eval()?)),
            binary!(ExpIntegralE, n, x) => Some(n.eval()?.exp_integral_e(x.eval()?)),
            binary!(GammaInc, a, x) => Some(a.eval()?.gamma_inc(x.eval()?)),
            binary!(GammaIncLower, a, x) => Some(a.eval()?.gamma_inc_lower(x.eval()?)),
            binary!(GammaIncLowerRegularized, a, x) => {
                Some(a.eval()?.gamma_inc_lower_regularized(x.eval()?))
            }
            binary!(GammaIncRegularized, a, x) => Some(a.eval()?.gamma_inc_regularized(x.eval()?)),
            binary!(Gcd, x, y) => Some(x.eval()?.gcd(y.eval()?)),
            binary!(Hypot, x, y) => Some(x.eval()?.hypot(y.eval()?)),
            binary!(ImSinc, re_x, im_x) => Some(re_x.eval()?.im_sinc(im_x.eval()?)),
            binary!(ImUndefAt0, re_x, im_x) => Some(re_x.eval()?.im_undef_at_0(im_x.eval()?)),
            binary!(ImZeta, re_x, im_x) => Some(re_x.eval()?.im_zeta(im_x.eval()?)),
            binary!(Intersect, x, y) => Some(x.eval()?.intersect(y.eval()?)),
            binary!(InverseGammaIncLowerRegularized, a, y) => {
                Some(a.eval()?.inverse_gamma_inc_lower_regularized(y.eval()?))
            }
            binary!(InverseGammaIncRegularized, a, y) => {
                Some(a.eval()?.inverse_gamma_inc_regularized(y.eval()?))
            }
            binary!(LambertW, k, x) => Some(k.eval()?.lambert_w(x.eval()?)),
            binary!(Lcm, x, y) => Some(x.eval()?.lcm(y.eval()?)),
            // Beware the order of arguments.
            binary!(Log, b, x) => Some(x.eval()?.log(b.eval()?)),
            binary!(Max, x, y) => Some(x.eval()?.max(y.eval()?)),
            binary!(Min, x, y) => Some(x.eval()?.min(y.eval()?)),
            binary!(Mod, x, y) => Some(x.eval()?.modulo(y.eval()?)),
            binary!(ModCentered, x, y) => Some(x.eval()?.modulo_centered(y.eval()?)),
            binary!(Mul, x, y) => Some(x.eval()? * y.eval()?),
            binary!(PolyGamma, n, x) => Some(n.eval()?.polygamma(x.eval()?)),
            binary!(PolyLog, n, x) => Some(n.eval()?.polylog(x.eval()?)),
            binary!(Pow | PowRational, nullary!(E), x) => Some(x.eval()?.exp()),
            binary!(Pow, x, y) => Some(x.eval()?.pow(y.eval()?)),
            binary!(PowRational, x, y) => Some(x.eval()?.pow_rational(y.eval()?)),
            binary!(RankedMax, nary!(List, xs), n) => {
                let xs = xs.iter().map(|x| x.eval()).collect::<Option<Vec<_>>>()?;
                Some(Real::ranked_max(xs, n.eval()?))
            }
            binary!(RankedMin, nary!(List, xs), n) => {
                let xs = xs.iter().map(|x| x.eval()).collect::<Option<Vec<_>>>()?;
                Some(Real::ranked_min(xs, n.eval()?))
            }
            binary!(ReLn, x, y) => Some(x.eval()?.re_ln(y.eval()?)),
            binary!(ReRecip, x, y) => Some(x.eval()?.re_recip(y.eval()?)),
            binary!(ReSignNonnegative, x, y) => Some(x.eval()?.re_sign_nonnegative(y.eval()?)),
            binary!(ReSinc, re_x, im_x) => Some(re_x.eval()?.re_sinc(im_x.eval()?)),
            binary!(ReUndefAt0, re_x, im_x) => Some(re_x.eval()?.re_undef_at_0(im_x.eval()?)),
            binary!(ReZeta, re_x, im_x) => Some(re_x.eval()?.re_zeta(im_x.eval()?)),
            binary!(
                And | Complex
                    | Div
                    | Eq
                    | ExplicitRel(_)
                    | Ge
                    | Gt
                    | Le
                    | Lt
                    | Or
                    | RankedMax
                    | RankedMin
                    | Sub,
                _,
                _
            ) => None,
            ternary!(BetaInc, x, a, b) => Some(x.eval()?.beta_inc(a.eval()?, b.eval()?)),
            ternary!(BetaIncRegularized, x, a, b) => {
                Some(x.eval()?.beta_inc_regularized(a.eval()?, b.eval()?))
            }
            ternary!(EllipticPiInc, n, phi, m) => {
                Some(n.eval()?.elliptic_pi_inc(phi.eval()?, m.eval()?))
            }
            ternary!(IfThenElse, cond, t, f) => {
                Some(cond.eval()?.if_then_else(t.eval()?, f.eval()?))
            }
            ternary!(InverseBetaIncRegularized, y, a, b) => {
                Some(y.eval()?.inverse_beta_inc_regularized(a.eval()?, b.eval()?))
            }
            ternary!(MulAdd, _, _, _) => None,
            nary!(op @ (MaxN | MinN | Plus | Times), xs) => {
                let f = match op {
                    MaxN => Real::max,
                    MinN => Real::min,
                    Plus => Real::add,
                    Times => Real::mul,
                    _ => unreachable!(),
                };
                xs.iter()
                    .map(Expr::eval)
                    .collect::<Option<Vec<_>>>()?
                    .into_iter()
                    .reduce(f)
            }
            nary!(AndN | List | OrN, _) => None,
            pown!(_, _) => None,
            rootn!(_, _) => None,
            error!() => None,
            uninit!() => panic!(),
        }
    }

    /// Returns `true` if `self` is constant and its value is certainly defined and nonzero.
    pub fn is_certainly_nonzero(&self) -> bool {
        self.constant
            && self.eval().is_some_and(|a| {
                let a = a.interval();
                a.decoration() >= Decoration::Def && a.iter().all(|a| !a.x.contains(0.0))
            })
    }

    /// Returns `true` if `self` is constant and its value is certainly defined and zero.
    ///
    /// The value is tested, since an expression can be zero without being simplified to 0,
    /// such as 0 ln(2), because `simplify` drops x from 0 x only if x is totally defined.
    pub fn is_certainly_zero(&self) -> bool {
        self.constant && self.eval().is_some_and(|a| a.to_f64() == Some(0.0))
    }

    /// Returns the number of nodes in `self`.
    pub fn node_count(&self) -> usize {
        1 + match self {
            unary!(_, x) | pown!(x, _) | rootn!(x, _) => x.node_count(),
            binary!(_, x, y) => x.node_count() + y.node_count(),
            ternary!(_, x, y, z) => x.node_count() + y.node_count() + z.node_count(),
            nary!(_, xs) => xs.iter().map(Expr::node_count).sum(),
            bool_constant!(_) | constant!(_) | var!(_) | nullary!(_) | error!() => 0,
            uninit!() => panic!(),
        }
    }

    /// Returns an iterator over the subexpressions of the expression, including itself,
    /// in post-order, i.e., each one after its own subexpressions.
    pub fn subexprs(&self) -> impl Iterator<Item = &Expr> + '_ {
        PostOrder {
            stack: vec![(self, 0)],
        }
    }

    /// Updates the fields [`Expr::constant`](field@Expr::constant), [`Expr::exact`],
    /// [`Expr::totally_defined`], [`Expr::ty`], [`Expr::vars`], and [`Expr::internal_hash`]
    /// of the expression.
    ///
    /// Precondition: the metadata of the subexpressions are up to date.
    pub fn update_metadata(&mut self) {
        debug_assert!(self.children().all(Expr::metadata_is_valid));
        self.constant = self.is_constant();
        self.exact = self.is_exact();
        self.ty = self.value_type();
        self.totally_defined = self.is_totally_defined(); // Requires `self.ty`.
        self.vars = self.variables();
        self.internal_hash = self.kind_hash();
    }

    pub fn with_source_range(mut self, range: Range<usize>) -> Self {
        self.source_range = range;
        self
    }

    /// Returns the `i`-th child of the expression, if any.
    fn child(&self, i: usize) -> Option<&Expr> {
        match self {
            unary!(_, x) | pown!(x, _) | rootn!(x, _) => [x].get(i).copied(),
            binary!(_, x, y) => [x, y].get(i).copied(),
            ternary!(_, x, y, z) => [x, y, z].get(i).copied(),
            nary!(_, xs) => xs.get(i),
            bool_constant!(_) | constant!(_) | var!(_) | nullary!(_) | error!() => None,
            uninit!() => panic!(),
        }
    }

    fn dump(&self, kind: DumpKind) -> impl fmt::Display + '_ {
        Dump { e: self, kind }
    }

    /// Returns `true` if the expression contains no [`ExprKind::Var`].
    ///
    /// Precondition: [`Expr::constant`](field@Expr::constant) is correctly assigned
    /// for all sub-expressions.
    fn is_constant(&self) -> bool {
        match self {
            var!(_) => false,
            _ => self.children().all(|x| x.constant),
        }
    }

    /// Returns `true` if all the constants in the expression are exact; see [`Real::is_exact`].
    ///
    /// Precondition: [`Expr::exact`] is correctly assigned for all sub-expressions.
    fn is_exact(&self) -> bool {
        match self {
            constant!(a) => a.is_exact(),
            _ => self.children().all(|x| x.exact),
        }
    }

    fn kind_hash(&self) -> u64 {
        // Use `DefaultHasher::new` so that the value of `internal_hash` will be deterministic.
        let mut hasher = DefaultHasher::new();
        self.kind.hash(&mut hasher);
        hasher.finish()
    }

    /// Returns `true` if the metadata of the expression are up to date,
    /// assuming that those of the subexpressions are.
    fn metadata_is_valid(&self) -> bool {
        // `totally_defined` requires `self.ty`.
        self.constant == self.is_constant()
            && self.exact == self.is_exact()
            && self.ty == self.value_type()
            && self.totally_defined == self.is_totally_defined()
            && self.vars == self.variables()
            && self.internal_hash == self.kind_hash()
    }

    /// Returns `true` if the expression is real-valued and is defined on the entire domain.
    ///
    /// Preconditions:
    ///
    /// - [`Expr::totally_defined`] is correctly assigned for all sub-expressions.
    /// - [`Expr::ty`] is correctly assigned for `self`.
    fn is_totally_defined(&self) -> bool {
        use {BinaryOp::*, NaryOp::*, NullaryOp::*, TernaryOp::*, UnaryOp::*};

        // NOTE: Mathematica's `FunctionDomain` would be useful when the same definition is used.
        match self {
            constant!(a) if a.interval().decoration() >= Decoration::Def => true,
            var!(_) => self.totally_defined,
            nullary!(E | EulerGamma) => true,
            unary!(
                Abs | AiryAi
                    | AiryAiPrime
                    | AiryBi
                    | AiryBiPrime
                    | Asinh
                    | Atan
                    | Ceil
                    | Conj
                    | Cos
                    | Cosh
                    | Erf
                    | Erfc
                    | Erfi
                    | Exp
                    | Floor
                    | FresnelC
                    | FresnelS
                    | Im
                    | Neg
                    | Re
                    | Shi
                    | Si
                    | Sign
                    | Sin
                    | Sinc
                    | Sinh
                    | Sqr
                    | Tanh,
                x
            ) => x.totally_defined,
            binary!(
                Add | Hypot
                    | ImSinc
                    | Intersect
                    | Max
                    | Min
                    | Mul
                    | ReSignNonnegative
                    | ReSinc
                    | Sub,
                x,
                y
            ) => x.totally_defined && y.totally_defined,
            // x^y is defined wherever y is if x > 0.
            binary!(Pow | PowRational, constant!(a), y)
                if a.interval().decoration() >= Decoration::Def
                    && a.interval().iter().all(|a| a.x.inf() > 0.0) =>
            {
                y.totally_defined
            }
            binary!(Pow | PowRational, nullary!(E | EulerGamma), y) => y.totally_defined,
            binary!(Pow, x, constant!(y)) => {
                x.totally_defined && matches!(y.rational(), Some(q) if *q > 0 && q.is_integer())
            }
            binary!(PowRational, x, constant!(y)) => {
                x.totally_defined && matches!(y.rational(), Some(q) if *q > 0 && q.denom().is_odd())
            }
            ternary!(IfThenElse, _, t, f) => t.totally_defined && f.totally_defined,
            ternary!(MulAdd, x, y, z) => {
                x.totally_defined && y.totally_defined && z.totally_defined
            }
            nary!(MaxN | MinN | Plus | Times, xs) => xs.iter().all(|x| x.totally_defined),
            pown!(x, n) => x.totally_defined && *n > 0,
            rootn!(x, n) => x.totally_defined && n % 2 == 1,
            uninit!() => panic!(),
            _ => false,
        }
    }

    /// Returns the value type of the expression.
    ///
    /// Precondition: [`Expr::ty`] is correctly assigned for `self`.
    fn value_type(&self) -> ValueType {
        use {
            BinaryOp::{Complex, *},
            NaryOp::*,
            TernaryOp::*,
            UnaryOp::*,
            ValueType::{Complex as ComplexT, *},
        };

        fn boolean(e: &Expr) -> bool {
            e.ty == Boolean
        }

        fn complex(e: &Expr) -> bool {
            e.ty == ComplexT
        }

        fn real(e: &Expr) -> bool {
            e.ty == Real
        }

        fn real_or_complex(e: &Expr) -> bool {
            real(e) || complex(e)
        }

        fn real_vector(e: &Expr) -> bool {
            e.ty == RealVector
        }

        match self {
            // Boolean
            bool_constant!(_) => Boolean,
            unary!(Not, x) if boolean(x) => Boolean,
            binary!(And | Or, x, y) if boolean(x) && boolean(y) => Boolean,
            binary!(Eq, x, y) if real_or_complex(x) && real_or_complex(y) => Boolean,
            binary!(ExplicitRel(_) | Ge | Gt | Le | Lt, x, y) if real(x) && real(y) => Boolean,
            nary!(AndN | OrN, xs) if xs.iter().all(boolean) => Boolean,
            // Complex
            unary!(
                Acos | Acosh
                    | Asin
                    | Asinh
                    | Atan
                    | Atanh
                    | Conj
                    | Cos
                    | Cosh
                    | Exp
                    | Ln
                    | Neg
                    | Sign
                    | Sin
                    | Sinc
                    | Sinh
                    | Sqrt
                    | Tan
                    | Tanh
                    | UndefinedFor(UndefinedDomain { below_0: false, .. })
                    | Zeta,
                x
            ) if complex(x) => ComplexT,
            binary!(Complex, x, y) if real(x) && real(y) => ComplexT,
            binary!(Add | Div | Intersect | Log | Mul | Pow | Sub, x, y)
                if real_or_complex(x) && real_or_complex(y) && (complex(x) || complex(y)) =>
            {
                ComplexT
            }
            ternary!(IfThenElse, cond, t, f)
                if real(cond)
                    && real_or_complex(t)
                    && real_or_complex(f)
                    && (complex(t) || complex(f)) =>
            {
                ComplexT
            }
            nary!(Plus | Times, xs) if xs.iter().all(real_or_complex) && xs.iter().any(complex) => {
                ComplexT
            }
            // Real
            constant!(_) | nullary!(_) => Real,
            unary!(Boole, x) if boolean(x) => Real,
            unary!(Abs | Arg | Im | Re, x) if complex(x) => Real,
            unary!(
                Abs | Acos
                    | Acosh
                    | AiryAi
                    | AiryAiPrime
                    | AiryBi
                    | AiryBiPrime
                    | Arg
                    | Asin
                    | Asinh
                    | Atan
                    | Atanh
                    | BooleEqZero
                    | BooleLeZero
                    | BooleLtZero
                    | Ceil
                    | Chi
                    | Ci
                    | Conj
                    | Cos
                    | Cosh
                    | Digamma
                    | Ei
                    | EllipticE
                    | EllipticK
                    | Erf
                    | Erfc
                    | Erfi
                    | Exp
                    | Floor
                    | FresnelC
                    | FresnelS
                    | Gamma
                    | Im
                    | InverseErf
                    | InverseErfc
                    | Li
                    | Ln
                    | LnGamma
                    | Neg
                    | Re
                    | Recip
                    | Shi
                    | Si
                    | Sign
                    | Sin
                    | Sinc
                    | Sinh
                    | Sqr
                    | Sqrt
                    | Tan
                    | Tanh
                    | UndefinedFor(_)
                    | Zeta,
                x
            ) if real(x) => Real,
            binary!(
                Add | Atan2
                    | BesselI
                    | BesselJ
                    | BesselK
                    | BesselY
                    | Beta
                    | Div
                    | EllipticEInc
                    | EllipticF
                    | EllipticPi
                    | ExpIntegralE
                    | GammaInc
                    | GammaIncLower
                    | GammaIncLowerRegularized
                    | GammaIncRegularized
                    | Gcd
                    | Hypot
                    | ImSinc
                    | ImUndefAt0
                    | ImZeta
                    | Intersect
                    | InverseGammaIncLowerRegularized
                    | InverseGammaIncRegularized
                    | LambertW
                    | Lcm
                    | Log
                    | Max
                    | Min
                    | Mod
                    | ModCentered
                    | Mul
                    | PolyGamma
                    | PolyLog
                    | Pow
                    | PowRational
                    | ReLn
                    | ReRecip
                    | ReSignNonnegative
                    | ReSinc
                    | ReUndefAt0
                    | ReZeta
                    | Sub,
                x,
                y
            ) if real(x) && real(y) => Real,
            binary!(RankedMax | RankedMin, x, y) if real_vector(x) && real(y) => Real,
            ternary!(
                BetaInc | BetaIncRegularized | EllipticPiInc | InverseBetaIncRegularized | MulAdd,
                x,
                y,
                z
            ) if real(x) && real(y) && real(z) => Real,
            ternary!(IfThenElse, cond, t, f) if real(cond) && real(t) && real(f) => Real,
            nary!(MaxN | MinN | Plus | Times, xs) if xs.iter().all(real) => Real,
            pown!(x, _) | rootn!(x, _) if real(x) => Real,
            // RealVector
            nary!(List, xs) if xs.iter().all(real) => RealVector,
            // Others
            var!(_) => self.ty,
            uninit!() => panic!(),
            _ => Unknown,
        }
    }

    /// Returns the set of free variables in the expression.
    ///
    /// Precondition: [`Expr::vars`] is correctly assigned for `self`.
    fn variables(&self) -> VarSet {
        match self {
            bool_constant!(_) | constant!(_) => VarSet::EMPTY,
            var!(_) => self.vars,
            nullary!(_) => VarSet::EMPTY,
            unary!(_, x) | pown!(x, _) | rootn!(x, _) => x.vars,
            binary!(_, x, y) => x.vars | y.vars,
            ternary!(_, x, y, z) => x.vars | y.vars | z.vars,
            nary!(_, xs) => xs.iter().fold(VarSet::EMPTY, |vs, x| vs | x.vars),
            error!() => VarSet::EMPTY,
            uninit!() => panic!(),
        }
    }
}

impl Default for Expr {
    fn default() -> Self {
        Self {
            kind: ExprKind::Uninit,
            constant: false,
            exact: false,
            source_range: 0..0,
            totally_defined: false,
            ty: ValueType::Unknown,
            vars: VarSet::EMPTY,
            internal_hash: 0,
        }
    }
}

impl PartialEq for Expr {
    fn eq(&self, rhs: &Self) -> bool {
        self.kind == rhs.kind
    }
}

impl Eq for Expr {}

impl Hash for Expr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.internal_hash.hash(state);
    }
}

#[derive(Clone, Copy, Debug)]
enum DumpKind {
    Short,
    Full,
}

struct Dump<'a> {
    e: &'a Expr,
    kind: DumpKind,
}

impl<'a> fmt::Display for Dump<'a> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let k = self.kind;
        match self.e {
            bool_constant!(false) => {
                write!(f, "False")
            }
            bool_constant!(true) => {
                write!(f, "True")
            }
            constant!(a) => {
                if let Some(a) = a.to_f64() {
                    write!(f, "{}", a)
                } else {
                    match self.kind {
                        DumpKind::Short => write!(f, "@"),
                        DumpKind::Full => {
                            write!(f, "@{{")?;
                            for x in a.interval() {
                                write!(f, "{:x},", x.dec_interval())?
                            }
                            write!(f, "}}")
                        }
                    }
                }
            }
            var!(name) => write!(f, "{}", name),
            nullary!(op) => write!(f, "{:?}", op),
            unary!(op, x) => write!(f, "({:?} {})", op, x.dump(k)),
            binary!(op, x, y) => write!(f, "({:?} {} {})", op, x.dump(k), y.dump(k)),
            ternary!(op, x, y, z) => {
                write!(f, "({:?} {} {} {})", op, x.dump(k), y.dump(k), z.dump(k))
            }
            nary!(op, xs) => {
                write!(
                    f,
                    "({:?} {})",
                    op,
                    xs.iter()
                        .map(|x| format!("{}", x.dump(k)))
                        .collect::<Vec<_>>()
                        .join(" ")
                )
            }
            pown!(x, n) => write!(f, "(Pown {} {})", x.dump(k), n),
            rootn!(x, n) => write!(f, "(Rootn {} {})", x.dump(k), n),
            error!() => write!(f, "Error"),
            uninit!() => panic!(),
        }
    }
}

/// An iterator over the subexpressions of an expression in post-order; see [`Expr::subexprs`].
struct PostOrder<'a> {
    /// The expressions on the path from the root, each with the index of the child to visit next.
    stack: Vec<(&'a Expr, usize)>,
}

impl<'a> Iterator for PostOrder<'a> {
    type Item = &'a Expr;

    fn next(&mut self) -> Option<&'a Expr> {
        loop {
            let (e, i) = self.stack.last_mut()?;
            let e = *e;
            match e.child(*i) {
                Some(x) => {
                    *i += 1;
                    self.stack.push((x, 0));
                }
                None => return self.stack.pop().map(|(e, _)| e),
            }
        }
    }
}
