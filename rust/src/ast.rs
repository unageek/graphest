use crate::{real::Real, vars::VarSet};
use inari::{const_dec_interval, DecInterval, Decoration};
use rug::Rational;
use std::{
    cell::{OnceCell, RefCell},
    collections::{hash_map::DefaultHasher, HashMap, HashSet},
    fmt,
    hash::{Hash, Hasher},
    mem::take,
    ops::{Add, BitOr, Deref, DerefMut, DerefPure, Div, Mul, Neg, Range, Sub},
    rc::{Rc, Weak},
};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ExplicitRelOp {
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
}

/// A letter in the name pq of a Jacobi elliptic function, where pq = pn/qn and nn = 1
/// (DLMF 22.2.10).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum JacobiLetter {
    C,
    D,
    N,
    S,
}

impl JacobiLetter {
    /// Returns `self` with the letters `a` and `b` exchanged.
    pub fn exchange(self, a: Self, b: Self) -> Self {
        if self == a {
            b
        } else if self == b {
            a
        } else {
            self
        }
    }
}

/// A complex function of two real variables, counting a complex variable as two.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum BinaryComplexOp {
    Acosh,
    Acoth,
    Acsch,
    Asech,
    Asinh,
    Atanh,
    Chi,
    Ci,
    Ei,
    EllipticE,
    EllipticK,
    Erf,
    Erfc,
    FresnelC,
    FresnelS,
    Gamma,
    Li,
    LnGamma,
    /// 1/Γ(z), which is undefined where Γ(z) is.
    RecipGamma,
    Shi,
    Sinc,
    Sqrt,
    /// The identity function except that it is undefined at 0.
    UndefinedAt0,
    Zeta,
}

/// A complex function of three real variables, counting a complex variable as two.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TernaryComplexOp {
    /// coth(x + i y), as a function of (sinh(x), cos(y), sin(y)).
    Coth,
    /// csch(x + i y), as a function of (sinh(x), cos(y), sin(y)).
    Csch,
    /// Wₖ(x + i y), as a function of (k, x, y).
    LambertW,
    /// ψ⁽ⁿ⁾(x + i y), as a function of (n, x, y).
    PolyGamma,
    /// sech(x + i y), as a function of (sinh(x), cos(y), sin(y)).
    Sech,
    /// tanh(x + i y), as a function of (sinh(x), cos(y), sin(y)).
    Tanh,
}

/// A complex function of four real variables, counting a complex variable as two.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum QuaternaryComplexOp {
    Beta,
    EllipticEInc,
    EllipticFInc,
    EllipticPi,
    Jacobi(JacobiLetter, JacobiLetter),
}

/// A complex function of six real variables, counting a complex variable as two.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SenaryComplexOp {
    EllipticPiInc,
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
pub enum NullaryOp {
    E,
    EulerGamma,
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
    Cot,
    Coth,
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
    Abs2(BinaryComplexOp),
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
    EllipticFInc,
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
    Re2(BinaryComplexOp),
    ReRecip,
    ReSignNonnegative,
    Root,
    Sub,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TernaryOp {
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

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum QuaternaryOp {
    Abs4(QuaternaryComplexOp),
    Im4(QuaternaryComplexOp),
    Re4(QuaternaryComplexOp),
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum NaryOp {
    Abs6(SenaryComplexOp),
    AndN,
    Im6(SenaryComplexOp),
    List,
    MaxN,
    MinN,
    OrN,
    Plus,
    Re6(SenaryComplexOp),
    Times,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum ExprKind {
    BoolConstant(bool),
    Constant(Box<Real>),
    Var(String),
    Nullary(NullaryOp),
    Unary(UnaryOp, Expr),
    Binary(BinaryOp, Expr, Expr),
    Ternary(TernaryOp, Expr, Expr, Expr),
    Quaternary(QuaternaryOp, Expr, Expr, Expr, Expr),
    Nary(NaryOp, Vec<Expr>),
    Pown(Expr, i32),
    Rootn(Expr, u32),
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

/// An expression, which is a reference to a shared [`ExprNode`].
///
/// Cloning an expression only copies the reference, and modifying an expression
/// copies the node first if it is shared, so expressions behave as values.
///
/// The nodes are interned, so that structurally equal expressions are mostly the same node;
/// see [`Expr::intern`].
#[derive(Clone)]
pub struct Expr(Rc<ExprNode>);

/// An AST node for an expression; see [`Expr`].
#[derive(Clone, Debug)]
pub struct ExprNode {
    pub kind: ExprKind,
    pub constant: bool,
    /// Whether all the constants in the expression are exact; see [`Real::is_exact`].
    pub exact: bool,
    pub source_range: Range<usize>,
    pub totally_defined: bool,
    pub ty: ValueType,
    pub vars: VarSet,
    internal_hash: u64,
    /// The value if it has been evaluated; see [`Expr::eval`].
    value: OnceCell<Option<Box<Real>>>,
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Binary`].
#[macro_export]
macro_rules! binary {
    ($op:pat, $x:pat, $y:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Binary($op, $x, $y),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::BoolConstant`].
#[macro_export]
macro_rules! bool_constant {
    ($a:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::BoolConstant($a),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Constant`].
#[macro_export]
macro_rules! constant {
    ($a:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Constant(deref!($a)),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Error`].
#[macro_export]
macro_rules! error {
    () => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Error,
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Nary`].
#[macro_export]
macro_rules! nary {
    ($op:pat, $xs:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Nary($op, $xs),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Nullary`].
#[macro_export]
macro_rules! nullary {
    ($op:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Nullary($op),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Pown`].
#[macro_export]
macro_rules! pown {
    ($x:pat, $n:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Pown($x, $n),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Quaternary`].
#[macro_export]
macro_rules! quaternary {
    ($op:pat, $x:pat, $y:pat, $z:pat, $w:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Quaternary($op, $x, $y, $z, $w),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Rootn`].
#[macro_export]
macro_rules! rootn {
    ($x:pat, $n:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Rootn($x, $n),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Ternary`].
#[macro_export]
macro_rules! ternary {
    ($op:pat, $x:pat, $y:pat, $z:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Ternary($op, $x, $y, $z),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Unary`].
#[macro_export]
macro_rules! unary {
    ($op:pat, $x:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Unary($op, $x),
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Uninit`].
#[macro_export]
macro_rules! uninit {
    () => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Uninit,
            ..
        })
    };
}

/// Makes a pattern that matches an [`Expr`] of kind [`ExprKind::Var`].
#[macro_export]
macro_rules! var {
    ($name:pat) => {
        deref!($crate::ast::ExprNode {
            kind: $crate::ast::ExprKind::Var($name),
            ..
        })
    };
}

impl Expr {
    /// Creates a new expression, whose metadata are computed from those of the subexpressions.
    pub fn new(kind: ExprKind) -> Self {
        let mut e = Self(Rc::new(ExprNode {
            kind,
            ..ExprNode::default()
        }));
        e.update_metadata();
        e
    }

    /// Creates a new expression of kind [`ExprKind::Binary`].
    pub fn binary(op: BinaryOp, x: Expr, y: Expr) -> Self {
        Self::new(ExprKind::Binary(op, x, y))
    }

    /// Creates a new expression of kind [`ExprKind::BoolConstant`].
    pub fn bool_constant(x: bool) -> Self {
        Self::new(ExprKind::BoolConstant(x))
    }

    /// Creates a new expression of kind [`ExprKind::Constant`].
    pub fn constant(x: Real) -> Self {
        Self::new(ExprKind::Constant(Box::new(x)))
    }

    /// Creates a new expression of kind [`ExprKind::Error`].
    pub fn error() -> Self {
        Self::new(ExprKind::Error)
    }

    /// Creates the imaginary unit i, which is written as (Complex 0 1).
    pub fn i() -> Self {
        Self::binary(BinaryOp::Complex, Self::zero(), Self::one())
    }

    /// Creates a constant node with value -1.
    pub fn minus_one() -> Self {
        Self::constant(Rational::from(-1).into())
    }

    /// Creates a new expression of kind [`ExprKind::Nary`].
    pub fn nary(op: NaryOp, xs: Vec<Expr>) -> Self {
        Self::new(ExprKind::Nary(op, xs))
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
        Self::new(ExprKind::Pown(x, n))
    }

    /// Creates the product of `xs`, which is 1 if `xs` is empty and `x` if `xs` is `[x]`.
    pub fn product(mut xs: Vec<Expr>) -> Self {
        match &mut xs[..] {
            [] => Self::one(),
            [x] => take(x),
            _ => Self::nary(NaryOp::Times, xs),
        }
    }

    /// Creates a new expression of kind [`ExprKind::Quaternary`].
    pub fn quaternary(op: QuaternaryOp, x: Expr, y: Expr, z: Expr, w: Expr) -> Self {
        Self::new(ExprKind::Quaternary(op, x, y, z, w))
    }

    /// Creates the reciprocal of `x`, which is written as `x`^−1.
    pub fn reciprocal(x: Expr) -> Self {
        Self::binary(BinaryOp::Pow, x, Self::minus_one())
    }

    /// Creates a new expression of kind [`ExprKind::Rootn`].
    pub fn rootn(x: Expr, n: u32) -> Self {
        Self::new(ExprKind::Rootn(x, n))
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
        Self::new(ExprKind::Ternary(op, x, y, z))
    }

    /// Creates a constant node with value 2.
    pub fn two() -> Self {
        Self::constant(Rational::from(2).into())
    }

    /// Creates a new expression of kind [`ExprKind::Unary`].
    pub fn unary(op: UnaryOp, x: Expr) -> Self {
        Self::new(ExprKind::Unary(op, x))
    }

    /// Creates a constant node with an undefined value ¿.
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
    /// A real constant is formatted as a decimal number, as `¿` if it is undefined,
    /// or as a set of hexadecimal interval literals, so it is not necessarily human-readable.
    ///
    /// The representation can change across versions;
    /// thus, you _must not_ use the output for serialization, etc.
    pub fn dump_full(&self) -> impl fmt::Display + '_ {
        self.dump(DumpKind::Full)
    }

    /// Formats the AST in a fashion similar to an S-expression.
    ///
    /// A real constant is formatted as a decimal number if it is convertible to a [`f64`] number
    /// with [`TupperIntervalSet::to_f64`], as `¿` if it is undefined, and as `@` otherwise.
    ///
    /// [`TupperIntervalSet::to_f64`]: crate::interval_set::TupperIntervalSet::to_f64
    pub fn dump_short(&self) -> impl fmt::Display + '_ {
        self.dump(DumpKind::Short)
    }

    /// Evaluates `self` if it is a real-valued constant expression.
    ///
    /// Returns [`None`] if the expression is not both real-valued and constant,
    /// or constant evaluation is not implemented for the operation.
    ///
    /// The values are cached in the nodes. The subexpressions that have not been evaluated
    /// are evaluated from their children in post-order, rather than recursively,
    /// so that deeply nested expressions do not overflow the stack.
    pub fn eval(&self) -> Option<&Real> {
        if !self.constant {
            return None;
        }
        if self.value.get().is_none() {
            let mut stack = vec![(self, 0)];
            while let Some((e, i)) = stack.last_mut() {
                let e = *e;
                match e.child(*i) {
                    Some(x) => {
                        *i += 1;
                        if x.value.get().is_none() {
                            stack.push((x, 0));
                        }
                    }
                    None => {
                        stack.pop();
                        let _ = e.value.set(e.eval_node().map(Box::new));
                    }
                }
            }
        }
        self.value.get().unwrap().as_deref()
    }

    /// Returns the interned node that is structurally equal to `self` and has the same metadata,
    /// or `self` after interning it if there is none.
    ///
    /// The interned nodes are held by weak references, one table per thread.
    /// They are never modified, since modifying a node through [`DerefMut`] moves it
    /// into a new allocation if it is held by a weak reference; see [`Rc::make_mut`].
    /// The nodes with source ranges are not interned.
    pub fn intern(self) -> Self {
        thread_local! {
            static INTERNER: RefCell<Interner> = RefCell::new(Interner::default());
        }
        if Rc::weak_count(&self.0) > 0 || !self.source_range.is_empty() {
            return self;
        }
        INTERNER.with_borrow_mut(|interner| interner.intern(self))
    }

    /// Returns `true` if `self` is constant and its value is certainly defined and nonzero.
    pub fn is_certainly_nonzero(&self) -> bool {
        self.constant
            && self.eval().is_some_and(|a| {
                let a = a.interval_set();
                a.decoration() >= Decoration::Def && a.iter().all(|a| !a.x.contains(0.0))
            })
    }

    /// Returns `true` if `self` is constant and its value is certainly defined and positive.
    pub fn is_certainly_positive(&self) -> bool {
        self.constant
            && self.eval().is_some_and(|a| {
                let a = a.interval_set();
                a.decoration() >= Decoration::Def && a.iter().all(|a| a.x.inf() > 0.0)
            })
    }

    /// Returns `true` if `self` is constant and its value is certainly defined and zero.
    ///
    /// The value is tested, since an expression can be zero without being simplified to 0,
    /// such as 0 log(2), because `simplify` drops x from 0 x only if x is totally defined.
    pub fn is_certainly_zero(&self) -> bool {
        self.constant && self.eval().is_some_and(|a| a.to_f64() == Some(0.0))
    }

    /// Returns `true` if the node is shared with other expressions.
    pub fn is_shared(&self) -> bool {
        Rc::strong_count(&self.0) > 1
    }

    /// Returns the address of the node, which identifies the node while it is alive.
    pub fn node_address(&self) -> usize {
        Rc::as_ptr(&self.0).addr()
    }

    /// Returns the number of nodes in `self`, counting each shared node once.
    pub fn node_count(&self) -> usize {
        self.subexprs().count()
    }

    /// Returns `true` if `self` and `other` are the same node.
    pub fn ptr_eq(&self, other: &Expr) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// Returns an iterator over the subexpressions of the expression, including itself,
    /// in post-order, i.e., each one after its own subexpressions.
    /// Each shared node is yielded only once.
    pub fn subexprs(&self) -> impl Iterator<Item = &Expr> + '_ {
        PostOrder {
            stack: vec![(self, 0)],
            seen: HashSet::new(),
        }
    }

    /// Updates the fields [`ExprNode::constant`], [`ExprNode::exact`],
    /// [`ExprNode::totally_defined`], [`ExprNode::ty`], [`ExprNode::vars`], and [`ExprNode::internal_hash`]
    /// of the expression, and then interns it; see [`Expr::intern`].
    ///
    /// Precondition: the metadata of the subexpressions are up to date.
    ///
    /// The node is not modified, thus not copied if it is shared, unless any of them changes.
    pub fn update_metadata(&mut self) {
        debug_assert!(self.children().all(Expr::metadata_is_valid));
        let constant = self.is_constant();
        let exact = self.is_exact();
        let ty = self.value_type();
        let vars = self.variables();
        let internal_hash = self.kind_hash();
        if (constant, exact, ty, vars, internal_hash)
            != (
                self.constant,
                self.exact,
                self.ty,
                self.vars,
                self.internal_hash,
            )
        {
            let e = &mut **self;
            e.constant = constant;
            e.exact = exact;
            e.ty = ty;
            e.vars = vars;
            e.internal_hash = internal_hash;
        }
        // Requires `self.ty`.
        let totally_defined = self.is_totally_defined();
        if totally_defined != self.totally_defined {
            self.totally_defined = totally_defined;
        }
        *self = take(self).intern();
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
            quaternary!(_, x, y, z, w) => [x, y, z, w].get(i).copied(),
            nary!(_, xs) => xs.get(i),
            bool_constant!(_) | constant!(_) | var!(_) | nullary!(_) | error!() => None,
            uninit!() => panic!(),
        }
    }

    fn dump(&self, kind: DumpKind) -> impl fmt::Display + '_ {
        Dump { e: self, kind }
    }

    /// Evaluates `self` from the values of its children, which have been evaluated;
    /// see [`Expr::eval`].
    fn eval_node(&self) -> Option<Real> {
        use {BinaryOp::*, NaryOp::*, NullaryOp::*, QuaternaryOp::*, TernaryOp::*, UnaryOp::*};
        fn val(e: &Expr) -> Option<Real> {
            e.value.get().unwrap().as_deref().cloned()
        }
        match self {
            bool_constant!(_) => None,
            constant!(x) => Some(x.clone()),
            var!(_) => None,
            nullary!(E) => Some(DecInterval::E.into()),
            nullary!(EulerGamma) => {
                Some(const_dec_interval!(0.5772156649015328, 0.5772156649015329).into())
            }
            unary!(Abs, x) => Some(val(x)?.abs()),
            unary!(Acos, x) => Some(val(x)?.acos()),
            unary!(Acosh, x) => Some(val(x)?.acosh()),
            unary!(AiryAi, x) => Some(val(x)?.airy_ai()),
            unary!(AiryAiPrime, x) => Some(val(x)?.airy_ai_prime()),
            unary!(AiryBi, x) => Some(val(x)?.airy_bi()),
            unary!(AiryBiPrime, x) => Some(val(x)?.airy_bi_prime()),
            unary!(Asin, x) => Some(val(x)?.asin()),
            unary!(Asinh, x) => Some(val(x)?.asinh()),
            unary!(Atan, x) => Some(val(x)?.atan()),
            unary!(Atanh, x) => Some(val(x)?.atanh()),
            unary!(BooleEqZero, x) => Some(val(x)?.boole_eq_zero()),
            unary!(BooleLeZero, x) => Some(val(x)?.boole_le_zero()),
            unary!(BooleLtZero, x) => Some(val(x)?.boole_lt_zero()),
            unary!(Ceil, x) => Some(val(x)?.ceil()),
            unary!(Chi, x) => Some(val(x)?.chi()),
            unary!(Ci, x) => Some(val(x)?.ci()),
            unary!(Cos, x) => Some(val(x)?.cos()),
            unary!(Cosh, x) => Some(val(x)?.cosh()),
            unary!(Cot, x) => Some(val(x)?.cot()),
            unary!(Digamma, x) => Some(val(x)?.digamma()),
            unary!(Ei, x) => Some(val(x)?.ei()),
            unary!(EllipticE, x) => Some(val(x)?.elliptic_e()),
            unary!(EllipticK, x) => Some(val(x)?.elliptic_k()),
            unary!(Erf, x) => Some(val(x)?.erf()),
            unary!(Erfc, x) => Some(val(x)?.erfc()),
            unary!(Erfi, x) => Some(val(x)?.erfi()),
            unary!(Exp, x) => Some(val(x)?.exp()),
            unary!(Floor, x) => Some(val(x)?.floor()),
            unary!(FresnelC, x) => Some(val(x)?.fresnel_c()),
            unary!(FresnelS, x) => Some(val(x)?.fresnel_s()),
            unary!(Gamma, x) => Some(val(x)?.gamma()),
            unary!(InverseErf, x) => Some(val(x)?.inverse_erf()),
            unary!(InverseErfc, x) => Some(val(x)?.inverse_erfc()),
            unary!(Li, x) => Some(val(x)?.li()),
            unary!(Ln, x) => Some(val(x)?.ln()),
            unary!(LnGamma, x) => Some(val(x)?.ln_gamma()),
            unary!(Shi, x) => Some(val(x)?.shi()),
            unary!(Si, x) => Some(val(x)?.si()),
            unary!(Sin, x) => Some(val(x)?.sin()),
            unary!(Sinc, x) => Some(val(x)?.sinc()),
            unary!(Sinh, x) => Some(val(x)?.sinh()),
            unary!(Tan, x) => Some(val(x)?.tan()),
            unary!(Tanh, x) => Some(val(x)?.tanh()),
            unary!(UndefinedFor(u), x) => Some(val(x)?.undefined_for(*u)),
            unary!(Zeta, x) => Some(val(x)?.zeta()),
            unary!(
                Arg | Boole | Conj | Coth | Im | Neg | Not | Re | Recip | Sign | Sqr | Sqrt,
                _
            ) => None,
            binary!(Abs2(f), x, y) => Some(val(x)?.abs2(val(y)?, *f)),
            binary!(Add, x, y) => Some(val(x)? + val(y)?),
            binary!(Atan2, y, x) => Some(val(y)?.atan2(val(x)?)),
            binary!(BesselI, n, x) => Some(val(n)?.bessel_i(val(x)?)),
            binary!(BesselJ, n, x) => Some(val(n)?.bessel_j(val(x)?)),
            binary!(BesselK, n, x) => Some(val(n)?.bessel_k(val(x)?)),
            binary!(BesselY, n, x) => Some(val(n)?.bessel_y(val(x)?)),
            binary!(Beta, a, b) => Some(val(a)?.beta(val(b)?)),
            binary!(EllipticEInc, phi, m) => Some(val(phi)?.elliptic_e_inc(val(m)?)),
            binary!(EllipticFInc, phi, m) => Some(val(phi)?.elliptic_f_inc(val(m)?)),
            binary!(EllipticPi, n, m) => Some(val(n)?.elliptic_pi(val(m)?)),
            binary!(ExpIntegralE, n, x) => Some(val(n)?.exp_integral_e(val(x)?)),
            binary!(GammaInc, a, x) => Some(val(a)?.gamma_inc(val(x)?)),
            binary!(GammaIncLower, a, x) => Some(val(a)?.gamma_inc_lower(val(x)?)),
            binary!(GammaIncLowerRegularized, a, x) => {
                Some(val(a)?.gamma_inc_lower_regularized(val(x)?))
            }
            binary!(GammaIncRegularized, a, x) => Some(val(a)?.gamma_inc_regularized(val(x)?)),
            binary!(Gcd, x, y) => Some(val(x)?.gcd(val(y)?)),
            binary!(Hypot, x, y) => Some(val(x)?.hypot(val(y)?)),
            binary!(Im2(f), x, y) => Some(val(x)?.im2(val(y)?, *f)),
            binary!(Intersect, x, y) => Some(val(x)?.intersect(val(y)?)),
            binary!(InverseGammaIncLowerRegularized, a, y) => {
                Some(val(a)?.inverse_gamma_inc_lower_regularized(val(y)?))
            }
            binary!(InverseGammaIncRegularized, a, y) => {
                Some(val(a)?.inverse_gamma_inc_regularized(val(y)?))
            }
            binary!(InverseJacobiCD, x, m) => Some(val(x)?.inverse_jacobi_cd(val(m)?)),
            binary!(InverseJacobiCN, x, m) => Some(val(x)?.inverse_jacobi_cn(val(m)?)),
            binary!(InverseJacobiDN, x, m) => Some(val(x)?.inverse_jacobi_dn(val(m)?)),
            binary!(InverseJacobiSC, x, m) => Some(val(x)?.inverse_jacobi_sc(val(m)?)),
            binary!(InverseJacobiSD, x, m) => Some(val(x)?.inverse_jacobi_sd(val(m)?)),
            binary!(InverseJacobiSN, x, m) => Some(val(x)?.inverse_jacobi_sn(val(m)?)),
            binary!(Jacobi(p, q), u, m) => Some(val(u)?.jacobi(val(m)?, *p, *q)),
            binary!(LambertW, k, x) => Some(val(k)?.lambert_w(val(x)?)),
            binary!(Lcm, x, y) => Some(val(x)?.lcm(val(y)?)),
            // Beware the order of arguments.
            binary!(Log, b, x) => Some(val(x)?.log(val(b)?)),
            binary!(Max, x, y) => Some(val(x)?.max(val(y)?)),
            binary!(Min, x, y) => Some(val(x)?.min(val(y)?)),
            binary!(Mod, x, y) => Some(val(x)?.modulo(val(y)?)),
            binary!(ModCentered, x, y) => Some(val(x)?.modulo_centered(val(y)?)),
            binary!(Mul, x, y) => Some(val(x)? * val(y)?),
            binary!(PolyGamma, n, x) => Some(val(n)?.polygamma(val(x)?)),
            binary!(PolyLog, n, x) => Some(val(n)?.polylog(val(x)?)),
            binary!(Pow | PowRational, nullary!(E), x) => Some(val(x)?.exp()),
            binary!(Pow, x, y) => Some(val(x)?.pow(val(y)?)),
            binary!(PowRational, x, y) => Some(val(x)?.pow_rational(val(y)?)),
            binary!(RankedMax, nary!(List, xs), n) => {
                let xs = xs.iter().map(val).collect::<Option<Vec<_>>>()?;
                Some(Real::ranked_max(xs, val(n)?))
            }
            binary!(RankedMin, nary!(List, xs), n) => {
                let xs = xs.iter().map(val).collect::<Option<Vec<_>>>()?;
                Some(Real::ranked_min(xs, val(n)?))
            }
            binary!(Re2(f), x, y) => Some(val(x)?.re2(val(y)?, *f)),
            binary!(ReRecip, x, y) => Some(val(x)?.re_recip(val(y)?)),
            binary!(ReSignNonnegative, x, y) => Some(val(x)?.re_sign_nonnegative(val(y)?)),
            binary!(Root, nary!(List, xs), k) => {
                let xs = xs.iter().map(val).collect::<Option<Vec<_>>>()?;
                Some(Real::root(xs, val(k)?))
            }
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
                    | Root
                    | Sub,
                _,
                _
            ) => None,
            ternary!(Abs3(f), x, y, z) => Some(val(x)?.abs3(val(y)?, val(z)?, *f)),
            ternary!(BetaInc, x, a, b) => Some(val(x)?.beta_inc(val(a)?, val(b)?)),
            ternary!(BetaIncRegularized, x, a, b) => {
                Some(val(x)?.beta_inc_regularized(val(a)?, val(b)?))
            }
            ternary!(EllipticPiInc, n, phi, m) => Some(val(n)?.elliptic_pi_inc(val(phi)?, val(m)?)),
            ternary!(IfThenElse, cond, t, f) => Some(val(cond)?.if_then_else(val(t)?, val(f)?)),
            ternary!(Im3(f), x, y, z) => Some(val(x)?.im3(val(y)?, val(z)?, *f)),
            ternary!(InverseBetaIncRegularized, y, a, b) => {
                Some(val(y)?.inverse_beta_inc_regularized(val(a)?, val(b)?))
            }
            ternary!(MulAdd, _, _, _) => None,
            ternary!(Re3(f), x, y, z) => Some(val(x)?.re3(val(y)?, val(z)?, *f)),
            quaternary!(Abs4(f), x, y, a, b) => Some(val(x)?.abs4(val(y)?, val(a)?, val(b)?, *f)),
            quaternary!(Im4(f), x, y, a, b) => Some(val(x)?.im4(val(y)?, val(a)?, val(b)?, *f)),
            quaternary!(Re4(f), x, y, a, b) => Some(val(x)?.re4(val(y)?, val(a)?, val(b)?, *f)),
            nary!(op @ (Abs6(f) | Im6(f) | Re6(f)), xs) => {
                let xs = xs.iter().map(val).collect::<Option<Vec<_>>>()?;
                let eval = match op {
                    Abs6(_) => Real::abs6,
                    Im6(_) => Real::im6,
                    _ => Real::re6,
                };
                Some(eval(xs.try_into().unwrap(), *f))
            }
            nary!(op @ (MaxN | MinN | Plus | Times), xs) => {
                let f = match op {
                    MaxN => Real::max,
                    MinN => Real::min,
                    Plus => Real::add,
                    Times => Real::mul,
                    _ => unreachable!(),
                };
                xs.iter()
                    .map(val)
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

    /// Returns `true` if the expression contains no [`ExprKind::Var`].
    ///
    /// Precondition: [`ExprNode::constant`] is correctly assigned
    /// for all sub-expressions.
    fn is_constant(&self) -> bool {
        match self {
            var!(_) => false,
            _ => self.children().all(|x| x.constant),
        }
    }

    /// Returns `true` if all the constants in the expression are exact; see [`Real::is_exact`].
    ///
    /// Precondition: [`ExprNode::exact`] is correctly assigned for all sub-expressions.
    fn is_exact(&self) -> bool {
        match self {
            constant!(a) => a.is_exact(),
            _ => self.children().all(|x| x.exact),
        }
    }

    /// Returns `true` if the expression is real-valued and is defined on the entire domain.
    ///
    /// Preconditions:
    ///
    /// - [`ExprNode::totally_defined`] is correctly assigned for all sub-expressions.
    /// - [`ExprNode::ty`] is correctly assigned for `self`.
    fn is_totally_defined(&self) -> bool {
        use {BinaryOp::*, NaryOp::*, NullaryOp::*, TernaryOp::*, UnaryOp::*};

        // NOTE: Mathematica's `FunctionDomain` would be useful when the same definition is used.
        match self {
            constant!(a) if a.interval_set().decoration() >= Decoration::Def => true,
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
                    | Im2(BinaryComplexOp::Acosh
                        | BinaryComplexOp::Asinh
                        | BinaryComplexOp::EllipticE
                        | BinaryComplexOp::Erf
                        | BinaryComplexOp::Erfc
                        | BinaryComplexOp::FresnelC
                        | BinaryComplexOp::FresnelS
                        | BinaryComplexOp::Shi
                        | BinaryComplexOp::Sinc
                        | BinaryComplexOp::Sqrt)
                    | Intersect
                    | Jacobi(_, JacobiLetter::N)
                    | Max
                    | Min
                    | Mul
                    | Re2(BinaryComplexOp::Acosh
                        | BinaryComplexOp::Asinh
                        | BinaryComplexOp::EllipticE
                        | BinaryComplexOp::Erf
                        | BinaryComplexOp::Erfc
                        | BinaryComplexOp::FresnelC
                        | BinaryComplexOp::FresnelS
                        | BinaryComplexOp::Shi
                        | BinaryComplexOp::Sinc
                        | BinaryComplexOp::Sqrt)
                    | ReSignNonnegative
                    | Sub,
                x,
                y
            ) => x.totally_defined && y.totally_defined,
            // x^y is defined wherever y is if x > 0.
            binary!(Pow | PowRational, constant!(a), y)
                if a.interval_set().decoration() >= Decoration::Def
                    && a.interval_set().iter().all(|a| a.x.inf() > 0.0) =>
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

    /// Returns the value type of the expression.
    ///
    /// Precondition: [`ExprNode::ty`] is correctly assigned for `self`.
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
                    | Chi
                    | Ci
                    | Conj
                    | Cos
                    | Cosh
                    | Cot
                    | Coth
                    | Digamma
                    | Ei
                    | EllipticE
                    | EllipticK
                    | Erf
                    | Erfc
                    | Erfi
                    | Exp
                    | FresnelC
                    | FresnelS
                    | Gamma
                    | Li
                    | Ln
                    | LnGamma
                    | Neg
                    | Shi
                    | Si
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
            binary!(LambertW | PolyGamma, k, z) if real(k) && complex(z) => ComplexT,
            binary!(
                Add | Beta
                    | Div
                    | EllipticEInc
                    | EllipticFInc
                    | EllipticPi
                    | Intersect
                    | Jacobi(_, _)
                    | Log
                    | Mul
                    | Pow
                    | Sub,
                x,
                y
            ) if real_or_complex(x) && real_or_complex(y) && (complex(x) || complex(y)) => ComplexT,
            ternary!(EllipticPiInc, x, y, z)
                if [x, y, z].into_iter().all(real_or_complex)
                    && [x, y, z].into_iter().any(complex) =>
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
                    | Cot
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
                Abs2(_)
                    | Add
                    | Atan2
                    | BesselI
                    | BesselJ
                    | BesselK
                    | BesselY
                    | Beta
                    | Div
                    | EllipticEInc
                    | EllipticFInc
                    | EllipticPi
                    | ExpIntegralE
                    | GammaInc
                    | GammaIncLower
                    | GammaIncLowerRegularized
                    | GammaIncRegularized
                    | Gcd
                    | Hypot
                    | Im2(_)
                    | Intersect
                    | InverseGammaIncLowerRegularized
                    | InverseGammaIncRegularized
                    | InverseJacobiCD
                    | InverseJacobiCN
                    | InverseJacobiDN
                    | InverseJacobiSC
                    | InverseJacobiSD
                    | InverseJacobiSN
                    | Jacobi(_, _)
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
                    | Re2(_)
                    | ReRecip
                    | ReSignNonnegative
                    | Sub,
                x,
                y
            ) if real(x) && real(y) => Real,
            binary!(RankedMax | RankedMin | Root, x, y) if real_vector(x) && real(y) => Real,
            ternary!(
                Abs3(_)
                    | BetaInc
                    | BetaIncRegularized
                    | EllipticPiInc
                    | Im3(_)
                    | InverseBetaIncRegularized
                    | MulAdd
                    | Re3(_),
                x,
                y,
                z
            ) if real(x) && real(y) && real(z) => Real,
            ternary!(IfThenElse, cond, t, f) if real(cond) && real(t) && real(f) => Real,
            quaternary!(_, x, y, z, w) if real(x) && real(y) && real(z) && real(w) => Real,
            nary!(Abs6(_) | Im6(_) | MaxN | MinN | Plus | Re6(_) | Times, xs)
                if xs.iter().all(real) =>
            {
                Real
            }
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
    /// Precondition: [`ExprNode::vars`] is correctly assigned for `self`.
    fn variables(&self) -> VarSet {
        match self {
            bool_constant!(_) | constant!(_) => VarSet::EMPTY,
            var!(_) => self.vars,
            nullary!(_) => VarSet::EMPTY,
            unary!(_, x) | pown!(x, _) | rootn!(x, _) => x.vars,
            binary!(_, x, y) => x.vars | y.vars,
            ternary!(_, x, y, z) => x.vars | y.vars | z.vars,
            quaternary!(_, x, y, z, w) => x.vars | y.vars | z.vars | w.vars,
            nary!(_, xs) => xs.iter().fold(VarSet::EMPTY, |vs, x| vs | x.vars),
            error!() => VarSet::EMPTY,
            uninit!() => panic!(),
        }
    }
}

impl Add for Expr {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::sum(vec![self, rhs])
    }
}

impl Default for Expr {
    fn default() -> Self {
        thread_local! {
            static UNINIT: Expr = Expr(Rc::new(ExprNode::default()));
        }
        UNINIT.with(Expr::clone)
    }
}

impl Default for ExprNode {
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
            value: OnceCell::new(),
        }
    }
}

impl Deref for Expr {
    type Target = ExprNode;

    fn deref(&self) -> &ExprNode {
        &self.0
    }
}

impl DerefMut for Expr {
    fn deref_mut(&mut self) -> &mut ExprNode {
        let node = Rc::make_mut(&mut self.0);
        // The node can be modified, after which its value must be evaluated again.
        node.value.take();
        node
    }
}

// SAFETY: `deref` and `deref_mut` return the same node, or an equal copy of it if `deref_mut`
// moves the node out of a shared or weakly referenced allocation, which pattern matching cannot
// distinguish. The documented contract, which is still undecided, also asks `deref_mut`
// to leave the pointer unchanged, which the copy does not. This is sound since each pattern
// that needs `deref_mut` dereferences into a fresh temporary, and the copy is equal.
unsafe impl DerefPure for Expr {}

impl Div for Expr {
    type Output = Self;

    /// Creates the quotient `self` / `rhs`, which is written as `self` `rhs`^−1.
    fn div(self, rhs: Self) -> Self {
        Self::product(vec![self, Self::reciprocal(rhs)])
    }
}

impl fmt::Debug for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl PartialEq for Expr {
    fn eq(&self, rhs: &Self) -> bool {
        self.ptr_eq(rhs) || self.internal_hash == rhs.internal_hash && self.kind == rhs.kind
    }
}

impl Eq for Expr {}

impl Hash for Expr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.internal_hash.hash(state);
    }
}

impl Mul for Expr {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::product(vec![self, rhs])
    }
}

impl Neg for Expr {
    type Output = Self;

    /// Creates the negative of `self`, which is written as −1 `self`.
    fn neg(self) -> Self {
        Self::product(vec![Self::minus_one(), self])
    }
}

impl Sub for Expr {
    type Output = Self;

    /// Creates the difference `self` − `rhs`, which is written as `self` + −1 `rhs`.
    fn sub(self, rhs: Self) -> Self {
        Self::sum(vec![self, -rhs])
    }
}

/// The interned nodes by their hashes; see [`Expr::intern`].
#[derive(Default)]
struct Interner {
    nodes: HashMap<u64, Vec<Weak<ExprNode>>>,
    /// The number of the references in `nodes`.
    len: usize,
    /// The value of `len` after the last purge of the dead references.
    len_after_purge: usize,
}

impl Interner {
    fn intern(&mut self, e: Expr) -> Expr {
        let bucket = self.nodes.entry(e.internal_hash).or_default();
        for node in bucket.iter().filter_map(Weak::upgrade) {
            if Self::shallow_eq(&node.kind, &e.kind)
                && (
                    node.constant,
                    node.exact,
                    node.totally_defined,
                    node.ty,
                    node.vars,
                ) == (e.constant, e.exact, e.totally_defined, e.ty, e.vars)
            {
                return Expr(node);
            }
        }
        bucket.push(Rc::downgrade(&e.0));
        self.len += 1;
        if self.len > 2 * self.len_after_purge.max(1024) {
            self.nodes.retain(|_, bucket| {
                bucket.retain(|node| node.strong_count() > 0);
                !bucket.is_empty()
            });
            self.len = self.nodes.values().map(Vec::len).sum();
            self.len_after_purge = self.len;
        }
        e
    }

    /// Returns `true` if `x` and `y` are equal, where the children are compared as nodes.
    ///
    /// Equal children are mostly the same node, since a node is interned whenever
    /// its metadata are updated; see [`Expr::update_metadata`].
    fn shallow_eq(x: &ExprKind, y: &ExprKind) -> bool {
        use ExprKind::*;
        match (x, y) {
            (Unary(f, x), Unary(g, y)) => f == g && x.ptr_eq(y),
            (Binary(f, x1, x2), Binary(g, y1, y2)) => f == g && x1.ptr_eq(y1) && x2.ptr_eq(y2),
            (Ternary(f, x1, x2, x3), Ternary(g, y1, y2, y3)) => {
                f == g && x1.ptr_eq(y1) && x2.ptr_eq(y2) && x3.ptr_eq(y3)
            }
            (Quaternary(f, x1, x2, x3, x4), Quaternary(g, y1, y2, y3, y4)) => {
                f == g && x1.ptr_eq(y1) && x2.ptr_eq(y2) && x3.ptr_eq(y3) && x4.ptr_eq(y4)
            }
            (Nary(f, xs), Nary(g, ys)) => {
                f == g && xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| x.ptr_eq(y))
            }
            (Pown(x, m), Pown(y, n)) => m == n && x.ptr_eq(y),
            (Rootn(x, m), Rootn(y, n)) => m == n && x.ptr_eq(y),
            _ => x == y,
        }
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
                } else if a.interval_set().is_empty() {
                    write!(f, "¿")
                } else {
                    match self.kind {
                        DumpKind::Short => write!(f, "@"),
                        DumpKind::Full => {
                            write!(f, "@{{")?;
                            for x in a.interval_set() {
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
            quaternary!(op, x, y, z, w) => {
                let [x, y, z, w] = [x, y, z, w].map(|x| x.dump(k));
                write!(f, "({:?} {} {} {} {})", op, x, y, z, w)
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
    /// The addresses of the shared nodes that have been visited.
    seen: HashSet<usize>,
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
                    if !x.is_shared() || self.seen.insert(x.node_address()) {
                        self.stack.push((x, 0));
                    }
                }
                None => return self.stack.pop().map(|(e, _)| e),
            }
        }
    }
}
