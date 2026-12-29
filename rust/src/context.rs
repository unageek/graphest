use crate::{
    ast::{BinaryOp, Expr, JacobiLetter, NullaryOp, TernaryOp, UnaryOp, ValueType},
    parse::ParseMemo,
    real::Real,
    vars::VarSet,
    visit::substitute,
};
use nom::{Compare, CompareResult, Input, Needed, Offset};
use std::{
    collections::HashMap,
    ops::Range,
    str::{CharIndices, Chars},
};

/// How a function of arity n is applied to more than n arguments.
#[derive(Clone, Debug)]
pub enum Associativity {
    /// The function cannot be applied to more than n arguments.
    None,
    /// f(x₁, …, xₘ) = f(f(x₁, …, xₘ₋ₙ₊₁), xₘ₋ₙ₊₂, …, xₘ), where n ≥ 2.
    Left,
    /// f(x₁, …, xₘ) = f(x₁, …, xₙ₋₁, f(xₙ, …, xₘ)), where n ≥ 2.
    Right,
}

/// A definition of a constant or a function in terms of the AST.
#[derive(Clone, Debug)]
pub enum Def {
    Constant {
        body: Expr,
    },
    Function {
        arity: usize,
        associativity: Associativity,
        body: Expr,
        /// The body used instead of `body` if any of the arguments is complex.
        complex_body: Option<Expr>,
    },
}

#[derive(Clone, Debug)]
pub struct VarProps {
    pub totally_defined: bool,
    pub ty: ValueType,
    pub vars: VarSet,
}

impl Default for VarProps {
    fn default() -> Self {
        Self {
            totally_defined: false,
            ty: ValueType::Unknown,
            vars: VarSet::EMPTY,
        }
    }
}

impl Def {
    /// Creates a definition of a Boolean constant.
    fn bool_constant(x: bool) -> Self {
        Self::Constant {
            body: Expr::bool_constant(x),
        }
    }

    /// Creates a definition of a real constant.
    fn constant(x: Real) -> Self {
        Self::Constant {
            body: Expr::constant(x),
        }
    }

    /// Creates a definition of a variable.
    pub fn var(name: &str, props: VarProps) -> Self {
        let mut e = Expr::var(name);
        e.totally_defined = props.totally_defined;
        e.ty = props.ty;
        e.vars = props.vars;
        Self::Constant { body: e }
    }

    /// Creates a definition of a nullary function.
    fn nullary(op: NullaryOp) -> Self {
        Self::Constant {
            body: Expr::nullary(op),
        }
    }

    /// Creates a definition of a unary function.
    fn unary(op: UnaryOp) -> Self {
        Self::Function {
            arity: 1,
            associativity: Associativity::None,
            body: Expr::unary(op, Expr::var("#0")),
            complex_body: None,
        }
    }

    /// Creates a definition of a binary function.
    pub fn binary(op: BinaryOp) -> Self {
        Self::Function {
            arity: 2,
            associativity: Associativity::None,
            body: Expr::binary(op, Expr::var("#0"), Expr::var("#1")),
            complex_body: None,
        }
    }

    /// Creates a definition of a ternary function.
    fn ternary(op: TernaryOp) -> Self {
        Self::Function {
            arity: 3,
            associativity: Associativity::None,
            body: Expr::ternary(op, Expr::var("#0"), Expr::var("#1"), Expr::var("#2")),
            complex_body: None,
        }
    }

    /// Creates a definition of the function 1/f(x, y), where f is the binary function `op`.
    fn recip_of_binary(op: BinaryOp) -> Self {
        Self::Function {
            arity: 2,
            associativity: Associativity::None,
            body: Expr::binary(
                BinaryOp::Div,
                Expr::one(),
                Expr::binary(op, Expr::var("#0"), Expr::var("#1")),
            ),
            complex_body: None,
        }
    }

    /// Creates a definition of the function 1/f(x), where f is the unary function `op`.
    fn recip_of_unary(op: UnaryOp) -> Self {
        Self::Function {
            arity: 1,
            associativity: Associativity::None,
            body: Expr::binary(BinaryOp::Div, Expr::one(), Expr::unary(op, Expr::var("#0"))),
            complex_body: None,
        }
    }

    /// Creates a definition of the function f(1/x, y), where f is the binary function `op`.
    fn binary_of_recip(op: BinaryOp) -> Self {
        Self::Function {
            arity: 2,
            associativity: Associativity::None,
            body: Expr::binary(
                op,
                Expr::binary(BinaryOp::Div, Expr::one(), Expr::var("#0")),
                Expr::var("#1"),
            ),
            complex_body: None,
        }
    }

    /// Creates a definition of the function f(1/x), where f is the unary function `op`.
    fn unary_of_recip(op: UnaryOp) -> Self {
        Self::Function {
            arity: 1,
            associativity: Associativity::None,
            body: Expr::unary(
                op,
                Expr::binary(BinaryOp::Div, Expr::one(), Expr::var("#0")),
            ),
            complex_body: None,
        }
    }

    /// Marks the function as left-associative and returns `self`.
    ///
    /// Panics if `self` is not a function of arity 2 or more.
    fn left_associative(mut self) -> Self {
        match self {
            Def::Function {
                arity: 2..,
                ref mut associativity,
                ..
            } => {
                *associativity = Associativity::Left;
            }
            _ => panic!(),
        }
        self
    }

    /// Makes `body` be used if any of the arguments is complex, and returns `self`.
    ///
    /// Panics if `self` is not a function.
    fn with_complex_body(mut self, body: Expr) -> Self {
        match self {
            Def::Function {
                ref mut complex_body,
                ..
            } => {
                *complex_body = Some(body);
            }
            _ => panic!(),
        }
        self
    }

    /// Applies the function to the arguments.
    ///
    /// Panics if `self` is not a function or the number of arguments does not match the arity.
    fn apply(&self, args: Vec<Expr>) -> Expr {
        match self {
            Def::Function {
                arity,
                body,
                complex_body,
                ..
            } => {
                assert!(*arity == args.len());
                let mut t = complex_body
                    .as_ref()
                    .filter(|_| args.iter().any(|x| x.ty == ValueType::Complex))
                    .unwrap_or(body)
                    .clone();
                substitute(&mut t, &args);
                t
            }
            _ => panic!(),
        }
    }
}

/// A set of definitions of constants and functions.
#[derive(Clone, Debug)]
pub struct Context {
    defs: HashMap<String, Vec<Def>>,
}

impl Context {
    /// Creates an empty context.
    pub fn new() -> Self {
        Self {
            defs: HashMap::new(),
        }
    }

    /// Appends a definition to the context and returns `self`.
    ///
    /// A name can have at most one constant and at most one function of each arity.
    /// Panics if there is already a definition that conflicts with the new one.
    pub fn def(mut self, name: &str, def: Def) -> Self {
        if let Some(defs) = self.defs.get_mut(name) {
            for d in defs.iter() {
                match (&def, d) {
                    (Def::Constant { .. }, Def::Constant { .. }) => panic!(),
                    (Def::Function { arity: a1, .. }, Def::Function { arity: a2, .. })
                        if a1 == a2 =>
                    {
                        panic!()
                    }
                    _ => (),
                }
            }
            defs.push(def);
        } else {
            self.defs.insert(name.into(), vec![def]);
        }
        self
    }
}

thread_local! {
    /// The context that is used when parsing relations.
    static BUILTIN_CONTEXT: &'static Context = Box::leak(Box::new(builtin_context()));
}

/// Returns the context with the builtin definitions; see [`Context::builtin`].
fn builtin_context() -> Context {
    use {BinaryOp::*, JacobiLetter::*, NullaryOp::*, TernaryOp::*, UnaryOp::*};

    Context::new()
        .def("false", Def::bool_constant(false))
        .def("true", Def::bool_constant(true))
        .def("e", Def::nullary(E))
        .def("gamma", Def::nullary(EulerGamma))
        .def("γ", Def::nullary(EulerGamma))
        .def("pi", Def::constant(Real::pi()))
        .def("π", Def::constant(Real::pi()))
        .def("i", Def::Constant { body: Expr::i() })
        .def(
            "m",
            Def::var(
                "m",
                VarProps {
                    totally_defined: true,
                    ty: ValueType::Real,
                    vars: VarSet::M,
                },
            ),
        )
        .def(
            "n",
            Def::var(
                "n",
                VarProps {
                    totally_defined: true,
                    ty: ValueType::Real,
                    vars: VarSet::N,
                },
            ),
        )
        .def(
            "r",
            Def::var(
                "r",
                VarProps {
                    totally_defined: true,
                    ty: ValueType::Real,
                    vars: VarSet::X | VarSet::Y,
                },
            ),
        )
        .def(
            "t",
            Def::var(
                "t",
                VarProps {
                    totally_defined: true,
                    ty: ValueType::Real,
                    vars: VarSet::T,
                },
            ),
        )
        // `theta` will be expanded to an expression that contains [`BinaryOp::Atan2`],
        // which is not totally defined.
        .def(
            "theta",
            Def::var(
                "theta",
                VarProps {
                    totally_defined: false,
                    ty: ValueType::Real,
                    vars: VarSet::X | VarSet::Y | VarSet::N_THETA,
                },
            ),
        )
        .def(
            "θ",
            Def::var(
                "theta",
                VarProps {
                    totally_defined: false,
                    ty: ValueType::Real,
                    vars: VarSet::X | VarSet::Y | VarSet::N_THETA,
                },
            ),
        )
        .def(
            "x",
            Def::var(
                "x",
                VarProps {
                    totally_defined: true,
                    ty: ValueType::Real,
                    vars: VarSet::X,
                },
            ),
        )
        .def(
            "y",
            Def::var(
                "y",
                VarProps {
                    totally_defined: true,
                    ty: ValueType::Real,
                    vars: VarSet::Y,
                },
            ),
        )
        .def(
            "<|x + i y|>",
            Def::var(
                "<|x + i y|>",
                VarProps {
                    totally_defined: true,
                    ty: ValueType::Real,
                    vars: VarSet::X | VarSet::Y,
                },
            ),
        )
        .def(
            "<n-theta>",
            Def::var(
                "<n-theta>",
                VarProps {
                    totally_defined: true,
                    ty: ValueType::Real,
                    vars: VarSet::N_THETA,
                },
            ),
        )
        .def("abs", Def::unary(Abs))
        .def("cos⁻¹", Def::unary(Acos))
        .def("sec⁻¹", Def::unary_of_recip(Acos))
        .def("cosh⁻¹", Def::unary(Acosh))
        .def("sech⁻¹", Def::unary_of_recip(Acosh))
        .def("Ai", Def::unary(AiryAi))
        .def("Ai'", Def::unary(AiryAiPrime))
        .def("Bi", Def::unary(AiryBi))
        .def("Bi'", Def::unary(AiryBiPrime))
        .def("arg", Def::unary(Arg))
        .def("sin⁻¹", Def::unary(Asin))
        .def("csc⁻¹", Def::unary_of_recip(Asin))
        .def("sinh⁻¹", Def::unary(Asinh))
        .def("csch⁻¹", Def::unary_of_recip(Asinh))
        .def("tan⁻¹", Def::unary(Atan))
        .def("cot⁻¹", Def::unary_of_recip(Atan))
        .def("tanh⁻¹", Def::unary(Atanh))
        .def("coth⁻¹", Def::unary_of_recip(Atanh))
        .def("ceil", Def::unary(Ceil))
        .def("Chi", Def::unary(Chi))
        .def("Ci", Def::unary(Ci))
        .def("~", Def::unary(Conj))
        .def("cos", Def::unary(Cos))
        .def("sec", Def::recip_of_unary(Cos))
        .def("cosh", Def::unary(Cosh))
        .def("sech", Def::recip_of_unary(Cosh))
        .def("psi", Def::unary(Digamma))
        .def("ψ", Def::unary(Digamma))
        .def("Ei", Def::unary(Ei))
        .def("E", Def::unary(EllipticE))
        .def("K", Def::unary(EllipticK))
        .def("erf", Def::unary(Erf))
        .def("erfc", Def::unary(Erfc))
        .def("erfi", Def::unary(Erfi))
        .def("exp", Def::unary(Exp))
        .def("floor", Def::unary(Floor))
        .def("C", Def::unary(FresnelC))
        .def("S", Def::unary(FresnelS))
        .def("Gamma", Def::unary(Gamma))
        .def("Γ", Def::unary(Gamma))
        .def("Im", Def::unary(Im))
        .def("erf⁻¹", Def::unary(InverseErf))
        .def("erfc⁻¹", Def::unary(InverseErfc))
        .def("li", Def::unary(Li))
        .def("log", Def::unary(Ln))
        .def("logGamma", Def::unary(LnGamma))
        .def("logΓ", Def::unary(LnGamma))
        .def("-", Def::unary(Neg))
        .def("!", Def::unary(Not))
        .def("Re", Def::unary(Re))
        .def("Shi", Def::unary(Shi))
        .def("Si", Def::unary(Si))
        .def("sgn", Def::unary(Sign))
        .def("sin", Def::unary(Sin))
        .def("csc", Def::recip_of_unary(Sin))
        .def("sinc", Def::unary(Sinc))
        .def("sinh", Def::unary(Sinh))
        .def("csch", Def::recip_of_unary(Sinh))
        .def("sqrt", Def::unary(Sqrt))
        .def("√", Def::unary(Sqrt))
        .def("tan", Def::unary(Tan))
        .def("cot", Def::unary(Cot))
        .def("tanh", Def::unary(Tanh))
        .def(
            "coth",
            // coth(z) is 0 at the poles of tanh(z), where 1/tanh(z) is undefined.
            // tanh(z) has no poles for real z, so 1/tanh(z) is used for it.
            Def::recip_of_unary(Tanh).with_complex_body(Expr::unary(Coth, Expr::var("#0"))),
        )
        .def("zeta", Def::unary(Zeta))
        .def("ζ", Def::unary(Zeta))
        .def("+", Def::binary(Add))
        .def("&&", Def::binary(And))
        .def("atan2", Def::binary(Atan2))
        .def("I", Def::binary(BesselI))
        .def("J", Def::binary(BesselJ))
        .def("K", Def::binary(BesselK))
        .def("Y", Def::binary(BesselY))
        .def("Beta", Def::binary(Beta))
        .def("Β", Def::binary(Beta))
        .def("/", Def::binary(Div))
        .def("E", Def::binary(EllipticEInc))
        .def("F", Def::binary(EllipticFInc))
        .def("Pi", Def::binary(EllipticPi))
        .def("Π", Def::binary(EllipticPi))
        .def("=", Def::binary(Eq))
        .def("En", Def::binary(ExpIntegralE))
        .def("Gamma", Def::binary(GammaInc))
        .def("Γ", Def::binary(GammaInc))
        .def("gamma", Def::binary(GammaIncLower))
        .def("γ", Def::binary(GammaIncLower))
        .def("P", Def::binary(GammaIncLowerRegularized))
        .def("Q", Def::binary(GammaIncRegularized))
        .def("gcd", Def::binary(Gcd).left_associative())
        .def(">=", Def::binary(Ge))
        .def(">", Def::binary(Gt))
        .def("P⁻¹", Def::binary(InverseGammaIncLowerRegularized))
        .def("Q⁻¹", Def::binary(InverseGammaIncRegularized))
        .def("cd⁻¹", Def::binary(InverseJacobiCD))
        .def("dc⁻¹", Def::binary_of_recip(InverseJacobiCD))
        .def("cn⁻¹", Def::binary(InverseJacobiCN))
        .def("nc⁻¹", Def::binary_of_recip(InverseJacobiCN))
        .def("dn⁻¹", Def::binary(InverseJacobiDN))
        .def("nd⁻¹", Def::binary_of_recip(InverseJacobiDN))
        .def("sc⁻¹", Def::binary(InverseJacobiSC))
        .def("cs⁻¹", Def::binary_of_recip(InverseJacobiSC))
        .def("sd⁻¹", Def::binary(InverseJacobiSD))
        .def("ds⁻¹", Def::binary_of_recip(InverseJacobiSD))
        .def("sn⁻¹", Def::binary(InverseJacobiSN))
        .def("ns⁻¹", Def::binary_of_recip(InverseJacobiSN))
        .def("cd", Def::binary(Jacobi(C, D)))
        .def("cn", Def::binary(Jacobi(C, N)))
        .def(
            "nc",
            // nc(z | m) is 0 at the poles of cn(z | m), where 1/cn(z | m) is undefined.
            // cn(z | m) has no poles for real z and m, so 1/cn(z | m) is used for them,
            // which shares the evaluation with cn(z | m). The same is true for nd and ns.
            Def::recip_of_binary(Jacobi(C, N)).with_complex_body(Expr::binary(
                Jacobi(N, C),
                Expr::var("#0"),
                Expr::var("#1"),
            )),
        )
        .def("cs", Def::binary(Jacobi(C, S)))
        .def("dc", Def::binary(Jacobi(D, C)))
        .def("dn", Def::binary(Jacobi(D, N)))
        .def(
            "nd",
            Def::recip_of_binary(Jacobi(D, N)).with_complex_body(Expr::binary(
                Jacobi(N, D),
                Expr::var("#0"),
                Expr::var("#1"),
            )),
        )
        .def("ds", Def::binary(Jacobi(D, S)))
        .def("sc", Def::binary(Jacobi(S, C)))
        .def("sd", Def::binary(Jacobi(S, D)))
        .def("sn", Def::binary(Jacobi(S, N)))
        .def(
            "ns",
            Def::recip_of_binary(Jacobi(S, N)).with_complex_body(Expr::binary(
                Jacobi(N, S),
                Expr::var("#0"),
                Expr::var("#1"),
            )),
        )
        .def(
            "W",
            Def::Function {
                arity: 1,
                associativity: Associativity::None,
                body: { Expr::binary(LambertW, Expr::zero(), Expr::var("#0")) },
                complex_body: None,
            },
        )
        .def("W", Def::binary(LambertW))
        .def("lcm", Def::binary(Lcm).left_associative())
        .def("<=", Def::binary(Le))
        .def("log", Def::binary(Log))
        .def("<", Def::binary(Lt))
        .def("max", Def::binary(Max).left_associative())
        .def("min", Def::binary(Min).left_associative())
        .def("mod", Def::binary(Mod))
        .def("*", Def::binary(Mul))
        .def("||", Def::binary(Or))
        .def("psi", Def::binary(PolyGamma))
        .def("ψ", Def::binary(PolyGamma))
        .def("Li", Def::binary(PolyLog))
        .def("^", Def::binary(Pow))
        .def("^^", Def::binary(PowRational))
        .def("largest", Def::binary(RankedMax))
        .def("smallest", Def::binary(RankedMin))
        .def("root", Def::binary(Root))
        .def("-", Def::binary(Sub))
        .def("Beta", Def::ternary(BetaInc))
        .def("Β", Def::ternary(BetaInc))
        .def("I", Def::ternary(BetaIncRegularized))
        .def("Pi", Def::ternary(EllipticPiInc))
        .def("Π", Def::ternary(EllipticPiInc))
        .def(
            "if",
            Def::Function {
                arity: 2,
                associativity: Associativity::None,
                body: {
                    Expr::ternary(
                        IfThenElse,
                        Expr::unary(Boole, Expr::var("#0")),
                        Expr::var("#1"),
                        Expr::undefined(),
                    )
                },
                complex_body: None,
            },
        )
        .def(
            "if",
            Def::Function {
                arity: 3,
                associativity: Associativity::Right,
                body: {
                    Expr::ternary(
                        IfThenElse,
                        Expr::unary(Boole, Expr::var("#0")),
                        Expr::var("#1"),
                        Expr::var("#2"),
                    )
                },
                complex_body: None,
            },
        )
        .def("I⁻¹", Def::ternary(InverseBetaIncRegularized))
}

impl Context {
    /// Returns the context with the builtin definitions.
    pub fn builtin() -> &'static Self {
        BUILTIN_CONTEXT.with(|ctx| *ctx)
    }

    /// Precondition: `name` is a function symbol.
    pub fn apply(&self, name: &str, mut args: Vec<Expr>) -> Expr {
        for d in self.defs.get(name).unwrap() {
            match *d {
                Def::Function { arity, .. } if args.len() == arity => {
                    return d.apply(args);
                }
                Def::Function {
                    arity,
                    associativity: Associativity::Left,
                    ..
                } if args.len() > arity => {
                    let rest = args.split_off(args.len() - (arity - 1));
                    let mut args = vec![self.apply(name, args)];
                    args.extend(rest);
                    return d.apply(args);
                }
                Def::Function {
                    arity,
                    associativity: Associativity::Right,
                    ..
                } if args.len() > arity => {
                    let rest = args.split_off(arity - 1);
                    args.push(self.apply(name, rest));
                    return d.apply(args);
                }
                _ => (),
            }
        }
        Expr::error()
    }

    pub fn get_constant(&self, name: &str) -> Option<Expr> {
        for d in self.defs.get(name)? {
            if let Def::Constant { body } = d {
                return Some(body.clone());
            }
        }
        None
    }

    pub fn has(&self, name: &str) -> bool {
        self.defs.contains_key(name)
    }

    pub fn is_function(&self, name: &str) -> bool {
        self.defs
            .get(name)
            .is_some_and(|defs| defs.iter().any(|d| matches!(d, Def::Function { .. })))
    }

    pub fn is_function_of_arity(&self, name: &str, arity: usize) -> bool {
        self.defs.get(name).is_some_and(|defs| {
            defs.iter()
                .any(|d| matches!(d, Def::Function { arity: a, .. } if *a == arity))
        })
    }
}

#[derive(Clone)]
pub struct InputWithContext<'a> {
    pub source: &'a str,
    pub context_stack: &'a [&'a Context],
    pub source_range: Range<usize>,
    pub memo: &'a ParseMemo<'a>,
}

impl<'a> InputWithContext<'a> {
    pub fn new(source: &'a str, context_stack: &'a [&'a Context], memo: &'a ParseMemo<'a>) -> Self {
        Self {
            source,
            context_stack,
            source_range: 0..source.len(),
            memo,
        }
    }
}

impl<'a> Compare<&str> for InputWithContext<'a> {
    fn compare(&self, t: &str) -> CompareResult {
        self.source.compare(t)
    }

    fn compare_no_case(&self, t: &str) -> CompareResult {
        self.source.compare_no_case(t)
    }
}

impl<'a> Input for InputWithContext<'a> {
    type Item = char;
    type Iter = Chars<'a>;
    type IterIndices = CharIndices<'a>;

    fn input_len(&self) -> usize {
        self.source.input_len()
    }

    fn take(&self, count: usize) -> Self {
        let start = self.source_range.start;
        let end = self.source_range.start + count;
        InputWithContext {
            source: self.source.take(count),
            source_range: start..end,
            ..*self
        }
    }

    fn take_from(&self, index: usize) -> Self {
        let start = self.source_range.start + index;
        let end = self.source_range.end;
        InputWithContext {
            source: self.source.take_from(index),
            source_range: start..end,
            ..*self
        }
    }

    fn take_split(&self, count: usize) -> (Self, Self) {
        // Beware the order.
        let (suffix, prefix) = self.source.take_split(count);
        let start = self.source_range.start;
        let mid = self.source_range.start + count;
        let end = self.source_range.end;
        (
            InputWithContext {
                source: suffix,
                source_range: mid..end,
                ..*self
            },
            InputWithContext {
                source: prefix,
                source_range: start..mid,
                ..*self
            },
        )
    }

    fn position<P>(&self, predicate: P) -> Option<usize>
    where
        P: Fn(Self::Item) -> bool,
    {
        self.source.position(predicate)
    }

    fn iter_elements(&self) -> Self::Iter {
        self.source.iter_elements()
    }

    fn iter_indices(&self) -> Self::IterIndices {
        self.source.iter_indices()
    }

    fn slice_index(&self, count: usize) -> Result<usize, Needed> {
        self.source.slice_index(count)
    }
}

impl<'a> Offset for InputWithContext<'a> {
    fn offset(&self, second: &Self) -> usize {
        self.source.offset(second.source)
    }
}

impl<'a> PartialEq for InputWithContext<'a> {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source
    }
}
