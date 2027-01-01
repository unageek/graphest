use crate::{
    ast::{
        BinaryComplexOp, BinaryOp, ComplexPart, Expr, NaryOp, QuaternaryComplexOp, QuaternaryOp,
        SenaryComplexOp, TernaryComplexOp, TernaryOp, UnaryOp, UndefinedDomain, ValueType,
    },
    binary, constant,
    context::{Context, Def, VarProps},
    nary, nullary,
    parse::parse_expr,
    quaternary,
    real::Real,
    ternary, unary,
    vars::VarSet,
    visit::{
        expand_boole, normalize_relational_exprs, parametrize, pre_transform, simplify,
        strip_source_ranges, substitute, traverse_expr_mut, VisitCache, VisitMut,
    },
};
use inari::{interval, DecInterval, Decoration};
use itertools::Itertools;
use std::collections::HashMap;

/// Replaces each complex-valued expression with (Complex x y), where x and y are real-valued,
/// and the magnitude of each complex-valued expression with a real-valued one; see [`Self::abs`].
///
/// Precondition: [`pre_transform`] has been applied to the expression.
///
/// [`pre_transform`]: pre_transform()
#[derive(Clone)]
pub(crate) struct ExpandComplexFunctions {
    ctx: Context,
    unary_ops: HashMap<UnaryOp, Expr>,          // f(z)
    abs_unary_ops: HashMap<UnaryOp, Expr>,      // |f(z)|
    recip_unary_ops: HashMap<UnaryOp, Expr>,    // 1/f(z)
    unary_of_recip_ops: HashMap<UnaryOp, Expr>, // f(1/z)
    real_pow: Expr,                             // z^a /; a ∈ ℝ
    sqr: Expr,                                  // z^2
    cache: VisitCache,
}

impl ExpandComplexFunctions {
    fn new() -> Self {
        Self {
            ctx: Context::new()
                .def(
                    ["u"],
                    Def::var(
                        "u",
                        VarProps {
                            totally_defined: true,
                            ty: ValueType::Real,
                            ..Default::default()
                        },
                    ),
                )
                .def(["complex"], Def::binary(BinaryOp::Complex))
                .def(["hypot"], Def::binary(BinaryOp::Hypot)),
            unary_ops: HashMap::new(),
            abs_unary_ops: HashMap::new(),
            recip_unary_ops: HashMap::new(),
            unary_of_recip_ops: HashMap::new(),
            real_pow: Expr::default(),
            sqr: Expr::default(),
            cache: VisitCache::default(),
        }
    }

    fn def_unary(&mut self, op: UnaryOp, body: &str) {
        let e = self.make_def(&["x", "y"], body);
        self.unary_ops.insert(op, e);
    }

    fn def_abs_unary(&mut self, op: UnaryOp, body: &str) {
        let e = self.make_def(&["x", "y"], body);
        self.abs_unary_ops.insert(op, e);
    }

    fn def_recip_unary(&mut self, op: UnaryOp, body: &str) {
        let e = self.make_def(&["x", "y"], body);
        self.recip_unary_ops.insert(op, e);
    }

    fn def_unary_of_recip(&mut self, op: UnaryOp, body: &str) {
        let e = self.make_def(&["x", "y"], body);
        self.unary_of_recip_ops.insert(op, e);
    }

    fn make_def(&mut self, params: &[&str], body: &str) -> Expr {
        let mut e = parse_expr(body, &[Context::builtin(), &self.ctx]).unwrap();
        strip_source_ranges(&mut e);
        pre_transform(&mut e);
        normalize_relational_exprs(&mut e);
        expand_boole(&mut e);
        self.visit_expr_mut(&mut e);
        // Later definitions change the results of visiting the nodes visited here.
        self.cache.clear();
        simplify(&mut e);
        parametrize(&mut e, params);
        e
    }
}

impl Default for ExpandComplexFunctions {
    fn default() -> Self {
        thread_local! {
            // Building the definitions is costly.
            static DEFAULT: ExpandComplexFunctions = ExpandComplexFunctions::with_definitions();
        }
        DEFAULT.with(ExpandComplexFunctions::clone)
    }
}

impl ExpandComplexFunctions {
    fn with_definitions() -> Self {
        use {BinaryOp::*, TernaryOp::*, UnaryOp::*};

        let mut v = Self::new();
        // Some of the definitions may depend on previous ones.

        // `complex(x, y)` is used instead of `x + i y` to prevent a redundant term 0 y
        // from being added to the real part.
        v.real_pow = v.make_def(
            &["x", "y", "u"],
            "if(x = 0 ∧ y = 0 ∧ u > 0, 0, complex(exp(u log(hypot(x, y))) cos(u atan2(y, x)), exp(u log(hypot(x, y))) sin(u atan2(y, x))))",
        );
        v.sqr = v.make_def(&["x", "y"], "x^2 - y^2 + 2 i x y");
        v.def_unary(Abs, "hypot(x, y)");
        v.def_unary(Cos, "cos(x) cosh(y) - i sin(x) sinh(y)");
        v.def_unary(Cosh, "cosh(x) cos(y) + i sinh(x) sin(y)");
        v.def_unary(Exp, "exp(x) cos(y) + i exp(x) sin(y)");
        v.def_unary(Sin, "sin(x) cosh(y) + i cos(x) sinh(y)");
        v.def_unary(Sinh, "sinh(x) cos(y) + i cosh(x) sin(y)");

        let [x, y, sinh_x, cos_y, sin_y] =
            ["x", "y", "sinh(x)", "cos(y)", "sin(y)"].map(|body| v.make_def(&["x", "y"], body));

        let parts = |f| {
            let part = |part| Expr::binary(Part2(part, f), x.clone(), y.clone());
            Expr::binary(Complex, part(ComplexPart::Re), part(ComplexPart::Im))
        };
        v.unary_ops.extend([
            (Acosh, parts(BinaryComplexOp::Acosh)),
            (AiryAi, parts(BinaryComplexOp::AiryAi)),
            (AiryAiPrime, parts(BinaryComplexOp::AiryAiPrime)),
            (AiryBi, parts(BinaryComplexOp::AiryBi)),
            (AiryBiPrime, parts(BinaryComplexOp::AiryBiPrime)),
            (Asinh, parts(BinaryComplexOp::Asinh)),
            (Atanh, parts(BinaryComplexOp::Atanh)),
            (Chi, parts(BinaryComplexOp::Chi)),
            (Ci, parts(BinaryComplexOp::Ci)),
            (Ei, parts(BinaryComplexOp::Ei)),
            (EllipticE, parts(BinaryComplexOp::EllipticE)),
            (EllipticK, parts(BinaryComplexOp::EllipticK)),
            (Erf, parts(BinaryComplexOp::Erf)),
            (Erfc, parts(BinaryComplexOp::Erfc)),
            (FresnelC, parts(BinaryComplexOp::FresnelC)),
            (FresnelS, parts(BinaryComplexOp::FresnelS)),
            (Gamma, parts(BinaryComplexOp::Gamma)),
            (Li, parts(BinaryComplexOp::Li)),
            (LnGamma, parts(BinaryComplexOp::LnGamma)),
            (Shi, parts(BinaryComplexOp::Shi)),
            (Sinc, parts(BinaryComplexOp::Sinc)),
            (Sqrt, parts(BinaryComplexOp::Sqrt)),
            (
                UndefinedFor(UndefinedDomain::AT_0),
                parts(BinaryComplexOp::UndefinedAt0),
            ),
        ]);
        v.def_unary(Asin, "-i sinh⁻¹(i (x + i y))");
        v.def_unary(Acos, "π/2 - sin⁻¹(x + i y)");
        v.def_unary(Atan, "-i tanh⁻¹(i (x + i y))");
        v.def_unary(Digamma, "ψ(0, x + i y)");
        v.def_unary(Erfi, "-i erf(i (x + i y))");
        v.def_unary(Si, "-i Shi(i (x + i y))");

        // The parts of 1/z are enclosed independently, thus f(u + i v), where u + i v is
        // the expansion of 1/z, is enclosed by a wider range than f(1/z) evaluated from z.
        v.unary_of_recip_ops.extend([
            (Acosh, parts(BinaryComplexOp::Asech)),
            (Asinh, parts(BinaryComplexOp::Acsch)),
            (Atanh, parts(BinaryComplexOp::Acoth)),
        ]);
        v.def_unary_of_recip(Asin, "i sinh⁻¹(1 / (i (x + i y)))");
        v.def_unary_of_recip(Acos, "π/2 - sin⁻¹(1 / (x + i y))");
        v.def_unary_of_recip(Atan, "i tanh⁻¹(1 / (i (x + i y)))");

        let hyperbolic_part =
            |part, f| Expr::ternary(Part3(part, f), sinh_x.clone(), cos_y.clone(), sin_y.clone());
        let hyperbolic = |f| {
            let part = |part| hyperbolic_part(part, f);
            Expr::binary(Complex, part(ComplexPart::Re), part(ComplexPart::Im))
        };
        v.unary_ops.extend([
            (Coth, hyperbolic(TernaryComplexOp::Coth)),
            (Tanh, hyperbolic(TernaryComplexOp::Tanh)),
        ]);
        v.def_unary(Cot, "i coth(i (x + i y))");
        v.def_unary(Tan, "-i tanh(i (x + i y))");

        // |cos(x + i y)|^2 = cos(x)^2 + sinh(y)^2, and so on, in which x and y occur once each,
        // whereas they occur twice in the parts.
        v.def_abs_unary(Cos, "hypot(cos(x), sinh(y))");
        v.def_abs_unary(Cosh, "hypot(sinh(x), cos(y))");
        v.def_abs_unary(Sin, "hypot(sin(x), sinh(y))");
        v.def_abs_unary(Sinh, "hypot(sinh(x), sin(y))");

        // Over a region containing a pole, the ranges of both parts of f contain 0,
        // thus |f| computed from them would be enclosed by [0, ∞].
        let abs = |f| Expr::binary(Part2(ComplexPart::Abs, f), x.clone(), y.clone());
        let abs_hyperbolic = |f| hyperbolic_part(ComplexPart::Abs, f);
        v.abs_unary_ops.extend([
            (AiryAi, abs(BinaryComplexOp::AiryAi)),
            (AiryAiPrime, abs(BinaryComplexOp::AiryAiPrime)),
            (AiryBi, abs(BinaryComplexOp::AiryBi)),
            (AiryBiPrime, abs(BinaryComplexOp::AiryBiPrime)),
            (Coth, abs_hyperbolic(TernaryComplexOp::Coth)),
            (Gamma, abs(BinaryComplexOp::Gamma)),
            (Tanh, abs_hyperbolic(TernaryComplexOp::Tanh)),
        ]);
        v.def_abs_unary(Cot, "|coth(i (x + i y))|");
        v.def_abs_unary(Digamma, "|ψ(0, x + i y)|");
        v.def_abs_unary(Tan, "|tanh(i (x + i y))|");

        // If 1/f(z) were computed from enclosures of Re(f(z)) and Im(f(z)), it would be unbounded
        // whenever both of them contain 0, which can happen even if |f(z)| is large.
        // The expressions below enclose the parts of 1/f(z) directly.
        v.recip_unary_ops.extend([
            (Cosh, hyperbolic(TernaryComplexOp::Sech)),
            (Gamma, parts(BinaryComplexOp::RecipGamma)),
            (Sinh, hyperbolic(TernaryComplexOp::Csch)),
        ]);
        v.def_recip_unary(Cos, "1 / cosh(i (x + i y))");
        v.def_recip_unary(Sin, "i / sinh(i (x + i y))");

        v
    }
}

impl VisitMut for ExpandComplexFunctions {
    fn cache(&mut self) -> &mut VisitCache {
        &mut self.cache
    }

    fn visit(&mut self, e: &mut Expr) {
        match &*e {
            unary!(UnaryOp::Abs, z) if z.ty == ValueType::Complex => {
                *e = self.abs(z.clone());
            }
            unary!(op, x)
                if let Some((template, mut z)) = self
                    .unary_of_recip_ops
                    .get(op)
                    .zip(reciprocal_of_complex(x)) =>
            {
                // f(1/z) → g(z), where g is defined in `unary_of_recip_ops`.
                let template = template.clone();
                self.visit_expr_mut(&mut z);
                let (x, y) = complex_parts(&z);
                *e = instantiate(&template, vec![x, y]);
            }
            binary!(BinaryOp::Pow, f @ binary!(BinaryOp::Jacobi(p, q), z, m), constant!(a))
                if f.ty == ValueType::Complex
                    && Self::integer_power(a).is_some_and(|(n, _)| n < 0) =>
            {
                // pq(z | m)^n /; n < 0 → UndefinedFor(At0)(qp(z | m))^(-n)
                let recip = Expr::unary(
                    UnaryOp::UndefinedFor(UndefinedDomain::AT_0),
                    Expr::binary(BinaryOp::Jacobi(*q, *p), z.clone(), m.clone()),
                );
                *e = Expr::binary(BinaryOp::Pow, recip, Expr::constant(-a.clone()));
                self.visit_expr_mut(e);
            }
            binary!(BinaryOp::Pow, unary!(op, z), constant!(a))
                if z.ty == ValueType::Complex
                    && self.recip_unary_ops.contains_key(op)
                    && Self::integer_power(a).is_some_and(|(n, _)| n < 0) =>
            {
                // f(z)^n → (1/f(z))^(-n)
                let (op, a) = (*op, a.clone());
                let mut z = z.clone();
                self.visit_expr_mut(&mut z);
                let (x, y) = complex_parts(&z);
                let recip = instantiate(&self.recip_unary_ops[&op], vec![x, y]);
                *e = Expr::binary(BinaryOp::Pow, recip, Expr::constant(-a));
                self.expand(e);
            }
            _ if let Some(f) = via_exp_and_ln(e) => {
                *e = f;
                self.visit_expr_mut(e);
            }
            _ => {
                traverse_expr_mut(self, e);
                self.expand(e);
            }
        }
    }
}

/// Returns `template` with its parameters replaced with `args`; see [`parametrize`].
fn instantiate(template: &Expr, args: Vec<Expr>) -> Expr {
    let mut e = template.clone();
    substitute(&mut e, &args);
    e
}

/// Returns the reciprocal of z, which has been expanded.
fn expanded_reciprocal(z: Expr) -> Expr {
    use BinaryOp::*;
    // 1 / (x + i y) = f(x, y) - i f(y, x), where f is `ReRecip`.
    let (x, y) = complex_parts(&z);
    Expr::binary(
        Complex,
        Expr::binary(ReRecip, x.clone(), y.clone()),
        -Expr::binary(ReRecip, y, x),
    )
}

/// Returns `true` if `e`, which has not been expanded, can have poles or other points
/// around which both parts of it can be 0 while its absolute value tends to ∞.
/// Π(n | m) is left out, since the enclosure of |Π(n | m)| is itself loose around n = 1.
fn can_have_poles(e: &Expr) -> bool {
    use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
    e.ty == ValueType::Complex
        && !e.constant
        && match e {
            unary!(Conj, z) => can_have_poles(z),
            unary!(Cot | Coth | Digamma | Gamma | Tan | Tanh, _) => true,
            binary!(
                BesselI
                    | BesselJ
                    | BesselK
                    | BesselY
                    | Beta
                    | ExpIntegralE
                    | GammaInc
                    | GammaIncLower
                    | GammaIncLowerRegularized
                    | GammaIncRegularized
                    | HurwitzZeta
                    | Jacobi(_, _)
                    | PolyGamma
                    | PolyLog,
                _,
                _
            ) => true,
            binary!(Intersect, z, w) => can_have_poles(z) || can_have_poles(w),
            binary!(Log, b, _) => !b.constant,
            binary!(Pow, z, w) => can_have_poles(z) || !z.constant && !w.is_certainly_positive(),
            ternary!(BetaInc | BetaIncRegularized, _, _, _) => true,
            ternary!(IfThenElse, _, z, w) => can_have_poles(z) || can_have_poles(w),
            nary!(Plus | Times, zs) => zs.iter().any(can_have_poles),
            _ => false,
        }
}

/// Returns log(|z|) + i arg(z), where z has not been expanded.
fn complex_ln(z: &Expr) -> Expr {
    use UnaryOp::*;
    let f = |op| Expr::unary(op, z.clone());
    Expr::binary(BinaryOp::Complex, Expr::unary(Ln, f(Abs)), f(Arg))
}

/// Returns the real and imaginary parts of `e`, which has been expanded.
fn complex_parts(e: &Expr) -> (Expr, Expr) {
    match e {
        binary!(BinaryOp::Complex, x, y) => (x.clone(), y.clone()),
        _ => {
            assert_eq!(e.ty, ValueType::Real);
            (e.clone(), Expr::zero())
        }
    }
}

/// Returns `true` if `x` and `y` are certainly defined at the same points because each of them
/// is a part of f(z) for the same f and z, except for totally defined terms and factors.
fn have_same_domain(x: &Expr, y: &Expr) -> bool {
    use {BinaryOp::*, NaryOp::*, QuaternaryOp::*, TernaryOp::*};
    let [x, y] = [x, y].map(|mut e| {
        while let nary!(Plus | Times, xs) = e {
            match xs.iter().filter(|x| !x.totally_defined).exactly_one() {
                Ok(x) => e = x,
                _ => break,
            }
        }
        e
    });
    let same_function = match (x, y) {
        (binary!(Part2(_, f), _, _), binary!(Part2(_, g), _, _)) => f == g,
        (ternary!(Part3(_, f), _, _, _), ternary!(Part3(_, g), _, _, _)) => f == g,
        (quaternary!(Part4(_, f), _, _, _, _), quaternary!(Part4(_, g), _, _, _, _)) => f == g,
        (nary!(Part6(_, f), _), nary!(Part6(_, g), _)) => f == g,
        _ => false,
    };
    same_function && x.children().eq(y.children())
}

/// Returns `part` of `op`(z, w), where z and w have been expanded.
pub(super) fn quaternary_from_complex(part: ComplexPart, op: BinaryOp, z: &Expr, w: &Expr) -> Expr {
    use BinaryOp::*;
    let f = match op {
        BesselI => QuaternaryComplexOp::BesselI,
        BesselJ => QuaternaryComplexOp::BesselJ,
        BesselK => QuaternaryComplexOp::BesselK,
        BesselY => QuaternaryComplexOp::BesselY,
        Beta => QuaternaryComplexOp::Beta,
        EllipticEInc => QuaternaryComplexOp::EllipticEInc,
        EllipticFInc => QuaternaryComplexOp::EllipticFInc,
        EllipticPi => QuaternaryComplexOp::EllipticPi,
        ExpIntegralE => QuaternaryComplexOp::ExpIntegralE,
        GammaInc => QuaternaryComplexOp::GammaInc,
        GammaIncLower => QuaternaryComplexOp::GammaIncLower,
        GammaIncLowerRegularized => QuaternaryComplexOp::GammaIncLowerRegularized,
        GammaIncRegularized => QuaternaryComplexOp::GammaIncRegularized,
        HurwitzZeta => QuaternaryComplexOp::HurwitzZeta,
        Jacobi(p, q) => QuaternaryComplexOp::Jacobi(p, q),
        PolyLog => QuaternaryComplexOp::PolyLog,
        _ => unreachable!(),
    };
    let (x, y) = complex_parts(z);
    let (u, v) = complex_parts(w);
    Expr::quaternary(QuaternaryOp::Part4(part, f), x, y, u, v)
}

/// Returns z if `e` is 1/z, where z is complex.
fn reciprocal_of_complex(e: &Expr) -> Option<Expr> {
    use {BinaryOp::*, NaryOp::*};
    match e {
        binary!(Pow, z, constant!(a)) if z.ty == ValueType::Complex => match a.to_f64() {
            Some(-1.0) => Some(z.clone()),
            // z^(-1/2) = 1/√z
            Some(-0.5) => Some(Expr::binary(Pow, z.clone(), Expr::constant(-a.clone()))),
            _ => None,
        },
        nary!(Times, xs) => match &xs[..] {
            [constant!(a), x] if a.to_f64() == Some(1.0) => reciprocal_of_complex(x),
            _ => None,
        },
        _ => None,
    }
}

/// Returns `part` of `op`(x, y, z), where `args` is (x, y, z), which have been expanded.
fn senary_from_complex(part: ComplexPart, op: TernaryOp, args: [&Expr; 3]) -> Expr {
    use TernaryOp::*;
    let f = match op {
        BetaInc => SenaryComplexOp::BetaInc,
        BetaIncRegularized => SenaryComplexOp::BetaIncRegularized,
        EllipticPiInc => SenaryComplexOp::EllipticPiInc,
        _ => unreachable!(),
    };
    let xs = args.into_iter().flat_map(|z| {
        let (x, y) = complex_parts(z);
        [x, y]
    });
    Expr::nary(NaryOp::Part6(part, f), xs.collect())
}

/// Returns `part` of `op`(k, z), where k is real, and k and z have been expanded.
fn ternary_from_complex(part: ComplexPart, op: BinaryOp, k: &Expr, z: &Expr) -> Expr {
    use BinaryOp::*;
    let f = match op {
        LambertW => TernaryComplexOp::LambertW,
        PolyGamma => TernaryComplexOp::PolyGamma,
        _ => unreachable!(),
    };
    let (x, y) = complex_parts(z);
    Expr::ternary(TernaryOp::Part3(part, f), k.clone(), x, y)
}

/// Returns `e` in terms of exp, log(|z|), and arg(z) if it is complex-valued log(z) or log_b(z),
/// or z^w for complex w. `e` must not have been expanded.
fn via_exp_and_ln(e: &Expr) -> Option<Expr> {
    use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
    match e {
        unary!(Ln, z) if e.ty == ValueType::Complex => Some(complex_ln(z)),
        binary!(Log, b, z) if e.ty == ValueType::Complex => Some(complex_ln(z) / complex_ln(b)),
        binary!(Pow, z, w) if w.ty == ValueType::Complex => {
            // z^w → if(|z| = 0 ∧ Re(w) > 0, 0, exp(w log(z))). Near a pole of z, the enclosures
            // of Re(z) and Im(z) can both contain 0, but that of |z| doesn't.
            let is_zero = Expr::nary(
                MinN,
                vec![
                    Expr::unary(BooleEqZero, Expr::unary(Abs, z.clone())),
                    Expr::unary(BooleLtZero, -Expr::unary(Re, w.clone())),
                ],
            );
            let exp = Expr::unary(Exp, w.clone() * complex_ln(z));
            Some(Expr::ternary(IfThenElse, is_zero, Expr::zero(), exp))
        }
        _ => None,
    }
}

impl ExpandComplexFunctions {
    /// The maximum n for which z^n is expanded only via products; see [`Self::integer_power`].
    const MAX_SMALL_EXPONENT: i32 = 4;

    /// Returns (n, `log`) if a is an integer n ≠ 0, where z^n is expanded via products,
    /// and `log` is whether they are intersected with the expansion via log(z).
    ///
    /// The products have no branch cut, unlike log(z), which keeps the signs of the parts
    /// for large |z|, and for n < 0, stays defined near z = 0, where the products underflow.
    /// The expansion via log(z) is omitted for n = -1 and 1 ≤ n ≤ [`Self::MAX_SMALL_EXPONENT`]
    /// to keep these common powers cheap.
    fn integer_power(a: &Real) -> Option<(i32, bool)> {
        let q = a.rational().filter(|q| q.is_integer())?;
        let n = q.numer().to_i32().filter(|&n| n != 0)?;
        Some((n, n != -1 && !(1..=Self::MAX_SMALL_EXPONENT).contains(&n)))
    }

    /// Returns a copy of `e` expanded and simplified.
    pub(crate) fn expanded(&mut self, e: &Expr) -> Expr {
        let mut e = e.clone();
        self.visit_expr_mut(&mut e);
        simplify(&mut e);
        e
    }

    /// Returns |z| expanded, where z has not been expanded.
    ///
    /// |z| is transformed recursively before z is expanded, since the real and imaginary parts
    /// of an expression are enclosed independently, and are wide where its arguments vary widely.
    /// The transformed expressions are undefined exactly where the original ones are.
    fn abs(&mut self, mut z: Expr) -> Expr {
        use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
        let is_positive_constant = |e: &Expr| {
            matches!(e, constant!(_) | nullary!(_))
                && e.eval()
                    .is_some_and(|a| a.interval_set().iter().all(|a| a.x.inf() > 0.0))
        };
        if z.ty != ValueType::Complex {
            self.visit_expr_mut(&mut z);
            return Expr::unary(Abs, z);
        }
        let has_coords = z.vars.intersects(VarSet::X | VarSet::Y);
        // Returns x + [−y, y], which contains |z + w| for x = |z| and y = |w|.
        let plus_minus = |x: Expr, y: Expr| {
            // Even if |z| and |w| are continuous, |z + w| can jump, e.g., on a branch cut of z.
            // The decoration `Def` keeps the result from being decorated as continuous.
            let unit = DecInterval::set_dec(interval!(-1.0, 1.0).unwrap(), Decoration::Def);
            x + Expr::constant(unit.into()) * y
        };
        let mut e = match &z {
            unary!(Conj, z) => {
                // |conj(z)| → |z|
                self.abs(z.clone())
            }
            unary!(Exp, z) => {
                // |exp(z)| → exp(Re(z))
                Expr::unary(Exp, self.re(z.clone()))
            }
            unary!(Sign, z) => {
                // |sgn(z)| → sgn(|z|)
                Expr::unary(Sign, self.abs(z.clone()))
            }
            unary!(op, z) if self.abs_unary_ops.contains_key(op) => {
                // |f(x + i y)| → g(x, y), where g is defined in `abs_unary_ops`.
                let op = *op;
                let mut z = z.clone();
                self.visit_expr_mut(&mut z);
                let (x, y) = complex_parts(&z);
                instantiate(&self.abs_unary_ops[&op], vec![x, y])
            }
            binary!(Intersect, z, w) => {
                // |intersect(z, w)| → intersect(|z|, |w|)
                Expr::binary(Intersect, self.abs(z.clone()), self.abs(w.clone()))
            }
            binary!(op @ (BesselI | BesselJ | BesselK | BesselY | Beta | EllipticEInc | EllipticFInc | EllipticPi | ExpIntegralE | GammaInc | GammaIncLower | GammaIncLowerRegularized | GammaIncRegularized | HurwitzZeta | Jacobi(_, _) | PolyLog), z, m) =>
            {
                // |f(z | m)| → Part4(Abs, f)(Re(z), Im(z), Re(m), Im(m))
                let mut z = z.clone();
                let mut m = m.clone();
                self.visit_expr_mut(&mut z);
                self.visit_expr_mut(&mut m);
                quaternary_from_complex(ComplexPart::Abs, *op, &z, &m)
            }
            binary!(PolyGamma, n, z) => {
                // |ψ(n, z)| → Part3(Abs, ψ)(n, Re(z), Im(z))
                let mut n = n.clone();
                let mut z = z.clone();
                self.visit_expr_mut(&mut n);
                self.visit_expr_mut(&mut z);
                ternary_from_complex(ComplexPart::Abs, PolyGamma, &n, &z)
            }
            binary!(Pow, z, w) if w.ty == ValueType::Real => {
                // |z^w| /; w ∈ ℝ → |z|^w, which is undefined at z = 0 with w ≤ 0, as z^w is.
                // Near z = 0, either part of z^w with w < 0 can be 0,
                // thus |z^w| is enclosed by [0, ∞], whereas |z|^w is tight.
                let mut w = w.clone();
                self.visit_expr_mut(&mut w);
                Expr::binary(Pow, self.abs(z.clone()), w)
            }
            binary!(Pow, a, z) if is_positive_constant(a) => {
                // |a^z| /; a > 0 → a^Re(z)
                Expr::binary(Pow, a.clone(), self.re(z.clone()))
            }
            ternary!(op @ (BetaInc | BetaIncRegularized | EllipticPiInc), x, y, z) => {
                // |f(x, y, z)| → Part6(Abs, f)(Re(x), Im(x), Re(y), Im(y), Re(z), Im(z))
                let mut args = [x.clone(), y.clone(), z.clone()];
                for arg in &mut args {
                    self.visit_expr_mut(arg);
                }
                senary_from_complex(ComplexPart::Abs, *op, args.each_ref())
            }
            ternary!(IfThenElse, c, z, w) => {
                // |if(c, z, w)| → if(c, |z|, |w|)
                let mut c = c.clone();
                self.visit_expr_mut(&mut c);
                Expr::ternary(IfThenElse, c, self.abs(z.clone()), self.abs(w.clone()))
            }
            nary!(Plus, zs)
                if !has_coords
                    && zs.iter().any(|z| z.constant)
                    && zs.iter().any(|z| !z.constant) =>
            {
                // |v + c| → intersect(hypot(Re(v + c), Im(v + c)),
                //   intersect(|v| + [−|c|, |c|], |c| + [−|v|, |v|])),
                // where c is the sum of the constant terms. The bound [||v| − |c||, |v| + |c|]
                // keeps |v + c| away from 0 where |v| dominates |c|, e.g., over the large blocks
                // of the parameters, or where |c| dominates |v|, e.g., |1 + 0.9 exp(i t)|.
                // The rule applies only if v has neither x nor y, since within the image,
                // the bound rarely helps but adds cost.
                let (cs, vs): (Vec<_>, Vec<_>) = zs.iter().cloned().partition(|z| z.constant);
                let abs_v = self.abs(Expr::sum(vs));
                let abs_c = self.abs(Expr::sum(cs));
                let bound = Expr::binary(
                    Intersect,
                    plus_minus(abs_v.clone(), abs_c.clone()),
                    plus_minus(abs_c, abs_v),
                );
                Expr::binary(Intersect, self.abs_from_parts(z), bound)
            }
            nary!(Plus, zs) if zs.iter().any(can_have_poles) => {
                // |z + w| → intersect(hypot(Re(z + w), Im(z + w)), |z| + [−|w|, |w|])
                // for each term z that can have poles, where w is the sum of the other terms.
                // Near a pole of z, both parts of z + w can be 0, but |z| dominates |w|.
                // |w| is computed from Re(w) and Im(w), since applying this rule to w as well
                // would take time exponential in the number of terms that can have poles.
                let mut e = self.abs_from_parts(z.clone());
                for (i, z) in zs.iter().enumerate().filter(|(_, z)| can_have_poles(z)) {
                    let w = Expr::sum([&zs[..i], &zs[i + 1..]].concat());
                    let bound = plus_minus(self.abs(z.clone()), self.abs_from_parts(w));
                    e = Expr::binary(Intersect, e, bound);
                }
                e
            }
            nary!(Times, zs) => {
                // |z₁ … zₙ| → |z₁| … |zₙ|, which is never wider than |z₁ … zₙ|
                // given the same enclosures of the zᵢ, unless some |zᵢ| exceeds f64::MAX.
                Expr::product(zs.iter().map(|z| self.abs(z.clone())).collect())
            }
            _ if let Some(z) = via_exp_and_ln(&z) => self.abs(z),
            _ => self.abs_from_parts(z),
        };
        self.expand(&mut e);
        e
    }

    /// Returns hypot(Re(z), Im(z)) expanded, where z has not been expanded.
    fn abs_from_parts(&mut self, mut z: Expr) -> Expr {
        self.visit_expr_mut(&mut z);
        let mut e = Expr::unary(UnaryOp::Abs, z);
        self.expand(&mut e);
        e
    }

    /// Returns Re(z) expanded, where z has not been expanded.
    fn re(&mut self, mut z: Expr) -> Expr {
        self.visit_expr_mut(&mut z);
        let mut e = Expr::unary(UnaryOp::Re, z);
        self.expand(&mut e);
        e
    }

    /// Returns z^a expanded via log(z), where z has been expanded and a is real.
    fn real_power_via_log(&self, z: Expr, a: Expr) -> Expr {
        let (x, y) = complex_parts(&z);
        instantiate(&self.real_pow, vec![x, y, a])
    }

    /// Returns z^2, where z has been expanded.
    fn square(&self, z: Expr) -> Expr {
        let (x, y) = complex_parts(&z);
        instantiate(&self.sqr, vec![x, y])
    }

    /// Returns z w, where z and w have been expanded.
    fn multiply(&mut self, z: Expr, w: Expr) -> Expr {
        let mut e = z * w;
        self.expand(&mut e);
        e
    }

    /// Returns z^n, where z has been expanded and n ≥ 1, by repeated squaring.
    ///
    /// Each squaring or multiplication adds a few nodes that share the parts of its operands,
    /// thus the result has O(log n) more nodes than z.
    fn product_power(&mut self, mut z: Expr, mut n: u32) -> Expr {
        let mut result = None;
        loop {
            if n % 2 == 1 {
                result = Some(match result {
                    None => z.clone(),
                    Some(r) => self.multiply(z.clone(), r),
                });
            }
            n /= 2;
            if n == 0 {
                return result.unwrap();
            }
            z = self.square(z);
        }
    }

    /// Expands `e`, whose children have been expanded.
    fn expand(&mut self, e: &mut Expr) {
        use {
            BinaryOp::{Complex, *},
            NaryOp::*,
            TernaryOp::*,
            UnaryOp::*,
            ValueType::{Complex as ComplexT, *},
        };

        match &*e {
            unary!(Arg, binary!(Complex, x, y)) => {
                *e = Expr::binary(Atan2, y.clone(), x.clone());
            }
            unary!(Arg, x) => {
                assert_eq!(x.ty, Real);
                *e = Expr::binary(Atan2, Expr::zero(), x.clone());
            }
            unary!(Conj, binary!(Complex, x, y)) => {
                *e = Expr::binary(Complex, x.clone(), -y.clone());
            }
            unary!(Conj, x) => {
                assert_eq!(x.ty, Real);
                *e = x.clone();
            }
            unary!(Im, binary!(Complex, x, y)) => {
                *e = if have_same_domain(x, y) {
                    y.clone()
                } else {
                    // Keep `x` to preserve the domain.
                    Expr::zero() * x.clone() + y.clone()
                };
            }
            unary!(Im, x) => {
                assert_eq!(x.ty, Real);
                // Keep `x` to preserve the domain.
                *e = Expr::zero() * x.clone();
            }
            unary!(Re, binary!(Complex, x, y)) => {
                *e = if have_same_domain(x, y) {
                    x.clone()
                } else {
                    // Keep `y` to preserve the domain.
                    x.clone() + Expr::zero() * y.clone()
                };
            }
            unary!(Re, x) => {
                assert_eq!(x.ty, Real);
                *e = x.clone();
            }
            unary!(Sign, binary!(Complex, x, y)) => {
                // sgn(x + i y) = f(x, y) - f(-x, y) + i (f(y, x) - f(-y, x)), where f is `ReSignNonnegative`.
                let f = |x, y| Expr::binary(ReSignNonnegative, x, y);
                *e = Expr::binary(
                    Complex,
                    f(x.clone(), y.clone()) - f(-x.clone(), y.clone()),
                    f(y.clone(), x.clone()) - f(-y.clone(), x.clone()),
                );
            }
            unary!(Sign, x) => {
                assert_eq!(x.ty, Real);
                // sgn(x) = f(x, 0) - f(-x, 0).
                let f = |x, y| Expr::binary(ReSignNonnegative, x, y);
                *e = f(x.clone(), Expr::zero()) - f(-x.clone(), Expr::zero());
            }
            unary!(UndefinedFor(UndefinedDomain::NONE), x) => {
                // UndefinedFor(NONE)(x) → x
                *e = x.clone();
            }
            unary!(op, binary!(Complex, x, y)) => {
                if let Some(template) = self.unary_ops.get(op) {
                    *e = instantiate(template, vec![x.clone(), y.clone()]);
                }
            }
            binary!(Eq, z, w) if z.ty == ComplexT || w.ty == ComplexT => {
                let ((x, y), (u, v)) = (complex_parts(z), complex_parts(w));
                *e = Expr::nary(AndN, vec![Expr::binary(Eq, x, u), Expr::binary(Eq, y, v)]);
            }
            binary!(Intersect, z, w) if e.ty == ComplexT => {
                let parts = |z: &Expr| match z {
                    binary!(Complex, x, y) => (x.clone(), y.clone()),
                    // Keep z to preserve the domain.
                    _ => (z.clone(), Expr::zero() * z.clone()),
                };
                let ((x, y), (u, v)) = (parts(z), parts(w));
                *e = Expr::binary(
                    Complex,
                    Expr::binary(Intersect, x, u),
                    Expr::binary(Intersect, y, v),
                );
            }
            binary!(op @ (BesselI | BesselJ | BesselK | BesselY | Beta | EllipticEInc | EllipticFInc | EllipticPi | ExpIntegralE | GammaInc | GammaIncLower | GammaIncLowerRegularized | GammaIncRegularized | HurwitzZeta | Jacobi(_, _) | PolyLog), z, m)
                if e.ty == ComplexT =>
            {
                *e = Expr::binary(
                    Complex,
                    quaternary_from_complex(ComplexPart::Re, *op, z, m),
                    quaternary_from_complex(ComplexPart::Im, *op, z, m),
                );
            }
            binary!(op @ (LambertW | PolyGamma), k, z) if e.ty == ComplexT => {
                *e = Expr::binary(
                    Complex,
                    ternary_from_complex(ComplexPart::Re, *op, k, z),
                    ternary_from_complex(ComplexPart::Im, *op, k, z),
                );
            }
            binary!(Pow, binary!(Complex, x, y), constant!(a)) if a.to_f64() == Some(0.5) => {
                *e = instantiate(&self.unary_ops[&Sqrt], vec![x.clone(), y.clone()]);
            }
            binary!(Pow, z @ binary!(Complex, _, _), constant!(a))
                if let Some((n, log)) = Self::integer_power(a) =>
            {
                let z = z.clone();
                let polar =
                    log.then(|| self.real_power_via_log(z.clone(), Expr::constant(a.clone())));
                let mut prod = self.product_power(z, n.unsigned_abs());
                if n < 0 {
                    prod = expanded_reciprocal(prod);
                }
                *e = match polar {
                    Some(polar) => {
                        let mut new_e = Expr::binary(Intersect, polar, prod);
                        self.expand(&mut new_e);
                        new_e
                    }
                    None => prod,
                };
            }
            binary!(Pow, z, u) if e.ty == ComplexT && u.ty == Real => {
                *e = self.real_power_via_log(z.clone(), u.clone());
            }
            ternary!(op @ (BetaInc | BetaIncRegularized | EllipticPiInc), x, y, z)
                if e.ty == ComplexT =>
            {
                *e = Expr::binary(
                    Complex,
                    senary_from_complex(ComplexPart::Re, *op, [x, y, z]),
                    senary_from_complex(ComplexPart::Im, *op, [x, y, z]),
                );
            }
            ternary!(IfThenElse, cond, t, f) if e.ty == ComplexT => {
                let ((x, y), (u, v)) = (complex_parts(t), complex_parts(f));
                *e = Expr::binary(
                    Complex,
                    Expr::ternary(IfThenElse, cond.clone(), x, u),
                    Expr::ternary(IfThenElse, cond.clone(), y, v),
                );
            }
            nary!(Plus, zs) if e.ty == ComplexT => {
                let (xs, ys) = zs.iter().map(complex_parts).unzip();
                *e = Expr::binary(Complex, Expr::sum(xs), Expr::sum(ys));
            }
            nary!(Times, zs) if e.ty == ComplexT => {
                // The parts of each factor, one of which is `None` if it is zero.
                let is_zero = |x: &Expr| matches!(x, constant!(a) if a.to_f64() == Some(0.0));
                let mut parts = zs.iter().map(|z| match complex_parts(z) {
                    (x, y) if is_zero(&y) => (Some(x), None),
                    (x, y) if is_zero(&x) => (None, Some(y)),
                    (x, y) => (Some(x), Some(y)),
                });
                let add = |x: Option<Expr>, y: Option<Expr>| match (x, y) {
                    (Some(x), Some(y)) => Some(x + y),
                    (x, y) => x.or(y),
                };
                let mul = |x: &Option<Expr>, y: &Option<Expr>| Some(x.clone()? * y.clone()?);
                let (mut x, mut y) = parts.next().unwrap();
                for (u, v) in parts {
                    // (x + i y) (u + i v) = (x u - y v) + i (y u + x v).
                    (x, y) = (
                        add(mul(&x, &u), mul(&y, &v).map(|yv| -yv)),
                        add(mul(&y, &u), mul(&x, &v)),
                    );
                }
                // If one of the parts is zero, keep the domain of the other in it.
                let zero = |x: &Option<Expr>| {
                    let x = x.clone().unwrap();
                    if x.totally_defined {
                        Expr::zero()
                    } else {
                        Expr::zero() * x
                    }
                };
                let re = x.clone().unwrap_or_else(|| zero(&y));
                let im = y.unwrap_or_else(|| zero(&x));
                *e = Expr::binary(Complex, re, im);
            }
            _ => (),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visit;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn expand_complex_functions() {
        let ctx = Context::new()
            .def(
                ["u"],
                Def::var(
                    "u",
                    VarProps {
                        totally_defined: true,
                        ty: ValueType::Real,
                        ..Default::default()
                    },
                ),
            )
            .def(
                ["v"],
                Def::var(
                    "v",
                    VarProps {
                        totally_defined: true,
                        ty: ValueType::Real,
                        ..Default::default()
                    },
                ),
            );

        let expand = |input| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            visit::expand_complex_functions(&mut e);
            simplify(&mut e);
            format!("{}", e.dump_short())
        };
        let test = |input, expected| assert_eq!(expand(input), expected);

        test("|x + i y|", "(Hypot x y)");
        test("|0.6 + 0.8 i|", "1");
        test("log(x + i y)", "(Complex (Ln (Hypot x y)) (Atan2 y x))");
        test("Re(log(0.6 + 0.8 i))", "0");
        test(
            "log((x + i y)^2)",
            "(Complex (Ln (Pow (Hypot x y) 2)) (Atan2 (Times 2 x y) (Plus (Pow x 2) (Times -1 (Pow y 2)))))",
        );
        test("arg(x + i y)", "(Atan2 y x)");
        test("arg(x)", "(Atan2 0 x)");
        test("~(x + i y)", "(Complex x (Times -1 y))");
        test(
            "1 / (x + i x)",
            "(Complex (Times 0.5 (Pow x -1)) (Times -0.5 (Pow x -1)))",
        );
        test(
            "1 / (x/5 + 2 i x/5)",
            "(Complex (Pow x -1) (Times -2 (Pow x -1)))",
        );
        // The domain of sqrt(x) is preserved.
        test("Re(1 / (i sqrt(x)))", "(Times 0 (Pow x -0.5))");
        test(
            "Re(i (sqrt(x) + i Γ(x)))",
            "(Plus (Times -1 (Gamma x)) (Times 0 (Plus (Pow x 0.5) (Times 0 (Gamma x)))))",
        );
        // Re(tanh(z)) and Im(tanh(z)) have the same domain.
        test(
            "Re(x tan(x + i y) + 1)",
            "(Plus 1 (Times x (ImTanh (Sinh (Times -1 y)) (Cos x) (Sin x))))",
        );
        test(
            "1 / ((1 + i) x y)",
            "(Complex (Times 0.5 (Pow (Times x y) -1)) (Times -0.5 (Pow (Times x y) -1)))",
        );
        test("~x", "x");
        test("Im(x + i y)", "y");
        test("Im(x)", "0");
        test("Re(x + i y)", "x");
        test("Re(x)", "x");
        test("u + i v = x + i y", "(AndN (Eq u x) (Eq v y))");
        test("u = x + i y", "(AndN (Eq 0 y) (Eq u x))");
        test("u + i v = x", "(AndN (Eq u x) (Eq v 0))");
        test("(u + i v) + (x + i y)", "(Complex (Plus u x) (Plus v y))");
        test("u + (x + i y)", "(Complex (Plus u x) y)");
        test("(u + i v) + x", "(Complex (Plus u x) v)");
        test(
            "(u + i v) (x + i y)",
            "(Complex (Plus (Times u x) (Times -1 v y)) (Plus (Times v x) (Times u y)))",
        );
        test("u (x + i y)", "(Complex (Times u x) (Times u y))");
        test("(u + i v) x", "(Complex (Times u x) (Times v x))");

        // z / w → intersect(z (1 / w), q + r (1 / w)), where z = q w + r.
        test(
            "(x + 1) / (x - 1)",
            "(Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1))))",
        );
        test(
            "(x^2 + 1) / (2 - x^2)",
            "(Intersect (Times (Plus 1 (Pow x 2)) (Pow (Plus 2 (Times -1 (Pow x 2))) -1)) (Plus -1 (Times 3 (Pow (Plus 2 (Times -1 (Pow x 2))) -1))))",
        );
        test(
            "((x + 1) / 2) / (x - 1)",
            "(Intersect (Times 0.5 (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 0.5 (Pow (Plus -1 x) -1)))",
        );
        test(
            "1 / (x - 1) * (x + 1)",
            "(Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1))))",
        );
        test(
            "u (x + 1) / (x - 1)",
            "(Times u (Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1)))))",
        );
        test(
            "(x + 1) / (x - 1) / (u + 2)",
            "(Times (Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1)))) (Pow (Plus 2 u) -1))",
        );
        test(
            "(x + 1) / (x - 1) / (x - 1)",
            "(Times (Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1)))) (Pow (Plus -1 x) -1))",
        );
        test(
            "((x + 1) / (x - 1)) ((u + 1) / (u - 1))",
            "(Times (Intersect (Times (Pow (Plus -1 u) -1) (Plus 1 u)) (Plus 1 (Times 2 (Pow (Plus -1 u) -1)))) (Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 x)) (Plus 1 (Times 2 (Pow (Plus -1 x) -1)))))",
        );
        test(
            "((x + 1) (x + 2) / ((x + 1) (x + 2) + 1)) u",
            "(Times u (Intersect (Times (Plus 1 x) (Pow (Plus 1 (Times (Plus 1 x) (Plus 2 x))) -1) (Plus 2 x)) (Plus 1 (Times -1 (Pow (Plus 1 (Times (Plus 1 x) (Plus 2 x))) -1)))))",
        );
        test(
            "(1 / x) / (1 / x + 1)",
            "(Intersect (Times (Pow x -1) (Pow (Plus 1 (Pow x -1)) -1)) (Plus 1 (Times -1 (Pow (Plus 1 (Pow x -1)) -1))))",
        );
        test(
            "x y (x + i y + 1) / (x + i y - 1)",
            "(Complex (Times x y (Intersect (Plus (Times y (ReRecip y (Plus -1 x))) (Times (ReRecip (Plus -1 x) y) (Plus 1 x))) (Plus 1 (Times 2 (ReRecip (Plus -1 x) y))))) (Times x y (Intersect (Plus (Times y (ReRecip (Plus -1 x) y)) (Times -1 (ReRecip y (Plus -1 x)) (Plus 1 x))) (Times -2 (ReRecip y (Plus -1 x))))))",
        );
        test(
            "(x y + 1) / (2 x y - 1)",
            "(Intersect (Times (Pow (Plus -1 (Times 2 x y)) -1) (Plus 1 (Times x y))) (Plus 0.5 (Times 1.5 (Pow (Plus -1 (Times 2 x y)) -1))))",
        );
        test(
            "(sin(x) + 1) / (sin(x) - 1)",
            "(Intersect (Times (Pow (Plus -1 (Sin x)) -1) (Plus 1 (Sin x))) (Plus 1 (Times 2 (Pow (Plus -1 (Sin x)) -1))))",
        );
        test(
            "(π x + 1) / (x - 1)",
            "(Intersect (Times (Pow (Plus -1 x) -1) (Plus 1 (Times @ x))) (Plus @ (Times (Pow (Plus -1 x) -1) (Plus 1 @))))",
        );
        test(
            "(e x + 1) / (x + 1)",
            "(Intersect (Times (Pow (Plus 1 x) -1) (Plus 1 (Times E x))) (Plus E (Times (Plus 1 (Times -1 E)) (Pow (Plus 1 x) -1))))",
        );
        test(
            "(e (x + 1) + 2) / (x + 1)",
            "(Intersect (Times (Pow (Plus 1 x) -1) (Plus 2 (Times E (Plus 1 x)))) (Plus E (Times 2 (Pow (Plus 1 x) -1))))",
        );
        // q and r are kept symbolic, so that like terms can be collected.
        test(
            "(x + e) / (x + 1) + (x + e) / (x + 1)",
            "(Times 2 (Intersect (Times (Pow (Plus 1 x) -1) (Plus E x)) (Plus 1 (Times (Plus -1 E) (Pow (Plus 1 x) -1)))))",
        );
        test(
            "(2 x + i) / (x - 3)",
            "(Complex (Intersect (Times 2 x (Pow (Plus -3 x) -1)) (Plus 2 (Times 6 (Pow (Plus -3 x) -1)))) (Pow (Plus -3 x) -1))",
        );
        test(
            "(x + i y + 1) / (x + i y - 1)",
            "(Complex (Intersect (Plus (Times y (ReRecip y (Plus -1 x))) (Times (ReRecip (Plus -1 x) y) (Plus 1 x))) (Plus 1 (Times 2 (ReRecip (Plus -1 x) y)))) (Intersect (Plus (Times y (ReRecip (Plus -1 x) y)) (Times -1 (ReRecip y (Plus -1 x)) (Plus 1 x))) (Times -2 (ReRecip y (Plus -1 x)))))",
        );
        test(
            "(x + i) / (x - i)",
            "(Complex (Intersect (Plus (ReRecip -1 x) (Times x (ReRecip x -1))) (Plus 1 (Times 2 (ReRecip -1 x)))) (Intersect (Plus (Times -1 x (ReRecip -1 x)) (ReRecip x -1)) (Times 2 (ReRecip x -1))))",
        );
        test(
            "((x + i) (x - i)) / (x^2 - 1)",
            "(Complex (Intersect (Times (Pow (Plus -1 (Pow x 2)) -1) (Plus 1 (Pow x 2))) (Plus 1 (Times 2 (Pow (Plus -1 (Pow x 2)) -1)))) (Times 0 (Pow (Plus -1 (Pow x 2)) -1)))",
        );
        // The value is real, but the type is complex.
        test(
            "((x + i) + ~(x + i)) / (x - 1)",
            "(Complex (Intersect (Times 2 x (Pow (Plus -1 x) -1)) (Plus 2 (Times 2 (Pow (Plus -1 x) -1)))) (Times 0 (Pow (Plus -1 x) -1)))",
        );
        // Not of the form (q w + r) / w.
        test(
            "sech(x + i y)",
            "(Complex (ReSech (Sinh x) (Cos y) (Sin y)) (ImSech (Sinh x) (Cos y) (Sin y)))",
        );
        test(
            "tanh(x + i π)",
            "(Complex (ReTanh (Sinh x) -1 0) (ImTanh (Sinh x) -1 0))",
        );
        test("Γ(x + i y)", "(Complex (ReGamma x y) (ImGamma x y))");
        test(
            "1/Γ(x + i y)",
            "(Complex (ReRecipGamma x y) (ImRecipGamma x y))",
        );
        test("logΓ(x + i y)", "(Complex (ReLnGamma x y) (ImLnGamma x y))");
        test(
            "ψ(x + i y)",
            "(Complex (RePolyGamma 0 x y) (ImPolyGamma 0 x y))",
        );
        test(
            "ψ(2, x + i y)",
            "(Complex (RePolyGamma 2 x y) (ImPolyGamma 2 x y))",
        );
        test(
            "Β(x + i y, u)",
            "(Complex (ReBeta x y u 0) (ImBeta x y u 0))",
        );
        test(
            "F(x + i y, u)",
            "(Complex (ReEllipticFInc x y u 0) (ImEllipticFInc x y u 0))",
        );
        test(
            "sn(x + i y, u)",
            "(Complex (ReJacobi(S, N) x y u 0) (ImJacobi(S, N) x y u 0))",
        );
        test(
            "1/sn(x + i y, u + i v)",
            "(Complex (ReUndefinedAt0 (ReJacobi(N, S) x y u v) (ImJacobi(N, S) x y u v)) \
             (ImUndefinedAt0 (ReJacobi(N, S) x y u v) (ImJacobi(N, S) x y u v)))",
        );
        test(
            "sn(x, u + i v)",
            "(Complex (ReJacobi(S, N) x 0 u v) (ImJacobi(S, N) x 0 u v))",
        );
        test("sech⁻¹(x + i y)", "(Complex (ReAsech x y) (ImAsech x y))");
        test(
            "sech⁻¹(sqrt(x + i y))",
            "(Complex (ReAsech (ReSqrt x y) (ImSqrt x y)) (ImAsech (ReSqrt x y) (ImSqrt x y)))",
        );
        assert_eq!(expand("cosh⁻¹((x + i y)^(-1))"), expand("sech⁻¹(x + i y)"));
        assert!(!expand("cosh⁻¹(2 / (x + i y))").contains("Asech"));
        // 1/z^3 is expanded as z^-3.
        assert_eq!(
            expand("coth⁻¹((x + i y)^3)"),
            expand("tanh⁻¹((x + i y)^(-3))")
        );
        test(
            "sqrt(x + 2 i x)",
            "(Complex (Plus (Times (ReSqrt -1 -2) (Pow (MaxN 0 (Times -1 x)) 0.5)) (Times (ReSqrt 1 2) (Pow (MaxN 0 x) 0.5))) (Plus (Times (ImSqrt -1 -2) (Pow (MaxN 0 (Times -1 x)) 0.5)) (Times (ImSqrt 1 2) (Pow (MaxN 0 x) 0.5))))",
        );
        test("sqrt(x + i y)", "(Complex (ReSqrt x y) (ImSqrt x y))");
        test(
            "x / (x + i y)",
            "(Complex (Times x (ReRecip x y)) (Times -1 x (ReRecip y x)))",
        );
        test("x / (x^2 + 1)", "(Times x (Pow (Plus 1 (Pow x 2)) -1))");

        let test_same = |input, expected| assert_eq!(expand(input), expand(expected));
        let test_different = |input, expected| assert_ne!(expand(input), expand(expected));

        test_same("log(x + i y, Γ(u + i v))", "log(Γ(u + i v)) / log(x + i y)");
        test_same("1 / cos(x + i y)^2", "sec(x + i y)^2");
        test_same("1 / sqrt(x + i y)", "(x + i y)^(-1/2)");
        test_same("1 / (x + i y)^(3/2)", "(x + i y)^(-3/2)");
        test_same("1 / (x + i y)^3", "(x + i y)^(-3)");
        test_same("1 / (x + i y)^5", "(x + i y)^(-5)");
        test_same("1 / (x + i y)^2", "(x + i y)^(-2)");
        test_same("((((x + i y)^2)^-1)^3)^-1", "((x + i y)^-2)^-3");
        // Powers are expanded via products, and via log(z) as well unless n = -1 or 1 ≤ n ≤ 4.
        let e = expand("1 / (x + i y)^2");
        assert!(e.contains("ReRecip") && e.contains("Ln"), "{e}");
        assert!(!expand("(x + i y)^4").contains("Intersect"));
        assert!(expand("(x + i y)^5").contains("Intersect"));
        assert!(expand("(x + i y)^100000").contains("Intersect"));
        test_different("1 / (x + i y)^(-1/2)", "(x + i y)^(1/2)");
        test_same("1 / sqrt(u)", "u^(-1/2)");
        test_same("(x + i y)^(-1)", "1 / (x + i y)");
        test_same("(x + i y)^(1 + 1)", "(x + i y)^2");
        test_same("(x + i y)^(2/2)", "x + i y");
        test_same("1 / (x + i y)^(4/2)", "1 / (x + i y)^2");
        test_same("(x + i y) (x + i y) (x + i y)", "(x + i y)^3");
        test_same("(x + i y)^4", "((x + i y)^2)^2");
        test_different("(x + i y)^5", "(x + i y)^4 (x + i y)");
        test_different("1 / (x + i y) / (x + i y)", "(x + i y)^(-2)");
    }

    #[test]
    fn expand_complex_function_values() {
        use {inari::Interval, BinaryOp::Complex};

        fn bounds(e: &Expr) -> Interval {
            let x = e.eval().unwrap();
            let x = x.interval_set();
            assert!(x.decoration() >= Decoration::Def);
            x.iter()
                .fold(Interval::EMPTY, |acc, x| acc.convex_hull(x.x))
        }

        fn expand(input: &str) -> Expr {
            let ctx = Context::new().def(["complex"], Def::binary(Complex));
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            visit::expand_complex_functions(&mut e);
            simplify(&mut e);
            e
        }

        fn check(input: &str, z: Interval, expected: f64, tol: f64) {
            assert!(
                z.inf() - tol <= expected && expected <= z.sup() + tol && z.wid() <= tol,
                "{input}: {z:?}"
            );
        }

        let test = |input, re: f64, im: f64, tol: f64| {
            let e = expand(input);
            let binary!(Complex, x, y) = &e else {
                panic!("{}", e.dump_short());
            };
            check(input, bounds(x), re, tol);
            check(input, bounds(y), im, tol);
        };

        let test_real = |input, expected: f64, tol: f64| {
            let e = expand(input);
            assert_eq!(e.ty, ValueType::Real, "{}", e.dump_short());
            check(input, bounds(&e), expected, tol);
        };

        let test_undefined = |input: &str| {
            let e = expand(input);
            assert!(e.eval().unwrap().interval_set().is_empty(), "{input}");
        };

        test(
            "cot(0.3 + 0.7 i)",
            0.4259643163574611,
            -1.4365984236484848,
            1e-14,
        );
        test(
            "csc(0.3 + 0.7 i)",
            0.559653288116333,
            -1.0934263737988286,
            1e-14,
        );
        test(
            "csch(0.3 + 0.7 i)",
            0.45871080008532983,
            -1.3262960832806394,
            1e-14,
        );
        test(
            "sec(0.3 + 0.7 i)",
            0.8057892751343934,
            0.15064461079938574,
            1e-14,
        );
        test(
            "sech(0.3 + 0.7 i)",
            1.1797254049993486,
            -0.2894683125259031,
            1e-14,
        );
        test(
            "sqrt(0.3 + 0.7 i)",
            0.7285524382590421,
            0.48040467867538034,
            1e-14,
        );
        test(
            "tan(0.3 + 0.7 i)",
            0.18971709151908686,
            0.63983593026318,
            1e-14,
        );
        test(
            "tanh(0.3 + 0.7 i)",
            0.46970516596755807,
            0.7270371862435199,
            1e-14,
        );
        test(
            "erfi(0.3 + 0.7 i)",
            0.20739557153081302,
            0.7226955001640349,
            1e-14,
        );
        test(
            "Si(0.3 + 0.7 i)",
            0.32338506139951956,
            0.708364384621318,
            1e-14,
        );
        test(
            "log(-3, -2 + i)",
            0.8393483342029229,
            0.03736940181510799,
            1e-14,
        );
        test(
            "(-2 + i)^(1/2 - i)",
            18.732049690351685,
            11.082726029526295,
            1e-12,
        );
        test("0^(1 + i)", 0.0, 0.0, 0.0);
        test_undefined("Re(0^i)");
        // Exact on the branch cut of log(z).
        test("(-2 + 0 i)^5", -32.0, 0.0, 0.0);
        test("(-2 + 0 i)^-2", 0.25, 0.0, 0.0);
        test("(-2 + 0 i)^-3", -0.125, 0.0, 0.0);
        test("(-2 + 0 i)^-5", -0.03125, 0.0, 0.0);

        test("sqrt(-4 + 0 i)", 0.0, 2.0, 0.0);

        // cosh(800) and sinh(800) overflow.
        test("sec(1 + 800 i)", 0.0, 0.0, 1e-300);
        test("csch(800 + i)", 0.0, 0.0, 1e-300);
        // cosh(1600) overflows.
        test("tan(1 + 800 i)", 0.0, 1.0, 1e-14);
        test("tanh(800 + i)", 1.0, 0.0, 1e-14);
        // Near the poles.
        test("tan(π/2 + 0.0000000001 + 0 i)", -1e10, 0.0, 1e6);
        test("tanh(0.0000000001 + π/2 i)", 1e10, 0.0, 1e6);

        test_real("|cos(0.3 + 0.7 i)|", 1.219884027336783, 1e-14);
        test_real("|cosh(0.3 + 0.7 i)|", 0.8232351915286751, 1e-14);
        test_real("|cot(0.3 + 0.7 i)|", 1.4984193770901358, 1e-14);
        test_real("|sin(0.3 + 0.7 i)|", 0.8141138896012836, 1e-14);
        test_real("|sinh(0.3 + 0.7 i)|", 0.7125651111800334, 1e-14);
        test_real("|tan(0.3 + 0.7 i)|", 0.6673699067760027, 1e-14);
        test_real("|tanh(0.3 + 0.7 i)|", 0.8655668738563798, 1e-14);
        test_real("|tan(1 + 800 i)|", 1.0, 1e-14);
        test_real("|tanh(800 + i)|", 1.0, 1e-14);
        test_real("|tan(π/2 + 0.0000000001 + 0 i)|", 1e10, 1e6);
        test_real("|tanh(0.0000000001 + π/2 i)|", 1e10, 1e6);
        test_undefined("|tan(π/2 + 0 i)|");
        test_undefined("|tanh(0 + π/2 i)|");
        // The domains of both parts are preserved.
        for f in [
            "cos", "cosh", "cot", "exp", "sin", "sinh", "sgn", "tan", "tanh",
        ] {
            test_undefined(&format!("|{f}(complex(sqrt(-1), 1))|"));
            test_undefined(&format!("|{f}(complex(1, sqrt(-1)))|"));
        }

        test(
            "sin⁻¹(0.3 + 0.7 i)",
            0.2457320061010797,
            0.6703367429877897,
            1e-14,
        );
        test(
            "cos⁻¹(0.3 + 0.7 i)",
            1.3250643206938169,
            -0.6703367429877897,
            1e-14,
        );
        test(
            "sinh⁻¹(0.3 + 0.7 i)",
            0.38559098731817487,
            0.7089034409655052,
            1e-14,
        );
        test(
            "cosh⁻¹(-0.3 - 0.7 i)",
            0.6703367429877897,
            -1.8165283328959763,
            1e-14,
        );
        test(
            "cosh⁻¹(0.3 + 0.7 i)",
            0.6703367429877897,
            1.3250643206938169,
            1e-14,
        );
        test(
            "tan⁻¹(0.3 + 0.7 i)",
            0.480035181202844,
            0.7016804321523099,
            1e-14,
        );
        test(
            "tanh⁻¹(0.3 + 0.7 i)",
            0.19988189602962927,
            0.6396697661585148,
            1e-14,
        );
        test(
            "cot⁻¹(0.3 + 0.7 i)",
            1.0907611455920526,
            -0.7016804321523099,
            1e-14,
        );
        test(
            "coth⁻¹(0.3 + 0.7 i)",
            0.19988189602962927,
            -0.9311265606363818,
            1e-14,
        );
        test(
            "sec⁻¹(0.3 + 0.7 i)",
            1.2456742809603155,
            1.0622632766133213,
            1e-14,
        );
        test(
            "csc⁻¹(0.3 + 0.7 i)",
            0.3251220458345811,
            -1.0622632766133213,
            1e-14,
        );
        test(
            "sech⁻¹(0.3 + 0.7 i)",
            1.0622632766133213,
            -1.2456742809603155,
            1e-14,
        );
        test(
            "csch⁻¹(0.3 + 0.7 i)",
            0.8790494510091995,
            -1.025179259706058,
            1e-14,
        );
        // On the branch cuts.
        let a = 1.3169578969248166; // acosh(2)
        let b = 0.5493061443340549; // atanh(1/2)
        let p = FRAC_PI_2;
        test("sin⁻¹(2 + 0 i)", p, -a, 1e-14);
        test("sin⁻¹(-2 + 0 i)", -p, a, 1e-14);
        test("cos⁻¹(2 + 0 i)", 0.0, a, 1e-14);
        test("cos⁻¹(-2 + 0 i)", 2.0 * p, -a, 1e-14);
        test("sinh⁻¹(2 i)", a, p, 1e-14);
        test("sinh⁻¹(-2 i)", -a, -p, 1e-14);
        test("cosh⁻¹(0.5 + 0 i)", 0.0, 1.0471975511965979, 1e-14);
        test("sin⁻¹(1 + 0 i)", p, 0.0, 1e-14);
        test("sin⁻¹(-1 + 0 i)", -p, 0.0, 1e-14);
        test("cosh⁻¹(1 + 0 i)", 0.0, 0.0, 1e-14);
        test("cosh⁻¹(-1 + 0 i)", 0.0, 2.0 * p, 1e-14);
        test("tan⁻¹(2 i)", p, b, 1e-14);
        test("tan⁻¹(-2 i)", -p, -b, 1e-14);
        test("tanh⁻¹(2 + 0 i)", b, -p, 1e-14);
        test("tanh⁻¹(-2 + 0 i)", -b, p, 1e-14);
        test("cot⁻¹(0.5 i)", -p, -b, 1e-14);
        test("cot⁻¹(-0.5 i)", p, b, 1e-14);
        test("coth⁻¹(0.5 + 0 i)", b, -p, 1e-14);
        test("coth⁻¹(-0.5 + 0 i)", -b, p, 1e-14);
        test("csc⁻¹(0.5 + 0 i)", p, -a, 1e-14);
        test("csc⁻¹(-0.5 + 0 i)", -p, a, 1e-14);
        test("sec⁻¹(0.5 + 0 i)", 0.0, a, 1e-14);
        test("sec⁻¹(-0.5 + 0 i)", 2.0 * p, -a, 1e-14);
        test("csch⁻¹(0.5 i)", -a, -p, 1e-14);
        test("csch⁻¹(-0.5 i)", a, p, 1e-14);
        test("sech⁻¹(2 + 0 i)", 0.0, 1.0471975511965979, 1e-14);
        test("sech⁻¹(-0.5 + 0 i)", a, 2.0 * p, 1e-14);
        // Near the branch points.
        test("cosh⁻¹(1 + 10^-20 i)", 1e-10, 1e-10, 1e-23);
        test("tanh⁻¹(1 + 10^-20 i)", 23.37242452022043, p / 2.0, 1e-13);
        test("coth⁻¹(1 + 10^-20 i)", 23.37242452022043, -p / 2.0, 1e-13);
        test("tanh⁻¹(1 + 10^-200 i)", 230.60508288968455, p / 2.0, 1e-12);
        test_undefined("|coth⁻¹(0 + 0 i)|");
        test_undefined("|coth⁻¹(1 + 0 i)|");
        test_undefined("|csc⁻¹(0 + 0 i)|");
        test_undefined("|sech⁻¹(0 + 0 i)|");
        // Between the branch points.
        test("tan⁻¹(0.5 i)", 0.0, b, 1e-14);
        test("tanh⁻¹(0.5 + 0 i)", b, 0.0, 1e-14);
        // Large arguments, where both parts are tight.
        test(
            "sin⁻¹(10^300 + 10^300 i)",
            p / 2.0,
            691.8152486690536,
            1e-12,
        );
        test_real("Re(tan⁻¹(10^300 + 10^300 i))", p, 4e-16);
        test_real("Im(tan⁻¹(10^300 + 10^300 i))", 5e-301, 1e-310);
        test_real("Re(tanh⁻¹(10^300 + 10^300 i))", 5e-301, 1e-310);
        test_real("Im(tanh⁻¹(10^300 + 10^300 i))", p, 4e-16);
        test("coth⁻¹(10^300 + 10^300 i)", 0.0, 0.0, 1e-150);
        test(
            "cosh⁻¹(-10^308 + 10^308 i)",
            710.235929413006,
            3.0 * p / 2.0,
            1e-12,
        );
        test("csch⁻¹(10^308 + 10^308 i)", 0.0, 0.0, 1e-150);
        test(
            "sqrt(-10^308 + 10^308 i)",
            4.5508986056222734e153,
            1.09868411346781e154,
            1e139,
        );
    }

    #[test]
    fn expand_abs() {
        let ctx = Context::new().def(["complex"], Def::binary(BinaryOp::Complex));
        let expand = |input| {
            let mut e = parse_expr(input, &[Context::builtin(), &ctx]).unwrap();
            pre_transform(&mut e);
            visit::expand_complex_functions(&mut e);
            simplify(&mut e);
            e
        };
        let test =
            |input, expected| assert_eq!(format!("{}", expand(input).dump_short()), expected);
        let test_same = |input, expected| assert_eq!(expand(input), expand(expected));
        let test_value = |input, expected: &[f64]| {
            let x = expand(input).eval().unwrap().clone();
            let x = x.interval_set();
            assert_eq!(x.len(), expected.len(), "{input}");
            for (x, &y) in x.iter().zip(expected) {
                assert!(x.x.contains(y) && x.x.wid() < 1e-15, "{input}: {:?}", x.x);
            }
        };

        test_same("|(x + i y)^-1|", "|x + i y|^-1");
        test_same("|1 / (x + i y)^2|", "|x + i y|^-2");
        test_same("|(x + i y)^(-1/2)|", "|x + i y|^(-1/2)");
        test("|x / (x + i y)|", "(Times (Abs x) (Pow (Hypot x y) -1))");
        test(
            "|(x + i y + 1) / (x + i y)|",
            "(Intersect (Times (Pow (Hypot x y) -1) (Hypot (Plus 1 x) y)) (Intersect (Hypot (Plus 1 (ReRecip x y)) (Times -1 (ReRecip y x))) (Plus @ (Pow (Hypot x y) -1))))",
        );
        // The fraction inside exp is transformed in both forms.
        test(
            "|exp(x / (x + 1)) / (x + i y)|",
            "(Times (Exp (Intersect (Times x (Pow (Plus 1 x) -1)) (Plus 1 (Times -1 (Pow (Plus 1 x) -1))))) (Pow (Hypot x y) -1))",
        );
        test("|x / y|", "(Abs (Times x (Pow y -1)))");
        test_same("|log(x + i y, x - i y)|", "|log(x - i y)| / |log(x + i y)|");
        test(
            "|(x + i y)^(-1 + i)|",
            "(Exp (Plus (Times -1 (Ln (Hypot x y))) (Times -1 (Atan2 y x)) (Times 0 (Plus (Ln (Hypot x y)) (Times -1 (Atan2 y x))))))",
        );
        // |v + c| is bounded by [||v| − |c||, |v| + |c|], where v has no x or y and c is constant.
        test(
            "|i t + 1|",
            "(Intersect (Hypot 1 t) (Intersect (Plus @ (Abs t)) (Plus 1 (Times @ (Abs t)))))",
        );
        test("|x + i y + 1|", "(Hypot (Plus 1 x) y)");
        test("|i tan(1 + i) - i tan(1 + i)|", "0");
        // |z + w| is bounded by |z| + [−|w|, |w|], where z can have poles.
        test(
            "|Γ(x + i y) + x|",
            "(Intersect (Hypot (Plus x (ReGamma x y)) (ImGamma x y)) (Plus (Times @ (Abs x)) (AbsGamma x y)))",
        );
        test(
            "|ζ(x + i y, x) + x|",
            "(Intersect (Hypot (Plus x (ReHurwitzZeta x y x 0)) (ImHurwitzZeta x y x 0)) (Plus (Times @ (Abs x)) (AbsHurwitzZeta x y x 0)))",
        );
        test_same("|(x + i y)^3|", "|x + i y|^3");
        test("|Β(x + i y, i x)|", "(AbsBeta x y 0 x)");
        test("|F(x + i y, i x)|", "(AbsEllipticFInc x y 0 x)");
        test("|I(x, i y)|", "(AbsBesselI x 0 0 y)");
        test(
            "|I(x + i y, i x, 2)|",
            "(AbsBetaIncRegularized x y 0 x 2 0)",
        );
        test("|K(x, i y)|", "(AbsBesselK x 0 0 y)");
        test("|Li(x + i y, i x)|", "(AbsPolyLog x y 0 x)");
        test("|sn(x + i y, i x)|", "(AbsJacobi(S, N) x y 0 x)");
        test("||sn(x + i y, i x)||", "(AbsJacobi(S, N) x y 0 x)");
        test("|sn(x + i y, sqrt(-1))|", "¿");
        test(
            "|tan(x + i y)|",
            "(AbsTanh (Sinh (Times -1 y)) (Cos x) (Sin x))",
        );
        test("|Γ(x + i y)|", "(AbsGamma x y)");
        test("|Γ(x + i y, i x)|", "(AbsGammaInc x y 0 x)");
        test("|ψ(x + i y)|", "(AbsPolyGamma 0 x y)");
        test("|ψ(2, x + i y)|", "(AbsPolyGamma 2 x y)");
        test("|ζ(x + i y)|", "(AbsHurwitzZeta x y 1 0)");
        test("|ζ(x + i y, i x)|", "(AbsHurwitzZeta x y 0 x)");
        test_same("|1/Γ(x + i y)|", "1/|Γ(x + i y)|");
        test_same("|sqrt(x + i y)|", "sqrt(|x + i y|)");
        test_same("|(x + i y)^x|", "|x + i y|^x");
        test_same("|((x + i y) (x - i y))^x|", "(|x + i y| |x - i y|)^x");
        test_same("|x exp(i x)|", "|x|");
        test_same("|x e^(i x)|", "|x|");
        test_same("|2^(x + i y)|", "2^x");
        test_same("|exp(x + i y)|", "exp(x)");
        // The domain of the imaginary part is preserved.
        test_same("|exp(complex(x, sqrt(y)))|", "exp(x + 0 sqrt(y))");
        test_same("|sgn(x + i y)|", "sgn(|x + i y|)");
        test_same("|(x + i)^3 / (x + 2)|", "|x + i|^3 |1 / (x + 2)|");
        test_same(
            "|if(x < 0, x + i y, 1 + i x)|",
            "if(x < 0, |x + i y|, |1 + i x|)",
        );

        test_value("|(3 + 4 i)^-1|", &[0.2]);
        test_value("|2 i / (3 + 4 i)|", &[0.4]);
        test_value("|2^600 / (3 2^600 + 4 2^600 i)|", &[0.2]);
        test_value("|2^-600 / (3 2^-600 + 4 2^-600 i)|", &[0.2]);
        test_value("|(0 + 0 i)^-1|", &[]);
        test_value("|1 / (0 + 0 i)|", &[]);
        test_value("|(3 + 4 i)^3|", &[125.0]);
        test_value("|sgn(3 + 4 i)|", &[1.0]);
        test_value("|sgn(0 + 0 i)|", &[0.0]);
    }
}
