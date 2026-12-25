use crate::{
    ast::{BinaryOp, ExplicitRelOp, Expr, NaryOp, TernaryOp, UnaryOp, ValueType},
    binary, constant,
    context::Context,
    eval_cache::{EvalExplicitCache, EvalImplicitCache, EvalParametricCache, MaximalTermCache},
    eval_result::{EvalArgs, EvalExplicitResult, EvalParametricResult, EvalResult},
    geom::{TransformInPlace, Transformation1D},
    interval_set::TupperIntervalSet,
    nary,
    ops::{OptionalValueStore, StaticForm, StaticFormKind, StaticTerm, StaticTermKind, StoreIndex},
    param_range::ParamRanges,
    parse::{format_error, parse_expr},
    unary, var, vars,
    vars::{VarIndex, VarSet, VarType},
    visit::*,
};
use inari::{const_dec_interval, DecInterval, Decoration, Interval};
use std::{array::from_fn, collections::HashMap, mem::take, str::FromStr, vec};

/// The type of a [`Relation`], which decides the graphing algorithm to be used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RelationType {
    /// The relation is of the form y op f(x) ∧ P(x), where P(x) is an optional constraint on x.
    ExplicitFunctionOfX(ExplicitRelOp),
    /// The relation is of the form x op f(y) ∧ P(y), where P(y) is an optional constraint on y.
    ExplicitFunctionOfY(ExplicitRelOp),
    /// The relation is of a general form.
    Implicit,
    /// The relation is of the form x = f(m, n, t) ∧ y = g(m, n, t) ∧ P(m, n, t),
    /// where P(m, n, t) is an optional constraint on the parameters.
    Parametric,
}

#[derive(Clone, Debug)]
pub struct VarIndices {
    pub m: Option<VarIndex>,
    pub n: Option<VarIndex>,
    pub n_theta: Option<VarIndex>,
    pub t: Option<VarIndex>,
    pub x: Option<VarIndex>,
    pub y: Option<VarIndex>,
}

/// A mathematical relation whose graph is to be plotted.
#[derive(Clone, Debug)]
pub struct Relation {
    ast: Expr,
    terms: Vec<StaticTerm>,
    forms: Vec<StaticForm>,
    n_atom_forms: usize,
    ts: OptionalValueStore<TupperIntervalSet>,
    eval_count: usize,
    x_explicit: Option<StoreIndex>,
    y_explicit: Option<StoreIndex>,
    magnitude_explicit: Option<StoreIndex>,
    term_to_eval: Vec<bool>,
    m_range: Interval,
    n_range: Interval,
    n_theta_range: Interval,
    t_range: Interval,
    relation_type: RelationType,
    vars: VarSet,
    vars_ordered: Vec<VarSet>,
    var_indices: VarIndices,
}

impl Relation {
    /// Returns the processed AST of the relation.
    pub fn ast(&self) -> &Expr {
        &self.ast
    }

    /// Creates a new [`Vec<Interval>`] with all elements initialized to [`Interval::ENTIRE`].
    pub fn create_args(&self) -> Vec<Interval> {
        vec![Interval::ENTIRE; self.vars_ordered.len()]
    }

    /// Returns the total number of times either of the functions [`Self::eval_implicit`],
    /// [`Self::eval_explicit`] or [`Self::eval_parametric`] is called for `self`.
    pub fn eval_count(&self) -> usize {
        self.eval_count
    }

    /// Evaluates the explicit relation y = f(x) ∧ P(x) (or x = f(y) ∧ P(y))
    /// and returns f'(x) (or f'(y)), where f'(x) is the value of the conditional expression
    /// if(P(x), f(x), ¿) transformed by `ty`.
    ///
    /// If P(x) is absent, it is assumed to be always true.
    ///
    /// f'(x) is forced normalized.
    ///
    /// Precondition: `cache` has never been passed to other relations.
    pub fn eval_explicit<'a>(
        &mut self,
        args: &EvalArgs,
        ty: &Transformation1D,
        cache: &'a mut EvalExplicitCache,
    ) -> &'a EvalExplicitResult {
        assert!(matches!(
            self.relation_type,
            RelationType::ExplicitFunctionOfX(_) | RelationType::ExplicitFunctionOfY(_)
        ));
        self.eval_count += 1;

        cache.setup(&self.terms, &self.vars_ordered);
        cache.full.get_or_insert_with(args, || {
            self.eval(args, &mut cache.univariate);
            let mut ys = match self.relation_type {
                RelationType::ExplicitFunctionOfX(_) => {
                    self.ts.get(self.y_explicit.unwrap()).unwrap().clone()
                }
                RelationType::ExplicitFunctionOfY(_) => {
                    self.ts.get(self.x_explicit.unwrap()).unwrap().clone()
                }
                _ => unreachable!(),
            };
            ys.normalize(true);
            ys.transform_in_place(ty);
            ys
        })
    }

    /// Evaluates the implicit relation.
    ///
    /// Precondition: `cache` has never been passed to other relations.
    pub fn eval_implicit<'a>(
        &mut self,
        args: &EvalArgs,
        cache: &'a mut EvalImplicitCache,
    ) -> &'a EvalResult {
        assert_eq!(self.relation_type, RelationType::Implicit);
        self.eval_count += 1;

        cache.setup(&self.terms, &self.vars_ordered);
        cache
            .full
            .get_or_insert_with(args, || self.eval(args, &mut cache.univariate))
    }

    /// Evaluates the parametric relation x = f(m, n, t) ∧ y = g(m, n, t) ∧ P(m, n, t)
    /// and returns (f'(…), g'(…)), where f'(…) and g'(…) are the values of the conditional expressions
    /// if(P(…), f(…), ¿) and if(P(…), g(…), ¿) transformed by `tx` and `ty`, respectively.
    ///
    /// If P(…) is absent, it is assumed to be always true.
    ///
    /// f'(…) and g'(…) are forced normalized.
    ///
    /// Precondition: `cache` has never been passed to other relations.
    pub fn eval_parametric<'a>(
        &mut self,
        args: &EvalArgs,
        tx: &Transformation1D,
        ty: &Transformation1D,
        cache: &'a mut EvalParametricCache,
    ) -> &'a EvalParametricResult {
        assert_eq!(self.relation_type, RelationType::Parametric);
        self.eval_count += 1;

        cache.setup(&self.terms, &self.vars_ordered);
        cache.full.get_or_insert_with(args, || {
            self.eval(args, &mut cache.univariate);
            let mut xs = self.ts.get(self.x_explicit.unwrap()).unwrap().clone();
            let mut ys = self.ts.get(self.y_explicit.unwrap()).unwrap().clone();
            xs.normalize(true);
            ys.normalize(true);
            xs.transform_in_place(tx);
            ys.transform_in_place(ty);
            (xs, ys)
        })
    }

    /// Evaluates |f(m, n, t) + i g(m, n, t)| of the parametric relation x = f(m, n, t) ∧ y = g(m, n, t),
    /// if the relation has the term.
    pub fn eval_parametric_magnitude(&mut self, args: &EvalArgs) -> Option<&TupperIntervalSet> {
        assert_eq!(self.relation_type, RelationType::Parametric);

        let i = self.magnitude_explicit?;
        self.eval_terms(args, &mut [], Some(i));
        self.ts.get(i)
    }

    pub fn forms(&self) -> &Vec<StaticForm> {
        &self.forms
    }

    /// Returns the range of the parameter m that needs to be covered to plot the graph of the relation.
    ///
    /// Each of the bounds is either an integer or ±∞.
    pub fn m_range(&self) -> Interval {
        self.m_range
    }

    /// Returns the range of the parameter n that needs to be covered to plot the graph of the relation.
    ///
    /// Each of the bounds is either an integer or ±∞.
    pub fn n_range(&self) -> Interval {
        self.n_range
    }

    /// Returns the range of the parameter n_θ that needs to be covered to plot the graph of the relation.
    ///
    /// Each of the bounds is either an integer or ±∞.
    pub fn n_theta_range(&self) -> Interval {
        self.n_theta_range
    }

    /// Returns the type of the relation.
    pub fn relation_type(&self) -> RelationType {
        self.relation_type
    }

    /// Returns the range of the parameter t that needs to be covered to plot the graph of the relation.
    pub fn t_range(&self) -> Interval {
        self.t_range
    }

    /// Returns the set of variables in the relation.
    /// For an explicit or parametric relation, the variables x and y are excluded from the set.
    pub fn vars(&self) -> VarSet {
        self.vars
    }

    /// Returns the indices of the variables in the relation
    /// that is used for indexing in [`EvalArgs`].
    pub fn var_indices(&self) -> &VarIndices {
        &self.var_indices
    }

    fn eval(
        &mut self,
        args: &EvalArgs,
        univariate_caches: &mut [MaximalTermCache<1>],
    ) -> EvalResult {
        self.eval_terms(args, univariate_caches, None);

        EvalResult(
            self.forms[..self.n_atom_forms]
                .iter()
                .map(|f| f.eval(&self.ts))
                .collect(),
        )
    }

    /// Evaluates the terms that are needed for evaluating the relation,
    /// or only the term `root` and its dependencies if it is given.
    fn eval_terms(
        &mut self,
        args: &EvalArgs,
        univariate_caches: &mut [MaximalTermCache<1>],
        root: Option<StoreIndex>,
    ) {
        let ts = &mut self.ts;

        for t in &self.terms {
            if !t.vars.is_empty() {
                ts.remove(t.store_index);
            }
        }

        for cache in univariate_caches.iter_mut() {
            cache.restore(args, ts);
        }

        for t in &self.terms {
            let to_eval = match root {
                Some(i) => t.store_index == i,
                None => self.term_to_eval[t.store_index.get()],
            };

            match t.kind {
                StaticTermKind::Var(i, ty) => {
                    let x = args[i as usize];
                    let d = if ty == VarType::Integer && !x.is_singleton() {
                        Decoration::Def
                    } else {
                        Decoration::Com
                    };
                    t.put(ts, DecInterval::set_dec(x, d).into());
                }
                _ if to_eval => t.put_eval(&self.terms[..], ts),
                _ => (),
            }
        }

        for cache in univariate_caches.iter_mut() {
            cache.store(args, ts);
        }
    }

    fn initialize(&mut self) {
        for t in &self.terms {
            self.ts.remove(t.store_index);

            // This condition is different from `let StaticTermKind::Constant(_) = t.kind`,
            // as constant expressions whose values consist of multiple intervals are not folded;
            // see `fold_symbolic_constants`.
            if t.vars.is_empty() {
                t.put_eval(&self.terms[..], &mut self.ts);
            }
        }
    }
}

#[cfg(not(feature = "arb"))]
fn arb_only_error(source: &str, e: &Expr) -> String {
    // The source range is not available for expressions created by the transformations.
    let range = if e.source_range.is_empty() {
        0..source.len()
    } else {
        e.source_range.clone()
    };
    format_error(source, range, "the function is not available in this build")
}

impl FromStr for Relation {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let mut e = parse_expr(s, &[Context::builtin()])?;
        if let Some(e) = find_unknown_type_expr(&e) {
            return Err(format_error(
                s,
                e.source_range.clone(),
                "cannot interpret the expression",
            ));
        }
        // `find_invalid_argument` evaluates constant arguments, which can require Arb.
        #[cfg(not(feature = "arb"))]
        if let Some(e) = find_arb_only_expr(&e) {
            return Err(arb_only_error(s, e));
        }
        if let Some((e, message)) = find_invalid_argument(&e) {
            return Err(format_error(s, e.source_range.clone(), message));
        }
        if e.ty != ValueType::Boolean {
            return Err(format_error(
                s,
                e.source_range.clone(),
                &format!(
                    "relation must be of type `{}` but not `{}`",
                    ValueType::Boolean,
                    e.ty
                ),
            ));
        }
        strip_source_ranges(&mut e);
        pre_transform(&mut e);
        normalize_not_exprs(&mut e);
        // Before the expansion, which makes the right-hand sides tight for large parameter values.
        isolate_variables(&mut e);
        add_magnitude_relation(&mut e);
        expand_complex_functions(&mut e);
        #[cfg(not(feature = "arb"))]
        if let Some(e) = find_arb_only_expr(&e) {
            return Err(arb_only_error(s, e));
        }
        simplify(&mut e);
        // For the equations obtained by the expansion of complex equations.
        isolate_variables(&mut e);
        convert_polar_parametric_relation(&mut e);
        let ParamRanges {
            m_range,
            n_range,
            n_theta_range,
            t_range,
        } = ParamRanges::new(&e);
        let relation_type = relation_type(&mut e);
        normalize_relational_exprs(&mut e);
        expand_boole(&mut e);
        simplify(&mut e);
        mod_eq_transform(&mut e);
        simplify(&mut e);
        expand_polar_coords(&mut e);
        simplify(&mut e);
        horner_form(&mut e);
        fold_symbolic_constants(&mut e);
        simplify(&mut e);
        factor_integer_params(&mut e);
        simplify(&mut e);
        sub_div_transform(&mut e);
        simplify(&mut e);
        // `simplify` can create symbolic constants, such as atan2(2, 1) from atan2(2 u, u).
        fold_symbolic_constants(&mut e);
        post_transform(&mut e);
        fuse_mul_add(&mut e);
        assert_eq!(e.ty, ValueType::Boolean);

        let vars = match relation_type {
            RelationType::ExplicitFunctionOfX(_) => e.vars.difference(VarSet::Y),
            RelationType::ExplicitFunctionOfY(_) => e.vars.difference(VarSet::X),
            RelationType::Parametric => e.vars.difference(VarSet::X | VarSet::Y),
            _ => e.vars,
        };
        let vars_ordered = [
            VarSet::M,
            VarSet::N,
            VarSet::N_THETA,
            VarSet::T,
            VarSet::X,
            VarSet::Y,
        ]
        .into_iter()
        .filter(|&v| vars.contains(v))
        .collect::<Vec<_>>();
        let var_index = vars_ordered
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as VarIndex))
            .collect::<HashMap<VarSet, VarIndex>>();

        let collector = CollectStatic::new(
            AssignSite::new(&e),
            CollectRealExprs::new(&e, vars),
            &var_index,
        );
        let terms = collector.terms.clone();
        let forms = collector.forms.clone();
        let n_terms = terms.len();
        let n_atom_forms = forms
            .iter()
            .filter(|f| matches!(f.kind, StaticFormKind::Atomic(_, _)))
            .count();

        let x_explicit = find_explicit_relation(&collector, &e, VarSet::X);
        let y_explicit = find_explicit_relation(&collector, &e, VarSet::Y);
        let magnitude_explicit = find_explicit_relation(&collector, &e, VarSet::X | VarSet::Y);

        let mut term_to_eval = vec![false; n_terms];
        for f in &forms {
            if let StaticFormKind::Atomic(_, i) = &f.kind {
                term_to_eval[i.get()] = true;
            }
        }
        if let Some(i) = x_explicit {
            term_to_eval[i.get()] = true;
        }
        if let Some(i) = y_explicit {
            term_to_eval[i.get()] = true;
        }

        let mut slf = Self {
            ast: e,
            terms,
            forms,
            n_atom_forms,
            ts: OptionalValueStore::new(n_terms),
            eval_count: 0,
            x_explicit,
            y_explicit,
            magnitude_explicit,
            term_to_eval,
            m_range,
            n_range,
            n_theta_range,
            t_range,
            relation_type,
            vars,
            vars_ordered,
            var_indices: VarIndices {
                m: var_index.get(&VarSet::M).copied(),
                n: var_index.get(&VarSet::N).copied(),
                n_theta: var_index.get(&VarSet::N_THETA).copied(),
                t: var_index.get(&VarSet::T).copied(),
                x: var_index.get(&VarSet::X).copied(),
                y: var_index.get(&VarSet::Y).copied(),
            },
        };
        slf.initialize();
        Ok(slf)
    }
}

/// Transforms an expression that contains r or θ into the equivalent expression
/// that contains only x, y and n_θ. When the result contains n_θ,
/// it actually represents a disjunction of expressions indexed by n_θ.
///
/// Precondition: [`pre_transform`] and then [`simplify`] have been applied to `e`.
fn expand_polar_coords(e: &mut Expr) {
    use {BinaryOp::*, NaryOp::*, TernaryOp::*, UnaryOp::*};
    let ctx = Context::builtin();

    let x = ctx.get_constant("x").unwrap();
    let y = ctx.get_constant("y").unwrap();
    let minus_x = Expr::negative(x.clone());
    let minus_y = Expr::negative(y.clone());
    let hypot = Expr::binary(Hypot, x.clone(), y.clone());
    let neg_hypot = Expr::negative(hypot.clone());
    let atan2 = Expr::ternary(
        IfThenElse,
        // Restrict the domain to x > -ε |y| to reduce the computational cost.
        Expr::unary(
            BooleLtZero,
            Expr::sum(vec![
                minus_x.clone(),
                Expr::product(vec![
                    Expr::constant(const_dec_interval!(-6.103515625e-05, -6.103515625e-05).into()),
                    Expr::unary(Abs, y.clone()),
                ]),
            ]),
        ),
        Expr::binary(Atan2, y.clone(), x.clone()),
        Expr::undefined(),
    );
    let anti_atan2 = Expr::ternary(
        IfThenElse,
        // Restrict the domain to x < ε |y| to reduce the computational cost.
        Expr::unary(
            BooleLtZero,
            Expr::sum(vec![
                x.clone(),
                Expr::product(vec![
                    Expr::constant(const_dec_interval!(-6.103515625e-05, -6.103515625e-05).into()),
                    Expr::unary(Abs, y.clone()),
                ]),
            ]),
        ),
        Expr::binary(Atan2, minus_y.clone(), minus_x.clone()),
        Expr::undefined(),
    );
    let two_pi_n_theta = Expr::product(vec![Expr::tau(), ctx.get_constant("<n-theta>").unwrap()]);

    // e11 = e /. {r → sqrt(x^2 + y^2), θ → 2π n_θ + atan2(y, x)}.
    let e11 = {
        let mut e = e.clone();
        let modified = replace_all(&mut e, |e| match e {
            var!(x) if x == "r" => Some(hypot.clone()),
            var!(x) if x == "theta" => Some(Expr::sum(vec![two_pi_n_theta.clone(), atan2.clone()])),
            _ => None,
        });
        if !modified {
            // `e` contains neither r nor θ.
            return;
        }
        e
    };

    // e12 = e /. {r → sqrt(x^2 + y^2), θ → π + 2π n_θ + atan2(-y, -x)}.
    let e12 = {
        let mut e = e.clone();
        replace_all(&mut e, |e| match e {
            var!(x) if x == "r" => Some(hypot.clone()),
            var!(x) if x == "theta" => Some(Expr::sum(vec![
                Expr::pi(),
                two_pi_n_theta.clone(),
                anti_atan2.clone(),
            ])),
            _ => None,
        });
        e
    };

    // e21 = e /. {r → -sqrt(x^2 + y^2), θ → 2π n_θ + atan2(-y, -x)}.
    let e21 = {
        let mut e = e.clone();
        replace_all(&mut e, |e| match e {
            var!(x) if x == "r" => Some(neg_hypot.clone()),
            var!(x) if x == "theta" => {
                Some(Expr::sum(vec![two_pi_n_theta.clone(), anti_atan2.clone()]))
            }
            _ => None,
        });
        e
    };

    // e22 = e /. {r → -sqrt(x^2 + y^2), θ → π + 2π n_θ + atan2(y, x)}.
    let e22 = {
        let mut e = e.clone();
        replace_all(&mut e, |e| match e {
            var!(x) if x == "r" => Some(neg_hypot.clone()),
            var!(x) if x == "theta" => Some(Expr::sum(vec![
                Expr::pi(),
                two_pi_n_theta.clone(),
                atan2.clone(),
            ])),
            _ => None,
        });
        e
    };

    *e = Expr::nary(OrN, vec![e11, e12, e21, e22]);
}

struct ExplicitRelationParts {
    op: ExplicitRelOp,
    y: Option<Expr>, // y op f(x)
    px: Vec<Expr>,   // P(x)
}

/// Tries to identify `e` as an explicit relation.
fn normalize_explicit_relation(
    e: &mut Expr,
    y_var: VarSet,
    x_var: VarSet,
) -> Option<ExplicitRelOp> {
    use {NaryOp::*, UnaryOp::*};

    let mut parts = ExplicitRelationParts {
        op: ExplicitRelOp::Eq,
        y: None,
        px: vec![],
    };

    if !normalize_explicit_relation_impl(e, &mut parts, y_var, x_var) {
        return None;
    }

    // If y op f(x) is an inequality, only the implicit algorithm can prove an equation in P(x)
    // by the intermediate value theorem. If y op f(x) is an equation, neither algorithm can,
    // and the explicit one is faster.
    if parts.op != ExplicitRelOp::Eq && parts.px.iter().any(contains_equation) {
        return None;
    }

    if let Some(y) = &mut parts.y {
        if !parts.px.is_empty() {
            let cond = Expr::unary(Boole, Expr::nary(AndN, parts.px));

            restrict_explicit_relation(y, cond);
        }

        *e = take(y);
        Some(parts.op)
    } else {
        None
    }
}

/// Returns `true` if `e` is an equation, or a conjunction or disjunction that contains one.
fn contains_equation(e: &Expr) -> bool {
    use {BinaryOp::*, NaryOp::*};

    match e {
        binary!(Eq, _, _) => true,
        nary!(AndN | OrN, es) => es.iter().any(contains_equation),
        _ => false,
    }
}

fn normalize_explicit_relation_impl(
    e: &Expr,
    parts: &mut ExplicitRelationParts,
    y_var: VarSet,
    x_var: VarSet,
) -> bool {
    use {BinaryOp::*, NaryOp::*};

    macro_rules! explicit_rel_op {
        () => {
            Eq | Ge | Gt | Le | Lt
        };
    }

    match e {
        binary!(op @ explicit_rel_op!(), y @ var!(_), e)
            if y.vars == y_var && x_var.contains(e.vars) =>
        {
            parts.y.is_none() && {
                parts.op = match op {
                    Eq => ExplicitRelOp::Eq,
                    Ge => ExplicitRelOp::Ge,
                    Gt => ExplicitRelOp::Gt,
                    Le => ExplicitRelOp::Le,
                    Lt => ExplicitRelOp::Lt,
                    _ => unreachable!(),
                };
                parts.y = Some(Expr::binary(ExplicitRel(parts.op), y.clone(), e.clone()));
                true
            }
        }
        binary!(op @ explicit_rel_op!(), e, y @ var!(_))
            if y.vars == y_var && x_var.contains(e.vars) =>
        {
            parts.y.is_none() && {
                parts.op = match op {
                    Eq => ExplicitRelOp::Eq,
                    Ge => ExplicitRelOp::Le,
                    Gt => ExplicitRelOp::Lt,
                    Le => ExplicitRelOp::Ge,
                    Lt => ExplicitRelOp::Gt,
                    _ => unreachable!(),
                };
                parts.y = Some(Expr::binary(ExplicitRel(parts.op), y.clone(), e.clone()));
                true
            }
        }
        nary!(AndN, es) => es
            .iter()
            .all(|e| normalize_explicit_relation_impl(e, parts, y_var, x_var)),
        e if x_var.contains(e.vars) => {
            parts.px.push(e.clone());
            true
        }
        _ => false,
    }
}

/// The parameters of parametric relations.
const PARAMS: VarSet = vars!(VarSet::M | VarSet::N | VarSet::T);

struct ParametricRelationParts {
    xt: Option<Expr>, // x = f(m, n, t)
    yt: Option<Expr>, // y = g(m, n, t)
    rt: Option<Expr>, // |x + i y| = r(m, n, t)
    pt: Vec<Expr>,    // P(m, n, t)
}

fn collect_conjuncts(e: &Expr) -> Vec<&Expr> {
    use NaryOp::*;

    match e {
        nary!(AndN, xs) => xs.iter().flat_map(collect_conjuncts).collect(),
        _ => vec![e],
    }
}

/// Returns `([a₁, …, aₙ], b)` such that `e` = a₁ v₁ + … + aₙ vₙ + b, where v₁, …, vₙ are
/// the variables named `names`, a₁, …, aₙ have no variables, and `b` depends only on `b_vars`,
/// if `e` is of this form.
///
/// The results are cached in `cache`, which is valid only for the same `names` and `b_vars`.
///
/// Precondition: `e` has been pre-transformed.
fn affine_parts<const N: usize>(
    e: &Expr,
    names: [&str; N],
    b_vars: VarSet,
    cache: &mut HashMap<Expr, Option<([Expr; N], Expr)>>,
) -> Option<([Expr; N], Expr)> {
    if let Some(parts) = cache.get(e) {
        return parts.clone();
    }
    let parts = affine_parts_impl(e, names, b_vars, cache);
    cache.insert(e.clone(), parts.clone());
    parts
}

fn affine_parts_impl<const N: usize>(
    e: &Expr,
    names: [&str; N],
    b_vars: VarSet,
    cache: &mut HashMap<Expr, Option<([Expr; N], Expr)>>,
) -> Option<([Expr; N], Expr)> {
    use NaryOp::*;

    // A part that is 0 is written as 0 rather than as 0 + 0 or c 0,
    // since `simplify` does not fold c 0 if c is complex.
    // The domains of the operands are kept by the parts that are not 0.
    let is_zero = |x: &Expr| matches!(x, constant!(a) if a.to_f64() == Some(0.0));

    let sum = |xs: Vec<Expr>| Expr::sum(xs.into_iter().filter(|x| !is_zero(x)).collect());

    match e {
        _ if b_vars.contains(e.vars) => Some((from_fn(|_| Expr::zero()), e.clone())),
        var!(v) if names.contains(&v.as_str()) => Some((
            names.map(|name| if v == name { Expr::one() } else { Expr::zero() }),
            Expr::zero(),
        )),
        nary!(Plus, xs) => {
            let parts = xs
                .iter()
                .map(|x| affine_parts(x, names, b_vars, cache))
                .collect::<Option<Vec<_>>>()?;
            Some((
                from_fn(|i| sum(parts.iter().map(|(a, _)| a[i].clone()).collect())),
                sum(parts.into_iter().map(|(_, b)| b).collect()),
            ))
        }
        nary!(Times, xs) => {
            let (cs, vs): (Vec<_>, Vec<_>) = xs.iter().partition(|x| x.constant);
            let [v] = vs[..] else {
                return None;
            };
            let (a, b) = affine_parts(v, names, b_vars, cache)?;
            let times = |x: Expr| {
                if is_zero(&x) {
                    x
                } else {
                    Expr::product(cs.iter().copied().cloned().chain([x]).collect())
                }
            };
            Some((a.map(times), times(b)))
        }
        _ => None,
    }
}

thread_local! {
    /// x + i y, pre-transformed and simplified.
    static X_PLUS_I_Y: Expr = {
        let mut e = parse_expr("x + i y", &[Context::builtin()]).unwrap();
        pre_transform(&mut e);
        simplify(&mut e);
        e
    };
}

/// Returns `true` if `e` is simplified to x + i y.
fn is_x_plus_i_y(e: &Expr) -> bool {
    let mut e = e.clone();
    simplify(&mut e);
    X_PLUS_I_Y.with(|z| e == *z)
}

/// Returns `(w, m)` such that the equation l = r is equivalent to both x + i y = w and x + i y = m,
/// if l − r can be reduced to the form a x + b y + c, where a, b ∈ ℂ are constants and c depends
/// only on the parameters, and the determinant Im(ā b) is certainly nonzero.
/// Returns `None` otherwise.
///
/// `w` is written so that its real and imaginary parts are tight, and `m` so that its magnitude is.
///
/// Precondition: `l` and `r` have been pre-transformed.
fn solve_for_x_plus_i_y(l: &Expr, r: &Expr) -> Option<(Expr, Expr)> {
    use {BinaryOp::*, UnaryOp::*};

    let mut cache = HashMap::new();
    let ([al, bl], cl) = affine_parts(l, ["x", "y"], PARAMS, &mut cache)?;
    let ([ar, br], cr) = affine_parts(r, ["x", "y"], PARAMS, &mut cache)?;
    let simplified = |mut x| {
        simplify(&mut x);
        x
    };
    // Simplified, since the subtraction leaves zeros, such as 0 in z^3 + (−1) 0,
    // which keep |z^3 + (−1) 0| from being expanded into |z|^3.
    let a = simplified(Expr::difference(al, ar));
    let b = simplified(Expr::difference(bl, br));
    let u = simplified(Expr::difference(cr, cl));

    let i = Expr::binary(Complex, Expr::zero(), Expr::one());
    let abs = |x| Expr::unary(Abs, x);
    let conj = |x| Expr::unary(Conj, x);
    let im = |x| Expr::unary(Im, x);
    let plus = |x, y| Expr::sum(vec![x, y]);
    let times = |x, y| Expr::product(vec![x, y]);
    let expanded = |mut x| {
        expand_complex_functions(&mut x);
        // `simplify` evaluates the constants, which can require Arb after the expansion.
        #[cfg(not(feature = "arb"))]
        if find_arb_only_expr(&x).is_some() {
            return None;
        }
        simplify(&mut x);
        Some(x)
    };

    // The real and imaginary parts of a x + b y = u form the system of linear equations
    // Re(a) x + Re(b) y = Re(u) and Im(a) x + Im(b) y = Im(u) in x and y,
    // whose coefficient matrix has the determinant Re(a) Im(b) − Im(a) Re(b) = Im(ā b).
    let d = im(times(conj(a.clone()), b.clone()));
    let d_value = expanded(d.clone())?.eval()?.clone();
    let d_value = d_value.interval_set();
    let d_positive = d_value.iter().all(|x| x.x.inf() > 0.0);
    let d_negative = d_value.iter().all(|x| x.x.sup() < 0.0);
    if d_value.decoration() < Decoration::Def || !d_positive && !d_negative {
        return None;
    }

    let is_zero = |x| expanded(abs(x)).is_some_and(|x| x.is_certainly_zero());
    if is_zero(Expr::difference(b.clone(), times(i.clone(), a.clone()))) {
        // a x + b y = a (x + i y) = u.
        let w = times(u, Expr::reciprocal(a));
        return Some((w.clone(), w));
    }
    if is_zero(plus(b.clone(), times(i.clone(), a.clone()))) {
        // a x + b y = a (x − i y) = u.
        let w = conj(times(u, Expr::reciprocal(a)));
        return Some((w.clone(), w));
    }

    // Cramer's rule applied to the real and imaginary parts of a x + b y = u gives
    // x = Im(b ū) / Im(ā b) and y = Im(ā u) / Im(ā b).
    let cramer = Expr::binary(
        Complex,
        im(times(b.clone(), conj(u.clone()))),
        im(times(conj(a.clone()), u.clone())),
    );
    // Solving a x + b y = u and ā x + b̄ y = ū for x + i y also gives
    // x + i y = (p u − q ū) / Im(ā b), where p = (ā + i b̄) / 2, q = (a + i b) / 2,
    // and Im(ā b) = |p|² − |q|². Substituting ū = u sgn(ū)² if |p| > |q|
    // and u = ū sgn(u)² otherwise, both of which also hold at u = 0, makes its magnitude
    // |u| times a factor that is bounded away from 0, unlike the magnitude of Cramer's form.
    let p = times(
        Expr::one_half(),
        plus(conj(a.clone()), times(i.clone(), conj(b.clone()))),
    );
    let q = times(Expr::one_half(), plus(a, times(i, b)));
    let sgn_sqr = |u| Expr::binary(Pow, Expr::unary(Sign, u), Expr::two());
    let polar = if d_positive {
        times(u.clone(), Expr::difference(p, times(q, sgn_sqr(conj(u)))))
    } else {
        times(conj(u.clone()), Expr::difference(times(p, sgn_sqr(u)), q))
    };
    Some((
        times(cramer, Expr::reciprocal(d.clone())),
        times(polar, Expr::reciprocal(d)),
    ))
}

/// Rewrites each equation or inequality `L op R` in the conjunction `e` to an equivalent one
/// that compares a variable v with −b / a, if L − R = a v + b, where a is a nonzero real constant,
/// and one of the following conditions is satisfied:
///
/// - `L op R` is an equation, v is x, y, r, or θ, and b depends only on the parameters.
/// - `L op R` is an equation, v is m, n, or t, and b is constant.
/// - `L op R` is an inequality, v is θ, m, n, or t, and b is constant.
///
/// If a = 0, `L op R` does not depend on v, and thus it cannot be solved for v.
///
/// Precondition: `e` has been pre-transformed.
fn isolate_variables(e: &mut Expr) {
    use {BinaryOp::*, NaryOp::*};

    let ctx = Context::builtin();

    match e {
        binary!(op @ (Eq | Ge | Gt | Le | Lt), l, r) => {
            // 3 x ≥ m can be proven at x = 1 and m = 3, while x ≥ m/3 cannot,
            // since 1/3 is not a floating-point number.
            let candidates: &[_] = if *op == Eq {
                &[
                    ("x", PARAMS),
                    ("y", PARAMS),
                    ("r", PARAMS),
                    ("theta", PARAMS),
                    ("m", VarSet::EMPTY),
                    ("n", VarSet::EMPTY),
                    ("t", VarSet::EMPTY),
                ]
            } else {
                &[
                    ("theta", VarSet::EMPTY),
                    ("m", VarSet::EMPTY),
                    ("n", VarSet::EMPTY),
                    ("t", VarSet::EMPTY),
                ]
            };
            for &(name, b_vars) in candidates {
                let var = ctx.get_constant(name).unwrap();
                if !(l.vars | r.vars).contains(var.vars)
                    || matches!(
                        (&*l, &*r),
                        (var!(v), f) | (f, var!(v)) if v == name && b_vars.contains(f.vars)
                    )
                {
                    // `L op R` does not contain v or is already solved for v.
                    continue;
                }
                let mut cache = HashMap::new();
                let Some(([al], bl)) = affine_parts(l, [name], b_vars, &mut cache) else {
                    continue;
                };
                let Some(([ar], br)) = affine_parts(r, [name], b_vars, &mut cache) else {
                    continue;
                };
                let a = Expr::difference(al, ar);
                if !a.is_certainly_nonzero() {
                    continue;
                }
                let minus_b = Expr::difference(br, bl);
                let c = Expr::product(vec![minus_b, Expr::reciprocal(a.clone())]);
                *e = match op {
                    Eq => Expr::binary(Eq, var, c),
                    _ if a.is_certainly_positive() => Expr::binary(*op, var, c),
                    _ if Expr::negative(a).is_certainly_positive() => Expr::binary(*op, c, var),
                    _ => continue,
                };
                return;
            }
        }
        nary!(AndN, xs) => {
            for x in xs {
                isolate_variables(x);
            }
            e.update_metadata();
        }
        _ => (),
    }
}

/// If `e` is of the form `r = f(m, n, t) ∧ θ = g(m, n, t) ∧ P(m, n, t)`,
/// replaces it with the equivalent relation
/// `x = f(m, n, t) cos(g(m, n, t)) ∧ y = f(m, n, t) sin(g(m, n, t)) ∧ P(m, n, t)`
/// and adds the redundant relation `(ExplicitRel(Eq) <|x + i y|> |f(m, n, t)|)`.
///
/// The equivalence follows from the definition that a point (x, y) satisfies a relation
/// in r and θ if and only if the relation holds for some real numbers r and θ such that
/// x = r cos θ and y = r sin θ. In particular, r can be negative,
/// and r = 0 identifies the origin regardless of θ.
///
/// Precondition: [`expand_complex_functions`] has been applied to `e`.
fn convert_polar_parametric_relation(e: &mut Expr) {
    use {BinaryOp::*, NaryOp::*, UnaryOp::*};

    let (polar, rest): (Vec<_>, Vec<_>) = collect_conjuncts(e)
        .into_iter()
        .partition(|c| c.vars.intersects(VarSet::X | VarSet::Y));
    let rhs = |name: &str| {
        polar.iter().find_map(|c| match c {
            binary!(Eq, var!(v), f) | binary!(Eq, f, var!(v))
                if v == name && PARAMS.contains(f.vars) =>
            {
                Some(f)
            }
            _ => None,
        })
    };
    let (f, g) = match (polar.len(), rhs("r"), rhs("theta")) {
        (2, Some(f), Some(g)) => (f, g),
        _ => return,
    };

    let ctx = Context::builtin();
    let mut es = vec![
        Expr::binary(
            Eq,
            ctx.get_constant("x").unwrap(),
            Expr::product(vec![f.clone(), Expr::unary(Cos, g.clone())]),
        ),
        Expr::binary(
            Eq,
            ctx.get_constant("y").unwrap(),
            Expr::product(vec![f.clone(), Expr::unary(Sin, g.clone())]),
        ),
        Expr::binary(
            ExplicitRel(ExplicitRelOp::Eq),
            ctx.get_constant("<|x + i y|>").unwrap(),
            Expr::unary(Abs, f.clone()),
        ),
    ];
    es.extend(rest.into_iter().cloned());
    *e = Expr::nary(AndN, es);
}

/// If `e` is of the form `x + i y = f(m, n, t) ∧ P(m, n, t)`, adds the redundant relation
/// `(ExplicitRel(Eq) <|x + i y|> |f(m, n, t)|)`, so that parametric graphing can discard
/// parameter blocks that are mapped outside the image, as well as pixels that they cannot reach.
///
/// If `e` is of the form `L = R ∧ P(m, n, t)` instead, where `L = R` is a complex equation
/// that [`solve_for_x_plus_i_y`] solves, rewrites `L = R` to x + i y = f(m, n, t) and adds
/// the relation, where |f(m, n, t)| is written with the expression for the magnitude
/// that [`solve_for_x_plus_i_y`] also returns.
///
/// Precondition: `e` has been pre-transformed.
fn add_magnitude_relation(e: &mut Expr) {
    use {BinaryOp::*, NaryOp::*};

    fn into_conjuncts(e: Expr) -> Vec<Expr> {
        match &e {
            nary!(AndN, xs) => xs.iter().cloned().flat_map(into_conjuncts).collect(),
            _ => vec![e],
        }
    }

    let ctx = Context::builtin();

    // The conjuncts that depend on x or y.
    let conjuncts = collect_conjuncts(e)
        .into_iter()
        .filter(|c| c.vars.intersects(VarSet::X | VarSet::Y))
        .collect::<Vec<_>>();
    let (equation, f) = match conjuncts[..] {
        [binary!(Eq, z, f)] | [binary!(Eq, f, z)]
            if PARAMS.contains(f.vars) && is_x_plus_i_y(z) =>
        {
            (None, f.clone())
        }
        [binary!(Eq, l, r)] if l.ty == ValueType::Complex || r.ty == ValueType::Complex => {
            let Some((w, m)) = solve_for_x_plus_i_y(l, r) else {
                return;
            };
            (Some(Expr::binary(Eq, X_PLUS_I_Y.with(Expr::clone), w)), m)
        }
        _ => return,
    };

    let mut es = into_conjuncts(take(e));
    if let Some(equation) = equation {
        let c = es
            .iter_mut()
            .find(|c| c.vars.intersects(VarSet::X | VarSet::Y))
            .unwrap();
        *c = equation;
    }
    es.push(Expr::binary(
        ExplicitRel(ExplicitRelOp::Eq),
        ctx.get_constant("<|x + i y|>").unwrap(),
        Expr::unary(UnaryOp::Abs, f),
    ));
    *e = Expr::nary(AndN, es);
}

/// Replaces `f` in `(ExplicitRel x f)` with `if(cond, f, undefined)`.
fn restrict_explicit_relation(rel: &mut Expr, cond: Expr) {
    let binary!(op, x, f) = rel else {
        unreachable!()
    };
    *rel = Expr::binary(
        *op,
        take(x),
        Expr::ternary(TernaryOp::IfThenElse, cond, take(f), Expr::undefined()),
    );
}

/// Tries to identify `e` as a parametric relation.
fn normalize_parametric_relation(e: &mut Expr) -> bool {
    use {NaryOp::*, UnaryOp::*};

    let mut parts = ParametricRelationParts {
        xt: None,
        yt: None,
        rt: None,
        pt: vec![],
    };

    if !normalize_parametric_relation_impl(e, &mut parts) {
        return false;
    }

    if let (Some(xt), Some(yt)) = &mut (parts.xt, parts.yt) {
        if !parts.pt.is_empty() {
            let cond = Expr::unary(Boole, Expr::nary(AndN, parts.pt));

            restrict_explicit_relation(xt, cond.clone());
            restrict_explicit_relation(yt, cond);
        }

        let mut es = vec![take(xt), take(yt)];
        es.extend(parts.rt);
        *e = Expr::nary(AndN, es);
        true
    } else {
        false
    }
}

fn normalize_parametric_relation_impl(e: &Expr, parts: &mut ParametricRelationParts) -> bool {
    use {BinaryOp::*, NaryOp::*};

    match e {
        binary!(Eq, x @ var!(_), e) | binary!(Eq, e, x @ var!(_))
            if x.vars == VarSet::X && PARAMS.contains(e.vars) =>
        {
            parts.xt.is_none() && {
                parts.xt = Some(Expr::binary(
                    ExplicitRel(ExplicitRelOp::Eq),
                    x.clone(),
                    e.clone(),
                ));
                true
            }
        }
        binary!(Eq, y @ var!(_), e) | binary!(Eq, e, y @ var!(_))
            if y.vars == VarSet::Y && PARAMS.contains(e.vars) =>
        {
            parts.yt.is_none() && {
                parts.yt = Some(Expr::binary(
                    ExplicitRel(ExplicitRelOp::Eq),
                    y.clone(),
                    e.clone(),
                ));
                true
            }
        }
        binary!(ExplicitRel(_), _, _) => {
            // Added by `convert_polar_parametric_relation` or `add_magnitude_relation`.
            parts.rt.is_none() && {
                parts.rt = Some(e.clone());
                true
            }
        }
        nary!(AndN, es) => es
            .iter()
            .all(|e| normalize_parametric_relation_impl(e, parts)),
        e if PARAMS.contains(e.vars) => {
            parts.pt.push(e.clone());
            true
        }
        _ => false,
    }
}

fn normalize_implicit_relation(e: &mut Expr) {
    use {BinaryOp::*, NaryOp::*, UnaryOp::*};

    *e = match &*e {
        nary!(AndN, es) if es.iter().all(|x| matches!(x, binary!(_, _, _))) => {
            let mut equations = vec![];
            let mut non_equations = vec![];
            for e in es {
                match e {
                    binary!(Ge | Gt | Le | Lt, _, _)
                    | unary!(Not, binary!(Eq | Ge | Gt | Le | Lt, _, _)) => {
                        non_equations.push(e.clone())
                    }
                    _ => equations.push(e.clone()),
                }
            }
            match non_equations.len() {
                0 => (),
                1 => equations.extend(non_equations),
                _ => equations.push(Expr::binary(
                    Eq,
                    Expr::unary(Boole, Expr::nary(AndN, non_equations)),
                    Expr::one(),
                )),
            }
            Expr::nary(AndN, equations)
        }
        nary!(OrN, es) => Expr::nary(
            OrN,
            es.iter()
                .map(|e| {
                    let mut e = e.clone();
                    normalize_implicit_relation(&mut e);
                    e
                })
                .collect(),
        ),
        _ => return,
    };
}

/// Determines the type of the relation. If it is [`RelationType::ExplicitFunctionOfX`],
/// [`RelationType::ExplicitFunctionOfY`], or [`RelationType::Parametric`],
/// normalizes the explicit part(s) of the relation to the form `(ExplicitRel x f(x))`,
/// where `x` is a variable and `f(x)` is a function of `x`.
fn relation_type(e: &mut Expr) -> RelationType {
    use RelationType::*;

    if normalize_parametric_relation(e) {
        Parametric
    } else if let Some(op) = normalize_explicit_relation(e, VarSet::Y, VarSet::X) {
        ExplicitFunctionOfX(op)
    } else if let Some(op) = normalize_explicit_relation(e, VarSet::X, VarSet::Y) {
        ExplicitFunctionOfY(op)
    } else {
        normalize_implicit_relation(e);
        Implicit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rug::Rational;

    #[test]
    #[cfg(not(feature = "arb"))]
    fn arb_only_functions() {
        fn f(rel: &str) -> bool {
            rel.parse::<Relation>().is_ok()
        }

        assert!(f("y = erf(x)"));
        assert!(f("y = sinc(x)"));
        assert!(!f("y = Ai(x)"));
        assert!(!f("y = J(0, x)"));
        assert!(!f("y = zeta(x)"));
        assert!(!f("sin(x + i y)/(x + i y) = 0"));
        assert!(!f("y = J(Ai(0), x)"));
        assert!(!f("y = W(zeta(2), x)"));
        assert!(!f("y = Gamma(Ai(0), x)"));
        assert!(!f("y = Li(2, x)"));
        assert!(!f("y = E(x, 1/2)"));
        assert!(!f("y = F(x, 1/2)"));
    }

    #[test]
    #[cfg(feature = "arb")]
    fn invalid_argument() {
        fn f(rel: &str) -> bool {
            rel.parse::<Relation>().is_ok()
        }

        for name in ["I", "J", "K", "Y"] {
            assert!(f(&format!("y = {}(0, x)", name)));
            assert!(f(&format!("y = {}(-3/2, x)", name)));
            assert!(!f(&format!("y = {}(1/3, x)", name)));
            assert!(f(&format!("y = {}(sqrt(2)^2, x)", name)));
            assert!(f(&format!("y = {}(2^(3/2)/2^(3/2), x)", name)));
            assert!(!f(&format!("y = {}(log(e^2), x)", name)));
            assert!(!f(&format!("y = {}(x, 1)", name)));
            assert!(!f(&format!("y = {}(n, x)", name)));
        }
        assert!(f("y = En(2.1, x)"));
        assert!(!f("y = En(x, 1)"));
        for name in ["Γ", "γ", "P", "Q", "P⁻¹", "Q⁻¹"] {
            assert!(f(&format!("y = {}(1.5, x)", name)));
            assert!(f(&format!("y = {}(1/3, x)", name)));
            assert!(f(&format!("y = {}(log(e^2), x)", name)));
            assert!(!f(&format!("y = {}(1/0, x)", name)));
            assert!(!f(&format!("y = {}(x, 1)", name)));
        }
        assert!(f("y = I⁻¹(x, 1/3, 2)"));
        assert!(!f("y = I⁻¹(x, y, 2)"));
        assert!(!f("y = I⁻¹(x, 2, y)"));
        assert!(f("y = W(x)"));
        assert!(f("y = W(0, x)"));
        assert!(f("y = W(-1, x)"));
        assert!(!f("y = W(1, x)"));
        assert!(!f("y = W(1, 2)"));
        assert!(!f("y = W(x, 1)"));
        assert!(f("y = Π(1/3, x)"));
        assert!(f("y = Π(-2, x, y)"));
        assert!(!f("y = Π(x, 1/2)"));
        assert!(!f("y = Π(x, 1, 1/2)"));
        assert!(f("y = ψ(0, x)"));
        assert!(f("y = ψ(2^32 - 1, x)"));
        assert!(!f("y = ψ(-1, x)"));
        assert!(!f("y = ψ(1/2, x)"));
        assert!(!f("y = ψ(2^32, x)"));
        assert!(!f("y = ψ(x, 1)"));
        assert!(f("y = Li(1/2, x)"));
        assert!(f("y = Li(3, x)"));
        assert!(f("y = Li(2^63 - 1024, x)"));
        assert!(f("y = Li(0, x)"));
        assert!(f("y = Li(-1/2, x)"));
        assert!(f("y = Li(-2^63 + 1024, x)"));
        assert!(f("y = Li(1/3, x)"));
        assert!(f("y = Li(-sqrt(2), x)"));
        assert!(!f("y = Li(2^63, x)"));
        assert!(!f("y = Li(-2^63, x)"));
        assert!(!f("y = Li(10^19, 1/4)"));
        assert!(!f("y = Li(x, 1)"));
    }

    #[test]
    fn evaluation_form() {
        fn f(rel: &str) -> String {
            format!("{}", rel.parse::<Relation>().unwrap().ast().dump_short())
        }

        assert_eq!(f("y = ⌊2/3 n⌋"), "(Eq (Sub y (Floor (Div (Mul 2 n) 3))) 0)");
        assert_eq!(
            f("y = ⌊n/3 + 1⌋"),
            "(Eq (Sub y (Floor (Div (Add 3 n) 3))) 0)"
        );
        assert_eq!(
            f("y = ⌊m/3 + 3/4 n⌋"),
            "(Eq (Sub y (Floor (MulAdd 0.75 n (Div m 3)))) 0)"
        );

        // The rewrites for evaluation are followed by simplification, e.g., the constants are folded.
        assert_eq!(
            f("y = 3 / (x + 2 i x)"),
            "(ExplicitRel(Eq) y (IfThenElse (BooleEqZero (Div @ x)) (Div @ x) @))"
        );
        assert_eq!(
            f("y = 2 x / (y + i y)"),
            "(And (Eq (Div x y) 0) (Eq (Add y (Div (Neg x) y)) 0))"
        );
        // atan2 is split after ReRecip is rewritten.
        assert_eq!(f("y = arg(2/(x - i x))"), "(ExplicitRel(Eq) y (IfThenElse (BooleLtZero (Div -1 x)) @ (IfThenElse (BooleLtZero (Recip x)) @ @)))");
        // The totally defined factors are moved into the conditional wherever they are.
        assert_eq!(f("y = sin(x) sqrt(x + 1) if(x < 0, 0, cos(x))"), "(ExplicitRel(Eq) y (Mul (Sqrt (Add 1 x)) (IfThenElse (BooleLtZero x) 0 (Mul (Cos x) (Sin x)))))");
        // The rewrites also apply to the forms created by `factor_integer_params`
        // and `sub_div_transform`.
        assert_eq!(f("y = atan2(2 n + 2, n + 1) + x"), "(Eq (Sub y (Add x (IfThenElse (BooleLtZero (Neg (Add 1 n))) @ (IfThenElse (BooleLtZero (Add 1 n)) @ @)))) 0)");
        assert_eq!(f("y = atan2(2/3 n + 2/3, n + 1) + x"), "(Eq (Sub y (Add x (IfThenElse (BooleLtZero (Neg (Add 1 n))) @ (IfThenElse (BooleLtZero (Add 1 n)) @ @)))) 0)");
        assert_eq!(f("y = x/(x^2 + 1) if(x < 0, 0, sin(x))"), "(ExplicitRel(Eq) y (Div (IfThenElse (BooleLtZero x) 0 (Mul x (Sin x))) (Add 1 (Sqr x))))");
        // x is moved into the innermost conditional.
        assert_eq!(f("y = x if(x < 0, 0, sin(x) if(x < 1, 0, x))"), "(ExplicitRel(Eq) y (IfThenElse (BooleLtZero x) 0 (IfThenElse (BooleLtZero (Add -1 x)) 0 (Mul (Sqr x) (Sin x)))))");
        // Nullary operations are folded into the constants around them.
        assert_eq!(f("y = 2 e x + e^x - e^x"), "(ExplicitRel(Eq) y (Mul @ x))");
        // exp(1) created by `ExpandComplexFunctions` is written as e as well.
        assert_eq!(
            f("y = |exp(1 + i sin(x))| x - e x"),
            "(ExplicitRel(Eq) y 0)"
        );
    }

    #[test]
    fn magnitude_relation() {
        fn f(rel: &str) -> bool {
            rel.parse::<Relation>()
                .unwrap()
                .magnitude_explicit
                .is_some()
        }

        assert!(f("x + i y = (t + i)^3"));
        assert!(f("x + i y = t exp(i t)"));
        assert!(f("x + i y = (t + i)^3 && t > 0 && t > 1"));
        assert!(f("t > 0 && t > 1 && x + i y = (t + i)^3"));
        assert!(f("x + i y = t + i/t"));
        assert!(f("2(x + i y) = exp(i t)"));
        assert!(f("(1 + 2i)(x + i y) + 3 = exp(i t) && 0 < t < 1"));
        assert!(f("x + 2 i y = exp(i t)"));
        assert!(f("(1 + i) x + (2 - i) y = exp(i t)"));
        assert!(!f("(1 + i)(x + y) = exp(i t)"));
        assert!(!f("x = t^3 && y = t^2"));
        assert!(f("r = cos(t) && θ = sin(t)"));
    }

    #[test]
    fn relation_type() {
        use {ExplicitRelOp::*, RelationType::*};

        fn f(rel: &str) -> RelationType {
            rel.parse::<Relation>().unwrap().relation_type()
        }

        assert_eq!(f("y = 1"), ExplicitFunctionOfX(Eq));
        assert_eq!(f("y ≥ 1"), ExplicitFunctionOfX(Ge));
        assert_eq!(f("y > 1"), ExplicitFunctionOfX(Gt));
        assert_eq!(f("y ≤ 1"), ExplicitFunctionOfX(Le));
        assert_eq!(f("y < 1"), ExplicitFunctionOfX(Lt));
        assert_eq!(f("1 = y"), ExplicitFunctionOfX(Eq));
        assert_eq!(f("1 ≤ y"), ExplicitFunctionOfX(Ge));
        assert_eq!(f("1 < y"), ExplicitFunctionOfX(Gt));
        assert_eq!(f("1 ≥ y"), ExplicitFunctionOfX(Le));
        assert_eq!(f("1 > y"), ExplicitFunctionOfX(Lt));
        assert_eq!(f("y = sin(x)"), ExplicitFunctionOfX(Eq));
        assert_eq!(f("y = sin(x) && 0 < x < 1 < 2"), ExplicitFunctionOfX(Eq));
        assert_eq!(f("0 < x < 1 < 2 && sin(x) = y"), ExplicitFunctionOfX(Eq));
        assert_eq!(f("x = 1"), ExplicitFunctionOfY(Eq));
        assert_eq!(f("x ≥ 1"), ExplicitFunctionOfY(Ge));
        assert_eq!(f("x > 1"), ExplicitFunctionOfY(Gt));
        assert_eq!(f("x ≤ 1"), ExplicitFunctionOfY(Le));
        assert_eq!(f("x < 1"), ExplicitFunctionOfY(Lt));
        assert_eq!(f("1 = x"), ExplicitFunctionOfY(Eq));
        assert_eq!(f("1 ≤ x"), ExplicitFunctionOfY(Ge));
        assert_eq!(f("1 < x"), ExplicitFunctionOfY(Gt));
        assert_eq!(f("1 ≥ x"), ExplicitFunctionOfY(Le));
        assert_eq!(f("1 > x"), ExplicitFunctionOfY(Lt));
        assert_eq!(f("x = sin(y)"), ExplicitFunctionOfY(Eq));
        assert_eq!(f("x = sin(y) && 0 < y < 1 < 2"), ExplicitFunctionOfY(Eq));
        assert_eq!(f("0 < y < 1 < 2 && sin(y) = x"), ExplicitFunctionOfY(Eq));
        assert_eq!(f("1 < 2"), Implicit);
        assert_eq!(f("x y = 0"), Implicit);
        assert_eq!(f("y = sin(x y)"), Implicit);
        assert_eq!(f("sin(x) = 0"), Implicit);
        assert_eq!(f("sin(y) = 0"), Implicit);
        assert_eq!(f("!(y = sin(x))"), Implicit);
        assert_eq!(f("!(x = sin(y))"), Implicit);
        assert_eq!(f("!(!(y = sin(x)) || !(0 < x))"), ExplicitFunctionOfX(Eq));
        assert_eq!(f("y = sin(x) && y = cos(x)"), Implicit);
        assert_eq!(f("y > 1 && sin(x) = 0"), Implicit);
        assert_eq!(f("y > 1 && (x = 1/3 || sin(x) = 0)"), Implicit);
        assert_eq!(f("y > 1 && !(sin(x) = 0)"), ExplicitFunctionOfX(Gt));
        assert_eq!(f("y > 1 && x = 1/3"), ExplicitFunctionOfY(Eq));
        #[cfg(feature = "arb")]
        assert_eq!(f("sin(x + i y)/(x + i y) + 1 = 0"), Implicit);
        assert_eq!(f("y = sin(x) || y = cos(x)"), Implicit);
        assert_eq!(f("r = 1"), Implicit);
        assert_eq!(f("x = θ"), Implicit);
        assert_eq!(f("x = theta"), Implicit);
        assert_eq!(f("x = m + n"), Implicit);
        assert_eq!(f("x = 1 && y = 1"), Parametric); // For plotting a point with inexact coordinates.
        assert_eq!(f("x = 1 && y = m + n"), Parametric);
        assert_eq!(f("x = m + n && y = 1"), Parametric);
        assert_eq!(f("x = 1 && y = sin(t)"), Parametric);
        assert_eq!(f("x = cos(t) && y = 1"), Parametric);
        assert_eq!(f("x = cos(t) && y = sin(t)"), Parametric);
        assert_eq!(f("sin(t) = y && cos(t) = x"), Parametric);
        assert_eq!(f("x = cos(t) && y = sin(t) && 0 < t < 1 < 2"), Parametric);
        assert_eq!(f("0 < t < 1 < 2 && sin(t) = y && cos(t) = x"), Parametric);
        assert_eq!(f("x = t && y = t && x = 2t"), Implicit);
        assert_eq!(f("x + i y = exp(i t)"), Parametric);
        assert_eq!(f("r = 1 && θ = 1"), Parametric);
        assert_eq!(f("r = cos(t) && θ = sin(t)"), Parametric);
        assert_eq!(f("sin(t) = θ && cos(t) = r"), Parametric);
        assert_eq!(f("r = cos(t) && θ = sin(t) && 0 < t < 1 < 2"), Parametric);
        assert_eq!(f("0 < t < 1 < 2 && sin(t) = θ && cos(t) = r"), Parametric);
        assert_eq!(f("r = m + n && θ = t"), Parametric);
        assert_eq!(f("r = t && θ = t && r < 1"), Implicit);
        assert_eq!(f("r = t && θ = t && x = 1"), Implicit);
        assert_eq!(f("r = t && y = t"), Implicit);
        assert_eq!(f("r = t && θ = 1 + i"), Parametric);
        assert_eq!(f("r = 1 + i t && θ = t"), Parametric);
        assert_eq!(f("2x - 1 = cos(t) && y/3 = sin(t)"), Parametric);
        assert_eq!(f("t = 2x + 1 && y = t"), Parametric);
        assert_eq!(f("-x = t && y = t"), Parametric);
        assert_eq!(f("2x = x + t && y = t"), Parametric);
        assert_eq!(f("x = 2x + t && y = t"), Parametric);
        assert_eq!(f("x + 2 i y = (t + i n/10)^3"), Parametric);
        assert_eq!(f("2(x + i y) = exp(i t)"), Parametric);
        assert_eq!(f("(1 + 2i)(x + i y) + 3 = exp(i t)"), Parametric);
        assert_eq!(f("(1 + i) x + (2 - i) y = exp(i t)"), Parametric);
        assert_eq!(f("sqrt(2) x = t && y = t"), Parametric);
        assert_eq!(f("r = t && 2θ = t"), Parametric);
        assert_eq!(f("t x = 0 && y = t"), Implicit);
        assert_eq!(f("x - x + 1 = t && y = t"), Implicit);
        assert_eq!(f("(exp(log(2)) - 2) x + 1 = t && y = t"), Implicit);
        assert_eq!(
            f("(sqrt(2) - 1.4142135623730950488) x = t && y = t"),
            Implicit
        );
        assert_eq!(f("x + sin(x) = t && y = t"), Implicit);
        assert_eq!(f("x/0 = t && y = t"), Implicit);
        assert_eq!(f("(1/(exp(log(2)) - 2)) x = t && y = t"), Implicit);
        assert_eq!(f("(1 + i)(x + y) = exp(i t)"), Implicit);
    }

    #[test]
    fn isolate_variables() {
        // Returns the variable that the equation is solved for and the solution at t = 6.
        fn f(rel: &str) -> Option<(String, f64)> {
            let mut e = parse_expr(rel, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            simplify(&mut e);
            let before = e.clone();
            super::isolate_variables(&mut e);
            if e == before {
                return None;
            }
            let binary!(BinaryOp::Eq, var!(v), x) = &e else {
                panic!();
            };
            let mut x = x.clone();
            replace_all(&mut x, |e| match e {
                var!(t) if t == "t" => Some(Expr::constant(Rational::from(6).into())),
                _ => None,
            });
            Some((v.clone(), x.eval()?.to_f64()?))
        }

        assert_eq!(f("t = 2x + 1"), Some(("x".into(), 2.5)));
        assert_eq!(f("-x = t"), Some(("x".into(), -6.0)));
        assert_eq!(f("3 - x = 2x + t"), Some(("x".into(), -1.0)));
        assert_eq!(f("x = 2x + t"), Some(("x".into(), -6.0)));
        assert_eq!(f("y/3 - 1 = t"), Some(("y".into(), 21.0)));
        assert_eq!(f("2r + 1 = t"), Some(("r".into(), 2.5)));
        assert_eq!(f("2θ = t"), Some(("theta".into(), 3.0)));
        assert_eq!(f("x = t"), None);
        assert_eq!(f("x + y = t"), None);
        assert_eq!(f("x + sin(x) = t"), None);
        assert_eq!(f("t x = 0"), None);
        assert_eq!(f("x - x + 1 = t"), None);
        assert_eq!(f("x/0 = t"), None);
        assert_eq!(f("(exp(log(2)) - 2) x + 1 = t"), None);

        // Returns the simplified result.
        fn g(rel: &str) -> String {
            let mut e = parse_expr(rel, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            super::isolate_variables(&mut e);
            simplify(&mut e);
            format!("{}", e.dump_short())
        }

        assert_eq!(g("2t - 3 > 0"), "(Gt t 1.5)");
        assert_eq!(g("3 - 2t ≥ 1"), "(Ge 1 t)");
        assert_eq!(g("n ≤ 3 - n"), "(Le n 1.5)");
        assert_eq!(g("2θ < 3"), "(Lt theta 1.5)");
        assert_eq!(g("2r < 3"), "(Lt (Times 2 r) 3)");
        assert_eq!(g("2t < n"), "(Lt (Times 2 t) n)");
    }

    #[test]
    fn solve_for_x_plus_i_y() {
        // Returns the solution x + i y of the equation at t = 6,
        // after testing that the magnitude is consistent with it.
        fn f(rel: &str) -> Option<(f64, f64)> {
            let mut e = parse_expr(rel, &[Context::builtin()]).unwrap();
            pre_transform(&mut e);
            let binary!(BinaryOp::Eq, l, r) = &e else {
                panic!();
            };
            let (mut w, m) = super::solve_for_x_plus_i_y(l, r)?;
            let mut m_sqr = Expr::binary(BinaryOp::Pow, Expr::unary(UnaryOp::Abs, m), Expr::two());
            for e in [&mut w, &mut m_sqr] {
                replace_all(e, |e| match e {
                    var!(t) if t == "t" => Some(Expr::constant(Rational::from(6).into())),
                    _ => None,
                });
                expand_complex_functions(e);
                simplify(e);
            }
            let binary!(BinaryOp::Complex, x, y) = &w else {
                panic!();
            };
            let (x, y) = (x.eval()?.to_f64()?, y.eval()?.to_f64()?);
            let m_sqr = m_sqr.eval().unwrap();
            assert!(m_sqr
                .interval_set()
                .iter()
                .any(|a| a.x.contains(x * x + y * y)));
            Some((x, y))
        }

        assert_eq!(f("(1 + i)(x + i y) = t + 2i"), Some((4.0, -2.0)));
        assert_eq!(f("(x + i y - 2)/(1 + i) = t"), Some((8.0, 6.0)));
        assert_eq!(f("x + 2i y = t + i t"), Some((6.0, 3.0)));
        assert_eq!(f("(1 + i) x + (1 - i) y = t"), Some((3.0, 3.0)));
        // Im(ā b) > 0 and Im(ā b) < 0, where p and q are not real.
        assert_eq!(f("(1 + i) x + 2i y = t - 4 + 4i"), Some((2.0, 1.0)));
        assert_eq!(f("(1 + i) x + (2 - i) y = t - 1 - i"), Some((1.0, 2.0)));
        assert_eq!(f("(1 + i)(x - i y) = t + 2i"), Some((4.0, 2.0)));
        assert_eq!(f("x + y = t + i"), None);
        assert_eq!(f("(1 + i)(x + y) = t"), None);
    }

    #[test]
    fn vars() {
        fn f(rel: &str) -> VarSet {
            rel.parse::<Relation>().unwrap().vars()
        }

        assert_eq!(f("x = 0"), VarSet::EMPTY);
        assert_eq!(f("y = 0"), VarSet::EMPTY);
        assert_eq!(f("r = 0"), VarSet::X | VarSet::Y);
        assert_eq!(f("θ = 0"), VarSet::X | VarSet::Y | VarSet::N_THETA);
        assert_eq!(f("m = 0"), VarSet::M);
        assert_eq!(f("n = 0"), VarSet::N);
        assert_eq!(f("t = 0"), VarSet::T);
    }
}
