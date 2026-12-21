use crate::{
    ast::{BinaryOp, ExplicitRelOp, Expr, NaryOp, TernaryOp, UnaryOp, ValueType},
    binary, bool_constant, constant,
    context::Context,
    error,
    eval_cache::{EvalExplicitCache, EvalImplicitCache, EvalParametricCache, MaximalTermCache},
    eval_result::{EvalArgs, EvalExplicitResult, EvalParametricResult, EvalResult},
    geom::{TransformInPlace, Transformation1D},
    interval_set::TupperIntervalSet,
    nary, nullary,
    ops::{OptionalValueStore, StaticForm, StaticFormKind, StaticTerm, StaticTermKind, StoreIndex},
    parse::{format_error, parse_expr},
    pown, rational_ops,
    real::{Real, RealUnit},
    rootn, ternary, unary, uninit, var, vars,
    vars::{VarIndex, VarSet, VarType},
    visit::*,
};
use inari::{const_dec_interval, const_interval, interval, DecInterval, Decoration, Interval};
use itertools::Itertools;
use rug::{Integer, Rational};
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
            // see `FoldSymbolicConstants`.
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
        PreTransform::default().visit_expr_mut(&mut e);
        NormalizeNotExprs::default().visit_expr_mut(&mut e);
        // Before the expansion, which makes the right-hand sides tight for large parameter values.
        isolate_coordinate_variables(&mut e);
        add_magnitude_relation(&mut e);
        expand_complex_functions(&mut e);
        #[cfg(not(feature = "arb"))]
        if let Some(e) = find_arb_only_expr(&e) {
            return Err(arb_only_error(s, e));
        }
        simplify(&mut e);
        // For the equations obtained by the expansion of complex equations.
        isolate_coordinate_variables(&mut e);
        convert_polar_parametric_relation(&mut e);
        let mut param_ranges = ParamRanges::new();
        param_ranges.refine_with(&e);
        let relation_type = relation_type(&mut e);
        NormalizeRelationalExprs::default().visit_expr_mut(&mut e);
        ExpandBoole::default().visit_expr_mut(&mut e);
        simplify(&mut e);
        ModEqTransform::default().visit_expr_mut(&mut e);
        simplify(&mut e);

        let m_range = {
            let period = function_period(&e, VarSet::M);
            if let Some(period) = &period {
                if let Some(q) = period.rational() {
                    if q.is_zero() {
                        const_interval!(0.0, 0.0)
                    } else {
                        interval!(&format!("[0,{}]", Integer::from(q.numer() - 1))).unwrap()
                    }
                } else {
                    Interval::ENTIRE
                }
            } else {
                Interval::ENTIRE
            }
        }
        .intersection(param_ranges.m_range);

        let n_range = {
            let period = function_period(&e, VarSet::N);
            if let Some(period) = &period {
                if let Some(q) = period.rational() {
                    if q.is_zero() {
                        const_interval!(0.0, 0.0)
                    } else {
                        interval!(&format!("[0,{}]", Integer::from(q.numer() - 1))).unwrap()
                    }
                } else {
                    Interval::ENTIRE
                }
            } else {
                Interval::ENTIRE
            }
        }
        .intersection(param_ranges.n_range);

        let n_theta_range = {
            let period = function_period(&e, VarSet::N_THETA);
            if let Some(period) = &period {
                let (q, unit) = period.rational_unit().unwrap();
                if q.is_zero() {
                    const_interval!(0.0, 0.0)
                } else {
                    match unit {
                        RealUnit::One => Interval::ENTIRE,
                        RealUnit::Pi => interval!(&format!(
                            "[0,{}]",
                            Integer::from(Rational::from(q / 2).numer() - 1)
                        ))
                        .unwrap(),
                    }
                }
            } else {
                Interval::ENTIRE
            }
        };
        assert_eq!(n_theta_range.trunc(), n_theta_range);

        let t_range = {
            let period = function_period(&e, VarSet::T);
            if let Some(period) = &period {
                let (q, unit) = period.rational_unit().unwrap();
                match unit {
                    RealUnit::One => interval!(&format!("[0,{}]", q)).unwrap(),
                    RealUnit::Pi => interval!(&format!("[0,{}]", q)).unwrap() * Interval::PI,
                }
            } else {
                Interval::ENTIRE
            }
        }
        .intersection(param_ranges.t_range);

        expand_polar_coords(&mut e);
        simplify(&mut e);
        HornerForm::default().visit_expr_mut(&mut e);
        FoldSymbolicConstants::default().visit_expr_mut(&mut e);
        simplify(&mut e);
        FactorIntegerParams::default().visit_expr_mut(&mut e);
        SubDivTransform::default().visit_expr_mut(&mut e);
        simplify(&mut e);
        // `simplify` can create symbolic constants, such as atan2(2, 1) from atan2(2 u, u).
        FoldSymbolicConstants::default().visit_expr_mut(&mut e);
        PostTransform::default().visit_expr_mut(&mut e);
        FuseMulAdd::default().visit_expr_mut(&mut e);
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
/// Precondition: [`PreTransform`] and then [`simplify`] have been applied to `e`.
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
        let mut v = ReplaceAll::new(|e| match e {
            var!(x) if x == "r" => Some(hypot.clone()),
            var!(x) if x == "theta" => Some(Expr::sum(vec![two_pi_n_theta.clone(), atan2.clone()])),
            _ => None,
        });
        v.visit_expr_mut(&mut e);
        if !v.modified {
            // `e` contains neither r nor θ.
            return;
        }
        e
    };

    // e12 = e /. {r → sqrt(x^2 + y^2), θ → π + 2π n_θ + atan2(-y, -x)}.
    let e12 = {
        let mut e = e.clone();
        let mut v = ReplaceAll::new(|e| match e {
            var!(x) if x == "r" => Some(hypot.clone()),
            var!(x) if x == "theta" => Some(Expr::sum(vec![
                Expr::pi(),
                two_pi_n_theta.clone(),
                anti_atan2.clone(),
            ])),
            _ => None,
        });
        v.visit_expr_mut(&mut e);
        e
    };

    // e21 = e /. {r → -sqrt(x^2 + y^2), θ → 2π n_θ + atan2(-y, -x)}.
    let e21 = {
        let mut e = e.clone();
        let mut v = ReplaceAll::new(|e| match e {
            var!(x) if x == "r" => Some(neg_hypot.clone()),
            var!(x) if x == "theta" => {
                Some(Expr::sum(vec![two_pi_n_theta.clone(), anti_atan2.clone()]))
            }
            _ => None,
        });
        v.visit_expr_mut(&mut e);
        e
    };

    // e22 = e /. {r → -sqrt(x^2 + y^2), θ → π + 2π n_θ + atan2(y, x)}.
    let e22 = {
        let mut e = e.clone();
        let mut v = ReplaceAll::new(|e| match e {
            var!(x) if x == "r" => Some(neg_hypot.clone()),
            var!(x) if x == "theta" => Some(Expr::sum(vec![
                Expr::pi(),
                two_pi_n_theta.clone(),
                atan2.clone(),
            ])),
            _ => None,
        });
        v.visit_expr_mut(&mut e);
        e
    };

    *e = Expr::nary(OrN, vec![e11, e12, e21, e22]);
}

/// Returns the period of a function of a variable t,
/// i.e., a real number p that satisfies (e /. t → t + p) = e.
/// If the period is 0, the expression is independent of the variable.
///
/// Precondition: [`PreTransform`] and then [`simplify`] have been applied to `e`.
fn function_period(e: &Expr, variable: VarSet) -> Option<Real> {
    function_period_impl(e, variable, &mut HashMap::new())
}

/// The same as [`function_period`], where `cache` holds the periods of the shared nodes
/// by their addresses.
fn function_period_impl(
    e: &Expr,
    variable: VarSet,
    cache: &mut HashMap<usize, Option<Real>>,
) -> Option<Real> {
    use {BinaryOp::*, NaryOp::*, UnaryOp::*};

    fn common_period(xp: Real, yp: Real) -> Option<Real> {
        match (xp.rational_unit(), yp.rational_unit()) {
            (Some((q, _)), _) if q.is_zero() => Some(yp),
            (_, Some((r, _))) if r.is_zero() => Some(xp),
            (Some((q, q_unit)), Some((r, r_unit))) if q_unit == r_unit => Some(Real::from((
                rational_ops::lcm(q.clone(), r.clone()).unwrap(),
                q_unit,
            ))),
            _ => None,
        }
    }

    fn generic_function_period(
        e: &Expr,
        variable: VarSet,
        cache: &mut HashMap<usize, Option<Real>>,
    ) -> Option<Real> {
        match e {
            bool_constant!(_) | constant!(_) | nullary!(_) => Some(Real::zero()),
            x @ var!(_) if x.vars.contains(variable) => None,
            var!(_) => Some(Real::zero()),
            unary!(_, x) => function_period_impl(x, variable, cache),
            binary!(_, x, y) => {
                let xp = function_period_impl(x, variable, cache)?;
                let yp = function_period_impl(y, variable, cache)?;
                common_period(xp, yp)
            }
            ternary!(_, x, y, z) => {
                let xp = function_period_impl(x, variable, cache)?;
                let yp = function_period_impl(y, variable, cache)?;
                let zp = function_period_impl(z, variable, cache)?;
                common_period(common_period(xp, yp)?, zp)
            }
            nary!(_, xs) => xs
                .iter()
                .map(|x| function_period_impl(x, variable, cache))
                .collect::<Vec<_>>()
                .into_iter()
                .try_fold(Real::zero(), |x, y| common_period(x, y?)),
            pown!(_, _) | rootn!(_, _) | error!() | uninit!() => {
                panic!("unexpected kind of expression")
            }
        }
    }

    if e.is_shared() {
        if let Some(p) = cache.get(&e.node_address()) {
            return p.clone();
        }
    }

    let p = match e {
        unary!(op @ (Cos | Sin | Tan), x) if x.vars.contains(variable) => match x {
            var!(_) => {
                // op(t)
                match op {
                    Tan => Some(Real::pi()),
                    _ => Some(Real::tau()),
                }
            }
            nary!(Plus, xs) => match xs
                .iter()
                .filter(|x| x.vars.contains(variable))
                .exactly_one()
            {
                Ok(var!(_)) => {
                    // op(… + t + …)
                    match op {
                        Tan => Some(Real::pi()),
                        _ => Some(Real::tau()),
                    }
                }
                Ok(nary!(Times, xs)) => match &xs[..] {
                    [constant!(a), var!(_)] if a.to_f64() == Some(0.0) => {
                        // op(… + 0 t + …)
                        Some(Real::zero())
                    }
                    [constant!(a), var!(_)] => {
                        // op(… + a t + …)
                        if let Some((q, unit)) = a.rational_unit() {
                            let unit = match unit {
                                RealUnit::One => RealUnit::Pi,
                                RealUnit::Pi => RealUnit::One,
                            };
                            match op {
                                Tan => Some(Real::from((q.clone().abs().recip(), unit))),
                                _ => Some(Real::from((2 * q.clone().abs().recip(), unit))),
                            }
                        } else {
                            None
                        }
                    }
                    _ => generic_function_period(e, variable, cache),
                },
                _ => generic_function_period(e, variable, cache),
            },
            nary!(Times, xs) => match &xs[..] {
                [constant!(a), var!(_)] if a.to_f64() == Some(0.0) => {
                    // op(0 t)
                    Some(Real::zero())
                }
                [constant!(a), var!(_)] => {
                    // op(a t)
                    if let Some((q, unit)) = a.rational_unit() {
                        let unit = match unit {
                            RealUnit::One => RealUnit::Pi,
                            RealUnit::Pi => RealUnit::One,
                        };
                        match op {
                            Tan => Some(Real::from((q.clone().abs().recip(), unit))),
                            _ => Some(Real::from((2 * q.clone().abs().recip(), unit))),
                        }
                    } else {
                        None
                    }
                }
                _ => generic_function_period(e, variable, cache),
            },
            _ => generic_function_period(e, variable, cache),
        },
        binary!(Mod | ModCentered, x, constant!(y))
            if x.vars.contains(variable) && y.rational_unit().is_some() =>
        {
            let p = y.clone().abs();

            match x {
                var!(_) => {
                    // op(t, y)
                    Some(p)
                }
                nary!(Plus, xs) => match xs
                    .iter()
                    .filter(|x| x.vars.contains(variable))
                    .exactly_one()
                {
                    Ok(var!(_)) => {
                        // op(… + t + …, y)
                        Some(p)
                    }
                    Ok(nary!(Times, xs)) => match &xs[..] {
                        [constant!(a), var!(_)] => {
                            // op(… + a t + …, y)
                            match p / a.clone().abs() {
                                p if p.rational_unit().is_some() => Some(p),
                                _ => None,
                            }
                        }
                        _ => generic_function_period(e, variable, cache),
                    },
                    _ => generic_function_period(e, variable, cache),
                },
                nary!(Times, xs) => match &xs[..] {
                    [constant!(a), var!(_)] => {
                        // op(a t, y)
                        match p / a.clone().abs() {
                            p if p.rational_unit().is_some() => Some(p),
                            _ => None,
                        }
                    }
                    _ => generic_function_period(e, variable, cache),
                },
                _ => generic_function_period(e, variable, cache),
            }
        }
        binary!(Intersect, x, y) => {
            // Both arguments represent the same function,
            // so a period of either is a period of the result.
            match (
                function_period_impl(x, variable, cache),
                function_period_impl(y, variable, cache),
            ) {
                (Some(xp), Some(yp)) => match (xp.rational_unit(), yp.rational_unit()) {
                    (_, Some((r, _))) if r.is_zero() => Some(yp),
                    (Some((q, q_unit)), Some((r, r_unit))) if q_unit == r_unit && r < q => Some(yp),
                    _ => Some(xp),
                },
                (xp, yp) => xp.or(yp),
            }
        }
        _ => generic_function_period(e, variable, cache),
    };

    if e.is_shared() {
        cache.insert(e.node_address(), p.clone());
    }
    p
}

struct ParamRanges {
    m_range: Interval,
    n_range: Interval,
    t_range: Interval,
}

impl ParamRanges {
    fn new() -> Self {
        Self {
            m_range: Interval::ENTIRE,
            n_range: Interval::ENTIRE,
            t_range: Interval::ENTIRE,
        }
    }

    fn refine_with(&mut self, e: &Expr) {
        use {BinaryOp::*, NaryOp::*};

        match e {
            binary!(Ge | Gt, var!(x), a) | binary!(Le | Lt, a, var!(x)) if a.constant => {
                if let (Some(r), Some(a)) = (get_mut(self, x), a.eval()) {
                    let inf = a
                        .interval()
                        .iter()
                        .fold(f64::INFINITY, |acc, x| acc.min(x.x.inf()));
                    *r = r.intersection(interval!(inf, f64::INFINITY).unwrap_or(Interval::EMPTY));
                }
            }
            binary!(Le | Lt, var!(x), a) | binary!(Ge | Gt, a, var!(x)) if a.constant => {
                if let (Some(r), Some(a)) = (get_mut(self, x), a.eval()) {
                    let sup = a
                        .interval()
                        .iter()
                        .fold(f64::NEG_INFINITY, |acc, x| acc.max(x.x.sup()));
                    *r = r
                        .intersection(interval!(f64::NEG_INFINITY, sup).unwrap_or(Interval::EMPTY));
                }
            }
            binary!(Eq, var!(x), a) | binary!(Eq, a, var!(x)) if a.constant => {
                if let (Some(r), Some(a)) = (get_mut(self, x), a.eval()) {
                    *r = r.intersection(
                        a.interval()
                            .iter()
                            .fold(Interval::EMPTY, |acc, x| acc.convex_hull(x.x)),
                    );
                }
            }
            nary!(AndN, es) => {
                for e in es {
                    self.refine_with(e);
                }
            }
            _ => return,
        }

        self.m_range = self.m_range.trunc();
        self.n_range = self.n_range.trunc();

        // Empty ranges are not supported.
        const I_ZERO: Interval = const_interval!(0.0, 0.0);
        if self.m_range.is_empty() {
            self.m_range = I_ZERO;
        }
        if self.n_range.is_empty() {
            self.n_range = I_ZERO;
        }
        if self.t_range.is_empty() {
            self.t_range = I_ZERO;
        }

        fn get_mut<'a>(slf: &'a mut ParamRanges, param_name: &str) -> Option<&'a mut Interval> {
            match param_name {
                "m" => Some(&mut slf.m_range),
                "n" => Some(&mut slf.n_range),
                "t" => Some(&mut slf.t_range),
                _ => None,
            }
        }
    }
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
/// the variables named `names`, a₁, …, aₙ have no variables, and `b` depends only on the parameters,
/// if `e` is of this form.
///
/// Precondition: `e` has been pre-transformed.
fn affine_parts<const N: usize>(e: &Expr, names: [&str; N]) -> Option<([Expr; N], Expr)> {
    use NaryOp::*;

    // A part that is 0 is written as 0 rather than as 0 + 0 or c 0,
    // since `simplify` does not fold c 0 if c is complex.
    // The domains of the operands are kept by the parts that are not 0.
    let is_zero = |x: &Expr| matches!(x, constant!(a) if a.to_f64() == Some(0.0));

    let sum = |xs: Vec<Expr>| Expr::sum(xs.into_iter().filter(|x| !is_zero(x)).collect());

    match e {
        _ if PARAMS.contains(e.vars) => Some((from_fn(|_| Expr::zero()), e.clone())),
        var!(v) if names.contains(&v.as_str()) => Some((
            names.map(|name| if v == name { Expr::one() } else { Expr::zero() }),
            Expr::zero(),
        )),
        nary!(Plus, xs) => {
            let parts = xs
                .iter()
                .map(|x| affine_parts(x, names))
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
            let (a, b) = affine_parts(v, names)?;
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
        PreTransform::default().visit_expr_mut(&mut e);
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

    let ([al, bl], cl) = affine_parts(l, ["x", "y"])?;
    let ([ar, br], cr) = affine_parts(r, ["x", "y"])?;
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
    let d_value = d_value.interval();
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

/// Rewrites each equation `L = R` in the conjunction `e` to the equivalent equation `v = −b / a`
/// if L − R = a v + b, where `v` is a coordinate variable (x, y, r, or θ),
/// `a` is a nonzero real constant, and `b` depends only on the parameters.
///
/// If a = 0, `L = R` does not depend on v, and thus it cannot be solved for v.
///
/// Precondition: `e` has been pre-transformed.
fn isolate_coordinate_variables(e: &mut Expr) {
    use {BinaryOp::*, NaryOp::*};

    match e {
        binary!(Eq, l, r) => {
            let ctx = Context::builtin();
            for name in ["x", "y", "r", "theta"] {
                let var = ctx.get_constant(name).unwrap();
                if !(l.vars | r.vars).contains(var.vars)
                    || matches!(
                        (&*l, &*r),
                        (var!(v), f) | (f, var!(v)) if v == name && PARAMS.contains(f.vars)
                    )
                {
                    // `L = R` does not contain v or is already solved for v.
                    continue;
                }
                let Some(([al], bl)) = affine_parts(l, [name]) else {
                    continue;
                };
                let Some(([ar], br)) = affine_parts(r, [name]) else {
                    continue;
                };
                let a = Expr::difference(al, ar);
                if !a.is_certainly_nonzero() {
                    continue;
                }
                let minus_b = Expr::difference(br, bl);
                *e = Expr::binary(Eq, var, Expr::product(vec![minus_b, Expr::reciprocal(a)]));
                return;
            }
        }
        nary!(AndN, xs) => {
            for x in xs {
                isolate_coordinate_variables(x);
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

    #[test]
    fn n_theta_range() {
        fn f(rel: &str) -> Interval {
            rel.parse::<Relation>().unwrap().n_theta_range()
        }

        assert_eq!(f("x y r t = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("θ = 0"), Interval::ENTIRE);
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
        assert_eq!(f("sin(θ/2) + cos(θ/3) = 0"), const_interval!(0.0, 5.0));
        assert_eq!(f("min(sin(θ/2), cos(θ/3)) = 0"), const_interval!(0.0, 5.0));
    }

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
        // The rewrites also apply to the forms created by `FactorIntegerParams` and `SubDivTransform`.
        assert_eq!(f("y = atan2(2 n + 2, n + 1) + x"), "(Eq (Sub y (Add x (IfThenElse (BooleLtZero (Neg (Add 1 n))) @ (IfThenElse (BooleLtZero (Add 1 n)) @ @)))) 0)");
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
    fn isolate_coordinate_variables() {
        // Returns the variable that the equation is solved for and the solution at t = 6.
        fn f(rel: &str) -> Option<(String, f64)> {
            let mut e = parse_expr(rel, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            simplify(&mut e);
            let before = e.clone();
            super::isolate_coordinate_variables(&mut e);
            if e == before {
                return None;
            }
            let binary!(BinaryOp::Eq, var!(v), x) = &e else {
                panic!();
            };
            let mut x = x.clone();
            ReplaceAll::new(|e| match e {
                var!(t) if t == "t" => Some(Expr::constant(Rational::from(6).into())),
                _ => None,
            })
            .visit_expr_mut(&mut x);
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
    }

    #[test]
    fn solve_for_x_plus_i_y() {
        // Returns the solution x + i y of the equation at t = 6,
        // after testing that the magnitude is consistent with it.
        fn f(rel: &str) -> Option<(f64, f64)> {
            let mut e = parse_expr(rel, &[Context::builtin()]).unwrap();
            PreTransform::default().visit_expr_mut(&mut e);
            let binary!(BinaryOp::Eq, l, r) = &e else {
                panic!();
            };
            let (mut w, m) = super::solve_for_x_plus_i_y(l, r)?;
            let mut m_sqr = Expr::binary(BinaryOp::Pow, Expr::unary(UnaryOp::Abs, m), Expr::two());
            for e in [&mut w, &mut m_sqr] {
                ReplaceAll::new(|e| match e {
                    var!(t) if t == "t" => Some(Expr::constant(Rational::from(6).into())),
                    _ => None,
                })
                .visit_expr_mut(e);
                expand_complex_functions(e);
                simplify(e);
            }
            let binary!(BinaryOp::Complex, x, y) = &w else {
                panic!();
            };
            let (x, y) = (x.eval()?.to_f64()?, y.eval()?.to_f64()?);
            let m_sqr = m_sqr.eval().unwrap();
            assert!(m_sqr.interval().iter().any(|a| a.x.contains(x * x + y * y)));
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
    fn t_range() {
        fn f(rel: &str) -> Interval {
            rel.parse::<Relation>().unwrap().t_range()
        }

        assert_eq!(f("x y r θ = 0"), const_interval!(0.0, 0.0));
        assert_eq!(f("t = 0"), const_interval!(0.0, 0.0));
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
            f("x + i y = tan(t + i)"),
            interval!(0.0, Interval::PI.sup()).unwrap()
        );
        assert_eq!(
            f("x + i y = tanh(1 + i t)"),
            interval!(0.0, Interval::PI.sup()).unwrap()
        );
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
