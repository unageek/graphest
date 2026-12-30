#![allow(clippy::approx_constant, clippy::float_cmp)]
#![cfg_attr(test, feature(macro_metavar_expr_concat))]
#![feature(deref_patterns, deref_pure_trait)]

pub use crate::{
    fftw::FftImage,
    geom::Box2D,
    graph::{
        explicit::Explicit, implicit::Implicit, parametric::Parametric, Graph, GraphingStatistics,
        Padding,
    },
    image::{Image, PixelIndex},
    relation::{Relation, RelationType},
    ternary::Ternary,
};

mod algebra;
#[cfg(feature = "arb")]
mod arb;
#[cfg(feature = "arb")]
mod arb_interval_set_ops;
mod ast;
mod block;
mod context;
mod eval_cache;
mod eval_result;
mod fftw;
mod geom;
mod graph;
mod image;
mod interval_set;
mod interval_set_ops;
mod ops;
mod param_range;
mod parse;
mod rational_function;
mod rational_ops;
mod real;
mod region;
mod relation;
mod ternary;
mod traits;
mod vars;
mod visit;
