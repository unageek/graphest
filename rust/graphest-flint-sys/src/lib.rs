#![allow(
    dead_code,
    deref_nullptr, // https://github.com/rust-lang/rust-bindgen/issues/1651
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    clippy::all
)]

// The build script builds FLINT with GMP and MPFR from this crate.
use gmp_mpfr_sys as _;

include!(env!("ARB_BINDINGS"));
