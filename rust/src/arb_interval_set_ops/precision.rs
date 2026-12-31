//! Measures how tight the enclosures of the functions evaluated with Arb are at various precisions,
//! and how much they cost, to help choose the precision of each function.
//!
//! Run it with:
//!
//! ```sh
//! cargo test --release --lib arb_precision -- --ignored --nocapture
//! ```
//!
//! The following environment variables narrow down the measurement:
//!
//! - `ARB_PRECISION_FUNCTIONS`: comma-separated names of the functions, e.g., `exp,sin`.
//! - `ARB_PRECISION_PRECS`: comma-separated precisions in bits, e.g., `53,60,64`.
//!   [`ARB_PREC`], which is used in graphest, is always included.
//! - `ARB_PRECISION_REPS`: the number of repetitions for timing, 10 by default.
//!
//! For each function and precision, it prints:
//!
//! - the share of the inputs where the enclosure is the tightest, i.e., at most 1 ulp wide,
//! - the median and the maximum widths of the enclosures in ulps,
//! - the time per call, and its ratio to that at [`ARB_PREC`].
//!
//! The inputs are points, so the widths come only from the precision.
//! The time includes the conversions between [`Interval`] and [`Arb`].
//!
//! To measure a new function, add a [`Function`] to [`functions`] with the same call and range
//! as in its `arb_fn!` or `acb_fn_reals!`, and inputs within its domain.

use crate::{
    arb::{Acb, Arb},
    arb_interval_set_ops::{
        integrals::{CI_RANGE, SI_RANGE},
        ARB_PREC, M_ONE_TO_ONE, ONE_TO_INF, ZERO_TO_INF,
    },
};
use graphest_flint_sys::*;
use inari::{const_interval, interval, Interval};
use std::{env, hint::black_box, os::raw::c_int, ptr::null_mut, str::FromStr, time::Instant};

const DEFAULT_PRECS: [i64; 12] = [53, 54, 55, 56, 58, 60, 62, 64, 72, 80, 96, 128];

/// Evaluates a function at a point with the given precision.
type Eval = Box<dyn Fn(&[f64], i64) -> Arb>;

struct Function {
    name: &'static str,
    /// The range of the function, to which the results are clamped, as in `arb_fn!`.
    range: Interval,
    eval: Eval,
    inputs: Vec<Vec<f64>>,
}

fn point(x: f64) -> Arb {
    Arb::from_interval(interval!(x, x).unwrap())
}

/// Returns an [`Eval`] for an Arb function with the signature `f(res, x, prec)`.
fn unary(f: unsafe extern "C" fn(*mut arb_struct, *const arb_struct, slong)) -> Eval {
    Box::new(move |a, prec| {
        let mut x = point(a[0]);
        unsafe { f(x.as_mut_ptr(), x.as_ptr(), prec) };
        x
    })
}

/// Returns an [`Eval`] for an Arb function with the signature `f(res, x, y, prec)`.
fn binary(
    f: unsafe extern "C" fn(*mut arb_struct, *const arb_struct, *const arb_struct, slong),
) -> Eval {
    Box::new(move |a, prec| {
        let mut x = point(a[0]);
        let y = point(a[1]);
        unsafe { f(x.as_mut_ptr(), x.as_ptr(), y.as_ptr(), prec) };
        x
    })
}

/// Returns 240 points, log-uniformly distributed in magnitude over [10^-3, 10^3],
/// alternating in sign. They are fixed, so that measurements can be compared.
fn samples() -> Vec<f64> {
    let mut s: u64 = 0x9e3779b97f4a7c15;
    (0..240)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            let x = 10f64.powf(-3.0 + 6.0 * u);
            if i % 2 == 0 {
                x
            } else {
                -x
            }
        })
        .collect()
}

/// Returns the sample points in the domain, each as a single argument.
fn points(domain: impl Fn(f64) -> bool) -> Vec<Vec<f64>> {
    samples()
        .into_iter()
        .filter(|&x| domain(x))
        .map(|x| vec![x])
        .collect()
}

/// Returns the pairs (a, x) of the sample points x in the domain and the values a,
/// which are used in turn.
fn with_first(a: &[f64], domain: impl Fn(f64) -> bool) -> Vec<Vec<f64>> {
    let xs = points(domain);
    xs.into_iter()
        .zip(a.iter().cycle())
        .map(|(x, &a)| vec![a, x[0]])
        .collect()
}

/// Returns the pairs (x, a) of the sample points x in the domain and the values a,
/// which are used in turn.
fn with_second(a: &[f64], domain: impl Fn(f64) -> bool) -> Vec<Vec<f64>> {
    let xs = points(domain);
    xs.into_iter()
        .zip(a.iter().cycle())
        .map(|(x, &a)| vec![x[0], a])
        .collect()
}

fn functions() -> Vec<Function> {
    const NEG_INV_E: f64 = -0.36787944117144233;
    const ORDERS: [f64; 5] = [0.0, 1.0, 2.0, 0.5, 3.7];
    let any = |_| true;
    let airy = |i: usize| -> Eval {
        Box::new(move |a, prec| {
            let mut y = Arb::new();
            let x = point(a[0]);
            let mut res = [null_mut(); 4];
            res[i] = y.as_mut_ptr();
            unsafe { arb_hypgeom_airy(res[0], res[1], res[2], res[3], x.as_ptr(), prec) };
            y
        })
    };
    let fresnel = |cos: bool| -> Eval {
        Box::new(move |a, prec| {
            let mut y = Arb::new();
            let x = point(a[0]);
            let (s, c) = if cos {
                (null_mut(), y.as_mut_ptr())
            } else {
                (y.as_mut_ptr(), null_mut())
            };
            unsafe { arb_hypgeom_fresnel(s, c, x.as_ptr(), 1, prec) };
            y
        })
    };
    let lambert_w = |branch: i32| -> Eval {
        Box::new(move |a, prec| {
            let mut x = point(a[0]);
            unsafe { arb_lambertw(x.as_mut_ptr(), x.as_ptr(), branch, prec) };
            x
        })
    };
    let elliptic = |f: unsafe extern "C" fn(*mut acb_struct, *const acb_struct, slong)| -> Eval {
        Box::new(move |a, prec| {
            let mut y = Acb::new();
            let x = Acb::from(point(a[0]));
            unsafe { f(y.as_mut_ptr(), x.as_ptr(), prec) };
            y.real()
        })
    };
    let elliptic_inc = |f: unsafe extern "C" fn(
        *mut acb_struct,
        *const acb_struct,
        *const acb_struct,
        c_int,
        slong,
    )|
     -> Eval {
        Box::new(move |a, prec| {
            let mut y = Acb::new();
            let phi = Acb::from(point(a[0]));
            let m = Acb::from(point(a[1]));
            unsafe { f(y.as_mut_ptr(), phi.as_ptr(), m.as_ptr(), 0, prec) };
            y.real()
        })
    };
    vec![
        Function {
            name: "acos",
            range: const_interval!(0.0, 3.1415926535897936),
            eval: unary(arb_acos),
            inputs: points(|x| x.abs() < 1.0),
        },
        Function {
            name: "acosh",
            range: ZERO_TO_INF,
            eval: unary(arb_acosh),
            inputs: points(|x| x >= 1.0),
        },
        Function {
            name: "airy_ai",
            range: const_interval!(-0.419015478032564, 0.5356566560156999),
            eval: airy(0),
            inputs: points(|x| x.abs() < 100.0),
        },
        Function {
            name: "airy_ai_prime",
            range: Interval::ENTIRE,
            eval: airy(1),
            inputs: points(|x| x.abs() < 100.0),
        },
        Function {
            name: "airy_bi",
            range: const_interval!(-0.4549443836396574, f64::INFINITY),
            eval: airy(2),
            inputs: points(|x| x.abs() < 100.0),
        },
        Function {
            name: "airy_bi_prime",
            range: Interval::ENTIRE,
            eval: airy(3),
            inputs: points(|x| x.abs() < 100.0),
        },
        Function {
            name: "asin",
            range: const_interval!(-1.5707963267948968, 1.5707963267948968),
            eval: unary(arb_asin),
            inputs: points(|x| x.abs() < 1.0),
        },
        Function {
            name: "asinh",
            range: Interval::ENTIRE,
            eval: unary(arb_asinh),
            inputs: points(any),
        },
        Function {
            name: "atan",
            range: const_interval!(-1.5707963267948968, 1.5707963267948968),
            eval: unary(arb_atan),
            inputs: points(any),
        },
        Function {
            name: "atan2",
            range: const_interval!(-3.1415926535897936, 3.1415926535897936),
            eval: binary(arb_atan2),
            inputs: samples().chunks(2).map(|c| c.to_vec()).collect(),
        },
        Function {
            name: "atanh",
            range: Interval::ENTIRE,
            eval: unary(arb_atanh),
            inputs: points(|x| x.abs() < 1.0),
        },
        Function {
            name: "bessel_i",
            range: Interval::ENTIRE,
            eval: binary(arb_hypgeom_bessel_i),
            inputs: with_first(&ORDERS, |x| x > 0.0 && x < 700.0),
        },
        Function {
            name: "bessel_j",
            range: Interval::ENTIRE,
            eval: binary(arb_hypgeom_bessel_j),
            inputs: with_first(&ORDERS, |x| x > 0.0),
        },
        Function {
            name: "bessel_k",
            range: ZERO_TO_INF,
            eval: binary(arb_hypgeom_bessel_k),
            inputs: with_first(&ORDERS, |x| x > 0.0 && x < 700.0),
        },
        Function {
            name: "bessel_y",
            range: Interval::ENTIRE,
            eval: binary(arb_hypgeom_bessel_y),
            inputs: with_first(&ORDERS, |x| x > 0.0),
        },
        Function {
            name: "chi",
            range: Interval::ENTIRE,
            eval: unary(arb_hypgeom_chi),
            inputs: points(|x| x > 0.0 && x < 700.0),
        },
        Function {
            name: "ci",
            range: CI_RANGE,
            eval: unary(arb_hypgeom_ci),
            inputs: points(|x| x > 0.0),
        },
        Function {
            name: "cos",
            range: M_ONE_TO_ONE,
            eval: unary(arb_cos),
            inputs: points(any),
        },
        Function {
            name: "cosh",
            range: ONE_TO_INF,
            eval: unary(arb_cosh),
            inputs: points(|x| x.abs() < 700.0),
        },
        Function {
            name: "cot",
            range: Interval::ENTIRE,
            eval: unary(arb_cot),
            inputs: points(|x| x != 0.0),
        },
        Function {
            name: "ei",
            range: Interval::ENTIRE,
            eval: unary(arb_hypgeom_ei),
            inputs: points(|x| x.abs() < 700.0),
        },
        Function {
            name: "elliptic_e",
            range: ONE_TO_INF,
            eval: elliptic(acb_elliptic_e),
            inputs: points(|x| x < 1.0),
        },
        Function {
            name: "elliptic_e_inc",
            range: Interval::ENTIRE,
            eval: elliptic_inc(acb_elliptic_e_inc),
            inputs: with_second(&[-10.0, 0.5, 0.9, 0.999999], any),
        },
        Function {
            name: "elliptic_f_inc",
            range: Interval::ENTIRE,
            eval: elliptic_inc(acb_elliptic_f),
            inputs: with_second(&[-10.0, 0.5, 0.9, 0.999999], any),
        },
        Function {
            name: "elliptic_k",
            range: ZERO_TO_INF,
            eval: elliptic(acb_elliptic_k),
            inputs: points(|x| x < 1.0),
        },
        Function {
            name: "erf",
            range: M_ONE_TO_ONE,
            eval: unary(arb_hypgeom_erf),
            inputs: points(|x| x.abs() < 30.0),
        },
        Function {
            name: "erfc",
            range: const_interval!(0.0, 2.0),
            eval: unary(arb_hypgeom_erfc),
            inputs: points(|x| x.abs() < 30.0),
        },
        Function {
            name: "erfcinv",
            range: Interval::ENTIRE,
            eval: unary(arb_hypgeom_erfcinv),
            inputs: points(|x| x > 0.0 && x < 2.0),
        },
        Function {
            name: "erfi",
            range: Interval::ENTIRE,
            eval: unary(arb_hypgeom_erfi),
            inputs: points(|x| x.abs() < 26.0),
        },
        Function {
            name: "erfinv",
            range: Interval::ENTIRE,
            eval: unary(arb_hypgeom_erfinv),
            inputs: points(|x| x.abs() < 1.0),
        },
        Function {
            name: "exp",
            range: ZERO_TO_INF,
            eval: unary(arb_exp),
            inputs: points(|x| x.abs() < 700.0),
        },
        Function {
            name: "fresnel_c",
            range: const_interval!(-0.7798934003768229, 0.7798934003768229),
            eval: fresnel(true),
            inputs: points(any),
        },
        Function {
            name: "fresnel_s",
            range: const_interval!(-0.7139722140219397, 0.7139722140219397),
            eval: fresnel(false),
            inputs: points(any),
        },
        Function {
            name: "gamma",
            range: Interval::ENTIRE,
            eval: unary(arb_gamma),
            inputs: points(|x| x.abs() < 170.0),
        },
        Function {
            name: "lambert_w_0",
            range: const_interval!(-1.0, f64::INFINITY),
            eval: lambert_w(0),
            inputs: points(|x| x > NEG_INV_E),
        },
        Function {
            name: "lambert_w_m1",
            range: const_interval!(f64::NEG_INFINITY, -1.0),
            eval: lambert_w(1),
            inputs: points(|x| x > NEG_INV_E && x < 0.0),
        },
        Function {
            name: "li",
            range: Interval::ENTIRE,
            eval: Box::new(|a, prec| {
                let mut x = point(a[0]);
                unsafe { arb_hypgeom_li(x.as_mut_ptr(), x.as_ptr(), 0, prec) };
                x
            }),
            inputs: points(|x| x > 0.0 && x != 1.0),
        },
        Function {
            name: "ln",
            range: Interval::ENTIRE,
            eval: unary(arb_log),
            inputs: points(|x| x > 0.0),
        },
        Function {
            name: "ln_gamma",
            range: const_interval!(-0.12148629053584961, f64::INFINITY),
            eval: unary(arb_lgamma),
            inputs: points(|x| x > 0.0),
        },
        Function {
            name: "polylog",
            range: Interval::ENTIRE,
            eval: binary(arb_polylog),
            inputs: with_first(&[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], |x| x < 1.0),
        },
        Function {
            name: "pow",
            range: ZERO_TO_INF,
            eval: binary(arb_pow),
            inputs: with_second(&[-2.5, -1.0, 0.5, 1.0 / 3.0, 2.7, 10.0], |x| x > 0.0),
        },
        Function {
            name: "shi",
            range: Interval::ENTIRE,
            eval: unary(arb_hypgeom_shi),
            inputs: points(|x| x.abs() < 700.0),
        },
        Function {
            name: "si",
            range: SI_RANGE,
            eval: unary(arb_hypgeom_si),
            inputs: points(any),
        },
        Function {
            name: "sin",
            range: M_ONE_TO_ONE,
            eval: unary(arb_sin),
            inputs: points(any),
        },
        Function {
            name: "sinc",
            range: const_interval!(-0.21723362821122166, 1.0),
            eval: unary(arb_sinc),
            inputs: points(any),
        },
        Function {
            name: "sinh",
            range: Interval::ENTIRE,
            eval: unary(arb_sinh),
            inputs: points(|x| x.abs() < 700.0),
        },
        Function {
            name: "tan",
            range: Interval::ENTIRE,
            eval: unary(arb_tan),
            inputs: points(any),
        },
        Function {
            name: "tanh",
            range: M_ONE_TO_ONE,
            eval: unary(arb_tanh),
            inputs: points(any),
        },
        Function {
            name: "zeta",
            range: Interval::ENTIRE,
            eval: unary(arb_zeta),
            inputs: points(|x| x != 1.0 && x.abs() < 300.0),
        },
    ]
}

/// Returns the number of f64 numbers from the lower bound to the upper bound of `x`,
/// or `None` if `x` is not bounded.
fn width_in_ulps(x: Interval) -> Option<u64> {
    if !x.is_common_interval() {
        return None;
    }
    // Maps f64 numbers to integers preserving the order, where -0.0 and +0.0 are both mapped to 0.
    let key = |x: f64| {
        let b = x.to_bits() as i64;
        if b < 0 {
            i64::MIN - b
        } else {
            b
        }
    };
    Some(key(x.sup()).abs_diff(key(x.inf())))
}

fn env_list<T: FromStr>(name: &str) -> Option<Vec<T>> {
    env::var(name)
        .ok()
        .map(|s| s.split(',').filter_map(|s| s.trim().parse().ok()).collect())
}

#[test]
#[ignore = "this is a measurement; see the module documentation"]
fn arb_precision() {
    let names = env_list::<String>("ARB_PRECISION_FUNCTIONS");
    let precs = env_list("ARB_PRECISION_PRECS").unwrap_or(DEFAULT_PRECS.to_vec());
    let reps = env_list("ARB_PRECISION_REPS")
        .and_then(|r| r.first().copied())
        .unwrap_or(10);

    for f in functions() {
        if names
            .as_ref()
            .is_some_and(|ns| !ns.iter().any(|n| n.as_str() == f.name))
        {
            continue;
        }
        let eval = |a: &[f64], prec| (f.eval)(a, prec).to_interval().intersection(f.range);
        // Inputs where the enclosure is unbounded, e.g., due to overflow, are excluded.
        let inputs = f
            .inputs
            .iter()
            .filter(|a| width_in_ulps(eval(a, ARB_PREC)).is_some())
            .collect::<Vec<_>>();
        let mut precs = precs.clone();
        if !precs.contains(&ARB_PREC) {
            precs.push(ARB_PREC);
            precs.sort();
        }

        let time = |prec| {
            let t = Instant::now();
            for _ in 0..reps {
                for a in &inputs {
                    black_box(eval(black_box(a), prec));
                }
            }
            t.elapsed().as_secs_f64() * 1e9 / (reps * inputs.len()).max(1) as f64
        };
        let rows = precs
            .into_iter()
            .map(|prec| {
                let mut ws = inputs
                    .iter()
                    .map(|a| width_in_ulps(eval(a, prec)).unwrap_or(u64::MAX))
                    .collect::<Vec<_>>();
                ws.sort();
                (prec, ws, time(prec))
            })
            .collect::<Vec<_>>();
        let Some(&(_, _, base_ns)) = rows.iter().find(|(prec, _, _)| *prec == ARB_PREC) else {
            unreachable!();
        };

        println!("{} ({} inputs)", f.name, inputs.len());
        println!("  prec  tightest     median        max    ns/call   cost");
        let fmt = |w: u64| match w {
            u64::MAX => "unbounded".to_owned(),
            0..=999_999 => w.to_string(),
            _ => format!("{:.1e}", w as f64),
        };
        for (prec, ws, ns) in rows {
            let n = ws.len();
            if n == 0 {
                continue;
            }
            let tightest = ws.iter().filter(|&&w| w <= 1).count() as f64 / n as f64;
            println!(
                "{} {:4}  {:7.1}%  {:>9}  {:>9}  {:9.0}  {:5.2}",
                if prec == ARB_PREC { '*' } else { ' ' },
                prec,
                100.0 * tightest,
                fmt(ws[n / 2]),
                fmt(ws[n - 1]),
                ns,
                ns / base_ns,
            );
        }
        println!();
    }
}
