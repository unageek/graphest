use crate::{
    interval_set::{Branch, BranchMap, Site, TupperInterval, TupperIntervalSet},
    interval_set_ops, Ternary,
};
use inari::{const_interval, interval, DecInterval, Decoration, Interval};
use itertools::Itertools;

macro_rules! ge {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from(($x.inf() >= $y, $x.sup() >= $y))
    }};
}

macro_rules! gt {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from(($x.inf() > $y, $x.sup() > $y))
    }};
}

macro_rules! le {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from(($x.sup() <= $y, $x.inf() <= $y))
    }};
}

macro_rules! lt {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from(($x.sup() < $y, $x.inf() < $y))
    }};
}

macro_rules! ne {
    ($x:expr, $y:expr) => {{
        const _: () = assert!(f64::NEG_INFINITY < $y && $y < f64::INFINITY);
        Ternary::from((!$x.contains($y), $x != const_interval!($y, $y)))
    }};
}

macro_rules! impl_arb_op {
    ($op:ident($x:ident), $result:expr) => {
        impl_arb_op!($op($x), $result, Ternary::True);
    };

    ($op:ident($x:ident), $result:expr, $def:expr) => {
        pub fn $op(&self) -> Self {
            let mut rs = Self::new();
            for x in self {
                let $x = x.x;
                let def = $def;
                if def.possibly_true() {
                    let dec = if def.certainly_true() {
                        // Assuming the restriction of f to x is continuous.
                        Decoration::Dac.min(x.d)
                    } else {
                        Decoration::Trv
                    };
                    rs.insert_pieces(IntoPieces::into_pieces($result), dec, x.g);
                } else {
                    // Lowers the decoration to Trv, since f is undefined on x.
                    rs.insert(TupperInterval::new(DecInterval::EMPTY, x.g));
                }
            }
            rs.normalize(false);
            rs
        }
    };

    ($op:ident($x:ident, $y:ident), $result:expr, $def:expr) => {
        pub fn $op(&self, rhs: &Self) -> Self {
            let mut rs = Self::new();
            for x in self {
                for y in rhs {
                    if let Some(g) = x.g.union(y.g) {
                        let $x = x.x;
                        let $y = y.x;
                        let def = $def;
                        if def.possibly_true() {
                            let dec = if def.certainly_true() {
                                // Assuming the restriction of f to x × y is continuous.
                                Decoration::Dac.min(x.d).min(y.d)
                            } else {
                                Decoration::Trv
                            };
                            rs.insert_pieces(IntoPieces::into_pieces($result), dec, g);
                        } else {
                            rs.insert(TupperInterval::new(DecInterval::EMPTY, g));
                        }
                    }
                }
            }
            rs.normalize(false);
            rs
        }
    };

    ($op:ident($x:ident, $y:ident, $z:ident), $result:expr, $def:expr) => {
        pub fn $op(&self, $y: &Self, $z: &Self) -> Self {
            let mut rs = Self::new();
            for x in self {
                for y in $y {
                    for z in $z {
                        if let Some(g) = x.g.union(y.g).and_then(|g| g.union(z.g)) {
                            let $x = x.x;
                            let $y = y.x;
                            let $z = z.x;
                            let def = $def;
                            if def.possibly_true() {
                                let dec = if def.certainly_true() {
                                    // Assuming the restriction of f to x × y × z is continuous.
                                    Decoration::Dac.min(x.d).min(y.d).min(z.d)
                                } else {
                                    Decoration::Trv
                                };
                                rs.insert_pieces(IntoPieces::into_pieces($result), dec, g);
                            } else {
                                rs.insert(TupperInterval::new(DecInterval::EMPTY, g));
                            }
                        }
                    }
                }
            }
            rs.normalize(false);
            rs
        }
    };
}

macro_rules! arb_fn {
    ($vis:vis $f:ident($x:ident $(,$y:ident)*), $arb_f:ident($($args:expr),*), $range:expr) => {
        $vis fn $f($x: Interval, $($y: Interval,)*) -> Interval {
            use crate::arb::Arb;
            let mut $x = Arb::from_interval($x);
            $(let mut $y = Arb::from_interval($y);)*
            unsafe {
                #[allow(unused_imports)]
                use std::ptr::null_mut as null;
                let $x = $x.as_mut_ptr();
                $(let $y = $y.as_mut_ptr();)*
                graphest_flint_sys::$arb_f($($args),*);
            }
            $x.to_interval().intersection($range)
        }
    };
}

macro_rules! acb_fn_reals {
    ($f:ident($x:ident $(,$y:ident)*), $acb_f:ident($($args:expr),*), $range:expr) => {
        fn $f($x: Interval, $($y: Interval,)*) -> Interval {
            use crate::arb::{Acb, Arb};
            let mut $x = Acb::from(Arb::from_interval($x));
            $(let mut $y = Acb::from(Arb::from_interval($y));)*
            unsafe {
                #[allow(unused_imports)]
                use std::ptr::null_mut as null;
                let $x = $x.as_mut_ptr();
                $(let $y = $y.as_mut_ptr();)*
                graphest_flint_sys::$acb_f($($args),*);
            }
            $x.real().to_interval().intersection($range)
        }
    };
}

macro_rules! acb_fn_parts {
    ($f:ident, $f_acb:ident) => {
        /// Returns enclosures of the real and imaginary parts of the function at `re_x + i im_x`.
        fn $f(re_x: Interval, im_x: Interval) -> (Interval, Interval) {
            use crate::arb::{Acb, Arb};
            let re_x = Arb::from_interval(re_x);
            let im_x = Arb::from_interval(im_x);
            let mut x = Acb::from_parts(re_x, im_x);
            let mut y = Acb::new();
            unsafe {
                graphest_flint_sys::$f_acb(y.as_mut_ptr(), x.as_mut_ptr(), ARB_PREC);
            }
            (y.real().to_interval(), y.imag().to_interval())
        }
    };
}

fn i(x: f64) -> Interval {
    interval!(x, x).unwrap()
}

/// The precision in bits at which Arb evaluates functions.
const ARB_PREC: graphest_flint_sys::slong = 64;

// Arb overestimates the range of a function on a wide ball, sometimes to [-∞, +∞].
// A monotone function is evaluated on the ball only if its width relative to the scale
// on which the function varies is at most this, and at the endpoints, which costs up to
// twice as much, otherwise. The range is then overestimated by a factor of at most 1.5.
const MAX_REL_WID_FOR_BALL: f64 = 0.5;

const MAX_TO_INF: Interval = const_interval!(f64::MAX, f64::INFINITY);
const M_ONE_TO_ONE: Interval = const_interval!(-1.0, 1.0);
const N_INF_TO_MIN: Interval = const_interval!(f64::NEG_INFINITY, f64::MIN);
const N_INF_TO_M_ONE: Interval = const_interval!(f64::NEG_INFINITY, -1.0);
const N_INF_TO_ONE: Interval = const_interval!(f64::NEG_INFINITY, 1.0);
const N_INF_TO_ZERO: Interval = const_interval!(f64::NEG_INFINITY, 0.0);
const ONE: Interval = const_interval!(1.0, 1.0);
const ONE_HALF: Interval = const_interval!(0.5, 0.5);
const ONE_TO_INF: Interval = const_interval!(1.0, f64::INFINITY);
const ZERO: Interval = const_interval!(0.0, 0.0);
const ZERO_TO_INF: Interval = const_interval!(0.0, f64::INFINITY);
const ZERO_TO_ONE: Interval = const_interval!(0.0, 1.0);

mod airy;
mod bessel;
mod elliptic;
mod erf_fresnel;
mod exp_log;
mod gamma;
mod gamma_inc;
mod hyperbolic;
mod integrals;
mod jacobi;
mod trig;
mod zeta;

pub(crate) use {exp_log::ln, hyperbolic::asinh, trig::atan2};

/// An enclosure of the range of a function, which consists of one or two intervals.
trait IntoPieces {
    fn into_pieces(self) -> [Interval; 2];
}

impl IntoPieces for Interval {
    fn into_pieces(self) -> [Interval; 2] {
        [self, Interval::EMPTY]
    }
}

impl IntoPieces for [Interval; 2] {
    fn into_pieces(self) -> [Interval; 2] {
        self
    }
}

impl TupperIntervalSet {
    /// Evaluates a part of a complex function f(z) on each z = x + i y,
    /// where x and y are from `self` and `im_xs`, respectively.
    ///
    /// - `continuous(x, y)` must return `false` unless f is defined and continuous on x + i y.
    /// - `f(x, y)` must return enclosures of the part of f(x + i y), which may be empty.
    fn complex_part(
        &self,
        im_xs: &Self,
        continuous: impl Fn(Interval, Interval) -> bool,
        f: impl Fn(Interval, Interval) -> [Interval; 2],
    ) -> Self {
        let mut rs = Self::new();
        for re_x in self {
            for im_x in im_xs {
                if let Some(g) = re_x.g.union(im_x.g) {
                    let dec = if continuous(re_x.x, im_x.x) {
                        Decoration::Dac.min(re_x.d).min(im_x.d)
                    } else {
                        Decoration::Trv
                    };
                    rs.insert_pieces(f(re_x.x, im_x.x), dec, g);
                }
            }
        }
        rs.normalize(false);
        rs
    }

    /// Applies `f` to each interval in `self` if `continuous` returns `true` for all of them,
    /// and returns [`None`] otherwise.
    ///
    /// `f` must return an enclosure of a function over an interval, and `continuous` must return
    /// `false` unless the function is defined and continuous at each point of the interval.
    fn map_if_continuous(
        &self,
        continuous: impl Fn(Interval) -> bool,
        f: impl Fn(Interval) -> Interval,
    ) -> Option<Self> {
        if !self.iter().all(|x| continuous(x.x)) {
            return None;
        }
        let mut rs = Self::new();
        for x in self {
            rs.insert(TupperInterval::new(DecInterval::set_dec(f(x.x), x.d), x.g));
        }
        rs.normalize(false);
        Some(rs)
    }

    /// The binary counterpart of [`Self::map_if_continuous`], which applies `f` to each pair
    /// of intervals from `self` and `rhs` on compatible branches.
    fn map2_if_continuous(
        &self,
        rhs: &Self,
        continuous: impl Fn(Interval, Interval) -> bool,
        f: impl Fn(Interval, Interval) -> Interval,
    ) -> Option<Self> {
        let pairs = || {
            self.iter()
                .cartesian_product(rhs.iter())
                .filter_map(|(x, y)| x.g.union(y.g).map(|g| (x, y, g)))
        };
        if !pairs().all(|(x, y, _)| continuous(x.x, y.x)) {
            return None;
        }
        let mut rs = Self::new();
        for (x, y, g) in pairs() {
            rs.insert(TupperInterval::new(
                DecInterval::set_dec(f(x.x, y.x), x.d.min(y.d)),
                g,
            ));
        }
        rs.normalize(false);
        Some(rs)
    }

    /// Inserts the nonempty intervals in `ys` with the decoration `d`, or an empty interval
    /// if all of them are empty, i.e., the function is undefined, to lower the decoration to Trv.
    fn insert_pieces(&mut self, ys: [Interval; 2], d: Decoration, g: BranchMap) {
        if ys.iter().all(|y| y.is_empty()) {
            self.insert(TupperInterval::new(DecInterval::EMPTY, g));
        }
        for y in ys {
            if !y.is_empty() {
                self.insert(TupperInterval::new(DecInterval::set_dec(y, d), g));
            }
        }
    }
}

/// Evaluates `f` at precision `prec`, doubling the precision up to `max_prec`
/// until `done` returns `true` for the result.
fn eval_until<T>(
    mut prec: graphest_flint_sys::slong,
    max_prec: graphest_flint_sys::slong,
    mut f: impl FnMut(graphest_flint_sys::slong) -> T,
    done: impl Fn(&T) -> bool,
) -> T {
    loop {
        let y = f(prec);
        if done(&y) || prec >= max_prec {
            return y;
        }
        prec *= 2;
    }
}

/// Evaluates `f` at precision `prec`, doubling the precision up to `max_prec`
/// until the result is accurate to a few ulps, overflows or underflows.
fn eval_until_accurate(
    prec: graphest_flint_sys::slong,
    max_prec: graphest_flint_sys::slong,
    f: impl FnMut(graphest_flint_sys::slong) -> Interval,
) -> Interval {
    eval_until(prec, max_prec, f, |&y| is_accurate(y))
}

/// Returns `true` if `y` is accurate to a few ulps, overflows or underflows.
fn is_accurate(y: Interval) -> bool {
    const REL_TOL: f64 = 4.0 * f64::EPSILON;
    let overflows = y.inf() >= f64::MAX || y.sup() <= -f64::MAX;
    let underflows = y.mag() <= f64::MIN_POSITIVE;
    overflows || underflows || y.wid() <= REL_TOL * y.mig()
}

/// Returns an enclosure of f over a box on which f is monotone in each variable, given a function
/// that returns, for a corner of the box, an enclosure of f at it, or of the limit of f at it
/// if f is undefined there, and the corners `lo` and `hi` at which f attains its extrema.
fn monotone_on_box<T: Copy + PartialEq>(f: impl Fn(T) -> Interval, lo: T, hi: T) -> Interval {
    let y_lo = f(lo);
    let y_hi = if hi == lo { y_lo } else { f(hi) };
    interval!(y_lo.inf(), y_hi.sup()).unwrap()
}

/// Returns an enclosure of f over `x`, where f is increasing on `x` if `increasing` is `true`
/// and decreasing otherwise, given a function that returns, for each endpoint t of `x`,
/// an enclosure of f(t), or of the limit of f at t if f is undefined at t.
fn monotone_over(x: Interval, increasing: bool, f: impl Fn(f64) -> Interval) -> Interval {
    if x.is_empty() {
        return Interval::EMPTY;
    }
    let ya = f(x.inf());
    let yb = if x.is_singleton() { ya } else { f(x.sup()) };
    let (lo, hi) = if increasing { (ya, yb) } else { (yb, ya) };
    interval!(lo.inf(), hi.sup()).unwrap()
}

/// Returns an enclosure of f over `x`, where f is increasing on (-∞, `c`] and decreasing
/// on [`c`, +∞) if `max_at_c` is `true`, and the other way round otherwise,
/// given a function as in [`monotone_over`] for the endpoints of `x` and for `c`.
fn unimodal_over(x: Interval, c: f64, max_at_c: bool, f: impl Fn(f64) -> Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if a >= c {
        monotone_over(x, !max_at_c, f)
    } else if b <= c {
        monotone_over(x, max_at_c, f)
    } else {
        let ya = f(a);
        let yb = f(b);
        let yc = f(c);
        if max_at_c {
            interval!(ya.inf().min(yb.inf()), yc.sup())
        } else {
            interval!(yc.inf(), ya.sup().max(yb.sup()))
        }
        .unwrap()
    }
}

/// Returns an enclosure of an odd function f over `x`, given a function that returns
/// an enclosure of f over a subset of [0, +∞].
fn odd_from_nonneg(x: Interval, f: impl Fn(Interval) -> Interval) -> Interval {
    let a = x.inf();
    let b = x.sup();
    if a >= 0.0 {
        f(x)
    } else if b <= 0.0 {
        -f(-x)
    } else {
        (-f(interval!(0.0, -a).unwrap())).convex_hull(f(interval!(0.0, b).unwrap()))
    }
}

/// Returns an enclosure of f over `x`, or [`None`] if `x` is unbounded or both f' and f''
/// can vanish on `x`, given a function `jet` such that `jet(J, n)` returns enclosures of
/// f, f', …, f^(n-1) over the interval J as its first n elements, where n ≤ 3.
///
/// Arb's enclosure of f over `x` can be much wider than the range around the critical points of f,
/// at which this gives tight enclosures:
///
/// - If f' does not vanish on `x`, f is monotone, and its values at the endpoints are returned.
/// - Otherwise, if f'' does not vanish on `x`, f has a single critical point r on `x`,
///   enclosed by a Newton step, and the convex hull of f at the endpoints of `x` and at r is returned.
fn range_by_derivatives(
    x: Interval,
    jet: impl Fn(Interval, usize) -> [Interval; 3],
) -> Option<Interval> {
    let a = x.inf();
    let b = x.sup();
    if !(a.is_finite() && b.is_finite()) {
        return None;
    }
    if a == b {
        return Some(jet(x, 1)[0]);
    }
    let [y, dy, ddy] = jet(x, 3);
    if dy.contains(0.0) && ddy.contains(0.0) {
        return None;
    }
    let f = |t: f64| jet(i(t), 1)[0];
    let y_ends = f(a).convex_hull(f(b));
    if !dy.contains(0.0) {
        return Some(y_ends);
    }
    // f' is monotone on `x`, and thus has at most one zero r. A Newton step from c gives
    // an interval N ∋ r, and f(r) ∈ f(c) + f'(c) (N - c) + f''(x) (N - c)^2/2.
    let c = x.mid();
    let [yc, dyc, _] = jet(i(c), 2);
    let n = (i(c) - dyc / ddy).intersection(x);
    Some(if n.is_empty() {
        y_ends
    } else {
        let d = n - i(c);
        y_ends
            .convex_hull(yc + dyc * d + ddy * d.sqr() * ONE_HALF)
            .intersection(y)
    })
}

/// Returns `y`, an enclosure of f([`a`, `b`]), tightened by the bound f(`c`) = `v`,
/// where f is increasing.
fn clamp_increasing(a: f64, b: f64, y: Interval, c: f64, v: f64) -> Interval {
    if a >= c {
        interval!(y.inf().max(v), y.sup().max(v)).unwrap()
    } else if b <= c {
        interval!(y.inf().min(v), y.sup().min(v)).unwrap()
    } else {
        y
    }
}

/// Returns `y`, an enclosure of f([`a`, `b`]), tightened by the bound f(`c`) = `v`,
/// where f is decreasing.
fn clamp_decreasing(a: f64, b: f64, y: Interval, c: f64, v: f64) -> Interval {
    -clamp_increasing(a, b, -y, c, -v)
}

/// Returns `true` if evaluating exp, sinh or cosh over the ball enclosing [`a`, `b`]
/// is about as tight as at the endpoints.
/// Over wider inputs, the ball can lose the lower bound entirely: e.g., it gives [0, 1.8e308]
/// for exp([0, 709.78]).
///
/// Measured: the ball is about 35% cheaper than the endpoints, except for sinh and cosh
/// over intervals wider than about 10^-6 with |x| ≳ 16, where it is about 10% more expensive.
fn exp_ball_is_tight(a: f64, b: f64) -> bool {
    b - a <= 1.0
}

/// A cache of the results of a function f(x, y) of two intervals.
///
/// The real and imaginary parts of a complex function are evaluated by separate operations
/// on the same arguments, so caching the result of the first one saves the second evaluation.
type ComplexFnCache<T> = std::cell::RefCell<Vec<((Interval, Interval), T)>>;

fn cached<T: Copy>(
    cache: &'static std::thread::LocalKey<ComplexFnCache<T>>,
    x: Interval,
    y: Interval,
    f: impl FnOnce() -> T,
) -> T {
    const CAPACITY: usize = 8;
    if let Some(r) = cache.with_borrow(|c| c.iter().find(|(k, _)| *k == (x, y)).map(|(_, r)| *r)) {
        return r;
    }
    let r = f();
    cache.with_borrow_mut(|c| {
        if c.len() == CAPACITY {
            c.remove(0);
        }
        c.push(((x, y), r));
    });
    r
}

#[cfg(test)]
mod precision;

#[cfg(test)]
mod tests {
    use super::*;
    use inari::*;

    #[test]
    fn arb_ops_sanity() {
        let xs = [
            TupperIntervalSet::from(const_dec_interval!(0.0, 0.0)),
            TupperIntervalSet::from(const_dec_interval!(0.0, 1.0)),
            TupperIntervalSet::from(const_dec_interval!(-1.0, 0.0)),
            TupperIntervalSet::from(const_dec_interval!(-1.0, 1.0)),
            TupperIntervalSet::from(const_dec_interval!(f64::NEG_INFINITY, 0.0)),
            TupperIntervalSet::from(const_dec_interval!(f64::NEG_INFINITY, 1.0)),
            TupperIntervalSet::from(const_dec_interval!(0.0, f64::INFINITY)),
            TupperIntervalSet::from(const_dec_interval!(1.0, f64::INFINITY)),
            TupperIntervalSet::from(DecInterval::ENTIRE),
        ];

        let fs = [
            TupperIntervalSet::airy_ai,
            TupperIntervalSet::airy_ai_prime,
            TupperIntervalSet::airy_bi,
            TupperIntervalSet::airy_bi_prime,
            TupperIntervalSet::chi,
            TupperIntervalSet::ci,
            TupperIntervalSet::ei,
            TupperIntervalSet::elliptic_e,
            TupperIntervalSet::elliptic_k,
            TupperIntervalSet::erfi,
            TupperIntervalSet::fresnel_c,
            TupperIntervalSet::fresnel_s,
            TupperIntervalSet::inverse_erf,
            TupperIntervalSet::inverse_erfc,
            TupperIntervalSet::li,
            TupperIntervalSet::ln_gamma,
            TupperIntervalSet::shi,
            TupperIntervalSet::si,
            TupperIntervalSet::zeta,
        ];
        for f in &fs {
            for x in &xs {
                f(x);
            }
        }

        let fs = [
            TupperIntervalSet::elliptic_e_inc,
            TupperIntervalSet::elliptic_f_inc,
            TupperIntervalSet::im_sinc,
            TupperIntervalSet::im_zeta,
            TupperIntervalSet::inverse_jacobi_cd,
            TupperIntervalSet::inverse_jacobi_cn,
            TupperIntervalSet::inverse_jacobi_dn,
            TupperIntervalSet::inverse_jacobi_sc,
            TupperIntervalSet::inverse_jacobi_sd,
            TupperIntervalSet::inverse_jacobi_sn,
            TupperIntervalSet::jacobi_cn,
            TupperIntervalSet::jacobi_dn,
            TupperIntervalSet::jacobi_sn,
            TupperIntervalSet::re_sinc,
            TupperIntervalSet::re_zeta,
        ];
        for f in &fs {
            for x in &xs {
                for y in &xs {
                    f(x, y);
                }
            }
        }

        for a in &xs {
            for b in &xs {
                a.beta(b, None);
                a.jacobi_cd(b, None);
                a.jacobi_cs(b, None);
                a.jacobi_dc(b, None);
                a.jacobi_ds(b, None);
                a.jacobi_sc(b, None);
                a.jacobi_sd(b, None);
            }
        }

        let fs = [
            TupperIntervalSet::bessel_i,
            TupperIntervalSet::bessel_j,
            TupperIntervalSet::bessel_k,
            TupperIntervalSet::bessel_y,
            TupperIntervalSet::exp_integral_e,
            TupperIntervalSet::gamma_inc,
            TupperIntervalSet::gamma_inc_lower,
            TupperIntervalSet::gamma_inc_lower_regularized,
            TupperIntervalSet::gamma_inc_regularized,
            TupperIntervalSet::inverse_gamma_inc_lower_regularized,
            TupperIntervalSet::inverse_gamma_inc_regularized,
        ];
        let ns = vec![-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
            .into_iter()
            .map(|n| TupperIntervalSet::from(dec_interval!(n, n).unwrap()))
            .collect::<Vec<_>>();
        for f in &fs {
            for n in &ns {
                for x in &xs {
                    f(n, x);
                }
            }
        }

        for a in &ns {
            for b in &ns {
                for x in &xs {
                    x.beta_inc(a, b);
                    x.beta_inc_regularized(a, b);
                    x.inverse_beta_inc_regularized(a, b);
                }
            }
        }

        let ks = vec![-1.0, 0.0]
            .into_iter()
            .map(|k| TupperIntervalSet::from(dec_interval!(k, k).unwrap()))
            .collect::<Vec<_>>();
        for k in &ks {
            for x in &xs {
                TupperIntervalSet::lambert_w(k, x);
            }
        }

        let ns = vec![0.0, 1.0, 2.0, 3.0]
            .into_iter()
            .map(|n| TupperIntervalSet::from(dec_interval!(n, n).unwrap()))
            .collect::<Vec<_>>();
        for n in &ns {
            for x in &xs {
                n.polygamma(x, None);
            }
        }

        let ns = vec![-2.0, 0.0, 0.5, 1.0, 2.0, 10.0]
            .into_iter()
            .map(|n| TupperIntervalSet::from(dec_interval!(n, n).unwrap()))
            .collect::<Vec<_>>();
        for n in &ns {
            for x in &xs {
                n.elliptic_pi(x);
                for y in &xs {
                    n.elliptic_pi_inc(x, y);
                }
            }
        }

        let ns = vec![-10.5, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 10.0]
            .into_iter()
            .map(|n| TupperIntervalSet::from(dec_interval!(n, n).unwrap()))
            .collect::<Vec<_>>();
        for n in &ns {
            for x in &xs {
                TupperIntervalSet::polylog(n, x, None);
            }
        }

        // Parameters that are inexact real constants, such as 1/3 and sin(1)^2 + cos(1)^2 - 1,
        // whose enclosures can contain integers, or more than one.
        let cs = [
            const_interval!(0.3333333333333333, 0.33333333333333337),
            const_interval!(-0.33333333333333337, -0.3333333333333333),
            const_interval!(-1e-16, 1e-16),
            const_interval!(0.9999999999999999, 1.0000000000000002),
            const_interval!(-1.0000000000000002, -0.9999999999999999),
            const_interval!(1.9999999999999998, 2.0000000000000004),
            const_interval!(-2.5, -0.5),
            const_interval!(0.5, 1.5),
        ]
        .map(|c| TupperIntervalSet::from(DecInterval::new(c)));

        let fs = [
            TupperIntervalSet::exp_integral_e,
            TupperIntervalSet::gamma_inc,
            TupperIntervalSet::gamma_inc_lower,
            TupperIntervalSet::gamma_inc_lower_regularized,
            TupperIntervalSet::gamma_inc_regularized,
            TupperIntervalSet::inverse_gamma_inc_lower_regularized,
            TupperIntervalSet::inverse_gamma_inc_regularized,
        ];
        for f in &fs {
            for c in &cs {
                for x in &xs {
                    f(c, x);
                }
            }
        }

        for a in &cs {
            for b in &cs {
                for x in &xs {
                    x.beta_inc(a, b);
                    x.beta_inc_regularized(a, b);
                    x.inverse_beta_inc_regularized(a, b);
                }
            }
        }

        for n in &cs {
            for x in &xs {
                n.elliptic_pi(x);
                for y in &xs {
                    n.elliptic_pi_inc(x, y);
                }
                n.polylog(x, None);
                n.polylog(x, Some(Site::new(0)));
            }
        }
    }

    #[test]
    fn accurate_at_points() {
        // `inner` is the exact value rounded outward to f64.
        fn check(y: TupperIntervalSet, inner: Interval) {
            let y = y.into_iter().exactly_one().unwrap().x;
            assert_tight(y, inner.inf(), inner.sup());
        }
        let p = |x: f64| TupperIntervalSet::from(dec_interval!(x, x).unwrap());

        check(
            p(-1e50).elliptic_e(),
            const_interval!(9.999999999999999e24, 1.0e25),
        );
        check(
            p(-1e300).elliptic_e(),
            const_interval!(1.0e150, 1.0000000000000002e150),
        );
        check(
            p(1e-3).fresnel_s(),
            const_interval!(5.235987755982065e-10, 5.235987755982066e-10),
        );
        check(
            p(1e-10).fresnel_s(),
            const_interval!(5.235987755982989e-31, 5.23598775598299e-31),
        );
        check(
            p(1e-100).fresnel_s(),
            const_interval!(5.2359877559829885e-301, 5.235987755982989e-301),
        );
        check(
            p(-1e-8).zeta(),
            const_interval!(-0.4999999908106148, -0.49999999081061475),
        );
        check(
            p(-1e-17).zeta(),
            const_interval!(-0.5, -0.49999999999999994),
        );
        check(
            p(-1e-300).zeta(),
            const_interval!(-0.5, -0.49999999999999994),
        );
        check(
            p(1e-300).gamma_inc(&p(1e-300)),
            const_interval!(690.1983122333121, 690.1983122333122),
        );
    }

    pub(super) fn eval(f: fn(&TupperIntervalSet) -> TupperIntervalSet, x: Interval) -> Interval {
        let ys = f(&TupperIntervalSet::from(DecInterval::new(x)));
        assert_eq!(ys.len(), 1);
        ys.iter().next().unwrap().x
    }

    /// Asserts that `y` contains `[lo, hi]` and exceeds it by at most 4 ulps on each side.
    pub(super) fn assert_tight(y: Interval, lo: f64, hi: f64) {
        let lo_min = (0..4).fold(lo, |x, _| x.next_down());
        let hi_max = (0..4).fold(hi, |x, _| x.next_up());
        assert!(
            lo_min <= y.inf() && y.inf() <= lo,
            "{y:?} ⊉ [{lo:e}, {hi:e}]"
        );
        assert!(
            hi <= y.sup() && y.sup() <= hi_max,
            "{y:?} ⊉ [{lo:e}, {hi:e}]"
        );
    }

    fn branched_set(xs: [f64; 2], d: Decoration) -> TupperIntervalSet {
        use crate::interval_set::Branch;
        xs.into_iter()
            .enumerate()
            .map(|(i, x)| {
                TupperInterval::new(
                    DecInterval::set_dec(interval!(x, x).unwrap(), d),
                    BranchMap::new().inserted(Site::new(0), Branch::new(i as u8)),
                )
            })
            .collect()
    }

    #[test]
    fn undefined_piece_lowers_decoration() {
        // The second piece is outside the domain of each function.
        let xs = branched_set([0.5, 1.5], Decoration::Def);
        for ys in [xs.acos(), xs.asin(), xs.atanh()] {
            assert_eq!(ys.len(), 1);
            assert_eq!(ys.decoration(), Decoration::Trv);
        }
        let xs = branched_set([1.0, -1.0], Decoration::Def);
        let ys = xs.ln();
        assert_eq!(ys.len(), 1);
        assert_eq!(ys.decoration(), Decoration::Trv);
        let n = TupperIntervalSet::from(const_dec_interval!(0.0, 0.0));
        let ys = n.bessel_k(&xs);
        assert_eq!(ys.len(), 1);
        assert_eq!(ys.decoration(), Decoration::Trv);
        // The second piece is a pole.
        let xs = branched_set([1.0, 0.0], Decoration::Def);
        let ys = xs.gamma(None);
        assert_eq!(ys.len(), 1);
        assert_eq!(ys.decoration(), Decoration::Trv);

        let xs = branched_set([0.5, -0.5], Decoration::Def);
        assert_eq!(xs.acos().decoration(), Decoration::Def);
        let xs = branched_set([1.0, 2.0], Decoration::Def);
        assert_eq!(n.bessel_k(&xs).decoration(), Decoration::Def);
    }

    #[test]
    fn zeta_pole_piece_lowers_decoration() {
        let im = TupperIntervalSet::from(const_dec_interval!(0.0, 0.0));

        // ζ is undefined at the pole s = 1.
        let re = branched_set([1.0, 2.0], Decoration::Com);
        for ys in [re.zeta(), re.re_zeta(&im), re.im_zeta(&im)] {
            assert_eq!(ys.len(), 1);
            assert_eq!(ys.decoration(), Decoration::Trv);
        }

        let re = branched_set([2.0, 3.0], Decoration::Com);
        assert_eq!(re.zeta().decoration(), Decoration::Dac);
        assert_eq!(re.re_zeta(&im).decoration(), Decoration::Dac);
        assert_eq!(re.im_zeta(&im).decoration(), Decoration::Dac);

        // The unused second piece of sinc must not lower the decoration.
        let im = TupperIntervalSet::from(const_dec_interval!(1.0, 1.0));
        assert_eq!(re.re_sinc(&im).decoration(), Decoration::Dac);
        assert_eq!(re.im_sinc(&im).decoration(), Decoration::Dac);
    }

    pub(super) fn iv(a: f64, b: f64) -> Interval {
        interval!(a, b).unwrap()
    }
}
